# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""AST checks for module-level mutable state, dead globals, and config constants."""

import ast
import os
import re
import subprocess
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from importlib.util import resolve_name
from pathlib import PurePosixPath

from check_ast_rules import _static_exports

_IGNORED_BINDINGS = frozenset({"__all__", "__version__", "TYPE_CHECKING", "logger", "LOGGER", "log", "_"})
_ASYNCIO_PRIMITIVES = frozenset({"Queue", "Lock", "Event", "Semaphore", "BoundedSemaphore", "Condition", "Barrier"})
_CONFIG_PREFIXES = ("verl_omni/workers/config/", "verl_omni/trainer/config/")
NON_CALLER_PREFIXES = ("tests/special_sanity/", ".agents/", ".github/")


def _is_config_module(path: str) -> bool:
    return path.startswith(_CONFIG_PREFIXES)


def git_grep_paths(snapshot: str, name: str, root: str | None = None) -> list[str]:
    """Return repo-relative paths in *snapshot* containing whole-word *name*."""
    cmd = ["git"]
    if root is not None:
        cmd.extend(["-C", root])
    cmd.extend(["grep", "-I", "-F", "-w", "-l", "-z", "-e", name, snapshot])
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=False)
    if result.returncode not in (0, 1):
        result.check_returncode()
    if result.returncode == 1 or not result.stdout:
        return []
    prefix = f"{snapshot}:"
    return [
        entry.removeprefix(prefix) if entry.startswith(prefix) else entry.split(":", 1)[-1]
        for entry in os.fsdecode(result.stdout).split("\0")[:-1]
    ]


@dataclass(frozen=True)
class _Binding:
    stmt: ast.stmt
    name: str
    value: ast.expr
    lineno: int
    annotation: ast.expr | None = None


def _is_checked_prod_module(path: str) -> bool:
    return (
        path.startswith("verl_omni/")
        and path.endswith(".py")
        and not path.endswith("/__init__.py")
        and not path.startswith("verl_omni/version/")
    )


def _attr_leaf(expr: ast.expr) -> str | None:
    if isinstance(expr, ast.Name):
        return expr.id
    if isinstance(expr, ast.Attribute):
        return expr.attr
    return None


def _is_registry_name(name: str) -> bool:
    return name == "_REGISTRY" or name.endswith("_REGISTRY")


def _is_dunder(name: str) -> bool:
    return len(name) >= 4 and name.startswith("__") and name.endswith("__")


def _is_type_alias(binding: _Binding) -> bool:
    type_subscript_bases = frozenset(
        {
            "Annotated",
            "Callable",
            "ClassVar",
            "Final",
            "Iterable",
            "Iterator",
            "Literal",
            "Mapping",
            "Optional",
            "Sequence",
            "Tuple",
            "Type",
            "Union",
            "dict",
            "frozenset",
            "list",
            "set",
            "tuple",
            "type",
        }
    )
    type_call_names = frozenset({"NewType", "ParamSpec", "TypeVar", "TypeVarTuple"})
    if binding.annotation is not None and _attr_leaf(binding.annotation) == "TypeAlias":
        return True
    value = binding.value
    if isinstance(value, ast.Subscript) and _attr_leaf(value.value) in type_subscript_bases:
        return True
    if isinstance(value, ast.BinOp) and isinstance(value.op, ast.BitOr) and not binding.name.isupper():
        return True
    return isinstance(value, ast.Call) and _attr_leaf(value.func) in type_call_names


def _is_mutable_container(expr: ast.expr) -> bool:
    mutable_constructors = frozenset(
        {
            "dict",
            "list",
            "set",
            "defaultdict",
            "OrderedDict",
            "deque",
            "Counter",
            "WeakKeyDictionary",
            "WeakValueDictionary",
            "WeakSet",
        }
    )
    mutable_modules = frozenset({"builtins", "collections", "weakref"})
    if isinstance(expr, ast.Dict | ast.List | ast.Set | ast.DictComp | ast.ListComp | ast.SetComp):
        return True
    if not isinstance(expr, ast.Call):
        return False
    func = expr.func
    if isinstance(func, ast.Name):
        return func.id in mutable_constructors
    return (
        isinstance(func, ast.Attribute)
        and isinstance(func.value, ast.Name)
        and func.value.id in mutable_modules
        and func.attr in mutable_constructors
    )


def _is_scalar_constant_expr(expr: ast.expr) -> bool:
    if isinstance(expr, ast.Constant):
        return True
    if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.UAdd | ast.USub | ast.Not | ast.Invert):
        return _is_scalar_constant_expr(expr.operand)
    if isinstance(expr, ast.BinOp) and isinstance(
        expr.op, ast.Add | ast.Sub | ast.Mult | ast.Div | ast.FloorDiv | ast.Mod | ast.Pow | ast.BitOr
    ):
        return _is_scalar_constant_expr(expr.left) and _is_scalar_constant_expr(expr.right)
    return False


def _is_multiline_text_template(expr: ast.expr) -> bool:
    return (
        isinstance(expr, ast.Constant) and isinstance(expr.value, str) and "\n" in expr.value and len(expr.value) >= 200
    )


def _is_simple_constant_expr(expr: ast.expr) -> bool:
    if isinstance(expr, ast.Constant):
        return True
    if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.UAdd | ast.USub | ast.Not | ast.Invert):
        return _is_simple_constant_expr(expr.operand)
    if isinstance(expr, ast.BinOp) and isinstance(
        expr.op, ast.Add | ast.Sub | ast.Mult | ast.Div | ast.FloorDiv | ast.Mod | ast.Pow | ast.BitOr
    ):
        return _is_simple_constant_expr(expr.left) and _is_simple_constant_expr(expr.right)
    if isinstance(expr, ast.Tuple | ast.List | ast.Set):
        return all(_is_simple_constant_expr(item) for item in expr.elts)
    if isinstance(expr, ast.Dict):
        return all(
            key is not None and _is_simple_constant_expr(key) and _is_simple_constant_expr(val)
            for key, val in zip(expr.keys, expr.values, strict=True)
        )
    if isinstance(expr, ast.Call) and _attr_leaf(expr.func) in {"frozenset", "set", "tuple", "MappingProxyType"}:
        return not expr.keywords and len(expr.args) <= 1 and all(_is_simple_constant_expr(arg) for arg in expr.args)
    return False


def _is_single_element_collection(expr: ast.expr) -> bool:
    if isinstance(expr, ast.Set | ast.Tuple | ast.List):
        return len(expr.elts) == 1 and _is_simple_constant_expr(expr.elts[0])
    if isinstance(expr, ast.Call) and _attr_leaf(expr.func) in {"frozenset", "set", "tuple", "list"}:
        return (
            not expr.keywords
            and len(expr.args) == 1
            and isinstance(expr.args[0], ast.Set | ast.Tuple | ast.List)
            and len(expr.args[0].elts) == 1
            and _is_simple_constant_expr(expr.args[0].elts[0])
        )
    return False


def _collect_bindings(statements: list[ast.stmt]) -> list[_Binding]:
    bindings: list[_Binding] = []
    for stmt in statements:
        if isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if isinstance(target, ast.Name):
                    bindings.append(_Binding(stmt=stmt, name=target.id, value=stmt.value, lineno=stmt.lineno))
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value is not None:
            bindings.append(
                _Binding(
                    stmt=stmt,
                    name=stmt.target.id,
                    value=stmt.value,
                    lineno=stmt.lineno,
                    annotation=stmt.annotation,
                )
            )
    return bindings


def _is_type_checking_guard(test: ast.expr) -> bool:
    return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
        isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
    )


def _record_asyncio_imports(stmt: ast.stmt, module_aliases: set[str], symbol_aliases: dict[str, str]) -> None:
    if isinstance(stmt, ast.Import):
        for alias in stmt.names:
            bound = alias.asname or alias.name.split(".", 1)[0]
            if alias.name == "asyncio" or (alias.asname is None and alias.name.startswith("asyncio.")):
                module_aliases.add(bound)
                symbol_aliases.pop(bound, None)
            else:
                module_aliases.discard(bound)
                symbol_aliases.pop(bound, None)
    elif isinstance(stmt, ast.ImportFrom):
        is_asyncio = (
            stmt.level == 0
            and stmt.module is not None
            and (stmt.module == "asyncio" or stmt.module.startswith("asyncio."))
        )
        for alias in stmt.names:
            if alias.name == "*":
                continue
            bound = alias.asname or alias.name
            if is_asyncio and alias.name in _ASYNCIO_PRIMITIVES:
                symbol_aliases[bound] = alias.name
                module_aliases.discard(bound)
            else:
                module_aliases.discard(bound)
                symbol_aliases.pop(bound, None)


def _asyncio_primitive_in_expr(
    expr: ast.expr, module_aliases: set[str], symbol_aliases: dict[str, str]
) -> tuple[int, str] | None:
    if isinstance(expr, ast.Lambda):
        for default in _default_exprs(expr.args):
            found = _asyncio_primitive_in_expr(default, module_aliases, symbol_aliases)
            if found is not None:
                return found
        return None
    if isinstance(expr, ast.GeneratorExp):
        # Only the outermost iterable executes when creating a generator; elt/ifs/inner loops are deferred.
        return _asyncio_primitive_in_expr(expr.generators[0].iter, module_aliases, symbol_aliases)
    if isinstance(expr, ast.Call):
        func = expr.func
        if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
            if func.value.id in module_aliases and func.attr in _ASYNCIO_PRIMITIVES:
                return expr.lineno, func.attr
        elif isinstance(func, ast.Name) and func.id in symbol_aliases:
            return expr.lineno, symbol_aliases[func.id]
        elif isinstance(func, ast.Lambda):
            # Immediately invoked lambda (e.g. `(lambda: asyncio.Lock())()`) executes at import time.
            for sub in (*_default_exprs(func.args), *expr.args, *(kw.value for kw in expr.keywords)):
                found = _asyncio_primitive_in_expr(sub, module_aliases, symbol_aliases)
                if found is not None:
                    return found
            shadowed = _param_names(func.args)
            body_mod = module_aliases - shadowed
            body_sym = {k: v for k, v in symbol_aliases.items() if k not in shadowed}
            if body_mod or body_sym:
                return _asyncio_primitive_in_expr(func.body, body_mod, body_sym)
            return None
    for child in ast.iter_child_nodes(expr):
        if isinstance(child, ast.expr):
            found = _asyncio_primitive_in_expr(child, module_aliases, symbol_aliases)
            if found is not None:
                return found
        else:
            for sub in ast.iter_child_nodes(child):
                if isinstance(sub, ast.expr):
                    found = _asyncio_primitive_in_expr(sub, module_aliases, symbol_aliases)
                    if found is not None:
                        return found
    return None


def _import_time_asyncio_findings(tree: ast.Module) -> list[tuple[int, str, str]]:
    hits: list[tuple[int, str, str]] = []

    def check_expr(expr: ast.expr, label: str, module_aliases: set[str], symbol_aliases: dict[str, str]) -> None:
        if not module_aliases and not symbol_aliases:
            return
        found = _asyncio_primitive_in_expr(expr, module_aliases, symbol_aliases)
        if found is not None:
            lineno, prim = found
            hits.append(
                (
                    lineno,
                    "VO030",
                    f"Do not instantiate asyncio.{prim}() at import time ({label}); "
                    "create it lazily on a running event loop or instance.",
                )
            )

    def walk_import_stmts(
        statements: list[ast.stmt],
        owner: str | None,
        module_aliases: set[str],
        symbol_aliases: dict[str, str],
    ) -> None:
        for stmt in statements:
            if isinstance(stmt, ast.Import | ast.ImportFrom):
                _record_asyncio_imports(stmt, module_aliases, symbol_aliases)
            elif isinstance(stmt, ast.Assign):
                names = [t.id for t in stmt.targets if isinstance(t, ast.Name)]
                label = f"{owner}.{names[0]}" if owner and names else (names[0] if names else owner or "module")
                check_expr(stmt.value, f"'{label}'", module_aliases, symbol_aliases)
            elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
                name = stmt.target.id if isinstance(stmt.target, ast.Name) else "attribute"
                label = f"{owner}.{name}" if owner else name
                check_expr(stmt.value, f"'{label}'", module_aliases, symbol_aliases)
            elif isinstance(stmt, ast.ClassDef):
                walk_import_stmts(
                    stmt.body,
                    f"{owner}.{stmt.name}" if owner else stmt.name,
                    set(module_aliases),
                    dict(symbol_aliases),
                )
            elif isinstance(stmt, ast.FunctionDef | ast.AsyncFunctionDef):
                fn_label = f"{owner}.{stmt.name}" if owner else stmt.name
                for default in _default_exprs(stmt.args):
                    check_expr(default, f"default argument of '{fn_label}'", module_aliases, symbol_aliases)
            elif isinstance(stmt, ast.If):
                if not _is_type_checking_guard(stmt.test):
                    walk_import_stmts(stmt.body, owner, module_aliases, symbol_aliases)
                walk_import_stmts(stmt.orelse, owner, module_aliases, symbol_aliases)
            elif isinstance(stmt, ast.Try):
                for block in (stmt.body, *(h.body for h in stmt.handlers), stmt.orelse, stmt.finalbody):
                    walk_import_stmts(block, owner, module_aliases, symbol_aliases)

    walk_import_stmts(tree.body, None, set(), {})
    return hits


def _target_names(node: ast.AST) -> set[str]:
    if isinstance(node, ast.Name):
        return {node.id}
    if isinstance(node, ast.Tuple | ast.List | ast.Starred):
        return {name for child in ast.iter_child_nodes(node) for name in _target_names(child)}
    return set()


def _param_names(args: ast.arguments) -> set[str]:
    names = {arg.arg for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs)}
    if args.vararg is not None:
        names.add(args.vararg.arg)
    if args.kwarg is not None:
        names.add(args.kwarg.arg)
    return names


def _stmt_local_names(node: ast.AST) -> set[str]:
    if isinstance(node, ast.Assign):
        return {name for target in node.targets for name in _target_names(target)}
    if isinstance(node, ast.AnnAssign | ast.AugAssign | ast.For | ast.AsyncFor):
        return _target_names(node.target)
    if isinstance(node, ast.With | ast.AsyncWith):
        return {
            name for item in node.items if item.optional_vars is not None for name in _target_names(item.optional_vars)
        }
    if isinstance(node, ast.ExceptHandler) and node.name:
        return {node.name}
    if isinstance(node, ast.MatchAs | ast.MatchStar) and node.name:
        return {node.name}
    if isinstance(node, ast.MatchMapping) and node.rest:
        return {node.rest}
    if isinstance(node, ast.Import | ast.ImportFrom):
        return {alias.asname or alias.name.split(".", 1)[0] for alias in node.names}
    return set()


def _function_scope_bindings(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
) -> tuple[set[str], set[str], set[str]]:
    """Return (local_names, declared_globals, declared_nonlocals) for one function body."""
    locals_: set[str] = _param_names(fn.args)
    globals_: set[str] = set()
    nonlocals_: set[str] = set()

    def scan(node: ast.AST, in_comp: bool = False) -> None:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            if not in_comp:
                locals_.add(node.name)
            return
        if isinstance(node, ast.Lambda):
            return
        if isinstance(node, ast.NamedExpr) and isinstance(node.target, ast.Name):
            locals_.add(node.target.id)
        if isinstance(node, ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp):
            for child in ast.iter_child_nodes(node):
                scan(child, in_comp=True)
            return
        if not in_comp:
            if isinstance(node, ast.Global):
                globals_.update(node.names)
            elif isinstance(node, ast.Nonlocal):
                nonlocals_.update(node.names)
            else:
                locals_.update(_stmt_local_names(node))
        for child in ast.iter_child_nodes(node):
            scan(child, in_comp=in_comp)

    for stmt in fn.body:
        scan(stmt)
    return locals_, globals_, nonlocals_


def _root_subscript_name(expr: ast.expr) -> str | None:
    curr = expr
    while isinstance(curr, ast.Subscript):
        curr = curr.value
    return curr.id if isinstance(curr, ast.Name) else None


def _direct_mutation_targets(node: ast.AST) -> Iterator[str]:
    if isinstance(node, ast.Assign):
        for target in node.targets:
            if isinstance(target, ast.Subscript):
                root = _root_subscript_name(target)
                if root is not None:
                    yield root
    elif isinstance(node, ast.AugAssign):
        if isinstance(node.target, ast.Subscript):
            root = _root_subscript_name(node.target)
            if root is not None:
                yield root
        elif isinstance(node.target, ast.Name):
            yield node.target.id
    elif isinstance(node, ast.Delete):
        for target in node.targets:
            if isinstance(target, ast.Subscript):
                root = _root_subscript_name(target)
                if root is not None:
                    yield root
    elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        mutating_methods = frozenset(
            {
                "add",
                "append",
                "appendleft",
                "clear",
                "difference_update",
                "discard",
                "extend",
                "extendleft",
                "insert",
                "intersection_update",
                "pop",
                "popitem",
                "popleft",
                "remove",
                "reverse",
                "rotate",
                "setdefault",
                "sort",
                "subtract",
                "symmetric_difference_update",
                "update",
            }
        )
        if node.func.attr in mutating_methods:
            root = _root_subscript_name(node.func.value)
            if root is not None:
                yield root


def _default_exprs(args: ast.arguments) -> list[ast.expr]:
    return [*args.defaults, *(d for d in args.kw_defaults if d is not None)]


def _walk_mutations(node: ast.AST, shadowed: frozenset[str], active: bool, mutated: set[str]) -> None:
    if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
        for expr in (*node.decorator_list, *_default_exprs(node.args)):
            _walk_mutations(expr, shadowed, active, mutated)
        locals_, globals_, nonlocals_ = _function_scope_bindings(node)
        inner = (shadowed | locals_ | nonlocals_) - globals_
        for stmt in node.body:
            _walk_mutations(stmt, inner, True, mutated)
        return
    if isinstance(node, ast.Lambda):
        for expr in _default_exprs(node.args):
            _walk_mutations(expr, shadowed, active, mutated)
        _walk_mutations(node.body, shadowed | _param_names(node.args), True, mutated)
        return
    if isinstance(node, ast.ClassDef):
        for expr in (*node.decorator_list, *node.bases, *(kw.value for kw in node.keywords)):
            _walk_mutations(expr, shadowed, active, mutated)
        # Class bodies do not introduce a closure scope for nested methods.
        for stmt in node.body:
            _walk_mutations(stmt, shadowed, active, mutated)
        return
    if isinstance(node, ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp):
        _walk_comp_mutations(node, shadowed, active, mutated)
        return
    if active:
        for target in _direct_mutation_targets(node):
            if target not in shadowed:
                mutated.add(target)
    for child in ast.iter_child_nodes(node):
        _walk_mutations(child, shadowed, active, mutated)


def _walk_comp_mutations(
    node: ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp,
    shadowed: frozenset[str],
    active: bool,
    mutated: set[str],
) -> None:
    comp_shadowed = shadowed
    for gen in node.generators:
        _walk_mutations(gen.iter, comp_shadowed, active, mutated)
        comp_shadowed = comp_shadowed | _target_names(gen.target)
        for cond in gen.ifs:
            _walk_mutations(cond, comp_shadowed, active, mutated)
    if isinstance(node, ast.DictComp):
        _walk_mutations(node.key, comp_shadowed, active, mutated)
        _walk_mutations(node.value, comp_shadowed, active, mutated)
    else:
        _walk_mutations(node.elt, comp_shadowed, active, mutated)


def _mutated_globals(tree: ast.Module) -> set[str]:
    """Return names mutated inside any function, method, comprehension, or lambda."""
    mutated: set[str] = set()
    for stmt in tree.body:
        _walk_mutations(stmt, frozenset(), False, mutated)
    return mutated


def _rebound_or_deleted_at_module_scope(tree: ast.Module) -> set[str]:
    """Return names reassigned, augmented, or deleted in top-level statements or compound blocks."""
    names: set[str] = set()

    def scan_compound(node: ast.AST) -> None:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef | ast.Lambda):
            return
        if isinstance(node, ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp):
            return
        if isinstance(node, ast.Delete):
            for target in node.targets:
                names.update(_target_names(target))
        elif isinstance(node, ast.NamedExpr) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
        else:
            names.update(_stmt_local_names(node))
        for child in ast.iter_child_nodes(node):
            scan_compound(child)

    for stmt in tree.body:
        if isinstance(stmt, ast.AugAssign):
            names.update(_target_names(stmt.target))
        elif isinstance(stmt, ast.Delete):
            for target in stmt.targets:
                names.update(_target_names(target))
        elif isinstance(
            stmt,
            ast.If | ast.Try | ast.TryStar | ast.With | ast.AsyncWith | ast.For | ast.AsyncFor | ast.While | ast.Match,
        ):
            scan_compound(stmt)
    return names


def _all_declared_globals(tree: ast.Module) -> set[str]:
    return {name for node in ast.walk(tree) if isinstance(node, ast.Global) for name in node.names}


def file_findings(path: str, tree: ast.AST) -> list[tuple[int, str, str]]:
    """Return file-level VO030 findings for import-time async primitives and mutated containers."""
    if not _is_checked_prod_module(path) or not isinstance(tree, ast.Module):
        return []

    findings = _import_time_asyncio_findings(tree)
    mutated = _mutated_globals(tree)
    seen: set[str] = set()
    for binding in _collect_bindings(tree.body):
        if binding.name in seen or binding.name in _IGNORED_BINDINGS or _is_registry_name(binding.name):
            continue
        if _is_mutable_container(binding.value) and binding.name in mutated:
            seen.add(binding.name)
            findings.append(
                (
                    binding.lineno,
                    "VO030",
                    f"Avoid module-level mutable container '{binding.name}' mutated at runtime; "
                    "bind state on an instance, ContextVar, or bounded functools.lru_cache.",
                )
            )
    return findings


def _is_all_assignment(stmt: ast.stmt) -> bool:
    if isinstance(stmt, ast.Assign):
        return any(isinstance(t, ast.Name) and t.id == "__all__" for t in stmt.targets)
    if isinstance(stmt, ast.AugAssign):
        return isinstance(stmt.target, ast.Name) and stmt.target.id == "__all__"
    return isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.target.id == "__all__"


def _annotation_nodes(node: ast.AST) -> Iterator[ast.expr]:
    for sub in ast.walk(node):
        if isinstance(sub, ast.AnnAssign):
            yield sub.annotation
        elif isinstance(sub, ast.arg) and sub.annotation is not None:
            yield sub.annotation
        elif isinstance(sub, ast.FunctionDef | ast.AsyncFunctionDef) and sub.returns is not None:
            yield sub.returns


def _quoted_annotation_refs(stmt: ast.stmt, name: str) -> bool:
    pattern = re.compile(rf"\b{re.escape(name)}\b")
    for ann in _annotation_nodes(stmt):
        for sub in ast.walk(ann):
            if isinstance(sub, ast.Constant) and isinstance(sub.value, str) and pattern.search(sub.value):
                return True
    return False


def _is_namespace_dict(expr: ast.expr) -> bool:
    if isinstance(expr, ast.Call) and _attr_leaf(expr.func) in {"globals", "vars"}:
        return True
    return isinstance(expr, ast.Attribute) and expr.attr == "__dict__"


def _has_dynamic_own_file_ref(tree: ast.Module, owner_stmt_ids: set[int], name: str) -> bool:
    """Return True if *name* is accessed via own-file reflection or quoted annotations."""
    dynamic_attr_calls = frozenset({"getattr", "hasattr", "setattr", "delattr"})
    for stmt in tree.body:
        if id(stmt) in owner_stmt_ids or _is_all_assignment(stmt):
            continue
        if _quoted_annotation_refs(stmt, name):
            return True
        for node in ast.walk(stmt):
            if isinstance(node, ast.Subscript) and _is_namespace_dict(node.value):
                if isinstance(node.slice, ast.Constant) and node.slice.value == name:
                    return True
            elif isinstance(node, ast.Call):
                is_attr_lookup = _attr_leaf(node.func) in dynamic_attr_calls
                is_ns_get = (
                    isinstance(node.func, ast.Attribute)
                    and node.func.attr in {"get", "pop"}
                    and _is_namespace_dict(node.func.value)
                )
                if is_attr_lookup or is_ns_get:
                    for arg in (*node.args, *(kw.value for kw in node.keywords)):
                        if isinstance(arg, ast.Constant) and arg.value == name:
                            return True
    return False


def _is_referenced_in_module(tree: ast.Module, owner_stmt_ids: set[int], name: str) -> bool:
    if _has_dynamic_own_file_ref(tree, owner_stmt_ids, name):
        return True
    for stmt in tree.body:
        if id(stmt) in owner_stmt_ids or _is_all_assignment(stmt):
            continue
        for node in ast.walk(stmt):
            if isinstance(node, ast.Name) and node.id == name and isinstance(node.ctx, ast.Load):
                return True
            if isinstance(node, ast.Call):
                for arg in (*node.args, *(kw.value for kw in node.keywords)):
                    if isinstance(arg, ast.Constant) and arg.value == name:
                        return True
    return False


def _contains_name_load(node: ast.AST, name: str) -> bool:
    return any(isinstance(sub, ast.Name) and sub.id == name and isinstance(sub.ctx, ast.Load) for sub in ast.walk(node))


def _fn_header_nodes(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> list[ast.AST]:
    nodes: list[ast.AST] = [*fn.decorator_list, *_default_exprs(fn.args)]
    for arg in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs, fn.args.vararg, fn.args.kwarg):
        if arg is not None and arg.annotation is not None:
            nodes.append(arg.annotation)
    if fn.returns is not None:
        nodes.append(fn.returns)
    return nodes


def _record_fn_inline_scope(
    fn: ast.FunctionDef | ast.AsyncFunctionDef, qualname: str, name: str, scopes: set[tuple[str, str]]
) -> bool:
    if any(_contains_name_load(h, name) for h in _fn_header_nodes(fn)):
        return False
    if any(_contains_name_load(s, name) for s in fn.body):
        scopes.add((qualname, "function"))
    return True


def _record_class_inline_scopes(cls: ast.ClassDef, name: str, scopes: set[tuple[str, str]]) -> bool:
    class_headers = (*cls.decorator_list, *cls.bases, *(kw.value for kw in cls.keywords))
    if any(_contains_name_load(h, name) for h in class_headers):
        return False
    for item in cls.body:
        if isinstance(item, ast.FunctionDef | ast.AsyncFunctionDef):
            if not _record_fn_inline_scope(item, f"{cls.name}.{item.name}", name, scopes):
                return False
        elif _contains_name_load(item, name):
            scopes.add((cls.name, "class"))
    return True


def _name_load_count(tree: ast.Module, owner_stmt_ids: set[int], name: str) -> int:
    count = 0
    for stmt in tree.body:
        if id(stmt) in owner_stmt_ids or _is_all_assignment(stmt):
            continue
        for node in ast.walk(stmt):
            if isinstance(node, ast.Name) and node.id == name and isinstance(node.ctx, ast.Load):
                count += 1
    return count


def _single_default_arg_owner(tree: ast.Module, owner_stmt_ids: set[int], name: str) -> str | None:
    """Return owning function qualname if *name* is loaded solely as one function's default argument."""
    owners: set[str] = set()

    def check_fn(fn: ast.FunctionDef | ast.AsyncFunctionDef, qualname: str) -> bool:
        defaults = _default_exprs(fn.args)
        non_default_headers: list[ast.AST] = [*fn.decorator_list]
        for arg in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs, fn.args.vararg, fn.args.kwarg):
            if arg is not None and arg.annotation is not None:
                non_default_headers.append(arg.annotation)
        if fn.returns is not None:
            non_default_headers.append(fn.returns)
        if any(_contains_name_load(node, name) for node in (*non_default_headers, *fn.body)):
            return False
        if any(_contains_name_load(default, name) for default in defaults):
            owners.add(qualname)
        return True

    for stmt in tree.body:
        if id(stmt) in owner_stmt_ids or _is_all_assignment(stmt):
            continue
        if isinstance(stmt, ast.FunctionDef | ast.AsyncFunctionDef):
            if not check_fn(stmt, stmt.name):
                return None
        elif isinstance(stmt, ast.ClassDef):
            class_headers = (*stmt.decorator_list, *stmt.bases, *(kw.value for kw in stmt.keywords))
            if any(_contains_name_load(h, name) for h in class_headers):
                return None
            for item in stmt.body:
                if isinstance(item, ast.FunctionDef | ast.AsyncFunctionDef):
                    if not check_fn(item, f"{stmt.name}.{item.name}"):
                        return None
                elif _contains_name_load(item, name):
                    return None
        elif _contains_name_load(stmt, name):
            return None
        if len(owners) > 1:
            return None
    return next(iter(owners)) if len(owners) == 1 else None


def _single_inline_scope(tree: ast.Module, owner_stmt_ids: set[int], name: str) -> tuple[str, str] | None:
    """Return (qualname, 'class'|'function') if *name* is only used inside one safe inlineable scope."""
    scopes: set[tuple[str, str]] = set()
    for stmt in tree.body:
        if id(stmt) in owner_stmt_ids or _is_all_assignment(stmt):
            continue
        if isinstance(stmt, ast.FunctionDef | ast.AsyncFunctionDef):
            if not _record_fn_inline_scope(stmt, stmt.name, name, scopes):
                return None
        elif isinstance(stmt, ast.ClassDef):
            if not _record_class_inline_scopes(stmt, name, scopes):
                return None
        elif _contains_name_load(stmt, name):
            return None
        if len(scopes) > 1:
            return None
    return next(iter(scopes)) if len(scopes) == 1 else None


def _used_only_in_membership_compare(tree: ast.Module, owner_stmt_ids: set[int], name: str) -> bool:
    """Return True if every load of *name* in *tree* is the RHS of an `in`/`not in` Compare."""
    found = False
    for stmt in tree.body:
        if id(stmt) in owner_stmt_ids or _is_all_assignment(stmt):
            continue
        membership_ids = {
            id(comp)
            for node in ast.walk(stmt)
            if isinstance(node, ast.Compare)
            for op, comp in zip(node.ops, node.comparators, strict=True)
            if isinstance(op, ast.In | ast.NotIn) and isinstance(comp, ast.Name) and comp.id == name
        }
        for node in ast.walk(stmt):
            if isinstance(node, ast.Name) and node.id == name and isinstance(node.ctx, ast.Load):
                if id(node) not in membership_ids:
                    return False
                found = True
    return found


def _git_show_optional(snapshot: str, rel: str, root: str | None) -> bytes | None:
    cmd = ["git"]
    if root is not None:
        cmd.extend(["-C", root])
    cmd.extend(["show", f"{snapshot}:{rel}"])
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=False)
    return result.stdout if result.returncode == 0 else None


@dataclass(frozen=True)
class _ExternalRefs:
    imported_from: dict[str, set[str]]
    star_from: set[str]
    module_attr_refs: dict[str, set[str]]
    unqualified_attr_refs: set[str]
    dynamic_names: set[str]
    dynamic_dotted: dict[str, set[str]]
    loaded: set[str]
    parse_failed: bool = False


def _dotted_name(expr: ast.expr) -> str | None:
    parts: list[str] = []
    curr: ast.expr = expr
    while isinstance(curr, ast.Attribute):
        parts.append(curr.attr)
        curr = curr.value
    if not isinstance(curr, ast.Name):
        return None
    parts.append(curr.id)
    return ".".join(reversed(parts))


def _module_matches_own_path(target_mod: str, own_path: str) -> bool:
    own_mod = ".".join(PurePosixPath(own_path).with_suffix("").parts)
    if target_mod == own_mod:
        return True
    # Package re-exports (e.g. `from verl_omni.workers.config import FOO` via `__init__.py`).
    return own_mod.startswith(f"{target_mod}.")


def _python_external_refs(rel: str, source: bytes) -> _ExternalRefs:
    """Return structured symbol/module references for an external Python file."""
    try:
        tree = ast.parse(source, filename=rel)
    except SyntaxError:
        return _ExternalRefs({}, set(), {}, set(), set(), {}, set(), parse_failed=True)

    package = ".".join(PurePosixPath(rel).with_suffix("").parts[:-1])
    imported_from: dict[str, set[str]] = {}
    star_from: set[str] = set()
    module_aliases: dict[str, set[str]] = {}
    module_attr_refs: dict[str, set[str]] = {}
    unqualified_attr_refs: set[str] = set()
    dynamic_names: set[str] = set()
    dynamic_dotted: dict[str, set[str]] = {}
    loaded: set[str] = set()
    dynamic_attr_calls = frozenset({"getattr", "hasattr", "setattr", "delattr", "patch", "object"})

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            target_mod = _resolve_import_from(node, package)
            if not target_mod:
                continue
            for alias in node.names:
                if alias.name == "*":
                    star_from.add(target_mod)
                else:
                    imported_from.setdefault(alias.name, set()).add(target_mod)
                    module_aliases.setdefault(alias.asname or alias.name, set()).add(f"{target_mod}.{alias.name}")
        elif isinstance(node, ast.Import):
            for alias in node.names:
                module_aliases.setdefault(alias.asname or alias.name, set()).add(alias.name)

    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            receiver = _dotted_name(node.value)
            resolved_mods = module_aliases.get(receiver) if receiver is not None else None
            if resolved_mods:
                module_attr_refs.setdefault(node.attr, set()).update(resolved_mods)
            else:
                unqualified_attr_refs.add(node.attr)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            loaded.add(node.id)
        elif isinstance(node, ast.Call):
            leaf = _attr_leaf(node.func)
            for arg in (*node.args, *(kw.value for kw in node.keywords)):
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    val = arg.value
                    if leaf in dynamic_attr_calls and val.isidentifier():
                        dynamic_names.add(val)
                    elif "." in val:
                        head_mod, tail = val.rsplit(".", 1)
                        if tail.isidentifier():
                            dynamic_dotted.setdefault(tail, set()).add(head_mod)
    return _ExternalRefs(
        imported_from=imported_from,
        star_from=star_from,
        module_attr_refs=module_attr_refs,
        unqualified_attr_refs=unqualified_attr_refs,
        dynamic_names=dynamic_names,
        dynamic_dotted=dynamic_dotted,
        loaded=loaded,
    )


def _external_refs_match(parsed: _ExternalRefs, own_path: str, name: str) -> bool:
    if parsed.parse_failed:
        return True
    if any(_module_matches_own_path(mod, own_path) for mod in parsed.imported_from.get(name, ())):
        return True
    if any(_module_matches_own_path(mod, own_path) for mod in parsed.module_attr_refs.get(name, ())):
        return True
    if name in parsed.unqualified_attr_refs or name in parsed.dynamic_names:
        return True
    if any(_module_matches_own_path(mod, own_path) for mod in parsed.dynamic_dotted.get(name, ())):
        return True
    if name in parsed.loaded and any(_module_matches_own_path(mod, own_path) for mod in parsed.star_from):
        return True
    return False


def _external_reference_paths(
    snapshot: str,
    own_path: str,
    name: str,
    git_show: Callable[[str, str], bytes],
    root: str | None,
    ref_cache: dict[tuple[str, str], _ExternalRefs],
) -> list[str]:
    """Return external paths that actually reference *name* (AST-verified for Python files)."""
    matched: list[str] = []
    for rel in git_grep_paths(snapshot, name, root):
        if rel == own_path or rel.startswith(NON_CALLER_PREFIXES):
            continue
        if not rel.endswith(".py"):
            matched.append(rel)
            continue
        key = (snapshot, rel)
        parsed = ref_cache.get(key)
        if parsed is None:
            parsed = _python_external_refs(rel, git_show(snapshot, rel))
            ref_cache[key] = parsed
        if _external_refs_match(parsed, own_path, name):
            matched.append(rel)
    return matched


def _binding_candidate_rules(
    path: str,
    binding: _Binding,
    tree: ast.Module,
    owner_stmts: set[int],
    exported: set[str] | None,
    has_unknown_exports: bool,
    binding_count: int,
    mutated_or_reassigned: set[str],
    *,
    orphaned_by_removal: bool = False,
) -> list[tuple[str, str]]:
    name = binding.name
    in_config = _is_config_module(path)
    is_exported = exported is not None and name in exported
    is_unexported_with_all = exported is not None and name not in exported
    is_private_or_unexported = name.startswith("_") or is_unexported_with_all
    maybe_exported = is_exported or (has_unknown_exports and not name.startswith("_"))
    is_simple = _is_simple_constant_expr(binding.value)
    is_scalar = _is_scalar_constant_expr(binding.value) and not _is_multiline_text_template(binding.value)
    own_ref = _is_referenced_in_module(tree, owner_stmts, name)
    rules: list[tuple[str, str]] = []

    if not own_ref and (
        name.startswith("_")
        or (is_simple and (is_unexported_with_all or (in_config and is_exported) or orphaned_by_removal))
    ):
        msg = (
            f"Remove unused constant '{name}' and drop it from __all__."
            if is_exported
            else f"Remove unused module-level binding '{name}' or reference it in a caller."
        )
        rules.append(("VO031", msg))

    eligible_inline = (
        own_ref
        and binding_count == 1
        and name not in mutated_or_reassigned
        and is_simple
        and not _has_dynamic_own_file_ref(tree, owner_stmts, name)
    )
    inline_scope = _single_inline_scope(tree, owner_stmts, name) if eligible_inline else None
    if in_config and is_exported and is_simple:
        if inline_scope is not None:
            scope_name, scope_kind = inline_scope
            prep = "into" if scope_kind == "class" else "inside"
            msg = (
                f"Remove '{name}' from __all__ and inline it {prep} {scope_name}; "
                "no external production module consumes this config constant."
            )
        else:
            msg = f"Remove '{name}' from __all__; no external production module consumes this config constant."
        rules.append(("VO032", msg))

    if not maybe_exported and eligible_inline and (in_config or is_private_or_unexported):
        if inline_scope is not None:
            scope_name, scope_kind = inline_scope
            prep = "into" if scope_kind == "class" else "inside"
            if _is_single_element_collection(binding.value) and _used_only_in_membership_compare(
                tree, owner_stmts, name
            ):
                rules.append(
                    (
                        "VO033",
                        f"Replace single-element constant '{name}' with a direct equality comparison inside "
                        f"{scope_name}.",
                    )
                )
            elif in_config:
                rules.append(
                    (
                        "VO033",
                        f"Inline single-scope config constant '{name}' {prep} {scope_name} "
                        "instead of hoisting it to module scope.",
                    )
                )
            elif is_scalar and _name_load_count(tree, owner_stmts, name) == 1:
                rules.append(
                    (
                        "VO033",
                        f"Inline single-use module-level constant '{name}' {prep} {scope_name} "
                        "instead of hoisting it to module scope.",
                    )
                )
        elif is_scalar and _name_load_count(tree, owner_stmts, name) == 1:
            default_owner = _single_default_arg_owner(tree, owner_stmts, name)
            if default_owner is not None:
                rules.append(
                    (
                        "VO033",
                        f"Inline single-use module-level constant '{name}' into {default_owner} "
                        "instead of hoisting it to module scope.",
                    )
                )
    return rules


def _snapshot_file_candidates(
    path: str,
    source: bytes,
    only_names: set[str] | None = None,
    *,
    orphaned_names: set[str] | None = None,
) -> list[tuple[int, str, list[tuple[str, str]]]]:
    if not _is_checked_prod_module(path):
        return []
    try:
        source.decode("utf-8")
        tree = ast.parse(source, filename=path)
    except (UnicodeDecodeError, SyntaxError):
        return []
    if not isinstance(tree, ast.Module):
        return []

    raw_bindings = _collect_bindings(tree.body)
    counts = Counter(binding.name for binding in raw_bindings)
    stmt_ids_by_name: dict[str, set[int]] = {}
    first_by_name: dict[str, _Binding] = {}
    for binding in raw_bindings:
        stmt_ids_by_name.setdefault(binding.name, set()).add(id(binding.stmt))
        first_by_name.setdefault(binding.name, binding)

    exported = _static_exports(tree)
    has_unknown_exports = exported is None and any(_is_all_assignment(stmt) for stmt in tree.body)
    mutated_or_reassigned = (
        _mutated_globals(tree) | _all_declared_globals(tree) | _rebound_or_deleted_at_module_scope(tree)
    )
    candidates: list[tuple[int, str, list[tuple[str, str]]]] = []
    for name, binding in first_by_name.items():
        if only_names is not None and name not in only_names:
            continue
        if name in _IGNORED_BINDINGS or _is_dunder(name) or _is_registry_name(name) or _is_type_alias(binding):
            continue
        rules = _binding_candidate_rules(
            path,
            binding,
            tree,
            stmt_ids_by_name[name],
            exported,
            has_unknown_exports,
            counts[name],
            mutated_or_reassigned,
            orphaned_by_removal=orphaned_names is not None and name in orphaned_names,
        )
        if rules:
            candidates.append((binding.lineno, name, rules))
    return candidates


def _candidate_is_active(code: str, own_path: str, external_paths: list[str]) -> bool:
    if code == "VO031":
        return not external_paths
    prod_consumer_prefixes = ("verl_omni/", "examples/", "scripts/", "tools/")
    has_prod_consumer = any(rel.startswith(prod_consumer_prefixes) for rel in external_paths)
    if code == "VO032":
        return not has_prod_consumer
    if code == "VO033":
        if has_prod_consumer:
            return False
        return True if _is_config_module(own_path) else not external_paths
    return False


def _active_snapshot_candidates(
    snapshot: str,
    path: str,
    source: bytes,
    git_show: Callable[[str, str], bytes],
    root: str | None,
    ref_cache: dict[tuple[str, str], _ExternalRefs],
    only_names: set[str] | None = None,
    *,
    orphaned_names: set[str] | None = None,
) -> list[tuple[int, str, str, str]]:
    active: list[tuple[int, str, str, str]] = []
    for lineno, name, rules in _snapshot_file_candidates(
        path, source, only_names=only_names, orphaned_names=orphaned_names
    ):
        external_paths = _external_reference_paths(snapshot, path, name, git_show, root, ref_cache)
        for code, message in rules:
            if _candidate_is_active(code, path, external_paths):
                active.append((lineno, code, name, message))
                break
    return active


def _module_to_rel_path(module_name: str) -> str | None:
    return f"{module_name.replace('.', '/')}.py" if module_name.startswith("verl_omni.") else None


def _resolve_import_from(node: ast.ImportFrom, package: str) -> str | None:
    if node.level == 0:
        return node.module
    if not package:
        return None
    try:
        return resolve_name("." * node.level + (node.module or ""), package)
    except (ImportError, ValueError):
        return None


def _record_import_from_node(
    node: ast.ImportFrom, package: str, refs: set[tuple[str, str]], module_aliases: dict[str, set[str]]
) -> None:
    target_mod = _resolve_import_from(node, package)
    if not target_mod:
        return
    rel = _module_to_rel_path(target_mod)
    for alias in node.names:
        if alias.name == "*":
            continue
        if rel is not None:
            refs.add((rel, alias.name))
        sub_rel = _module_to_rel_path(f"{target_mod}.{alias.name}")
        if sub_rel is not None:
            module_aliases.setdefault(alias.asname or alias.name, set()).add(sub_rel)


def _imported_verl_omni_symbols(path: str, source: bytes) -> set[tuple[str, str]]:
    """Return (target_rel_path, symbol_name) pairs imported from verl_omni modules."""
    try:
        tree = ast.parse(source, filename=path)
    except SyntaxError:
        return set()

    package = ".".join(PurePosixPath(path).with_suffix("").parts[:-1])
    refs: set[tuple[str, str]] = set()
    module_aliases: dict[str, set[str]] = {}

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            _record_import_from_node(node, package, refs, module_aliases)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                rel = _module_to_rel_path(alias.name)
                if rel is not None:
                    module_aliases.setdefault(alias.asname or alias.name, set()).add(rel)

    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            receiver = _dotted_name(node.value)
            rels = module_aliases.get(receiver) if receiver is not None else None
            if rels:
                for rel in rels:
                    refs.add((rel, node.attr))
    return refs


def _removed_import_targets(
    ancestor: str,
    head: str,
    git_show: Callable[[str, str], bytes],
    root: str | None,
) -> dict[str, set[str]]:
    """Map unchanged defining module paths to symbols whose imports were removed or deleted."""
    cmd = ["git"]
    if root is not None:
        cmd.extend(["-C", root])
    cmd.extend(
        [
            "diff",
            "--raw",
            "--find-renames",
            "-z",
            ancestor,
            head,
            "--",
            ":(top)verl_omni/",
            ":(top)tests/",
            ":(top)examples/",
            ":(top)scripts/",
            ":(top)tools/",
        ]
    )
    diff = subprocess.check_output(cmd)
    fields = iter(os.fsdecode(diff).split("\0")[:-1])
    impacted: dict[str, set[str]] = {}
    for header in fields:
        old_mode, new_mode, _old_sha, _new_sha, status = header.removeprefix(":").split()
        previous = next(fields)
        path = next(fields) if status.startswith(("R", "C")) else previous
        if status.startswith(("A", "C")) or not old_mode.startswith("100") or not previous.endswith(".py"):
            continue
        old_refs = _imported_verl_omni_symbols(previous, git_show(ancestor, previous))
        if not old_refs:
            continue
        new_refs = (
            _imported_verl_omni_symbols(path, git_show(head, path))
            if status != "D" and new_mode.startswith("100") and path.endswith(".py")
            else set()
        )
        for target_rel, symbol in old_refs - new_refs:
            if _is_checked_prod_module(target_rel):
                impacted.setdefault(target_rel, set()).add(symbol)
    return impacted


def snapshot_findings(
    ancestor: str,
    head: str,
    changed: Iterable[tuple[str | None, str]],
    git_show: Callable[[str, str], bytes],
    root: str | None = None,
) -> Iterator[tuple[str, int, str, str]]:
    """Yield incremental (path, line, code, message) diagnostics for VO031-VO033."""
    ref_cache: dict[tuple[str, str], _ExternalRefs] = {}
    changed_list = list(changed)
    handled_paths: set[str] = set()
    removed_targets = _removed_import_targets(ancestor, head, git_show, root)

    for previous, path in changed_list:
        handled_paths.add(path)
        if previous is not None:
            handled_paths.add(previous)
        if not _is_checked_prod_module(path):
            continue
        orphaned_names: set[str] = set()
        if path in removed_targets:
            orphaned_names.update(removed_targets[path])
        if previous is not None and previous in removed_targets:
            orphaned_names.update(removed_targets[previous])
        orphaned_arg = orphaned_names or None
        head_active = _active_snapshot_candidates(
            head, path, git_show(head, path), git_show, root, ref_cache, orphaned_names=orphaned_arg
        )
        if not head_active:
            continue
        old_keys: set[tuple[str, str]] = set()
        if previous is not None:
            active_names = {name for _ln, _code, name, _msg in head_active}
            old_active = _active_snapshot_candidates(
                ancestor,
                previous,
                git_show(ancestor, previous),
                git_show,
                root,
                ref_cache,
                only_names=active_names,
                orphaned_names=orphaned_arg,
            )
            old_keys = {(code, name) for _ln, code, name, _msg in old_active}
        for lineno, code, name, message in head_active:
            if (code, name) not in old_keys:
                yield path, lineno, code, message

    for target_rel, removed_names in removed_targets.items():
        if target_rel in handled_paths:
            continue
        head_source = _git_show_optional(head, target_rel, root)
        ancestor_source = _git_show_optional(ancestor, target_rel, root)
        if head_source is None or ancestor_source is None:
            continue
        head_active = _active_snapshot_candidates(
            head,
            target_rel,
            head_source,
            git_show,
            root,
            ref_cache,
            only_names=removed_names,
            orphaned_names=removed_names,
        )
        if not head_active:
            continue
        active_names = {name for _ln, _code, name, _msg in head_active}
        old_active = _active_snapshot_candidates(
            ancestor,
            target_rel,
            ancestor_source,
            git_show,
            root,
            ref_cache,
            only_names=active_names,
            orphaned_names=removed_names,
        )
        old_keys = {(code, name) for _ln, code, name, _msg in old_active}
        for lineno, code, name, message in head_active:
            if code in {"VO031", "VO032"} and (code, name) not in old_keys:
                yield target_rel, lineno, code, message
