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

"""Check staged or PR source with snapshot comparisons, Python rules and Ruff."""

import ast
import json
import os
import re
import subprocess
import tomllib
from argparse import ArgumentParser
from collections import Counter
from collections.abc import Iterator
from difflib import SequenceMatcher
from fnmatch import fnmatch
from importlib.util import resolve_name
from pathlib import PurePosixPath
from typing import NamedTuple

from check_ast_rules import CORE_DIRECTORIES, SHARED_PIPELINE_MODULES, WORKER_FILES, _static_exports
from check_ast_rules import findings as python_findings
from check_comments import findings as comment_findings
from check_example_recipes import ACCEL_VARIANT_SCRIPT, delegates_to_base_script
from check_example_recipes import findings as example_findings

RUFF_RULES = (
    "F401,F811,F841,F822,RET505,RET506,SIM114,C901,S110,S112,E722,B006,B012,B018,B023,"
    "PLE0101,PLE0604,PLE0605,PLW0127,PLW1510,PIE794,SIM115,RUF006,S307,S602,T100,ERA001"
)
TEST_RUFF_RULES = "PT015,T100"
PIN_FILE_PATTERNS = (
    ".github/*_pin.txt",
    "docker/Dockerfile.*",
    "uv.lock",
    "requirements*.txt",
    "docker/requirements*.txt",
    "tests/*/requirements*.txt",
)
PR_TITLE_ENV = "PR_TITLE"
PYPROJECT = "pyproject.toml"
DEPENDENCY_TABLES = (
    ("project", "dependencies"),
    ("project", "optional-dependencies"),
    ("dependency-groups",),
    ("tool", "uv", "sources"),
    ("tool", "uv", "override-dependencies"),
    ("tool", "uv", "constraint-dependencies"),
)
_NAMED_TABLE_INDEXES = tuple(
    DEPENDENCY_TABLES.index(table) for table in (("project", "optional-dependencies"), ("dependency-groups",))
)
WORKER_DIFF_BUDGET = 60
PR_LINE_BUDGET = 5000
_MOVED_LINE_MINIMUM = 10
ENGINE_BACKEND_PREFIXES = tuple(f"verl_omni/workers/engine/{backend}/" for backend in ("fsdp", "megatron", "veomni"))
SHARED_CORE_EXEMPT_PREFIXES = ("verl_omni/workers/config/", "verl_omni/trainer/config/")
SHARED_CORE_EXEMPT_FILES = {
    "verl_omni/trainer/diffusion/diffusion_algos.py",
    "verl_omni/trainer/omni/omni_algos.py",
}
BINARY_ASSET_ALLOWLIST = ("docs/assets/",)
BINARY_SUFFIXES = frozenset(
    {
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".webp",
        ".bmp",
        ".tif",
        ".tiff",
        ".mp4",
        ".mov",
        ".webm",
        ".mkv",
        ".avi",
        ".mpeg",
        ".wav",
        ".mp3",
        ".flac",
        ".ogg",
        ".m4a",
        ".aac",
        ".npy",
        ".npz",
        ".pkl",
        ".pickle",
        ".joblib",
        ".pt",
        ".pth",
        ".safetensors",
        ".ckpt",
        ".onnx",
        ".pdf",
        ".parquet",
        ".h5",
        ".zip",
        ".tar",
        ".gz",
        ".tgz",
        ".7z",
        ".docx",
        ".xlsx",
        ".pptx",
    }
)
_TITLE_CORE_RE = re.compile(r"^\[(?P<modules>[a-z_,\s]+)\]\s+(?P<type>[a-z]+)\s*:", re.IGNORECASE)
_PINNED_MEMBER_RE = re.compile(r"^[\w.\-]+(?:\[[^\]]*\])?\(?[=<>!~@]")


_EMPTY_TREE_SHA = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"
_LINE_NUMBER_RE = re.compile(r"\bline \d+\b")
_VO019_NON_CALLER_PREFIXES = ("tests/special_sanity/", ".agents/", ".github/")


class Finding(NamedTuple):
    """A diagnostic in one source snapshot."""

    line: int
    code: str
    message: str
    scope: tuple[str, ...] = ()


def _repo_root() -> str:
    return subprocess.check_output(["git", "rev-parse", "--show-toplevel"], text=True).strip()


def _git(*args: str, root: str | None = None) -> bytes:
    target_root = root or _repo_root()
    return subprocess.check_output(["git", "-C", target_root, *args])


def _changed_files(ancestor: str, head: str, root: str | None = None) -> Iterator[tuple[str | None, str]]:
    diff = _git(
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
        ":(top)docs/",
        ":(top)scripts/",
        ":(top)tools/",
        ":(glob,top)*.md",
        root=root,
    )
    fields = iter(os.fsdecode(diff).split("\0")[:-1])
    for header in fields:
        old_mode, new_mode, _old_sha, _new_sha, status = header.removeprefix(":").split()
        previous = next(fields)
        path = next(fields) if status.startswith(("R", "C")) else previous
        if status == "D" or not new_mode.startswith("100"):
            continue
        if (
            path.endswith(".py")
            or path.startswith(("examples/", "docs/"))
            or (path.endswith(".md") and "/" not in path)
        ):
            prev_path = None if status.startswith(("A", "C")) or not old_mode.startswith("100") else previous
            yield prev_path, path


def _scopes(tree: ast.AST) -> dict[int, tuple[str, ...]]:
    scopes: dict[int, tuple[str, ...]] = {}

    def visit(node: ast.AST, scope: tuple[str, ...]) -> None:
        if isinstance(node, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
            scope = (*scope, node.name)
            start_line = min((decorator.lineno for decorator in node.decorator_list), default=node.lineno)
            for line in range(start_line, (node.end_lineno or node.lineno) + 1):
                scopes[line] = scope
        for child in ast.iter_child_nodes(node):
            visit(child, scope)

    visit(tree, ())
    return scopes


def _ruff_findings(path: str, source: bytes) -> Iterator[Finding]:
    try:
        source.decode("utf-8")
    except UnicodeDecodeError:
        yield Finding(1, "E999", "Source file is not valid UTF-8.")
        return

    rules = RUFF_RULES if path.startswith("verl_omni/") else TEST_RUFF_RULES
    if path.startswith("verl_omni/") and not path.startswith("verl_omni/utils/reward_score/"):
        rules += ",PLW0603"
    try:
        lint = subprocess.run(
            [
                "ruff",
                "check",
                "--no-cache",
                "--isolated",
                "--ignore-noqa",
                "--target-version=py311",
                "--config",
                "lint.mccabe.max-complexity=15",
                "--select",
                rules,
                "--output-format=json",
                "--stdin-filename",
                path,
                "-",
            ],
            input=source,
            stdout=subprocess.PIPE,
            check=False,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(
            "ruff executable not found on PATH; install ruff==0.12.2 or run via uv --with ruff==0.12.2."
        ) from exc
    if lint.returncode not in (0, 1):
        lint.check_returncode()
    for item in json.loads(lint.stdout):
        yield Finding(item["location"]["row"], item["code"] or "E999", item["message"])


def _findings(path: str, source: bytes) -> list[Finding]:
    hygiene = [Finding(*finding) for finding in example_findings(path, source)]
    if not path.endswith(".py"):
        hygiene.extend(Finding(*finding) for finding in comment_findings(path, source))
        return hygiene
    try:
        tree = ast.parse(source, filename=path)
        if path.startswith("examples/"):
            compile(tree, path, "exec")
    except SyntaxError as error:
        return [Finding(error.lineno or 1, "E999", error.msg)]

    findings = hygiene + [Finding(*finding) for finding in python_findings(path, tree)]
    findings.extend(Finding(*finding) for finding in comment_findings(path, source, tree=tree))
    if path.startswith(("verl_omni/", "tests/")):
        findings.extend(_ruff_findings(path, source))
    if not findings:
        return []
    scopes = _scopes(tree)
    return [finding._replace(scope=scopes.get(finding.line, ())) for finding in findings]


def _ls_tree_blobs(snapshot: str, directory: str, root: str | None = None) -> set[str]:
    raw = _git("ls-tree", "-r", "-z", snapshot, "--", f":(top){directory}", root=root)
    paths: set[str] = set()
    for entry in os.fsdecode(raw).split("\0")[:-1]:
        meta, path = entry.split("\t", 1)
        if meta.split()[0].startswith("100"):
            paths.add(path)
    return paths


def _collect_module_imports(
    statements: list[ast.stmt], imports: set[str], package: str = "verl_omni.pipelines"
) -> None:
    max_level = len(package.split("."))
    for node in statements:
        if isinstance(node, ast.Import):
            imports.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level <= max_level:
            parent = resolve_name("." * node.level + (node.module or ""), package)
            imports.add(parent)
            imports.update(f"{parent}.{alias.name}" for alias in node.names)
        elif isinstance(node, ast.Try | ast.TryStar):
            _collect_module_imports(node.body, imports, package=package)
            _collect_module_imports(node.orelse, imports, package=package)
            _collect_module_imports(node.finalbody, imports, package=package)


def _defines_registered_adapter(source: bytes) -> bool:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return False
    return any(
        isinstance(node, ast.ClassDef)
        and any(
            isinstance(dec, ast.Call) and isinstance(dec.func, ast.Attribute) and dec.func.attr == "register"
            for dec in node.decorator_list
        )
        for node in tree.body
    )


def _pipeline_findings(snapshot: str, root: str | None = None) -> Iterator[tuple[str, Finding]]:
    names = _ls_tree_blobs(snapshot, "verl_omni/pipelines/", root=root)
    entrypoint = "verl_omni/pipelines/__init__.py"
    if entrypoint not in names and not any(path.endswith("/__init__.py") for path in names):
        return
    packages = {
        PurePosixPath(path).parts[2] for path in names if len(PurePosixPath(path).parts) >= 4 and path.endswith(".py")
    } - SHARED_PIPELINE_MODULES
    if not packages:
        return
    try:
        tree = (
            ast.parse(_git("show", f"{snapshot}:{entrypoint}", root=root))
            if entrypoint in names
            else ast.Module(body=[])
        )
    except SyntaxError:
        return
    imports: set[str] = set()
    _collect_module_imports(tree.body, imports)
    for package in sorted(packages):
        module = f"verl_omni.pipelines.{package}"
        if not any(imported == module or imported.startswith(module + ".") for imported in imports):
            yield (
                f"verl_omni/pipelines/{package}/__init__.py",
                Finding(
                    1,
                    "VO010",
                    f"Import and re-export {module} (e.g. via __all__) in {entrypoint} so its adapters can register.",
                ),
            )
        pkg_prefix = f"verl_omni/pipelines/{package}/"
        pkg_init = f"{pkg_prefix}__init__.py"
        adapter_mods = [
            path
            for path in sorted(names)
            if path.startswith(pkg_prefix)
            and path != pkg_init
            and path.endswith(".py")
            and _defines_registered_adapter(_git("show", f"{snapshot}:{path}", root=root))
        ]
        if not adapter_mods:
            continue
        try:
            pkg_tree = (
                ast.parse(_git("show", f"{snapshot}:{pkg_init}", root=root))
                if pkg_init in names
                else ast.Module(body=[])
            )
        except SyntaxError:
            continue
        pkg_imports: set[str] = set()
        _collect_module_imports(pkg_tree.body, pkg_imports, package=module)
        for mod_path in adapter_mods:
            mod_fqn = ".".join(PurePosixPath(mod_path).with_suffix("").parts)
            if not any(imp == mod_fqn or imp.startswith(mod_fqn + ".") for imp in pkg_imports):
                yield (
                    mod_path,
                    Finding(
                        1,
                        "VO010",
                        f"Import {PurePosixPath(mod_path).stem} in {pkg_init} "
                        "so its registered adapter loads at pipeline import time.",
                    ),
                )


def _example_variant_findings(snapshot: str, root: str | None = None) -> Iterator[tuple[str, str, Finding]]:
    names = _ls_tree_blobs(snapshot, "examples/", root=root)
    for path in sorted(names):
        path_obj = PurePosixPath(path)
        match = ACCEL_VARIANT_SCRIPT.match(path_obj.name)
        if not match:
            continue
        base_name = match.group(1) + (match.group(2) or "") + ".sh"
        base_path = str(path_obj.parent / base_name)
        if base_path not in names:
            continue
        source = _git("show", f"{snapshot}:{path}", root=root)
        if not delegates_to_base_script(source, base_name):
            yield (
                path,
                base_path,
                Finding(
                    1,
                    "EX009",
                    f"Reuse sibling GPU recipe '{base_name}' via 'exec bash \"$SCRIPT_DIR/{base_name}\" ... \"$@\"' "
                    "instead of duplicating it.",
                ),
            )


def _dead_function_kind(node: ast.stmt, exported: set[str] | None) -> str | None:
    if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) or node.decorator_list:
        return None
    name = node.name
    if (name.startswith("__") and name.endswith("__")) or name == "main":
        return None
    if name.startswith("_"):
        return "private"
    if exported is not None and name not in exported:
        return "unexported"
    return None


def _is_symbol_referenced_in_module(tree: ast.Module, owner: ast.AST, name: str) -> bool:
    word_re = re.compile(rf"\b{re.escape(name)}\b")
    for stmt in tree.body:
        if stmt is owner:
            continue
        for sub in ast.walk(stmt):
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load) and sub.id == name:
                return True
            if isinstance(sub, ast.Attribute) and sub.attr == name:
                return True
            if isinstance(sub, ast.Constant) and isinstance(sub.value, str) and word_re.search(sub.value):
                return True
    return False


def _dead_function_candidates(source: bytes) -> list[tuple[int, str, str]]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    if not isinstance(tree, ast.Module):
        return []
    exported = _static_exports(tree)
    candidates: list[tuple[int, str, str]] = []
    for node in tree.body:
        kind = _dead_function_kind(node, exported)
        if kind is not None and not _is_symbol_referenced_in_module(tree, node, node.name):
            candidates.append((node.lineno, node.name, kind))
    return candidates


def _has_external_reference(snapshot: str, own_path: str, name: str, root: str | None = None) -> bool:
    target_root = root or _repo_root()
    result = subprocess.run(
        ["git", "-C", target_root, "grep", "-I", "-F", "-w", "-l", "-z", "-e", name, snapshot],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    if result.returncode not in (0, 1):
        result.check_returncode()
    if result.returncode == 1 or not result.stdout:
        return False
    prefix = f"{snapshot}:"
    for entry in os.fsdecode(result.stdout).split("\0")[:-1]:
        rel = entry.removeprefix(prefix) if entry.startswith(prefix) else entry.split(":", 1)[-1]
        if rel != own_path and not rel.startswith(_VO019_NON_CALLER_PREFIXES):
            return True
    return False


def _dead_function_findings(
    ancestor: str,
    head: str,
    changed: list[tuple[str | None, str]],
    root: str | None = None,
) -> Iterator[tuple[str, Finding]]:
    for previous, path in changed:
        if not (path.startswith("verl_omni/") and path.endswith(".py") and not path.endswith("/__init__.py")):
            continue
        head_candidates = _dead_function_candidates(_git("show", f"{head}:{path}", root=root))
        if not head_candidates:
            continue
        old_keys: set[tuple[str, str]] | None = None
        for lineno, name, kind in head_candidates:
            if _has_external_reference(head, path, name, root=root):
                continue
            if previous is not None:
                if old_keys is None:
                    old_source = _git("show", f"{ancestor}:{previous}", root=root)
                    old_keys = {
                        (old_name, old_kind) for _ln, old_name, old_kind in _dead_function_candidates(old_source)
                    }
                if (name, kind) in old_keys and not _has_external_reference(ancestor, previous, name, root=root):
                    continue
            message = (
                f"Remove unused private function '{name}' or wire it into a caller."
                if kind == "private"
                else f"Remove unused unexported function '{name}', call it, or export it in __all__."
            )
            yield path, Finding(lineno, "VO019", message)


_FILE_LEVEL_EX001_MESSAGES = frozenset(
    {
        "Use LF (Unix) line endings in example shell scripts.",
        "Save example shell scripts and YAML as UTF-8 text.",
        "Shell syntax check timed out.",
    }
)


def _tree_object_id(snapshot: str, subpath: str, root: str | None = None) -> str | None:
    target_root = root or _repo_root()
    result = subprocess.run(
        ["git", "-C", target_root, "rev-parse", "--quiet", "--verify", f"{snapshot}:{subpath}"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def _changed_paths(ancestor: str, head: str, root: str | None = None) -> list[str]:
    raw = _git("diff", "--name-only", "--no-renames", "-z", ancestor, head, root=root)
    return [path for path in os.fsdecode(raw).split("\0") if path]


def _dependency_tables(revision: str, root: str | None) -> tuple | None:
    """Return pyproject.toml's dependency tables at a revision, or None when the file is absent or unparsable."""
    try:
        data = tomllib.loads(_git("show", f"{revision}:{PYPROJECT}", root=root).decode("utf-8"))
    except (subprocess.CalledProcessError, UnicodeDecodeError, tomllib.TOMLDecodeError):
        return None
    tables = []
    for keys in DEPENDENCY_TABLES:
        table: object = data
        for key in keys:
            table = table.get(key) if isinstance(table, dict) else None
        tables.append(table)
    return tuple(tables)


def _pinned_members(entry: object) -> set[str]:
    """Return the version-pinned requirements of a dependency list — specifier or direct reference — without markers.

    A specifier requirement drops its environment marker at the first ``;``. A direct reference keeps its
    whole text: a ``;`` there can belong to the URL, and a marker change on a reference is rare enough to
    count as a change.
    """
    pinned = set()
    for member in entry if isinstance(entry, list) else []:
        requirement = member.strip() if isinstance(member, str) else ""
        head, _, _tail = requirement.partition(";")
        requirement = head if "@" not in head else requirement
        requirement = re.sub(r"\s+", "", requirement)
        if _PINNED_MEMBER_RE.match(requirement):
            pinned.add(requirement)
    return pinned


def _named_table_changed(before: tuple, after: tuple, index: int) -> bool:
    """True when an entry present in both revisions of a named dependency table changes a pinned member.

    Adding or removing an unpinned member of an existing extra or group is the feature's own dependency
    set; only a changed version specifier or direct reference makes the PR a pin bump.
    """
    before_table = before[index] if isinstance(before[index], dict) else {}
    after_table = after[index] if isinstance(after[index], dict) else {}
    return any(
        _pinned_members(before_table[name]) != _pinned_members(after_table[name])
        for name in set(before_table) & set(after_table)
    )


def _dependencies_changed(ancestor: str, head: str, root: str | None) -> bool:
    """True when a dependency table differs; lint and tool configuration changes do not count.

    A new or removed optional-dependency extra or dependency group is a feature's own dependency set, not a
    pin bump: those tables are compared over the entries present in both revisions, so a version change
    inside an existing entry still counts next to an added or removed one.
    """
    before = _dependency_tables(ancestor, root)
    if before is None:
        return True
    after = _dependency_tables(head, root)
    if after is None:
        return False
    if any(_named_table_changed(before, after, index) for index in _NAMED_TABLE_INDEXES):
        return True
    before = tuple(None if index in _NAMED_TABLE_INDEXES else table for index, table in enumerate(before))
    after = tuple(None if index in _NAMED_TABLE_INDEXES else table for index, table in enumerate(after))
    return before != after


def title_parts(title: str | None) -> tuple[frozenset[str], str]:
    """Return the lower-cased module set and type of a ``[{modules}] {type}:`` title, or empty values."""
    core = re.sub(r"^\[\d/[\dNn]\]\s*", "", (title or "").strip(), count=1, flags=re.IGNORECASE)
    core = re.sub(r"^\[BREAKING\]\s*", "", core, count=1, flags=re.IGNORECASE)
    match = _TITLE_CORE_RE.match(core)
    if match is None:
        return frozenset(), ""
    return frozenset(re.findall(r"[a-z_]+", match.group("modules").lower())), match.group("type").lower()


def is_refactor(title: str | None) -> bool:
    """True when a PR title's type is ``refactor``; such a PR lands atomically like a pin bump."""
    return title_parts(title)[1] == "refactor"


def is_exempt_pr(ancestor: str, head: str, root: str | None = None, title: str | None = None) -> bool:
    """True for a pin bump or a ``refactor`` PR: the split and scope rules do not apply to it."""
    if is_pin_bump(ancestor, head, root=root):
        return True
    return is_refactor(title if title is not None else os.environ.get(PR_TITLE_ENV))


def is_pin_bump(ancestor: str, head: str, root: str | None = None) -> bool:
    """True when the PR touches a dependency pin; such a PR lands atomically."""
    paths = _changed_paths(ancestor, head, root=root)
    if any(fnmatch(path, pattern) for path in paths for pattern in PIN_FILE_PATTERNS):
        return True
    return PYPROJECT in paths and _dependencies_changed(ancestor, head, root)


def _moved_lines(old_source: bytes, new_source: bytes) -> tuple[int, int, int]:
    """Return the counts of added, deleted and moved statements between two sources.

    Lines are compared stripped, so a re-indentation is not a move; the same statement appearing at
    another position is.
    """
    old_lines = [line.strip() for line in old_source.decode("utf-8", errors="replace").splitlines() if line.strip()]
    new_lines = [line.strip() for line in new_source.decode("utf-8", errors="replace").splitlines() if line.strip()]
    added: list[str] = []
    deleted: list[str] = []
    matcher = SequenceMatcher(None, old_lines, new_lines, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag in {"replace", "delete"}:
            deleted.extend(old_lines[i1:i2])
        if tag in {"replace", "insert"}:
            added.extend(new_lines[j1:j2])
    deleted_counts = Counter(deleted)
    moved = sum(min(count, deleted_counts[line]) for line, count in Counter(added).items())
    return len(added), len(deleted), moved


def _numstat(
    ancestor: str,
    head: str,
    paths: tuple[str, ...] = (),
    find_renames: bool = False,
    root: str | None = None,
    binary_paths: set[str] | None = None,
) -> dict[str, int]:
    """Return changed-line counts per head path, collecting Git-classified binaries into ``binary_paths``.

    A binary counts nothing and a rename keeps its new path.
    """
    raw = _git(
        "diff",
        "--numstat",
        "--find-renames" if find_renames else "--no-renames",
        "-z",
        ancestor,
        head,
        "--",
        *paths,
        root=root,
    )
    fields = iter(os.fsdecode(raw).split("\0"))
    totals: dict[str, int] = {}
    for field in fields:
        if not field:
            continue
        added, deleted, path = field.split("\t", 2)
        if not path:
            next(fields)
            path = next(fields)
        if added == "-" or deleted == "-":
            if binary_paths is not None:
                binary_paths.add(path)
        else:
            totals[path] = int(added) + int(deleted)
    return totals


def _worker_numstat(ancestor: str, head: str, root: str | None = None) -> dict[str, int]:
    return _numstat(ancestor, head, WORKER_FILES, root=root)


def _worker_scope_findings(
    ancestor: str,
    head: str,
    changed: list[tuple[str | None, str]],
    paths: list[str],
    root: str | None = None,
) -> Iterator[tuple[str, Finding]]:
    """Yield the diff-shape rules that keep algorithm PRs out of the shared engine worker."""
    touched = [path for path in paths if path in WORKER_FILES]
    if not touched:
        return
    renamed_workers = {path for previous, path in changed if previous in WORKER_FILES and path not in WORKER_FILES}
    bundled = any(
        path.startswith("verl_omni/") and path not in WORKER_FILES and path not in renamed_workers for path in paths
    )
    adapters = _adapter_paths(paths)
    for path in touched:
        if adapters:
            yield (
                path,
                Finding(
                    1,
                    "VO023",
                    "An algorithm or model PR does not edit the shared engine worker: land the generic worker "
                    "interface first (opt-in flag, engine-declared capability, default path unchanged), then build "
                    "the algorithm on it.",
                ),
            )
    if not bundled:
        return
    for previous, path in changed:
        if previous is None or path not in WORKER_FILES:
            continue
        added, deleted, moved = _moved_lines(
            _git("show", f"{ancestor}:{previous}", root=root), _git("show", f"{head}:{path}", root=root)
        )
        if moved >= _MOVED_LINE_MINIMUM and 10 * moved >= 3 * (added + deleted):
            yield (
                path,
                Finding(
                    1,
                    "VO025",
                    "The shared engine worker diff is mostly moved lines: land refactors of the shared worker in "
                    "their own PR so the real change stays visible.",
                ),
            )
    totals = _worker_numstat(ancestor, head, root=root)
    if sum(totals.values()) > WORKER_DIFF_BUDGET:
        yield (
            max(totals, key=totals.get),
            Finding(
                1,
                "VO026",
                "A large shared-engine-worker change travels alone: keep this PR to the worker interface and its "
                "tests; the mechanism and its callers land in follow-up PRs.",
            ),
        )


def _baseline_key(finding: Finding) -> tuple[str, str, tuple[str, ...]]:
    return (finding.code, _LINE_NUMBER_RE.sub("line <N>", finding.message), finding.scope)


def _is_file_level_finding(finding: Finding) -> bool:
    if finding.line != 1:
        return False
    if finding.code in {"EX004", "EX005", "VO007"}:
        return True
    if finding.code == "EX002":
        return finding.message.startswith("Forward caller")
    if finding.code == "EX006":
        return ".venv/bin/python" not in finding.message
    if finding.code == "EX001":
        return finding.message in _FILE_LEVEL_EX001_MESSAGES
    return finding.code == "E999" and finding.message == "Source file is not valid UTF-8."


def _equal_line_ids(old_source: bytes, new_source: bytes) -> tuple[dict[int, int], dict[int, int]]:
    old_ids: dict[int, int] = {}
    new_ids: dict[int, int] = {}
    pair_id = 0
    matcher = SequenceMatcher(None, old_source.splitlines(), new_source.splitlines(), autojunk=False)
    for tag, i1, i2, j1, _j2 in matcher.get_opcodes():
        if tag != "equal":
            continue
        for offset in range(i2 - i1):
            pair_id += 1
            old_ids[i1 + offset + 1] = pair_id
            new_ids[j1 + offset + 1] = pair_id
    return old_ids, new_ids


def _scoped_baseline_key(finding: Finding, equal_ids: dict[int, int] | None, side: str) -> tuple[object, ...]:
    base = _baseline_key(finding)
    if finding.scope or _is_file_level_finding(finding) or equal_ids is None:
        return base
    pair_id = equal_ids.get(finding.line)
    location = ("eq", pair_id) if pair_id is not None else (side, finding.line)
    return (*base, location)


def _new_file_findings(
    ancestor: str,
    head: str,
    previous: str | None,
    path: str,
    root: str | None = None,
) -> Iterator[tuple[str, Finding]]:
    source = _git("show", f"{head}:{path}", root=root)
    current = _findings(path, source)
    if not current:
        return
    if not previous:
        for finding in current:
            yield path, finding
        return
    old_source = _git("show", f"{ancestor}:{previous}", root=root)
    needs_line_map = any(not finding.scope and not _is_file_level_finding(finding) for finding in current)
    old_ids, new_ids = _equal_line_ids(old_source, source) if needs_line_map else (None, None)
    baseline = Counter(_scoped_baseline_key(finding, old_ids, "old") for finding in _findings(previous, old_source))
    for finding in current:
        key = _scoped_baseline_key(finding, new_ids, "new")
        if baseline[key]:
            baseline[key] -= 1
        else:
            yield path, finding


def _adapter_paths(paths: list[str]) -> list[str]:
    """Return the changed files inside pipeline packages that hold model or algorithm adapters."""
    return [
        path
        for path in paths
        if path.startswith("verl_omni/pipelines/")
        and len(PurePosixPath(path).parts) > 3
        and PurePosixPath(path).parts[2] not in SHARED_PIPELINE_MODULES
    ]


def _exempt_config_module(path: str, head: str, root: str | None = None) -> bool:
    """True when a path under a config directory holds dataclasses and re-exports only.

    YAML is exempt as is. A ``.py`` module stays exempt while it defines no top-level ``def``: a free
    function under a config directory is shared logic and rides in its own PR. A deleted module is core.
    """
    if path.endswith((".yaml", ".yml")):
        return True
    if not path.endswith(".py") or _tree_object_id(head, path, root=root) is None:
        return False
    try:
        tree = ast.parse(_git("show", f"{head}:{path}", root=root))
    except SyntaxError:
        return False
    return not any(isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) for node in tree.body)


def _pr_scope_findings(head: str, paths: list[str], root: str | None = None) -> Iterator[tuple[str, Finding]]:
    """Yield the rules that keep backend engines, adapters and the shared core in separate PRs."""
    backend_files = [path for path in paths if path.startswith(ENGINE_BACKEND_PREFIXES)]
    if len({PurePosixPath(path).parts[3] for path in backend_files}) >= 2:
        for path in backend_files:
            yield (
                path,
                Finding(
                    1,
                    "VO027",
                    "Backend engines are decoupled: a PR edits at most one of workers/engine/{fsdp, megatron, "
                    "veomni}. Put what they share in a shared engine module or a DiffusionModelBase hook and land "
                    "that in its own PR; a change that must span backends is a refactor PR with an RFC.",
                ),
            )
    adapters = _adapter_paths(paths)
    if not adapters:
        return
    core_files = [
        path
        for path in paths
        if path.startswith(CORE_DIRECTORIES)
        and path not in SHARED_CORE_EXEMPT_FILES
        and not (path.startswith(SHARED_CORE_EXEMPT_PREFIXES) and _exempt_config_module(path, head, root=root))
    ]
    for path in core_files:
        yield (
            path,
            Finding(
                1,
                "VO028",
                "A model or algorithm PR edits its adapter package without the shared core: land the core "
                "change first as its own generic, default-off PR that names the models and algorithms exercising "
                "it, then build the adapter on it.",
            ),
        )


def _pr_shape_findings(
    ancestor: str, head: str, exempt: bool, root: str | None = None
) -> Iterator[tuple[str, Finding]]:
    """Yield the rules every PR shape obeys: no committed binary assets, a bounded diff."""
    binaries: set[str] = set()
    totals = _numstat(ancestor, head, (), find_renames=True, root=root, binary_paths=binaries)
    present = _git("diff", "--name-only", "--no-renames", "--diff-filter=d", "-z", ancestor, head, root=root)
    for path in os.fsdecode(present).split("\0"):
        if not path or path.startswith(BINARY_ASSET_ALLOWLIST):
            continue
        if path in binaries or PurePosixPath(path).suffix.lower() in BINARY_SUFFIXES:
            yield (
                path,
                Finding(
                    1,
                    "EX003",
                    "Keep figures, videos, arrays and weights in PR evidence — attach them with gh pr comment --attach "
                    "or in the web UI — instead of committing them.",
                ),
            )
    if exempt:
        return
    if sum(totals.values()) > PR_LINE_BUDGET:
        yield (
            max(totals, key=totals.get),
            Finding(
                1,
                "VO029",
                f"A PR changes at most {PR_LINE_BUDGET} lines: split along the tests, recipe or tooling seam; each "
                "[N/N] member stays under the cap.",
            ),
        )


def _new_findings(ancestor: str, head: str, root: str | None = None) -> Iterator[tuple[str, Finding]]:
    changed = list(_changed_files(ancestor, head, root=root))
    for previous, path in changed:
        yield from _new_file_findings(ancestor, head, previous, path, root=root)
    if _tree_object_id(ancestor, "verl_omni/pipelines", root=root) != _tree_object_id(
        head, "verl_omni/pipelines", root=root
    ):
        legacy_pipelines = set(_pipeline_findings(ancestor, root=root))
        for diagnostic in _pipeline_findings(head, root=root):
            if diagnostic not in legacy_pipelines:
                yield diagnostic
    if _tree_object_id(ancestor, "examples", root=root) != _tree_object_id(head, "examples", root=root):
        changed_head_paths = {path for _previous, path in changed}
        rename_map = {path: previous for previous, path in changed if previous and previous != path}
        legacy_variant_paths = {path for path, _base_path, _finding in _example_variant_findings(ancestor, root=root)}
        for path, base_path, finding in _example_variant_findings(head, root=root):
            if (
                path in legacy_variant_paths
                or rename_map.get(path) in legacy_variant_paths
                or (path not in changed_head_paths and base_path not in changed_head_paths)
            ):
                continue
            yield path, finding
    yield from _dead_function_findings(ancestor, head, changed, root=root)
    paths = _changed_paths(ancestor, head, root=root)
    exempt = is_exempt_pr(ancestor, head, root=root)
    yield from _pr_shape_findings(ancestor, head, exempt, root=root)
    if exempt:
        return
    if any(path in WORKER_FILES for path in paths):
        yield from _worker_scope_findings(ancestor, head, changed, paths, root=root)
    yield from _pr_scope_findings(head, paths, root=root)


def main() -> int:
    """Check staged or PR source without importing it or loading its lint configuration."""
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("base", nargs="?")
    parser.add_argument("head", nargs="?")
    args = parser.parse_args()
    base = args.base or os.environ.get("PRE_COMMIT_FROM_REF")
    head = args.head or os.environ.get("PRE_COMMIT_TO_REF")
    if bool(base) != bool(head):
        parser.error("provide both base and head, or neither to check staged changes")
    root = _repo_root()
    if base and head:
        ancestor = _git("merge-base", base, head, root=root).decode("ascii").strip()
    else:
        head_rev = subprocess.run(
            ["git", "-C", root, "rev-parse", "--verify", "--quiet", "HEAD"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            check=False,
        )
        ancestor = head_rev.stdout.strip() if head_rev.returncode == 0 else _EMPTY_TREE_SHA
        head = _git("write-tree", root=root).decode("ascii").strip()
    findings = list(_new_findings(ancestor, head, root=root))
    for path, finding in findings:
        print(f"{path!r}:{finding.line}: {finding.code} {finding.message!r}")
    if not findings:
        print("No new code findings.")
    return int(bool(findings))


if __name__ == "__main__":
    raise SystemExit(main())
