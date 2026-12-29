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

"""Verify Ruff rules and the combined checker on real PR diffs."""

import ast
import os
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest
from check_ast_rules import findings as ast_findings
from check_comments import findings as comment_findings
from check_example_recipes import ACCEL_VARIANT_SCRIPT, delegates_to_base_script
from check_example_recipes import findings as example_findings
from check_module_globals import _active_snapshot_candidates
from check_module_globals import file_findings as module_global_file_findings
from check_pr_lint import (
    _EMPTY_TREE_SHA,
    PR_LINE_BUDGET,
    _dead_function_candidates,
    _has_external_reference,
    _pr_shape_findings,
    _ruff_findings,
)

CHECKER = Path(__file__).with_name("check_pr_lint.py").resolve()
CORE_PATH = "verl_omni/trainer/diffusion/example.py"
SHARED_IMPORT = "from verl_omni.pipelines.model_base import DiffusionModelBase"
ADAPTER_IMPORT = "from verl_omni.pipelines.qwen_image_flow_grpo import QwenImage"
QWEN_ROLLOUT = "verl_omni/pipelines/qwen_image_dpo/vllm_omni_rollout_adapter.py"
SDE_HELPER = "verl_omni/pipelines/example/common.py"
REQUEST_SEED = "generator.manual_seed(hash(request.request_id))\n"
MASK_LENGTH = "txt_seq_lens = prompt_embeds_mask.sum(dim=1).tolist()\n"
SMOKE_PATH = "tests/workers/test_example.py"
WORKER_PATH = "verl_omni/workers/engine_workers.py"
OMNI_WORKER_PATH = "verl_omni/workers/omni_engine_workers.py"
ALGORITHM_PIPELINE = "verl_omni/pipelines/dpo_demo/adapter.py"
MECHANISM_PATH = "verl_omni/trainer/example.py"
FSDP_ENGINE_PATH = "verl_omni/workers/engine/fsdp/diffusers_impl.py"
VEOMNI_ENGINE_PATH = "verl_omni/workers/engine/veomni/diffusion_impl.py"
MEGATRON_ENGINE_PATH = "verl_omni/workers/engine/megatron/omni_impl.py"
SHARED_ENGINE_PATH = "verl_omni/workers/engine/lora_export.py"
PIN_FILE = ".github/verl_pin.txt"
BASE_WORKER = b"def run():\n    pass\n"
WORKER_EDIT = BASE_WORKER + b"\n\ndef capability():\n    return True\n"


def _numbered_block(name: str, size: int) -> bytes:
    lines = [f"def {name}():", f"    {name}_value = 0"]
    lines += [f"    {name}_value += {index}" for index in range(1, size - 2)]
    lines.append(f"    return {name}_value")
    return ("\n".join(lines) + "\n").encode()


ALPHA, BETA = _numbered_block("alpha", 10), _numbered_block("beta", 10)


def _git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def _commit(repo: Path) -> str:
    _git(repo, "add", "--all")
    _git(repo, "-c", "user.name=CI Test", "-c", "user.email=ci@example.invalid", "commit", "-qm", "fixture")
    return _git(repo, "rev-parse", "HEAD")


def _run_checker(
    repo: Path, base: str, head: str, extra_env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "PR_TITLE": "", **(extra_env or {})}
    return subprocess.run([sys.executable, str(CHECKER), base, head], cwd=repo, capture_output=True, text=True, env=env)


def _worker_pr(repo: Path, base_worker: bytes, head_worker: bytes, companions: dict[str, bytes]) -> tuple[str, str]:
    """Commit the base worker, then the head worker plus companion files; return (base, head)."""
    _git(repo, "init", "-q")
    worker = repo / WORKER_PATH
    worker.parent.mkdir(parents=True, exist_ok=True)
    worker.write_bytes(base_worker)
    base = _commit(repo)
    worker.write_bytes(head_worker)
    for name, content in companions.items():
        target = repo / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    return base, _commit(repo)


def _write_files(repo: Path, files: dict[str, bytes]) -> None:
    for name, source in files.items():
        target = repo / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source)


def _scope_pr(
    repo: Path, files: dict[str, bytes], changes: dict[str, bytes], remove: tuple[str, ...] = ()
) -> tuple[str, str]:
    """Commit ``files`` as the base, then ``changes`` on top with ``remove`` deleted; return (base, head)."""
    _git(repo, "init", "-q")
    _write_files(repo, files)
    base = _commit(repo)
    _write_files(repo, changes)
    for name in remove:
        (repo / name).unlink()
    return base, _commit(repo)


def _reported_codes(stdout: str, code: str) -> set[str]:
    return {line.split("'")[1] for line in stdout.splitlines() if f" {code} " in line}


def _staged_env() -> dict[str, str]:
    return {key: value for key, value in os.environ.items() if key not in {"PRE_COMMIT_FROM_REF", "PRE_COMMIT_TO_REF"}}


def _branching_function(branches: int) -> str:
    body = "".join(f"    if number == {index}:\n        return {index}\n" for index in range(branches))
    return f"\ndef dispatch(number):\n{body}    return -1\n"


@pytest.mark.skipif(shutil.which("ruff") is None, reason="The CI check policy workflow supplies pinned Ruff.")
@pytest.mark.parametrize(
    ("base_source", "head_source", "expected_codes"),
    [
        ("import os\n", "\nimport os\n", set()),
        ("import os\n", "import os\nimport sys  # noqa: F401\n", {"F401"}),
        ("", f"{ADAPTER_IMPORT}\n", {"VO001", "F401"}),
        ("", f"{SHARED_IMPORT}\n\nTRAINER_BASE = DiffusionModelBase\n", set()),
        ("", _branching_function(15), {"C901"}),
        (_branching_function(15), _branching_function(16), {"C901"}),
        (
            "def first():\n    unused = 1\n\ndef second():\n    return 2\n",
            "def first():\n    return 1\n\ndef second():\n    unused = 1\n    return 2\n",
            {"F841"},
        ),
        ("", "def invalid(\n", {"E999"}),
        ("", "try:\n    setup()\nexcept Exception:\n    pass\n", {"S110"}),
        ("", "for item in items:\n    try:\n        setup(item)\n    except Exception:\n        continue\n", {"S112"}),
        ("", "try:\n    cleanup()\nexcept FileNotFoundError:\n    pass\n", set()),
        ("", "try:\n    setup()\nexcept Exception:\n    raise\n", set()),
    ],
)
def test_combined_checker_compares_base_and_head(
    tmp_path: Path, base_source: str, head_source: str, expected_codes: set[str]
) -> None:
    _git(tmp_path, "init", "-q")
    source_path = tmp_path / CORE_PATH
    source_path.parent.mkdir(parents=True)
    source_path.write_text(base_source, encoding="utf-8")
    base = _commit(tmp_path)
    source_path.write_text(head_source, encoding="utf-8")
    (tmp_path / "ruff.toml").write_text('[lint]\nignore = ["F401", "C901"]\n', encoding="utf-8")
    head = _commit(tmp_path)
    result = subprocess.run([sys.executable, str(CHECKER), base, head], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == int(bool(expected_codes)), result.stdout + result.stderr
    assert {line.split()[1] for line in result.stdout.splitlines() if CORE_PATH in line} == expected_codes


@pytest.mark.skipif(shutil.which("ruff") is None, reason="The CI check policy workflow supplies pinned Ruff.")
def test_check_without_refs_reads_the_index_not_the_worktree(tmp_path: Path) -> None:
    _git(tmp_path, "init", "-q")
    source_path = tmp_path / CORE_PATH
    source_path.parent.mkdir(parents=True)
    source_path.write_text("", encoding="utf-8")
    _commit(tmp_path)
    source_path.write_text("import os\n", encoding="utf-8")
    _git(tmp_path, "add", CORE_PATH)
    source_path.write_text("", encoding="utf-8")
    result = subprocess.run(
        [sys.executable, str(CHECKER)], cwd=tmp_path, env=_staged_env(), capture_output=True, text=True
    )
    assert result.returncode == 1, result.stdout + result.stderr
    assert "F401" in result.stdout


@pytest.mark.skipif(shutil.which("ruff") is None, reason="The CI check policy workflow supplies pinned Ruff.")
def test_rollout_findings_are_independent_across_changed_files(tmp_path: Path) -> None:
    _git(tmp_path, "init", "-q")
    legacy = tmp_path / QWEN_ROLLOUT.replace("qwen_image_dpo", "qwen_image_diffusion_nft")
    legacy.parent.mkdir(parents=True)
    legacy.write_text(MASK_LENGTH, encoding="utf-8")
    base = _commit(tmp_path)

    rollout = tmp_path / QWEN_ROLLOUT
    helper = tmp_path / SDE_HELPER
    for target, source in ((rollout, MASK_LENGTH), (helper, REQUEST_SEED)):
        target.parent.mkdir(parents=True)
        target.write_text(source, encoding="utf-8")
    legacy.write_text(f"\n{MASK_LENGTH}", encoding="utf-8")

    for expected, target, fix in (
        ({(SDE_HELPER, "VO004"), (QWEN_ROLLOUT, "VO005")}, helper, "generator.manual_seed(window_seed)\n"),
        ({(QWEN_ROLLOUT, "VO005")}, rollout, "txt_seq_lens = txt_seq_lens_from_embeds(prompt_embeds)\n"),
        (set(), None, ""),
    ):
        head = _commit(tmp_path)
        result = subprocess.run(
            [sys.executable, str(CHECKER), base, head], cwd=tmp_path, capture_output=True, text=True
        )
        assert result.returncode == int(bool(expected)), result.stdout + result.stderr
        findings = [line.split(maxsplit=2) for line in result.stdout.splitlines() if line.startswith("'")]
        assert {(location.split("'")[1], code) for location, code, _message in findings} == expected
        if target is not None:
            target.write_text(fix, encoding="utf-8")


@pytest.mark.skipif(shutil.which("ruff") is None, reason="The CI check policy workflow supplies pinned Ruff.")
def test_ci_lint_applies_distinct_rules_to_production_and_test_files(tmp_path: Path) -> None:
    _git(tmp_path, "init", "-q")
    smoke_path = "tests/workers/test_example_cpu.py"
    smoke = tmp_path / smoke_path
    smoke.parent.mkdir(parents=True)
    smoke.with_name("test_example_on_cpu.py").write_text("", encoding="utf-8")
    base = _commit(tmp_path)
    production = tmp_path / CORE_PATH
    production.parent.mkdir(parents=True)
    production.write_text("try:\n    setup()\nexcept Exception:\n    pass\n", encoding="utf-8")
    smoke.write_text('import os\nimport pytest\n\nif __name__ == "__main__":\n    pytest.main()\n', encoding="utf-8")
    head = _commit(tmp_path)
    result = subprocess.run([sys.executable, str(CHECKER), base, head], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 1, result.stdout + result.stderr
    assert f"'{CORE_PATH}':3: S110" in result.stdout
    assert f"'{smoke_path}':5: VO006" in result.stdout
    assert f"'{smoke_path}':1: VO007" in result.stdout
    assert "F401" not in result.stdout


@pytest.mark.skipif(shutil.which("ruff") is None, reason="The CI workflow supplies pinned Ruff.")
@pytest.mark.parametrize(
    ("source", "code"),
    [
        ("try:\n    work()\nexcept:\n    recover()\n", "E722"),
        ("def append(items=[]):\n    return items\n", "B006"),
        ("def work():\n    try:\n        risky()\n    finally:\n        return 1\n", "B012"),
        ("def work():\n    123\n", "B018"),
        ("callbacks = []\nfor number in range(3):\n    callbacks.append(lambda: number)\n", "B023"),
        ('__all__ = ["missing"]\n', "F822"),
        ('__all__ = ["missing", 3]\n', "PLE0604"),
        ('__all__ = "missing"\n', "PLE0605"),
        ("class Example:\n    def __init__(self):\n        return 2\n", "PLE0101"),
        ("value = value\n", "PLW0127"),
        ('import subprocess\nsubprocess.run(["true"])\n', "PLW1510"),
        ("class Example:\n    value = 1\n    value = 2\n", "PIE794"),
        ("def work(value, value):\n    return value\n", "E999"),
        ('handle = open("input.txt")\nhandle.close()\n', "SIM115"),
        ("import asyncio\nasyncio.create_task(work())\n", "RUF006"),
        ('result = eval("1 + 1")\n', "S307"),
        ('import subprocess\nsubprocess.run("echo value", shell=True, check=True)\n', "S602"),
        ("breakpoint()\n", "T100"),
        ("state = None\ndef work():\n    global state\n    state = 1\n", "PLW0603"),
        ("# result = legacy_compute()\nresult = compute()\n", "ERA001"),
    ],
)
def test_new_ruff_rules_reject_known_pitfalls(source: str, code: str) -> None:
    assert code in {finding.code for finding in _ruff_findings(CORE_PATH, source.encode())}


@pytest.mark.skipif(shutil.which("ruff") is None, reason="The CI workflow supplies pinned Ruff.")
@pytest.mark.parametrize(
    "source",
    [
        "def append(items=None):\n    return [] if items is None else items\n",
        "def work():\n    try:\n        return risky()\n    finally:\n        cleanup()\n",
        "callbacks = []\nfor number in range(3):\n    callbacks.append(lambda number=number: number)\n",
        'import subprocess\nsubprocess.run(["true"], check=True)\n',
        'import subprocess\nstatus = subprocess.run(["true"], check=False).returncode\n',
        "import asyncio\nasync def run():\n    task = asyncio.create_task(work())\n    await task\n",
        'with open("input.txt") as handle:\n    data = handle.read()\n',
        'import ast\nvalue = ast.literal_eval("[1, 2]")\n',
        'import subprocess\nsubprocess.run(["echo", "value"], check=True)\n',
        "# Keep fp32 here to match the rollout scheduler contract.\nvalue = compute()\n",
        'def score():\n    """Return a scalar score; invalid media raises ValueError."""\n    return compute()\n',
    ],
)
def test_new_ruff_rules_accept_explicit_resource_and_error_handling(source: str) -> None:
    assert not list(_ruff_findings(CORE_PATH, source.encode()))


@pytest.mark.skipif(shutil.which("ruff") is None, reason="The CI workflow supplies pinned Ruff.")
def test_ruff_keeps_production_and_test_scopes_distinct() -> None:
    cache = b"state = None\ndef work():\n    global state\n    state = 1\n"
    assert "PLW0603" in {finding.code for finding in _ruff_findings("verl_omni/utils/reward_score/example.py", cache)}
    assert "PLW0603" in {finding.code for finding in _ruff_findings(CORE_PATH, cache)}
    source = b"import os\ndef test_example():\n    assert False\n    breakpoint()\n"
    assert {finding.code for finding in _ruff_findings(SMOKE_PATH, source)} == {"PT015", "T100"}
    assert not list(_ruff_findings(SMOKE_PATH, b"def test_example():\n    assert work() == 1\n"))


@pytest.mark.skipif(shutil.which("ruff") is None, reason="The CI workflow supplies pinned Ruff.")
@pytest.mark.parametrize(
    ("root_import", "expected"),
    [
        ("", {"VO010"}),
        ("from . import example as example\n", set()),
        ("from .example import Adapter as Adapter\n", set()),
        ('import verl_omni.pipelines.example as example\n__all__ = ["example"]\n', set()),
        ("from verl_omni.pipelines import example as example\n", set()),
        ("from .example.training import Adapter as Adapter\n", set()),
        ("try:\n    from . import example as example\nexcept ImportError:\n    pass\n", set()),
        ("try:\n    pass\nfinally:\n    from . import example as example\n", set()),
        ("def unused():\n    from . import example\n    return example\n", {"VO010"}),
        ("if TYPE_CHECKING:\n    from . import example as example\n", {"VO010"}),
        ('"from . import example"\n', {"VO010"}),
    ],
)
def test_pipeline_package_must_be_imported_from_entrypoint(
    tmp_path: Path, root_import: str, expected: set[str]
) -> None:
    _git(tmp_path, "init", "-q")
    pipelines = tmp_path / "verl_omni/pipelines"
    pipelines.mkdir(parents=True)
    entrypoint = pipelines / "__init__.py"
    entrypoint.write_text("", encoding="utf-8")
    base = _commit(tmp_path)
    package_init = pipelines / "example/__init__.py"
    package_init.parent.mkdir()
    package_init.write_text("", encoding="utf-8")
    entrypoint.write_text(root_import, encoding="utf-8")
    head = _commit(tmp_path)
    result = subprocess.run([sys.executable, str(CHECKER), base, head], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == int(bool(expected)), result.stdout + result.stderr
    assert {line.split()[1] for line in result.stdout.splitlines() if "VO010" in line} == expected


@pytest.mark.skipif(shutil.which("ruff") is None, reason="The CI workflow supplies pinned Ruff.")
def test_pipeline_registration_checks_deletion_and_legacy_baselines(tmp_path: Path) -> None:
    _git(tmp_path, "init", "-q")
    pipelines = tmp_path / "verl_omni/pipelines"
    for package in ("example", "legacy", "schedulers"):
        package_init = pipelines / package / "__init__.py"
        package_init.parent.mkdir(parents=True)
        package_init.write_text("", encoding="utf-8")
    entrypoint = pipelines / "__init__.py"
    entrypoint.write_text("from . import example\n", encoding="utf-8")
    base = _commit(tmp_path)
    entrypoint.write_text("", encoding="utf-8")
    head = _commit(tmp_path)
    result = subprocess.run([sys.executable, str(CHECKER), base, head], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 1, result.stdout + result.stderr
    assert "VO010" in result.stdout and "/example/__init__.py" in result.stdout
    assert "/legacy/" not in result.stdout and "/schedulers/" not in result.stdout


@pytest.mark.skipif(shutil.which("ruff") is None, reason="The CI workflow supplies pinned Ruff.")
def test_pipeline_scan_never_imports_candidate_packages(tmp_path: Path) -> None:
    _git(tmp_path, "init", "-q")
    (tmp_path / "base.txt").write_text("base", encoding="utf-8")
    base = _commit(tmp_path)
    pipelines = tmp_path / "verl_omni/pipelines"
    package = pipelines / "example"
    package.mkdir(parents=True)
    (pipelines / "__init__.py").write_text("from . import example as example\n", encoding="utf-8")
    (package / "__init__.py").write_text('from pathlib import Path\nPath("executed").touch()\n', encoding="utf-8")
    head = _commit(tmp_path)
    result = subprocess.run([sys.executable, str(CHECKER), base, head], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert not (tmp_path / "executed").exists()


def test_staged_example_is_checked_without_executing_head_code(tmp_path: Path) -> None:
    _git(tmp_path, "init", "-q")
    (tmp_path / "base.txt").write_text("base", encoding="utf-8")
    _commit(tmp_path)
    recipe = tmp_path / "examples/demo/run_demo.sh"
    recipe.parent.mkdir(parents=True)
    recipe.write_text('touch executed\necho "no forwarding"\n', encoding="utf-8")
    _git(tmp_path, "add", "examples/")
    recipe.write_text('touch executed\ntrainer "$@"\n', encoding="utf-8")
    result = subprocess.run(
        [sys.executable, str(CHECKER)], cwd=tmp_path, env=_staged_env(), capture_output=True, text=True
    )
    assert result.returncode == 1, result.stdout + result.stderr
    assert "EX002" in result.stdout
    assert not (tmp_path / "executed").exists()


@pytest.mark.skipif(shutil.which("ruff") is None, reason="The CI workflow supplies pinned Ruff.")
def test_one_pr_reports_all_layers_and_turns_green_after_fixes(tmp_path: Path) -> None:
    _git(tmp_path, "init", "-q")
    (tmp_path / "base.txt").write_text("base", encoding="utf-8")
    _write_files(tmp_path, {CORE_PATH: b"model.run()\n"})
    base = _commit(tmp_path)
    changes = {
        CORE_PATH: ('if model == "qwen_image":\n    model.run()\n', "model.run()\n"),
        "verl_omni/utils/misc/example.py": (
            "from verl_omni.tools.other import _helper\n_helper()\n",
            "from verl_omni.tools.other import helper\nhelper()\n",
        ),
        "verl_omni/pipelines/example/training.py": (
            "class Model(DiffusionModelBase):\n    def __init__(self):\n        pass\n",
            "class Model(DiffusionModelBase):\n    @classmethod\n    def forward(cls):\n        pass\n",
        ),
        "verl_omni/pipelines/example/__init__.py": ("", ""),
        "verl_omni/pipelines/__init__.py": ("", "from . import example as example\n"),
        "verl_omni/workers/config/example.py": (
            "@dataclass\nclass ExampleConfig:\n    pass\n",
            '__all__ = ["ExampleConfig"]\n@dataclass\nclass ExampleConfig(BaseConfig):\n    pass\n',
        ),
        "verl_omni/reward_loop/reward_manager/example.py": (
            "import httpx\nhttpx.get(endpoint)\n",
            "score_batch()\n",
        ),
        "tests/workers/test_sample_on_cpu.py": (
            "import pytest\nimport torch\n"
            'pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="gpu")\n',
            'import pytest\npytestmark = pytest.mark.skipif(enabled_gpu_count() < 2, reason="two GPUs")\n',
        ),
        "examples/model/config.yaml": ('model: "/home/alice/weights"\n', "model: org/model\n"),
        "examples/model/run_train.sh": (
            "python trainer.py\n",
            '#!/usr/bin/env bash\nset -euo pipefail\npython trainer.py "$@"\n',
        ),
        "examples/model/eval.sh": (".venv/bin/python eval.py\n", "python3 eval.py\n"),
        "examples/model/setup.sh": ("if true; then\n", "true\n"),
        "examples/model/README_training.md": ("documentation", None),
        "examples/model/reward.png": ("image", None),
    }
    for name, (source, _fix) in changes.items():
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(source, encoding="utf-8")
    head = _commit(tmp_path)
    expected_codes = {"VO003", "VO008", "VO009", "VO010", "VO011", "VO012", "VO013", "VO014", "VO028"}
    expected_codes.update({"EX001", "EX002", "EX003", "EX004", "EX005", "EX006"})
    result = subprocess.run([sys.executable, str(CHECKER), base, head], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 1, result.stdout + result.stderr
    assert {line.split()[1] for line in result.stdout.splitlines()} == expected_codes

    for name, (_source, fix) in changes.items():
        target = tmp_path / name
        if fix is None:
            target.unlink()
        else:
            target.write_text(fix, encoding="utf-8")
    head = _commit(tmp_path)
    result = subprocess.run([sys.executable, str(CHECKER), base, head], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "No new code findings." in result.stdout


@pytest.mark.skipif(shutil.which("ruff") is None, reason="The CI workflow supplies pinned Ruff.")
def test_comment_checks_preserve_history_and_reject_new_noise_in_a_pr(tmp_path: Path) -> None:
    _git(tmp_path, "init", "-q")
    target = tmp_path / CORE_PATH
    target.parent.mkdir(parents=True)
    legacy = "def legacy():\n    # Step 1: run legacy path\n    return 1\n"
    target.write_text(legacy, encoding="utf-8")
    base = _commit(tmp_path)
    noise = (
        "\ndef added():\n"
        "    # Added handling for the new field\n"
        "    # Here we compute latents\n"
        "    # See PR #942\n"
        "    # ======\n"
        "    # value = old_compute()\n"
        "    return 2\n"
    )
    target.write_text("\n" + legacy + noise, encoding="utf-8")
    head = _commit(tmp_path)
    result = subprocess.run([sys.executable, str(CHECKER), base, head], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 1, result.stdout + result.stderr
    assert {line.split()[1] for line in result.stdout.splitlines()} == {"CM001", "CM002", "CM005", "ERA001"}
    assert len(result.stdout.splitlines()) == 5

    clean = (
        '\ndef added():\n    """Return a scalar score; missing input raises ValueError."""\n'
        "    # Keep fp32 here to match the rollout scheduler contract.\n"
        "    return 2\n"
    )
    target.write_text("\n" + legacy + clean, encoding="utf-8")
    head = _commit(tmp_path)
    result = subprocess.run([sys.executable, str(CHECKER), base, head], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "No new code findings." in result.stdout


def test_live_repo_baseline_respects_precision_bounds() -> None:
    root = CHECKER.parents[2]
    tracked_raw = subprocess.check_output(["git", "-C", str(root), "ls-files", "-z", "verl_omni", "examples"])
    tracked = [rel for rel in os.fsdecode(tracked_raw).split("\0")[:-1] if not (root / rel).is_symlink()]
    counts: Counter[str] = Counter()
    for rel in tracked:
        raw = (root / rel).read_bytes()
        if rel.startswith("examples/") or rel.endswith((".py", ".sh", ".yaml", ".yml")):
            counts.update(code for _ln, code, _msg in example_findings(rel, raw))
        if rel.startswith("examples/") and rel.endswith((".sh", ".md")):
            counts.update(code for _ln, code, _msg in comment_findings(rel, raw))
        if not rel.endswith(".py"):
            continue
        tree = ast.parse(raw)
        counts.update(code for _ln, code, _msg in ast_findings(rel, tree))
        counts.update(code for _ln, code, _msg in module_global_file_findings(rel, tree))
        counts.update(code for _ln, code, _msg in comment_findings(rel, raw, tree=tree))

    zero_false_positive_rules = {
        "VO002",
        "VO004",
        "VO006",
        "VO007",
        "VO008",
        "VO009",
        "VO012",
        "VO013",
        "VO014",
        "VO016",
        "VO020",
        "VO021",
        "VO022",
        "CM004",
        "EX001",
        "EX002",
        "EX004",
        "EX007",
        "VO034",
        "VO035",
    }
    unexpected = {code: counts[code] for code in sorted(zero_false_positive_rules) if counts[code]}
    assert not unexpected, f"Unexpected live-repo hits: {unexpected}"
    committed_binaries = {
        path
        for path, finding in _pr_shape_findings(_EMPTY_TREE_SHA, "HEAD", True, root=str(root))
        if finding.code == "EX003"
    }
    assert not committed_binaries, f"Committed binary assets outside docs/assets/: {committed_binaries}"
    assert counts["VO001"] <= 2
    assert counts["VO011"] <= 3
    assert counts["VO015"] <= 6
    assert counts["VO018"] <= 96
    assert counts["VO024"] <= 42
    assert counts["VO030"] <= 14
    assert counts["CM001"] <= 7
    assert counts["CM003"] <= 15
    assert counts["CM005"] <= 28
    assert counts["EX005"] <= 84
    assert counts["EX006"] <= 5
    assert counts["EX008"] <= 1
    dead_hits = []
    module_global_counts: Counter[str] = Counter()
    module_global_ref_cache: dict[tuple[str, str], object] = {}
    head_tree_raw = subprocess.check_output(["git", "-C", str(root), "ls-tree", "-r", "-z", "HEAD", "--", "verl_omni"])
    for entry in os.fsdecode(head_tree_raw).split("\0")[:-1]:
        meta, rel = entry.split("\t", 1)
        if not (meta.split()[0].startswith("100") and rel.endswith(".py") and not rel.endswith("/__init__.py")):
            continue
        blob = subprocess.check_output(["git", "-C", str(root), "show", f"HEAD:{rel}"])
        for ln, name, kind in _dead_function_candidates(blob):
            if not _has_external_reference("HEAD", rel, name, root=str(root)):
                dead_hits.append((rel, ln, name, kind))
        for _ln, code, _name, _msg in _active_snapshot_candidates(
            "HEAD",
            rel,
            blob,
            lambda snap, path: subprocess.check_output(["git", "-C", str(root), "show", f"{snap}:{path}"]),
            str(root),
            module_global_ref_cache,
        ):
            module_global_counts[code] += 1
    assert not dead_hits, f"Unexpected live-repo dead functions: {dead_hits}"
    assert module_global_counts["VO031"] <= 1
    assert module_global_counts["VO032"] <= 3
    assert module_global_counts["VO033"] <= 47
    tracked_set = set(tracked)
    variant_copies = 0
    for rel in tracked:
        rel_path = Path(rel)
        match = ACCEL_VARIANT_SCRIPT.match(rel_path.name)
        if not match:
            continue
        base_name = match.group(1) + (match.group(2) or "") + ".sh"
        base_rel = (rel_path.parent / base_name).as_posix()
        if base_rel in tracked_set and not delegates_to_base_script((root / rel).read_bytes(), base_name):
            variant_copies += 1
    assert variant_copies <= 17

    test_files_raw = subprocess.check_output(["git", "-C", str(root), "ls-files", "-z", "tests"])
    test_files = [rel for rel in os.fsdecode(test_files_raw).split("\0")[:-1] if not (root / rel).is_symlink()]
    test_counts: Counter[str] = Counter()
    for rel in test_files:
        if not rel.endswith(".py"):
            continue
        raw = (root / rel).read_bytes()
        test_counts.update(code for _ln, code, _msg in example_findings(rel, raw))
        tree = ast.parse(raw)
        test_counts.update(code for _ln, code, _msg in ast_findings(rel, tree))
        test_counts.update(code for _ln, code, _msg in comment_findings(rel, raw, tree=tree))
    assert not {
        code: test_counts[code] for code in ("VO006", "VO007", "VO013", "VO014", "VO017", "CM001") if test_counts[code]
    }
    assert test_counts["CM004"] <= 7
    assert test_counts["CM005"] <= 7
    assert test_counts["CM002"] <= 170

    doc_files_raw = subprocess.check_output(["git", "-C", str(root), "ls-files", "-z", "docs"])
    doc_cm005 = 0
    for rel in os.fsdecode(doc_files_raw).split("\0")[:-1]:
        if (root / rel).is_symlink() or not rel.endswith((".md", ".rst")):
            continue
        doc_cm005 += sum(1 for _ln, code, _msg in comment_findings(rel, (root / rel).read_bytes()) if code == "CM005")
    assert doc_cm005 <= 13


RULE_MATRIX: dict[str, tuple[str, bytes, str, bytes]] = {
    "VO001": (CORE_PATH, ADAPTER_IMPORT.encode(), CORE_PATH, SHARED_IMPORT.encode()),
    "VO002": (
        "verl_omni/workers/rollout/ex.py",
        b"from verl_omni.workers.engine.fsdp import Engine\n",
        "verl_omni/workers/rollout/ex.py",
        b"from verl_omni.pipelines.diffusion_rollout_output import DiffusionRolloutOutput\n",
    ),
    "VO003": (
        "verl_omni/workers/ex.py",
        b"from verl_omni.trainer.diffusion import _helper\n",
        "verl_omni/workers/ex.py",
        b"from verl_omni.trainer.diffusion import helper\n",
    ),
    "VO004": (
        "verl_omni/pipelines/ex/rollout.py",
        REQUEST_SEED.encode(),
        "verl_omni/pipelines/ex/rollout.py",
        b"generator.manual_seed(seed)\n",
    ),
    "VO005": (
        QWEN_ROLLOUT,
        MASK_LENGTH.encode(),
        QWEN_ROLLOUT,
        b"txt_seq_lens = txt_seq_lens_from_embeds(prompt_embeds)\n",
    ),
    "VO006": (
        SMOKE_PATH,
        b"import pytest\npytest.main([__file__])\n",
        SMOKE_PATH,
        b"import pytest\nraise SystemExit(pytest.main([__file__]))\n",
    ),
    "VO007": (
        SMOKE_PATH,
        b"import pytest\npytestmark = pytest.mark.cpu\n",
        "tests/workers/test_example_on_cpu.py",
        b"import pytest\npytestmark = pytest.mark.cpu\n",
    ),
    "VO008": (CORE_PATH, b'if model == "qwen_image":\n    run()\n', CORE_PATH, b'if mode == "video":\n    run()\n'),
    "VO009": (
        "verl_omni/pipelines/ex/training_adapter.py",
        b"class Adapter(DiffusionModelBase):\n    def __init__(self):\n        pass\n",
        "verl_omni/pipelines/ex/training_adapter.py",
        b"class Adapter(DiffusionModelBase):\n    @classmethod\n    def step(cls):\n        pass\n",
    ),
    "VO010": (
        "verl_omni/pipelines/demo_pipe/__init__.py",
        b"value = 1\n",
        "verl_omni/pipelines/__init__.py",
        b"from . import demo_pipe as demo_pipe\n",
    ),
    "VO011": (
        "verl_omni/workers/config/diffusion/ex.py",
        b"@dataclass\nclass Cfg:\n    pass\n",
        "verl_omni/workers/config/diffusion/ex.py",
        b'__all__ = ["Cfg"]\n@dataclass\nclass Cfg(BaseConfig):\n    steps: int = 1\n',
    ),
    "VO012": (
        "verl_omni/reward_loop/reward_manager/ex.py",
        b"import aiohttp\n",
        "verl_omni/reward_loop/reward_manager/ex.py",
        b"from urllib.parse import urlparse\n",
    ),
    "VO013": (
        "tests/workers/test_example_on_cpu.py",
        b'import pytest, torch\npytest.mark.skipif(not torch.cuda.is_available(), reason="gpu")\n',
        "tests/workers/test_example_on_cpu.py",
        b'import pytest\npytest.mark.skipif(enabled_gpu_count() < 1, reason="gpu")\n',
    ),
    "VO014": (
        "examples/demo/train.py",
        b'path = "/Users/alice/weights"\n',
        "examples/demo/train.py",
        b'path = "weights"\n',
    ),
    "VO015": (
        "verl_omni/utils/reward_score/custom.py",
        b"def compute_score_demo() -> float:\n    return 0.0\n",
        "verl_omni/utils/reward_score/custom.py",
        b'def compute_score_demo() -> float:\n    """Score demo sample."""\n    return 0.0\n',
    ),
    "VO016": (
        "verl_omni/utils/reward_score/custom.py",
        b"try:\n    run()\nexcept Exception:\n    return 0.0\n",
        "verl_omni/utils/reward_score/custom.py",
        b"try:\n    run()\nexcept ArtifactContractError:\n    raise\nexcept Exception:\n    return 0.0\n",
    ),
    "VO017": (
        SMOKE_PATH,
        b"from pathlib import Path\nADAPTER = Path('verl_omni/pipelines/ex/a.py')\n"
        b"def test_flag():\n    assert 'foo' in ADAPTER.read_text()\n",
        SMOKE_PATH,
        b"def test_flag():\n    assert build_flag() == 'foo'\n",
    ),
    "VO018": (
        "verl_omni/utils/misc/custom.py",
        b'__all__ = ["scale"]\ndef scale(x):\n    """Scale input."""\n    return x\n',
        "verl_omni/utils/misc/custom.py",
        b'__all__ = ["scale"]\ndef scale(x: float) -> float:\n    """Scale input."""\n    return x\n',
    ),
    "VO019": (
        "verl_omni/utils/misc/demo.py",
        b"def _unused_helper() -> None:\n    pass\n",
        "verl_omni/utils/misc/demo.py",
        b"def _unused_helper() -> None:\n    pass\n\ndef run() -> None:\n    _unused_helper()\n",
    ),
    "VO020": (
        "verl_omni/workers/engine/fsdp/example.py",
        b'@EngineRegistry.register(model_type="example")\nclass ARTEngine(Base):\n    """Engine."""\n',
        "verl_omni/workers/engine/fsdp/example.py",
        b'class ARTEngine(Base):\n    """Engine."""\n',
    ),
    "VO021": (
        "verl_omni/agent_loop/dpo_agent_loop.py",
        b"",
        "verl_omni/pipelines/dpo_demo/hook.py",
        b"",
    ),
    "VO022": (
        "verl_omni/trainer/diffusion/example.py",
        b"class DPORayTrainer(BaseRayDiffusionTrainer):\n    pass\n",
        "verl_omni/trainer/diffusion/example.py",
        b"class DPOLoss(nn.Module):\n    pass\n",
    ),
    "VO023": (WORKER_PATH, WORKER_EDIT, WORKER_PATH, BASE_WORKER),
    "VO024": (
        WORKER_PATH,
        b"def _dpo_weight(self):\n    return 1\n",
        WORKER_PATH,
        b"def weight(self):\n    return 1\n",
    ),
    "VO025": (WORKER_PATH, BETA + ALPHA, WORKER_PATH, ALPHA + BETA + b"def gamma():\n    return 1\n"),
    "VO026": (WORKER_PATH, BASE_WORKER + _numbered_block("gamma", 61), WORKER_PATH, WORKER_EDIT),
    "VO027": (FSDP_ENGINE_PATH, b"FSDP = 2\n", VEOMNI_ENGINE_PATH, b"VEOMNI = 1\n"),
    "VO028": (ALGORITHM_PIPELINE, b"ADAPTER = 2\n", CORE_PATH, b"TRAINER = 1\n"),
    "VO029": ("tools/big.txt", b"x\n" * (PR_LINE_BUDGET + 1), "tools/big.txt", b"x\n" * PR_LINE_BUDGET),
    "CM001": (
        CORE_PATH,
        b"# Added handling for input\nvalue = 1\n",
        CORE_PATH,
        b"# Keep fp32 for scheduler parity.\nvalue = 1\n",
    ),
    "CM002": (CORE_PATH, b"# ======\nvalue = 1\n", CORE_PATH, b"value = 1\n"),
    "CM003": (
        CORE_PATH,
        b"# Encode prompts\nprompt_embeds = encode_prompt(prompt)\n",
        CORE_PATH,
        b"prompt_embeds = encode_prompt(prompt)\n",
    ),
    "CM004": (
        CORE_PATH,
        b'def fn():\n    """Helper function to compute value."""\n    return 1\n',
        CORE_PATH,
        b'def fn():\n    """Return computed value."""\n    return 1\n',
    ),
    "CM005": (
        CORE_PATH,
        b"# Workaround for PR #942\nvalue = 1\n",
        CORE_PATH,
        b"# Keep fp32 latents for rollout parity.\nvalue = 1\n",
    ),
    "EX001": (
        "examples/demo/run_train.sh",
        b"if [\n",
        "examples/demo/run_train.sh",
        b'#!/usr/bin/env bash\nset -euo pipefail\nexec python train.py "$@"\n',
    ),
    "EX002": (
        "examples/demo/run_train.sh",
        b"#!/usr/bin/env bash\nset -euo pipefail\npython train.py\n",
        "examples/demo/run_train.sh",
        b'#!/usr/bin/env bash\nset -euo pipefail\nexec python train.py "$@"\n',
    ),
    "EX003": ("examples/demo/sample.png", b"\x89PNG\r\n", "examples/demo/sample.png", None),
    "EX004": ("examples/demo/README_en.md", b"# Demo\n", "examples/demo/README.md", b"# Demo\n"),
    "EX005": (
        "examples/demo/run_train.sh",
        b'python train.py "$@"\n',
        "examples/demo/run_train.sh",
        b'#!/usr/bin/env bash\nset -euo pipefail\npython train.py "$@"\n',
    ),
    "EX006": (
        "examples/demo/dataprocess/prepare.py",
        b"x = 1\n",
        "examples/demo/data_process/prepare.py",
        b"x = 1\n",
    ),
    "EX007": (
        "examples/demo/run_train.sh",
        b'#!/usr/bin/env bash\nset -euo pipefail\npython train.py trainer.total_epochs=1 trainer.total_epochs=2 "$@"\n',
        "examples/demo/run_train.sh",
        b'#!/usr/bin/env bash\nset -euo pipefail\npython train.py trainer.total_epochs=1 "$@"\n',
    ),
    "EX008": (
        "examples/demo/run_train.sh",
        b'#!/usr/bin/env bash\nset -euo pipefail\npkill -9 ray\npython train.py "$@"\n',
        "examples/demo/run_train.sh",
        b'#!/usr/bin/env bash\nset -euo pipefail\npython train.py "$@"\n',
    ),
    "EX009": (
        "examples/demo/run_train_npu.sh",
        b"#!/usr/bin/env bash\nset -euo pipefail\n"
        b'python3 -m verl_omni.trainer.main_diffusion trainer.device=npu "$@"\n',
        "examples/demo/run_train.sh",
        b'#!/usr/bin/env bash\nset -euo pipefail\npython3 -m verl_omni.trainer.main_diffusion "$@"\n',
    ),
    "VO030": (
        "verl_omni/utils/misc/demo.py",
        b"import asyncio\n\n_QUEUE = asyncio.Queue()\n",
        "verl_omni/utils/misc/demo.py",
        b"import asyncio\n\ndef build_queue() -> asyncio.Queue[int]:\n    return asyncio.Queue()\n",
    ),
    "VO031": (
        "verl_omni/utils/misc/demo.py",
        b"_DEAD = 1\n",
        "verl_omni/utils/misc/demo.py",
        b"def run() -> int:\n    return 1\n",
    ),
    "VO032": (
        "verl_omni/workers/config/demo.py",
        b'__all__ = ["MODES", "DemoConfig"]\n\nMODES = ("a", "b")\n\n\n'
        b"class DemoConfig:\n"
        b'    """Config."""\n\n'
        b'    mode: str = "a"\n\n'
        b"    def validate(self) -> None:\n"
        b'        """Validate mode."""\n'
        b"        if self.mode not in MODES:\n"
        b"            raise ValueError(self.mode)\n",
        "verl_omni/workers/config/demo.py",
        b'__all__ = ["DemoConfig"]\n\n\n'
        b"class DemoConfig:\n"
        b'    """Config."""\n\n'
        b'    mode: str = "a"\n\n'
        b"    def validate(self) -> None:\n"
        b'        """Validate mode."""\n'
        b'        valid_modes = ("a", "b")\n'
        b"        if self.mode not in valid_modes:\n"
        b"            raise ValueError(self.mode)\n",
    ),
    "VO033": (
        "verl_omni/utils/misc/demo.py",
        b"_IMAGE_FACTOR = 28\n\n\ndef resize(x: int) -> int:\n    return x * _IMAGE_FACTOR\n",
        "verl_omni/utils/misc/demo.py",
        b"def resize(x: int) -> int:\n    return x * 28\n",
    ),
    "VO034": (
        "verl_omni/utils/demo_helper.py",
        b"VALUE = 1\n",
        "verl_omni/utils/misc/demo_helper.py",
        b"VALUE = 1\n",
    ),
    "VO035": (
        "verl_omni/new_package/demo.py",
        b"VALUE = 1\n",
        "verl_omni/utils/misc/demo.py",
        b"VALUE = 1\n",
    ),
}


_WORKER_DIFF_BASE: dict[str, bytes] = {"VO023": BASE_WORKER, "VO025": ALPHA + BETA, "VO026": BASE_WORKER}
_WORKER_DIFF_COMPANIONS: dict[str, dict[str, bytes]] = {
    "VO023": {ALGORITHM_PIPELINE: b"ADAPTER = True\n"},
    "VO025": {MECHANISM_PATH: b"MECHANISM = True\n"},
    "VO026": {MECHANISM_PATH: b"MECHANISM = True\n"},
}
_SCOPE_PR_BASE: dict[str, dict[str, bytes]] = {
    "VO027": {FSDP_ENGINE_PATH: b"FSDP = 1\n", VEOMNI_ENGINE_PATH: b"VEOMNI = 1\n"},
    "VO028": {ALGORITHM_PIPELINE: b"ADAPTER = 1\n", CORE_PATH: b"TRAINER = 1\n"},
    "VO029": {"tools/keep.txt": b"k\n"},
    "EX003": {"examples/demo/train.py": b"x = 1\n"},
}
_SCOPE_PR_HEAD: dict[str, dict[str, bytes]] = {
    "VO027": {VEOMNI_ENGINE_PATH: b"VEOMNI = 2\n"},
    "VO028": {CORE_PATH: b"TRAINER = 2\n"},
    "VO029": {},
    "EX003": {},
}
_SCOPE_PR_TITLE = {"VO027": "", "VO028": "", "VO029": "", "EX003": ""}


def _declared_rule_codes() -> set[str]:
    codes: set[str] = set()
    for name in (
        "check_pr_lint.py",
        "check_ast_rules.py",
        "check_comments.py",
        "check_example_recipes.py",
        "check_module_globals.py",
    ):
        text = CHECKER.with_name(name).read_text(encoding="utf-8")
        codes.update(re.findall(r'"((?:VO|CM|EX)\d{3})"', text))
    return codes


def test_rule_matrix_covers_every_declared_code() -> None:
    assert set(RULE_MATRIX) == _declared_rule_codes()


@pytest.mark.parametrize("code", sorted(RULE_MATRIX))
def test_every_declared_rule_code_triggers_and_clears_on_minimal_fix(tmp_path: Path, code: str) -> None:
    bad_path, bad_bytes, good_path, good_bytes = RULE_MATRIX[code]
    if code == "VO010":
        if shutil.which("ruff") is None:
            pytest.skip("The CI workflow supplies pinned Ruff.")
        _git(tmp_path, "init", "-q")
        init_file = tmp_path / good_path
        init_file.parent.mkdir(parents=True, exist_ok=True)
        init_file.write_text("", encoding="utf-8")
        base = _commit(tmp_path)
        adapter = tmp_path / bad_path
        adapter.parent.mkdir(parents=True, exist_ok=True)
        adapter.write_bytes(bad_bytes)
        head = _commit(tmp_path)
        bad_run = subprocess.run(
            [sys.executable, str(CHECKER), base, head], cwd=tmp_path, capture_output=True, text=True
        )
        assert bad_run.returncode == 1
        assert "VO010" in bad_run.stdout
        init_file.write_bytes(good_bytes)
        head = _commit(tmp_path)
        good_run = subprocess.run(
            [sys.executable, str(CHECKER), base, head], cwd=tmp_path, capture_output=True, text=True
        )
        assert good_run.returncode == 0, good_run.stdout + good_run.stderr
        return
    if code in {"VO019", "VO031", "VO032", "VO033"}:
        if shutil.which("ruff") is None:
            pytest.skip("The CI workflow supplies pinned Ruff.")
        _git(tmp_path, "init", "-q")
        init_file = tmp_path / "verl_omni/utils/misc/__init__.py"
        init_file.parent.mkdir(parents=True, exist_ok=True)
        init_file.write_text("", encoding="utf-8")
        base = _commit(tmp_path)
        target = tmp_path / bad_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(bad_bytes)
        head = _commit(tmp_path)
        bad_run = subprocess.run(
            [sys.executable, str(CHECKER), base, head], cwd=tmp_path, capture_output=True, text=True
        )
        assert bad_run.returncode == 1, bad_run.stdout + bad_run.stderr
        assert code in bad_run.stdout
        target.write_bytes(good_bytes)
        head = _commit(tmp_path)
        good_run = subprocess.run(
            [sys.executable, str(CHECKER), base, head], cwd=tmp_path, capture_output=True, text=True
        )
        assert good_run.returncode == 0, good_run.stdout + good_run.stderr
        return
    if code in _SCOPE_PR_BASE:
        if shutil.which("ruff") is None:
            pytest.skip("The CI workflow supplies pinned Ruff.")
        title = {"PR_TITLE": _SCOPE_PR_TITLE[code]}
        base, head = _scope_pr(tmp_path, _SCOPE_PR_BASE[code], {**_SCOPE_PR_HEAD[code], bad_path: bad_bytes})
        bad_run = _run_checker(tmp_path, base, head, title)
        assert bad_run.returncode == 1, bad_run.stdout + bad_run.stderr
        assert code in bad_run.stdout
        if good_bytes is None:
            (tmp_path / good_path).unlink()
        else:
            (tmp_path / good_path).write_bytes(good_bytes)
        head = _commit(tmp_path)
        good_run = _run_checker(tmp_path, base, head, title)
        assert good_run.returncode == 0, good_run.stdout + good_run.stderr
        return
    if code in _WORKER_DIFF_BASE:
        if shutil.which("ruff") is None:
            pytest.skip("The CI workflow supplies pinned Ruff.")
        base, head = _worker_pr(tmp_path, _WORKER_DIFF_BASE[code], bad_bytes, _WORKER_DIFF_COMPANIONS[code])
        bad_run = _run_checker(tmp_path, base, head)
        assert bad_run.returncode == 1, bad_run.stdout + bad_run.stderr
        assert code in bad_run.stdout
        (tmp_path / good_path).write_bytes(good_bytes)
        head = _commit(tmp_path)
        good_run = _run_checker(tmp_path, base, head)
        assert good_run.returncode == 0, good_run.stdout + good_run.stderr
        return
    if code == "EX009":
        _git(tmp_path, "init", "-q")
        base_file = tmp_path / good_path
        base_file.parent.mkdir(parents=True, exist_ok=True)
        base_file.write_bytes(good_bytes)
        base = _commit(tmp_path)
        variant = tmp_path / bad_path
        variant.write_bytes(bad_bytes)
        head = _commit(tmp_path)
        bad_run = subprocess.run(
            [sys.executable, str(CHECKER), base, head], cwd=tmp_path, capture_output=True, text=True
        )
        assert bad_run.returncode == 1
        assert "EX009" in bad_run.stdout
        variant.write_text(
            '#!/usr/bin/env bash\nset -euo pipefail\nSCRIPT_DIR="$(cd -- "$(dirname -- "$0")" && pwd)"\n'
            'exec bash "$SCRIPT_DIR/run_train.sh" trainer.device=npu "$@"\n',
            encoding="utf-8",
        )
        head = _commit(tmp_path)
        good_run = subprocess.run(
            [sys.executable, str(CHECKER), base, head], cwd=tmp_path, capture_output=True, text=True
        )
        assert good_run.returncode == 0, good_run.stdout + good_run.stderr
        return

    def collect(path: str, source: bytes) -> list[str]:
        found = [item_code for _ln, item_code, _msg in example_findings(path, source)]
        if path.endswith(".py"):
            tree = ast.parse(source)
            found.extend(item_code for _ln, item_code, _msg in ast_findings(path, tree))
            found.extend(item_code for _ln, item_code, _msg in module_global_file_findings(path, tree))
            found.extend(item_code for _ln, item_code, _msg in comment_findings(path, source, tree=tree))
        return found

    assert code in collect(bad_path, bad_bytes)
    assert code not in collect(good_path, good_bytes)


def test_accelerator_variant_recipes_must_wrap_existing_gpu_base(tmp_path: Path) -> None:
    _git(tmp_path, "init", "-q")
    demo = tmp_path / "examples/demo"
    demo.mkdir(parents=True)
    gpu_base = demo / "run_demo.sh"
    gpu_base.write_text('#!/usr/bin/env bash\nset -euo pipefail\npython3 -m verl_omni.trainer.main_diffusion "$@"\n')
    legacy_gpu = demo / "run_legacy.sh"
    legacy_gpu.write_text('#!/usr/bin/env bash\nset -euo pipefail\npython3 -m verl_omni.trainer.main_diffusion "$@"\n')
    legacy_npu = demo / "run_legacy_npu.sh"
    legacy_npu.write_text('#!/usr/bin/env bash\nset -euo pipefail\npython3 -m verl_omni.trainer.main_diffusion "$@"\n')
    base = _commit(tmp_path)

    for suffix in ("npu", "mlu", "amd", "rocm"):
        (demo / f"run_demo_{suffix}.sh").write_text(
            '#!/usr/bin/env bash\nset -euo pipefail\npython3 -m verl_omni.trainer.main_diffusion "$@"\n',
            encoding="utf-8",
        )
    head = _commit(tmp_path)
    bad = subprocess.run([sys.executable, str(CHECKER), base, head], cwd=tmp_path, capture_output=True, text=True)
    assert bad.returncode == 1, bad.stdout + bad.stderr
    assert bad.stdout.count("EX009") == 4
    assert "run_legacy_npu.sh" not in bad.stdout

    for suffix in ("npu", "mlu", "amd", "rocm"):
        (demo / f"run_demo_{suffix}.sh").write_text(
            '#!/usr/bin/env bash\nset -euo pipefail\nSCRIPT_DIR="$(cd -- "$(dirname -- "$0")" && pwd)"\n'
            f'exec bash "$SCRIPT_DIR/run_demo.sh" trainer.device={suffix} "$@"\n',
            encoding="utf-8",
        )
    (demo / "run_solo_npu.sh").write_text(
        '#!/usr/bin/env bash\nset -euo pipefail\npython3 -m verl_omni.trainer.main_diffusion trainer.device=npu "$@"\n',
        encoding="utf-8",
    )
    head = _commit(tmp_path)
    good = subprocess.run([sys.executable, str(CHECKER), base, head], cwd=tmp_path, capture_output=True, text=True)
    assert good.returncode == 0, good.stdout + good.stderr

    # Adding a sibling GPU base next to an existing solo variant requires converting the variant to wrap it.
    (demo / "run_solo.sh").write_text(
        '#!/usr/bin/env bash\nset -euo pipefail\npython3 -m verl_omni.trainer.main_diffusion "$@"\n',
        encoding="utf-8",
    )
    added_base = _commit(tmp_path)
    missing_wrap = subprocess.run(
        [sys.executable, str(CHECKER), head, added_base], cwd=tmp_path, capture_output=True, text=True
    )
    assert missing_wrap.returncode == 1, missing_wrap.stdout + missing_wrap.stderr
    assert "EX009" in missing_wrap.stdout and "run_solo_npu.sh" in missing_wrap.stdout


@pytest.mark.skipif(shutil.which("ruff") is None, reason="The CI workflow supplies pinned Ruff.")
def test_baseline_preserves_line_shifted_duplicates_subdir_cwd_latin1_unborn_and_renames(tmp_path: Path) -> None:
    _git(tmp_path, "init", "-q")
    sub = tmp_path / "tests"
    sub.mkdir(parents=True)
    # Staged mode works on an unborn HEAD before any commit exists.
    (sub / "test_unborn_cpu.py").write_text("", encoding="utf-8")
    _git(tmp_path, "add", "tests/test_unborn_cpu.py")
    unborn = subprocess.run([sys.executable, str(CHECKER)], cwd=sub, env=_staged_env(), capture_output=True, text=True)
    assert unborn.returncode == 1
    assert "VO007" in unborn.stdout
    (sub / "test_unborn_cpu.py").unlink()
    _git(tmp_path, "reset", "-q")

    recipe = tmp_path / "examples/demo/run_dup.sh"
    recipe.parent.mkdir(parents=True)
    recipe.write_text(
        "#!/usr/bin/env bash\nset -euo pipefail\npython3 t.py \\\n"
        '    trainer.total_epochs=1 \\\n    trainer.total_epochs=2 "$@"\n',
        encoding="utf-8",
    )
    legacy_npu = tmp_path / "examples/old/run_legacy_npu.sh"
    legacy_npu.parent.mkdir(parents=True)
    (tmp_path / "examples/old/run_legacy.sh").write_text(
        '#!/usr/bin/env bash\nset -euo pipefail\npython3 t.py "$@"\n', encoding="utf-8"
    )
    legacy_npu.write_text('#!/usr/bin/env bash\nset -euo pipefail\npython3 t.py "$@"\n', encoding="utf-8")
    core = tmp_path / CORE_PATH
    core.parent.mkdir(parents=True)
    core.write_text("import os\nimport os\n", encoding="utf-8")
    base = _commit(tmp_path)

    # Line shifts above EX007/F811 preserve baseline; latin-1 yields E999 cleanly; renames keep legacy EX009 quiet.
    recipe.write_text(
        "#!/usr/bin/env bash\nset -euo pipefail\n# comment shift\npython3 t.py \\\n"
        '    trainer.total_epochs=1 \\\n    trainer.total_epochs=2 "$@"\n',
        encoding="utf-8",
    )
    core.write_text("# shift\nimport os\nimport os\n", encoding="utf-8")
    moved = tmp_path / "examples/new/run_legacy_npu.sh"
    moved.parent.mkdir(parents=True)
    _git(tmp_path, "mv", "examples/old/run_legacy.sh", "examples/new/run_legacy.sh")
    _git(tmp_path, "mv", "examples/old/run_legacy_npu.sh", "examples/new/run_legacy_npu.sh")
    latin1 = tmp_path / "verl_omni/trainer/diffusion/latin1_file.py"
    latin1.write_bytes(b"# -*- coding: latin-1 -*-\nx = 'caf\xe9'\n")
    head = _commit(tmp_path)

    # Running from subdirectory catches latin-1 E999 without spurious EX007/F811/EX009.
    res = subprocess.run([sys.executable, str(CHECKER), base, head], cwd=sub, capture_output=True, text=True)
    assert res.returncode == 1, res.stdout + res.stderr
    lines = res.stdout.splitlines()
    assert len(lines) == 1 and "latin1_file.py" in lines[0] and "E999" in lines[0]


@pytest.mark.skipif(shutil.which("ruff") is None, reason="The CI workflow supplies pinned Ruff.")
def test_moved_decorated_skipif_is_not_masked_by_baseline(tmp_path: Path) -> None:
    _git(tmp_path, "init", "-q")
    test_file = tmp_path / "tests/workers/test_dec_on_cpu.py"
    test_file.parent.mkdir(parents=True)
    test_file.write_text(
        "import pytest\nimport torch\n\n"
        '@pytest.mark.skipif(not torch.cuda.is_available(), reason="gpu")\n'
        "def test_a():\n    pass\n\ndef test_b():\n    pass\n",
        encoding="utf-8",
    )
    base = _commit(tmp_path)
    test_file.write_text(
        "import pytest\nimport torch\n\ndef test_a():\n    pass\n\n"
        '@pytest.mark.skipif(not torch.cuda.is_available(), reason="gpu")\n'
        "def test_b():\n    pass\n",
        encoding="utf-8",
    )
    head = _commit(tmp_path)
    res = subprocess.run([sys.executable, str(CHECKER), base, head], cwd=tmp_path, capture_output=True, text=True)
    assert res.returncode == 1
    assert "VO013" in res.stdout


@pytest.mark.skipif(shutil.which("ruff") is None, reason="The CI workflow supplies pinned Ruff.")
def test_package_init_adapter_import_and_shell_pr_ref_caught_end_to_end(tmp_path: Path) -> None:
    _git(tmp_path, "init", "-q")
    pipelines = tmp_path / "verl_omni/pipelines"
    demo = pipelines / "demo"
    demo.mkdir(parents=True)
    (pipelines / "__init__.py").write_text("from . import demo as demo\n", encoding="utf-8")
    (demo / "__init__.py").write_text("", encoding="utf-8")
    base = _commit(tmp_path)

    adapter = demo / "talker_adapter.py"
    adapter.write_text(
        '@OmniModelBase.register("Demo", stage="talker")\n'
        'class DemoTalkerAdapter(OmniModelBase):\n    """Talker adapter."""\n    pass\n',
        encoding="utf-8",
    )
    recipe = tmp_path / "examples/demo/run_train.sh"
    recipe.parent.mkdir(parents=True)
    recipe.write_text(
        '#!/usr/bin/env bash\nset -euo pipefail\n# Reused from PR #858\npython3 t.py "$@"\n',
        encoding="utf-8",
    )
    head = _commit(tmp_path)
    bad = subprocess.run([sys.executable, str(CHECKER), base, head], cwd=tmp_path, capture_output=True, text=True)
    assert bad.returncode == 1, bad.stdout + bad.stderr
    assert "VO010" in bad.stdout and "talker_adapter.py" in bad.stdout
    assert "CM005" in bad.stdout and "run_train.sh" in bad.stdout

    (demo / "__init__.py").write_text("from .talker_adapter import DemoTalkerAdapter as DemoTalkerAdapter\n")
    recipe.write_text('#!/usr/bin/env bash\nset -euo pipefail\npython3 t.py "$@"\n', encoding="utf-8")
    head = _commit(tmp_path)
    good = subprocess.run([sys.executable, str(CHECKER), base, head], cwd=tmp_path, capture_output=True, text=True)
    assert good.returncode == 0, good.stdout + good.stderr


@pytest.mark.skipif(shutil.which("ruff") is None, reason="The CI workflow supplies pinned Ruff.")
def test_vo019_detects_unused_private_and_unexported_functions_across_repo(tmp_path: Path) -> None:
    _git(tmp_path, "init", "-q")
    pkg = tmp_path / "verl_omni/utils/misc"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("def _init_helper() -> None:\n    pass\n", encoding="utf-8")
    base = _commit(tmp_path)

    mod = pkg / "parity.py"
    mod.write_text(
        '__all__ = ["kept"]\n'
        'def kept() -> None:\n    """Keep."""\n    pass\n'
        "def unused_unexported_helper() -> None:\n    pass\n"
        "def _dead_private() -> None:\n    pass\n"
        'def _self_rec(n: int) -> int:\n    """Recurse _self_rec."""\n    return n if n <= 0 else _self_rec(n - 1)\n'
        '@register("hook")\ndef _decorated() -> None:\n    pass\n'
        "def __custom_dunder__() -> None:\n    pass\n"
        "def main() -> None:\n    pass\n",
        encoding="utf-8",
    )
    meta_test = tmp_path / "tests/special_sanity/test_meta.py"
    meta_test.parent.mkdir(parents=True)
    meta_test.write_text('SAMPLE = "unused_unexported_helper _dead_private"\n', encoding="utf-8")
    open_mod = pkg / "open_api.py"
    open_mod.write_text("def unreferenced_public_without_all() -> None:\n    pass\n", encoding="utf-8")
    dyn_mod = pkg / "dyn.py"
    dyn_mod.write_text(
        "__all__ = list(other.__all__)\ndef unreferenced_with_dynamic_all() -> None:\n    pass\n",
        encoding="utf-8",
    )
    head = _commit(tmp_path)
    bad = subprocess.run([sys.executable, str(CHECKER), base, head], cwd=tmp_path, capture_output=True, text=True)
    assert bad.returncode == 1, bad.stdout + bad.stderr
    lines = bad.stdout.splitlines()
    assert len(lines) == 3, bad.stdout
    assert any("VO019" in ln and "unused_unexported_helper" in ln for ln in lines)
    assert any("VO019" in ln and "_dead_private" in ln for ln in lines)
    assert any("VO019" in ln and "_self_rec" in ln for ln in lines)

    # Wiring callers locally, from tests/, or adding to __all__ clears VO019.
    mod.write_text(
        '__all__ = ["kept", "unused_unexported_helper"]\n'
        'def kept() -> None:\n    """Keep."""\n    _self_rec(1)\n'
        'def unused_unexported_helper() -> None:\n    """Export."""\n    pass\n'
        "def _dead_private() -> None:\n    pass\n"
        "def _self_rec(n: int) -> int:\n    return n if n <= 0 else _self_rec(n - 1)\n"
        '@register("hook")\ndef _decorated() -> None:\n    pass\n',
        encoding="utf-8",
    )
    test_file = tmp_path / "tests/utils/test_parity_on_cpu.py"
    test_file.parent.mkdir(parents=True)
    test_file.write_text(
        "from verl_omni.utils.misc.parity import _dead_private\ndef test_dead():\n    _dead_private()\n",
        encoding="utf-8",
    )
    head = _commit(tmp_path)
    good = subprocess.run([sys.executable, str(CHECKER), base, head], cwd=tmp_path, capture_output=True, text=True)
    assert good.returncode == 0, good.stdout + good.stderr


@pytest.mark.skipif(shutil.which("ruff") is None, reason="The CI workflow supplies pinned Ruff.")
def test_vo019_baseline_rename_last_caller_removal_and_staged_mode(tmp_path: Path) -> None:
    _git(tmp_path, "init", "-q")
    pkg = tmp_path / "verl_omni/utils/misc"
    pkg.mkdir(parents=True)
    legacy = pkg / "legacy.py"
    legacy.write_text(
        "def _old_dead() -> None:\n    pass\ndef _orphaned() -> None:\n    pass\ndef run() -> None:\n    _orphaned()\n",
        encoding="utf-8",
    )
    base = _commit(tmp_path)

    # Unrelated edit + rename preserves suppression for _old_dead, while removing last caller catches _orphaned.
    moved = pkg / "renamed.py"
    _git(tmp_path, "mv", "verl_omni/utils/misc/legacy.py", "verl_omni/utils/misc/renamed.py")
    moved.write_text(
        "# shift comment\ndef _old_dead() -> None:\n    pass\n"
        "def _orphaned() -> None:\n    pass\n"
        "def run() -> None:\n    pass\n",
        encoding="utf-8",
    )
    head = _commit(tmp_path)
    res = subprocess.run([sys.executable, str(CHECKER), base, head], cwd=tmp_path, capture_output=True, text=True)
    assert res.returncode == 1, res.stdout + res.stderr
    assert len(res.stdout.splitlines()) == 1
    assert "_orphaned" in res.stdout and "_old_dead" not in res.stdout

    # Staged mode (via write-tree) also detects newly added unused helpers.
    staged = pkg / "staged.py"
    staged.write_text("def _staged_dead() -> None:\n    pass\n", encoding="utf-8")
    _git(tmp_path, "add", "verl_omni/utils/misc/staged.py")
    staged_res = subprocess.run(
        [sys.executable, str(CHECKER)], cwd=tmp_path, env=_staged_env(), capture_output=True, text=True
    )
    assert staged_res.returncode == 1, staged_res.stdout + staged_res.stderr
    assert "VO019" in staged_res.stdout and "_staged_dead" in staged_res.stdout


@pytest.mark.skipif(shutil.which("ruff") is None, reason="The CI workflow supplies pinned Ruff.")
@pytest.mark.parametrize(
    ("companion", "expected"),
    [
        (ALGORITHM_PIPELINE, {WORKER_PATH}),
        ("verl_omni/pipelines/dpo_demo/__init__.py", {WORKER_PATH}),
        ("verl_omni/pipelines/dpo_demo.txt", set()),
        ("verl_omni/pipelines/dpo_demo.py", set()),
        ("verl_omni/pipelines/utils.py", set()),
        ("verl_omni/pipelines/schedulers/base.py", set()),
        (MECHANISM_PATH, set()),
        ("tests/workers/test_engine_on_cpu.py", set()),
    ],
)
def test_vo023_keeps_algorithm_pipelines_out_of_shared_worker_prs(
    tmp_path: Path, companion: str, expected: set[str]
) -> None:
    base, head = _worker_pr(tmp_path, BASE_WORKER, WORKER_EDIT, {companion: b"VALUE = 1\n"})
    res = _run_checker(tmp_path, base, head)
    assert res.returncode == int(bool(expected)), res.stdout + res.stderr
    assert {line.split("'")[1] for line in res.stdout.splitlines() if "VO023" in line} == expected


@pytest.mark.skipif(shutil.which("ruff") is None, reason="The CI workflow supplies pinned Ruff.")
def test_vo023_and_vo026_report_every_shared_worker_and_the_largest_one(tmp_path: Path) -> None:
    _git(tmp_path, "init", "-q")
    for name, source in ((WORKER_PATH, BASE_WORKER), (OMNI_WORKER_PATH, BASE_WORKER)):
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source)
    base = _commit(tmp_path)
    (tmp_path / WORKER_PATH).write_bytes(BASE_WORKER + _numbered_block("gamma", 30))
    (tmp_path / OMNI_WORKER_PATH).write_bytes(BASE_WORKER + _numbered_block("delta", 40))
    head = _commit(tmp_path)
    res = _run_checker(tmp_path, base, head)
    assert res.returncode == 0, res.stdout + res.stderr

    pipeline = tmp_path / ALGORITHM_PIPELINE
    pipeline.parent.mkdir(parents=True)
    pipeline.write_bytes(b"ADAPTER = True\n")
    head = _commit(tmp_path)
    res = _run_checker(tmp_path, base, head)
    assert res.returncode == 1, res.stdout + res.stderr
    vo023 = {line.split("'")[1] for line in res.stdout.splitlines() if "VO023" in line}
    vo026 = {line.split("'")[1] for line in res.stdout.splitlines() if "VO026" in line}
    assert vo023 == {WORKER_PATH, OMNI_WORKER_PATH}
    assert vo026 == {OMNI_WORKER_PATH}


@pytest.mark.skipif(shutil.which("ruff") is None, reason="The CI workflow supplies pinned Ruff.")
@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        (
            {FSDP_ENGINE_PATH: b"FSDP = 2\n", VEOMNI_ENGINE_PATH: b"VEOMNI = 2\n"},
            {FSDP_ENGINE_PATH, VEOMNI_ENGINE_PATH},
        ),
        (
            {MEGATRON_ENGINE_PATH: b"MEGATRON = 2\n", FSDP_ENGINE_PATH: b"FSDP = 2\n"},
            {MEGATRON_ENGINE_PATH, FSDP_ENGINE_PATH},
        ),
        ({FSDP_ENGINE_PATH: b"FSDP = 2\n", "verl_omni/workers/engine/fsdp/__init__.py": b"X = 1\n"}, set()),
        (
            {VEOMNI_ENGINE_PATH: b"VEOMNI = 2\n", "verl_omni/workers/engine/fsdp/__init__.py": b"X = 1\n"},
            {VEOMNI_ENGINE_PATH, "verl_omni/workers/engine/fsdp/__init__.py"},
        ),
        ({FSDP_ENGINE_PATH: b"FSDP = 2\n", SHARED_ENGINE_PATH: b"EXPORT = 2\n"}, set()),
        ({FSDP_ENGINE_PATH: b"FSDP = 2\n"}, set()),
    ],
)
def test_vo027_reports_every_backend_file_once_two_backends_change(
    tmp_path: Path, changes: dict[str, bytes], expected: set[str]
) -> None:
    base, head = _scope_pr(
        tmp_path,
        {
            FSDP_ENGINE_PATH: b"FSDP = 1\n",
            VEOMNI_ENGINE_PATH: b"VEOMNI = 1\n",
            MEGATRON_ENGINE_PATH: b"MEGATRON = 1\n",
            SHARED_ENGINE_PATH: b"EXPORT = 1\n",
            "verl_omni/workers/engine/fsdp/__init__.py": b"X = 0\n",
        },
        changes,
    )
    res = _run_checker(tmp_path, base, head)
    assert res.returncode == int(bool(expected)), res.stdout + res.stderr
    assert _reported_codes(res.stdout, "VO027") == expected


@pytest.mark.skipif(shutil.which("ruff") is None, reason="The CI workflow supplies pinned Ruff.")
@pytest.mark.parametrize(
    ("companion", "expected"),
    [
        (FSDP_ENGINE_PATH, {FSDP_ENGINE_PATH}),
        (CORE_PATH, {CORE_PATH}),
        ("verl_omni/agent_loop/single_turn_agent_loop.py", {"verl_omni/agent_loop/single_turn_agent_loop.py"}),
        ("verl_omni/workers/rollout/vllm_rollout/utils.py", {"verl_omni/workers/rollout/vllm_rollout/utils.py"}),
        ("verl_omni/workers/config/diffusion/model.py", set()),
        ("verl_omni/trainer/config/_generated_diffusion_trainer.yaml", set()),
        ("verl_omni/trainer/diffusion/diffusion_algos.py", set()),
        ("verl_omni/trainer/omni/omni_algos.py", set()),
        ("verl_omni/utils/misc/example.py", set()),
        ("verl_omni/pipelines/model_base.py", set()),
        ("verl_omni/pipelines/schedulers/base.py", set()),
        ("tests/workers/test_engine_on_cpu.py", set()),
        ("examples/model/README.md", set()),
    ],
)
def test_vo028_keeps_adapter_packages_out_of_shared_core_prs(
    tmp_path: Path, companion: str, expected: set[str]
) -> None:
    changes = {ALGORITHM_PIPELINE: b"ADAPTER = 2\n", companion: b"CHANGED = 1\n"}
    base, head = _scope_pr(tmp_path, {ALGORITHM_PIPELINE: b"ADAPTER = 1\n"}, changes)
    res = _run_checker(tmp_path, base, head)
    assert res.returncode == int(bool(expected)), res.stdout + res.stderr
    assert _reported_codes(res.stdout, "VO028") == expected


@pytest.mark.skipif(shutil.which("ruff") is None, reason="The CI workflow supplies pinned Ruff.")
def test_vo028_counts_a_deleted_core_file(tmp_path: Path) -> None:
    _git(tmp_path, "init", "-q")
    _write_files(tmp_path, {ALGORITHM_PIPELINE: b"ADAPTER = 1\n", CORE_PATH: b"TRAINER = 1\n"})
    base = _commit(tmp_path)
    (tmp_path / CORE_PATH).unlink()
    (tmp_path / ALGORITHM_PIPELINE).write_bytes(b"ADAPTER = 2\n")
    head = _commit(tmp_path)
    res = _run_checker(tmp_path, base, head)
    assert res.returncode == 1, res.stdout + res.stderr
    assert _reported_codes(res.stdout, "VO028") == {CORE_PATH}


@pytest.mark.skipif(shutil.which("ruff") is None, reason="The CI workflow supplies pinned Ruff.")
@pytest.mark.parametrize(
    ("title", "extra", "expected"),
    [
        ("[trainer, diffusion, perf] feat: fetch trajectories", {}, {"VO028"}),
        ("[1/2][trainer, PERF] fix: faster", {}, {"VO028"}),
        ("[diffusion] feat: faster H3 replay", {}, {"VO028"}),
        ("faster rollout", {}, {"VO028"}),
        ("[BREAKING][perf] refactor: fold the engine", {}, set()),
        ("[diffusion] feat: faster H3 replay", {PIN_FILE: "verl==2\n"}, set()),
    ],
)
def test_scope_rules_follow_the_pr_exemptions(
    tmp_path: Path, title: str, extra: dict[str, str], expected: set[str]
) -> None:
    changes = {
        ALGORITHM_PIPELINE: b"ADAPTER = 2\n",
        CORE_PATH: b"TRAINER = 2\n",
        **{name: source.encode() for name, source in extra.items()},
    }
    base, head = _scope_pr(tmp_path, {ALGORITHM_PIPELINE: b"ADAPTER = 1\n", CORE_PATH: b"TRAINER = 1\n"}, changes)
    res = _run_checker(tmp_path, base, head, {"PR_TITLE": title})
    assert res.returncode == int(bool(expected)), res.stdout + res.stderr
    assert {line.split()[1] for line in res.stdout.splitlines() if line.startswith("'")} == expected


@pytest.mark.skipif(shutil.which("ruff") is None, reason="The CI workflow supplies pinned Ruff.")
@pytest.mark.parametrize(
    ("changes", "title", "expected"),
    [
        ({"tools/big.txt": b"x\n" * (PR_LINE_BUDGET + 1)}, "", {"tools/big.txt"}),
        ({"tools/big.txt": b"x\n" * PR_LINE_BUDGET}, "", set()),
        ({"tools/a.txt": b"x\n" * 3000, "tools/b.txt": b"y\n" * (PR_LINE_BUDGET - 2999)}, "", {"tools/a.txt"}),
        ({"tools/big.txt": b"x\n" * (PR_LINE_BUDGET + 1), PIN_FILE: b"verl==2\n"}, "", set()),
        ({"tools/big.txt": b"x\n" * (PR_LINE_BUDGET + 1)}, "[tool] refactor: rename things", set()),
    ],
)
def test_vo029_bounds_the_whole_diff_and_spares_exempt_prs(
    tmp_path: Path, changes: dict[str, bytes], title: str, expected: set[str]
) -> None:
    base, head = _scope_pr(tmp_path, {"tools/keep.txt": b"k\n"}, changes)
    res = _run_checker(tmp_path, base, head, {"PR_TITLE": title})
    assert res.returncode == int(bool(expected)), res.stdout + res.stderr
    assert _reported_codes(res.stdout, "VO029") == expected


@pytest.mark.skipif(shutil.which("ruff") is None, reason="The CI workflow supplies pinned Ruff.")
def test_vo029_counts_a_moved_file_as_its_edit_and_a_binary_as_nothing(tmp_path: Path) -> None:
    lines = [b"x\n"] * (PR_LINE_BUDGET // 2 + 1)
    base, head = _scope_pr(
        tmp_path,
        {"tools/old.txt": b"".join(lines)},
        {"tools/new.txt": b"".join(lines[:-1]) + b"y\n", "docs/assets/figure.bin": b"\x00\n" * (PR_LINE_BUDGET + 1)},
        remove=("tools/old.txt",),
    )
    res = _run_checker(tmp_path, base, head)
    assert res.returncode == 0, res.stdout + res.stderr


@pytest.mark.skipif(shutil.which("ruff") is None, reason="The CI workflow supplies pinned Ruff.")
@pytest.mark.parametrize(
    ("changes", "title", "expected"),
    [
        ({"tests/fixtures/sample.npy": b"\x93NUMPY"}, "", {"tests/fixtures/sample.npy"}),
        ({"verl_omni/reward_loop/curve.png": b"\x89PNG"}, "", {"verl_omni/reward_loop/curve.png"}),
        ({"examples/demo/clip.WEBM": b"\x00\x00"}, "", {"examples/demo/clip.WEBM"}),
        ({"docs/assets/arch.png": b"\x89PNG"}, "", set()),
        ({"docs/other/arch.svg": b"<svg/>"}, "", set()),
        ({"tests/fixtures/model.pt": b"\x00"}, "[omni] refactor: fold the loop", {"tests/fixtures/model.pt"}),
        ({"examples/demo/weights.ckpt": b"\x00", PIN_FILE: b"verl==2\n"}, "", {"examples/demo/weights.ckpt"}),
        ({"tests/fixtures/pytorch_model.bin": b"\x00\x01"}, "", {"tests/fixtures/pytorch_model.bin"}),
        ({"tools/blob.txt": b"\x00text"}, "", {"tools/blob.txt"}),
        ({"docs/assets/weights.bin": b"\x00"}, "", set()),
    ],
)
def test_ex003_flags_binary_assets_on_every_path_but_docs_assets_even_in_exempt_prs(
    tmp_path: Path, changes: dict[str, bytes], title: str, expected: set[str]
) -> None:
    base, head = _scope_pr(tmp_path, {"tools/keep.txt": b"k\n"}, changes)
    res = _run_checker(tmp_path, base, head, {"PR_TITLE": title})
    assert res.returncode == int(bool(expected)), res.stdout + res.stderr
    assert _reported_codes(res.stdout, "EX003") == expected


@pytest.mark.skipif(shutil.which("ruff") is None, reason="The CI workflow supplies pinned Ruff.")
def test_ex003_ignores_a_deleted_binary(tmp_path: Path) -> None:
    base, head = _scope_pr(
        tmp_path, {"tests/fixtures/sample.npy": b"\x93NUMPY"}, {}, remove=("tests/fixtures/sample.npy",)
    )
    res = _run_checker(tmp_path, base, head)
    assert res.returncode == 0, res.stdout + res.stderr


@pytest.mark.skipif(shutil.which("ruff") is None, reason="The CI workflow supplies pinned Ruff.")
@pytest.mark.parametrize(
    ("module_source", "expected"),
    [
        (
            b'__all__ = ["ActorConfig"]\nfrom dataclasses import dataclass\n\n'
            b"@dataclass\nclass ActorConfig(BaseConfig):\n    lr: float = 1e-6\n"
            b"\n    def __post_init__(self):\n        super().__post_init__()\n        self.lr = float(self.lr)\n",
            set(),
        ),
        (b"from .actor import ActorConfig\n\n__all__ = ['ActorConfig']\n", set()),
        (
            b"def validate_reward_weight_sum(weights):\n    return sum(weights) == 1\n",
            {"verl_omni/workers/config/reward.py"},
        ),
    ],
)
def test_vo028_exempts_a_config_module_only_while_it_defines_no_top_level_function(
    tmp_path: Path, module_source: bytes, expected: set[str]
) -> None:
    changes = {ALGORITHM_PIPELINE: b"ADAPTER = 2\n", "verl_omni/workers/config/reward.py": module_source}
    base, head = _scope_pr(tmp_path, {ALGORITHM_PIPELINE: b"ADAPTER = 1\n"}, changes)
    res = _run_checker(tmp_path, base, head)
    assert res.returncode == int(bool(expected)), res.stdout + res.stderr
    assert _reported_codes(res.stdout, "VO028") == expected


@pytest.mark.skipif(shutil.which("ruff") is None, reason="The CI workflow supplies pinned Ruff.")
def test_vo028_counts_a_deleted_config_module_as_core(tmp_path: Path) -> None:
    module = "verl_omni/workers/config/omni/model.py"
    base, head = _scope_pr(
        tmp_path,
        {
            ALGORITHM_PIPELINE: b"ADAPTER = 1\n",
            module: b'__all__ = ["Cfg"]\n@dataclass\nclass Cfg(BaseConfig):\n    pass\n',
        },
        {ALGORITHM_PIPELINE: b"ADAPTER = 2\n"},
        remove=(module,),
    )
    res = _run_checker(tmp_path, base, head)
    assert res.returncode == 1, res.stdout + res.stderr
    assert _reported_codes(res.stdout, "VO028") == {module}


@pytest.mark.skipif(shutil.which("ruff") is None, reason="The CI workflow supplies pinned Ruff.")
@pytest.mark.parametrize(
    ("base_worker", "head_worker", "expected"),
    [
        (ALPHA + BETA, BETA + ALPHA, {"VO025"}),
        (ALPHA + BETA, BETA + ALPHA + _numbered_block("gamma", 13), {"VO025"}),
        (ALPHA + BETA, BETA + ALPHA + _numbered_block("gamma", 14), set()),
        (
            _numbered_block("alpha", 9) + _numbered_block("beta", 9),
            _numbered_block("beta", 9) + _numbered_block("alpha", 9),
            set(),
        ),
        (ALPHA + BETA, ALPHA + BETA + b"def gamma():\n    return 1\n", set()),
        (ALPHA + BETA, ALPHA, set()),
    ],
)
def test_vo025_flags_mostly_moved_shared_worker_diffs_at_the_ratio_boundary(
    tmp_path: Path, base_worker: bytes, head_worker: bytes, expected: set[str]
) -> None:
    base, head = _worker_pr(tmp_path, base_worker, head_worker, {MECHANISM_PATH: b"MECHANISM = True\n"})
    res = _run_checker(tmp_path, base, head)
    assert res.returncode == int(bool(expected)), res.stdout + res.stderr
    assert {line.split("'")[1] for line in res.stdout.splitlines() if "VO025" in line} == (
        {WORKER_PATH} if expected else set()
    )


@pytest.mark.skipif(shutil.which("ruff") is None, reason="The CI workflow supplies pinned Ruff.")
@pytest.mark.parametrize(
    ("head_worker", "companions"),
    [
        (BETA + ALPHA, {}),
        (
            b"def wrapper():\n" + b"".join(b"    " + line for line in ALPHA.splitlines(keepends=True)) + BETA,
            {MECHANISM_PATH: b"MECHANISM = True\n"},
        ),
    ],
)
def test_vo025_passes_a_standalone_refactor_and_an_in_place_re_indentation(
    tmp_path: Path, head_worker: bytes, companions: dict[str, bytes]
) -> None:
    base, head = _worker_pr(tmp_path, ALPHA + BETA, head_worker, companions)
    res = _run_checker(tmp_path, base, head)
    assert res.returncode == 0, res.stdout + res.stderr


@pytest.mark.skipif(shutil.which("ruff") is None, reason="The CI workflow supplies pinned Ruff.")
@pytest.mark.parametrize("rename_to", [None, "verl_omni/workers/renamed_engine_workers.py"])
def test_vo023_counts_a_deleted_or_renamed_shared_worker(tmp_path: Path, rename_to: str | None) -> None:
    _git(tmp_path, "init", "-q")
    worker = tmp_path / WORKER_PATH
    worker.parent.mkdir(parents=True)
    worker.write_bytes(BASE_WORKER)
    base = _commit(tmp_path)
    if rename_to is None:
        worker.unlink()
    else:
        worker.rename(tmp_path / rename_to)
    pipeline = tmp_path / ALGORITHM_PIPELINE
    pipeline.parent.mkdir(parents=True)
    pipeline.write_bytes(b"ADAPTER = True\n")
    head = _commit(tmp_path)
    res = _run_checker(tmp_path, base, head)
    assert res.returncode == 1, res.stdout + res.stderr
    assert {line.split("'")[1] for line in res.stdout.splitlines() if "VO023" in line} == {WORKER_PATH}


@pytest.mark.skipif(shutil.which("ruff") is None, reason="The CI workflow supplies pinned Ruff.")
@pytest.mark.parametrize("companions", [{}, {MECHANISM_PATH: b"MECHANISM = True\n"}])
def test_a_worker_rename_is_not_its_own_companion_change(tmp_path: Path, companions: dict[str, bytes]) -> None:
    _git(tmp_path, "init", "-q")
    worker = tmp_path / WORKER_PATH
    worker.parent.mkdir(parents=True)
    worker.write_bytes(BASE_WORKER + _numbered_block("gamma", 61))
    base = _commit(tmp_path)
    worker.rename(tmp_path / "verl_omni/workers/renamed_engine_workers.py")
    for name, content in companions.items():
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    head = _commit(tmp_path)
    res = _run_checker(tmp_path, base, head)
    assert res.returncode == int(bool(companions)), res.stdout + res.stderr
    assert ("VO026" in res.stdout) == bool(companions)


@pytest.mark.skipif(shutil.which("ruff") is None, reason="The CI workflow supplies pinned Ruff.")
@pytest.mark.parametrize(
    "title", [None, "[worker] feat: fold DPO into the NFT engine", "[BREAKING][worker] fix: rename"]
)
def test_vo023_still_applies_without_a_refactor_title(tmp_path: Path, title: str | None) -> None:
    _bad_path, bad_bytes, _good_path, _good_bytes = RULE_MATRIX["VO023"]
    base, head = _worker_pr(tmp_path, _WORKER_DIFF_BASE["VO023"], bad_bytes, _WORKER_DIFF_COMPANIONS["VO023"])
    res = _run_checker(tmp_path, base, head, {"PR_TITLE": title} if title else None)
    assert res.returncode == 1, res.stdout + res.stderr
    assert "VO023" in res.stdout


@pytest.mark.skipif(shutil.which("ruff") is None, reason="The CI workflow supplies pinned Ruff.")
@pytest.mark.parametrize(
    "title",
    [
        "[worker] refactor: fold DPO into the NFT engine",
        "[BREAKING][fsdp, worker, diffusion] refactor: fold DPO into the NFT engine",
        "[1/N][BREAKING][trainer] refactor: fold the loops",
    ],
)
def test_a_refactor_title_exempts_the_shared_worker_scope_rules(tmp_path: Path, title: str) -> None:
    for code in ("VO023", "VO025", "VO026"):
        _bad_path, bad_bytes, _good_path, _good_bytes = RULE_MATRIX[code]
        base, head = _worker_pr(tmp_path, _WORKER_DIFF_BASE[code], bad_bytes, _WORKER_DIFF_COMPANIONS[code])
        res = _run_checker(tmp_path, base, head, {"PR_TITLE": title})
        assert res.returncode == 0, (code, res.stdout + res.stderr)


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        ("[worker] refactor: x", True),
        ("  [worker] refactor: x  ", True),
        ("[BREAKING][worker] refactor: x", True),
        ("[1/N][BREAKING][trainer] refactor: x", True),
        ("[worker] feat: refactor the engine", False),
        ("[worker] fix: x", False),
        ("", False),
        (None, False),
    ],
)
def test_is_refactor_reads_the_pr_title_type(title: str | None, expected: bool) -> None:
    from check_pr_lint import is_refactor

    assert is_refactor(title) is expected


@pytest.mark.parametrize(
    ("header", "kind"),
    [("[project.optional-dependencies]", "extra"), ("[dependency-groups]", "group")],
)
def test_a_new_named_dependency_entry_is_not_a_pin_bump(tmp_path: Path, header: str, kind: str) -> None:
    from check_pr_lint import is_pin_bump

    def write_pyproject(*entries: str) -> None:
        pyproject.write_text(
            f'[project]\nname = "x"\ndependencies = ["verl==1"]\n{header}\n' + "\n".join(entries) + "\n",
            encoding="utf-8",
        )

    _git(tmp_path, "init", "-q")
    pyproject = tmp_path / "pyproject.toml"
    write_pyproject('veomni = ["veomni==0.1.12"]')
    base = _commit(tmp_path)
    write_pyproject('veomni = ["veomni==0.1.12"]', 'squim = ["torchaudio"]')
    entry = _commit(tmp_path)
    assert is_pin_bump(base, entry, root=str(tmp_path)) is False, kind
    write_pyproject('veomni = ["veomni==0.1.12", "rich==13.0"]', 'squim = ["torchaudio"]')
    changed_entry = _commit(tmp_path)
    assert is_pin_bump(entry, changed_entry, root=str(tmp_path)) is True
    write_pyproject('veomni = ["veomni[extra]==0.1.16"]', 'squim = ["torchaudio"]', 'npu = ["torch-npu"]')
    with_new_entry = _commit(tmp_path)
    assert is_pin_bump(changed_entry, with_new_entry, root=str(tmp_path)) is True
    write_pyproject('plugin = ["plugin @ git+https://github.com/org/plugin.git@53c4de2"]')
    git_ref = _commit(tmp_path)
    assert is_pin_bump(with_new_entry, git_ref, root=str(tmp_path)) is False, kind
    write_pyproject('plugin = ["plugin @ git+https://github.com/org/plugin.git@1c740e0"]')
    git_ref_bumped = _commit(tmp_path)
    assert is_pin_bump(git_ref, git_ref_bumped, root=str(tmp_path)) is True


@pytest.mark.skipif(shutil.which("ruff") is None, reason="The CI workflow supplies pinned Ruff.")
@pytest.mark.parametrize(
    ("added_lines", "companions", "expected"),
    [
        (60, {MECHANISM_PATH: b"MECHANISM = True\n"}, set()),
        (61, {MECHANISM_PATH: b"MECHANISM = True\n"}, {"VO026"}),
        (61, {}, set()),
        (61, {"tests/workers/test_engine_on_cpu.py": b"def test_engine():\n    pass\n"}, set()),
        (61, {"examples/demo/run.sh": b"python3 t.py\n"}, set()),
    ],
)
def test_vo026_caps_the_shared_worker_diff_when_other_verl_omni_files_change(
    tmp_path: Path, added_lines: int, companions: dict[str, bytes], expected: set[str]
) -> None:
    base, head = _worker_pr(tmp_path, BASE_WORKER, BASE_WORKER + _numbered_block("gamma", added_lines), companions)
    res = _run_checker(tmp_path, base, head)
    assert res.returncode == int(bool(expected)), res.stdout + res.stderr
    assert {line.split("'")[1] for line in res.stdout.splitlines() if "VO026" in line} == (
        {WORKER_PATH} if expected else set()
    )


@pytest.mark.skipif(shutil.which("ruff") is None, reason="The CI workflow supplies pinned Ruff.")
@pytest.mark.parametrize("code", ["VO023", "VO025", "VO026"])
def test_pin_bump_prs_are_exempt_from_the_shared_worker_diff_rules(tmp_path: Path, code: str) -> None:
    _bad_path, bad_bytes, _good_path, _good_bytes = RULE_MATRIX[code]
    companions = {
        **_WORKER_DIFF_COMPANIONS[code],
        PIN_FILE: b"verl @ git+https://github.com/verl-project/verl@abc123\n",
    }
    base, head = _worker_pr(tmp_path, _WORKER_DIFF_BASE[code], bad_bytes, companions)
    res = _run_checker(tmp_path, base, head)
    assert res.returncode == 0, res.stdout + res.stderr
    assert "VO023" not in res.stdout and "VO025" not in res.stdout and "VO026" not in res.stdout


@pytest.mark.skipif(shutil.which("ruff") is None, reason="The CI workflow supplies pinned Ruff.")
@pytest.mark.parametrize("pyproject_change", ["lint-config", "dependency"])
def test_pyproject_change_exempts_the_shared_worker_diff_rules_only_for_a_dependency_bump(
    tmp_path: Path, pyproject_change: str
) -> None:
    _bad_path, bad_bytes, _good_path, _good_bytes = RULE_MATRIX["VO023"]
    _git(tmp_path, "init", "-q")
    worker = tmp_path / WORKER_PATH
    worker.parent.mkdir(parents=True)
    worker.write_bytes(_WORKER_DIFF_BASE["VO023"])
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_bytes(b'[project]\nname = "x"\ndependencies = ["verl==1"]\n')
    base = _commit(tmp_path)
    worker.write_bytes(bad_bytes)
    for name, content in _WORKER_DIFF_COMPANIONS["VO023"].items():
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    pyproject.write_bytes(
        b'[project]\nname = "x"\ndependencies = ["verl==2"]\n'
        if pyproject_change == "dependency"
        else b'[project]\nname = "x"\ndependencies = ["verl==1"]\n[tool.ruff]\nline-length = 100\n'
    )
    head = _commit(tmp_path)
    res = _run_checker(tmp_path, base, head)
    if pyproject_change == "dependency":
        assert res.returncode == 0, res.stdout + res.stderr
    else:
        assert res.returncode == 1, res.stdout + res.stderr
        assert "VO023" in res.stdout


def test_cross_command_ex007_is_not_masked_by_fixing_another_command(tmp_path: Path) -> None:
    _git(tmp_path, "init", "-q")
    recipe = tmp_path / "examples/demo/run_multi.sh"
    recipe.parent.mkdir(parents=True)
    recipe.write_text(
        "#!/usr/bin/env bash\nset -euo pipefail\n"
        'python3 train_a.py trainer.total_epochs=1 trainer.total_epochs=2 "$@"\n'
        'python3 train_b.py trainer.total_epochs=1 "$@"\n',
        encoding="utf-8",
    )
    base = _commit(tmp_path)

    recipe.write_text(
        "#!/usr/bin/env bash\nset -euo pipefail\n"
        'python3 train_a.py trainer.total_epochs=1 "$@"\n'
        'python3 train_b.py trainer.total_epochs=1 trainer.total_epochs=2 "$@"\n',
        encoding="utf-8",
    )
    head = _commit(tmp_path)
    res = subprocess.run([sys.executable, str(CHECKER), base, head], cwd=tmp_path, capture_output=True, text=True)
    assert res.returncode == 1, res.stdout + res.stderr
    assert ":4: EX007" in res.stdout


def test_symlink_ignored_and_example_python_compile_errors_caught(tmp_path: Path) -> None:
    _git(tmp_path, "init", "-q")
    target = tmp_path / "examples/other/target.py"
    target.parent.mkdir(parents=True)
    target.write_text("VALUE = 1\n", encoding="utf-8")
    base = _commit(tmp_path)

    link = tmp_path / "examples/demo/link.py"
    link.parent.mkdir(parents=True)
    os.symlink("../other/target.py", link)
    head_link = _commit(tmp_path)
    ok = subprocess.run([sys.executable, str(CHECKER), base, head_link], cwd=tmp_path, capture_output=True, text=True)
    assert ok.returncode == 0, ok.stdout + ok.stderr

    # Replacing a symlink with a regular file containing a compile-time SyntaxError catches E999.
    link.unlink()
    link.write_text("return 1\n", encoding="utf-8")
    head_bad = _commit(tmp_path)
    bad = subprocess.run(
        [sys.executable, str(CHECKER), head_link, head_bad], cwd=tmp_path, capture_output=True, text=True
    )
    assert bad.returncode == 1, bad.stdout + bad.stderr
    assert "E999" in bad.stdout and "examples/demo/link.py" in bad.stdout


def test_doc_tracker_refs_are_flagged_incrementally(tmp_path: Path) -> None:
    _git(tmp_path, "init", "-q")
    guide = tmp_path / "docs/contributing/guide.md"
    guide.parent.mkdir(parents=True)
    guide.write_text("# Guide\n\nLegacy note (RFC #38).\n", encoding="utf-8")
    contrib = tmp_path / "CONTRIBUTING.md"
    contrib.write_text("# Contributing\n", encoding="utf-8")
    base = _commit(tmp_path)

    guide.write_text("# Guide\n\nLegacy note (RFC #38).\n\nNew detail [Issue].\n", encoding="utf-8")
    contrib.write_text("# Contributing\n\nSee [RFC #942](https://example.invalid/942).\n", encoding="utf-8")
    head = _commit(tmp_path)
    bad = subprocess.run([sys.executable, str(CHECKER), base, head], cwd=tmp_path, capture_output=True, text=True)
    assert bad.returncode == 1, bad.stdout + bad.stderr
    lines = bad.stdout.splitlines()
    assert len(lines) == 2, bad.stdout
    assert any("docs/contributing/guide.md" in ln and "CM005" in ln for ln in lines)
    assert any("CONTRIBUTING.md" in ln and "CM005" in ln for ln in lines)

    guide.write_text("# Guide\n\nLegacy note (RFC #38).\n\nSelf-explanatory detail.\n", encoding="utf-8")
    contrib.write_text("# Contributing\n\nSelf-explanatory guide.\n", encoding="utf-8")
    head_clean = _commit(tmp_path)
    good = subprocess.run(
        [sys.executable, str(CHECKER), base, head_clean], cwd=tmp_path, capture_output=True, text=True
    )
    assert good.returncode == 0, good.stdout + good.stderr


def test_vo030_flags_import_time_asyncio_and_mutated_module_containers_with_scope_accuracy() -> None:
    reward_src = (
        "from asyncio import Lock\n"
        "import threading\n"
        "_LOCK = Lock()\n"
        "_CACHE: dict[str, int] = {}\n"
        "_MODEL_LOCK = threading.Lock()\n"
        "_LOCAL = threading.local()\n"
        "def score(k: str) -> int:\n"
        "    _CACHE[k] = 1\n"
        "    return _CACHE[k]\n"
    )
    reward_hits = list(module_global_file_findings("verl_omni/utils/reward_score/demo.py", ast.parse(reward_src)))
    assert [(ln, code) for ln, code, _msg in reward_hits] == [(3, "VO030"), (4, "VO030")]

    common_src = (
        "import asyncio\n"
        "import threading\n"
        "from collections import Counter\n"
        "from weakref import WeakKeyDictionary\n"
        "FOO_REGISTRY: dict[str, object] = {}\n"
        "_CACHE: dict[str, int] = {}\n"
        "_EVENTS: list[str] = []\n"
        "_COUNTS = Counter()\n"
        "_WEAK: WeakKeyDictionary[object, int] = WeakKeyDictionary()\n"
        "_SEEN: list[int] = []\n"
        "_INIT_LIST: list[str] = []\n"
        "_QUEUE = asyncio.Queue()\n"
        "_GUARD = threading.Lock()\n"
        "class Factory:\n"
        "    pending = asyncio.Queue()\n"
        "def default_q(q=asyncio.Event()):\n"
        "    return q\n"
        "if True:\n"
        "    _INIT_LIST.append('a')\n"
        "def register(name: str, obj: object) -> None:\n"
        "    FOO_REGISTRY[name] = obj\n"
        "def mutates_with_nested_shadow() -> None:\n"
        "    def inner() -> None:\n"
        "        _EVENTS = []\n"
        "        _EVENTS.append('local')\n"
        "    _EVENTS.append('global')\n"
        "def mutates_cache(k: str, obj: object) -> None:\n"
        "    _CACHE[k] = 1\n"
        "    _COUNTS[k] += 1\n"
        "    _WEAK[obj] = 1\n"
        "def make_cb():\n"
        "    return lambda x: _SEEN.append(x)\n"
    )
    common_hits = list(module_global_file_findings("verl_omni/pipelines/demo/common.py", ast.parse(common_src)))
    flagged = {msg.split("'")[1] for _ln, _code, msg in common_hits}
    assert flagged == {
        "_QUEUE",
        "Factory.pending",
        "default_q",
        "_CACHE",
        "_EVENTS",
        "_COUNTS",
        "_WEAK",
        "_SEEN",
    }, common_hits

    shadow_safe_src = (
        "_BUFFERS: list[list[int]] = []\n"
        "_SEEN: list[int] = []\n"
        "cache: dict[str, int] = {}\n"
        "def reset(items: list[list[int]]):\n"
        "    return [_BUFFERS.clear() for _BUFFERS in items]\n"
        "def read():\n"
        "    return _BUFFERS\n"
        "def make_safe_cb():\n"
        "    return lambda _SEEN: _SEEN.append(1)\n"
        "def make_writer(cache: dict[str, int]):\n"
        "    def inner(k: str) -> None:\n"
        "        cache[k] = 1\n"
        "    return inner\n"
    )
    assert list(module_global_file_findings("verl_omni/utils/misc/demo.py", ast.parse(shadow_safe_src))) == []


def test_vo031_vo033_dead_globals_and_single_use_constants(tmp_path: Path) -> None:
    if shutil.which("ruff") is None:
        pytest.skip("The CI workflow supplies pinned Ruff.")
    _git(tmp_path, "init", "-q")
    for rel in ("verl_omni/__init__.py", "verl_omni/utils/misc/__init__.py"):
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("", encoding="utf-8")

    (tmp_path / "verl_omni/utils/misc/constants.py").write_text("DEFAULT_SIZE = 512\n", encoding="utf-8")
    consumer = tmp_path / "verl_omni/utils/misc/consumer.py"
    consumer.write_text(
        "from .constants import DEFAULT_SIZE\n\ndef read_size() -> int:\n    return DEFAULT_SIZE\n",
        encoding="utf-8",
    )
    base = _commit(tmp_path)

    # Deleting the last consumer flags unchanged constants.py; comment/local mention does not keep _LIMIT alive.
    consumer.unlink()
    (tmp_path / "verl_omni/utils/misc/limits.py").write_text("_LIMIT = 32\n", encoding="utf-8")
    (tmp_path / "verl_omni/utils/misc/comment_only.py").write_text(
        "# _LIMIT\n\ndef local_only() -> int:\n    _LIMIT = 10\n    return _LIMIT\n",
        encoding="utf-8",
    )
    # Legitimate module-level bindings must stay clean: exported API, multi-use private constant,
    # compiled regex, long multiline prompt template, and mutable default-arg constant.
    long_prompt = ("Line of prompt guidance for visual alignment.\\n" * 6).strip()
    (tmp_path / "verl_omni/utils/misc/domain.py").write_text(
        "import re\n"
        '__all__ = ["SUPPORTED_MODEL_TYPES", "run", "frames_for"]\n'
        'SUPPORTED_MODEL_TYPES = ("image", "video", "audio")\n'
        "_TARGET_VIDEO_FPS = 25.0\n"
        '_TOKEN_RE = re.compile(r"\\w+")\n'
        f'_PROMPT_TEMPLATE = "{long_prompt}"\n'
        '_DEFAULT_OPTS = {"temperature": 0.7}\n'
        "def run(opts: dict[str, float] = _DEFAULT_OPTS) -> float:\n"
        '    """Return target fps."""\n'
        '    return _TARGET_VIDEO_FPS + len(_TOKEN_RE.findall(_PROMPT_TEMPLATE)) + opts["temperature"]\n'
        "def frames_for(seconds: float) -> float:\n"
        '    """Convert seconds to frames."""\n'
        "    return seconds * _TARGET_VIDEO_FPS\n",
        encoding="utf-8",
    )
    # Single-use unexported constants (in body, as immutable default arg, or single-element set) fail VO033.
    (tmp_path / "verl_omni/utils/misc/slop.py").write_text(
        '_ENGINES = {"engine"}\n'
        "_IMAGE_FACTOR = 28\n"
        "_RETRIES = 3\n"
        "def is_engine(name: str) -> bool:\n"
        "    return name in _ENGINES\n"
        "def scale(size: int) -> int:\n"
        "    return size * _IMAGE_FACTOR\n"
        "def retry(limit: int = _RETRIES) -> int:\n"
        "    return limit\n",
        encoding="utf-8",
    )
    head = _commit(tmp_path)

    res = subprocess.run([sys.executable, str(CHECKER), base, head], cwd=tmp_path, capture_output=True, text=True)
    assert res.returncode == 1, res.stdout + res.stderr
    assert "verl_omni/utils/misc/constants.py" in res.stdout and "DEFAULT_SIZE" in res.stdout and "VO031" in res.stdout
    assert "verl_omni/utils/misc/limits.py" in res.stdout and "_LIMIT" in res.stdout and "VO031" in res.stdout
    assert "verl_omni/utils/misc/slop.py" in res.stdout and "_ENGINES" in res.stdout and "VO033" in res.stdout
    assert "verl_omni/utils/misc/slop.py" in res.stdout and "_IMAGE_FACTOR" in res.stdout and "VO033" in res.stdout
    assert "verl_omni/utils/misc/slop.py" in res.stdout and "_RETRIES" in res.stdout and "VO033" in res.stdout
    assert "verl_omni/utils/misc/domain.py" not in res.stdout


def test_vo032_vo033_config_combined_diagnostic_and_prod_consumers(tmp_path: Path) -> None:
    if shutil.which("ruff") is None:
        pytest.skip("The CI workflow supplies pinned Ruff.")
    _git(tmp_path, "init", "-q")
    for rel in (
        "verl_omni/__init__.py",
        "verl_omni/workers/__init__.py",
        "verl_omni/workers/config/__init__.py",
        "verl_omni/utils/misc/__init__.py",
        "verl_omni/utils/reward_score/__init__.py",
    ):
        file_path = tmp_path / rel
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text("", encoding="utf-8")

    legacy_reward = tmp_path / "verl_omni/utils/reward_score/legacy.py"
    legacy_reward.write_text(
        "_CACHE: dict[str, int] = {}\n"
        "_STATE = 0\n"
        "def run() -> int:\n"
        "    global _STATE\n"
        "    _STATE += 1\n"
        '    _CACHE["k"] = _STATE\n'
        "    return _STATE\n",
        encoding="utf-8",
    )
    base = _commit(tmp_path)

    legacy_reward.write_text(
        "_CACHE: dict[str, int] = {}\n"
        "_STATE = 0\n"
        "def run() -> int:\n"
        "    global _STATE\n"
        "    _STATE += 1\n"
        '    _CACHE["k"] = _STATE\n'
        "    return _STATE + 0\n",
        encoding="utf-8",
    )

    cfg = tmp_path / "verl_omni/workers/config/sample.py"
    cfg.write_text(
        '__all__ = ["MODES", "EXPORTED_FOR_EXAMPLE", "DEAD_CFG", "SampleConfig"]\n'
        'MODES = ("a", "b")\n'
        'EXPORTED_FOR_EXAMPLE = ("x",)\n'
        "DEAD_CFG = 9\n"
        '_DEFAULT_TPL = "tpl"\n'
        "_RETRIES = 3\n"
        "class SampleConfig:\n"
        '    """Config."""\n'
        "    tpl: str = _DEFAULT_TPL\n"
        '    mode: str = "a"\n'
        "    def validate(self, retries: int = _RETRIES) -> int:\n"
        '        """Validate config."""\n'
        "        if self.mode not in MODES:\n"
        "            raise ValueError(self.mode)\n"
        "        return retries\n",
        encoding="utf-8",
    )
    (tmp_path / "tests").mkdir(exist_ok=True)
    (tmp_path / "tests/test_sample_on_cpu.py").write_text(
        "from verl_omni.workers.config.sample import MODES\nassert MODES\n",
        encoding="utf-8",
    )
    (tmp_path / "examples").mkdir(exist_ok=True)
    (tmp_path / "examples/demo.py").write_text(
        "from verl_omni.workers.config.sample import EXPORTED_FOR_EXAMPLE\nprint(EXPORTED_FOR_EXAMPLE)\n",
        encoding="utf-8",
    )
    head = _commit(tmp_path)

    res = subprocess.run([sys.executable, str(CHECKER), base, head], cwd=tmp_path, capture_output=True, text=True)
    assert res.returncode == 1, res.stdout + res.stderr
    assert "verl_omni/utils/reward_score/legacy.py" not in res.stdout
    assert "EXPORTED_FOR_EXAMPLE" not in res.stdout
    assert "DEAD_CFG" in res.stdout and "VO031" in res.stdout
    assert "MODES" in res.stdout and "VO032" in res.stdout and "SampleConfig.validate" in res.stdout
    assert "_DEFAULT_TPL" in res.stdout and "VO033" in res.stdout and "SampleConfig" in res.stdout
    assert "_RETRIES" in res.stdout and "VO033" in res.stdout and "SampleConfig.validate" in res.stdout

    cfg.write_text(
        '__all__ = ["EXPORTED_FOR_EXAMPLE", "SampleConfig"]\n'
        'EXPORTED_FOR_EXAMPLE = ("x",)\n'
        "class SampleConfig:\n"
        '    """Config."""\n'
        '    tpl: str = "tpl"\n'
        '    mode: str = "a"\n'
        "    def validate(self, retries: int = 3) -> int:\n"
        '        """Validate config."""\n'
        '        valid_modes = ("a", "b")\n'
        "        if self.mode not in valid_modes:\n"
        "            raise ValueError(self.mode)\n"
        "        return retries\n",
        encoding="utf-8",
    )
    head_clean = _commit(tmp_path)
    good = subprocess.run(
        [sys.executable, str(CHECKER), base, head_clean], cwd=tmp_path, capture_output=True, text=True
    )
    assert good.returncode == 0, good.stdout + good.stderr


def test_vo030_respects_lexical_import_scope_and_deferred_lambda_factories() -> None:
    # Function-local asyncio import must not poison a module-level threading.Lock(),
    # and deferred default_factory lambdas, generator expressions, and shadowed lambda params stay clean.
    clean_src = (
        "import asyncio\n"
        "from asyncio import Lock as AsyncLock\n"
        "import threading\n"
        "from dataclasses import dataclass, field\n"
        "from threading import Lock\n"
        "_LOCK = Lock()\n"
        "_DEFERRED_GEN = (asyncio.Lock() for _ in range(2))\n"
        "_SHADOWED_IIFE = (lambda AsyncLock: AsyncLock())(threading.Lock)\n"
        "@dataclass\n"
        "class Holder:\n"
        "    lock: asyncio.Lock = field(default_factory=lambda: asyncio.Lock())\n"
        "def helper() -> object:\n"
        "    from asyncio import Lock\n"
        "    return Lock()\n"
    )
    assert list(module_global_file_findings("verl_omni/utils/misc/demo.py", ast.parse(clean_src))) == []

    # Eagerly evaluated lambda default argument, immediately invoked lambda, generator outer iterable,
    # unaliased asyncio submodule import, nested subscript writes/mutations, multi-target assign/delete,
    # and mutable comprehensions all trigger VO030.
    eager_and_nested_src = (
        "import asyncio\n"
        "import asyncio.exceptions\n"
        "from collections import defaultdict\n"
        "FACTORY = lambda lock=asyncio.Lock(): lock\n"
        "IMMEDIATE = (lambda: asyncio.Lock())()\n"
        "GEN_ITER = (x for x in (asyncio.Lock(),))\n"
        "AFTER_SUBMOD = asyncio.Lock()\n"
        "_BY_KEY: defaultdict[str, list[int]] = defaultdict(list)\n"
        "_NESTED: dict[str, dict[str, int]] = {}\n"
        "_MULTI: dict[str, int] = {}\n"
        "_DEL_TARGET: dict[str, int] = {}\n"
        '_COMP_DICT = {k: 0 for k in ("a",)}\n'
        "_COMP_LIST = [x for x in ()]\n"
        "_COMP_SET = {x for x in ()}\n"
        "def mutate(k: str) -> None:\n"
        "    local: dict[str, int] = {}\n"
        "    _BY_KEY[k].append(1)\n"
        "    _NESTED[k][k] = 1\n"
        '    local["a"] = _MULTI["a"] = 1\n'
        '    del local["a"], _DEL_TARGET["a"]\n'
        '    _COMP_DICT["a"] = 1\n'
        "    _COMP_LIST.append(1)\n"
        "    _COMP_SET.add(1)\n"
    )
    hits = list(module_global_file_findings("verl_omni/utils/misc/demo.py", ast.parse(eager_and_nested_src)))
    flagged = {msg.split("'")[1] for _ln, _code, msg in hits}
    assert flagged == {
        "FACTORY",
        "IMMEDIATE",
        "GEN_ITER",
        "AFTER_SUBMOD",
        "_BY_KEY",
        "_NESTED",
        "_MULTI",
        "_DEL_TARGET",
        "_COMP_DICT",
        "_COMP_LIST",
        "_COMP_SET",
    }, hits


def test_vo031_vo033_edge_cases_quoted_annotations_dynamic_all_and_module_matching(tmp_path: Path) -> None:
    if shutil.which("ruff") is None:
        pytest.skip("The CI workflow supplies pinned Ruff.")
    _git(tmp_path, "init", "-q")
    for rel in (
        "verl_omni/__init__.py",
        "verl_omni/utils/misc/__init__.py",
        "verl_omni/workers/__init__.py",
        "verl_omni/workers/config/__init__.py",
    ):
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("", encoding="utf-8")

    # Base: constants.py (no __all__) consumed via fully qualified import, plus an invalid relative import in base.
    consts = tmp_path / "verl_omni/utils/misc/constants.py"
    consts.write_text("DEFAULT_SIZE = 512\nKEEP_PUBLIC = 1\n", encoding="utf-8")
    fq_consumer = tmp_path / "verl_omni/utils/misc/fq_consumer.py"
    fq_consumer.write_text(
        "import verl_omni.utils.misc.constants\n\n"
        "def read_size() -> int:\n"
        "    return verl_omni.utils.misc.constants.DEFAULT_SIZE\n",
        encoding="utf-8",
    )
    bad_rel = tmp_path / "verl_omni/bad_rel.py"
    bad_rel.write_text("from .. import nonexistent\n\n_ = nonexistent\n", encoding="utf-8")
    (tmp_path / "verl_omni/workers/config/other.py").write_text('MODES = ("x",)\n', encoding="utf-8")
    (tmp_path / "verl_omni/workers/config/other_consumer.py").write_text(
        "from verl_omni.workers.config.other import MODES\n\ndef get_modes() -> tuple[str, ...]:\n    return MODES\n",
        encoding="utf-8",
    )
    base = _commit(tmp_path)

    fq_consumer.unlink()
    consts.write_text("# comment\nDEFAULT_SIZE = 512\nKEEP_PUBLIC = 1\n", encoding="utf-8")
    bad_rel.unlink()
    (tmp_path / "verl_omni/utils/misc/forward_ref.py").write_text(
        'from pathlib import Path\n_Path = Path\ndef read(path: "_Path") -> str:\n    return str(path)\n',
        encoding="utf-8",
    )
    (tmp_path / "verl_omni/utils/misc/dynamic_all.py").write_text(
        '__all__ = list(("LIMIT", "get_limit"))\nLIMIT = 32\ndef get_limit() -> int:\n    return LIMIT\n',
        encoding="utf-8",
    )
    (tmp_path / "verl_omni/workers/config/target.py").write_text(
        '__all__ = ["MODES", "TargetConfig"]\n'
        'MODES = ("a", "b")\n'
        "class TargetConfig:\n"
        '    """Config."""\n'
        '    mode: str = "a"\n'
        "    def validate(self) -> None:\n"
        '        """Validate mode."""\n'
        "        if self.mode not in MODES:\n"
        "            raise ValueError(self.mode)\n",
        encoding="utf-8",
    )
    head = _commit(tmp_path)

    res = subprocess.run([sys.executable, str(CHECKER), base, head], cwd=tmp_path, capture_output=True, text=True)
    assert res.returncode == 1, res.stdout + res.stderr
    assert "verl_omni/utils/misc/constants.py" in res.stdout and "DEFAULT_SIZE" in res.stdout and "VO031" in res.stdout
    assert "KEEP_PUBLIC" not in res.stdout
    assert "verl_omni/workers/config/target.py" in res.stdout and "MODES" in res.stdout and "VO032" in res.stdout
    assert "verl_omni/utils/misc/forward_ref.py" not in res.stdout
    assert "verl_omni/utils/misc/dynamic_all.py" not in res.stdout


def test_vo031_vo033_reassignments_tables_alias_reuse_renames_and_trainer_config(tmp_path: Path) -> None:
    if shutil.which("ruff") is None:
        pytest.skip("The CI workflow supplies pinned Ruff.")
    _git(tmp_path, "init", "-q")
    for rel in (
        "verl_omni/__init__.py",
        "verl_omni/utils/misc/__init__.py",
        "verl_omni/trainer/__init__.py",
        "verl_omni/trainer/config/__init__.py",
    ):
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("", encoding="utf-8")

    # Base: old_consts.py consumed by old_consumer.py; limits.py consumed via an alias reused in another function.
    old_consts = tmp_path / "verl_omni/utils/misc/old_consts.py"
    old_consts.write_text("ORPHAN_AFTER_RENAME = 99\n", encoding="utf-8")
    old_consumer = tmp_path / "verl_omni/utils/misc/old_consumer.py"
    old_consumer.write_text(
        "from verl_omni.utils.misc.old_consts import ORPHAN_AFTER_RENAME\n"
        "def read_old() -> int:\n"
        "    return ORPHAN_AFTER_RENAME\n",
        encoding="utf-8",
    )
    (tmp_path / "verl_omni/utils/misc/other_mod.py").write_text("OTHER = 1\n", encoding="utf-8")
    (tmp_path / "verl_omni/utils/misc/alias_user.py").write_text(
        "import verl_omni.utils.misc.shared_limits as mod\n"
        "def read_limit() -> int:\n"
        "    return mod._SHARED_LIMIT\n"
        "def read_other() -> int:\n"
        "    import verl_omni.utils.misc.other_mod as mod\n"
        "    return mod.OTHER\n",
        encoding="utf-8",
    )
    base = _commit(tmp_path)

    # Rename defining module while deleting its last consumer -> VO031 must follow the rename.
    old_consumer.unlink()
    old_consts.rename(tmp_path / "verl_omni/utils/misc/renamed_consts.py")
    # Consumer reuses alias `mod` across functions -> _SHARED_LIMIT stays alive.
    (tmp_path / "verl_omni/utils/misc/shared_limits.py").write_text("_SHARED_LIMIT = 42\n", encoding="utf-8")
    # Public non-_ constants without __all__, lookup tables, top-level compound/match reassignments,
    # and dynamically reflected own-file constants stay clean.
    (tmp_path / "verl_omni/utils/misc/safe_patterns.py").write_text(
        "from types import MappingProxyType\n"
        "PUBLIC_FACTOR = 28\n"
        'PUBLIC_ENGINES = {"engine"}\n'
        '_RENAMES = {"a": "b", "c": "d"}\n'
        '_TABLE = MappingProxyType({"x": 1, "y": 2})\n'
        '_KEYS = ("k1", "k2")\n'
        "_HAS_EXT = False\n"
        "_MATCH_CAP = 0\n"
        "_REFLECTED = 32\n"
        "_REFLECTED_DEFAULT = 64\n"
        "_ONLY_DYNAMIC = 128\n"
        "try:\n"
        "    import math as _m\n"
        "    _HAS_EXT = bool(_m)\n"
        "except ImportError:\n"
        "    pass\n"
        "match 1:\n"
        "    case _MATCH_CAP:\n"
        "        pass\n"
        "def inspect(k: str, limit: int = _REFLECTED_DEFAULT) -> object:\n"
        "    return (\n"
        "        PUBLIC_FACTOR,\n"
        "        k in PUBLIC_ENGINES,\n"
        "        _RENAMES.get(k),\n"
        "        _TABLE.get(k),\n"
        "        k in _KEYS,\n"
        "        _HAS_EXT,\n"
        "        _MATCH_CAP,\n"
        "        _REFLECTED,\n"
        "        limit,\n"
        "    )\n"
        "def reflect() -> tuple[object, object, object]:\n"
        '    return globals()["_REFLECTED"], globals().get("_REFLECTED_DEFAULT"), globals()["_ONLY_DYNAMIC"]\n',
        encoding="utf-8",
    )
    # verl_omni/trainer/config/ is also covered by VO032 and VO033.
    (tmp_path / "verl_omni/trainer/config/demo.py").write_text(
        '__all__ = ["TRAIN_MODES", "DemoTrainerConfig"]\n'
        'TRAIN_MODES = ("a", "b")\n'
        '_DEFAULT_MODE = "a"\n'
        "class DemoTrainerConfig:\n"
        '    """Config."""\n'
        "    mode: str = _DEFAULT_MODE\n"
        "    def validate(self) -> None:\n"
        '        """Validate mode."""\n'
        "        if self.mode not in TRAIN_MODES:\n"
        "            raise ValueError(self.mode)\n",
        encoding="utf-8",
    )
    head = _commit(tmp_path)

    res = subprocess.run([sys.executable, str(CHECKER), base, head], cwd=tmp_path, capture_output=True, text=True)
    assert res.returncode == 1, res.stdout + res.stderr
    assert "verl_omni/utils/misc/renamed_consts.py" in res.stdout and "ORPHAN_AFTER_RENAME" in res.stdout
    assert "VO031" in res.stdout
    assert "verl_omni/utils/misc/shared_limits.py" not in res.stdout
    assert "verl_omni/utils/misc/safe_patterns.py" not in res.stdout
    assert "verl_omni/trainer/config/demo.py" in res.stdout and "TRAIN_MODES" in res.stdout and "VO032" in res.stdout
    assert "verl_omni/trainer/config/demo.py" in res.stdout and "_DEFAULT_MODE" in res.stdout and "VO033" in res.stdout
