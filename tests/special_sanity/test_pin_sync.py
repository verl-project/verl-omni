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

"""Enforce that the git pins in pyproject.toml match the .github/ pin files.

The core dependencies carry vllm-omni and verl as
direct-URL git pins, while CI workflows and the ROCm/NPU Dockerfiles install
the same packages from .github/vllm_omni_pin.txt and .github/verl_pin.txt.
A drift between the two sources silently splits the stack; this check makes
it a failure. Also checks that CI and RTD install the CPU build of the
project's vllm pin, and that the NPU/ROCm Dockerfiles and NPU sync script
stay within pyproject's version bounds, and that the vllm, flash-attn and diffusers
versions restated in Dockerfiles, docs and launcher headers equal pyproject's.
"""

import re
import runpy
import subprocess
import sys
import tomllib
from pathlib import Path
from unittest.mock import patch

import pytest
from packaging.version import Version

REPO_ROOT = Path(__file__).resolve().parents[2]

PIN_FILES = {
    "vllm-omni": ".github/vllm_omni_pin.txt",
    "verl": ".github/verl_pin.txt",
}
# A PEP 440 release or pre-release version, without epoch or local segment; a dot only counts
# when more of the version follows, so a sentence period never joins the token.
VERSION_PATTERN = r"([0-9][0-9A-Za-z]*(?:\.[0-9A-Za-z]+)*)"
# pyproject requirement -> (regexes whose group 1 is the restated version, files that restate it).
RESTATED_PINS: dict[str, tuple[str | tuple[str, ...], tuple[str, ...]]] = {
    "vllm==": (
        (
            rf'(?:vllm==|vllm-openai-(?:rocm|xpu):v|VLLM_(?:REF="|VERSION=)v){VERSION_PATTERN}',
            rf"-b v{VERSION_PATTERN} https://github\.com/vllm-project/vllm\.git",
            rf"`VLLM_VERSION`\s*\|\s*`v{VERSION_PATTERN}",
        ),
        (
            "docker/Dockerfile.npu",
            "docker/Dockerfile.rocm",
            "docker/Dockerfile.rocm-prebuilt",
            "docker/Dockerfile.xpu",
            "docs/contributing/gpu_smoke_tests.md",
            "docs/start/engine_backends.md",
            "docs/start/install.md",
            "docs/start/install_npu.md",
            "docs/start/install_rocm.md",
            "docs/start/install_xpu.md",
        ),
    ),
    "flash-attn==": (rf"`flash-attn` {VERSION_PATTERN}", ("docs/start/install.md",)),
}
DIFFUSERS_PINNED_SURFACES = (
    "docker/Dockerfile.npu",
    "docker/Dockerfile.rocm",
    "docker/Dockerfile.rocm-prebuilt",
    "tests/npu_smoke/sync_npu_stack.sh",
)
# Launchers whose Requires header names a diffusers floor; each must keep stating it.
DIFFUSERS_FLOOR_LAUNCHERS = (
    "run_diffusionart_qwen_image.sh",
    "run_diffusionnft_qwen_image.sh",
    "run_dual_grpo_qwen_image_async_reward.sh",
    "run_flowgrpo_qwen_image.sh",
    "run_flowgrpo_qwen_image_edit.sh",
    "run_flowgrpo_qwen_image_separate.sh",
    "run_flowgrpo_qwen_image_v1_separate_async.sh",
    "run_online_dpo_qwen_image.sh",
)
DIFFUSERS_PIN_PATTERN = rf"diffusers=={VERSION_PATTERN}"
DIFFUSERS_FLOOR_PATTERN = rf"diffusers\s*>=\s*{VERSION_PATTERN}"


def _toml_git_pins() -> dict[str, str]:
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())
    pins: dict[str, str] = {}
    reqs: list[str] = list(pyproject["project"]["dependencies"])
    for deps in pyproject["project"]["optional-dependencies"].values():
        reqs.extend(deps)
    for dep in reqs:
        m = re.match(r"([A-Za-z0-9_.-]+)\s*@\s*git\+https://[^@]+@([0-9a-f]{40})$", dep)
        if m:
            pins[m.group(1)] = m.group(2)
    return pins


def test_git_pins_match_pin_files() -> None:
    toml_pins = _toml_git_pins()
    for name, rel_path in PIN_FILES.items():
        file_pin = (REPO_ROOT / rel_path).read_text().strip()
        assert name in toml_pins, (
            f"{name} has no git pin in pyproject.toml; "
            f"either add it next to the {rel_path} consumer or drop the pin file"
        )
        assert toml_pins[name] == file_pin, (
            f"{name} pin mismatch: pyproject.toml has {toml_pins[name]}, {rel_path} has {file_pin}"
        )


@pytest.mark.parametrize("version", ["0.33.0", "0.34.0"])
def test_vllm_cpu_install_uses_project_pin(version: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "pyproject.toml").write_text(f'[project]\ndependencies = ["vllm=={version}"]\n')
    with patch("subprocess.run") as install:
        runpy.run_path(str(REPO_ROOT / ".github/install_vllm_cpu.py"), run_name="__main__")
    (args,) = install.call_args.args
    assert f"vllm=={version}+cpu" in args
    assert args[args.index("--find-links") + 1] == f"https://wheels.vllm.ai/{version}/cpu/vllm/"


def test_vllm_cpu_install_retries_transient_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "pyproject.toml").write_text('[project]\ndependencies = ["vllm==0.35.0"]\n')
    monkeypatch.setenv("RETRY_MAX_ATTEMPTS", "3")
    monkeypatch.setenv("RETRY_DELAY_SECONDS", "0")

    attempts = 0

    def flaky_run(cmd, check=False):
        nonlocal attempts
        attempts += 1
        if attempts < 2:
            raise subprocess.CalledProcessError(1, cmd)

    with patch("subprocess.run", side_effect=flaky_run), patch("time.sleep") as sleep:
        runpy.run_path(str(REPO_ROOT / ".github/install_vllm_cpu.py"), run_name="__main__")
    assert attempts == 2
    assert [call.args for call in sleep.call_args_list] == [(0,)]
    assert "::warning::" in capsys.readouterr().err

    persistent_attempts = 0

    def always_fail(cmd, check=False):
        nonlocal persistent_attempts
        persistent_attempts += 1
        raise subprocess.CalledProcessError(2, cmd)

    monkeypatch.setenv("RETRY_DELAY_SECONDS", "5")
    with (
        patch("subprocess.run", side_effect=always_fail),
        patch("time.sleep") as sleep,
        pytest.raises(subprocess.CalledProcessError),
    ):
        runpy.run_path(str(REPO_ROOT / ".github/install_vllm_cpu.py"), run_name="__main__")
    assert persistent_attempts == 3
    assert [call.args for call in sleep.call_args_list] == [(5,), (10,)]
    assert capsys.readouterr().err.count("::warning::") == 2

    monkeypatch.setenv("RETRY_MAX_ATTEMPTS", "")
    monkeypatch.setenv("RETRY_DELAY_SECONDS", "0")
    with (
        patch("subprocess.run", side_effect=always_fail),
        patch("time.sleep") as sleep,
        pytest.raises(subprocess.CalledProcessError),
    ):
        runpy.run_path(str(REPO_ROOT / ".github/install_vllm_cpu.py"), run_name="__main__")
    assert persistent_attempts == 6
    assert [call.args for call in sleep.call_args_list] == [(0,), (0,)]
    assert capsys.readouterr().err.count("::warning::") == 2

    for bad_key, bad_val in (("RETRY_MAX_ATTEMPTS", "0"), ("RETRY_DELAY_SECONDS", "08")):
        monkeypatch.setenv("RETRY_MAX_ATTEMPTS", "3")
        monkeypatch.setenv("RETRY_DELAY_SECONDS", "0")
        monkeypatch.setenv(bad_key, bad_val)
        with pytest.raises(SystemExit, match=bad_key):
            runpy.run_path(str(REPO_ROOT / ".github/install_vllm_cpu.py"), run_name="__main__")


def test_ci_and_rtd_use_vllm_cpu_installer() -> None:
    workflows = REPO_ROOT / ".github/workflows"
    targets = [workflows / f"{name}.yml" for name in ("cpu_unit_tests", "doc", "sanity", "type-coverage-check")]
    for path in [*targets, REPO_ROOT / ".readthedocs.yaml"]:
        commands = [line.strip().removeprefix("- ") for line in path.read_text().splitlines()]
        assert "python .github/install_vllm_cpu.py" in commands, path


def _version(v: str) -> tuple[int, ...]:
    return tuple(int(p) for p in v.split("."))


def _spec_bounds(spec: str) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return ``(lower, upper)`` for a ``>=X,<=?Y`` requirement."""
    lo = re.search(r">=\s*([0-9.]+)", spec)
    hi = re.search(r"<=?\s*([0-9.]+)", spec)
    assert lo and hi, f"unparsable version spec: {spec}"
    return _version(lo.group(1)), _version(hi.group(1))


def test_secondary_pin_surfaces_track_pyproject() -> None:
    """Restatements of pyproject pins (NPU/ROCm Dockerfiles, NPU sync) must not drift outside them."""
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())
    reqs: list[str] = list(pyproject["project"]["dependencies"])
    for deps in pyproject["project"]["optional-dependencies"].values():
        reqs.extend(deps)
    tf_spec = next(r for r in reqs if r.startswith("transformers"))
    kernels_pin = next(r for r in reqs if r.startswith("kernels==")).split("==")[1]
    py_lo, py_hi = _spec_bounds(tf_spec)

    npu_dockerfile = (REPO_ROOT / "docker/Dockerfile.npu").read_text()
    npu_spec = re.search(
        r"transformers\s*(>=\s*[0-9.]+\s*,\s*<=?\s*[0-9.]+)",
        npu_dockerfile,
    ).group(1)
    npu_lo, npu_hi = _spec_bounds(npu_spec)
    assert py_lo <= npu_lo and npu_hi <= py_hi, (
        f"docker/Dockerfile.npu transformers '{npu_spec}' extends outside pyproject's {tf_spec}"
    )

    sync_script = (REPO_ROOT / "tests/npu_smoke/sync_npu_stack.sh").read_text()
    sync_spec = re.search(
        r"pip_install\s+'transformers\s*(>=\s*[0-9.]+\s*,\s*<=?\s*[0-9.]+)",
        sync_script,
    ).group(1)
    sync_lo, sync_hi = _spec_bounds(sync_spec)
    assert py_lo <= sync_lo and sync_hi <= py_hi, (
        f"tests/npu_smoke/sync_npu_stack.sh transformers '{sync_spec}' extends outside pyproject's {tf_spec}"
    )

    transferqueue_pin = next(r for r in reqs if r.startswith("TransferQueue==")).split("==")[1]
    sync_transferqueue = re.search(r"TransferQueue==([0-9.]+)", sync_script).group(1)
    assert sync_transferqueue == transferqueue_pin, (
        f"tests/npu_smoke/sync_npu_stack.sh pins TransferQueue=={sync_transferqueue} "
        f"but pyproject pins TransferQueue=={transferqueue_pin}"
    )

    docker_transferqueue = re.search(r"TransferQueue==([0-9.]+)", npu_dockerfile).group(1)
    assert docker_transferqueue == transferqueue_pin, (
        f"docker/Dockerfile.npu pins TransferQueue=={docker_transferqueue} "
        f"but pyproject pins TransferQueue=={transferqueue_pin}"
    )

    rocm_kernels = re.search(r"kernels==([0-9.]+)", (REPO_ROOT / "docker/Dockerfile.rocm").read_text()).group(1)
    assert rocm_kernels == kernels_pin, (
        f"docker/Dockerfile.rocm pins kernels=={rocm_kernels} but pyproject pins kernels=={kernels_pin}"
    )


def test_npu_stack_surfaces_agree() -> None:
    """The NPU image, in-job sync, and docs must restate one stack."""
    dockerfile = (REPO_ROOT / "docker/Dockerfile.npu").read_text()
    sync_script = (REPO_ROOT / "tests/npu_smoke/sync_npu_stack.sh").read_text()
    workflow = (REPO_ROOT / ".github/workflows/npu_smoke.yml").read_text()
    doc = (REPO_ROOT / "docs/contributing/npu_smoke_tests.md").read_text()

    torch_npu_docker = re.findall(r"torch-npu==([0-9a-z.]+)", dockerfile)
    torch_npu_sync = re.findall(r"TORCH_NPU_PIN=\"([0-9a-z.]+)\"", sync_script)
    assert torch_npu_docker and set(torch_npu_docker) == set(torch_npu_sync), (
        f"docker/Dockerfile.npu torch-npu pins {sorted(set(torch_npu_docker))} != "
        f"tests/npu_smoke/sync_npu_stack.sh pins {sorted(set(torch_npu_sync))}"
    )

    triton_docker = set(re.findall(r"triton-ascend==([0-9a-z.]+)", dockerfile))
    triton_sync = set(re.findall(r"TRITON_ASCEND_PIN=\"([0-9a-z.]+)\"", sync_script))
    assert triton_docker and triton_docker == triton_sync, (
        f"docker/Dockerfile.npu triton-ascend pins {sorted(triton_docker)} != "
        f"tests/npu_smoke/sync_npu_stack.sh pins {sorted(triton_sync)}"
    )

    # FLA NPU variant differs per SOC lane; the version must not.
    fla_docker = set(re.findall(r"flash-linear-attention-npu-a\d==([0-9.]+)", dockerfile))
    fla_sync = set(re.findall(r"flash-linear-attention-npu-a\d==([0-9.]+)", sync_script))
    assert fla_docker and fla_docker == fla_sync, (
        f"docker/Dockerfile.npu flash-linear-attention-npu versions {sorted(fla_docker)} != "
        f"tests/npu_smoke/sync_npu_stack.sh versions {sorted(fla_sync)}"
    )

    diffusers_docker = _restated_versions("docker/Dockerfile.npu", DIFFUSERS_PIN_PATTERN)
    diffusers_sync = _restated_versions("tests/npu_smoke/sync_npu_stack.sh", DIFFUSERS_PIN_PATTERN)
    assert diffusers_docker == diffusers_sync, (
        f"docker/Dockerfile.npu pins diffusers=={sorted(diffusers_docker)} but "
        f"tests/npu_smoke/sync_npu_stack.sh pins diffusers=={sorted(diffusers_sync)}"
    )

    workflow_tag = re.search(r"image:\s*\S*pr-verl-omni-a2:(\S+)", workflow)
    doc_tag = re.search(r"pr-verl-omni-a2:(\S+)", doc)
    assert workflow_tag and doc_tag, "npu smoke image tag missing from workflow or docs"
    assert workflow_tag.group(1) == doc_tag.group(1), (
        f".github/workflows/npu_smoke.yml runs pr-verl-omni-a2:{workflow_tag.group(1)} but "
        f"docs/contributing/npu_smoke_tests.md documents pr-verl-omni-a2:{doc_tag.group(1)}"
    )


def _pyproject_requirement(prefix: str) -> str:
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())
    reqs: list[str] = list(pyproject["project"]["dependencies"])
    for deps in pyproject["project"]["optional-dependencies"].values():
        reqs.extend(deps)
    return next(r for r in reqs if r.startswith(prefix))


def _restated_versions(rel_path: str, patterns: str | tuple[str, ...]) -> set[str]:
    """Return every version that ``rel_path`` restates under ``patterns``; at least one is required."""
    text = (REPO_ROOT / rel_path).read_text()
    versions = set()
    for pattern in (patterns,) if isinstance(patterns, str) else patterns:
        versions.update(re.findall(pattern, text))
    assert versions, f"{rel_path} no longer restates a version; update the mirror list in test_pin_sync.py"
    return versions


def _pyproject_floor(prefix: str) -> str:
    return re.search(rf">=\s*{VERSION_PATTERN}", _pyproject_requirement(prefix)).group(1)


def _meets_floor(version: str, floor: str) -> bool:
    """PEP 440 ordering: 0.43 equals 0.43.0, and 0.43.0rc1 is below it."""
    return Version(version) >= Version(floor)


def _check_restated_pin(requirement: str, rel_path: str) -> None:
    """A command, base-image tag or sentence that restates a pin must carry pyproject's version."""
    patterns = RESTATED_PINS[requirement][0]
    pinned = _pyproject_requirement(requirement).split("==")[1]
    restated = _restated_versions(rel_path, patterns)
    assert restated == {pinned}, (
        f"{rel_path} restates {requirement}{sorted(restated)} but pyproject pins {requirement}{pinned}"
    )


@pytest.mark.parametrize(
    ("requirement", "rel_path"),
    [(requirement, rel_path) for requirement, (_, rel_paths) in RESTATED_PINS.items() for rel_path in rel_paths],
)
def test_restated_pin_matches_pyproject(requirement: str, rel_path: str) -> None:
    """Every version a listed file restates equals pyproject's pin."""
    _check_restated_pin(requirement, rel_path)


@pytest.mark.parametrize("bumped_line", ["ARG VLLM_VERSION=v", "#     --build-arg VLLM_VERSION=v"])
def test_vllm_guard_catches_a_rocm_build_arg_bump(
    bumped_line: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Bumping only the ROCm build arg, not the prose, must fail the vllm guard."""
    pinned = _pyproject_requirement("vllm==").split("==")[1]
    dockerfile = (REPO_ROOT / "docker/Dockerfile.rocm").read_text()
    old = f"{bumped_line}{pinned}"
    assert dockerfile.count(old) == 1, f"docker/Dockerfile.rocm no longer carries {old!r}"
    (tmp_path / "docker").mkdir()
    (tmp_path / "docker/Dockerfile.rocm").write_text(dockerfile.replace(old, f"{bumped_line}99.0.0"))
    (tmp_path / "pyproject.toml").write_text((REPO_ROOT / "pyproject.toml").read_text())
    monkeypatch.setattr(sys.modules[__name__], "REPO_ROOT", tmp_path)
    with pytest.raises(AssertionError, match="99.0.0"):
        _check_restated_pin("vllm==", "docker/Dockerfile.rocm")


@pytest.mark.parametrize("rel_path", DIFFUSERS_PINNED_SURFACES)
def test_diffusers_pin_meets_pyproject_floor(rel_path: str) -> None:
    """The NPU and ROCm installs pin diffusers exactly; that version must satisfy pyproject's floor."""
    floor = _pyproject_floor("diffusers")
    installed = _restated_versions(rel_path, DIFFUSERS_PIN_PATTERN)
    assert all(_meets_floor(v, floor) for v in installed), (
        f"{rel_path} pins diffusers {sorted(installed)} below pyproject's diffusers>={floor}"
    )


@pytest.mark.parametrize("name", DIFFUSERS_FLOOR_LAUNCHERS)
def test_e2e_launcher_states_the_diffusers_floor(name: str) -> None:
    """A guarded launcher's Requires header names a diffusers floor that pyproject still allows."""
    floor = _pyproject_floor("diffusers")
    rel_path = f"tests/special_e2e/{name}"
    stated = _restated_versions(rel_path, DIFFUSERS_FLOOR_PATTERN)
    assert all(_meets_floor(v, floor) for v in stated), f"{rel_path} is below pyproject's diffusers>={floor}"


@pytest.mark.parametrize(
    "sample",
    [
        "vllm==0.33.0rc1",
        "vllm-openai-rocm:v0.33.0rc1",
        "vllm-openai-xpu:v0.33.0rc1",
        'VLLM_REF="v0.33.0rc1"',
        "ARG VLLM_VERSION=v0.33.0rc1",
        "-b v0.33.0rc1 https://github.com/vllm-project/vllm.git",
        "`VLLM_VERSION` | `v0.33.0rc1`",
        "pins vllm==0.33.0.",
    ],
)
def test_vllm_patterns_keep_the_whole_version(sample: str) -> None:
    """A pre-release suffix is part of the version; a sentence period is not."""
    versions = {v for pattern in RESTATED_PINS["vllm=="][0] for v in re.findall(pattern, sample)}
    assert versions == {"0.33.0rc1" if "rc1" in sample else "0.33.0"}, versions


@pytest.mark.parametrize(
    ("version", "floor", "meets"),
    [
        ("0.43", "0.43.0", True),
        ("0.43.0", "0.43", True),
        ("0.43.0rc1", "0.43.0", False),
        ("0.43.0.dev1", "0.43", False),
    ],
)
def test_meets_floor_orders_pep_440(version: str, floor: str, meets: bool) -> None:
    assert _meets_floor(version, floor) is meets


def test_diffusers_floor_launchers_are_all_listed() -> None:
    """A launcher that starts or stops stating a diffusers floor must update the guarded list."""
    stating = {
        path.name
        for path in (REPO_ROOT / "tests/special_e2e").glob("run_*.sh")
        if re.search(DIFFUSERS_FLOOR_PATTERN, path.read_text())
    }
    assert stating == set(DIFFUSERS_FLOOR_LAUNCHERS), (
        f"tests/special_e2e launchers stating a diffusers>= floor {sorted(stating)} != "
        f"DIFFUSERS_FLOOR_LAUNCHERS {sorted(DIFFUSERS_FLOOR_LAUNCHERS)}"
    )
