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
"""Run recipe shells with inert external services, then compose their trainer argv on CPU."""

import pickle
import re
import shutil
import subprocess
import warnings
from dataclasses import astuple, dataclass, field
from functools import cached_property
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hydra import compose, initialize_config_dir
from hydra._internal.config_loader_impl import ConfigLoaderImpl
from hydra._internal.config_repository import ConfigRepository
from hydra._internal.utils import get_args_parser
from hydra.core.config_search_path import SearchPathQuery
from hydra.core.global_hydra import GlobalHydra
from omegaconf import DictConfig

ROOT = Path(__file__).resolve().parents[2]
_CONFIG = ROOT / "verl_omni/trainer/config"
# Mirror each trainer's @hydra.main(config_name=...) here to avoid importing the trainers.
_CONFIG_NAMES = {
    "verl_omni.trainer.main_omni": "omni_trainer",
    "verl_omni.trainer.main_diffusion": "diffusion_trainer",
    "verl_omni.trainer.main_diffusion_v1": "diffusion_trainer",
    "verl.trainer.main_ppo": "ppo_trainer",
}

# PATH stubs also catch exec, nested bash and commands piped through tee.
_PYTHON = r"""
printf '%s\0' "$#" "${VERL_USE_EXTERNAL_MODULES:-}" "$@" >> "$CAPTURE"
case "$*" in
    *get_device_capability*) echo '(9, 0)' ;;
    *torch.version.hip*) echo cuda ;;
esac
"""


@dataclass
class Invocation:
    """One trainer invocation and the setup calls that preceded it."""

    argv: list[str]
    modules: str = ""
    builders: list[list[str]] = field(default_factory=list)

    @cached_property
    def cli(self):
        return get_args_parser().parse_args(self.argv[2:])


def _prepare(root: Path) -> None:
    root.mkdir()
    (root / "LICENSE").touch()
    for directory in ("examples", "tests/special_e2e"):
        for source in (ROOT / directory).rglob("*"):
            if source.suffix in {".sh", ".jinja", ".yaml"}:
                target = root / source.relative_to(ROOT)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(source, target)

    tools = root / "bin"
    tools.mkdir()
    commands = "bash dirname basename date mkdir mktemp readlink realpath cat tee awk grep sort wc seq env ls id tr"
    for name in (commands + " cut sed head").split():
        executable = shutil.which(name)
        assert executable is not None, f"Missing required command: {name}"
        (tools / name).symlink_to(executable)
    stubs = {
        "python": _PYTHON,
        "python3": _PYTHON,
        "nvidia-smi": r"printf 'NVIDIA H100 %s\n' {0..7}",
        "npu-smi": r"[[ $MOCK_NPU == 1 ]] && printf '| %s | Ascend950DT | OK |\n' {0..7}",
    }
    for name in (*stubs, "git", "ray", "nsys", "rm", "chmod"):
        stub = tools / name
        stub.write_text("#!/bin/bash\n" + stubs.get(name, "exit 0") + "\n")
        stub.chmod(0o755)
    # Only stop the background GPU monitor. A foreground sleep can separate two trainer calls.
    (root / "startup").write_text(
        # BSD wc pads the count, which splits unquoted LTX overrides.
        "if [[ $OSTYPE == darwin* ]]; then wc() { command wc \"$@\" | sed 's/^[[:space:]]*//'; }; fi\n"
        'source() { [[ "$1" == */set_env.sh ]] || builtin source "$@"; }\n'
        "sleep() { if [[ ${FUNCNAME[1]:-} == start_leak_monitor ]]; then exit 0; fi; }\n"
    )


def prepare_launchers(tmp_path_factory):
    """Share the script tree and Hydra caches within one launcher test module."""
    root = tmp_path_factory.mktemp("launcher")
    _prepare(root / "repo")

    # Hydra normally re-reads the same YAML tree for every argv. Cache the parsed
    # sources and merged defaults only. Each compose still resolves the groups,
    # enables struct mode and applies all overrides to a fresh copy.
    load = ConfigRepository.load_config
    merge = ConfigLoaderImpl._compose_config_from_defaults_list
    configs, schemas = {}, {}

    def sources(repo):
        return tuple((src.scheme(), src.path) for src in repo.get_sources())

    def load_once(repo, config_path):
        key = (sources(repo), config_path)
        if key not in configs:
            configs[key] = pickle.dumps(load(repo, config_path))
        return pickle.loads(configs[key])

    def merge_once(loader, defaults, repo):
        key = (sources(repo), tuple(astuple(item) for item in defaults))
        if key not in schemas:
            schemas[key] = pickle.dumps(merge(loader, defaults, repo))
        return pickle.loads(schemas[key])

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ConfigRepository, "load_config", load_once)
        patch.setattr(ConfigLoaderImpl, "_compose_config_from_defaults_list", merge_once)
        yield root


def capture_launcher(script: Path, tmp_path: Path, *args: str, **env: str) -> list[Invocation]:
    """Capture NUL-delimited argv, preserving quoting, duplicates and wrapper precedence."""
    root = tmp_path / "repo"
    if not root.exists():
        _prepare(root)
    with TemporaryDirectory(dir=tmp_path) as work:
        capture = Path(work) / "calls"
        capture.touch()
        result = subprocess.run(
            ["bash", str(script.relative_to(ROOT)), *args],
            env={
                "PATH": str(root / "bin"),
                "BASH_ENV": str(root / "startup"),
                "CAPTURE": str(capture),
                "PROFILE_FINALIZE_TIMEOUT_S": "0",
                "TMPDIR": work,
                "HOME": work,
                "OUTPUT_DIR": str(Path(work) / "output"),
                "VERL_USE_EXTERNAL_MODULES": "existing",
                **env,
            },
            cwd=root,
            text=True,
            capture_output=True,
            timeout=10,
        )
        calls = iter(capture.read_bytes().decode().split("\0")[:-1])
        trainers, builders = [], []
        for count in calls:
            modules = next(calls)
            argv = [next(calls) for _ in range(int(count))]
            # Python options such as -u can precede -m. Hydra only sees arguments after the module.
            module_args = argv[argv.index("-m") :] if "-m" in argv else []
            if len(module_args) >= 2 and ".trainer.main_" in module_args[1]:
                trainers.append(Invocation(module_args, modules, builders.copy()))
            else:
                builders.append(argv)
        # A stub trainer cannot produce the metrics, checkpoints or profiler reports
        # that some wrappers inspect after training.
        if result.returncode:
            missing_output = {
                "run_sd35_medium_ocr_replay.sh": "run left no metrics",
                "run_qwen3_omni_multimodal_offline_mllm_dpo_lora_smoke.sh": "Expected FSDP LoRA actor checkpoint",
                "run_qwen_image_ocr_fsdp2_benchmark_nsys.sh": "reports did not become complete",
            }.get(script.name)
            if not trainers or result.returncode != 1 or not missing_output or missing_output not in result.stderr:
                result.check_returncode()
        if not trainers:
            raise AssertionError(f"{script} did not invoke a trainer: {result.stderr[-1000:]}")
        return trainers


def compose_launcher(invocation: Invocation) -> DictConfig:
    """Apply the selected entrypoint's defaults and all overrides via Hydra's CLI parser."""
    module = invocation.argv[1]
    assert module in _CONFIG_NAMES, f"Unknown Hydra trainer: {module}"
    cli = invocation.cli
    config = _CONFIG
    if module == "verl.trainer.main_ppo":
        import verl

        config = Path(verl.__file__).parent / "trainer/config"
    if cli.config_path:
        config = config.parent / cli.config_path
    with initialize_config_dir(config_dir=str(config), version_base=None), warnings.catch_warnings():
        # Otherwise Hydra can treat +group=option as a plain string when its provider is missing.
        warnings.filterwarnings("error", r"provider=hydra\.searchpath\b.*, path=.+ is not available\.", UserWarning)
        if cli.config_dir:
            loader = GlobalHydra.instance().config_loader()
            search = loader.get_search_path()
            search.prepend(
                provider="command-line", path=f"file://{cli.config_dir}", anchor=SearchPathQuery(provider="schema")
            )
            loader.repository.initialize_sources(search)
        return compose(config_name=cli.config_name or _CONFIG_NAMES[module], overrides=cli.overrides)


def assert_minicpm_gspo_config(invocation: Invocation, config: DictConfig) -> None:
    """The MiniCPM-o recipes and smoke share packed inputs, frozen towers and rollout sampling defaults."""
    assert invocation.argv[:2] == ["-m", "verl_omni.trainer.main_omni"]
    policy = config.actor_rollout_ref
    assert policy.model.trust_remote_code is True
    assert policy.model.lora.merge is True
    assert policy.model.use_remove_padding is True
    for tower in ("vpm", "apm"):
        assert re.fullmatch(policy.model.exclude_modules, f"model.{tower}.proj")
    assert policy.rollout.name == "vllm_omni"
    assert policy.rollout.load_format == "safetensors"
    engine = policy.rollout.engine_kwargs.vllm_omni
    assert engine.pipeline_name == "minicpmo_4_5"
    assert engine.output_mode == "ar"
    assert config.data.custom_cls.path == "pkg://verl_omni.utils.dataset.omni_rl_datasets"
    assert config.data.custom_cls.name == "MiniCPMORLHFDataset"
    assert config.data.mm_processor_kwargs.sampling_rate == 16000
    assert config.data.apply_chat_template_kwargs.enable_thinking is False
    assert config.reward.reward_manager.source == "register"
    assert config.reward.reward_manager.name == "minicpm_naive"
    assert config.reward.custom_reward_function.path == "verl_omni/utils/reward_score/choice_reward.py"
    assert config.reward.custom_reward_function.name == "compute_score"

    # Inheriting the training defaults keeps rollout and training log probabilities aligned.
    keys = {arg.partition("=")[0].lstrip("+") for arg in invocation.argv[2:]}
    assert not any("override_config" in key or "attn_implementation" in key for key in keys)
    assert keys.isdisjoint(f"actor_rollout_ref.rollout.{key}" for key in ("temperature", "top_p", "top_k"))
