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

"""Automatic LoRA checkpoint export with real Diffusers and PEFT reload."""

import importlib
import json
import runpy
import sys
from copy import deepcopy
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from diffusers import QwenImageTransformer2DModel
from hydra import compose, initialize_config_dir
from peft import LoraConfig, PeftModel, get_peft_model
from safetensors.torch import load_file

from verl_omni.model_merger.fsdp_model_merger import _lora_task_type_from_actor_config
from verl_omni.workers.engine.fsdp.utils.fsdp_utils import _merge_fsdp_lora_tensors, _to_peft_lora_key


@pytest.fixture
def api(monkeypatch):
    # Isolate training/GPU registration; checkpoint I/O and PEFT remain real.
    before = set(sys.modules)
    root = Path(__file__).parents[2]
    # The engine packages are stubbed too: their real ``__init__`` files register FSDP engines, and the
    # teardown below drops the modules without undoing that registration.
    for name in (
        "verl_omni",
        "verl_omni.utils",
        "verl_omni.workers",
        "verl_omni.workers.engine",
        "verl_omni.workers.engine.fsdp",
        "verl_omni.workers.engine.fsdp.utils",
    ):
        if name not in sys.modules:
            package = ModuleType(name)
            package.__path__ = [str(root.joinpath(*name.split(".")))]
            monkeypatch.setitem(sys.modules, name, package)
    # Import the real upstream module first so verl's sibling modules keep their real bindings;
    # the mock intercepts verl_omni's own imports and falls through to the real module otherwise.
    real_upstream = importlib.import_module("verl.workers.engine.fsdp.utils.fsdp_utils")
    upstream = ModuleType("verl.workers.engine.fsdp.utils.fsdp_utils")
    for name in ("fsdp_version", "collect_lora_params", "layered_summon_lora_params"):
        setattr(upstream, name, Mock(side_effect=AssertionError("Offline export must not call live FSDP")))
    upstream.__getattr__ = lambda attr: getattr(real_upstream, attr)
    monkeypatch.setitem(sys.modules, upstream.__name__, upstream)
    yield importlib.import_module("verl_omni.workers.engine.fsdp.utils.fsdp_utils")
    for name in set(sys.modules) - before:
        if name.startswith("verl_omni."):
            sys.modules.pop(name, None)


@pytest.fixture
def case(tmp_path):
    torch.manual_seed(12)
    base = QwenImageTransformer2DModel(
        patch_size=2,
        in_channels=16,
        out_channels=4,
        num_layers=1,
        attention_head_dim=16,
        num_attention_heads=2,
        joint_attention_dim=16,
        axes_dims_rope=(4, 6, 6),
    )
    source, target, base_dir = tmp_path / "actor", tmp_path / "export", tmp_path / "base"
    base.save_pretrained(base_dir)
    base.save_config(source / "huggingface")
    model = deepcopy(base)
    config = LoraConfig(r=2, lora_alpha=4, target_modules=["to_q", "to_v", "to_out.0"])
    model.add_adapter(config, adapter_name="default")
    model.add_adapter(deepcopy(config), adapter_name="old")
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_B" in name:
                param.normal_()
    (source / "fsdp_config.json").write_text(json.dumps({"FSDP_version": 2, "world_size": 1}))
    (source / "lora_train_meta.json").write_text(json.dumps({"r": 2, "lora_alpha": 4, "task_type": "CAUSAL_LM"}))
    state = {key: value.clone() for key, value in model.state_dict().items() if "lora_" in key}
    rank_file = source / "model_world_size_1_rank_0.pt"
    torch.save(state, rank_file)
    command = [
        "merge",
        "--backend=fsdp",
        f"--local_dir={source}",
        f"--target_dir={target}",
        f"--base_model={base_dir}",
        "--output-format=transformer",
        "--trust-checkpoint",
    ]
    return SimpleNamespace(
        source=source, target=target, rank_file=rank_file, model=model, base=base, state=state, command=command
    )


def run_cli(monkeypatch, arguments):
    monkeypatch.setattr(sys, "argv", ["model_merger", *arguments])
    runpy.run_module("verl_omni.model_merger", run_name="__main__")


def test_peft_lora_key_preserves_dit_by_default_and_strips_when_requested():
    assert (
        _to_peft_lora_key("dit.transformer_blocks.0.attn.to_q.lora_A.default.weight")
        == "base_model.model.dit.transformer_blocks.0.attn.to_q.lora_A.weight"
    )
    assert (
        _to_peft_lora_key("dit.transformer_blocks.0.attn.to_q.lora_A.default.weight", strip_dit_prefix=True)
        == "base_model.model.transformer_blocks.0.attn.to_q.lora_A.weight"
    )
    assert (
        _to_peft_lora_key(
            "base_model.model.dit.transformer_blocks.0.attn.to_q.lora_B.default.weight", strip_dit_prefix=True
        )
        == "base_model.model.transformer_blocks.0.attn.to_q.lora_B.weight"
    )
    assert (
        _to_peft_lora_key("transformer_blocks.0.attn.to_q.lora_A.default.weight", strip_dit_prefix=True)
        == "base_model.model.transformer_blocks.0.attn.to_q.lora_A.weight"
    )


def test_merge_fsdp_lora_rejects_normalized_key_collisions(tmp_path):
    rank_file = tmp_path / "rank.pt"
    torch.save(
        {
            "dit.proj.lora_A.default.weight": torch.ones(2, 2),
            "proj.lora_A.default.weight": torch.zeros(2, 2),
        },
        rank_file,
    )

    with pytest.raises(ValueError, match="Duplicate LoRA adapter key after normalization"):
        _merge_fsdp_lora_tensors([rank_file], strip_dit_prefix=True)

    preserved, _ = _merge_fsdp_lora_tensors([rank_file])
    assert set(preserved) == {
        "base_model.model.dit.proj.lora_A.weight",
        "base_model.model.proj.lora_A.weight",
    }


def test_lora_task_type_requires_an_actor_config_marker():
    with pytest.raises(ValueError, match="Cannot determine LoRA task_type"):
        _lora_task_type_from_actor_config({"hidden_size": 16})


def test_lora_task_type_ignores_veomni_native_diffusion_config():
    actor_config = {
        "model_type": "MiniMaxH3DiTModel",
        "architectures": ["MiniMaxH3DiTModel"],
        "attention_head_dim": 32,
        "hidden_size": 16,
    }
    assert _lora_task_type_from_actor_config(actor_config) is None


def test_lora_task_type_defaults_to_causal_for_transformers_configs():
    assert _lora_task_type_from_actor_config({"model_type": "custom_arch"}) == "CAUSAL_LM"
    assert (
        _lora_task_type_from_actor_config(
            {"model_type": "custom_arch", "architectures": ["CustomForSequenceClassification"]}
        )
        == "CAUSAL_LM"
    )


def test_lora_task_type_detects_causal_lm_architecture_fallback():
    actor_config = {"model_type": "custom_omni", "architectures": ["CustomOmniForConditionalGeneration"]}
    assert _lora_task_type_from_actor_config(actor_config) == "CAUSAL_LM"


@pytest.mark.parametrize("adapter_name", ["default", "old"])
@pytest.mark.parametrize("full_checkpoint", [False, True])
def test_cli_auto_export_and_reload(api, case, monkeypatch, capsys, adapter_name, full_checkpoint):
    if full_checkpoint:
        state = {
            "_fsdp_wrapped_module.base_model.model." + key.replace(".lora_", "._fsdp_wrapped_module.lora_"): value
            for key, value in case.model.state_dict().items()
        }
        (case.source / "fsdp_config.json").write_text(json.dumps({"FSDP_version": 2, "world_size": 2}))
        case.rank_file.unlink()
        for rank in range(2):
            torch.save(state, case.source / f"model_world_size_2_rank_{rank}.pt")
    else:
        # LoRA-only export does not need the base model on disk or a new output mode.
        case.command = [arg for arg in case.command if not arg.startswith(("--base_model=", "--output-format="))]
        case.command.append("--base_model=original/base")
    if adapter_name != "default":
        case.command.append(f"--adapter-name={adapter_name}")
    run_cli(monkeypatch, case.command)
    result = json.loads(capsys.readouterr().out.splitlines()[-1])
    adapter_dir = case.target / "lora_adapter"
    assert result["output_dir"] == str(case.target if full_checkpoint else adapter_dir)
    config = json.loads((adapter_dir / "adapter_config.json").read_text())
    assert config["task_type"] is None
    assert set(config["target_modules"]) == {"to_q", "to_v", "to_out.0"}
    assert (config["r"], config["lora_alpha"]) == (2, 4)
    weights = load_file(adapter_dir / "adapter_model.safetensors")
    assert set(weights) == {
        "base_model.model." + key.replace(f".{adapter_name}.weight", ".weight")
        for key in case.state
        if f".{adapter_name}.weight" in key
    }
    base = deepcopy(case.base)
    if full_checkpoint:
        base = QwenImageTransformer2DModel.from_pretrained(case.target, local_files_only=True)
        for key, value in base.state_dict().items():
            torch.testing.assert_close(value, case.base.state_dict()[key], rtol=0, atol=0)
        run_cli(monkeypatch, ["test", "--backend=fsdp", f"--test_hf_dir={case.target}"])
    else:
        assert not (case.target / "config.json").exists()
        assert not (case.target / "diffusion_pytorch_model.safetensors").exists()
    restored = PeftModel.from_pretrained(base, adapter_dir)
    case.model.set_adapter(adapter_name)
    case.model.eval()
    case.model.set_attention_backend("native")
    base.set_attention_backend("native")
    inputs = dict(
        hidden_states=torch.randn(1, 4, 16),
        encoder_hidden_states=torch.randn(1, 3, 16),
        encoder_hidden_states_mask=torch.ones(1, 3, dtype=torch.bool),
        timestep=torch.tensor([0.5]),
        img_shapes=[[(1, 2, 2)]],
    )
    with torch.no_grad():
        torch.testing.assert_close(restored(**inputs).sample, case.model(**inputs).sample)
    run_cli(monkeypatch, ["test", "--backend=fsdp", f"--test_hf_dir={adapter_dir}"])
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["integrity"] == "passed"


def test_lora_only_causal_lm_export_and_reload(api, tmp_path, monkeypatch, capsys):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(12)
    base = Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=64,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
        )
    )
    source, target = tmp_path / "actor", tmp_path / "export"
    base.config.save_pretrained(source / "huggingface")
    model = get_peft_model(deepcopy(base), LoraConfig(r=2, lora_alpha=4, target_modules=["q_proj", "v_proj"]))
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_B" in name:
                param.normal_()
    (source / "fsdp_config.json").write_text(json.dumps({"FSDP_version": 2, "world_size": 1}))
    (source / "lora_train_meta.json").write_text(json.dumps({"r": 2, "lora_alpha": 4, "task_type": "CAUSAL_LM"}))
    torch.save(
        {key: value.clone() for key, value in model.state_dict().items() if "lora_" in key},
        source / "model_world_size_1_rank_0.pt",
    )
    run_cli(
        monkeypatch,
        [
            "merge",
            "--backend=fsdp",
            f"--local_dir={source}",
            f"--target_dir={target}",
            "--base_model=original/base",
            "--trust-checkpoint",
        ],
    )
    adapter_dir = target / "lora_adapter"
    config = json.loads((adapter_dir / "adapter_config.json").read_text())
    assert config["task_type"] == "CAUSAL_LM"
    assert set(config["target_modules"]) == {"q_proj", "v_proj"}
    restored = PeftModel.from_pretrained(deepcopy(base), adapter_dir).eval()
    input_ids = torch.randint(0, 64, (1, 5))
    with torch.no_grad():
        torch.testing.assert_close(restored(input_ids).logits, model.eval()(input_ids).logits)
    run_cli(monkeypatch, ["test", "--backend=fsdp", f"--test_hf_dir={adapter_dir}"])
    assert json.loads(capsys.readouterr().out.splitlines()[-1])["integrity"] == "passed"

    # The adapter config and manifest must agree on the task type.
    config["task_type"] = None
    (adapter_dir / "adapter_config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="conflicts with manifest"):
        run_cli(monkeypatch, ["test", "--backend=fsdp", f"--test_hf_dir={adapter_dir}"])

    # A malformed manifest task type is a validation error, not a TypeError.
    manifest_path = adapter_dir / "merge_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["task_type"] = ["CAUSAL_LM"]
    manifest_path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="causal LM PEFT LoRA"):
        run_cli(monkeypatch, ["test", "--backend=fsdp", f"--test_hf_dir={adapter_dir}"])

    # Without the actor HF config the adapter type cannot be determined, so export fails.
    (source / "huggingface" / "config.json").unlink()
    with pytest.raises(FileNotFoundError):
        run_cli(
            monkeypatch,
            [
                "merge",
                "--backend=fsdp",
                f"--local_dir={source}",
                f"--target_dir={tmp_path / 'export_no_config'}",
                "--base_model=original/base",
                "--trust-checkpoint",
            ],
        )
    assert not (tmp_path / "export_no_config").exists()


@pytest.mark.parametrize("fault", ["missing_metadata", "unknown_adapter"])
def test_invalid_adapter_export_leaves_no_output(api, case, monkeypatch, fault):
    if fault == "missing_metadata":
        (case.source / "lora_train_meta.json").unlink()
    elif fault == "unknown_adapter":
        case.command.append("--adapter-name=absent")
    with pytest.raises((ValueError, FileNotFoundError)):
        run_cli(monkeypatch, case.command)
    assert not case.target.exists()
    assert not list(case.target.parent.glob(".export.merge*"))


@pytest.mark.parametrize(
    "overrides,expected", [([], False), (["actor_rollout_ref.actor.checkpoint.save_lora_only=true"], True)]
)
def test_lora_checkpoint_config_override(overrides, expected):
    config_dir = Path(__file__).parents[2] / "verl_omni/trainer/config"
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        config = compose(config_name="diffusion_trainer", overrides=overrides)
    assert config.actor_rollout_ref.actor.checkpoint.save_lora_only is expected


@pytest.mark.parametrize("config_name", ["diffusion_trainer", "omni_trainer"])
@pytest.mark.parametrize("override,expected", [(None, False), ("true", True)])
def test_lora_only_checkpoint_config_per_family(config_name, override, expected):
    config_dir = Path(__file__).parents[2] / "verl_omni/trainer/config"
    overrides = [] if override is None else [f"actor_rollout_ref.actor.checkpoint.save_lora_only={override}"]
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        config = compose(config_name=config_name, overrides=overrides)
    assert config.actor_rollout_ref.actor.checkpoint.save_lora_only is expected


@pytest.mark.parametrize("normalized", [False, True])
@pytest.mark.parametrize("replica_delta", [0, 1])
def test_legacy_export_keeps_metadata_configuration(api, case, normalized, replica_delta):
    expected = {
        "base_model.model." + key.replace(".default.weight", ".weight"): value
        for key, value in case.state.items()
        if ".default.weight" in key
    }
    (case.source / "fsdp_config.json").write_text(json.dumps({"world_size": 2}))
    case.rank_file.unlink()
    for rank in range(2):
        state = {}
        for key, value in case.state.items():
            if normalized and ".default.weight" not in key:
                continue
            key = key.replace(".default.weight", ".weight") if normalized else key
            key = "_fsdp_wrapped_module." + key.replace(".lora_", "._fsdp_wrapped_module.lora_")
            state[key] = value + rank * replica_delta
        torch.save(state, case.source / f"model_world_size_2_rank_{rank}.pt")
    if replica_delta:
        with pytest.raises(ValueError, match="replicas disagree"):
            api.export_fsdp_lora_adapter(case.source, case.target, "original/base")
        assert not case.target.exists()
        return
    summary = api.export_fsdp_lora_adapter(case.source, case.target, "original/base")
    assert summary["world_size"] == 2
    config = json.loads((case.target / "adapter_config.json").read_text())
    assert config["task_type"] == "CAUSAL_LM"
    assert config["r"] == 2
    weights = load_file(case.target / "adapter_model.safetensors")
    assert weights.keys() == expected.keys()
    for key in expected:
        torch.testing.assert_close(weights[key], expected[key], rtol=0, atol=0)
