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
"""CPU checks for LoRA support in the VeOmni diffusion engine."""

import asyncio
import builtins
import json
import shutil
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
import torch
from filelock import Timeout

from verl_omni.utils.misc.config import LoRASettings

# The engine imports veomni, which the CPU CI does not install.
pytest.importorskip("veomni")
import verl_omni.workers.engine.veomni.diffusion_impl as veomni_impl
import verl_omni.workers.engine.veomni.lora_utils as veomni_lora_utils
from tests.workers.veomni_lora_helpers import export_veomni_params, make_veomni_engine
from verl_omni.workers.config.diffusion import DiffusionModelConfig

veomni_lora = pytest.importorskip("veomni.lora")


def _lora_settings(*, enabled=True, merge=False) -> LoRASettings:
    return LoRASettings(
        rank=8 if enabled else 0,
        alpha=16,
        adapter_path=None,
        merge=merge,
        adapters=("default",),
        enabled=enabled,
    )


class _Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.to_q = torch.nn.Linear(8, 8, bias=False)
        self.to_k = torch.nn.Linear(8, 8, bias=False)


class _ToyTransformer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.transformer_blocks = torch.nn.ModuleList([_Block()])
        self.proj_out = torch.nn.Linear(8, 8, bias=False)


def _lora_module(target_modules=("to_q", "to_k")):
    config = veomni_lora.VeOmniLoraConfig(r=4, lora_alpha=8, target_modules=list(target_modules))
    return veomni_lora.VeOmniLoraModel(_ToyTransformer(), config)


# --------------------------------------------------------------------------
# lora_config translation
# --------------------------------------------------------------------------


def test_lora_config_is_empty_without_lora():
    engine = make_veomni_engine()
    assert engine._build_veomni_lora_config() == {}
    assert engine.get_lora_peft_config() is None


def test_lora_config_maps_verl_omni_fields_to_veomni_names():
    engine = make_veomni_engine(lora_rank=64, lora_alpha=128, target_modules=["to_q", "to_k"])

    config = engine._build_veomni_lora_config()

    assert config["rank"] == 64
    assert config["alpha"] == 128
    # VeOmni calls the target list ``lora_modules``.
    assert config["lora_modules"] == ["to_q", "to_k"]
    assert "lora_adapter" not in config


def test_lora_config_requires_pinned_veomni_lora(monkeypatch):
    engine = make_veomni_engine(lora_rank=64, target_modules=["to_q"])
    real_import = builtins.__import__

    def import_without_veomni_lora(name, *args, **kwargs):
        if name == "veomni.lora":
            raise ModuleNotFoundError(name, name=name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_without_veomni_lora)
    with pytest.raises(RuntimeError, match=r"veomni==0\.1\.14"):
        engine._build_veomni_lora_config()


def test_lora_config_forwards_the_adapter_path_for_resume():
    engine = make_veomni_engine(lora_rank=64, target_modules=["to_q"], lora_adapter_path="/tmp/adapter")
    assert engine._build_veomni_lora_config()["lora_adapter"] == "/tmp/adapter"


def test_lora_config_allows_all_linear_when_loading_an_adapter():
    """VeOmni rebuilds the targets from adapter_config.json, so the default target list is unused."""
    engine = make_veomni_engine(target_modules="all-linear", lora_adapter_path="/tmp/adapter")
    assert engine._build_veomni_lora_config()["lora_adapter"] == "/tmp/adapter"


def test_lora_config_rejects_all_linear():
    """VeOmni has no ``all-linear`` shorthand and would inject zero adapters."""
    engine = make_veomni_engine(lora_rank=64, target_modules="all-linear")

    with pytest.raises(ValueError, match="all-linear"):
        engine._build_veomni_lora_config()


def test_veomni_really_matches_nothing_for_all_linear():
    """Guards the reason the check above exists, not just the check itself."""
    config = veomni_lora.VeOmniLoraConfig(r=4, lora_alpha=8, target_modules="all-linear")
    from veomni.lora.mapping import find_target_linear_names

    assert find_target_linear_names(_ToyTransformer(), config) == []


# --------------------------------------------------------------------------
# weight export
# --------------------------------------------------------------------------


@pytest.mark.parametrize("lora_rank", [0, 4])
@pytest.mark.parametrize("base_sync_done", [False, True])
def test_offload_skips_full_load_only_for_adapter_sync(monkeypatch, lora_rank, base_sync_done):
    module = _lora_module() if lora_rank else _ToyTransformer()
    engine = make_veomni_engine(module, lora_rank=lora_rank, target_modules=["to_q", "to_k"])
    expected, config = export_veomni_params(engine, monkeypatch, base_sync_done=base_sync_done)
    veomni_impl.load_model_to_gpu.assert_called_once_with(module, torch.device("cpu"))
    veomni_impl.offload_model_to_cpu.assert_not_called()

    engine._is_offload_param = True
    params, offloaded_config = export_veomni_params(engine, monkeypatch, base_sync_done=base_sync_done)

    if lora_rank and base_sync_done:
        veomni_impl.load_model_to_gpu.assert_not_called()
    else:
        veomni_impl.load_model_to_gpu.assert_called_once_with(module, torch.device("cpu"))
    veomni_impl.offload_model_to_cpu.assert_called_once_with(module)
    assert offloaded_config == config
    torch.testing.assert_close(params, expected, rtol=0, atol=0)


def test_adapter_sync_exports_peft_formatted_lora_tensors(monkeypatch):
    engine = make_veomni_engine(_lora_module(), lora_rank=4, target_modules=["to_q", "to_k"])

    params, peft_config = export_veomni_params(engine, monkeypatch, base_sync_done=True)

    assert peft_config["peft_type"] == "LORA"
    assert peft_config["r"] == 4
    # Transformer-relative keys for live rollout sync, not PEFT file prefixes.
    assert set(params) == {
        "transformer.transformer_blocks.0.to_q.lora_A.weight",
        "transformer.transformer_blocks.0.to_q.lora_B.weight",
        "transformer.transformer_blocks.0.to_k.lora_A.weight",
        "transformer.transformer_blocks.0.to_k.lora_B.weight",
    }


def test_adapter_sync_keys_resolve_in_actual_diffusion_lora_manager(monkeypatch):
    from vllm.lora.lora_model import LoRAModel
    from vllm.lora.peft_helper import PEFTHelper
    from vllm_omni.lora.manager import DiffusionLoRAManager

    engine = make_veomni_engine(_lora_module(), lora_rank=4, target_modules=["to_q", "to_k"])
    params, config = export_veomni_params(engine, monkeypatch, base_sync_done=True)
    loaded = LoRAModel.from_lora_tensors(
        lora_model_id=1,
        tensors=params,
        peft_helper=PEFTHelper.from_dict(config),
        device="cpu",
        dtype=torch.float32,
    )
    manager = object.__new__(DiffusionLoRAManager)
    for target in ("to_q", "to_k"):
        runtime_name = f"transformer.transformer_blocks.0.{target}"
        assert manager._get_lora_weights(loaded, runtime_name) is not None, (
            f"Exported LoRA cannot bind to {runtime_name}; loaded names: {list(loaded.loras)}"
        )


def test_worker_reads_veomni_lora_metadata_and_checksum_without_export():
    from verl_omni.workers.engine_workers import ActorRolloutRefWorker

    engine = make_veomni_engine(_lora_module(), lora_rank=4)
    engine.get_per_tensor_param = MagicMock(side_effect=AssertionError("metadata must not gather weights"))
    worker = object.__new__(ActorRolloutRefWorker)
    worker.role = "actor"
    worker.lora_settings = _lora_settings(enabled=True, merge=False)
    worker.rollout_adapter = "default"
    worker.base_sync_done = True
    worker.actor = SimpleNamespace(engine=engine)

    config = worker.get_lora_peft_config()
    assert config is not None
    assert config["r"] == 4
    assert config["lora_alpha"] == 8
    checksum = worker.get_lora_weight_checksum()
    assert checksum["num_lora_tensors"] == 4
    engine.get_per_tensor_param.assert_not_called()
    worker.lora_settings = _lora_settings(enabled=True, merge=True)
    assert worker.get_lora_peft_config() is None
    assert worker.get_lora_weight_checksum() is None


def test_non_naive_worker_sends_veomni_adapters_on_every_update(monkeypatch):
    from verl_omni.workers.engine_workers import ActorRolloutRefWorker

    engine = make_veomni_engine(_lora_module(), lora_rank=4)
    monkeypatch.setattr(veomni_impl, "load_model_to_gpu", MagicMock())
    monkeypatch.setattr(veomni_impl, "get_device_id", lambda: torch.device("cpu"))
    worker = object.__new__(ActorRolloutRefWorker)
    worker.actor = SimpleNamespace(engine=engine)
    worker.config = SimpleNamespace(rollout=SimpleNamespace(checkpoint_engine=SimpleNamespace(backend="nccl")))
    worker.lora_settings = _lora_settings(enabled=True, merge=False)
    worker.rollout_adapter = "default"
    worker.base_sync_done = True
    worker._rank = 0
    sent = []

    async def capture(params, global_steps):
        sent.append((global_steps, dict(params)))

    worker.checkpoint_engine = SimpleNamespace(send_weights=AsyncMock(side_effect=capture))
    for step in (1, 2):
        asyncio.run(worker.update_weights(global_steps=step))
    assert [step for step, _ in sent] == [1, 2]
    for _, params in sent:
        assert len(params) == 4
        assert all(".lora_" in name for name in params)


def test_colocated_worker_uses_veomni_lora_fast_path(monkeypatch):
    from tests.workers.test_omni_lora_weight_sync_on_cpu import _fast_path_worker, _run_update

    worker = _fast_path_worker()
    engine = make_veomni_engine(_lora_module(), lora_rank=4)
    monkeypatch.setattr(veomni_impl, "load_model_to_gpu", MagicMock())
    monkeypatch.setattr(veomni_impl, "get_device_id", lambda: torch.device("cpu"))
    worker.actor = SimpleNamespace(engine=engine)
    sender = _run_update(worker, global_steps=2)
    sender.async_send_weights.assert_awaited_once()
    exported = dict(sender.async_send_weights.call_args.args[0])
    assert len(exported) == 4
    assert all(".lora_" in name for name in exported)
    assert worker.rollout._execute_method.call_args.kwargs["kwargs"]["peft_config"]["r"] == 4
    worker.rollout.update_weights.assert_not_called()


def test_base_sync_exports_plain_transformer_keys(monkeypatch):
    """The first sync must not leak the LoRA wrapper prefix or ``base_layer``."""
    engine = make_veomni_engine(_lora_module(), lora_rank=4, target_modules=["to_q", "to_k"])

    params, peft_config = export_veomni_params(engine, monkeypatch, base_sync_done=False)

    expected = {f"transformer.{name}" for name in _ToyTransformer().state_dict()}
    assert set(params) == expected
    assert not any("base_model" in name or "base_layer" in name for name in params)
    assert peft_config is not None


def test_export_fails_closed_when_the_adapter_was_never_injected(monkeypatch):
    """A plain module with LoRA configured means the sync would ship base weights."""
    engine = make_veomni_engine(_ToyTransformer(), lora_rank=4, target_modules=["to_q"])

    with pytest.raises(RuntimeError, match="not a LoRA model"):
        export_veomni_params(engine, monkeypatch, base_sync_done=True)


def test_export_without_lora_keeps_the_full_state_dict(monkeypatch):
    engine = make_veomni_engine(_ToyTransformer())

    params, peft_config = export_veomni_params(engine, monkeypatch)

    assert peft_config is None
    assert set(params) == {f"transformer.{name}" for name in _ToyTransformer().state_dict()}


# --------------------------------------------------------------------------
# disable_adapter
# --------------------------------------------------------------------------


def test_disable_adapter_bypasses_the_lora_delta():
    module = _lora_module()
    engine = make_veomni_engine(module, lora_rank=4, target_modules=["to_q", "to_k"])
    linear = module.get_base_model().transformer_blocks[0].to_q
    with torch.no_grad():
        linear.lora_A["default"].weight.fill_(0.3)
        linear.lora_B["default"].weight.fill_(0.7)

    x = torch.randn(2, 8)
    with torch.no_grad():
        enabled = linear(x)
        with engine.disable_adapter():
            disabled = linear(x)
        restored = linear(x)

    # The adapter is actually contributing, so a no-op context would be invisible.
    assert not torch.allclose(enabled, disabled)
    assert torch.equal(disabled, linear.base_layer(x))
    assert torch.equal(enabled, restored)


def test_disable_adapter_restores_the_adapter_on_error():
    module = _lora_module()
    engine = make_veomni_engine(module, lora_rank=4, target_modules=["to_q"])
    linear = module.get_base_model().transformer_blocks[0].to_q
    active = linear.active_adapter

    with pytest.raises(RuntimeError, match="boom"), engine.disable_adapter():
        raise RuntimeError("boom")

    assert linear.active_adapter == active


def test_disable_adapter_fails_when_lora_was_not_injected():
    engine = make_veomni_engine(_ToyTransformer(), lora_rank=4, target_modules=["to_q"])
    with pytest.raises(RuntimeError, match="no VeOmni LoRA layers"):
        with engine.disable_adapter():
            pass


def test_disable_adapter_is_a_no_op_without_lora():
    engine = make_veomni_engine(_ToyTransformer())
    with engine.disable_adapter():
        pass


# --------------------------------------------------------------------------
# startup validation
# --------------------------------------------------------------------------


def _model_config(**overrides):
    """A DiffusionModelConfig carrying only the fields the validator reads."""
    config = object.__new__(DiffusionModelConfig)
    defaults = {
        "lora": {},
        "policy_state_adapters": ("default",),
        "lora_dtype": None,
        "target_parameters": None,
        "lora_init_weights": "true",
        "lora_adapter_path": None,
    }
    for name, value in {**defaults, **overrides}.items():
        object.__setattr__(config, name, value)
    return config


def test_validation_accepts_the_supported_lora_setup():
    veomni_lora_utils._validate_veomni_lora_support(_model_config())


@pytest.mark.parametrize("value", [True, "true", "True", "kaiming"])
def test_validation_accepts_every_spelling_of_kaiming_init(value):
    veomni_lora_utils._validate_veomni_lora_support(_model_config(lora_init_weights=value))


def test_validation_rejects_merge():
    with pytest.raises(NotImplementedError, match="merge=True"):
        veomni_lora_utils._validate_veomni_lora_support(_model_config(lora={"merge": True}))


def test_validation_rejects_named_policy_state_adapters():
    """VeOmniLoraModel is single-adapter, so old/EMA policy states cannot exist."""
    with pytest.raises(NotImplementedError, match="policy_state_adapters"):
        veomni_lora_utils._validate_veomni_lora_support(_model_config(policy_state_adapters=("default", "old")))


def test_validation_accepts_the_logical_reference_policy_state():
    """``reference`` is served by disable_adapter, not by a second adapter."""
    veomni_lora_utils._validate_veomni_lora_support(_model_config(policy_state_adapters=("default", "reference")))


def test_validation_rejects_lora_dtype():
    with pytest.raises(NotImplementedError, match="lora_dtype"):
        veomni_lora_utils._validate_veomni_lora_support(_model_config(lora_dtype="float32"))


def test_validation_rejects_target_parameters():
    with pytest.raises(NotImplementedError, match="target_parameters"):
        veomni_lora_utils._validate_veomni_lora_support(_model_config(target_parameters=["experts.gate_up_proj"]))


def test_validation_rejects_gaussian_init():
    """The verl-omni default; VeOmni would silently Kaiming-init instead."""
    with pytest.raises(NotImplementedError, match="lora_init_weights"):
        veomni_lora_utils._validate_veomni_lora_support(_model_config(lora_init_weights="gaussian"))


def test_validation_ignores_init_when_loading_an_adapter(tmp_path):
    """Loaded adapter weights replace the initialization, including the gaussian default."""
    veomni_lora.VeOmniLoraConfig(target_modules=["to_q"]).save_pretrained(str(tmp_path))
    veomni_lora_utils._validate_veomni_lora_support(
        _model_config(lora_init_weights="gaussian", lora_adapter_path=str(tmp_path))
    )


def test_path_only_adapter_validation_and_build_share_the_local_copy(tmp_path, monkeypatch):
    remote_path = "hdfs://cluster/checkpoints/adapter"
    local_copy = MagicMock(return_value=str(tmp_path))
    monkeypatch.setattr(veomni_lora_utils, "copy_to_local", local_copy)
    veomni_lora.VeOmniLoraConfig(target_modules=["to_q"]).save_pretrained(str(tmp_path))
    config = _model_config(lora_adapter_path=remote_path + "/", use_shm=True, lora_init_weights="gaussian")
    monkeypatch.setattr(veomni_impl.DiffusionModelBase, "get_class", lambda _: MagicMock())
    monkeypatch.setattr(veomni_impl.VeOmniDiffusionEngine, "_init_device_mesh", lambda self: None)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)

    engine = veomni_impl.VeOmniDiffusionEngine(config, veomni_impl.VeOmniDiffusionEngineConfig(), None, None)

    assert engine._build_veomni_lora_config()["lora_adapter"] == str(tmp_path)
    local_copy.assert_called_once_with(remote_path, use_shm=True)
    assert engine.model_config.lora_adapter_path == remote_path + "/"


def test_local_adapter_reload_ignores_same_size_shm_copy(tmp_path, monkeypatch):
    from veomni.lora.weight_loading import load_lora_weights

    source = tmp_path / "adapter"
    cached = tmp_path / "cached"
    adapter = _lora_module()
    weight = adapter.get_base_model().transformer_blocks[0].to_q.lora_A["default"].weight
    with torch.no_grad():
        weight.fill_(1.0)
        adapter.save_pretrained(str(source))
        shutil.copytree(source, cached)
        weight.fill_(2.0)
        adapter.save_pretrained(str(source))
    filename = "adapter_model.safetensors"
    assert (source / filename).stat().st_size == (cached / filename).stat().st_size
    copy_to_shm = MagicMock(return_value=str(cached))
    monkeypatch.setattr("verl.utils.misc.fs.copy_to_shm", copy_to_shm)
    config = _model_config(lora_adapter_path=str(source), use_shm=True)

    path = veomni_lora_utils._validate_veomni_lora_support(config)
    loaded = _lora_module()
    load_lora_weights(loaded, path, init_device="cpu")
    torch.testing.assert_close(loaded.get_base_model().transformer_blocks[0].to_q.lora_A["default"].weight, weight)
    copy_to_shm.assert_not_called()


@pytest.mark.parametrize("remote", [False, True], ids=["local", "hdfs"])
@pytest.mark.parametrize("use_shm", [False, True])
def test_adapter_copy_and_config_read_are_serialized_only_for_shm(tmp_path, monkeypatch, use_shm, remote):
    local = str(tmp_path / "adapter")
    veomni_lora.VeOmniLoraConfig(target_modules=["to_q"]).save_pretrained(local)
    source = "hdfs://cluster/checkpoints/adapter" if remote else local
    expected_shm = remote and use_shm
    config = _model_config(lora_adapter_path=source + "/", use_shm=use_shm)
    load_config = veomni_lora.VeOmniLoraConfig.from_pretrained
    observed = []

    def locked():
        try:
            with veomni_lora_utils._shm_adapter_lock(source).acquire(timeout=0):
                return False
        except Timeout:
            return True

    def copy_adapter(path, *, use_shm):
        assert (path, use_shm) == (source, expected_shm)
        observed.append(("copy", locked()))
        return local

    def read_config(path):
        observed.append(("read", locked()))
        return load_config(path)

    monkeypatch.setattr(veomni_lora_utils, "copy_to_local", copy_adapter)
    monkeypatch.setattr(veomni_lora.VeOmniLoraConfig, "from_pretrained", read_config)
    veomni_lora_utils._validate_veomni_lora_support(config)
    assert observed == [("copy", expected_shm), ("read", expected_shm)]
    assert not locked()


@pytest.mark.parametrize("initially_visible", [False, True], ids=["hub", "updated-local"])
@pytest.mark.parametrize("valid", [False, True], ids=["unsupported", "supported"])
def test_worker_revalidates_h3_targets_from_the_final_directory(tmp_path, monkeypatch, initially_visible, valid):
    from verl_omni.pipelines.minimax_h3_flow_grpo.diffusers_training_adapter import MiniMaxH3FlowGRPO

    source = tmp_path / "source"
    source.mkdir()
    local = tmp_path / "local"
    local.mkdir()
    (source / "adapter_config.json").write_text(json.dumps({"r": 2, "target_modules": ["fc1"]}))
    targets = ["qkv_proj"] if valid else ["qkv_proj", "condition_proj"]
    metadata = {"target_modules": targets}
    if initially_visible:
        metadata["r"] = 4
    path = str(source) if initially_visible else "dummy-org/saved-adapter"
    monkeypatch.setattr("huggingface_hub.snapshot_download", lambda repo: str(source))
    monkeypatch.setattr("verl.utils.misc.fs.copy_to_shm", lambda src: str(local) if src == str(source) else src)
    validate = MagicMock(wraps=MiniMaxH3FlowGRPO.validate_lora_config)
    monkeypatch.setattr(MiniMaxH3FlowGRPO, "validate_lora_config", validate)
    config = DiffusionModelConfig(
        path=str(tmp_path),
        architecture="MiniMaxH3Pipeline",
        algorithm="flow_grpo",
        attn_backend="native",
        load_tokenizer=False,
        lora_adapter_path=path,
        use_shm=True,
    )
    if initially_visible:
        initial = validate.call_args.args[0]
        assert (initial.lora_rank, initial.target_modules) == (2, ["fc1"])
    validate.reset_mock()
    final_dir = source if initially_visible else local
    (final_dir / "adapter_config.json").write_text(json.dumps(metadata))

    if valid:
        assert veomni_lora_utils._validate_veomni_lora_support(config) == str(final_dir)
    else:
        with pytest.raises(ValueError, match="condition_proj"):
            veomni_lora_utils._validate_veomni_lora_support(config)

    validate.assert_called_once()
    effective = validate.call_args.args[0]
    assert (effective.lora_rank, effective.target_modules) == (4 if initially_visible else 8, targets)
    assert (config.lora_rank, config.target_modules, config.lora_adapter_path) == (0, "all-linear", path)


@pytest.mark.parametrize(
    "targets, error, message",
    [
        ({"target_modules": ["to_q", 1]}, TypeError, "must be strings"),
        ({"target_modules": ["to_q"], "r": True}, ValueError, "positive LoRA rank"),
    ],
)
def test_validation_rejects_unsupported_saved_targets(tmp_path, targets, error, message):
    veomni_lora.VeOmniLoraConfig(**targets).save_pretrained(str(tmp_path))
    with pytest.raises(error, match=message):
        veomni_lora_utils._validate_veomni_lora_support(
            _model_config(lora_adapter_path=str(tmp_path), target_modules=["to_q"])
        )


@pytest.mark.parametrize(
    "setting",
    [
        {"bias": "lora_only"},
        {"use_rslora": True},
        {"rank_pattern": {"to_q": 2}},
        {"alpha_pattern": {"to_q": 16}},
        {"lora_alpha": 12.5},
    ],
)
def test_validation_rejects_an_adapter_the_export_would_change(tmp_path, setting):
    veomni_lora.VeOmniLoraConfig(target_modules=["to_q"], **setting).save_pretrained(str(tmp_path))
    with pytest.raises(NotImplementedError, match=next(iter(setting))):
        veomni_lora_utils._validate_veomni_lora_support(_model_config(lora_adapter_path=str(tmp_path)))


def test_build_rejects_moe_expert_lora():
    """disable_adapter only bypasses dense LoRA layers, so expert LoRA must fail at startup."""
    from veomni.lora.moe_layers import LoraIndependentExperts

    class _Experts(LoraIndependentExperts):
        def __init__(self):
            torch.nn.Module.__init__(self)

    model = _lora_module()
    model.get_base_model().experts = _Experts()
    with pytest.raises(NotImplementedError, match="MoE expert LoRA"):
        veomni_lora_utils._reject_veomni_moe_expert_lora(model)


def test_build_accepts_dense_lora():
    veomni_lora_utils._reject_veomni_moe_expert_lora(_lora_module())


def test_veomni_really_only_implements_kaiming_init():
    """Guards the reason the check above exists, not just the check itself."""
    import inspect

    from veomni.lora.layers import LoraLinear

    source = inspect.getsource(LoraLinear.reset_lora_parameters)
    assert "kaiming_uniform_" in source
    assert "normal_" not in source


def test_gaussian_default_would_have_reached_the_engine_unnoticed():
    """``lora_init_weights`` defaults to PEFT's gaussian, which VeOmni cannot honor."""
    field = DiffusionModelConfig.__dataclass_fields__["lora_init_weights"]
    assert field.default == "gaussian"


# --------------------------------------------------------------------------
# export-side guards
# --------------------------------------------------------------------------


def test_export_rejects_a_named_rollout_adapter(monkeypatch):
    """``rollout_adapter=old`` would otherwise raise a bare KeyError mid-training."""
    engine = make_veomni_engine(_lora_module(), lora_rank=4, target_modules=["to_q", "to_k"])

    with pytest.raises(NotImplementedError, match="'default' adapter only"):
        export_veomni_params(engine, monkeypatch, base_sync_done=True, adapter_name="old")


def test_export_allows_repeated_adapter_syncs(monkeypatch):
    """The steady-state path: base once, then adapter every step."""
    engine = make_veomni_engine(_lora_module(), lora_rank=4, target_modules=["to_q", "to_k"])

    export_veomni_params(engine, monkeypatch, base_sync_done=False)
    for _ in range(3):
        params, _ = export_veomni_params(engine, monkeypatch, base_sync_done=True)
        assert params
