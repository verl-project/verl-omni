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
"""CPU checks for how the VeOmni diffusion engine builds its model, LoRA, optimizer and offload contexts."""

import json
import os
import socket
from contextlib import nullcontext
from unittest.mock import MagicMock

import pytest
import torch

# Optional dependency: skip locally when veomni is not installed.
pytest.importorskip("veomni")
import verl_omni.workers.engine.veomni.diffusion_impl as veomni_impl
from tests.workers.veomni_lora_helpers import make_veomni_engine
from verl_omni.workers.config import VeOmniDiffusionEngineConfig, VeOmniDiffusionOptimizerConfig

veomni_lora = pytest.importorskip("veomni.lora")
from veomni.arguments import MixedPrecisionConfig, OpsImplementationConfig  # noqa: E402
from veomni.distributed.offloading import custom_save_on_cpu  # noqa: E402


class _Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.to_q = torch.nn.Linear(8, 8, bias=False)
        self.to_k = torch.nn.Linear(8, 8, bias=False)


class _ToyTransformer(torch.nn.Module):
    _no_split_modules = ["_Block"]

    def __init__(self):
        super().__init__()
        self.transformer_blocks = torch.nn.ModuleList([_Block()])
        self.proj_out = torch.nn.Linear(8, 8, bias=False)


class _Recorder:
    """Stands in for the VeOmni calls that need weights on disk or a process group."""

    def __init__(self, model: torch.nn.Module):
        self.model = model
        self.calls: list[str] = []
        self.foundation_kwargs: dict = {}
        self.parallelize_kwargs: dict = {}
        self.parallelized_module: torch.nn.Module | None = None

    def build_foundation_model(self, **kwargs):
        self.calls.append("build_foundation_model")
        self.foundation_kwargs = kwargs
        return self.model

    def build_parallelize_model(self, module, **kwargs):
        self.calls.append("build_parallelize_model")
        self.parallelize_kwargs = kwargs
        self.parallelized_module = module
        module.eval()
        return module


def _build(
    monkeypatch,
    tmp_path,
    model=None,
    *,
    lora_rank=0,
    target_modules=None,
    lora_adapter_path=None,
    engine_overrides=None,
    optim_overrides=None,
    enable_gradient_checkpointing=True,
    config_path=None,
    recorder=None,
):
    recorder = recorder or _Recorder(model if model is not None else _ToyTransformer())
    monkeypatch.setattr(veomni_impl, "build_foundation_model", recorder.build_foundation_model)
    monkeypatch.setattr(veomni_impl, "build_parallelize_model", recorder.build_parallelize_model)
    monkeypatch.setattr(veomni_impl, "build_scheduler", lambda model_config: "flow-match-scheduler")

    engine = make_veomni_engine(
        lora_rank=lora_rank,
        target_modules=target_modules,
        lora_adapter_path=lora_adapter_path,
    )
    (tmp_path / "transformer").mkdir(exist_ok=True)
    for name, value in {
        "architecture": "StableDiffusion3Pipeline",
        "algorithm": "flow_grpo",
        "local_path": str(tmp_path),
        "transformer_subfolder": "transformer",
        "config_path": config_path,
        "enable_gradient_checkpointing": enable_gradient_checkpointing,
    }.items():
        object.__setattr__(engine.model_config, name, value)
    engine.engine_config = VeOmniDiffusionEngineConfig(**(engine_overrides or {}))
    engine.optimizer_config = VeOmniDiffusionOptimizerConfig(
        **{"lr": 1e-3, "weight_decay": 0.01, "total_training_steps": 10, **(optim_overrides or {})}
    )
    engine._build_model_optimizer()
    return engine, recorder


def _trainable_names(module: torch.nn.Module) -> set[str]:
    return {name for name, param in module.named_parameters() if param.requires_grad}


@pytest.fixture
def single_rank_process_group(monkeypatch):
    from veomni.distributed import parallel_state

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    for name, value in {"MASTER_ADDR": "127.0.0.1", "MASTER_PORT": str(port), "RANK": "0", "WORLD_SIZE": "1"}.items():
        monkeypatch.setenv(name, value)
    parallel_state.clear_parallel_state()
    torch.distributed.init_process_group("gloo", rank=0, world_size=1)
    yield parallel_state
    parallel_state.clear_parallel_state()
    torch.distributed.destroy_process_group()


def test_device_mesh_is_built_with_the_installed_veomni_api(single_rank_process_group):
    parallel_state = single_rank_process_group
    engine = make_veomni_engine()
    engine.engine_config = VeOmniDiffusionEngineConfig()

    engine._init_device_mesh()

    assert engine.device_mesh is parallel_state.get_parallel_state().device_mesh
    assert engine.device_mesh.size() == 1
    assert engine.use_ulysses_sp is False
    with pytest.raises(ValueError, match="not registered"):
        parallel_state.get_parallel_state_by_name("base")


def test_world_size_env_must_match_the_process_group(single_rank_process_group, monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "2")
    engine = make_veomni_engine()
    engine.engine_config = VeOmniDiffusionEngineConfig()

    with pytest.raises(ValueError, match="WORLD_SIZE=2"):
        engine._init_device_mesh()


def _check_colocated_engines_keep_their_own_topology(rank, directory, rendezvous):
    from datetime import timedelta

    from tensordict import TensorDict
    from veomni.distributed import parallel_state

    os.environ.update({"RANK": str(rank), "WORLD_SIZE": "2"})
    torch.distributed.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=90)
    )
    try:
        seen = []

        def record(label):
            seen.append((label, parallel_state.get_parallel_state().dp_shard_size))

        def fake_parallelize(module, **_):
            record("build")
            return module

        veomni_impl.build_foundation_model = lambda **_: _ToyTransformer()
        veomni_impl.build_parallelize_model = fake_parallelize
        veomni_impl.build_scheduler = lambda model_config: None
        veomni_impl.prepare_micro_batches = lambda **_: (record("forward_backward") or [], None)

        engines = {}
        for role, fsdp_size in (("ref", 2), ("actor", 1)):
            engine = make_veomni_engine()
            for name, value in {
                "local_path": str(directory),
                "transformer_subfolder": "transformer",
                "config_path": None,
                "enable_gradient_checkpointing": True,
            }.items():
                object.__setattr__(engine.model_config, name, value)
            engine.engine_config = VeOmniDiffusionEngineConfig(fsdp_size=fsdp_size, forward_only=role == "ref")
            engine.optimizer_config = VeOmniDiffusionOptimizerConfig(lr=1e-3, total_training_steps=1)
            engine._init_device_mesh()
            engine._build_model_optimizer()
            engines[role] = engine

        batch = TensorDict({"all_timesteps": torch.zeros(1, 1)}, batch_size=[1])
        actor = engines["actor"]
        actor.module.clip_grad_norm_ = lambda max_norm: record("optimizer_step") or torch.tensor(0.0)
        actor.optimizer_step()
        actor.forward_backward_batch(batch, None)
        engines["ref"].forward_backward_batch(batch, None, forward_only=True)

        assert seen == [
            ("build", 2),
            ("build", 1),
            ("optimizer_step", 1),
            ("forward_backward", 1),
            ("forward_backward", 2),
        ], seen
        for role, replicate, shard in (("ref", 1, 2), ("actor", 2, 1)):
            state = engines[role]._parallel_state
            assert engines[role].device_mesh.size() == 2
            assert (state.dp_replicate_size, state.dp_shard_size) == (replicate, shard)
            # FSDP shards over the last dimension of fsdp_mesh (HSDP adds dp_replicate in front).
            assert state.fsdp_mesh.shape[-1] == shard
    finally:
        parallel_state.clear_parallel_state()
        torch.distributed.destroy_process_group()


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="requires the CPU Gloo backend")
def test_colocated_engines_keep_their_own_topology(tmp_path):
    """A reference engine built first must not hand its FSDP layout to the actor."""
    (tmp_path / "transformer").mkdir()
    torch.multiprocessing.spawn(
        _check_colocated_engines_keep_their_own_topology,
        args=(tmp_path, (tmp_path / "gloo").as_uri()),
        nprocs=2,
    )


@pytest.mark.parametrize(("mixed_precision", "dtype"), [(True, "float32"), (False, "bfloat16")])
def test_model_is_built_from_the_transformer_subfolder(monkeypatch, tmp_path, mixed_precision, dtype):
    _, recorder = _build(monkeypatch, tmp_path, engine_overrides={"mixed_precision": mixed_precision})

    kwargs = dict(recorder.foundation_kwargs)
    assert isinstance(kwargs.pop("ops_implementation"), OpsImplementationConfig)
    weights_path = os.path.join(str(tmp_path), "transformer")
    assert kwargs == {
        "config_path": weights_path,
        "weights_path": weights_path,
        "torch_dtype": dtype,
        "init_device": "meta",
    }


@pytest.mark.parametrize("requested", ["flash_attention_2_hub", "flash_attention_3_hub"])
def test_foundation_model_receives_hub_attention_and_legacy_mlp_alias(monkeypatch, tmp_path, requested):
    monkeypatch.setattr("veomni.utils.device.IS_NPU_AVAILABLE", False)
    _, recorder = _build(
        monkeypatch,
        tmp_path,
        engine_overrides={"attn_implementation": requested, "swiglu_mlp_implementation": "liger_kernel"},
    )
    ops = recorder.foundation_kwargs["ops_implementation"]
    assert ops.attn_implementation == f"veomni_{requested}"
    assert ops.gated_mlp_implementation == "liger_kernel"


@pytest.mark.parametrize("requested", ["sdpa", "flash_attention_2", "flash_attention_3", "flex_attention"])
def test_names_outside_the_diffusion_attention_allowlist_are_rejected(requested):
    engine = make_veomni_engine()
    engine.engine_config = VeOmniDiffusionEngineConfig(attn_implementation=requested)
    with pytest.raises(ValueError, match="not supported by the VeOmni diffusion engine"):
        engine._build_ops_config()


def test_non_local_config_path_is_copied_to_local_disk(monkeypatch, tmp_path):
    import veomni.utils.fs as veomni_fs

    copied = []
    monkeypatch.setattr(veomni_fs, "copy_to_local", lambda path, **_: copied.append(path) or "/local/config")
    monkeypatch.setattr(veomni_fs, "is_non_local", lambda path: path.startswith("hdfs://"))
    _, recorder = _build(monkeypatch, tmp_path, config_path="hdfs://models/qwen-image/transformer/")

    assert copied == ["hdfs://models/qwen-image/transformer"]
    assert recorder.foundation_kwargs["config_path"] == "/local/config"
    assert recorder.foundation_kwargs["weights_path"] == os.path.join(str(tmp_path), "transformer")


def test_non_meta_init_device_fails_before_the_model_is_built(monkeypatch, tmp_path):
    recorder = _Recorder(_ToyTransformer())

    with pytest.raises(ValueError, match="init_device: meta"):
        _build(monkeypatch, tmp_path, engine_overrides={"init_device": "cuda"}, recorder=recorder)
    assert recorder.calls == []


@pytest.mark.parametrize("lora_rank", [0, 4])
def test_trainable_params_hook_precedes_sharding_only_for_full_finetuning(monkeypatch, tmp_path, lora_rank):
    recorder = _Recorder(_ToyTransformer())

    def freeze_projection(module, config):
        assert module is recorder.model
        assert config.lora_rank == 0
        assert recorder.calls == ["build_foundation_model"]
        module.proj_out.requires_grad_(False)

    monkeypatch.setattr(veomni_impl.DiffusionModelBase, "configure_trainable_params", freeze_projection)
    engine, _ = _build(monkeypatch, tmp_path, lora_rank=lora_rank, target_modules=["to_q"], recorder=recorder)
    optimized = {id(param) for group in engine.optimizer.param_groups for param in group["params"]}
    assert id(recorder.model.proj_out.weight) not in optimized
    assert optimized == {id(param) for param in engine.module.parameters() if param.requires_grad}


def test_train_mode_applies_adapter_after_train_and_clears_failed_gradients(monkeypatch):
    module = _ToyTransformer().eval()
    engine = make_veomni_engine(module)
    engine.optimizer = torch.optim.SGD(module.parameters(), lr=0.1)
    monkeypatch.setattr(engine._adapter, "configure_train_mode", lambda model: model.proj_out.eval())
    weight = module.proj_out.weight

    with engine.train_mode(disable_auto_offload=True, zero_grad_on_exit=False):
        assert module.training and not module.proj_out.training
        weight.grad = torch.ones_like(weight)
    torch.testing.assert_close(weight.grad, torch.ones_like(weight))

    with pytest.raises(RuntimeError, match="failed step"):
        with engine.train_mode(disable_auto_offload=True, zero_grad_on_exit=False):
            raise RuntimeError("failed step")
    assert weight.grad is None
    assert engine.mode is None

    with engine.train_mode(disable_auto_offload=True):
        weight.grad = torch.ones_like(weight)
    assert weight.grad is None

    engine._is_offload_param = True
    engine._is_offload_optimizer = False
    engine.to = MagicMock()
    engine.optimizer_zero_grad = MagicMock(side_effect=RuntimeError("zero failed"))
    with pytest.raises(RuntimeError, match="zero failed"), engine.train_mode():
        pass
    assert engine.mode is None
    engine.to.assert_called_with(device="cpu", model=True, optimizer=False, grad=True)


def test_full_finetune_parallelizes_the_plain_model_with_engine_settings(monkeypatch, tmp_path):
    engine, recorder = _build(
        monkeypatch,
        tmp_path,
        engine_overrides={
            "reshard_after_forward": False,
            "forward_prefetch": False,
            "enable_reentrant": True,
            "mixed_precision_param_dtype": "float32",
        },
        enable_gradient_checkpointing=False,
    )

    assert recorder.calls == ["build_foundation_model", "build_parallelize_model"]
    assert not veomni_lora.is_veomni_lora_model(recorder.parallelized_module)
    assert recorder.parallelize_kwargs == {
        "init_device": "meta",
        "weights_path": os.path.join(str(tmp_path), "transformer"),
        "enable_reshard_after_forward": False,
        "mixed_precision": MixedPrecisionConfig(
            enable=True, param_dtype="float32", reduce_dtype="float32", output_dtype=None, cast_forward_inputs=True
        ),
        "enable_gradient_checkpointing": False,
        "enable_reentrant": True,
        "enable_forward_prefetch": False,
        "broadcast_model_weights_from_rank0": True,
        "cpu_load_param_name": None,
    }
    assert engine.module is recorder.parallelized_module
    assert engine.module.training
    assert engine.scheduler == "flow-match-scheduler"


def test_parallelize_gets_the_safetensors_index_when_present(monkeypatch, tmp_path):
    (tmp_path / "transformer").mkdir()
    index = {
        "weight_map": {
            "proj_out.weight": "model-00002-of-00002.safetensors",
            "transformer_blocks.0.to_q.weight": "model-00001-of-00002.safetensors",
        }
    }
    (tmp_path / "transformer" / "model.safetensors.index.json").write_text(json.dumps(index))

    _, recorder = _build(monkeypatch, tmp_path)

    assert recorder.parallelize_kwargs["fqn_to_index_mapping"] == {
        "proj_out.weight": 2,
        "transformer_blocks.0.to_q.weight": 1,
    }


def test_parallelize_gets_the_cpu_load_params_from_the_parallel_plan(monkeypatch, tmp_path):
    class _PlannedTransformer(_ToyTransformer):
        def get_parallel_plan(self):
            return type("Plan", (), {"cpu_load_param_name": ["proj_out.weight"]})()

    _, recorder = _build(monkeypatch, tmp_path, _PlannedTransformer())

    assert recorder.parallelize_kwargs["cpu_load_param_name"] == ["proj_out.weight"]


def test_lora_wraps_the_model_before_parallelization(monkeypatch, tmp_path):
    engine, recorder = _build(monkeypatch, tmp_path, lora_rank=4, target_modules=["to_q", "to_k"])

    assert veomni_lora.is_veomni_lora_model(recorder.parallelized_module)
    assert recorder.parallelize_kwargs["is_peft_model"] is True
    assert recorder.parallelize_kwargs["adapter_path"] is None
    trainable = _trainable_names(engine.module)
    assert trainable and all(".lora_A." in name or ".lora_B." in name for name in trainable)
    optimized = {id(param) for group in engine.optimizer.param_groups for param in group["params"]}
    assert optimized == {id(param) for param in engine.module.parameters() if param.requires_grad}


def test_lora_resume_rebuilds_the_adapter_from_its_config(monkeypatch, tmp_path):
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    adapter_config = veomni_lora.VeOmniLoraConfig(r=4, lora_alpha=8, target_modules=["to_q"])
    (adapter_dir / "adapter_config.json").write_text(json.dumps(adapter_config.to_peft_dict()))

    engine, recorder = _build(monkeypatch, tmp_path, target_modules="all-linear", lora_adapter_path=str(adapter_dir))

    assert recorder.parallelize_kwargs["adapter_path"] == str(adapter_dir)
    assert recorder.parallelize_kwargs["is_peft_model"] is True
    wrapped = {name.split(".lora_")[0] for name in _trainable_names(engine.module)}
    assert wrapped == {"base_model.model.transformer_blocks.0.to_q"}


def test_lora_all_linear_is_rejected_before_the_model_is_built(monkeypatch, tmp_path):
    recorder = _Recorder(_ToyTransformer())

    with pytest.raises(ValueError, match="all-linear"):
        _build(monkeypatch, tmp_path, lora_rank=4, target_modules="all-linear", recorder=recorder)
    assert recorder.calls == []


def test_lora_that_targets_nothing_fails_at_build(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="no trainable adapters"):
        _build(monkeypatch, tmp_path, lora_rank=4, target_modules=["missing_proj"])


def test_optimizer_uses_the_configured_lr_and_veomni_betas(monkeypatch, tmp_path):
    engine, _ = _build(monkeypatch, tmp_path)

    group = engine.optimizer.param_groups[0]
    assert isinstance(engine.optimizer, torch.optim.AdamW)
    assert group["weight_decay"] == pytest.approx(0.01)
    assert group["betas"] == (0.9, 0.95)
    assert group["eps"] == pytest.approx(1e-8)
    assert group["fused"] is True
    assert engine.lr_scheduler.get_last_lr()[0] == pytest.approx(1e-3)


def test_lr_scheduler_decays_to_lr_min_over_total_training_steps(monkeypatch, tmp_path):
    engine, _ = _build(
        monkeypatch,
        tmp_path,
        optim_overrides={
            "lr_scheduler_type": "cosine",
            "lr_min": 1e-5,
            "lr_start": 1e-4,
            "lr_warmup_steps_ratio": 0.25,
            "total_training_steps": 4,
        },
    )
    assert engine.lr_scheduler.get_last_lr()[0] == pytest.approx(1e-4)

    lrs = []
    for _ in range(4):
        engine.optimizer.step()
        engine.lr_scheduler.step()
        lrs.append(engine.lr_scheduler.get_last_lr()[0])

    assert lrs[0] == pytest.approx(1e-3)
    assert lrs == sorted(lrs, reverse=True)
    assert lrs[-1] == pytest.approx(1e-5)


def test_training_requires_total_training_steps(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="total_training_steps"):
        _build(monkeypatch, tmp_path, optim_overrides={"total_training_steps": -1})


def test_reference_engine_builds_no_optimizer(monkeypatch, tmp_path):
    engine, recorder = _build(
        monkeypatch,
        tmp_path,
        engine_overrides={"forward_only": True},
        optim_overrides={"total_training_steps": -1},
    )

    assert engine.optimizer is None
    assert engine.lr_scheduler is None
    assert recorder.calls == ["build_foundation_model", "build_parallelize_model"]


def test_activation_offload_is_off_by_default(monkeypatch, tmp_path):
    engine, _ = _build(monkeypatch, tmp_path)

    assert isinstance(engine.model_fwd_context, nullcontext)
    assert isinstance(engine.model_bwd_context, nullcontext)


@pytest.mark.parametrize("gradient_checkpointing", [True, False])
def test_activation_offload_saves_activations_on_cpu(monkeypatch, tmp_path, gradient_checkpointing):
    engine, _ = _build(
        monkeypatch,
        tmp_path,
        engine_overrides={"enable_activation_offload": True, "activation_gpu_limit": 1.5},
        enable_gradient_checkpointing=gradient_checkpointing,
    )

    assert isinstance(engine.model_fwd_context, custom_save_on_cpu)
    if gradient_checkpointing:
        assert isinstance(engine.model_bwd_context, custom_save_on_cpu)
    else:
        assert isinstance(engine.model_bwd_context, nullcontext)
