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

"""Contract tests for native H3 LoRA and packed velocity replay."""

import json
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from verl_omni.pipelines.minimax_h3_flow_grpo.diffusers_training_adapter import MiniMaxH3FlowGRPO
from verl_omni.pipelines.minimax_h3_flow_grpo.veomni import map_fused_lora, predict_row_velocities
from verl_omni.workers.config.diffusion import DiffusionModelConfig
from verl_omni.workers.config.diffusion import model as diffusion_model


def _arch(hidden=4, ffn=3, dim=2):
    return SimpleNamespace(
        num_attention_heads=2,
        attention_head_dim=dim,
        hidden_size=hidden,
        ffn_hidden_size=ffn,
    )


@pytest.mark.parametrize("targets", [["to_q", "attn.to_k"], ["qkv_proj", "fc1"], ["out_proj"]])
def test_lora_targets_accept_either_layout(targets):
    MiniMaxH3FlowGRPO.validate_lora_config(SimpleNamespace(lora_rank=4, target_modules=targets))


@pytest.mark.parametrize("rank", [0, 4])
@pytest.mark.parametrize("targets", [["qkv_proj", "fc1"], ["to_q", "attn.to_k"]], ids=["veomni", "diffusers"])
def test_loaded_lora_validates_saved_targets_instead_of_launch_defaults(tmp_path, rank, targets):
    metadata = tmp_path / "adapter_config.json"
    metadata.write_text(json.dumps({"r": 4, "target_modules": targets}))
    options = dict(
        path=str(tmp_path),
        architecture="MiniMaxH3Pipeline",
        algorithm="flow_grpo",
        attn_backend="native",
        load_tokenizer=False,
        lora_rank=rank,
        lora_adapter_path=str(tmp_path),
    )
    config = DiffusionModelConfig(**options)
    assert config.lora_rank == rank
    assert config.target_modules == "all-linear"

    metadata.write_text(json.dumps({"target_modules": ["qkv_proj", "to_q"]}))
    with pytest.raises(ValueError, match="without mixing"):
        DiffusionModelConfig(**options, target_modules=["qkv_proj"])


@pytest.mark.parametrize("rank", [0, -1, True, None, "8"])
def test_remote_lora_validates_only_metadata_and_rejects_bad_saved_rank(tmp_path, monkeypatch, rank):
    metadata = tmp_path / "adapter_config.json"
    metadata.write_text(json.dumps({"r": rank, "target_modules": ["qkv_proj"]}))
    remote = "hdfs://cluster/checkpoints/adapter/"
    copy_metadata = MagicMock(return_value=str(metadata))
    monkeypatch.setattr(diffusion_model, "exists", lambda path: path == remote + "adapter_config.json")
    monkeypatch.setattr(diffusion_model, "copy_to_local", copy_metadata)
    config = object.__new__(DiffusionModelConfig)
    object.__setattr__(config, "architecture", "MiniMaxH3Pipeline")
    object.__setattr__(config, "algorithm", "flow_grpo")
    object.__setattr__(config, "lora_adapter_path", remote)
    object.__setattr__(config, "use_shm", True)
    with pytest.raises(ValueError, match="positive LoRA rank"):
        config._validate_lora_config()
    copy_metadata.assert_called_once_with(remote + "adapter_config.json")


@pytest.mark.parametrize("targets", [[], ["to_q", "qkv_proj"], ["unknown"], "all-linear"])
def test_lora_targets_reject_mixed_or_unsupported_layouts(targets):
    with pytest.raises(ValueError, match="without mixing"):
        MiniMaxH3FlowGRPO.validate_lora_config(SimpleNamespace(lora_rank=4, target_modules=targets))


def test_veomni_lora_rejects_a_bare_regular_expression():
    with pytest.raises(ValueError, match="target_modules=\\[out_proj\\]"):
        MiniMaxH3FlowGRPO.validate_lora_config(SimpleNamespace(lora_rank=4, target_modules="out_proj"))


@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
def test_native_replay_rejects_low_precision_metadata(dtype):
    config = SimpleNamespace(
        strategy="veomni",
        mixed_precision=True,
        mixed_precision_cast_forward_inputs=True,
        mixed_precision_param_dtype=dtype,
    )
    with pytest.raises(ValueError, match="mixed_precision_cast_forward_inputs=False"):
        MiniMaxH3FlowGRPO.validate_engine_config(config)
    for override in (
        {"mixed_precision_cast_forward_inputs": False},
        {"mixed_precision": False},
        {"mixed_precision_param_dtype": "float32"},
    ):
        MiniMaxH3FlowGRPO.validate_engine_config(SimpleNamespace(**(vars(config) | override)))
    MiniMaxH3FlowGRPO.validate_engine_config(SimpleNamespace(strategy="fsdp2"))


def test_export_strips_only_the_leading_dit_prefix():
    tensor = torch.ones(1)
    for name in ("condition_proj.weight", "final_layer.pdd_out.0.weight", "blocks.0.attn.qkv_proj.lora_B.weight"):
        mapped = MiniMaxH3FlowGRPO.veomni_export_weight_keys({"dit." + name: tensor}, None)
        assert mapped == {name: tensor}


@pytest.mark.parametrize("block", ["blocks.0", "token_refiner.blocks.0"])
def test_fused_lora_matches_native_loader_order(block):
    from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import _reorder_grouped_qkv_to_qkv

    arch = _arch()
    a = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    qkv = torch.arange(24, dtype=torch.float32).reshape(12, 2)
    fc1 = torch.arange(12, dtype=torch.float32).reshape(6, 2)
    tensors = {}
    for path, b in (("attn.qkv_proj", qkv), ("mlp.fc1", fc1)):
        tensors[f"{block}.{path}.lora_A.weight"] = a
        tensors[f"{block}.{path}.lora_B.weight"] = b
    mapped = map_fused_lora(tensors, {"qkv_proj", "fc1"}, "transformer", arch)
    expected = {
        "attn.to_q": qkv[[0, 1, 6, 7]],
        "attn.to_k": qkv[[2, 3, 8, 9]],
        "attn.to_v": qkv[[4, 5, 10, 11]],
        "mlp.fc1_0": fc1[:3],
        "mlp.fc1_1": fc1[3:],
    }
    for path, b in expected.items():
        prefix = f"transformer.{block}.{path}"
        torch.testing.assert_close(mapped[f"{prefix}.lora_A.weight"], a)
        torch.testing.assert_close(mapped[f"{prefix}.lora_B.weight"], b)
    actual = torch.cat([mapped[f"transformer.{block}.attn.to_{key}.lora_B.weight"] for key in "qkv"])
    native = _reorder_grouped_qkv_to_qkv(qkv, num_query_groups=2, heads_per_group=1, head_dim=2)
    torch.testing.assert_close(actual, native)


@pytest.mark.parametrize("name", ["bad", "qkv_proj.lora_A.weight", "blocks.0.attn.qkv_proj.lora_B"])
def test_adapter_keys_report_the_invalid_name(name):
    with pytest.raises(ValueError, match="H3") as error:
        map_fused_lora({name: torch.ones(2, 2)}, {"qkv_proj"}, "transformer", None)
    assert name in str(error.value)


@pytest.fixture
def native_model_cls(monkeypatch):
    class Native(torch.nn.Module):
        pass

    prefix = "veomni.models.diffusers.minimax_h3."
    monkeypatch.setitem(
        sys.modules,
        prefix + "minimax_h3_transformer.modeling_minimax_h3_transformer",
        SimpleNamespace(MiniMaxH3DiTModel=Native),
    )
    monkeypatch.setitem(
        sys.modules,
        prefix + "minimax_h3_core.minimax_h3_dit",
        SimpleNamespace(patchify_video=lambda v: v, pack_audio=lambda a: a),
    )
    return Native


@pytest.mark.parametrize(("leaf", "names"), [("qkv_proj", ["to_q", "to_k", "to_v"]), ("fc1", ["fc1_0", "fc1_1"])])
def test_logical_lora_updates_equal_native_update(leaf, names):
    heads, dim, width, rank = 2, 4, 8, 3
    arch = _arch(width, width, dim)
    block = "blocks.0.attn" if leaf == "qkv_proj" else "blocks.0.mlp"
    prefix = f"transformer.dit.{block}.{leaf}"
    a = torch.arange(rank * width).reshape(rank, width).float()
    b = torch.arange(len(names) * width * rank).reshape(-1, rank).float()
    weights = {f"{prefix}.lora_A.weight": a, f"{prefix}.lora_B.weight": b}
    mapped = map_fused_lora(weights, {leaf}, "transformer", arch)
    updates = [
        mapped[f"transformer.{block}.{n}.lora_B.weight"] @ mapped[f"transformer.{block}.{n}.lora_A.weight"]
        for n in names
    ]
    if leaf == "qkv_proj":
        actual = torch.stack([u.reshape(heads, dim, width) for u in updates], dim=1).reshape_as(b @ a)
    else:
        actual = torch.cat(updates)
    torch.testing.assert_close(actual, b @ a)
    with pytest.raises(ValueError, match="A/B pair"):
        map_fused_lora({f"{prefix}.lora_A.weight": a}, {leaf}, "transformer", arch)


@pytest.mark.parametrize("kind", ["lora_A", "lora_B"])
def test_lora_export_rejects_duplicate_normalized_key(kind):
    path = "blocks.0.attn.out_proj"
    weights = {
        f"{path}.lora_A.weight": torch.ones(2, 4),
        f"{path}.lora_B.weight": torch.ones(4, 2),
    }
    weights[f"transformer.dit.{path}.{kind}.weight"] = torch.zeros_like(weights[f"{path}.{kind}.weight"])
    with pytest.raises(ValueError, match=rf"Duplicate H3 LoRA tensor.*{kind}"):
        map_fused_lora(weights, {"out_proj"}, "transformer", _arch())


@pytest.mark.parametrize(
    ("path", "a_shape", "b_shape"),
    [
        ("blocks.0.attn.out_proj", (2, 4), (4, 3)),
        ("blocks.0.attn.out_proj", (2, 3), (4, 2)),
        ("token_refiner.blocks.0.mlp.fc2", (2, 3), (3, 2)),
        ("blocks.0.mlp.fc1", (2, 4), (5, 2)),
    ],
)
def test_reject_invalid_fused_lora_shapes(path, a_shape, b_shape):
    weights = {path + ".lora_A.weight": torch.ones(a_shape), path + ".lora_B.weight": torch.ones(b_shape)}
    with pytest.raises(ValueError, match="Invalid H3 LoRA shapes"):
        map_fused_lora(weights, {path.split(".")[-1]}, "transformer", _arch())


@pytest.mark.parametrize("batch", [1, 2])
def test_wrapped_replay_preserves_interleaved_rows_and_velocity_sign(native_model_cls, batch):
    vi, ai, ti = map(torch.tensor, ([4, 0], [2, 5], [1, 3]))
    v = torch.randn(batch, 2, 96, requires_grad=True)
    a = torch.randn(batch, 2, 32, requires_grad=True)
    text = torch.randn(batch, 2, 8)

    class Wrapper(torch.nn.Module):
        def forward(self, **kwargs):
            assert kwargs["unique_timesteps"].dtype == kwargs["img_position_ids"].dtype == torch.float32
            for key, length in (("packed_seq_params", 6), ("refiner_packed_seq_params", 2)):
                params = kwargs[key]
                assert params["cu_seqlens_host"] == (0, length)
                assert params["cu_seqlens_q"].tolist() == [0, length]
                assert params["max_seqlen_q"] == length
            x, audio, prompt = (kwargs[key] for key in ("x", "audio_x", "prompt_embeds"))
            if batch == 1:
                assert isinstance(x, torch.Tensor)
                x, audio, prompt = [x], [audio], [prompt]
            else:
                assert all(isinstance(values, list) for values in (x, audio, prompt))
            torch.testing.assert_close(torch.stack(prompt), text)
            videos = [item[0, vi] for item in x]
            audios = [item[0, ai] for item in audio]
            torch.testing.assert_close(torch.stack(videos), v)
            torch.testing.assert_close(torch.stack(audios), a)
            predictions = ([-2 * row for row in videos], [-3 * row for row in audios])
            return SimpleNamespace(predictions=[rows[0] for rows in predictions] if batch == 1 else predictions)

    module = Wrapper()
    module._fsdp_wrapped_module = SimpleNamespace(_orig_mod=SimpleNamespace(get_base_model=native_model_cls))
    video, audio = MiniMaxH3FlowGRPO._predict_velocities(
        module,
        dict(
            hidden_states=v,
            audio_hidden_states=a,
            encoder_hidden_states=text,
            position_ids=torch.zeros(6, 3),
            timestep=torch.tensor([0.2, 0.75]),
            timestep_indices=torch.tensor([0, 0, 1, 0, 0, 1]),
            token_tags=torch.tensor([0, 1, 2, 1, 0, 2]),
            video_indices=vi,
            audio_indices=ai,
            text_indices=ti,
        ),
        sp_size=1,
        target_only_trajectory=False,
    )
    torch.testing.assert_close(video, 2 * v)
    torch.testing.assert_close(audio, 3 * a)
    (video.sum() + audio.sum()).backward()
    torch.testing.assert_close(v.grad, torch.full_like(v, 2))
    torch.testing.assert_close(a.grad, torch.full_like(a, 3))


@pytest.mark.parametrize("batch_size", [1, 2])
def test_native_velocities_and_cps_log_prob_match_diffusers(batch_size):
    pytest.importorskip("veomni")
    compare_fixed_t2va_replay(torch.device("cpu"), batch_size)


@torch.no_grad()
def compare_fixed_t2va_replay(device, batch_size=1):
    """Compare both real DiTs at the same weights, trajectory and scheduler step."""
    from diffusers import MiniMaxH3Transformer3DModel
    from veomni.arguments import OpsImplementationConfig
    from veomni.models.diffusers.minimax_h3.minimax_h3_transformer.configuration_minimax_h3_transformer import (
        MiniMaxH3DiTModelConfig,
    )
    from veomni.models.diffusers.minimax_h3.minimax_h3_transformer.modeling_minimax_h3_transformer import (
        MiniMaxH3DiTModel,
    )

    from tests.special_e2e.minimax_h3_checkpoint_parity import _diffusers_block_base, _diffusers_name
    from verl_omni.pipelines.minimax_h3_flow_grpo.common import (
        combine_log_probs,
        configure_flow_scheduler,
        flatten_joint_latents,
        sample_h3_transition,
    )
    from verl_omni.pipelines.schedulers import FlowMatchSDEDiscreteScheduler

    torch.manual_seed(42)
    shared = dict(
        hidden_size=32, num_layers=1, num_attention_heads=2, attention_head_dim=16, text_dim=32, time_embed_dim=16
    )
    native = MiniMaxH3DiTModel(
        MiniMaxH3DiTModelConfig(
            **shared,
            token_refiner_num_layers=1,
            ffn_hidden_size=64,
            timestep_input_dim=16,
            time_embed_hidden_size=32,
            adaln_out_features=576,
            final_adaln_out_features=64,
            rope_inv_freq_len=2,
            ops_implementation=OpsImplementationConfig(
                attn_implementation="eager",
                rms_norm_implementation="eager",
                rotary_pos_emb_implementation="eager",
            ),
        )
    ).eval()
    baseline = MiniMaxH3Transformer3DModel(
        **shared, num_refiner_layers=1, ffn_dim=64, freq_dim=16, time_embed_hidden_dim=32, rope_freq_dim=2
    ).eval()
    state = {}
    for name, value in native.dit.state_dict().items():
        if name.endswith(".attn.qkv_proj.weight"):
            base = _diffusers_block_base(name, ".attn.qkv_proj.weight")
            for key, part in zip(("to_q", "to_k", "to_v"), value.reshape(2, 3, 16, -1).unbind(1), strict=True):
                state[f"{base}.attn.{key}.weight"] = part.reshape(32, -1)
        elif name.endswith(".mlp.fc1.weight"):
            base = _diffusers_block_base(name, ".mlp.fc1.weight")
            gate, up = value.chunk(2)
            state[f"{base}.ff.net.0.proj.weight"] = torch.cat((up, gate))
        elif name != "rope.inv_freq":
            state[_diffusers_name(name)] = value
    baseline.load_state_dict(state, strict=True)
    native.to(device)
    baseline.to(device)
    inputs = dict(
        hidden_states=torch.randn(batch_size, 2, 96),
        audio_hidden_states=torch.randn(batch_size, 2, 32),
        encoder_hidden_states=torch.randn(batch_size, 2, 32),
        timestep=1.0 - torch.tensor([0.875, 0.65]),
        timestep_indices=torch.tensor([1, 1, 0, 0, 1, 1]),
        token_tags=torch.tensor([0, 0, 2, 2, 1, 1]),
        position_ids=torch.arange(18, dtype=torch.float32).view(6, 3) / 8,
        video_indices=torch.tensor([0, 1]),
        audio_indices=torch.tensor([2, 3]),
        text_indices=torch.tensor([4, 5]),
        return_dict=False,
    )
    inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
    expected = baseline(**inputs)
    observed = predict_row_velocities(native, inputs)
    inputs.update(
        _h3_scheduler_step=1,
        _h3_video_update_mask=torch.ones(2, dtype=torch.bool, device=device),
        _h3_audio_update_mask=torch.ones(2, dtype=torch.bool, device=device),
        _h3_target_only_trajectory=False,
    )
    sched = (FlowMatchSDEDiscreteScheduler(), FlowMatchSDEDiscreteScheduler())
    for scheduler, sigmas in zip(sched, ([1.0, 0.65, 0.25, 0.0], [1.0, 0.875, 0.35, 0.0]), strict=True):
        configure_flow_scheduler(scheduler, sigmas, device)
    algo = SimpleNamespace(noise_level=0.8, sde_type="cps")
    transitions = [
        sample_h3_transition(scheduler, inputs[key], velocity, step=1, **vars(algo))
        for scheduler, key, velocity in zip(sched, ("hidden_states", "audio_hidden_states"), expected, strict=True)
    ]
    old_log_prob = combine_log_probs(transitions[0][1], transitions[1][1])
    next_rows = flatten_joint_latents(transitions[0][0], transitions[1][0]).unsqueeze(1)
    config = SimpleNamespace(algo=algo)
    replay_args = (inputs, None, {"all_next_latents": next_rows}, 0)

    class Wrapped(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner
            self.calls = 0

        def get_base_model(self):
            return self.inner

        def forward(self, **kwargs):
            self.calls += 1
            return self.inner(**kwargs)

    wrapped = Wrapped(native)
    native_output = MiniMaxH3FlowGRPO.forward_and_sample_previous_step(wrapped, sched, config, *replay_args)
    assert wrapped.calls == 1
    ratio = (native_output[0] - old_log_prob).exp()
    torch.testing.assert_close(ratio, torch.ones_like(ratio), rtol=1e-4, atol=1e-5)
    base_output = MiniMaxH3FlowGRPO.forward_and_sample_previous_step(baseline, sched, config, *replay_args)
    differences = {
        "video_max_abs": (observed[0] - expected[0]).abs().max().item(),
        "audio_max_abs": (observed[1] - expected[1]).abs().max().item(),
        "log_prob_max_abs": (native_output[0] - base_output[0]).abs().max().item(),
    }
    for actual, reference in zip((*observed, *native_output), (*expected, *base_output), strict=True):
        torch.testing.assert_close(actual, reference, rtol=1e-4, atol=1e-5)
    return differences
