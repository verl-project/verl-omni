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
"""CPU unit tests for FSDP2-safe SD3 FlowRDM feature extraction, VJP pullback, and DP guidance."""

from __future__ import annotations

import copy
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from tensordict import TensorDict
from verl.utils import tensordict_utils as tu

from verl_omni.pipelines.sd3_flow_rdm.features import (
    SD3_CLIP_TOKENS,
    SD3_DEFAULT_ENTRIES,
    SD3FeatureEntry,
    _deterministic_noise,
    _extract_text_features,
    _pull_back_text_directions,
    _unwrap_transformer_blocks,
    compute_flowrdm_guidance,
)
from verl_omni.trainer.diffusion.diffusion_algos import FlowRDMLoss
from verl_omni.workers.engine.fsdp.diffusers_impl import DiffusersFSDPEngine
from verl_omni.workers.utils.padding import embeds_padding_2_no_padding


class _TinyJointBlock(nn.Module):
    def __init__(self, hidden_dim: int, *, block_index: int, context_pre_only: bool = False) -> None:
        super().__init__()
        self.block_index = block_index
        self.context_pre_only = context_pre_only
        self.gradient_checkpointing = False
        self.img_proj = nn.Linear(hidden_dim, hidden_dim)
        self.txt_proj = nn.Linear(hidden_dim, hidden_dim)
        self.img_to_txt = nn.Linear(hidden_dim, hidden_dim)
        self.txt_to_img = nn.Linear(hidden_dim, hidden_dim)
        self.lora_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.adapters_enabled = True
        self.fail_message: str | None = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        temb: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        if self.fail_message is not None:
            raise RuntimeError(self.fail_message)
        temb_token = temb.unsqueeze(1)
        img_summary = self.img_to_txt(torch.tanh(hidden_states.mean(dim=1, keepdim=True) + temb_token))
        txt_update = 0.15 * torch.sin(self.txt_proj(encoder_hidden_states) + img_summary)
        if self.adapters_enabled:
            txt_update = txt_update + 0.5 * self.lora_proj(encoder_hidden_states)
        next_encoder = encoder_hidden_states + txt_update
        clip_mean = next_encoder[:, : min(SD3_CLIP_TOKENS, next_encoder.shape[1])].mean(dim=1, keepdim=True)
        txt_summary = self.txt_to_img(clip_mean)
        next_hidden = hidden_states + 0.15 * torch.tanh(self.img_proj(hidden_states) + txt_summary + temb_token)
        if self.context_pre_only:
            return None, next_hidden
        return next_encoder, next_hidden


class TinySD3Transformer(nn.Module):
    def __init__(
        self,
        *,
        in_channels: int = 2,
        hidden_dim: int = 8,
        pooled_dim: int = 6,
        num_layers: int = 14,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.hidden_dim = hidden_dim
        self.gradient_checkpointing = False
        self.adapters_enabled = True
        self.forward_call_count = 0
        self.blocks_executed_history: list[int] = []
        self.observed_forward_states: list[dict[str, bool]] = []

        self.pos_embed = nn.Conv2d(in_channels, hidden_dim, kernel_size=2, stride=2)
        self.context_embedder = nn.Linear(hidden_dim, hidden_dim)
        self.pooled_proj = nn.Linear(pooled_dim, hidden_dim)
        self.time_proj = nn.Linear(2, hidden_dim)
        self.transformer_blocks = nn.ModuleList(
            [
                _TinyJointBlock(
                    hidden_dim,
                    block_index=idx,
                    context_pre_only=(idx == num_layers - 1),
                )
                for idx in range(num_layers)
            ]
        )
        self.proj_out = nn.Linear(hidden_dim, in_channels * 4)

    @property
    def is_gradient_checkpointing(self) -> bool:
        return bool(self.gradient_checkpointing) or any(
            bool(getattr(block, "gradient_checkpointing", False)) for block in self.transformer_blocks
        )

    def set_gradient_checkpointing(self, enabled: bool) -> None:
        self.gradient_checkpointing = enabled
        for block in self.transformer_blocks:
            block.gradient_checkpointing = enabled

    def disable_adapters(self) -> None:
        self.adapters_enabled = False
        for block in self.transformer_blocks:
            block.adapters_enabled = False

    def enable_adapters(self) -> None:
        self.adapters_enabled = True
        for block in self.transformer_blocks:
            block.adapters_enabled = True

    def forward(
        self,
        *,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        pooled_projections: torch.Tensor,
        timestep: torch.Tensor,
        return_dict: bool = False,
    ) -> tuple[torch.Tensor]:
        self.forward_call_count += 1
        self.observed_forward_states.append(
            {
                "adapters_enabled": self.adapters_enabled,
                "is_gradient_checkpointing": self.is_gradient_checkpointing,
                "cuda_matmul_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
                "cudnn_tf32": bool(torch.backends.cudnn.allow_tf32),
            }
        )
        batch_size, _, height, width = hidden_states.shape
        patches = self.pos_embed(hidden_states).flatten(2).transpose(1, 2)
        scaled_t = timestep.to(dtype=hidden_states.dtype).unsqueeze(-1) / 1000.0
        time_features = torch.cat([torch.sin(scaled_t), torch.cos(scaled_t)], dim=-1)
        temb = self.time_proj(time_features) + self.pooled_proj(pooled_projections)
        text = self.context_embedder(encoder_hidden_states)

        executed = 0
        for block in self.transformer_blocks:
            if torch.is_grad_enabled() and self.is_gradient_checkpointing:
                text, patches = torch.utils.checkpoint.checkpoint(
                    block,
                    patches,
                    text,
                    temb,
                    use_reentrant=True,
                )
            else:
                text, patches = block(patches, text, temb)
            executed += 1
        self.blocks_executed_history.append(executed)

        out = self.proj_out(patches).transpose(1, 2).reshape(batch_size, self.in_channels, height, width)
        if not return_dict:
            return (out,)
        raise AssertionError("FlowRDM must pass return_dict=False.")


class _FakePeftWrapper(nn.Module):
    def __init__(self, base: TinySD3Transformer) -> None:
        super().__init__()
        self._base = base

    def get_base_model(self) -> TinySD3Transformer:
        return self._base

    def disable_adapters(self) -> None:
        self._base.disable_adapters()

    def enable_adapters(self) -> None:
        self._base.enable_adapters()

    def forward(self, **kwargs: Any) -> Any:
        return self._base(**kwargs)


class _FakeFSDP2Wrapper(nn.Module):
    def __init__(self, wrapped: nn.Module) -> None:
        super().__init__()
        self._fsdp_wrapped_module = wrapped
        self.pre_forward_unshard_calls = 0
        self.post_forward_reshard_calls = 0

    def disable_adapters(self) -> None:
        self._fsdp_wrapped_module.disable_adapters()

    def enable_adapters(self) -> None:
        self._fsdp_wrapped_module.enable_adapters()

    def forward(self, **kwargs: Any) -> Any:
        self.pre_forward_unshard_calls += 1
        output = self._fsdp_wrapped_module(**kwargs)
        self.post_forward_reshard_calls += 1
        return output


class FakeEngine:
    _unpad_nested_embeds = staticmethod(DiffusersFSDPEngine._unpad_nested_embeds)

    def __init__(self, module: nn.Module, *, dp_group: Any = None) -> None:
        self.module = module
        self._dp_group = dp_group
        self.use_ulysses_sp = False
        self.ulysses_sequence_parallel_size = 1

    @contextmanager
    def disable_adapter(self):
        self.module.disable_adapters()
        try:
            yield
        finally:
            self.module.enable_adapters()

    def get_data_parallel_group(self) -> Any:
        return self._dp_group


def _build_wrapped_engine(
    seed: int = 123,
    *,
    dp_group: Any = None,
) -> tuple[FakeEngine, TinySD3Transformer, _FakeFSDP2Wrapper]:
    torch.manual_seed(seed)
    base = TinySD3Transformer()
    peft_wrapped = _FakePeftWrapper(base)
    fsdp_wrapped = _FakeFSDP2Wrapper(peft_wrapped)
    return FakeEngine(fsdp_wrapped, dp_group=dp_group), base, fsdp_wrapped


def _make_sd3_batch(
    *,
    batch_size: int = 4,
    seq_len: int = 84,
    seed: int = 7,
    group_ids: list[int] | None = None,
    rewards: list[float] | None = None,
) -> TensorDict:
    gen = torch.Generator().manual_seed(seed)
    latents_clean = torch.randn(batch_size, 2, 4, 4, generator=gen)
    prompt_embeds = torch.randn(batch_size, seq_len, 8, generator=gen)
    prompt_embeds_mask = torch.ones(batch_size, seq_len, dtype=torch.bool)
    pooled_prompt_embeds = torch.randn(batch_size, 6, generator=gen)
    if group_ids is None:
        group_ids = [0] * batch_size
    if rewards is None:
        rewards = [float(i) * 0.7 - 0.5 for i in range(batch_size)]
    return TensorDict(
        {
            "latents_clean": latents_clean,
            "prompt_embeds": prompt_embeds,
            "prompt_embeds_mask": prompt_embeds_mask,
            "pooled_prompt_embeds": pooled_prompt_embeds,
            "flowrdm_group_id": torch.tensor(group_ids, dtype=torch.long),
            "flowrdm_rewards": torch.tensor(rewards, dtype=torch.float32),
        },
        batch_size=[batch_size],
    )


def test_vjp_matches_finite_differences() -> None:
    engine, base, _ = _build_wrapped_engine(seed=11)
    assert _unwrap_transformer_blocks(engine.module) is base.transformer_blocks

    entries = (
        SD3FeatureEntry(key="text_b6_s65", block=6, noise_level=0.65, weight=1.25),
        SD3FeatureEntry(key="text_b8_s50", block=8, noise_level=0.50, weight=0.75),
        SD3FeatureEntry(key="text_b12_s80", block=12, noise_level=0.80, weight=1.50),
    )
    batch = _make_sd3_batch(batch_size=3, seq_len=82, seed=19)
    latents = batch["latents_clean"]
    prompt_embeds = batch["prompt_embeds"]
    pooled = batch["pooled_prompt_embeds"]

    feat_dim = SD3_CLIP_TOKENS * base.hidden_dim
    gen = torch.Generator().manual_seed(29)
    feature_directions = {
        entry.key: torch.randn(latents.shape[0], feat_dim, generator=gen, dtype=torch.float32) for entry in entries
    }

    vjp = _pull_back_text_directions(
        engine,
        latents,
        prompt_embeds,
        pooled,
        entries,
        feature_directions,
        chunk_size=2,
    )
    assert vjp.shape == latents.shape
    assert vjp.dtype == torch.float32

    base_fp64 = copy.deepcopy(base).double()
    base_fp64.disable_adapters()
    pe64 = prompt_embeds.double()
    pp64 = pooled.double()
    dirs64 = {key: val.double() for key, val in feature_directions.items()}
    noise64 = {
        entry.noise_level: _deterministic_noise(tuple(latents.shape[1:]), entry.noise_level, latents.device).double()
        for entry in entries
    }

    def scalar_objective(x64: torch.Tensor) -> float:
        total = 0.0
        for entry in entries:
            assert entry.block is not None
            captured: dict[int, torch.Tensor] = {}
            handle = base_fp64.transformer_blocks[entry.block].register_forward_hook(
                lambda _m, _inp, out, idx=entry.block, store=captured: store.__setitem__(idx, out[0])
            )
            try:
                noised = (1.0 - entry.noise_level) * x64 + entry.noise_level * noise64[entry.noise_level]
                timesteps = torch.full((x64.shape[0],), entry.noise_level * 1000.0, dtype=torch.float64)
                base_fp64(
                    hidden_states=noised,
                    encoder_hidden_states=pe64,
                    pooled_projections=pp64,
                    timestep=timesteps,
                    return_dict=False,
                )
            finally:
                handle.remove()
            clip_tokens = captured[entry.block][:, :SD3_CLIP_TOKENS]
            phi = F.layer_norm(clip_tokens, (clip_tokens.shape[-1],)).flatten(1)
            total += float(entry.weight) * float((phi * dirs64[entry.key]).sum().item())
        return total

    eps = 1e-4
    x_base = latents.double()
    fd_grad = torch.zeros_like(x_base)
    flat_x = x_base.reshape(-1)
    flat_fd = fd_grad.reshape(-1)
    with torch.no_grad():
        for coord in range(flat_x.numel()):
            x_pos = flat_x.clone()
            x_neg = flat_x.clone()
            x_pos[coord] += eps
            x_neg[coord] -= eps
            val_pos = scalar_objective(x_pos.reshape(x_base.shape))
            val_neg = scalar_objective(x_neg.reshape(x_base.shape))
            flat_fd[coord] = (val_pos - val_neg) / (2.0 * eps)

    torch.testing.assert_close(vjp, fd_grad.float(), atol=1e-3, rtol=1e-2)


def test_feature_extractor_unpads_nested_prompt_embeds() -> None:
    dense_engine, _, _ = _build_wrapped_engine(seed=41)
    nested_engine, _, _ = _build_wrapped_engine(seed=41)

    max_seq_len = 92
    valid_lengths = [77, 81, 86, 92]
    dense_batch = _make_sd3_batch(
        batch_size=4,
        seq_len=max_seq_len,
        seed=43,
        group_ids=[0, 0, 1, 1],
        rewards=[0.1, 0.9, -0.4, 0.6],
    )
    mask = torch.zeros(4, max_seq_len, dtype=torch.bool)
    for row, length in enumerate(valid_lengths):
        mask[row, :length] = True
        dense_batch["prompt_embeds"][row, length:, :] = 0.0
    dense_batch["prompt_embeds_mask"] = mask

    nested_batch = embeds_padding_2_no_padding(dense_batch.clone())
    assert nested_batch["prompt_embeds"].is_nested
    assert nested_batch["prompt_embeds_mask"].is_nested

    dense_guidance, dense_anchor, dense_metrics = compute_flowrdm_guidance(dense_engine, dense_batch)
    nested_guidance, nested_anchor, nested_metrics = compute_flowrdm_guidance(nested_engine, nested_batch)

    torch.testing.assert_close(nested_guidance, dense_guidance, atol=1e-6, rtol=1e-6)
    assert torch.equal(nested_anchor, dense_anchor)
    for key, value in dense_metrics.items():
        assert nested_metrics[key] == pytest.approx(value, abs=1e-6)

    maskless_dense = _make_sd3_batch(
        batch_size=4,
        seq_len=84,
        seed=47,
        group_ids=[0, 0, 1, 1],
        rewards=[0.2, 0.8, -0.3, 0.5],
    )
    del maskless_dense["prompt_embeds_mask"]
    maskless_nested = embeds_padding_2_no_padding(maskless_dense.clone())
    assert maskless_nested["prompt_embeds"].is_nested
    assert not isinstance(maskless_nested.get("prompt_embeds_mask", None), torch.Tensor)
    g_dense, a_dense, _ = compute_flowrdm_guidance(_build_wrapped_engine(seed=41)[0], maskless_dense)
    g_nested, a_nested, _ = compute_flowrdm_guidance(_build_wrapped_engine(seed=41)[0], maskless_nested)
    torch.testing.assert_close(g_nested, g_dense, atol=1e-6, rtol=1e-6)
    assert torch.equal(a_nested, a_dense)


def test_vjp_pullback_preserves_grad_ckpt_tf32_and_zero_param_grads() -> None:
    engine, base, fsdp_wrapper = _build_wrapped_engine(seed=53)
    base.set_gradient_checkpointing(True)
    batch = _make_sd3_batch(batch_size=4, seq_len=84, seed=59, group_ids=[0, 0, 0, 0], rewards=[-1.0, 0.0, 0.5, 2.0])

    orig_matmul_prec = torch.get_float32_matmul_precision()
    orig_cuda_tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
    orig_cudnn_tf32 = bool(torch.backends.cudnn.allow_tf32)
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        assert base.is_gradient_checkpointing is True
        assert base.adapters_enabled is True

        guidance, anchor, metrics = compute_flowrdm_guidance(engine, batch)
        assert guidance.shape == batch["latents_clean"].shape
        assert guidance.dtype == torch.float32
        assert guidance.device == batch["latents_clean"].device
        assert anchor.shape == (4,)
        assert anchor.dtype == torch.bool
        assert anchor.device == batch["latents_clean"].device
        assert metrics["flowrdm/active_groups"] == 1.0

        assert fsdp_wrapper.pre_forward_unshard_calls == base.forward_call_count
        assert fsdp_wrapper.post_forward_reshard_calls == base.forward_call_count
        assert base.forward_call_count > 0
        assert all(count == len(base.transformer_blocks) for count in base.blocks_executed_history)
        assert all(
            state
            == {
                "adapters_enabled": False,
                "is_gradient_checkpointing": False,
                "cuda_matmul_tf32": False,
                "cudnn_tf32": False,
            }
            for state in base.observed_forward_states
        )

        for param in base.parameters():
            assert param.grad is None
        for block in base.transformer_blocks:
            assert len(block._forward_hooks) == 0
        assert base.adapters_enabled is True
        assert base.is_gradient_checkpointing is True
        assert bool(torch.backends.cuda.matmul.allow_tf32) is True
        assert bool(torch.backends.cudnn.allow_tf32) is True

        base.transformer_blocks[8].fail_message = "simulated forward failure"
        with pytest.raises(RuntimeError, match="simulated forward failure"):
            compute_flowrdm_guidance(engine, batch)

        for param in base.parameters():
            assert param.grad is None
        for block in base.transformer_blocks:
            assert len(block._forward_hooks) == 0
        assert base.adapters_enabled is True
        assert base.is_gradient_checkpointing is True
        assert bool(torch.backends.cuda.matmul.allow_tf32) is True
        assert bool(torch.backends.cudnn.allow_tf32) is True
    finally:
        torch.set_float32_matmul_precision(orig_matmul_prec)
        torch.backends.cuda.matmul.allow_tf32 = orig_cuda_tf32
        torch.backends.cudnn.allow_tf32 = orig_cudnn_tf32


def test_dp_gathered_directions_match_single_rank(monkeypatch: pytest.MonkeyPatch) -> None:
    full_batch = _make_sd3_batch(
        batch_size=4,
        seq_len=84,
        seed=71,
        group_ids=[5, 5, 5, 5],
        rewards=[-0.8, 0.2, 0.9, 2.4],
    )
    tu.assign_non_tensor(full_batch, flowrdm_feature_chunk=2, flowrdm_pull_back_chunk=1)

    single_engine, _, _ = _build_wrapped_engine(seed=73, dp_group=None)
    single_guidance, single_anchor, single_metrics = compute_flowrdm_guidance(single_engine, full_batch)

    class _DummyGroup:
        def __init__(self, rank: int, world_size: int) -> None:
            self.rank = rank
            self.world_size = world_size

    barrier = threading.Barrier(2)
    staging: list[torch.Tensor | None] = [None, None]

    def fake_get_world_size(group: Any = None) -> int:
        assert isinstance(group, _DummyGroup)
        return group.world_size

    def fake_get_rank(group: Any = None) -> int:
        assert isinstance(group, _DummyGroup)
        return group.rank

    def fake_all_gather(tensor_list: list[torch.Tensor], tensor: torch.Tensor, group: Any = None) -> None:
        assert isinstance(group, _DummyGroup)
        staging[group.rank] = tensor.detach().clone()
        barrier.wait()
        for idx in range(group.world_size):
            src = staging[idx]
            assert src is not None
            tensor_list[idx].copy_(src)
        barrier.wait()

    monkeypatch.setattr(torch.distributed, "get_world_size", fake_get_world_size)
    monkeypatch.setattr(torch.distributed, "get_rank", fake_get_rank)
    monkeypatch.setattr(torch.distributed, "all_gather", fake_all_gather)

    group0 = _DummyGroup(rank=0, world_size=2)
    group1 = _DummyGroup(rank=1, world_size=2)
    engine0, _, _ = _build_wrapped_engine(seed=73, dp_group=group0)
    engine1, _, _ = _build_wrapped_engine(seed=73, dp_group=group1)

    rank0_batch = full_batch[:2].clone()
    rank1_batch = full_batch[2:].clone()
    tu.assign_non_tensor(rank0_batch, flowrdm_feature_chunk=2, flowrdm_pull_back_chunk=1)
    tu.assign_non_tensor(rank1_batch, flowrdm_feature_chunk=2, flowrdm_pull_back_chunk=1)

    def run_rank(eng: FakeEngine, shard: TensorDict) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
        return compute_flowrdm_guidance(eng, shard)

    with ThreadPoolExecutor(max_workers=2) as pool:
        fut0 = pool.submit(run_rank, engine0, rank0_batch)
        fut1 = pool.submit(run_rank, engine1, rank1_batch)
        guidance0, anchor0, metrics0 = fut0.result()
        guidance1, anchor1, metrics1 = fut1.result()

    gathered_guidance = torch.cat([guidance0, guidance1], dim=0)
    gathered_anchor = torch.cat([anchor0, anchor1], dim=0)
    torch.testing.assert_close(gathered_guidance, single_guidance, atol=1e-6, rtol=1e-6)
    assert torch.equal(gathered_anchor, single_anchor)

    single_bw = single_engine._flowrdm_bandwidths
    bw0 = engine0._flowrdm_bandwidths
    bw1 = engine1._flowrdm_bandwidths
    assert set(bw0) == set(single_bw)
    assert set(bw1) == set(single_bw)
    for key, expected in single_bw.items():
        assert bw0[key] == pytest.approx(expected, abs=1e-6)
        assert bw1[key] == pytest.approx(expected, abs=1e-6)
    for key, expected in single_metrics.items():
        assert metrics0[key] == pytest.approx(expected, abs=1e-6)
        assert metrics1[key] == pytest.approx(expected, abs=1e-6)


def test_multi_entry_weighting_and_engine_bandwidth_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    batch = _make_sd3_batch(
        batch_size=4,
        seq_len=84,
        seed=89,
        group_ids=[0, 0, 0, 0],
        rewards=[-1.2, -0.1, 0.4, 1.9],
    )
    engine, base, _ = _build_wrapped_engine(seed=97)

    guidance, anchor, metrics = compute_flowrdm_guidance(engine, batch)
    rms = guidance.double().square().mean().sqrt().item()
    assert rms == pytest.approx(1.0, abs=1e-6)
    assert not bool(anchor.any())
    assert metrics["flowrdm/guidance_rms"] == pytest.approx(1.0, abs=1e-6)
    assert metrics["flowrdm/directed_samples"] == 4.0
    for entry in SD3_DEFAULT_ENTRIES:
        assert f"flowrdm/bandwidth/{entry.key}" in metrics

    text_entries = tuple(entry for entry in SD3_DEFAULT_ENTRIES if entry.block is not None)
    latent_entry = next(entry for entry in SD3_DEFAULT_ENTRIES if entry.block is None)
    alpha, active = FlowRDMLoss.centered_weights(batch["flowrdm_rewards"], batch["flowrdm_group_id"], 1)
    cached_bw = engine._flowrdm_bandwidths
    text_feats = _extract_text_features(
        engine,
        batch["latents_clean"],
        batch["prompt_embeds"],
        batch["pooled_prompt_embeds"],
        text_entries,
        chunk_size=4,
    )
    text_dirs = {
        entry.key: FlowRDMLoss.witness_gradient(
            text_feats[entry.key],
            alpha,
            batch["flowrdm_group_id"],
            1,
            kernel="gaussian",
            bandwidth=cached_bw[entry.key],
        )[0].float()
        for entry in text_entries
    }
    raw_vjp = _pull_back_text_directions(
        engine,
        batch["latents_clean"],
        batch["prompt_embeds"],
        batch["pooled_prompt_embeds"],
        text_entries,
        text_dirs,
        chunk_size=4,
    )
    norm_text, _ = FlowRDMLoss.normalize_group_rms(raw_vjp, batch["flowrdm_group_id"], 1, active=active)
    latent_dir = FlowRDMLoss.witness_gradient(
        batch["latents_clean"].flatten(1),
        alpha,
        batch["flowrdm_group_id"],
        1,
        kernel="gaussian",
        bandwidth=cached_bw["latent"],
    )[0].reshape_as(batch["latents_clean"])
    norm_latent, _ = FlowRDMLoss.normalize_group_rms(latent_dir, batch["flowrdm_group_id"], 1, active=active)
    expected_combined, _ = FlowRDMLoss.normalize_group_rms(
        float(latent_entry.weight) * norm_latent + sum(float(e.weight) for e in text_entries) * norm_text,
        batch["flowrdm_group_id"],
        1,
        active=active,
    )
    torch.testing.assert_close(guidance, expected_combined, atol=1e-6, rtol=1e-6)

    def fail_if_recomputed(*_args: Any, **_kwargs: Any) -> float:
        pytest.fail("median_bandwidth should not be recomputed after step-1 caching on engine.")

    monkeypatch.setattr(FlowRDMLoss, "median_bandwidth", fail_if_recomputed)
    batch_step2 = _make_sd3_batch(
        batch_size=4,
        seq_len=84,
        seed=101,
        group_ids=[0, 0, 0, 0],
        rewards=[0.5, -0.3, 1.1, 2.0],
    )
    _, _, metrics_step2 = compute_flowrdm_guidance(engine, batch_step2)
    for entry in SD3_DEFAULT_ENTRIES:
        assert metrics_step2[f"flowrdm/bandwidth/{entry.key}"] == pytest.approx(cached_bw[entry.key], abs=1e-6)

    fixed_engine, _, _ = _build_wrapped_engine(seed=97)
    fixed_bw = {entry.key: 2.25 + idx * 0.5 for idx, entry in enumerate(SD3_DEFAULT_ENTRIES)}
    batch_fixed = batch.clone()
    tu.assign_non_tensor(batch_fixed, flowrdm_fixed_bandwidths=fixed_bw)
    _, _, metrics_fixed = compute_flowrdm_guidance(fixed_engine, batch_fixed)
    for entry in SD3_DEFAULT_ENTRIES:
        assert metrics_fixed[f"flowrdm/bandwidth/{entry.key}"] == pytest.approx(fixed_bw[entry.key], abs=1e-6)

    latent_engine, latent_base, _ = _build_wrapped_engine(seed=103)
    batch_latent = batch.clone()
    tu.assign_non_tensor(batch_latent, flowrdm_representation_mode="latent", flowrdm_fixed_bandwidths={"latent": 1.75})
    latent_guidance, _, latent_metrics = compute_flowrdm_guidance(latent_engine, batch_latent)
    assert latent_base.forward_call_count == 0
    assert latent_guidance.double().square().mean().sqrt().item() == pytest.approx(1.0, abs=1e-6)
    assert set(key for key in latent_metrics if key.startswith("flowrdm/bandwidth/")) == {"flowrdm/bandwidth/latent"}

    bf16_engine, bf16_base, _ = _build_wrapped_engine(seed=107)
    bf16_base.to(dtype=torch.bfloat16)
    mixed_group_batch = _make_sd3_batch(
        batch_size=4,
        seq_len=84,
        seed=109,
        group_ids=[2, 2, 7, 7],
        rewards=[0.1, 1.3, 0.5, 0.5],
    )
    tu.assign_non_tensor(mixed_group_batch, flowrdm_kernel="linear")
    bf16_guidance, bf16_anchor, bf16_metrics = compute_flowrdm_guidance(bf16_engine, mixed_group_batch)
    assert bf16_guidance.dtype == torch.float32
    assert torch.isfinite(bf16_guidance).all()
    assert bf16_guidance[:2].double().square().mean().sqrt().item() == pytest.approx(1.0, abs=1e-5)
    assert float(bf16_guidance[2:].abs().max().item()) == 0.0
    assert not bool(bf16_anchor.any())
    assert bf16_metrics["flowrdm/active_groups"] == 1.0
    assert bf16_metrics["flowrdm/directed_samples"] == 2.0
    assert not any(key.startswith("flowrdm/bandwidth/") for key in bf16_metrics)


def test_ulysses_sequence_parallelism_fails_closed() -> None:
    sp_engine, sp_base, _ = _build_wrapped_engine(seed=113)
    sp_engine.use_ulysses_sp = True
    sp_engine.ulysses_sequence_parallel_size = 2
    batch = _make_sd3_batch(
        batch_size=4,
        seq_len=84,
        seed=127,
        group_ids=[0, 0, 0, 0],
        rewards=[-0.5, 0.1, 0.6, 1.4],
    )

    with pytest.raises(NotImplementedError, match="ulysses_sequence_parallel_size"):
        compute_flowrdm_guidance(sp_engine, batch)
    assert sp_base.forward_call_count == 0
