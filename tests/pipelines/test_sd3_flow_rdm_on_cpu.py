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
import math
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from tensordict import TensorDict
from verl.utils.tensor import tensordict_utils as tu

from verl_omni.pipelines.sd3_flow_rdm.features import (
    SD3_CLIP_TOKENS,
    SD3_DEFAULT_ENTRIES,
    SD3FeatureEntry,
    _deterministic_noise,
    _extract_text_features,
    _no_tf32,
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

    def per_sample_objective(x64: torch.Tensor) -> torch.Tensor:
        copies = x64.shape[0] // latents.shape[0]
        total = torch.zeros(x64.shape[0], dtype=torch.float64)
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
                    encoder_hidden_states=pe64.repeat(copies, 1, 1),
                    pooled_projections=pp64.repeat(copies, 1),
                    timestep=timesteps,
                    return_dict=False,
                )
            finally:
                handle.remove()
            clip_tokens = captured[entry.block][:, :SD3_CLIP_TOKENS]
            phi = F.layer_norm(clip_tokens, (clip_tokens.shape[-1],)).flatten(1)
            total += entry.weight * (phi * dirs64[entry.key].repeat(copies, 1)).sum(dim=1)
        return total

    eps = 1e-4
    x_base = latents.double()
    coord_count = x_base[0].numel()
    offsets = eps * torch.eye(coord_count, dtype=torch.float64).view(coord_count, 1, *x_base.shape[1:])
    with torch.no_grad():
        val_pos = per_sample_objective((x_base + offsets).flatten(0, 1))
        val_neg = per_sample_objective((x_base - offsets).flatten(0, 1))
    fd_grad = ((val_pos - val_neg) / (2.0 * eps)).view(coord_count, -1).T.reshape_as(x_base)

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

    nested_batch["prompt_embeds_mask"] = mask
    with pytest.raises(ValueError, match="requires a nested prompt_embeds_mask"):
        compute_flowrdm_guidance(nested_engine, nested_batch)


def test_vjp_pullback_preserves_grad_ckpt_tf32_and_zero_param_grads() -> None:
    engine, base, fsdp_wrapper = _build_wrapped_engine(seed=53)
    base.set_gradient_checkpointing(True)
    batch = _make_sd3_batch(batch_size=4, seq_len=84, seed=59, group_ids=[0, 0, 0, 0], rewards=[-1.0, 0.0, 0.5, 2.0])

    root_grads = []

    def track_root_backward(_module, _inputs, output):
        if output[0].requires_grad:
            output[0].register_hook(root_grads.append)

    fsdp_wrapper.register_forward_hook(track_root_backward)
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
        assert len(root_grads) == len({entry.noise_level for entry in SD3_DEFAULT_ENTRIES if entry.block is not None})
        assert all(torch.count_nonzero(grad) == 0 for grad in root_grads)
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
        rewards=[-0.8, -0.8, 2.4, 2.4],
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

    with _no_tf32(), ThreadPoolExecutor(max_workers=2) as pool:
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


def test_gaussian_bandwidth_waits_for_active_group_and_survives_resume() -> None:
    from verl_omni.pipelines.sd3_flow_rdm import StableDiffusion3FlowRDM

    def make_engine():
        engine = FakeEngine(nn.Linear(1, 1))
        engine.optimizer = torch.optim.AdamW(engine.module.parameters())
        StableDiffusion3FlowRDM.configure_optimizers(engine)
        return engine

    batch = _make_sd3_batch(batch_size=2, rewards=[1.0, 1.0])
    batch["latents_clean"] = torch.tensor([0.0, 2.0]).view(2, 1, 1, 1)
    tu.assign_non_tensor(batch, flowrdm_representation_mode="latent")
    engine = make_engine()
    guidance, anchor, metrics = compute_flowrdm_guidance(engine, batch)
    assert not guidance.any() and not anchor.any()
    assert metrics == {"flowrdm/active_groups": 0.0, "flowrdm/directed_samples": 0.0, "flowrdm/guidance_rms": 0.0}

    resumed = make_engine()
    resumed.optimizer.load_state_dict(engine.optimizer.state_dict())
    batch["flowrdm_rewards"][1] = 2.0
    batch["latents_clean"].mul_(10)
    _, _, metrics = compute_flowrdm_guidance(resumed, batch)
    assert metrics["flowrdm/bandwidth/latent"] == pytest.approx(10.0)

    restored = make_engine()
    restored.optimizer.load_state_dict(resumed.optimizer.state_dict())
    batch["latents_clean"].mul_(3)
    _, _, metrics = compute_flowrdm_guidance(restored, batch)
    assert metrics["flowrdm/bandwidth/latent"] == pytest.approx(10.0)

    batch["flowrdm_rewards"].fill_(1.0)
    _, _, metrics = compute_flowrdm_guidance(restored, batch)
    assert metrics["flowrdm/bandwidth/latent"] == pytest.approx(10.0)

    tu.assign_non_tensor(batch, flowrdm_fixed_bandwidths={"latent": 1.75})
    _, _, metrics = compute_flowrdm_guidance(restored, batch)
    assert metrics["flowrdm/bandwidth/latent"] == pytest.approx(1.75)


@pytest.mark.parametrize(
    "options",
    [
        {"flowrdm_kernel": "linear"},
        {"flowrdm_fixed_bandwidths": {entry.key: 1.5 for entry in SD3_DEFAULT_ENTRIES}},
    ],
)
def test_inactive_batch_skips_the_frozen_dit(options: dict[str, Any]) -> None:
    engine, base, _ = _build_wrapped_engine()
    batch = _make_sd3_batch(rewards=[1.0] * 4)
    tu.assign_non_tensor(batch, **options)
    guidance, anchor, metrics = compute_flowrdm_guidance(engine, batch)
    assert base.forward_call_count == 0
    assert not guidance.any() and not anchor.any()
    bandwidths = {key.rpartition("/")[2]: value for key, value in metrics.items() if "/bandwidth/" in key}
    assert bandwidths == options.get("flowrdm_fixed_bandwidths", {})


def test_missing_fixed_bandwidth_fails_on_an_inactive_batch() -> None:
    engine, _, _ = _build_wrapped_engine()
    batch = _make_sd3_batch(rewards=[1.0] * 4)
    tu.assign_non_tensor(batch, flowrdm_fixed_bandwidths={"latent": 1.5})
    with pytest.raises(ValueError, match="missing entry 'text_b6_s65'"):
        compute_flowrdm_guidance(engine, batch)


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


class _DualAdapterPeftWrapper(nn.Module):
    def __init__(self, base: TinySD3Transformer, *, seed: int = 211) -> None:
        super().__init__()
        self._base = base
        for name, param in self._base.named_parameters():
            param.requires_grad_("lora_proj" in name)
        gen = torch.Generator().manual_seed(seed)
        self.default_head_lora = nn.Conv2d(base.in_channels, base.in_channels, kernel_size=1, bias=False)
        self.old_head_lora = nn.Conv2d(base.in_channels, base.in_channels, kernel_size=1, bias=False)
        with torch.no_grad():
            self.default_head_lora.weight.copy_(torch.randn(self.default_head_lora.weight.shape, generator=gen) * 0.2)
            self.old_head_lora.weight.copy_(torch.randn(self.old_head_lora.weight.shape, generator=gen) * 0.2)
        self.old_head_lora.requires_grad_(False)
        self.active_adapter = "default"
        self._disabled = False

    def get_base_model(self) -> TinySD3Transformer:
        return self._base

    def disable_adapters(self) -> None:
        self._disabled = True
        self._base.disable_adapters()

    def enable_adapters(self) -> None:
        self._disabled = False
        self._base.enable_adapters()

    def set_adapter(self, adapter_name: str) -> None:
        self.active_adapter = adapter_name
        if not self._disabled:
            if adapter_name == "default":
                self._base.enable_adapters()
            else:
                self._base.disable_adapters()

    def forward(self, **kwargs: Any) -> tuple[torch.Tensor]:
        if self._disabled:
            return self._base(**kwargs)
        if self.active_adapter == "old":
            prev_enabled = self._base.adapters_enabled
            self._base.disable_adapters()
            try:
                (base_out,) = self._base(**kwargs)
            finally:
                if prev_enabled:
                    self._base.enable_adapters()
            return (base_out + 0.25 * self.old_head_lora(kwargs["hidden_states"]),)
        (base_out,) = self._base(**kwargs)
        return (base_out + 0.25 * self.default_head_lora(kwargs["hidden_states"]),)


def test_sd3_flow_rdm_registry_and_stateless_contract() -> None:
    import inspect

    import verl_omni.pipelines as pipelines_pkg
    from verl_omni.pipelines.model_base import DiffusionModelBase, VllmOmniPipelineBase
    from verl_omni.pipelines.sd3_flow_grpo.diffusers_training_adapter import StableDiffusion3FlowGRPO
    from verl_omni.pipelines.sd3_flow_grpo.vllm_omni_rollout_adapter import StableDiffusion3PipelineWithLogProb
    from verl_omni.pipelines.sd3_flow_rdm import StableDiffusion3FlowRDM, StableDiffusion3FlowRDMPipeline

    model_cfg = SimpleNamespace(architecture="StableDiffusion3Pipeline", algorithm="flow_rdm", external_lib=None)
    assert DiffusionModelBase.get_class(model_cfg) is StableDiffusion3FlowRDM
    assert DiffusionModelBase.get_class_by_name("StableDiffusion3Pipeline", "flow_rdm") is StableDiffusion3FlowRDM
    assert issubclass(StableDiffusion3FlowRDM, StableDiffusion3FlowGRPO)
    assert StableDiffusion3FlowRDM.uses_reference_prediction is False
    assert StableDiffusion3FlowRDM.old_policy_adapter == "old"

    assert "__init__" not in StableDiffusion3FlowRDM.__dict__
    for attr_name, raw_attr in StableDiffusion3FlowRDM.__dict__.items():
        if attr_name.startswith("__") and attr_name.endswith("__"):
            continue
        if isinstance(raw_attr, classmethod | staticmethod | property):
            continue
        if inspect.isfunction(raw_attr):
            pytest.fail(f"StableDiffusion3FlowRDM must be stateless; found instance method {attr_name!r}")

    assert VllmOmniPipelineBase.get_class("StableDiffusion3Pipeline", "flow_rdm") is StableDiffusion3FlowRDMPipeline
    assert issubclass(StableDiffusion3FlowRDMPipeline, StableDiffusion3PipelineWithLogProb)
    assert StableDiffusion3FlowRDMPipeline.supports_request_batch is True
    assert "StableDiffusion3FlowRDM" in pipelines_pkg.__all__
    assert "StableDiffusion3FlowRDMPipeline" in pipelines_pkg.__all__


def test_sd3_flow_rdm_prepare_inputs_and_forward_backward_batch_end_to_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from functools import partial

    from verl_omni.pipelines.sd3_flow_rdm import StableDiffusion3FlowRDM
    from verl_omni.workers.config import DiffusionActorConfig, DiffusionLossConfig
    from verl_omni.workers.engine.fsdp import diffusers_impl
    from verl_omni.workers.utils.losses import diffusion_loss

    torch.manual_seed(307)
    base = TinySD3Transformer()
    peft_wrapper = _DualAdapterPeftWrapper(base, seed=311)
    fsdp_wrapper = _FakeFSDP2Wrapper(peft_wrapper)

    guidance_scale = 3.5
    model_config = SimpleNamespace(
        architecture="StableDiffusion3Pipeline",
        algorithm="flow_rdm",
        external_lib=None,
        condition_row_fields=[],
        pipeline=SimpleNamespace(guidance_scale=guidance_scale),
    )
    scheduler = SimpleNamespace(config=SimpleNamespace(num_train_timesteps=1000))

    engine = object.__new__(diffusers_impl.NFTDiffusersFSDPEngine)
    engine.module = fsdp_wrapper
    engine.model_config = model_config
    engine.scheduler = scheduler
    engine.use_ulysses_sp = False
    engine.ulysses_sequence_parallel_size = 1
    engine.get_data_parallel_group = lambda: None
    disable_calls = 0

    @contextmanager
    def _disable_adapter():
        nonlocal disable_calls
        disable_calls += 1
        peft_wrapper.disable_adapters()
        try:
            yield
        finally:
            peft_wrapper.enable_adapters()

    @contextmanager
    def _use_adapter(name: str):
        prev = peft_wrapper.active_adapter
        peft_wrapper.set_adapter(name)
        try:
            yield
        finally:
            peft_wrapper.set_adapter(prev)

    engine.disable_adapter = _disable_adapter
    engine.use_adapter = _use_adapter
    engine._set_adapter = peft_wrapper.set_adapter
    monkeypatch.setattr(diffusers_impl, "get_device_id", lambda: "cpu")

    batch_size, num_steps, seq_len = 4, 2, 82
    batch = _make_sd3_batch(
        batch_size=batch_size,
        seq_len=seq_len,
        seed=313,
        group_ids=[0, 0, 1, 1],
        rewards=[-0.7, 1.3, 0.4, 0.4],
    )
    gen = torch.Generator().manual_seed(317)
    batch["train_latents"] = torch.randn(batch_size, num_steps, 2, 4, 4, generator=gen)
    batch["train_timesteps"] = torch.tensor([[900.0, 500.0]] * batch_size)
    batch["train_timesteps_next"] = torch.tensor([[500.0, 0.0]] * batch_size)
    batch["negative_prompt_embeds"] = torch.randn(batch_size, seq_len, 8, generator=gen)
    batch["negative_prompt_embeds_mask"] = torch.ones(batch_size, seq_len, dtype=torch.bool)
    batch["negative_pooled_prompt_embeds"] = torch.randn(batch_size, 6, generator=gen)
    tu.assign_non_tensor(
        batch,
        micro_batch_size_per_gpu=batch_size,
        return_model_output=True,
        flowrdm_feature_chunk=2,
        flowrdm_pull_back_chunk=2,
    )

    observed_prepare_shapes: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    orig_prepare_model_inputs = StableDiffusion3FlowRDM.prepare_model_inputs

    def spy_prepare_model_inputs(
        module: Any,
        cfg: Any,
        latents: torch.Tensor,
        timesteps: torch.Tensor,
        *args: Any,
        **kwargs: Any,
    ) -> Any:
        observed_prepare_shapes.append((tuple(latents.shape), tuple(timesteps.shape)))
        return orig_prepare_model_inputs(module, cfg, latents, timesteps, *args, **kwargs)

    monkeypatch.setattr(StableDiffusion3FlowRDM, "prepare_model_inputs", staticmethod(spy_prepare_model_inputs))

    observed_loss_calls: list[dict[str, torch.Tensor | None]] = []
    orig_compute_loss = FlowRDMLoss.compute_loss

    def spy_compute_loss(**kwargs: Any) -> Any:
        observed_loss_calls.append(
            {
                "forward_prediction": kwargs["forward_prediction"].detach().clone(),
                "old_prediction": kwargs["old_prediction"].detach().clone(),
                "t_expanded": kwargs["t_expanded"].detach().clone(),
                "flowrdm_guidance": kwargs["flowrdm_guidance"].detach().clone(),
                "sigma_next": kwargs["sigma_next"].detach().clone(),
                "flowrdm_anchor": (
                    None if kwargs.get("flowrdm_anchor") is None else kwargs["flowrdm_anchor"].detach().clone()
                ),
            }
        )
        return orig_compute_loss(**kwargs)

    monkeypatch.setattr(FlowRDMLoss, "compute_loss", staticmethod(spy_compute_loss))

    expected_guidance, expected_anchor, _ = compute_flowrdm_guidance(engine, batch.clone())
    disable_calls_before_train = disable_calls

    expected_old_preds: list[torch.Tensor] = []
    expected_fwd_preds: list[torch.Tensor] = []
    with torch.no_grad():
        for step_idx in range(num_steps):
            xt_step = batch["train_latents"][:, step_idx]
            t_step = batch["train_timesteps"][:, step_idx]
            pos_kwargs = StableDiffusion3FlowRDM.build_transformer_inputs(
                latents=xt_step,
                timesteps=t_step,
                prompt_embeds=batch["prompt_embeds"],
                pooled_prompt_embeds=batch["pooled_prompt_embeds"],
            )
            neg_kwargs = StableDiffusion3FlowRDM.build_transformer_inputs(
                latents=xt_step,
                timesteps=t_step,
                prompt_embeds=batch["negative_prompt_embeds"],
                pooled_prompt_embeds=batch["negative_pooled_prompt_embeds"],
            )
            with engine.use_adapter("old"):
                pos_old = fsdp_wrapper(**pos_kwargs)[0]
                neg_old = fsdp_wrapper(**neg_kwargs)[0]
                expected_old_preds.append(neg_old + guidance_scale * (pos_old - neg_old))
            peft_wrapper.set_adapter("default")
            pos_cur = fsdp_wrapper(**pos_kwargs)[0]
            neg_cur = fsdp_wrapper(**neg_kwargs)[0]
            expected_fwd_preds.append(neg_cur + guidance_scale * (pos_cur - neg_cur))

    actor_cfg = DiffusionActorConfig(
        strategy="fsdp2",
        rollout_n=2,
        diffusion_loss=DiffusionLossConfig(loss_mode="flow_rdm", flowrdm_step_size=1.25),
    )
    output = engine.forward_backward_batch(
        batch,
        loss_function=partial(diffusion_loss, config=actor_cfg),
        forward_only=False,
    )

    assert disable_calls - disable_calls_before_train == 2
    assert observed_prepare_shapes == [((batch_size, 2, 4, 4), (batch_size,))] * num_steps
    assert len(observed_loss_calls) == num_steps

    for step_idx, call in enumerate(observed_loss_calls):
        torch.testing.assert_close(call["old_prediction"], expected_old_preds[step_idx], atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(call["forward_prediction"], expected_fwd_preds[step_idx], atol=1e-6, rtol=1e-6)
        assert not torch.allclose(call["old_prediction"], call["forward_prediction"])
        torch.testing.assert_close(call["flowrdm_guidance"], expected_guidance, atol=1e-6, rtol=1e-6)
        assert call["flowrdm_anchor"] is not None
        assert torch.equal(call["flowrdm_anchor"], expected_anchor)
        expected_sigma_next = batch["train_timesteps_next"][:, step_idx].float() / 1000.0
        torch.testing.assert_close(call["sigma_next"], expected_sigma_next, atol=1e-6, rtol=1e-6)
        expected_t = (batch["train_timesteps"][:, step_idx].float() / 1000.0).view(batch_size, 1, 1, 1)
        torch.testing.assert_close(call["t_expanded"], expected_t, atol=1e-6, rtol=1e-6)

    metrics = output["metrics"]
    assert "flowrdm/loss" in metrics
    assert "flowrdm/active_groups" in metrics
    assert "flowrdm/directed_samples" in metrics
    assert "flowrdm/guidance_rms" in metrics
    assert len(metrics["flowrdm/loss"].values) == num_steps
    assert all(math.isfinite(float(v)) for v in metrics["flowrdm/loss"].values)
    assert metrics["flowrdm/active_groups"] == [1.0]

    assert peft_wrapper.default_head_lora.weight.grad is not None
    assert torch.isfinite(peft_wrapper.default_head_lora.weight.grad).all()
    assert float(peft_wrapper.default_head_lora.weight.grad.abs().sum().item()) > 0.0
    lora_grad_norms = [
        float(block.lora_proj.weight.grad.abs().sum().item())
        for block in base.transformer_blocks
        if block.lora_proj.weight.grad is not None
    ]
    assert len(lora_grad_norms) == len(base.transformer_blocks)
    assert all(math.isfinite(norm) and norm > 0.0 for norm in lora_grad_norms)
    assert peft_wrapper.old_head_lora.weight.grad is None
    for name, param in base.named_parameters():
        if "lora_proj" not in name:
            assert param.grad is None, f"Frozen base parameter {name} unexpectedly received a gradient"

    with pytest.raises(KeyError, match="pooled_prompt_embeds"):
        orig_prepare_model_inputs(
            fsdp_wrapper,
            model_config,
            batch["train_latents"][:, 0],
            batch["train_timesteps"][:, 0],
            batch["prompt_embeds"],
            batch["prompt_embeds_mask"],
            batch["negative_prompt_embeds"],
            batch["negative_prompt_embeds_mask"],
            TensorDict({}, batch_size=[batch_size]),
            0,
        )
    with pytest.raises(ValueError, match="negative prompt embeds"):
        orig_prepare_model_inputs(
            fsdp_wrapper,
            model_config,
            batch["train_latents"][:, 0],
            batch["train_timesteps"][:, 0],
            batch["prompt_embeds"],
            batch["prompt_embeds_mask"],
            None,
            None,
            batch,
            0,
        )
    pos_only_inputs, _ = orig_prepare_model_inputs(
        fsdp_wrapper,
        SimpleNamespace(pipeline=SimpleNamespace(guidance_scale=1.0)),
        batch["train_latents"][:, 0],
        batch["train_timesteps"][:, 0],
        batch["prompt_embeds"],
        batch["prompt_embeds_mask"],
        None,
        None,
        batch,
        0,
    )
    with pytest.raises(ValueError, match="negative model inputs"):
        StableDiffusion3FlowRDM.forward(fsdp_wrapper, model_config, pos_only_inputs, None)
    with pytest.raises(ValueError, match="num_train_timesteps"):
        StableDiffusion3FlowRDM.prepare_loss_inputs(TensorDict({}, batch_size=[batch_size]), 0)

    disable_calls_before_cached = disable_calls
    cached_output = engine.forward_backward_batch(
        batch,
        loss_function=partial(diffusion_loss, config=actor_cfg),
        forward_only=True,
    )
    assert disable_calls == disable_calls_before_cached
    assert "flowrdm/active_groups" not in cached_output["metrics"]


def test_training_adapter_requires_fsdp2() -> None:
    from verl_omni.pipelines.sd3_flow_rdm import StableDiffusion3FlowRDM

    StableDiffusion3FlowRDM.validate_engine_config(SimpleNamespace(strategy="fsdp2"))
    with pytest.raises(ValueError, match="fsdp2"):
        StableDiffusion3FlowRDM.validate_engine_config(SimpleNamespace(strategy="fsdp"))


def test_rollout_forward_runs_engine_warmup_and_rejects_logprob_requests() -> None:
    from vllm_omni.diffusion.request import DUMMY_DIFFUSION_REQUEST_ID, OmniDiffusionRequest
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    from verl_omni.pipelines.schedulers import FlowMatchSDEDiscreteScheduler
    from verl_omni.pipelines.sd3_flow_rdm import StableDiffusion3FlowRDMPipeline

    pipe = object.__new__(StableDiffusion3FlowRDMPipeline)
    nn.Module.__init__(pipe)
    pipe.device = torch.device("cpu")
    pipe.od_config = SimpleNamespace(dtype=torch.float32)
    pipe.vae_scale_factor = 8
    pipe.scheduler = FlowMatchSDEDiscreteScheduler()
    pipe.__dict__["transformer"] = SimpleNamespace(in_channels=16)
    pipe.__dict__["vae"] = SimpleNamespace(
        config=SimpleNamespace(scaling_factor=1.0, shift_factor=0.0),
        dtype=torch.float32,
        decode=lambda latents, return_dict: (torch.zeros(latents.shape[0], 3, 32, 32),),
    )
    pipe.encode_prompt = lambda **_: (torch.zeros(1, 80, 8), torch.zeros(1, 6))
    pipe.predict_noise_maybe_with_cfg = lambda _cfg, _scale, positive, *_: positive["hidden_states"] * 0.1

    def request(**extra_args: Any) -> OmniDiffusionRequest:
        return OmniDiffusionRequest(
            request_id=DUMMY_DIFFUSION_REQUEST_ID,
            prompt={"prompt": "dummy run"},
            sampling_params=OmniDiffusionSamplingParams(
                height=32, width=32, num_inference_steps=2, guidance_scale=0.0, extra_args=extra_args
            ),
        )

    output = pipe.forward(request())
    assert output.trajectory_latents.shape == (1, 3, 16, 4, 4)
    assert output.trajectory_log_probs is None

    with pytest.raises(ValueError, match="log-prob"):
        pipe.forward(request(logprobs=True))


def test_rollout_adapter_captures_full_trajectory_for_ode_and_sde(monkeypatch: pytest.MonkeyPatch) -> None:
    from verl_omni.pipelines.sd3_flow_grpo.vllm_omni_rollout_adapter import StableDiffusion3PipelineWithLogProb
    from verl_omni.pipelines.sd3_flow_rdm import StableDiffusion3FlowRDMPipeline

    captured_calls: list[tuple[Any, ...]] = []

    def fake_parent_diffuse(self: Any, *args: Any) -> tuple[torch.Tensor, torch.Tensor, None, torch.Tensor]:
        captured_calls.append(args)
        latents_arg = args[4]
        timesteps_arg = args[5]
        window_arg = args[9]
        assert window_arg == (0, len(timesteps_arg))
        num_steps = len(timesteps_arg)
        traj = torch.zeros(latents_arg.shape[0], num_steps + 1, *latents_arg.shape[1:])
        ts = timesteps_arg.unsqueeze(0).expand(latents_arg.shape[0], -1)
        return latents_arg, traj, None, ts

    monkeypatch.setattr(StableDiffusion3PipelineWithLogProb, "diffuse", fake_parent_diffuse)
    pipe = object.__new__(StableDiffusion3FlowRDMPipeline)

    batch_size = 2
    prompt_embeds = torch.randn(batch_size, 80, 8)
    pooled_embeds = torch.randn(batch_size, 6)
    neg_embeds = torch.randn(batch_size, 80, 8)
    neg_pooled = torch.randn(batch_size, 6)
    latents = torch.randn(batch_size, 2, 4, 4)
    timesteps = torch.tensor([1000.0, 750.0, 500.0, 250.0])
    generator = torch.Generator().manual_seed(17)

    _, sde_traj, sde_lp, sde_ts = pipe.diffuse(
        prompt_embeds,
        pooled_embeds,
        neg_embeds,
        neg_pooled,
        latents,
        timesteps,
        True,
        4.5,
        0.7,
        (1, 3),
        "sde",
        generator,
        False,
    )
    assert sde_traj.shape == (batch_size, len(timesteps) + 1, 2, 4, 4)
    assert sde_lp is None
    assert sde_ts.shape == (batch_size, len(timesteps))
    sde_args = captured_calls[-1]
    assert sde_args[8] == 0.7
    assert sde_args[9] == (0, len(timesteps))
    assert sde_args[10] == "sde"
    assert sde_args[11] is generator
    assert sde_args[12] is False

    _, ode_traj, ode_lp, ode_ts = pipe.diffuse(
        prompt_embeds,
        pooled_embeds,
        None,
        None,
        latents,
        timesteps,
        False,
        1.0,
        0.0,
        [(0, 2), (1, 3)],
        "cps",
        generator,
        False,
    )
    assert ode_traj.shape == (batch_size, len(timesteps) + 1, 2, 4, 4)
    assert ode_lp is None
    assert ode_ts.shape == (batch_size, len(timesteps))
    ode_args = captured_calls[-1]
    assert ode_args[8] == 0.0
    assert ode_args[9] == (0, len(timesteps))
    assert ode_args[10] == "cps"
    assert ode_args[12] is False

    for bad_noise in (0.0, 0.7):
        with pytest.raises(ValueError, match="log-prob"):
            pipe.diffuse(
                prompt_embeds,
                pooled_embeds,
                None,
                None,
                latents,
                timesteps,
                False,
                1.0,
                bad_noise,
                (0, len(timesteps)),
                "sde",
                generator,
                True,
            )

    with pytest.raises(ValueError, match="noise_level"):
        pipe.diffuse(
            prompt_embeds,
            pooled_embeds,
            None,
            None,
            latents,
            timesteps,
            False,
            1.0,
            -0.1,
            (0, len(timesteps)),
            "sde",
            generator,
            False,
        )
