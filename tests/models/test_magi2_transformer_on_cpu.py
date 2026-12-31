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

import pytest
import torch
from peft import LoraConfig, inject_adapter_in_model
from torch import nn

from verl_omni.model_merger.fsdp_model_merger import _lora_task_type_from_actor_config
from verl_omni.models.magi2.attention import attention_with_sinks
from verl_omni.models.magi2.config import Magi2Architecture, Magi2Experts, magi2_lora_targets
from verl_omni.models.magi2.projections import project_by_modality
from verl_omni.models.magi2.transformer import Magi2ForTraining
from verl_omni.workers.engine.lora_adapter_mixin import apply_lora_dtype, set_lora_input_casting


def _small_architecture() -> Magi2Architecture:
    return Magi2Architecture(
        layers=3,
        hidden=64,
        head_dim=32,
        query_heads=4,
        kv_heads=2,
        streams=2,
        video_channels=4,
        audio_channels=8,
        text_channels=12,
        dense_intermediate=64,
        modality_layers=(0, 2),
        expert_layers=(1,),
        experts=Magi2Experts(
            heads=2, count=4, top_k=2, width=64, intermediate=32, shared_intermediate=32, modality_intermediate=32
        ),
    )


def _sample(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    rng = torch.Generator(device=device).manual_seed(241)
    x = torch.randn(8, 8, generator=rng, device=device)
    text = torch.randn(2, 12, generator=rng, device=device)
    modality = torch.tensor([2, 0, 0, 1, 2, 1, 0, 0], device=device)
    coords = torch.zeros(8, 10, device=device)
    coords[:, 4:] = 1
    coords[:, 0] = torch.arange(8, device=device) / 8
    time = torch.randn(8, 8, generator=rng, device=device)
    return x, text, coords, modality, time, 7


def test_flagship_checkpoint_layout_on_meta() -> None:
    with torch.device("meta"):
        model = Magi2ForTraining(Magi2Architecture())
    state = model.state_dict()
    assert _lora_task_type_from_actor_config(model.config.to_diff_dict()) is None
    assert len(state) == 856
    assert sum(x.nbytes for x in state.values()) == 965_086_119_424
    assert state["block.layers.2.mlp.moe_mlp.W_gate_up"].shape == (4096, 4096, 512)
    assert state["block.layers.2.mlp.moe_mlp.W_down"].dtype == torch.bfloat16
    assert state["block.layers.2.mlp.moe_mlp.router.expert_bias"].dtype == torch.float32
    targets = magi2_lora_targets()
    assert len(targets) == len(set(targets)) == 88
    assert all(state[f"{name}.weight"].ndim == 2 for name in targets)


def test_reset_rope_after_meta_materialization() -> None:
    cfg = _small_architecture()
    with torch.device("meta"):
        model = Magi2ForTraining(cfg)
    model.to_empty(device="cpu")
    bands = model.pre_adapter.rope.bands
    bands.fill_(torch.nan)
    model.reset_buffers()
    torch.testing.assert_close(bands, Magi2ForTraining(cfg).pre_adapter.rope.bands, rtol=0, atol=0)
    assert "pre_adapter.rope.bands" not in model.state_dict()


def test_packed_metadata_must_fit_the_hidden_states() -> None:
    model = Magi2ForTraining(_small_architecture())
    x, text, coords, modality, time, valid = _sample(torch.device("cpu"))
    with pytest.raises(ValueError, match="valid rows"):
        model(x, text, coords[: valid - 1], modality[: valid - 1], time, valid)
    width = model.pre_adapter.video_embedder.out_features
    with pytest.raises(ValueError, match="time_features"):
        model(x, text, coords, modality, time.new_zeros(valid, width + model.streams), valid)


def _dense_sink_oracle(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, sinks: torch.Tensor) -> torch.Tensor:
    ratio = q.size(1) // k.size(1)
    k = k.repeat_interleave(ratio, dim=1)
    v = v.repeat_interleave(ratio, dim=1)
    logits = torch.einsum("qhd,khd->hqk", q.float(), k.float()) / q.size(-1) ** 0.5
    logits = torch.cat((logits, sinks.view(-1, 1, 1).expand(-1, q.size(0), 1)), dim=-1)
    return torch.einsum("hqk,khd->qhd", logits.softmax(dim=-1)[..., :-1], v.float()).to(q.dtype)


def _check_sink_attention(device: torch.device) -> None:
    torch.manual_seed(1238)
    inputs = tuple(torch.randn(129, h, 128, device=device, dtype=torch.bfloat16, requires_grad=True) for h in (8, 1, 1))
    sinks = torch.linspace(-0.4, 6, steps=8, device=device)
    output = attention_with_sinks(*inputs, sinks)
    reference = _dense_sink_oracle(*inputs, sinks)
    atol = 0.012 if device.type != "cpu" else 0.004
    torch.testing.assert_close(output.float(), reference.float(), rtol=0.025, atol=atol)
    grad = torch.randn(*output.shape, 2, dtype=output.dtype, device=device)[..., 0]
    out_grads = torch.autograd.grad(output, inputs, grad)
    ref_grads = torch.autograd.grad(reference, inputs, grad)
    for got, expected in zip(out_grads, ref_grads, strict=True):
        torch.testing.assert_close(got.float(), expected.float(), rtol=0.035, atol=2 * atol)


def test_sink_attention_includes_the_sink_in_backward() -> None:
    _check_sink_attention(torch.device("cpu"))


@pytest.mark.parametrize("lengths", [(3, 2, 2), (3, 3, 2)])
def test_sink_attention_rejects_mismatched_token_counts(lengths: tuple[int, int, int]) -> None:
    q, k, v = (torch.zeros(n, 1, 32) for n in lengths)
    with pytest.raises(ValueError, match="same token count"):
        attention_with_sinks(q, k, v, torch.zeros(1))


def test_cpu_attention_rounds_before_scaling_by_the_sink() -> None:
    rng = torch.Generator().manual_seed(1238)
    q, k, v = (torch.randn(33, h, 128, generator=rng, dtype=torch.bfloat16) for h in (16, 2, 2))
    sinks = torch.linspace(-0.4, 6, steps=16)
    output = attention_with_sinks(q, k, v, sinks)

    # Query head 11 shares the second KV head with the other seven heads in its group.
    scores = (q[:, 11].float() @ k[:, 1].float().T) * 128**-0.5
    attended = (scores.softmax(dim=-1) @ v[:, 1].float()).bfloat16()
    scale = (scores.logsumexp(dim=-1) - sinks[11]).sigmoid()
    assert torch.equal(output[:, 11], (attended.float() * scale[:, None]).bfloat16())


def _lora_projection(groups: int, dtype: torch.dtype) -> nn.Module:
    module = nn.ModuleDict({"proj": nn.Linear(4, 6 * groups, bias=False, dtype=torch.bfloat16)})
    inject_adapter_in_model(LoraConfig(r=2, lora_alpha=4, target_modules=["proj"]), module)
    apply_lora_dtype(module, dtype)
    set_lora_input_casting(module, enabled=True)
    with torch.no_grad():
        module["proj"].lora_B["default"].weight.normal_(std=0.2)
    return module["proj"]


@pytest.mark.parametrize("groups", [1, 3])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_lora_projection_matches_merged_weights_and_factor_gradients(groups: int, dtype: torch.dtype) -> None:
    torch.manual_seed(1238)
    projection = _lora_projection(groups, dtype)
    base = projection.get_base_layer().weight
    saved = base.detach().clone()
    a = projection.lora_A["default"].weight
    b = projection.lora_B["default"].weight
    counts = (4097, 0, 3)
    rows = torch.randn(sum(counts), 4, dtype=torch.bfloat16, requires_grad=True)
    projected = project_by_modality(projection, rows, counts, groups)

    def select(full: torch.Tensor) -> torch.Tensor:
        if groups == 1:
            return full
        return torch.cat([r.chunk(groups, dim=-1)[i] for i, r in enumerate(full.split(counts))])

    merged = base.float() + 2 * (b.float() @ a.float())
    reference = select(rows @ merged.bfloat16().T)
    grad = torch.randn_like(projected)
    dx, da, db = torch.autograd.grad(projected, (rows, a, b), grad)
    torch.testing.assert_close(projected, reference, rtol=0, atol=0)
    dx_ref = torch.autograd.grad(reference, rows, grad)[0]
    torch.testing.assert_close(dx, dx_ref)
    da_ref, db_ref = torch.autograd.grad(select(rows.float() @ merged.T), (a, b), grad.float())
    torch.testing.assert_close(da, da_ref, atol=1e-4, rtol=1e-5)
    torch.testing.assert_close(db, db_ref, atol=1e-4, rtol=1e-5)
    torch.testing.assert_close(base, saved, rtol=0, atol=0)


def test_frozen_lora_saves_only_weights_for_present_modalities() -> None:
    projection = _lora_projection(3, torch.float32).requires_grad_(False)
    rows = torch.randn(5, 4, dtype=torch.bfloat16, requires_grad=True)
    base = projection.get_base_layer().weight
    saved = []

    def pack(tensor: torch.Tensor) -> torch.Tensor:
        if tensor.untyped_storage().data_ptr() != base.untyped_storage().data_ptr():
            saved.append(tensor.shape)
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        output = project_by_modality(projection, rows, (3, 0, 2), 3)
    assert saved == [(6, 4), (6, 4)]
    a = projection.lora_A["default"].weight
    b = projection.lora_B["default"].weight
    video, _, text = (base.float() + 2 * (b @ a)).bfloat16().chunk(3)
    expected = torch.cat((rows[:3] @ video.T, rows[3:] @ text.T))
    torch.testing.assert_close(torch.autograd.grad(output.sum(), rows)[0], torch.autograd.grad(expected.sum(), rows)[0])


def test_merged_lora_rejects_trainable_base() -> None:
    projection = _lora_projection(1, torch.float32)
    projection.get_base_layer().weight.requires_grad_(True)
    output = project_by_modality(projection, torch.ones(3, 4, dtype=torch.bfloat16), (3, 0, 0), 1)
    with pytest.raises(NotImplementedError, match="frozen"):
        output.sum().backward()


def test_routed_experts_match_dense_reference_across_token_chunks() -> None:
    torch.manual_seed(1238)
    cfg = _small_architecture()
    moe = Magi2ForTraining(cfg).block.layers[1].mlp.moe_mlp.requires_grad_(False)
    for param in moe.parameters():
        param.normal_(std=0.045)
    experts = cfg.experts
    bank = (experts.heads, experts.count)
    moe.router.expert_bias.view(bank)[:, -1] = -1
    x = torch.randn(4097, experts.width, dtype=torch.bfloat16, requires_grad=True)
    actual = moe(x)

    tokens = x.unflatten(-1, (experts.heads, -1))
    scores = torch.einsum("thd,hed->hte", tokens.float(), moe.router.weight.unflatten(0, bank)).sigmoid()
    ids = (scores + moe.router.expert_bias.view(bank)[:, None]).topk(experts.top_k).indices
    selected = scores.gather(-1, ids)
    weights = torch.zeros_like(scores).scatter(-1, ids, selected / selected.sum(-1, keepdim=True) * experts.scale)
    gate_up = torch.einsum("thd,hefd->htef", tokens, moe.W_gate_up.unflatten(0, bank))
    gate, up = gate_up.float().chunk(2, dim=-1)
    gate = gate.clamp(max=7)
    hidden = gate * (1.702 * gate).sigmoid() * (up.clamp(-7, 7) + 1)
    values = torch.einsum("htef,hedf->hted", hidden.bfloat16(), moe.W_down.unflatten(0, bank))
    expected = (values.float() * weights.unsqueeze(-1)).sum(2).transpose(0, 1).reshape_as(x).bfloat16()
    torch.testing.assert_close(actual, expected)
    grad = torch.randn_like(x)
    dx = torch.autograd.grad(actual, x, grad)[0]
    reference = torch.autograd.grad(expected, x, grad)[0]
    torch.testing.assert_close(dx, reference, rtol=0.02, atol=0.002)


def _check_trainable_velocity(device: torch.device) -> None:
    torch.manual_seed(1238)
    model = Magi2ForTraining(_small_architecture()).to(device)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "norm" not in name:
                p.normal_(std=0.045)
    args = _sample(device)
    with torch.no_grad():
        original = model(*args)
    targets = ["attention.linear_qkv", "attention.linear_proj"]
    model.add_adapter(LoraConfig(r=3, lora_alpha=6, target_modules=targets), adapter_name="default")
    model.set_adapter("default")
    apply_lora_dtype(model, torch.float32)
    set_lora_input_casting(model, enabled=True)
    model.enable_gradient_checkpointing()
    params = {name: p for name, p in model.named_parameters() if p.requires_grad}
    assert len(params) == 12 and all(".lora_" in name for name in params)
    optimizer = torch.optim.AdamW(params.values(), lr=1e-2)
    for step in range(2):
        optimizer.zero_grad(set_to_none=True)
        prediction = model(*args)
        assert prediction.shape == (8, 8)
        assert prediction[[0, 4, 7]].count_nonzero().item() == 0
        assert prediction[[1, 2, 6], 4:].count_nonzero().item() == 0
        if step == 0:
            torch.testing.assert_close(prediction, original, rtol=0, atol=0)
        loss = prediction[[1, 2, 3, 5, 6]].square().mean()
        loss.backward()
        for param in params.values():
            assert param.grad is not None and param.grad.isfinite().all()
        if step == 1:
            assert params["block.layers.0.attention.linear_qkv.lora_A.default.weight"].grad.abs().sum().item() > 0
        assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
        optimizer.step()


def test_dit_backpropagates_through_frozen_experts_with_checkpointing() -> None:
    _check_trainable_velocity(torch.device("cpu"))
