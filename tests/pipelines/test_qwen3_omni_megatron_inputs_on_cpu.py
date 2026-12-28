# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Exercise the explicit Omni packed THD model call against pinned verl on CPU."""

from types import SimpleNamespace

import pytest
import torch
from verl.utils.tensor.model import extract_multi_modal_inputs

pytest.importorskip("verl.workers.engine.megatron.models.util", reason="Megatron-Core is optional in CPU CI")

from verl.workers.engine.megatron.models.util import (
    build_vlm_attn_mask_thd,
    postprocess_thd_engine,
    preprocess_thd_engine,
)

from verl_omni.pipelines.qwen3_omni.megatron_inputs import qwen3_omni_forward_model_engine


class RecordingModel(torch.nn.Module):
    pre_process = True
    post_process = False
    config = SimpleNamespace(fp8=None)

    def forward(self, **kwargs):
        self.seen = kwargs
        return kwargs.get("input_features", kwargs["input_ids"].float()).sum()


class RepackingModel(torch.nn.Module):
    """Dense ``[batch, seq]`` inputs in, packed ``[1, total, 1]`` logits out like a VLM that repacks itself."""

    pre_process = True
    post_process = True
    config = SimpleNamespace(fp8=None)

    def __init__(self, audio=False):
        super().__init__()
        self.audio = audio
        self.weight = torch.nn.Parameter(torch.tensor(0.25))

    def forward(self, **kwargs):
        self.seen = kwargs
        logits = kwargs["input_ids"].float().unsqueeze(-1)
        if self.audio:
            logits = logits + kwargs["input_features"].mean(dim=(1, 2)).view(-1, 1, 1)
        return logits[kwargs["attention_mask"]].unsqueeze(0) * self.weight


@pytest.fixture(autouse=True)
def single_rank_mcore(monkeypatch):
    mcore_util = pytest.importorskip("verl.workers.engine.megatron.models.util")
    monkeypatch.setattr(mcore_util.mpu, "get_context_parallel_world_size", lambda: 1)
    monkeypatch.setattr(mcore_util.mpu, "get_context_parallel_rank", lambda: 0)
    monkeypatch.setattr(mcore_util.mpu, "get_context_parallel_group", lambda: None)
    monkeypatch.setattr(mcore_util.mpu, "get_tensor_model_parallel_world_size", lambda: 1)


def _nested_ids(*rows):
    return torch.nested.nested_tensor([torch.tensor(row) for row in rows], layout=torch.jagged)


def _assert_packed_layout(model, cu_seqlens_q_padded):
    packed_seq_params = model.seen["packed_seq_params"]
    assert packed_seq_params is not None and packed_seq_params.qkv_format == "thd"
    assert packed_seq_params.cu_seqlens_q_padded.tolist() == cu_seqlens_q_padded


def test_audio_reaches_model_and_autograd_while_vision_is_preserved():
    model = RecordingModel()
    features = torch.randn(1, 128, 5, requires_grad=True)
    mask = torch.ones(1, 5, dtype=torch.long)
    lengths = mask.sum(-1)
    image = torch.randn(1, 3)
    inputs = {"input_features": features, "feature_attention_mask": mask, "audio_feature_lengths": lengths}
    inputs["pixel_values"] = image
    output = qwen3_omni_forward_model_engine(model, _nested_ids([1, 2, 3, 4]), inputs, pad_token_id=0)
    output.backward()
    assert model.seen["input_features"] is features
    assert model.seen["feature_attention_mask"] is mask
    assert model.seen["audio_feature_lengths"] is lengths
    assert model.seen["pixel_values"] is image
    assert model.seen["position_ids"] is None
    _assert_packed_layout(model, [0, 4])
    assert torch.equal(features.grad, torch.ones_like(features))
    assert not model._forward_pre_hooks


def test_video_sampling_clock_reaches_thinker_for_mrope():
    model = RecordingModel()
    video = torch.randn(4, 3)
    grid = torch.tensor([[2, 2, 2]])
    seconds_per_grid = torch.tensor([3.75])
    qwen3_omni_forward_model_engine(
        model,
        _nested_ids([1, 2, 3, 4]),
        {
            "pixel_values_videos": video,
            "video_grid_thw": grid,
            "video_second_per_grid": seconds_per_grid,
        },
        pad_token_id=0,
    )
    assert model.seen["pixel_values_videos"] is video
    assert model.seen["video_grid_thw"] is grid
    assert model.seen["video_second_per_grid"] is seconds_per_grid
    assert model.seen["position_ids"] is None
    _assert_packed_layout(model, [0, 4])


def test_video_without_sampling_clock_fails_before_model_forward():
    model = RecordingModel()
    with pytest.raises(ValueError, match="video_second_per_grid"):
        qwen3_omni_forward_model_engine(
            model, _nested_ids([1, 2, 3]), {"video_grid_thw": torch.tensor([[2, 2, 2]])}, pad_token_id=0
        )
    assert not hasattr(model, "seen")


def test_dense_inputs_follow_packed_layout_with_tensor_parallel_alignment(monkeypatch):
    mcore_util = pytest.importorskip("verl.workers.engine.megatron.models.util")
    monkeypatch.setattr(mcore_util.mpu, "get_tensor_model_parallel_world_size", lambda: 2)
    model = RecordingModel()
    ids = _nested_ids([1, 2, 3], [4, 5])
    qwen3_omni_forward_model_engine(model, ids, {}, pad_token_id=7)
    packed_seq_params = model.seen["packed_seq_params"]
    assert packed_seq_params.cu_seqlens_q_padded.tolist() == [0, 4, 6]
    assert model.seen["input_ids"].tolist() == [[1, 2, 3, 7], [4, 5, 7, 7]]
    assert model.seen["attention_mask"].tolist() == [
        [True, True, True, True],
        [True, True, False, False],
    ]
    expected_ids, expected_mask = build_vlm_attn_mask_thd(ids, 7, packed_seq_params=packed_seq_params)
    assert torch.equal(model.seen["input_ids"], expected_ids)
    assert torch.equal(model.seen["attention_mask"], expected_mask)


def test_direct_forward_matches_pinned_thd_text_and_gradients():
    model_forward = pytest.importorskip("verl.workers.engine.megatron.models.model_forward")

    ids = _nested_ids([1, 2, 3], [4, 5])
    model = RepackingModel()
    reference = RepackingModel()

    def process(logits, label, temperature):
        return {"log_probs": logits.squeeze(-1) * temperature + label.float()}

    args = {"label": ids.clone(), "temperature": ids.clone() * 0 + 1.5, "loss_mask": ids.clone()}
    output = qwen3_omni_forward_model_engine(
        model, ids, {}, logits_processor=process, logits_processor_args=args, pad_token_id=0
    )
    expected = model_forward.gptmodel_forward_model_engine(
        reference,
        ids,
        {},
        logits_processor=process,
        logits_processor_args=dict(args),
        vision_model=True,
        pad_token_id=0,
        data_format="thd",
    )
    torch.testing.assert_close(output["log_probs"].values(), expected["log_probs"].values())
    output["log_probs"].values().sum().backward()
    expected["log_probs"].values().sum().backward()
    torch.testing.assert_close(model.weight.grad, reference.weight.grad)
    assert model.seen["position_ids"] is reference.seen["position_ids"] is None
    assert sorted(model.seen) == sorted(reference.seen)
    torch.testing.assert_close(
        model.seen["packed_seq_params"].cu_seqlens_q_padded, reference.seen["packed_seq_params"].cu_seqlens_q_padded
    )
    assert not model._forward_pre_hooks


def test_audio_logits_path_matches_explicit_thd_call_and_gradients():
    ids = _nested_ids([1, 2, 3], [4, 5])
    features = torch.randn(2, 128, 5, requires_grad=True)
    reference_features = features.detach().clone().requires_grad_()
    mask = torch.ones(2, 5, dtype=torch.long)
    model = RepackingModel(audio=True)
    reference = RepackingModel(audio=True)

    def process(logits, label, temperature):
        return {"log_probs": logits.squeeze(-1) * temperature + label.float()}

    args = {"label": ids.clone(), "temperature": ids.clone() * 0 + 1.5, "loss_mask": ids.clone()}
    inputs = {"input_features": features, "feature_attention_mask": mask, "audio_feature_lengths": mask.sum(-1)}
    output = qwen3_omni_forward_model_engine(
        model, ids, inputs, logits_processor=process, logits_processor_args=args, pad_token_id=0
    )

    # This is the pinned verl THD preprocessing/logits/postprocessing flow for dense VLM inputs,
    # with only the Omni audio tensors and model-built M-RoPE supplied directly.
    packed_seq_params = preprocess_thd_engine(ids, pre_process=False)[1]
    padded_ids, attention_mask = build_vlm_attn_mask_thd(ids, 0, packed_seq_params=packed_seq_params)
    logits = reference(
        input_ids=padded_ids,
        attention_mask=attention_mask,
        position_ids=None,
        packed_seq_params=packed_seq_params,
        input_features=reference_features,
        feature_attention_mask=mask,
        audio_feature_lengths=mask.sum(-1),
    )
    label = preprocess_thd_engine(args["label"], need_roll=True)[0]
    temperature = preprocess_thd_engine(args["temperature"])[0]
    expected = postprocess_thd_engine(process(logits, label, temperature)["log_probs"], packed_seq_params, ids, 2)
    torch.testing.assert_close(output["log_probs"].values(), expected.values())
    output["log_probs"].values().sum().backward()
    expected.values().sum().backward()
    torch.testing.assert_close(model.weight.grad, reference.weight.grad)
    torch.testing.assert_close(features.grad, reference_features.grad)
    assert model.seen["position_ids"] is None


def test_variable_audio_frames_are_padded_before_forward():
    rows = [
        {"input_features": torch.ones(1, 128, n), "feature_attention_mask": torch.ones(1, n, dtype=torch.long)}
        for n in (3, 5)
    ]
    model = RecordingModel()
    qwen3_omni_forward_model_engine(
        model, _nested_ids([1, 2, 3, 4], [5, 6]), extract_multi_modal_inputs(rows), pad_token_id=0
    )
    assert model.seen["input_features"].shape == (2, 128, 5)
    assert model.seen["feature_attention_mask"].sum(-1).tolist() == [3, 5]
    assert not model.seen["input_features"][0, :, 3:].any()
    _assert_packed_layout(model, [0, 4, 6])


def test_text_only_uses_model_mrope_and_does_not_modify_later_calls():
    model = RecordingModel()
    ids = torch.ones(1, 4, dtype=torch.long)
    positions = torch.arange(4)
    qwen3_omni_forward_model_engine(model, _nested_ids([1, 2, 3, 4]), {}, pad_token_id=0)
    assert model.seen["position_ids"] is None
    assert "input_features" not in model.seen
    model(input_ids=ids, position_ids=positions)
    assert model.seen["position_ids"] is positions
