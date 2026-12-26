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
"""Shared input and train-mode contracts of both diffusion backends."""

from unittest.mock import MagicMock, call

import pytest
import torch
from tensordict import NonTensorStack, TensorDict

from verl_omni.workers.utils.padding import embeds_padding_2_no_padding


@pytest.fixture(params=["fsdp", "veomni"])
def engine(request, monkeypatch):
    if request.param == "fsdp":
        from verl_omni.workers.engine.fsdp import diffusers_impl as impl

        engine_cls = impl.PPODiffusersFSDPEngine
    else:
        pytest.importorskip("veomni")
        from verl_omni.workers.engine.veomni import diffusion_impl as impl

        engine_cls = impl.VeOmniDiffusionEngine

    engine = object.__new__(engine_cls)
    engine.module = torch.nn.Linear(2, 2)
    engine.model_config = object()
    engine.use_ulysses_sp = False
    engine._adapter = MagicMock()
    monkeypatch.setattr(impl.DiffusionModelBase, "get_class", lambda _: engine._adapter)
    monkeypatch.setattr(impl, "prepare_model_inputs", lambda **kwargs: kwargs)
    return engine


def _batch():
    return TensorDict({"all_latents": torch.zeros(2, 2, 4), "all_timesteps": torch.ones(2, 1)}, batch_size=[2])


@pytest.mark.parametrize("key", ["prompt_embeds", "negative_prompt_embeds"])
@pytest.mark.parametrize("lengths,sp_size", [([3, 3], 1), ([1, 3], 1), ([3, 3], 4), ([1, 3], 4)])
def test_prompt_without_mask_after_preprocessing(engine, key, lengths, sp_size):
    engine.use_ulysses_sp = sp_size > 1
    engine.ulysses_sequence_parallel_size = sp_size
    batch = _batch()
    embeds = torch.arange(24).reshape(2, 3, 4).float()
    batch[key] = embeds
    mask_key = f"{key}_mask"
    if lengths[0] != lengths[1]:
        batch[mask_key] = torch.arange(3) < torch.tensor(lengths)[:, None]
    embeds_padding_2_no_padding(batch)
    assert batch[key].is_nested
    if lengths[0] != lengths[1]:
        del batch[mask_key]  # Ragged input with only the nested lengths available.

    inputs = engine.prepare_model_inputs(batch, step=0)

    if lengths == [3, 3] and sp_size == 1:
        assert inputs[mask_key] is None
        torch.testing.assert_close(inputs[key], embeds)
    else:
        width = max(3, sp_size)
        valid = torch.arange(width) < torch.tensor(lengths)[:, None]
        torch.testing.assert_close(inputs[mask_key], valid)
        expected = torch.nn.functional.pad(embeds, (0, 0, 0, width - 3))
        torch.testing.assert_close(inputs[key], expected.masked_fill(~valid[..., None], 0))


def test_preprocessing_keeps_packed_prompts_and_condition_lists(engine):
    batch = _batch()
    rows = [torch.ones(2, 3), torch.zeros(1, 3)]
    batch["prompt_embeds"] = NonTensorStack(*rows)
    batch["condition_video_rows"] = NonTensorStack(*rows)

    inputs = engine.prepare_model_inputs(embeds_padding_2_no_padding(batch), step=0)

    assert inputs["prompt_embeds_mask"] is None
    for i, row in enumerate(rows):
        assert inputs["prompt_embeds"][i] is row
        assert inputs["micro_batch"]["condition_video_rows"][i] is row


@pytest.mark.parametrize("nested_key", ["prompt_embeds", "prompt_embeds_mask"])
def test_mixed_dense_and_nested_prompt_pair_is_rejected(engine, nested_key):
    batch = _batch()
    batch["prompt_embeds"] = torch.ones(2, 3, 4)
    batch["prompt_embeds_mask"] = torch.ones(2, 3, dtype=torch.bool)
    batch[nested_key] = torch.nested.as_nested_tensor(list(batch[nested_key]), layout=torch.jagged)

    with pytest.raises(ValueError, match="prompt_embeds_mask"):
        engine.prepare_model_inputs(batch, step=0)


@pytest.mark.parametrize("key", ["prompt_embeds", "negative_prompt_embeds", "condition_video_rows"])
def test_mismatched_nested_lengths_fail_even_if_mask_matches_counts(engine, key):
    batch = _batch()
    batch[key] = torch.nested.nested_tensor([torch.ones(n, 3) for n in (1, 2)], layout=torch.jagged)
    batch[f"{key}_mask"] = torch.nested.nested_tensor(
        [torch.ones(n, dtype=torch.bool) for n in (2, 1)], layout=torch.jagged
    )
    if key == "condition_video_rows":
        batch["condition_video_row_count"] = torch.tensor([2, 1])

    with pytest.raises(ValueError, match="lengths"):
        engine.prepare_model_inputs(batch, step=0)
    assert batch[key].is_nested


def test_invalid_condition_count_leaves_all_modalities_nested(engine):
    batch = _batch()
    for modality in ("video", "audio"):
        key = f"condition_{modality}_rows"
        batch[key] = torch.nested.nested_tensor([torch.ones(n, 3) for n in (1, 2)], layout=torch.jagged)
        batch[f"{key}_mask"] = torch.nested.nested_tensor(
            [torch.ones(n, dtype=torch.bool) for n in (1, 2)], layout=torch.jagged
        )
    batch["condition_video_row_count"] = torch.tensor([1, 2], dtype=torch.int32)
    batch["condition_audio_row_count"] = torch.tensor([1, 1])

    with pytest.raises(ValueError, match="condition_audio_row_count"):
        engine.prepare_model_inputs(batch, step=0)

    for key in ("condition_video_rows", "condition_audio_rows"):
        assert batch[key].is_nested
        assert batch[f"{key}_mask"].is_nested


@pytest.mark.parametrize("failure", ["load", "module", "adapter", "adapter_and_offload"])
def test_train_entry_failure_restores_offload_and_preserves_exception(engine, monkeypatch, failure):
    monkeypatch.setattr("verl.workers.engine.base.get_device_name", lambda: "mock_device")
    engine._is_offload_param = engine._is_offload_optimizer = True
    engine.to = MagicMock()
    if failure == "adapter_and_offload":
        engine.to.side_effect = [None, RuntimeError("offload failed")]
    error = RuntimeError("training setup failed")
    if failure == "load":
        engine.to.side_effect = [error, None]
    elif failure == "module":
        engine.module.train = MagicMock(side_effect=error)
    else:
        engine._adapter.configure_train_mode.side_effect = error

    with pytest.raises(RuntimeError) as raised, engine.train_mode(zero_grad_on_exit=False):
        pytest.fail("failed setup must not enter the training body")

    assert raised.value is error
    if failure == "adapter_and_offload":
        assert any("offload failed" in note for note in error.__notes__)
    assert engine.mode is None
    assert engine.to.call_args_list == [
        call(device="mock_device", model=True, optimizer=True, grad=True),
        call(device="cpu", model=True, optimizer=True, grad=True),
    ]


@pytest.mark.parametrize("first_failure", ["training", "zero_grad", "offload"])
def test_train_exit_preserves_first_error_and_resets_mode(engine, monkeypatch, first_failure):
    monkeypatch.setattr("verl.workers.engine.base.get_device_name", lambda: "mock_device")
    engine._is_offload_param = engine._is_offload_optimizer = True
    training_error = RuntimeError("training failed")
    grad_error = RuntimeError("zero_grad failed")
    offload_error = RuntimeError("offload failed")
    engine.to = MagicMock(side_effect=[None, offload_error])
    engine.optimizer_zero_grad = MagicMock(side_effect=grad_error if first_failure != "offload" else None)

    with pytest.raises(RuntimeError) as raised, engine.train_mode(zero_grad_on_exit=first_failure != "training"):
        if first_failure == "training":
            raise training_error

    assert engine.mode is None
    engine.optimizer_zero_grad.assert_called_once_with()
    engine.to.assert_called_with(device="cpu", model=True, optimizer=True, grad=True)
    if first_failure == "offload":
        assert raised.value is offload_error
    else:
        assert raised.value is (training_error if first_failure == "training" else grad_error)
        assert any("offload failed" in note for note in raised.value.__notes__)
        if first_failure == "training":
            assert any("zero_grad failed" in note for note in raised.value.__notes__)
