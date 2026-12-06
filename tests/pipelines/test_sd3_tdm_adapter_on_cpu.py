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
import torch
from tensordict import TensorDict

import verl_omni.pipelines  # noqa: F401  (runs adapter registration)
from verl_omni.pipelines.model_base import DiffusionModelBase, VllmOmniPipelineBase
from verl_omni.pipelines.request_batch import sample_per_sample_sde_windows
from verl_omni.pipelines.sd3_flow_grpo.vllm_omni_rollout_adapter import StableDiffusion3PipelineWithLogProb
from verl_omni.pipelines.sd3_tdm import StableDiffusion3PipelineTDM, StableDiffusion3TDM


def test_training_adapter_is_registered():
    assert DiffusionModelBase.peek_class("StableDiffusion3Pipeline", "tdm") is StableDiffusion3TDM


def test_rollout_adapter_is_registered():
    assert VllmOmniPipelineBase.get_class("StableDiffusion3Pipeline", "tdm") is StableDiffusion3PipelineTDM
    assert issubclass(StableDiffusion3PipelineTDM, StableDiffusion3PipelineWithLogProb)


def test_rollout_always_encodes_teacher_negatives():
    assert StableDiffusion3PipelineTDM.always_encode_negative_prompt is True
    assert StableDiffusion3PipelineTDM.emit_clean_latents is True


def test_rollout_disables_request_batching_for_mixed_negatives():
    assert StableDiffusion3PipelineTDM.supports_request_batch is False


def test_full_window_covers_every_rollout_step():
    windows = sample_per_sample_sde_windows(
        sde_window_size=4,
        sde_window_range=[0, 4],
        num_timesteps=4,
        batch_size=1,
        generator=torch.Generator().manual_seed(0),
        device="cpu",
    )
    assert windows == [(0, 4)]


def test_training_adapter_builds_negatives_without_student_cfg():
    batch = TensorDict(
        {
            "pooled_prompt_embeds": torch.zeros(2, 8),
            "negative_pooled_prompt_embeds": torch.ones(2, 8),
        },
        batch_size=[2],
    )
    latents = torch.zeros(2, 1, 4, 4)
    timesteps = torch.zeros(2, 1)
    positive = torch.zeros(2, 8, 16)
    negative = torch.ones(2, 8, 16)
    model_inputs, negative_inputs = StableDiffusion3TDM.prepare_model_inputs(
        None, None, latents, timesteps, positive, None, negative, None, batch, 0
    )
    assert model_inputs["hidden_states"].shape == (2, 4, 4)
    assert negative_inputs is not None
    assert torch.equal(negative_inputs["encoder_hidden_states"], negative)
    assert torch.equal(negative_inputs["pooled_projections"], batch["negative_pooled_prompt_embeds"])


def test_training_adapter_returns_none_negatives_when_absent():
    batch = TensorDict({"pooled_prompt_embeds": torch.zeros(2, 8)}, batch_size=[2])
    model_inputs, negative_inputs = StableDiffusion3TDM.prepare_model_inputs(
        None, None, torch.zeros(2, 1, 4, 4), torch.zeros(2, 1), torch.zeros(2, 8, 16), None, None, None, batch, 0
    )
    assert model_inputs["hidden_states"].shape == (2, 4, 4)
    assert negative_inputs is None
