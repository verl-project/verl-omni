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
"""CPU tests for the duplex interfaces the omni adapter base classes declare."""

import pytest

from verl_omni.pipelines.model_base import OmniModelBase, OmniRolloutPipelineBase


def test_rollout_adapter_declares_no_duplex_support_by_default():
    assert OmniRolloutPipelineBase.duplex_rollout_supported is False
    assert OmniRolloutPipelineBase.duplex_sample_rate_hz is None
    assert OmniRolloutPipelineBase.duplex_unit_samples is None
    assert OmniRolloutPipelineBase.duplex_audio_embeddings_per_second is None


@pytest.mark.parametrize("pipeline_mode", ["thinker_only", "duplex"])
def test_rollout_adapter_default_hooks_return_nothing(pipeline_mode):
    assert OmniRolloutPipelineBase.deploy_config_overrides(pipeline_mode) == {}
    assert OmniRolloutPipelineBase.duplex_session_config("/models/fixture") == {}
    # Instructions ride the same call, so an adapter that forwards them to the session can.
    assert OmniRolloutPipelineBase.duplex_session_config(None, instructions="Be terse.") == {}


def test_rollout_adapter_refuses_the_duplex_replay_and_geometry_by_default():
    with pytest.raises(NotImplementedError, match="does not support duplex rollout"):
        OmniRolloutPipelineBase.build_duplex_replay(
            None, processor=None, instructions="", model_path=None, pg_tokens="control"
        )
    with pytest.raises(NotImplementedError, match="does not declare a duplex audio geometry"):
        OmniRolloutPipelineBase.duplex_audio_tokens_for_samples(16000)


def test_adapt_model_outputs_is_the_identity_by_default():
    model_output = {"log_probs": object()}
    assert OmniModelBase.adapt_model_outputs(model_output, object(), {}, object(), None) is model_output
