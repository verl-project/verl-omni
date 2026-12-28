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

from tensordict import TensorDict
from verl.utils.tensor import tensordict_utils as tu

PPO_LOSS_STEP_FIELDS = (
    "reuse_proximal_anchor",
    "old_log_probs",
    "advantages",
    "ref_log_prob",
    "ref_prev_sample_mean",
    "teacher_prev_sample_mean",
    "old_prev_sample_mean",
    "rollout_is_weights",
)


def prepare_ppo_loss_data(micro_batch: TensorDict, step: int) -> TensorDict:
    """Slice (batch, steps, ...) loss inputs and keep the (batch,) trajectory mask intact."""
    tensors = {key: value[:, step] for key in PPO_LOSS_STEP_FIELDS if (value := micro_batch.get(key, None)) is not None}
    if "valid_trajectory" in micro_batch:
        tensors["valid_trajectory"] = micro_batch["valid_trajectory"]
    return tu.get_tensordict(
        tensors,
        non_tensor_dict={
            key: tu.get_non_tensor_data(micro_batch, key, default=None)
            for key in ("gradient_accumulation_steps", "sp_size")
        },
    )
