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
"""Bagel Co-RL multi-reward manager registered from the BAGEL pipeline."""

from __future__ import annotations

import torch
from verl import DataProto
from verl.experimental.reward_loop.reward_manager.registry import register

from verl_omni.reward_loop.reward_manager.media import reward_extra_info
from verl_omni.reward_loop.reward_manager.multi import MultiRewardManager
from verl_omni.reward_loop.reward_manager.visual import validate_visual_response


def _decode_unpadded_response(data_item: DataProto, tokenizer) -> str:
    """Decode response token IDs with padding tokens masked out."""
    response = data_item.batch["responses"].reshape(-1)
    if "response_mask" in data_item.batch.keys():
        mask = data_item.batch["response_mask"].reshape(-1).bool()
        valid_ids = response[mask]
    elif "attention_mask" in data_item.batch.keys() and "prompts" in data_item.batch.keys():
        prompt_len = int(data_item.batch["prompts"].reshape(-1).numel())
        resp_attn = data_item.batch["attention_mask"].reshape(-1)[prompt_len : prompt_len + response.numel()].bool()
        valid_ids = response[resp_attn]
    else:
        pad_id = getattr(tokenizer, "pad_token_id", None)
        valid_ids = response[response != pad_id] if pad_id is not None else response
    return tokenizer.decode(valid_ids.tolist(), skip_special_tokens=True)


@register("bagel_corl_multi")
class BagelCorlMultiRewardManager(MultiRewardManager):
    """MultiRewardManager variant for Bagel Co-RL token + mid-loop image rows."""

    @classmethod
    def assemble_rm_scores(cls, data: DataProto, scores: list[float]) -> torch.Tensor:
        """Return one scalar reward per sample with shape ``(batch_size, 1)``."""
        del data
        return torch.tensor(scores, dtype=torch.float32).unsqueeze(-1)

    async def _build_reward_kwargs(self, data_item: DataProto) -> dict:
        extra_info = reward_extra_info(data_item)
        extra_info["num_turns"] = data_item.non_tensor_batch.get("__num_turns__", None)
        extra_info["rollout_reward_scores"] = data_item.non_tensor_batch.get("reward_scores", {})

        response = data_item.batch["responses"]
        is_token_row = (
            isinstance(response, torch.Tensor)
            and response.ndim <= 2
            and response.dtype in (torch.int32, torch.int64)
            and "media_artifacts" not in extra_info
        )
        if is_token_row:
            score_input = {"solution_str": _decode_unpadded_response(data_item, self.tokenizer)}
        else:
            validate_visual_response(
                response,
                self.config,
                is_validate=bool(data_item.meta_info.get("validate", False)),
                extra_info=extra_info,
            )
            score_input = {"solution_image": response}

        data_source = data_item.non_tensor_batch.get("data_source", "")
        reward_model = data_item.non_tensor_batch.get("reward_model") or {}
        return {
            "data_source": data_source,
            "ground_truth": reward_model.get("ground_truth", ""),
            "extra_info": extra_info,
            **score_input,
        }

    async def run_single(self, data: DataProto) -> dict:
        output = await super().run_single(data)
        if not self._sub_rewards:
            return output
        primary = f"reward/{self._sub_rewards[0]['key']}/"
        extras = output["reward_extra_info"]
        flat = {key[len(primary) :]: value for key, value in extras.items() if key.startswith(primary)}
        extras.update(flat)
        return output
