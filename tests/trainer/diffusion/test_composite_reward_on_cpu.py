# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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
"""CPU tests for composite rewards from MultiVisualRewardManager,
and decoupled AR rewards in PolicyGradientDiffusionTrainerV1.

Usage:

reward.custom_reward_function.path=pkg://verl_omni.reward_loop.reward_manager.multi \
reward.custom_reward_function.name=_multi_reward_placeholder \
reward.reward_manager.name=MultiVisualRewardManager
reward.reward_manager.module.path=pkg://verl_omni.reward_loop.reward_manager
"+reward.reward_functions.ar.path=$AR_REWARD_PATH"
'+reward.reward_functions.ar.name=compute_score
'+reward.reward_functions.ar.weight=0.0'
"+reward.reward_functions.dit.path=$DIT_REWARD_PATH"
'+reward.reward_functions.dit.name=compute_score'
'+reward.reward_functions.dit.weight=1.0'
"""

import numpy as np
import pytest
import torch
from verl import DataProto

from verl_omni.trainer.diffusion.v1.trainer_base import PolicyGradientDiffusionTrainerV1

AR_REWARD_KEY = "reward/ar"


class DummyTrainer:
    def _extract_ar_reward_tensor(self, batch_reward, ar_batch, avg_size):
        return PolicyGradientDiffusionTrainerV1._extract_ar_reward_tensor(self, batch_reward, ar_batch, avg_size)


class TestExtractARRewardsFromColocateBatch:
    dummy_trainer = DummyTrainer()

    def test_extract_ar_rewards_populates_rm_scores_and_extra_keys(self):
        num_ar = 3
        rollout_n = 4
        ar_per_image_scores = []
        for ar_idx in range(num_ar):
            for image_idx in range(rollout_n):
                ar_per_image_scores.append(ar_idx + image_idx * 0.1)
        # [0.0, 0.1, 0.2, 0.3, 1.0, 1.1, 1.2, 1.3, 2.0, 2.1, 2.2, 2.3]

        batch_reward = DataProto.from_dict(
            tensors={"rm_scores": torch.zeros(num_ar * rollout_n, 1)},
            non_tensors={
                "reward/combined": np.zeros((num_ar * rollout_n,)),
                "reward/dit": np.zeros((num_ar * rollout_n,)),
                AR_REWARD_KEY: np.array(ar_per_image_scores, dtype=np.float32),  # (batch_size,),
                f"{AR_REWARD_KEY}/semantic": np.array(ar_per_image_scores, dtype=np.float32),
                f"{AR_REWARD_KEY}/semantic/detail": (
                    np.array(["ar detail 0"] * rollout_n + ["ar detail 1"] * rollout_n + ["ar detail 2"] * rollout_n)
                ),
            },
        )
        ar_reward_extra_keys = [
            AR_REWARD_KEY,
            f"{AR_REWARD_KEY}/semantic",
            f"{AR_REWARD_KEY}/semantic/detail",
        ]
        batch_reward.meta_info["reward_extra_keys"] = ar_reward_extra_keys
        ar_batch = DataProto.from_dict(
            tensors={"responses": torch.zeros(num_ar, 5, dtype=torch.long)},
        )
        self.dummy_trainer._extract_ar_reward_tensor(batch_reward, ar_batch, avg_size=rollout_n)

        assert ar_batch.batch["rm_scores"].shape == (num_ar, 1)
        assert ar_batch.batch["rm_scores"][0].item() == pytest.approx(0.15)
        assert ar_batch.batch["rm_scores"][1].item() == pytest.approx(1.15)
        assert ar_batch.batch["rm_scores"][2].item() == pytest.approx(2.15)
        for key in ar_reward_extra_keys:
            assert key in ar_batch.non_tensor_batch.keys()
            assert key in ar_batch.meta_info["reward_extra_keys"]
            assert key not in batch_reward.non_tensor_batch.keys()
            assert key not in batch_reward.meta_info["reward_extra_keys"]
        assert ar_batch.non_tensor_batch[f"{AR_REWARD_KEY}/semantic"][1] == pytest.approx(1.15)
        detail = ar_batch.non_tensor_batch[f"{AR_REWARD_KEY}/semantic/detail"]
        assert detail.shape == (num_ar,)
        assert detail.tolist() == ["ar detail 0", "ar detail 1", "ar detail 2"]

    def test_extract_ar_rewards_raises_when_row_count_mismatches(self):
        batch_reward = DataProto.from_dict(
            tensors={"rm_scores": torch.zeros(2, 1)},
            non_tensors={AR_REWARD_KEY: np.array([0.0, 0.1], dtype=np.float32)},
        )
        batch_reward.meta_info["reward_extra_keys"] = [AR_REWARD_KEY]
        ar_batch = DataProto.from_dict(
            tensors={"responses": torch.zeros(3, 5, dtype=torch.long)},
        )

        with pytest.raises(AssertionError, match="reward_scores shape"):
            self.dummy_trainer._extract_ar_reward_tensor(batch_reward, ar_batch, avg_size=4)

    def test_combined_reward_is_averaged_and_kept_on_diffusion_samples(self):
        num_ar = 2
        rollout_n = 2
        combined = np.array([1.0, 3.0, 2.0, 4.0], dtype=np.float32)
        clap = np.array([0.5, 1.5, 1.0, 3.0], dtype=np.float32)
        batch_reward = DataProto.from_dict(
            tensors={"rm_scores": torch.tensor(combined).unsqueeze(-1)},
            non_tensors={
                "reward/combined": combined.copy(),
                "reward/clap": clap.copy(),
            },
        )
        batch_reward.meta_info["reward_extra_keys"] = ["reward/combined", "reward/clap"]
        ar_batch = DataProto.from_dict(
            tensors={"responses": torch.zeros(num_ar, 4, dtype=torch.long)},
        )

        self.dummy_trainer._extract_ar_reward_tensor(batch_reward, ar_batch, avg_size=rollout_n)

        assert ar_batch.batch["rm_scores"][0].item() == pytest.approx(2.0)
        assert ar_batch.batch["rm_scores"][1].item() == pytest.approx(3.0)
        assert ar_batch.non_tensor_batch["reward/clap"][0].item() == pytest.approx(1.0)
        assert ar_batch.non_tensor_batch["reward/clap"][1].item() == pytest.approx(2.0)
        np.testing.assert_allclose(batch_reward.non_tensor_batch["reward/combined"], combined)
        np.testing.assert_allclose(batch_reward.non_tensor_batch["reward/clap"], clap)
        assert "reward/combined" in batch_reward.meta_info["reward_extra_keys"]
        # The V1 sub-key loop does not skip reward_key, so the combined reward is listed twice.
        assert ar_batch.meta_info["reward_extra_keys"] == ["reward/combined", "reward/combined", "reward/clap"]
