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
"""Check projected endpoint updates independently of the model implementation."""

import pytest
import torch
from verl.utils.tensor import tensordict_utils as tu

from verl_omni.trainer.diffusion.diffusion_algos import PDMDLoss
from verl_omni.trainer.diffusion.distillation.pdmd import pdmd_loss, projected_update
from verl_omni.workers.config.diffusion.actor import DiffusionLossConfig, FSDPDiffusionActorConfig
from verl_omni.workers.utils.losses import diffusion_loss

STABILITY = {"eps": 1e-8, "normalizer_floor": 1e-5}


@pytest.mark.parametrize("field", ["prediction", "target", "critic"])
@pytest.mark.parametrize("invalid", ["stereo", "list", "short", "long", "non_tensor"])
def test_pdmd_rejects_invalid_modality_pairs(field, invalid):
    x = torch.zeros(1, 3)
    outputs = {"prediction": (x, x), "target": (x, x), "critic": (x, x)}
    outputs[field] = {
        "stereo": torch.stack((x, x)),
        "list": [x, x],
        "short": (x,),
        "long": (x, x, x),
        "non_tensor": (x, None),
    }[invalid]
    with pytest.raises(ValueError, match=f"PDMD {field} must be"):
        PDMDLoss.compute_loss(**outputs, weights=(1.0, 1.0), loss_clamp=5, **STABILITY)


def test_projection_is_per_sample_and_uses_original_teacher_distance():
    student = torch.zeros(2, 1, 2, dtype=torch.bfloat16, requires_grad=True)
    teacher = torch.tensor([[[-3.0, -1.0]], [[-4.0, -6.0]]])
    critic = torch.tensor([[[-2.0, 0.0]], [[0.0, -1.0]]])
    update = projected_update(student, teacher, critic, **STABILITY)
    assert not update.requires_grad
    torch.testing.assert_close(update, torch.tensor([[[0.0, 0.5]], [[0.8, 0.0]]]))
    torch.testing.assert_close((update * (student - critic)).sum((1, 2)), torch.zeros(2))


def test_zero_residual_and_exact_teacher_match():
    student = torch.zeros(2, 2)
    teacher = torch.tensor([[1.0, -1.0], [0.0, 0.0]])
    torch.testing.assert_close(projected_update(student, teacher, student, **STABILITY), -teacher)


def test_student_gradient_is_the_projected_direction_only():
    student = torch.zeros(1, 2, requires_grad=True)
    teacher = torch.tensor([[-3.0, -1.0]], requires_grad=True)
    critic = torch.tensor([[-2.0, 0.0]], requires_grad=True)
    loss, _ = pdmd_loss(student, teacher, critic=critic, loss_clamp=5, **STABILITY)
    loss.backward()
    torch.testing.assert_close(student.grad, torch.tensor([[0.0, 0.5]]))
    assert teacher.grad is None and critic.grad is None


def test_fake_score_cap_is_per_sample_and_preserves_nonfinite_losses():
    prediction = torch.tensor([[1.0], [3.0]], requires_grad=True)
    target = torch.zeros_like(prediction, requires_grad=True)
    loss, clipped = pdmd_loss(prediction, target, critic=None, loss_clamp=5, **STABILITY)
    loss.backward()
    assert loss.item() == 3
    assert clipped.item() == 0.5
    torch.testing.assert_close(prediction.grad, torch.tensor([[1.0], [0.0]]))
    assert target.grad is None
    at_cap_and_nonfinite = torch.tensor([[1.0], [float("inf")]])
    bad, clipped = pdmd_loss(at_cap_and_nonfinite, target, critic=None, loss_clamp=1, **STABILITY)
    assert not torch.isfinite(bad)
    assert clipped.item() == 0


@pytest.mark.parametrize("stage", ["student", "fake_score"])
def test_clip_fraction_counts_only_samples_above_the_cap(stage):
    video = torch.tensor([[0.0, 0.0], [1.0, 1.0], [2.0, 0.0]], requires_grad=True)
    audio = torch.zeros(3, 1, requires_grad=True)
    loss, metrics = PDMDLoss.compute_loss(
        prediction=(video, audio),
        target=(torch.zeros_like(video), torch.zeros_like(audio)),
        critic=(video.detach(), audio.detach()) if stage == "student" else None,
        weights=(1.0, 1.0),
        loss_clamp=1.5,
        **STABILITY,
    )
    clipped = metrics[f"pdmd/{stage}_video_clipped"]
    assert not clipped.requires_grad
    assert clipped.item() == pytest.approx(1 / 3)
    assert metrics[f"pdmd/{stage}_audio_clipped"].item() == 0
    assert loss.item() == pytest.approx(5 / 6)
    loss.backward()
    torch.testing.assert_close(video.grad, torch.tensor([[0.0, 0.0], [1 / 3, 1 / 3], [0.0, 0.0]]))


@pytest.mark.parametrize("floor,audio_loss", [(1e-5, 1.0), (2.0, 0.25)])
def test_registry_preserves_normalizer_floor_modality_weights_and_gradient_accumulation(floor, audio_loss):
    config = FSDPDiffusionActorConfig(
        strategy="fsdp2",
        rollout_n=1,
        diffusion_loss=DiffusionLossConfig(
            loss_mode="pdmd", adaptive_weight_min=floor, video_weight=0.25, audio_weight=0.75
        ),
    )
    data = tu.get_tensordict({})
    tu.assign_non_tensor(data, gradient_accumulation_steps=2, sp_size=1)
    video = torch.zeros(1, 2, requires_grad=True)
    audio = torch.zeros(1, 3, requires_grad=True)
    outputs = {
        "prediction": (video, audio),
        "target": (torch.tensor([[-3.0, -1.0]]), torch.ones_like(audio)),
        "critic": (torch.tensor([[-2.0, 0.0]]), torch.zeros_like(audio)),
    }
    loss, stats = diffusion_loss(config, outputs, data)
    assert loss.item() == pytest.approx((0.25 * 0.125 + 0.75 * audio_loss) / 2)
    assert stats["pdmd/student_video"].aggregate() == pytest.approx(0.125)
    assert stats["pdmd/student_audio"].aggregate() == pytest.approx(audio_loss)
    assert "actor/loss" in stats
    outputs["critic"] = None
    _, stats = diffusion_loss(config, outputs, data)
    assert "pdmd/fake_score_loss" in stats
    assert "actor/loss" not in stats


@pytest.mark.parametrize(
    "field,value",
    [
        ("pdmd_critic_steps", 0),
        ("pdmd_critic_steps", 1.5),
        ("pdmd_critic_steps", True),
        ("pdmd_fake_score_lr", float("nan")),
        ("pdmd_projection_eps", -1),
        ("pdmd_loss_clamp", 0),
        ("audio_weight", float("inf")),
        ("video_weight", -1),
    ],
)
def test_invalid_pdmd_config(field, value):
    with pytest.raises(ValueError, match=field):
        DiffusionLossConfig(loss_mode="pdmd", **{field: value})


def test_shape_mismatch_cannot_broadcast():
    with pytest.raises(ValueError, match="endpoint shapes"):
        projected_update(torch.ones(1, 2), torch.ones(1, 2), torch.ones(2), **STABILITY)
