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

import math
from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir
from tensordict import TensorDict
from verl.utils import tensordict_utils as tu
from verl.utils.config import omega_conf_to_dataclass

import verl_omni
from verl_omni.trainer.diffusion.diffusion_algos import DiffusionLossResult, TDMLoss, get_diffusion_loss_fn
from verl_omni.trainer.diffusion.distillation.tdm import (
    build_flow_timestep_grid,
    effective_huber_c,
    fake_score_weight,
    flow_bridge_state,
    flow_next_boundary,
    flow_renoise,
    flow_revised_x0,
    flow_score,
    flow_score_difference,
    sample_interval,
    tdm_fake_score_loss,
    tdm_microbatch_seed,
    tdm_surrogate_loss,
)
from verl_omni.workers.config import DiffusionActorConfig, DiffusionLossConfig, DiffusionTDMConfig
from verl_omni.workers.utils.losses import diffusion_loss


def make_actor():
    return DiffusionActorConfig(strategy="fsdp2", rollout_n=1, diffusion_loss=DiffusionLossConfig(loss_mode="tdm"))


def make_batch(size, stage="student", sigma=0.5, **kwargs):
    batch = TensorDict({}, batch_size=[size])
    tu.assign_non_tensor_data(batch, "tdm_stage", stage)
    tu.assign_non_tensor_data(batch, "tdm_sigma", torch.full((size,), sigma))
    tu.assign_non_tensor_data(batch, "gradient_accumulation_steps", 1)
    tu.assign_non_tensor_data(batch, "sp_size", 1)
    for key, value in kwargs.items():
        tu.assign_non_tensor_data(batch, key, value)
    return batch


class TestTDMConfig:
    def test_defaults(self):
        config = DiffusionTDMConfig()
        assert config.objective_variant == "paper"
        assert config.student_lr == 1e-6
        assert config.fake_score_lr == 5e-6
        assert config.teacher_guidance_scale == 8.0
        assert config.ema_decay is None

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"objective_variant": "unknown"},
            {"student_lr": 0.0},
            {"fake_score_lr": -1.0},
            {"huber_c": -1.0},
            {"huber_c": "auto"},
            {"teacher_guidance_scale": 0.0},
            {"ema_decay": 1.5},
        ],
    )
    def test_invalid_values_raise(self, kwargs):
        with pytest.raises(ValueError):
            DiffusionTDMConfig(**kwargs)

    def test_demo_variant_is_accepted(self):
        assert DiffusionTDMConfig(objective_variant="demo").objective_variant == "demo"

    def test_ema_decay_can_be_disabled(self):
        assert DiffusionTDMConfig(ema_decay=None).ema_decay is None

    def test_trainer_config_composes_tdm_group(self):
        config_dir = str(Path(verl_omni.__file__).parent / "trainer" / "config")
        with initialize_config_dir(config_dir=config_dir, version_base=None):
            cfg = compose(config_name="diffusion_trainer")
        assert cfg.tdm._target_ == "verl_omni.workers.config.DiffusionTDMConfig"
        config = omega_conf_to_dataclass(cfg.tdm)
        assert isinstance(config, DiffusionTDMConfig)
        assert config.objective_variant == "paper"

    def test_tdm_is_a_valid_loss_mode(self):
        assert DiffusionLossConfig(loss_mode="tdm").loss_mode == "tdm"


class TestFlowMath:
    def test_timestep_grid_is_descending_and_has_k_plus_one_points(self):
        grid = build_flow_timestep_grid(num_train_timesteps=1000, sampling_steps=4)
        assert torch.equal(grid, torch.tensor([999, 749, 499, 249, 0]))

    @pytest.mark.parametrize("steps", [1, 2, 4, 8])
    def test_interval_samples_stay_inside_non_overlapping_bounds(self, steps):
        grid = build_flow_timestep_grid(1000, steps)
        indices, tau, low, high = sample_interval(grid, batch_size=16, generator=torch.Generator().manual_seed(0))
        assert indices.shape == tau.shape == low.shape == high.shape
        assert torch.all(tau >= low) and torch.all(tau < high)
        for i in range(steps):
            low_i = grid[i + 1]
            high_i = grid[i]
            selected = tau[indices == i]
            assert torch.all(selected >= low_i) and torch.all(selected < high_i)

    def test_flow_score_matches_definition(self):
        x_tau = torch.randn(2, 3)
        velocity = torch.randn(2, 3)
        sigma = torch.tensor([0.2, 0.7])
        x0 = x_tau - sigma[:, None] * velocity
        expected = ((1 - sigma[:, None]) * x0 - x_tau) / sigma[:, None].square()
        torch.testing.assert_close(flow_score(x_tau, velocity, sigma), expected)

    def test_flow_score_difference_matches_conversion(self):
        teacher = torch.randn(2, 3)
        fake = torch.randn(2, 3)
        sigma = torch.tensor([0.2, 0.7])
        expected = (1 - sigma[:, None]) * (fake - teacher) / sigma[:, None].square()
        torch.testing.assert_close(flow_score_difference(fake, teacher, sigma), expected)

    def test_revised_x0_applies_score_weight_and_stop_gradient(self):
        student = torch.randn(2, 3, requires_grad=True)
        teacher = torch.randn(2, 3, requires_grad=True)
        fake = torch.randn(2, 3, requires_grad=True)
        sigma = torch.tensor([0.2, 0.7])
        revised = flow_revised_x0(student, teacher, fake, sigma, score_weight=0.3)
        expected = student.detach() - 0.3 * flow_score_difference(fake, teacher, sigma)
        torch.testing.assert_close(revised, expected)
        assert not revised.requires_grad

    def test_velocity_to_x0_broadcasts_per_sample_sigma(self):
        from verl_omni.trainer.diffusion.distillation.utils import velocity_to_x0

        noisy = torch.randn(2, 3, 4, 4)
        velocity = torch.randn(2, 3, 4, 4)
        sigma = torch.tensor([0.2, 0.7])
        expected = noisy - sigma[:, None, None, None] * velocity
        torch.testing.assert_close(velocity_to_x0(noisy, velocity, sigma), expected)

    def test_flow_renoise_interpolates_per_sample(self):
        anchor = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        noise = torch.tensor([[5.0, 6.0], [7.0, 8.0]])
        sigma = torch.tensor([0.0, 1.0])
        renoised = flow_renoise(anchor, sigma, noise)
        torch.testing.assert_close(renoised[0], anchor[0])
        torch.testing.assert_close(renoised[1], noise[1])

    def test_flow_renoise_accepts_scalar_sigma(self):
        anchor = torch.ones(2, 3)
        noise = torch.full((2, 3), 3.0)
        torch.testing.assert_close(flow_renoise(anchor, 0.5, noise), torch.full((2, 3), 2.0))
        torch.testing.assert_close(flow_renoise(anchor, 0.0, noise), anchor)

    def test_flow_renoise_rejects_mismatched_shapes(self):
        with pytest.raises(ValueError, match="identical shapes"):
            flow_renoise(torch.zeros(2, 3), torch.tensor([0.5, 0.5]), torch.zeros(3, 2))

    def test_revised_x0_accepts_per_sample_score_weight(self):
        student = torch.randn(2, 3, requires_grad=True)
        teacher = torch.randn(2, 3)
        fake = torch.randn(2, 3)
        sigma = torch.tensor([0.2, 0.7])
        weight = torch.tensor([0.5, 0.0])
        revised = flow_revised_x0(student, teacher, fake, sigma, score_weight=weight)
        expected = student.detach() - weight[:, None] * flow_score_difference(fake, teacher, sigma)
        torch.testing.assert_close(revised, expected)
        assert not revised.requires_grad

    def test_revised_x0_collapses_batched_singleton_weights_to_samples(self):
        student = torch.randn(2, 1, 2, 2, requires_grad=True)
        teacher = torch.randn(2, 1, 2, 2)
        fake = torch.randn(2, 1, 2, 2)
        sigma = torch.tensor([[0.2], [0.7]])
        weight = torch.tensor([[1.0], [0.0]])
        revised = flow_revised_x0(student, teacher, fake, sigma, score_weight=weight)
        torch.testing.assert_close(revised[1], student.detach()[1])
        assert not torch.allclose(revised[0], student.detach()[0])

    def test_revised_x0_rejects_negative_per_sample_score_weight(self):
        student = torch.zeros(2, 3)
        weight = torch.tensor([0.5, -0.1])
        with pytest.raises(ValueError, match="score_weight"):
            flow_revised_x0(student, student, student, torch.tensor([0.2, 0.7]), score_weight=weight)

    @pytest.mark.parametrize("dim", [4, 16, 64])
    def test_effective_huber_c_matches_paper(self, dim):
        torch.testing.assert_close(effective_huber_c(dim), torch.tensor(0.00054 * math.sqrt(dim)))


class TestSeeds:
    def test_microbatch_seed_is_distinct_across_updates_and_ranks(self):
        seeds = {
            tdm_microbatch_seed(42, rank, update, micro)
            for rank in range(2)
            for update in range(4)
            for micro in range(4)
        }
        assert len(seeds) == 32


class TestReferenceBridge:
    def test_next_boundary_uses_predicted_noise(self):
        x_boundary = torch.randn(2, 3)
        velocity = torch.randn(2, 3)
        sigma_boundary = torch.tensor([0.75, 0.5])
        sigma_next = torch.tensor([0.5, 0.25])
        x0_hat, eps_hat, x_next = flow_next_boundary(x_boundary, velocity, sigma_boundary, sigma_next)
        expected_x0 = x_boundary - sigma_boundary[:, None] * velocity
        expected_eps = velocity + expected_x0
        torch.testing.assert_close(x0_hat, expected_x0)
        torch.testing.assert_close(eps_hat, expected_eps)
        torch.testing.assert_close(x_next, (1 - sigma_next[:, None]) * expected_x0 + sigma_next[:, None] * expected_eps)

    def test_bridge_at_the_next_boundary_is_identity(self):
        x_next = torch.randn(2, 3)
        eps_hat = torch.randn(2, 3)
        sigma = torch.tensor([0.5, 0.25])
        x_tau, mixed_noise = flow_bridge_state(x_next, eps_hat, sigma, sigma, torch.randn(2, 3))
        torch.testing.assert_close(x_tau, x_next)
        torch.testing.assert_close(mixed_noise, eps_hat)

    def test_bridge_matches_reference_coefficients(self):
        x_next = torch.ones(1, 2)
        eps_hat = torch.ones(1, 2)
        sigma_next = torch.tensor([0.25])
        sigma_tau = torch.tensor([0.5])
        x_tau, mixed_noise = flow_bridge_state(x_next, eps_hat, sigma_next, sigma_tau, torch.zeros(1, 2))
        coef = (1 - 0.5) / (1 - 0.25)
        torch.testing.assert_close(x_tau, torch.full((1, 2), float(coef)))
        torch.testing.assert_close(mixed_noise, torch.full((1, 2), float(coef * 0.25 / 0.5)))

    def test_fake_weight_is_capped_snr(self):
        sigma = torch.tensor([0.5, 0.25])
        weight = fake_score_weight(torch.zeros(2, 3), torch.zeros(2, 3), sigma)
        torch.testing.assert_close(weight, torch.tensor([1.0, 5.0]))

    def test_fake_score_loss_can_skip_weight_normalization(self):
        prediction = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        target = torch.zeros_like(prediction)
        weight = torch.tensor([1.0, 3.0])
        per_sample = prediction.square().mean(dim=1)
        loss, _ = tdm_fake_score_loss(prediction, target, weight=weight, normalize_weight=False)
        torch.testing.assert_close(loss, (per_sample * weight).mean())


class TestSurrogate:
    def test_pseudo_huber_gradient_matches_delta(self):
        student = torch.randn(2, 3, requires_grad=True)
        revised = student.detach() + torch.tensor([[0.2, -0.1, 0.3], [0.0, 0.4, -0.2]])
        loss, active = tdm_surrogate_loss(student, revised, huber_c=1e-3)
        loss.backward()
        delta = student.detach() - revised
        denom = torch.sqrt(delta.square().sum(dim=1, keepdim=True) + 1e-3**2)
        expected = delta / denom / student.shape[0]
        torch.testing.assert_close(student.grad, expected)
        assert active == student.numel()

    def test_unmasked_active_count_matches_all_true_mask(self):
        student = torch.zeros(2, 3)
        _, unmasked = tdm_surrogate_loss(student, student, huber_c=1e-3)
        _, all_true = tdm_surrogate_loss(
            student, student, huber_c=1e-3, mask=torch.ones_like(student, dtype=torch.bool)
        )
        assert unmasked == all_true == student.numel()

    def test_surrogate_loss_ignores_overflowing_masked_residuals(self):
        student = torch.tensor([[0.0, 1e20]])
        mask = torch.tensor([[True, False]])
        loss, active = tdm_surrogate_loss(student, torch.zeros_like(student), huber_c=1e-3, mask=mask)
        assert torch.isfinite(loss)
        torch.testing.assert_close(loss, torch.tensor(0.0))
        assert active == 1

    def test_fake_score_loss_rejects_mismatched_weight_length(self):
        prediction = torch.zeros(2, 3)
        target = torch.ones(2, 3)
        mask = torch.ones(2, 3, dtype=torch.bool)
        with pytest.raises(ValueError, match="weight"):
            tdm_fake_score_loss(prediction, target, weight=torch.ones(3), mask=mask)

    def test_fake_score_loss_ignores_overflowing_masked_residuals(self):
        prediction = torch.tensor([[0.0, 1e20]])
        target = torch.zeros_like(prediction)
        mask = torch.tensor([[True, False]])
        loss, active = tdm_fake_score_loss(prediction, target, mask=mask)
        assert torch.isfinite(loss)
        torch.testing.assert_close(loss, torch.tensor(0.0))
        assert active == 1

    def test_fake_score_loss_rejects_zero_sum_weight(self):
        prediction = torch.zeros(2, 3)
        with pytest.raises(ValueError, match="positive sum"):
            tdm_fake_score_loss(prediction, prediction, weight=torch.zeros(2))

    def test_fake_score_loss_broadcasts_scalar_weight(self):
        prediction = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        target = torch.zeros_like(prediction)
        base, _ = tdm_fake_score_loss(prediction, target)
        for mask in (None, torch.ones_like(prediction, dtype=torch.bool)):
            weighted, _ = tdm_fake_score_loss(prediction, target, weight=torch.tensor(2.0), mask=mask)
            torch.testing.assert_close(weighted, base)

    def test_zero_delta_gives_zero_loss_and_gradient(self):
        student = torch.randn(2, 3, requires_grad=True)
        loss, _ = tdm_surrogate_loss(student, student.detach(), huber_c=1e-3)
        loss.backward()
        torch.testing.assert_close(loss, torch.tensor(0.0))
        torch.testing.assert_close(student.grad, torch.zeros_like(student))

    def test_surrogate_loss_honors_elementwise_mask(self):
        student = torch.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
        revised = torch.zeros_like(student)
        mask = torch.tensor([[True, False], [True, True]])
        loss, active = tdm_surrogate_loss(student, revised, huber_c=1e-3, mask=mask)
        masked_square = student.detach().square() * mask
        per_sample = torch.sqrt(masked_square.sum(dim=1) + 1e-3**2) - 1e-3
        torch.testing.assert_close(loss, per_sample.mean())
        assert active == mask.sum().item()

    def test_all_masked_surrogate_loss_fails_closed(self):
        student = torch.zeros(1, 2)
        with pytest.raises(ValueError, match="all-masked"):
            tdm_surrogate_loss(student, student, huber_c=1e-3, mask=torch.zeros(1, 2, dtype=torch.bool))

    def test_fake_score_loss_is_weighted_mse(self):
        prediction = torch.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
        target = torch.zeros_like(prediction)
        weight = torch.tensor([1.0, 3.0])
        loss, active = tdm_fake_score_loss(prediction, target, weight=weight)
        per_sample = prediction.square().mean(dim=1)
        expected = (per_sample * weight).sum() / weight.sum()
        torch.testing.assert_close(loss, expected)
        assert active == prediction.numel()

    def test_fake_score_loss_honors_mask(self):
        prediction = torch.tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
        target = torch.zeros_like(prediction)
        mask = torch.tensor([[True, False], [True, True]])
        loss, active = tdm_fake_score_loss(prediction, target, mask=mask)
        per_sample = torch.tensor([1.0, (9.0 + 16.0) / 2])
        torch.testing.assert_close(loss, per_sample.mean())
        assert active == mask.sum().item()

    def test_fake_score_loss_accepts_prefix_mask(self):
        prediction = torch.zeros(2, 3)
        target = torch.ones_like(prediction)
        mask = torch.tensor([True, False])
        loss, active = tdm_fake_score_loss(prediction, target, mask=mask)
        torch.testing.assert_close(loss, torch.tensor(1.0))
        assert active == 3

    def test_surrogate_loss_accepts_prefix_mask(self):
        student = torch.ones(2, 3)
        mask = torch.tensor([True, False])
        loss, active = tdm_surrogate_loss(student, torch.zeros_like(student), huber_c=1e-3, mask=mask)
        expected = torch.sqrt(torch.tensor(3.0) + 1e-3**2) - 1e-3
        torch.testing.assert_close(loss, expected)
        assert active == 3


class TestTDMLoss:
    def test_registration(self):
        assert isinstance(get_diffusion_loss_fn("tdm"), TDMLoss)

    def test_student_stage_detaches_teacher_and_fake(self):
        student = torch.randn(2, 3, requires_grad=True)
        teacher = torch.randn(2, 3, requires_grad=True)
        fake = torch.randn(2, 3, requires_grad=True)
        sigma = torch.tensor([0.2, 0.7])
        batch = make_batch(2, "student")
        tu.assign_non_tensor_data(batch, "tdm_sigma", sigma)
        tu.assign_non_tensor_data(batch, "tdm_score_weight", 0.5)
        tu.assign_non_tensor_data(batch, "tdm_huber_c", 1e-3)
        result = TDMLoss()(
            config=make_actor(),
            model_output={"student_x0": student, "teacher_x0": teacher, "fake_x0": fake},
            data=batch,
        )
        assert isinstance(result, DiffusionLossResult)
        result.loss.backward()
        assert student.grad is not None
        assert teacher.grad is None and fake.grad is None
        assert torch.isfinite(result.loss)

    def test_student_stage_accepts_per_sample_score_weight(self):
        student = torch.randn(2, 4, 2, 2, requires_grad=True)
        teacher = torch.randn(2, 4, 2, 2)
        fake = torch.randn(2, 4, 2, 2)
        batch = make_batch(2, "student")
        tu.assign_non_tensor_data(batch, "tdm_score_weight", torch.tensor([0.5, 0.0]))
        result = TDMLoss()(
            config=make_actor(),
            model_output={"student_x0": student, "teacher_x0": teacher, "fake_x0": fake},
            data=batch,
        )
        result.loss.backward()
        assert torch.isfinite(result.loss)
        assert student.grad[1].abs().sum() == 0
        assert student.grad[0].abs().sum() > 0

    def test_student_stage_defaults_to_paper_huber_constant(self):
        student = torch.randn(2, 4, 2, 2, requires_grad=True)
        teacher = torch.randn(2, 4, 2, 2)
        fake = torch.randn(2, 4, 2, 2)
        result = TDMLoss()(
            config=make_actor(),
            model_output={"student_x0": student, "teacher_x0": teacher, "fake_x0": fake},
            data=make_batch(2, "student"),
        )
        revised = flow_revised_x0(student, teacher, fake, torch.full((2,), 0.5), score_weight=1.0)
        paper_c = 0.00054 * math.sqrt(student[0].numel())
        expected, _ = tdm_surrogate_loss(student, revised, paper_c)
        torch.testing.assert_close(result.loss, expected)

    def test_fake_stage_uses_detached_target(self):
        prediction = torch.randn(2, 3, requires_grad=True)
        target = torch.randn(2, 3, requires_grad=True)
        batch = make_batch(2, "fake_score")
        result = TDMLoss()(
            config=make_actor(),
            model_output={"fake_x0": prediction, "target_x0": target},
            data=batch,
        )
        result.loss.backward()
        assert prediction.grad is not None
        assert target.grad is None

    @pytest.mark.parametrize("stage,missing", [("student", "teacher_x0"), ("fake_score", "target_x0")])
    def test_missing_stage_input_fails_closed(self, stage, missing):
        output = {"student_x0": torch.ones(1, 2), "teacher_x0": torch.ones(1, 2), "fake_x0": torch.ones(1, 2)}
        output.update({"fake_x0": torch.ones(1, 2), "target_x0": torch.ones(1, 2)})
        del output[missing]
        with pytest.raises(KeyError, match=missing):
            diffusion_loss(make_actor(), output, make_batch(1, stage))

    def test_unknown_stage_raises(self):
        with pytest.raises(ValueError, match="tdm_stage"):
            diffusion_loss(make_actor(), {}, make_batch(1, "discriminator"))
