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
"""CPU contracts for the duplex OPD trainer wiring."""

import pytest
import torch
from hydra import compose, initialize_config_module
from tensordict import TensorDict

from verl_omni.trainer.omni.ray_omni_trainer import OmniPPOTrainerSync, _duplex_teacher_columns

DUPLEX_OVERRIDES = [
    "actor_rollout_ref.rollout.agent.default_agent_loop=omni_duplex_agent",
    "distillation.enabled=true",
]


def _trainer_with_overrides(overrides):
    with initialize_config_module(config_module="verl_omni.trainer.config", version_base=None):
        config = compose(config_name="omni_trainer", overrides=overrides)
    trainer = OmniPPOTrainerSync.__new__(OmniPPOTrainerSync)
    trainer.config = config
    return trainer


def test_duplex_opd_gate_requires_distillation_and_the_duplex_loop():
    duplex = _trainer_with_overrides(DUPLEX_OVERRIDES)
    assert duplex._duplex_opd_enabled() is True

    plain_agent = _trainer_with_overrides(
        [
            "actor_rollout_ref.rollout.agent.default_agent_loop=omni_agent",
            "distillation.enabled=true",
        ]
    )
    assert plain_agent._duplex_opd_enabled() is False

    no_distillation = _trainer_with_overrides(["actor_rollout_ref.rollout.agent.default_agent_loop=omni_duplex_agent"])
    assert no_distillation._duplex_opd_enabled() is False


def test_get_teacher_client_hands_the_duplex_worker_a_keyed_stub():
    trainer = _trainer_with_overrides(
        DUPLEX_OVERRIDES + ["distillation.teacher_models.teacher_model.model_path=/models/teacher-omni"]
    )
    clients = trainer.get_teacher_client()
    # The keys follow the PARSED dataclass (a single teacher with key=null
    # resolves to "default"), not the raw OmegaConf entry name — the
    # worker-side manager constructs from the parsed form.
    from verl.utils.config import omega_conf_to_dataclass

    parsed = omega_conf_to_dataclass(trainer.config.distillation)
    assert set(clients.keys()) == set(parsed.teacher_models.keys()) == {"default"}
    assert all(client is None for client in clients.values())


def test_duplex_teacher_columns_pass_nested_forward_output_through():
    log_probs = torch.nested.nested_tensor_from_jagged(
        torch.tensor([-0.1, -0.2, -0.3, -0.4, -0.5, -0.6, -0.7]),
        offsets=torch.tensor([0, 4, 7]),
    )
    input_ids = torch.nested.nested_tensor_from_jagged(
        torch.tensor([1, 2, 3, 4, 5, 6, 7]),
        offsets=torch.tensor([0, 4, 7]),
    )

    columns = _duplex_teacher_columns(log_probs, input_ids)

    assert set(columns.keys()) == {"teacher_logprobs", "teacher_ids"}
    # Full prompt+response coverage, nested, one value per position — the
    # layout the distillation loss's no_padding_2_padding consumes.
    assert columns["teacher_logprobs"].is_nested
    assert columns["teacher_ids"].is_nested
    assert columns["teacher_ids"].dtype == torch.int64
    assert columns.batch_size == (2,)
    torch.testing.assert_close(columns["teacher_logprobs"].values(), log_probs.values())
    torch.testing.assert_close(columns["teacher_ids"].values(), torch.tensor([1, 2, 3, 4, 5, 6, 7]))
    assert torch.equal(columns["teacher_logprobs"].offsets(), torch.tensor([0, 4, 7]))


def test_duplex_teacher_columns_reject_dense_and_misaligned_inputs():
    with pytest.raises(RuntimeError, match="must stay nested"):
        _duplex_teacher_columns(torch.zeros(2, 5), torch.zeros(2, 5, dtype=torch.int64))

    log_probs = torch.nested.nested_tensor_from_jagged(
        torch.tensor([-0.1, -0.2, -0.3, -0.4, -0.5]),
        offsets=torch.tensor([0, 2, 5]),
    )
    input_ids = torch.nested.nested_tensor_from_jagged(
        torch.tensor([1, 2, 3, 4, 5]),
        offsets=torch.tensor([0, 3, 5]),
    )
    with pytest.raises(RuntimeError, match="columns disagree"):
        _duplex_teacher_columns(log_probs, input_ids)


def test_duplex_teacher_columns_fail_closed_on_nonfinite_score():
    log_probs = torch.nested.nested_tensor_from_jagged(
        torch.tensor([0.0, float("nan"), 0.0, 0.0]),
        offsets=torch.tensor([0, 2, 4]),
    )
    input_ids = torch.nested.nested_tensor_from_jagged(
        torch.tensor([1, 2, 3, 4]),
        offsets=torch.tensor([0, 2, 4]),
    )
    with pytest.raises(RuntimeError, match="non-finite"):
        _duplex_teacher_columns(log_probs, input_ids)


def test_duplex_agent_loop_worker_never_requests_an_engine_teacher():
    import asyncio

    # The recipe selects the manager by fully-qualified override, not by a
    # direct import: resolve that launch wiring the same way the trainer does,
    # so a recipe pointing Hydra at the wrong manager fails right here. The
    # manager this resolves to spawns the duplex-OPD worker exercised below.
    from verl.utils.import_utils import load_class_from_fqn

    from verl_omni.agent_loop.duplex_opd_agent_loop import (
        DuplexOPDAgentLoopManagerTQ,
        DuplexOPDAgentLoopWorker,
    )

    trainer = _trainer_with_overrides(
        DUPLEX_OVERRIDES
        + [
            "+actor_rollout_ref.rollout.agent.agent_loop_manager_class="
            "verl_omni.agent_loop.duplex_opd_agent_loop.DuplexOPDAgentLoopManagerTQ"
        ]
    )
    manager_fqn = trainer.config.actor_rollout_ref.rollout.agent.agent_loop_manager_class
    resolved = load_class_from_fqn(manager_fqn, "AgentLoopManager")
    assert resolved is DuplexOPDAgentLoopManagerTQ
    assert DuplexOPDAgentLoopWorker.__module__ == DuplexOPDAgentLoopManagerTQ.__module__

    worker = DuplexOPDAgentLoopWorker.__new__(DuplexOPDAgentLoopWorker)

    # The hook is a deliberate no-op on every path — the teacher columns come
    # from the trainer, so the rollout must never touch an engine teacher.
    for distillation_enabled in (True, False):
        for validate in (True, False):
            worker.distillation_enabled = distillation_enabled
            asyncio.run(
                worker._compute_teacher_logprobs(
                    output=None, prompt_ids=[1], response_ids=[2], validate=validate, sample_kwargs=None
                )
            )

    # The stub manager behind it still fails loudly if anything reaches for an
    # engine teacher.
    from verl_omni.agent_loop.duplex_opd_agent_loop import _NoEngineTeacherManager

    stub = _NoEngineTeacherManager()
    with pytest.raises(NotImplementedError, match="training-side"):
        stub.compute_teacher_logprobs_single(sequence_ids=[1])


@pytest.mark.parametrize("same_policy", [False, True])
def test_duplex_opd_loss_trains_only_sampled_actions(same_policy):
    """The duplex OPD objective on a duplex-shaped batch.

    A 2-token prompt plus a 6-token response window: positions 0/2/3 carry
    sampled actions (a `<|listen|>` decision, two content tokens), positions
    1/4/5 are structural or forced context (`<unit>`/placeholders, a forced
    token). The teacher differs from the student at one sampled position —
    the gradient must appear only there, exactly as the replay's
    ``response_mask`` (1 for sampled actions) dictates.
    """
    from types import SimpleNamespace

    from verl.trainer.distillation.losses import distillation_loss
    from verl.workers.config import ActorConfig, DistillationLossConfig

    student = torch.tensor([-0.1, -0.2, -0.3, -0.4, -0.5, -0.6, -0.7, -0.8], requires_grad=True)
    teacher = student.detach().clone().reshape(8, 1)
    if not same_policy:
        # Response position 3 (teacher index 4) is a sampled action where the
        # teacher assigns +0.4 more log-probability than the student.
        teacher[4, 0] = -0.1
    teacher.requires_grad_()
    data = TensorDict(
        {
            "prompts": torch.tensor([[11, 12]]),
            "responses": torch.tensor([[13, 14, 15, 16, 17, 18]]),
            "attention_mask": torch.ones(1, 8, dtype=torch.long),
            "response_mask": torch.tensor([[True, False, True, True, False, False]]),
            "old_log_probs": student.detach()[1:7].reshape(1, 6),
            "teacher_logprobs": teacher,
            "dp_size": 1,
            "batch_num_tokens": 1,
            "global_batch_size": 1,
        },
        batch_size=[],
    )
    config = ActorConfig(strategy="fsdp2", rollout_n=1, ppo_micro_batch_size_per_gpu=1, loss_agg_mode="token-mean")
    distillation = SimpleNamespace(
        distillation_loss=DistillationLossConfig(
            loss_mode="kl",
            use_policy_gradient=True,
            use_task_rewards=False,
        )
    )
    loss, _ = distillation_loss(config, distillation, {"log_probs": student}, data)
    loss.backward()
    expected = torch.zeros(8)
    if not same_policy:
        # Only the sampled action moves: the gradient is the negated
        # teacher-student log-probability gap, nowhere else.
        expected[4] = -0.4
    torch.testing.assert_close(student.grad, expected)
    assert teacher.grad is None


def test_all_masked_opd_microbatch_returns_finite_zero_loss():
    """A two-row microbatch of fully masked rows survives the actual OPD loss.

    Failed or pacing-corrupted duplex episodes are retained as rows whose
    ``response_mask`` is all zero, and a GPU microbatch can consist entirely
    of them. The omni loss entry returns a finite, gradient-connected zero
    (verl's estimator reduces the masked selection with min()/max() and raises
    on the empty tensor), so every FSDP rank runs the same forward/backward.
    """
    from types import SimpleNamespace

    from verl.trainer.distillation.losses import distillation_loss
    from verl.workers.config import ActorConfig, DistillationLossConfig

    from verl_omni.trainer.distillation.losses import omni_distillation_ppo_loss

    student = torch.tensor([-0.3, -0.5, -0.7, -0.2], requires_grad=True)
    data = TensorDict(
        {
            "prompts": torch.tensor([[11, 12]]),
            "responses": torch.tensor([[13, 14]]),
            "attention_mask": torch.ones(2, 4, dtype=torch.long),
            # Both rows are the failure-tolerance shape: one structural
            # position, masked out — no sampled action anywhere.
            "response_mask": torch.tensor([[False], [False]]),
            "old_log_probs": student.detach()[1:3].reshape(1, 2),
            "teacher_logprobs": torch.zeros(4, 1),
            "dp_size": 1,
            "batch_num_tokens": 1,
            "global_batch_size": 1,
        },
        batch_size=[],
    )
    config = ActorConfig(strategy="fsdp2", rollout_n=1, ppo_micro_batch_size_per_gpu=1, loss_agg_mode="token-mean")
    distillation = SimpleNamespace(
        distillation_loss=DistillationLossConfig(
            loss_mode="kl",
            use_policy_gradient=True,
            use_task_rewards=False,
        )
    )

    loss, metrics = omni_distillation_ppo_loss(config, distillation, {"log_probs": student}, data)

    assert torch.isfinite(loss)
    assert loss.item() == 0.0
    assert metrics["distillation/no_action_microbatch"] == 1.0
    loss.backward()
    assert student.grad is not None
    assert torch.count_nonzero(student.grad) == 0  # zero gradient on every rank

    # The same batch through verl's unguarded entry is the crash the guard
    # prevents: an all-masked selection violates the rmpad length contract —
    # older verl raises RuntimeError from min()/max() over the empty selection,
    # newer verl asserts the mismatched sequence offsets.
    with pytest.raises((AssertionError, RuntimeError)):
        distillation_loss(config, distillation, {"log_probs": student.detach()}, data)


def test_all_masked_microbatch_keeps_the_logits_processor_call_form(monkeypatch):
    """The zero-loss guard must not intercept the logits-processor entry.

    The hidden-state processor calls the entry with ``student_logits`` set and
    ``model_output=None``; an all-masked microbatch there still runs the
    processor and returns its outputs — the loss-and-metrics tuple of the guard
    belongs to the final-loss call only.
    """
    from types import SimpleNamespace

    from verl.workers.config import DistillationLossConfig

    import verl_omni.trainer.distillation.losses as losses_module

    data = TensorDict(
        {
            "prompts": torch.tensor([[11, 12]]),
            "responses": torch.tensor([[13, 14]]),
            "attention_mask": torch.ones(2, 4, dtype=torch.long),
            # The same all-masked shape as the final-loss test above.
            "response_mask": torch.tensor([[False], [False]]),
        },
        batch_size=[],
    )
    distillation = SimpleNamespace(
        distillation_loss=DistillationLossConfig(
            loss_mode="nitrobrew",
            use_policy_gradient=True,
            use_task_rewards=False,
        )
    )
    sentinel = {"nitrobrew_kl": torch.zeros(3)}
    seen: dict = {}

    def fake_processor(distillation_config, batch, student_logits, data_format):
        seen["args"] = (batch is data, tuple(student_logits.shape), data_format)
        return sentinel

    monkeypatch.setattr(losses_module, "_compute_nitrobrew_in_logits_processor", fake_processor)

    result = losses_module.omni_distillation_ppo_loss(
        SimpleNamespace(), distillation, None, data, student_logits=torch.zeros(2, 4, 8)
    )

    assert result is sentinel  # the processor ran; no loss tuple escaped
    assert seen["args"] == (True, (2, 4, 8), "thd")

    # The final-loss call on the same microbatch still takes the zero-loss exit.
    loss, metrics = losses_module.omni_distillation_ppo_loss(
        SimpleNamespace(), distillation, {"log_probs": torch.zeros(1, requires_grad=True)}, data
    )
    assert torch.isfinite(loss)
    assert metrics["distillation/no_action_microbatch"] == 1.0


def test_register_teacher_columns_appends_into_a_mutable_list():
    from types import SimpleNamespace

    from verl_omni.trainer.omni.ray_omni_trainer import _register_teacher_columns

    batch = SimpleNamespace(fields=["log_probs", "input_ids"])
    _register_teacher_columns(batch)
    assert batch.fields == ["log_probs", "input_ids", "teacher_logprobs", "teacher_ids"]

    # Already registered: idempotent, no duplicates.
    _register_teacher_columns(batch)
    assert batch.fields.count("teacher_logprobs") == 1

    # No field list at all: nothing filters the dispatch, the columns pass
    # through on their own.
    _register_teacher_columns(SimpleNamespace(fields=None))


def test_register_teacher_columns_fails_closed_on_a_non_list_container():
    from types import SimpleNamespace

    from verl_omni.trainer.omni.ray_omni_trainer import _register_teacher_columns

    with pytest.raises(TypeError, match="mutable list"):
        _register_teacher_columns(SimpleNamespace(fields=("log_probs",)))  # tuple: frozen, cannot extend
