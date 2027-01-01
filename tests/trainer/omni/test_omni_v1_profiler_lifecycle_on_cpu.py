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
"""Exercise Omni V1 profiler RPCs at the upstream mode boundaries."""

from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
from omegaconf import OmegaConf
from verl.utils.dataset.dataloader import DataLoaderExhausted

from verl_omni.trainer.omni.ray_omni_trainer import OmniPPOTrainerSync
from verl_omni.trainer.omni.ray_omni_trainer_colocate_async import OmniPPOTrainerColocateAsync
from verl_omni.trainer.omni.ray_omni_trainer_separate_async import OmniPPOTrainerSeparateAsync
from verl_omni.trainer.omni.trainer_base import OmniPPOTrainer


@pytest.fixture(autouse=True)
def ray_get(monkeypatch: pytest.MonkeyPatch) -> Mock:
    get = Mock(return_value=None)
    monkeypatch.setattr("verl_omni.trainer.utils.perf_profiler_trigger.ray.get", get)
    return get


def _trainer(cls: type[OmniPPOTrainer] = OmniPPOTrainerSync, *, continuous: bool = False) -> OmniPPOTrainer:
    trainer = object.__new__(cls)
    trainer.config = OmegaConf.create({"global_profiler": {"steps": [1, 2, 4], "profile_continuous_steps": continuous}})
    trainer.trainer_mode = "omni_sync"
    trainer.prev_step_profile = False
    trainer.curr_step_profile = True
    trainer.global_steps = 1
    trainer.total_training_steps = 4
    trainer.use_reference_policy = trainer.use_critic = True
    trainer.actor_rollout_wg, trainer.ref_policy_wg, trainer.critic_wg = Mock(), Mock(), Mock()
    trainer.llm_server_manager = Mock()
    trainer.checkpoint_manager = Mock()
    return trainer


@pytest.mark.parametrize("continuous, starts", [(False, [1, 2, 4]), (True, [1, 4])])
def test_static_windows_and_finish_hook(continuous: bool, starts: list[int]) -> None:
    trainer = _trainer(continuous=continuous)
    trainer.on_train_begin()
    for step in range(1, 5):
        trainer.global_steps = step
        trainer._start_profiling()
        trainer.on_sample_end()
        trainer._stop_profiling()
        assert trainer.prev_step_profile == (step in (1, 2, 4))
        assert trainer.curr_step_profile == trainer.next_step_profile == (step in (1, 3))
    trainer.on_train_end()

    for group in (trainer.actor_rollout_wg, trainer.ref_policy_wg, trainer.critic_wg):
        role = {"role": "train"} if group is trainer.actor_rollout_wg else {}
        assert group.start_profile.call_args_list == [call(**role, profile_step=step) for step in starts]
        assert group.stop_profile.call_args_list == [call(run_command=step == 4) for step in starts]
    assert trainer.llm_server_manager.start_profile.remote.call_count == len(starts)
    assert trainer.llm_server_manager.stop_profile.remote.call_count == len(starts)


@pytest.mark.parametrize("steps, limit", [([1, 2, 3], 2), ([1, 2, 4], 3)])
def test_static_window_closes_on_last_reachable_profile_step(steps: list[int], limit: int) -> None:
    trainer = _trainer(continuous=True)
    trainer.config.global_profiler.steps = steps
    trainer.total_training_steps = limit
    for step in (1, 2):
        trainer.global_steps = step
        trainer._start_profiling()
        trainer.on_sample_end()
        trainer._stop_profiling()
    trainer.actor_rollout_wg.stop_profile.assert_called_once_with(run_command=True)
    assert not trainer._has_active_profile_targets()


@pytest.mark.parametrize("roles, expected", [(None, "train"), ({"ref", "critic"}, "ref"), ({"critic"}, "critic")])
def test_filter_before_deduplicating_worker_aliases(roles: set[str] | None, expected: str) -> None:
    trainer = _trainer()
    group = trainer.actor_rollout_wg
    trainer.ref_policy_wg = trainer.critic_wg = group
    assert trainer._profile_worker_roles() == {"train"}
    trainer._open_profile_window(roles)
    trainer._stop_profiling()
    kwargs = {"role": "train"} if expected == "train" else {}
    group.start_profile.assert_called_once_with(profile_step=1, **kwargs)
    group.stop_profile.assert_called_once_with(run_command=False)
    assert trainer.llm_server_manager.start_profile.remote.called == (roles is None)


@pytest.mark.parametrize("cls", [OmniPPOTrainerSync, OmniPPOTrainerColocateAsync])
def test_rollout_stops_at_sample_end(cls: type[OmniPPOTrainer]) -> None:
    trainer = _trainer(cls)
    trainer._start_profiling()
    trainer.on_sample_end()
    trainer.llm_server_manager.stop_profile.remote.assert_called_once_with()
    trainer.actor_rollout_wg.stop_profile.assert_not_called()
    trainer._stop_profiling()
    trainer.llm_server_manager.stop_profile.remote.assert_called_once_with()


def test_separate_async_leaves_rollout_to_step_end() -> None:
    trainer = _trainer(OmniPPOTrainerSeparateAsync)
    trainer.trainer_mode = "omni_separate_async"
    trainer.hybrid_rollout_config = SimpleNamespace(enable_switch=False)
    trainer.standalone_checkpoint_manager = Mock()
    trainer.standalone_checkpoint_manager.update_weights.return_value = {}
    trainer.timing_raw = {}
    trainer._start_profiling()
    trainer.on_step_end()
    groups = (trainer.actor_rollout_wg, trainer.ref_policy_wg, trainer.critic_wg)
    for group in groups:
        group.start_profile.assert_called_once()
        group.stop_profile.assert_not_called()
    # One rollout-manager actor owns the standalone pool as well.
    assert trainer.llm_server_manager.mock_calls == [call.start_profile.remote(), call.stop_profile.remote()]
    trainer._stop_profiling()
    for group in groups:
        group.stop_profile.assert_called_once_with(run_command=False)
    trainer.llm_server_manager.stop_profile.remote.assert_called_once_with()


@pytest.mark.parametrize("failure", ["start", "step", "stop"])
def test_failure_drains_targets_and_preserves_first_error(failure: str, ray_get: Mock) -> None:
    trainer = _trainer(continuous=failure == "step")
    trainer.config.global_profiler.steps = [1, 2] if failure == "step" else [1]
    calls = Mock()
    groups = (trainer.actor_rollout_wg, trainer.ref_policy_wg, trainer.critic_wg)
    for name, group in zip(("actor", "ref", "critic"), groups, strict=True):
        calls.attach_mock(group.stop_profile, name)
    error = RuntimeError(failure)
    if failure == "start":
        ray_get.side_effect = [error, None]
    trainer.critic_wg.stop_profile.side_effect = error if failure == "stop" else ValueError("cleanup failed")
    if failure == "stop":
        ray_get.side_effect = [None, ValueError("rollout stop failed")]
    with pytest.raises(RuntimeError) as raised:
        trainer._start_profiling()
        try:
            if failure == "step":
                raise error
        finally:
            trainer._stop_profiling()

    manager = trainer.llm_server_manager
    assert ray_get.call_args_list == [
        call(manager.start_profile.remote.return_value),
        call(manager.stop_profile.remote.return_value),
    ]
    assert raised.value is error
    finish = failure == "stop"
    assert calls.mock_calls == [
        call.critic(run_command=finish),
        call.ref(run_command=finish),
        call.actor(run_command=finish),
    ]
    trainer.llm_server_manager.stop_profile.remote.assert_called_once_with()
    assert not trainer._has_active_profile_targets() and not trainer._profile_window_active


def test_fit_drains_continuous_window_after_validation_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    trainer = _trainer(continuous=True)
    trainer.config.data = {}
    error = RuntimeError("validation failed")

    def fail_validation(agent_loop_manager: Mock) -> None:
        trainer._start_profiling()
        trainer.on_sample_end()
        trainer._stop_profiling()
        assert trainer._profile_window_active
        raise error

    monkeypatch.setattr(trainer, "_fit", fail_validation)
    with pytest.raises(RuntimeError) as raised:
        trainer.fit(Mock())
    assert raised.value is error
    trainer.actor_rollout_wg.stop_profile.assert_called_once_with(run_command=False)
    trainer.llm_server_manager.stop_profile.remote.assert_called_once_with()
    assert not trainer._has_active_profile_targets()


def test_exhausted_step_skips_finish_command(monkeypatch: pytest.MonkeyPatch) -> None:
    trainer = _trainer()
    trainer.config.global_profiler.steps = [1]
    trainer.config.data = {"train_batch_size": 1}
    trainer.parameter_sync_step = 1
    monkeypatch.setattr(trainer, "prepare_step", Mock(return_value=None))
    monkeypatch.setattr(trainer, "_step_once", Mock(side_effect=DataLoaderExhausted))
    while True:
        trainer._start_profiling()
        try:
            trainer.step({}, {})
        except DataLoaderExhausted:
            break
        finally:
            trainer._stop_profiling()
        pytest.fail("Expected DataLoaderExhausted")

    trainer.actor_rollout_wg.stop_profile.assert_called_once_with(run_command=False)
    trainer.llm_server_manager.stop_profile.remote.assert_called_once_with()
    assert not trainer.prev_step_profile and not trainer._has_active_profile_targets()
