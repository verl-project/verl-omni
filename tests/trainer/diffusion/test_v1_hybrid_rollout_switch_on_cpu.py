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
"""CPU tests for the diffusion ``separate_async`` once-per-step hybrid rollout switching.

The hybrid replicas share GPUs with the actor. Lending them to generation costs a
naive weight sync plus a resume, and reclaiming them costs an abort plus a sleep.
Both pools live on one rollout manager actor: the trainer drives them through the
pool RPCs (``disable_pool`` closes routing, aborts and sleeps; ``enable_pool`` routes
again). These tests pin one round trip per global step and the diffusion-specific
order: hybrid replicas join the balancer only after the naive sync has resumed them.
"""

from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
from omegaconf import OmegaConf
from transfer_queue import KVBatchMeta
from verl.trainer.config import HybridRolloutSwitchConfig
from verl.utils.misc.config import omega_conf_to_dataclass
from verl.workers.rollout.llm_server import LLMServerManager

import verl_omni.trainer.diffusion.v1.trainer_base as trainer_base
import verl_omni.trainer.diffusion.v1.trainer_separate_async as trainer_module
from verl_omni.trainer.diffusion.v1.trainer_base import PolicyGradientDiffusionTrainerV1
from verl_omni.trainer.diffusion.v1.trainer_separate_async import (
    HybridEngineMode,
    PolicyGradientDiffusionTrainerV1SeparateAsync,
)


class _RecordingCheckpointManager:
    def __init__(self, name: str, events: list[str]):
        self.name = name
        self.events = events
        self.update_calls: list[int] = []
        self.resume_calls = 0
        self.abort_calls = 0
        self.wait_calls = 0
        self.reject_requests: list[bool] = []
        self.sleep_calls = 0
        self.wake_calls = 0

    def update_weights(self, global_steps: int):
        self.events.append(f"{self.name}_update")
        self.update_calls.append(global_steps)
        return {}

    def wait_for_weight_update(self):
        self.events.append(f"{self.name}_wait")
        self.wait_calls += 1

    def resume_generation_replicas(self):
        self.events.append(f"{self.name}_resume")
        self.resume_calls += 1

    def abort_replicas(self, reject_request: bool = False):
        self.events.append(f"{self.name}_abort")
        self.abort_calls += 1
        self.reject_requests.append(reject_request)

    def sleep_replicas(self):
        self.events.append(f"{self.name}_sleep")
        self.sleep_calls += 1

    def wake_up_replicas(self):
        self.events.append(f"{self.name}_wake")
        self.wake_calls += 1


class _RecordingStreamingDataloader:
    """Actor-handle fake: the trainer calls ``count_sampleable``/``wait_sampleable`` through ``.remote``."""

    poll_interval = 1.0

    def __init__(self, eviction_metrics: dict | None = None, sampleable_count: int = 0):
        self.wait_calls: list[int] = []
        self.count_calls = 0
        self.eviction_metrics = eviction_metrics or {}
        self.sampleable_count = sampleable_count
        self.wait_sampleable = SimpleNamespace(remote=self._wait_sampleable)
        self.count_sampleable = SimpleNamespace(remote=self._count_sampleable)

    def _wait_sampleable(self, global_steps: int, target_count: int) -> dict:
        del global_steps
        self.wait_calls.append(target_count)
        return dict(self.eviction_metrics)

    def _count_sampleable(self, global_steps: int) -> int:
        del global_steps
        self.count_calls += 1
        return self.sampleable_count


@pytest.fixture(autouse=True)
def _ray_get_returns_the_rpc_result(monkeypatch):
    """The pool and data-actor fakes return plain values; the trainer's ``ray.get`` passes them through."""
    monkeypatch.setattr(trainer_module.ray, "get", lambda value, **kwargs: value)


class _RecordingLLMServerManager:
    """Actor-handle fake for the one-manager pool model: pool RPCs are recorded in call order."""

    def __init__(self, events: list[str], pool_calls: list[tuple[str, Any]]):
        self.events = events
        self.pool_calls = pool_calls
        self.init_hybrid_pool = SimpleNamespace(remote=self._init_hybrid_pool)
        self.init_standalone_pool = SimpleNamespace(remote=self._init_standalone_pool)
        self.enable_pool = SimpleNamespace(remote=self._enable_pool)
        self.disable_pool = SimpleNamespace(remote=self._disable_pool)
        self.clear_sticky_cache = SimpleNamespace(remote=self._clear_sticky_cache)

    def _init_hybrid_pool(self, **kwargs):
        self.pool_calls.append(("init_hybrid_pool", kwargs))
        return 0

    def _init_standalone_pool(self, **kwargs):
        self.pool_calls.append(("init_standalone_pool", kwargs))
        return 0

    def _disable_pool(self, name: str) -> None:
        self.pool_calls.append(("disable_pool", name))
        self.events.append(f"disable_{name}")

    def _enable_pool(self, name: str, clear_sticky_cache: bool = False) -> None:
        del clear_sticky_cache
        self.pool_calls.append(("enable_pool", name))
        self.events.append(f"enable_{name}")

    def _clear_sticky_cache(self) -> dict:
        self.pool_calls.append(("clear_sticky_cache", {}))
        self.events.append("clear")
        return {"cleared_entries": 7}


def _trainer(
    *,
    enable_switch: bool = True,
    switch_threshold_ratio: float = 0.25,
    adaptive_switch_threshold: bool = False,
    train_batch_size: int = 64,
    parameter_sync_step: int = 4,
    global_steps: int = 1,
    total_training_steps: int = 3,
    eviction_metrics: dict | None = None,
    sampleable_count: int = 0,
) -> PolicyGradientDiffusionTrainerV1SeparateAsync:
    trainer = object.__new__(PolicyGradientDiffusionTrainerV1SeparateAsync)
    trainer.config = OmegaConf.create(
        {
            "data": {"train_batch_size": train_batch_size},
            "trainer": {"nnodes": 2, "n_gpus_per_node": 8},
            "actor_rollout_ref": {
                "rollout": {
                    "nnodes": 2,
                    "n_gpus_per_node": 8,
                    "disaggregation": {"enabled": False},
                }
            },
        }
    )
    trainer.parameter_sync_step = parameter_sync_step
    trainer.replay_poll_interval = 1.0
    trainer._resume_checkpoint_dir = None
    trainer.sync_compatible = False
    trainer._standalone_paused = False
    trainer.global_steps = global_steps
    trainer.total_training_steps = total_training_steps
    trainer.curr_step_profile = False
    trainer.timing_raw = {}
    trainer.current_mode = HybridEngineMode.ROLLOUT
    trainer.streaming_dataloader = _RecordingStreamingDataloader(eviction_metrics, sampleable_count)
    trainer.events: list[str] = []
    trainer.checkpoint_manager = _RecordingCheckpointManager("hybrid", trainer.events)
    trainer.standalone_checkpoint_manager = _RecordingCheckpointManager("standalone", trainer.events)
    trainer.pool_calls: list[tuple[str, Any]] = []
    trainer.llm_server_manager = _RecordingLLMServerManager(trainer.events, trainer.pool_calls)
    trainer.hybrid_rollout_config = HybridRolloutSwitchConfig(
        enable_switch=enable_switch,
        switch_threshold_ratio=switch_threshold_ratio,
        adaptive_switch_threshold=adaptive_switch_threshold,
        switch_threshold_step_up=0.05,
        switch_threshold_step_down=0.025,
        switch_threshold_release_steps=2,
        switch_cost_window_size=3,
    )
    if enable_switch:
        trainer._init_hybrid_rollout_state()
    return trainer


def _construct_trainer(
    monkeypatch,
    *,
    enable_switch: bool = True,
    disaggregation: bool = False,
    sync_compatible: bool = False,
):
    config = OmegaConf.create(
        {
            "data": {"train_batch_size": 64},
            "actor_rollout_ref": {
                "actor": {"ppo_mini_batch_size": 16},
                "rollout": {
                    "nnodes": 1,
                    "n_gpus_per_node": 8,
                    "checkpoint_engine": {"backend": "nccl"},
                    "disaggregation": {"enabled": disaggregation},
                },
            },
            "trainer": {
                "nnodes": 1,
                "n_gpus_per_node": 8,
                "v1": {
                    "trainer_mode": "separate_async",
                    "sampler": {},
                    "separate_async": {
                        "parameter_sync_step": 4,
                        "sync_compatible": sync_compatible,
                        "hybrid_rollout": {
                            "_target_": "verl.trainer.config.HybridRolloutSwitchConfig",
                            "enable_switch": enable_switch,
                        },
                    },
                },
            },
        }
    )

    def mock_base_init(trainer, trainer_config):
        trainer.config = trainer_config
        trainer.streaming_dataloader = _RecordingStreamingDataloader()

    monkeypatch.setattr(PolicyGradientDiffusionTrainerV1, "__init__", mock_base_init)
    return PolicyGradientDiffusionTrainerV1SeparateAsync(config)


def _run_step(trainer: PolicyGradientDiffusionTrainerV1SeparateAsync, *, sample_wait_seconds: float) -> None:
    """Drive one global step's hooks, with the mini-batches blocked for the given total."""
    trainer.on_step_begin()
    trainer._wait_for_sampleable_and_switch()
    trainer._step_sample_wait_seconds = sample_wait_seconds
    trainer.on_step_end()


def test_hybrid_rollout_switch_config_target_instantiates_dataclass():
    config = OmegaConf.create(
        {
            "_target_": "verl.trainer.config.HybridRolloutSwitchConfig",
            "switch_threshold_ratio": 0.25,
        }
    )

    switch_config = omega_conf_to_dataclass(config)

    assert isinstance(switch_config, HybridRolloutSwitchConfig)
    assert switch_config.switch_threshold_ratio == 0.25


def test_diffusion_trainer_yaml_declares_upstream_hybrid_rollout_defaults():
    from hydra import compose, initialize_config_module

    with initialize_config_module(config_module="verl_omni.trainer.config", version_base=None):
        config = compose(
            config_name="diffusion_trainer",
            overrides=["trainer.v1.separate_async.hybrid_rollout.enable_switch=true"],
        )

    switch_config = omega_conf_to_dataclass(config.trainer.v1.separate_async.hybrid_rollout)

    assert isinstance(switch_config, HybridRolloutSwitchConfig)
    assert switch_config.enable_switch is True
    defaults = HybridRolloutSwitchConfig()
    for field in (
        "switch_threshold_ratio",
        "adaptive_switch_threshold",
        "switch_threshold_step_up",
        "switch_threshold_step_down",
        "switch_threshold_release_steps",
        "switch_cost_window_size",
    ):
        assert getattr(switch_config, field) == getattr(defaults, field), field


@pytest.mark.parametrize(
    ("rollout_options", "separate_async_options", "expected_pause_mode"),
    [
        ({}, {}, "keep"),
        ({"step_execution": True}, {}, "abort"),
        ({"step_execution": False, "engine_kwargs": {"vllm_omni": {"step_execution": True}}}, {}, "abort"),
        ({"step_execution": False, "engine_kwargs": {"vllm_omni": {"step-execution": True}}}, {}, "abort"),
        ({"step_execution": False, "engine_kwargs": {"vllm_omni": {"streaming_output": True}}}, {}, "abort"),
        ({}, {"sync_compatible": True}, "abort"),
    ],
)
def test_setup_creates_both_pools_on_one_manager_and_leaves_hybrid_in_rollout_mode(
    monkeypatch: pytest.MonkeyPatch,
    rollout_options: dict[str, Any],
    separate_async_options: dict[str, bool],
    expected_pause_mode: str,
) -> None:
    trainer = object.__new__(PolicyGradientDiffusionTrainerV1SeparateAsync)
    events: list[str] = []
    trainer.config = OmegaConf.create(
        {
            "actor_rollout_ref": {"rollout": {"checkpoint_engine": {"backend": "nccl"}, **rollout_options}},
            "trainer": {"v1": {"separate_async": separate_async_options}},
        }
    )
    trainer.actor_rollout_wg = SimpleNamespace(workers=[object()] * 4)
    trainer.hybrid_rollout_config = HybridRolloutSwitchConfig(enable_switch=False)
    trainer.pool_calls = []
    manager = _RecordingLLMServerManager(events, trainer.pool_calls)
    monkeypatch.setattr(PolicyGradientDiffusionTrainerV1, "_setup", lambda self: events.append("base_setup"))
    monkeypatch.setattr(trainer_module, "omega_conf_to_dataclass", lambda cfg: SimpleNamespace(**cfg))
    # Four training workers at one rank per replica leave ranks 0-3 to the hybrid pool.
    monkeypatch.setattr(trainer_module.LLMServerManager, "replica_world_size", staticmethod(lambda rollout_config: 1))
    checkpoint_manager = Mock()
    monkeypatch.setattr(trainer_module, "OmniCheckpointEngineManager", checkpoint_manager)
    # The base _setup (patched above) is what creates the manager; hand the fake over directly.
    trainer.llm_server_manager = manager

    trainer._setup()

    assert events == ["base_setup"]
    assert trainer.llm_server_manager is manager
    assert trainer.current_mode == HybridEngineMode.ROLLOUT
    assert not hasattr(trainer, "standalone_server_manager")
    assert not hasattr(trainer, "_colocated_slept")
    assert checkpoint_manager.call_args.kwargs["pause_mode"] == expected_pause_mode
    # The standalone pool is requested on the same manager after the four hybrid ranks, and nothing
    # is disabled at setup: on_init_end syncs weights into the awake hybrid replicas.
    pool_calls = dict(trainer.pool_calls)
    assert set(pool_calls) == {"init_standalone_pool"}
    assert pool_calls["init_standalone_pool"]["start_rank"] == 4
    assert pool_calls["init_standalone_pool"]["config"] is not trainer.config


def test_setup_applies_standalone_memory_budget_to_a_config_copy(monkeypatch):
    trainer = object.__new__(PolicyGradientDiffusionTrainerV1SeparateAsync)
    events: list[str] = []
    trainer.config = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "rollout": {
                    "checkpoint_engine": {"backend": "nccl"},
                    "gpu_memory_utilization": 0.4,
                    "standalone_gpu_memory_utilization": 0.85,
                }
            },
            "trainer": {"v1": {"separate_async": {"sync_compatible": False}}},
        }
    )
    trainer.actor_rollout_wg = SimpleNamespace(workers=[object()] * 4)
    trainer.hybrid_rollout_config = HybridRolloutSwitchConfig(enable_switch=False)
    trainer.pool_calls = []
    manager = _RecordingLLMServerManager(events, trainer.pool_calls)
    monkeypatch.setattr(PolicyGradientDiffusionTrainerV1, "_setup", lambda self: events.append("base_setup"))
    monkeypatch.setattr(trainer_module, "omega_conf_to_dataclass", lambda cfg: SimpleNamespace(**cfg))
    monkeypatch.setattr(trainer_module.LLMServerManager, "replica_world_size", staticmethod(lambda rollout_config: 2))
    monkeypatch.setattr(
        trainer_module,
        "OmniCheckpointEngineManager",
        lambda **kwargs: SimpleNamespace(backend=kwargs["config"].backend),
    )
    trainer.llm_server_manager = manager

    trainer._setup()

    # Standalone replicas have dedicated GPUs: their pool gets its own memory budget on a config
    # deepcopy, leaving the trainer's config unmutated; two ranks per replica leave start_rank 2.
    standalone_pool = dict(trainer.pool_calls)["init_standalone_pool"]
    standalone_rollout = standalone_pool["config"].actor_rollout_ref.rollout
    assert standalone_rollout.gpu_memory_utilization == 0.85
    assert standalone_pool["start_rank"] == 2
    assert trainer.config.actor_rollout_ref.rollout.gpu_memory_utilization == 0.4


def test_reclaim_disables_the_hybrid_pool_once():
    trainer = _trainer(enable_switch=False)

    trainer.on_step_begin()

    # disable_pool removes routing, aborts with reject_request=True and sleeps; the checkpoint manager
    # is not asked to abort or sleep again.
    assert trainer.pool_calls == [("disable_pool", LLMServerManager.HYBRID_POOL)]
    assert trainer.checkpoint_manager.abort_calls == 0
    assert trainer.checkpoint_manager.sleep_calls == 0


def test_disabled_switch_first_step_reclaims_hybrid_without_waiting():
    trainer = _trainer(enable_switch=False)

    trainer.on_step_begin()

    assert trainer.current_mode == HybridEngineMode.TRAINER
    assert trainer.events == ["disable_hybrid"]
    assert trainer.streaming_dataloader.wait_calls == []
    assert trainer.streaming_dataloader.count_calls == 0
    assert trainer.timing_raw["switch_to_trainer"] >= 0.0
    assert "switch_wait" not in trainer.timing_raw
    assert trainer._wait_for_sampleable_and_switch() == {}

    trainer.on_step_end()
    assert trainer.current_mode == HybridEngineMode.TRAINER
    assert trainer.checkpoint_manager.update_calls == []
    assert trainer._pending_sync_metrics == {}

    trainer.on_step_begin()
    assert trainer.pool_calls == [("disable_pool", LLMServerManager.HYBRID_POOL)]


@pytest.mark.parametrize("enable_switch", [False, True])
def test_fit_reclaims_hybrid_before_the_data_actor_resumes_dispatch(monkeypatch, enable_switch):
    """Warmup and re-issued prompts are dispatched by the data actor's ``load_checkpoint``."""
    trainer = _trainer(enable_switch=enable_switch)
    trainer.config.trainer.update(
        {"project_name": "p", "experiment_name": "e", "logger": "console", "val_before_train": False, "total_epochs": 1}
    )
    trainer.config.global_profiler = {"steps": None}
    trainer.steps_per_epoch = 1
    trainer.total_training_steps = 0  # the training loop is skipped; only the entry hooks run
    trainer._training_watchdog = None
    trainer.streaming_dataloader = SimpleNamespace(
        load_checkpoint=SimpleNamespace(remote=lambda *args: trainer.events.append("load_checkpoint") or {})
    )
    for name in ("_shutdown_dump_executor", "_shutdown_dataloaders", "_cleanup_active_profiling"):
        monkeypatch.setattr(trainer, name, lambda: None)
    monkeypatch.setattr(trainer_base, "Tracking", lambda **kwargs: SimpleNamespace(log=lambda **kwargs: None))
    monkeypatch.setattr(trainer_base, "ValidationGenerationsLogger", lambda **kwargs: None)
    monkeypatch.setattr(trainer_base, "init_skip_manager", lambda config: None)
    monkeypatch.setattr(trainer_base.SkipManager, "set_step", lambda step: None)
    monkeypatch.setattr(trainer_base, "log_skip_summary", lambda *args: None)

    trainer.fit(trainer.streaming_dataloader)

    # on_train_end only waits for the standalone weight sync.
    if enable_switch:
        assert trainer.events == ["load_checkpoint", "standalone_wait"]
        assert trainer.current_mode == HybridEngineMode.ROLLOUT
    else:
        assert trainer.events == ["disable_hybrid", "load_checkpoint", "standalone_wait"]
        assert trainer.current_mode == HybridEngineMode.TRAINER


def test_enabled_switch_keeps_hybrid_lent_through_on_train_begin():
    trainer = _trainer()

    trainer.on_train_begin()

    assert trainer.events == []
    assert trainer.pool_calls == []
    assert trainer.current_mode == HybridEngineMode.ROLLOUT


def test_step_lends_the_engine_out_and_reclaims_it_exactly_once():
    trainer = _trainer()
    trainer.current_mode = HybridEngineMode.TRAINER

    # Weight sync ends the previous step by lending the engine to the next one's generation.
    trainer.on_step_end()
    assert trainer.current_mode == HybridEngineMode.ROLLOUT
    assert trainer.standalone_checkpoint_manager.update_calls == [1]
    assert trainer.checkpoint_manager.update_calls == [1]
    assert trainer.checkpoint_manager.resume_calls == 1
    assert trainer.checkpoint_manager.wake_calls == 0
    # Hybrid replicas join the balancer only after the naive sync has resumed them.
    assert trainer.events == ["standalone_update", "hybrid_update", "hybrid_resume", "enable_hybrid", "clear"]
    assert trainer.timing_raw["switch_to_rollout"] >= 0.0
    assert len(trainer._to_rollout_costs) == 1
    assert "separate_async/decision/per_sample_time_seconds" not in trainer._pending_sync_metrics
    assert "separate_async/decision/effective_switch_cost_seconds" not in trainer._pending_sync_metrics

    trainer.on_step_begin()
    trainer._wait_for_sampleable_and_switch()
    assert trainer.current_mode == HybridEngineMode.TRAINER
    assert trainer.streaming_dataloader.wait_calls == [16]
    # Reclaiming is one pool RPC; the checkpoint manager neither aborts nor sleeps on top of it.
    assert trainer.checkpoint_manager.abort_calls == 0
    assert trainer.checkpoint_manager.sleep_calls == 0
    assert trainer.pool_calls == [
        ("enable_pool", "hybrid"),
        ("clear_sticky_cache", {}),
        ("disable_pool", "hybrid"),
    ]
    assert trainer.timing_raw["switch_to_trainer"] >= 0.0
    assert len(trainer._to_trainer_costs) == 1

    # Later mini-batches run through the sample hooks, which must not switch again.
    for _ in range(3):
        trainer.on_sample_begin()
        trainer.on_sample_end()
    assert trainer.checkpoint_manager.sleep_calls == 0
    assert trainer.pool_calls == [("enable_pool", "hybrid"), ("clear_sticky_cache", {}), ("disable_pool", "hybrid")]


def test_switch_to_rollout_timing_covers_sync_resume_and_registration(monkeypatch):
    @contextmanager
    def recording_timer(name, timing_raw, **_kwargs):
        yield
        timing_raw[name] = timing_raw.get(name, 0.0) + 1.0

    monkeypatch.setattr(trainer_module, "marked_timer", recording_timer)
    trainer = _trainer()
    trainer.current_mode = HybridEngineMode.TRAINER

    trainer.on_step_end()

    assert trainer.timing_raw["switch_to_rollout"] == 1.0
    assert trainer.timing_raw["update_weights"] == 1.0
    assert trainer._to_rollout_costs[0] >= 0.0


def test_step_begin_reclaims_hybrid_before_sampling_when_inventory_is_ready():
    trainer = _trainer(sampleable_count=16)

    trainer.on_step_begin()

    assert trainer.current_mode == HybridEngineMode.TRAINER
    assert trainer.streaming_dataloader.count_calls == 1
    assert trainer.streaming_dataloader.wait_calls == []
    assert trainer.pool_calls == [("disable_pool", "hybrid")]
    assert trainer.timing_raw["switch_wait"] == 0.0
    assert trainer.timing_raw["switch_to_trainer"] >= 0.0
    assert trainer._wait_for_sampleable_and_switch() == {}


@pytest.mark.parametrize("initial_count", [0, 16])
def test_reclaim_covers_only_the_first_sample(initial_count):
    trainer = _trainer(sampleable_count=initial_count)
    loader = trainer.streaming_dataloader
    loader.sample_after_reclaim = SimpleNamespace(remote=lambda *args: ("first", {}, 16))
    loader.sample = SimpleNamespace(remote=lambda *args: ("next", {}, 16))

    trainer.on_step_begin()
    loader.sampleable_count = 16
    trainer.prepare_step()
    assert loader.wait_calls == ([16] if initial_count == 0 else [])

    trainer.on_sample_begin()
    batch, _ = trainer._sample_replay(partition_id="train", batch_size=16)
    trainer.on_sample_end()
    assert batch == "first"
    assert loader.count_calls == 1
    assert trainer._step_wait_samples == 0

    # Teacher warm-up can sample twice within the same local trigger.
    loader.sampleable_count = 3
    trainer.on_sample_begin()
    batch, _ = trainer._sample_replay(partition_id="train", batch_size=16)
    trainer.on_sample_end()
    assert batch == "next"
    assert loader.count_calls == 2
    assert trainer._step_wait_samples == 13


def test_switch_without_a_sampleability_check_still_counts_the_shortfall():
    trainer = _trainer(sampleable_count=5)
    trainer._timed_switch_to_trainer()
    trainer.on_sample_begin()
    trainer.on_sample_end()
    assert trainer._step_wait_samples == 11


def test_step_without_reclaim_counts_first_sample_even_after_an_interrupted_step():
    trainer = _trainer(sampleable_count=16)
    trainer.on_step_begin()
    assert trainer.current_mode == HybridEngineMode.TRAINER

    trainer.streaming_dataloader.sampleable_count = 5
    trainer.on_step_begin()
    trainer.on_sample_begin()
    trainer.on_sample_end()
    assert trainer._step_wait_samples == 11


def test_wait_for_sampleable_is_a_noop_once_the_engine_is_training():
    trainer = _trainer()
    trainer.current_mode = HybridEngineMode.TRAINER

    assert trainer._wait_for_sampleable_and_switch() == {}
    assert trainer.streaming_dataloader.wait_calls == []
    assert trainer.pool_calls == []


def test_prepare_step_waits_for_sampleable_before_reclaiming():
    metrics = {"training/off_policy/evicted_samples": 3}
    trainer = _trainer(eviction_metrics=metrics)

    trainer.on_step_begin()
    assert trainer.prepare_step() == metrics
    # The data actor refills on sample; the trainer only waits for the threshold, then reclaims.
    assert trainer.events == ["disable_hybrid"]
    assert "feed" not in trainer.timing_raw
    assert trainer.timing_raw["switch_wait"] >= 0.0


def test_base_step_merges_prepare_metrics_into_the_step():
    trainer = object.__new__(PolicyGradientDiffusionTrainerV1SeparateAsync)
    trainer.config = OmegaConf.create({"data": {"train_batch_size": 4}})
    trainer.parameter_sync_step = 2
    trainer.sync_compatible = False
    trainer.timing_raw = {}
    events = []
    trainer.prepare_step = lambda: (events.append("prepare"), {"training/rollout_failure/evicted_groups": 2})[1]

    def step_once(iter_metrics, timing_raw, sample_batch_size):
        del timing_raw, sample_batch_size
        events.append(f"train_{trainer.local_trigger_step}")
        iter_metrics["training/rollout_failure/evicted_groups"] = 1
        return KVBatchMeta(partition_id="train", keys=[f"s-{trainer.local_trigger_step}"], tags=[{}])

    trainer._step_once = step_once
    metrics = {}
    PolicyGradientDiffusionTrainerV1.step(trainer, metrics, trainer.timing_raw)

    assert events == ["prepare", "train_0", "train_1"]
    assert metrics["training/rollout_failure/evicted_groups"] == 4


def test_last_step_does_not_lend_the_engine_out():
    trainer = _trainer(global_steps=3, total_training_steps=3)
    trainer.current_mode = HybridEngineMode.TRAINER

    trainer.on_step_end()

    assert trainer.current_mode == HybridEngineMode.TRAINER
    assert trainer.standalone_checkpoint_manager.update_calls == [3]
    assert trainer.checkpoint_manager.update_calls == []


def test_inventory_gate_skips_lending_when_the_target_is_already_buffered():
    trainer = _trainer(sampleable_count=16)
    trainer.current_mode = HybridEngineMode.TRAINER

    trainer.on_step_begin()
    trainer.on_step_end()

    assert trainer.checkpoint_manager.update_calls == []
    assert trainer.pool_calls == []
    assert trainer.timing_raw["switch_wait"] == 0.0
    assert trainer._pending_sync_metrics["separate_async/decision/remaining"] == 0.0
    assert trainer._pending_sync_metrics["separate_async/decision/should_switch_to_rollout"] == 0.0


def test_inventory_is_counted_after_the_standalone_sync():
    trainer = _trainer(sampleable_count=0)
    trainer.current_mode = HybridEngineMode.TRAINER
    standalone_update = trainer.standalone_checkpoint_manager.update_weights

    def update_weights(global_steps):
        # The standalone batch in flight at step end lands while the weights sync.
        trainer.streaming_dataloader.sampleable_count = 16
        return standalone_update(global_steps)

    trainer.standalone_checkpoint_manager.update_weights = update_weights

    trainer.on_step_begin()
    trainer.on_step_end()

    assert trainer.events == ["standalone_update"]
    assert trainer._pending_sync_metrics["separate_async/decision/sampleable_count"] == 16.0
    assert trainer._pending_sync_metrics["separate_async/decision/should_switch_to_rollout"] == 0.0


def test_cost_gate_skips_lending_when_the_remaining_work_is_cheaper_to_fill_on_standalone():
    trainer = _trainer(sampleable_count=15)
    trainer.current_mode = HybridEngineMode.TRAINER
    trainer._wait_seconds = 2.0
    trainer._wait_samples = 1
    trainer._to_rollout_costs.append(3.0)
    trainer._to_trainer_costs.append(4.0)

    trainer.on_step_end()

    assert trainer.checkpoint_manager.update_calls == []
    assert trainer._scaling_factor == 2.0
    assert trainer._pending_sync_metrics["separate_async/decision/remaining"] == 1.0
    assert trainer._pending_sync_metrics["separate_async/decision/per_sample_time_seconds"] == 2.0
    assert trainer._pending_sync_metrics["separate_async/decision/effective_switch_cost_seconds"] == 7.0
    # benefit = remaining * per_sample_time * (1 - 1/scaling_factor) = 1 * 2.0 * 0.5 = 1.0 < 7.0
    assert trainer._pending_sync_metrics["separate_async/decision/should_switch_to_rollout"] == 0.0


def test_cost_gate_lends_when_the_remaining_work_is_more_expensive_than_the_switch():
    trainer = _trainer(sampleable_count=15)
    trainer.current_mode = HybridEngineMode.TRAINER
    trainer._wait_seconds = 16.0
    trainer._wait_samples = 1
    trainer._to_rollout_costs.append(3.0)
    trainer._to_trainer_costs.append(4.0)

    trainer.on_step_end()

    assert trainer.checkpoint_manager.update_calls == [1]
    assert trainer._pending_sync_metrics["separate_async/decision/should_switch_to_rollout"] == 1.0


def test_switch_cost_window_forgets_cold_start():
    trainer = _trainer()
    trainer._to_rollout_costs.extend([100.0, 2.0, 4.0, 6.0])
    trainer._to_trainer_costs.extend([50.0, 1.0, 3.0, 5.0])

    assert trainer._effective_switch_cost() == pytest.approx(7.0)


@pytest.mark.parametrize(
    ("ratio", "parameter_sync_step", "expected"),
    [
        (0.5, 4, 32),
        (1.0, 4, 64),
        (0.01, 4, 16),
        (0.25, 1, 64),
    ],
)
def test_threshold_is_clamped_to_between_one_mini_batch_and_the_batch(ratio, parameter_sync_step, expected):
    trainer = _trainer(switch_threshold_ratio=ratio, parameter_sync_step=parameter_sync_step)

    assert trainer._switch_threshold() == expected


@pytest.mark.parametrize("ratio", [0.0, -0.1, 1.5])
def test_switching_rejects_a_ratio_outside_the_unit_interval(ratio):
    with pytest.raises(ValueError, match="switch_threshold_ratio"):
        _trainer(switch_threshold_ratio=ratio)


def test_switching_rejects_rollout_disaggregation(monkeypatch):
    with pytest.raises(ValueError, match="does not support rollout disaggregation"):
        _construct_trainer(monkeypatch, disaggregation=True)


def test_switching_rejects_sync_compatible(monkeypatch):
    with pytest.raises(AssertionError, match="sync_compatible"):
        _construct_trainer(monkeypatch, sync_compatible=True)


def test_disabled_switching_does_not_initialize_policy_state(monkeypatch):
    trainer = _construct_trainer(monkeypatch, enable_switch=False)

    assert trainer.hybrid_rollout_config.enable_switch is False
    assert not hasattr(trainer, "_to_rollout_costs")


def test_enabled_switching_initializes_policy_state(monkeypatch):
    trainer = _construct_trainer(monkeypatch)

    assert trainer.hybrid_rollout_config.enable_switch is True
    assert trainer._scaling_factor == 2.0
    assert trainer._to_rollout_costs.maxlen == 3


def test_validation_lends_the_engine_and_leaves_it_for_the_next_step():
    trainer = _trainer(enable_switch=False)
    trainer.current_mode = HybridEngineMode.TRAINER

    trainer.on_validate_begin()
    assert trainer.current_mode == HybridEngineMode.ROLLOUT
    assert trainer.events == ["hybrid_update", "hybrid_resume", "enable_hybrid", "standalone_wait"]
    assert trainer.checkpoint_manager.wake_calls == 0

    trainer.on_validate_end()
    assert trainer.current_mode == HybridEngineMode.ROLLOUT
    assert trainer.events == ["hybrid_update", "hybrid_resume", "enable_hybrid", "standalone_wait"]

    trainer.on_step_begin()
    assert trainer.current_mode == HybridEngineMode.TRAINER
    assert trainer.events[4:] == ["disable_hybrid"]


def test_validation_does_not_switch_when_already_in_rollout_mode():
    trainer = _trainer(enable_switch=False)

    trainer.on_validate_begin()

    assert trainer.events == ["standalone_wait"]
    assert trainer.current_mode == HybridEngineMode.ROLLOUT


def test_switch_failures_propagate_without_marking_the_new_mode():
    trainer = _trainer()

    def failing_disable(name):
        raise RuntimeError("disable failed")

    trainer.llm_server_manager.disable_pool = SimpleNamespace(remote=failing_disable)
    with pytest.raises(RuntimeError, match="disable failed"):
        trainer.switch_to_trainer()
    assert trainer.current_mode == HybridEngineMode.ROLLOUT

    trainer = _trainer()
    trainer.current_mode = HybridEngineMode.TRAINER

    def failing_update(global_steps):
        raise RuntimeError("sync failed")

    trainer.checkpoint_manager.update_weights = failing_update
    with pytest.raises(RuntimeError, match="sync failed"):
        trainer.switch_to_rollout()
    assert trainer.current_mode == HybridEngineMode.TRAINER
    assert trainer.pool_calls == []


def test_step_end_metrics_are_consumed_once():
    trainer = _trainer(sampleable_count=16)
    trainer.current_mode = HybridEngineMode.TRAINER
    trainer.standalone_checkpoint_manager.update_weights = lambda global_steps: {"sync/changed_ratio": 0.5}

    trainer.on_step_begin()
    trainer.on_step_end()
    metrics = trainer._consume_sync_metrics()

    assert metrics["sync/changed_ratio"] == 0.5
    assert metrics["separate_async/switch/threshold_ratio"] == 0.25
    assert trainer._consume_sync_metrics() == {}


def test_throughput_gpus_include_standalone_rollout():
    trainer = _trainer()
    trainer.resource_pool_manager = SimpleNamespace(get_n_gpus=lambda: 16)

    assert trainer._get_n_gpus_for_throughput() == 32
    assert PolicyGradientDiffusionTrainerV1._get_n_gpus_for_throughput(trainer) == 16


def test_adaptive_threshold_increases_after_trainer_idle():
    trainer = _trainer(adaptive_switch_threshold=True, switch_threshold_ratio=0.5)

    ratios = []
    for _ in range(3):
        _run_step(trainer, sample_wait_seconds=2.0)
        ratios.append(trainer._switch_threshold_ratio)

    assert ratios == pytest.approx([0.5, 0.55, 0.6])


def test_adaptive_threshold_decreases_after_calm_release_interval():
    trainer = _trainer(adaptive_switch_threshold=True, switch_threshold_ratio=0.5)

    ratios = []
    for _ in range(4):
        _run_step(trainer, sample_wait_seconds=0.0)
        ratios.append(trainer._switch_threshold_ratio)

    assert ratios == pytest.approx([0.5, 0.475, 0.45, 0.425])


def test_threshold_direction_change_resets_hysteresis():
    trainer = _trainer(adaptive_switch_threshold=True, switch_threshold_ratio=0.5)

    for _ in range(3):
        _run_step(trainer, sample_wait_seconds=0.0)
    _run_step(trainer, sample_wait_seconds=2.0)
    _run_step(trainer, sample_wait_seconds=0.0)

    assert trainer._switch_threshold_ratio == pytest.approx(0.45)


def test_alternating_idle_and_calm_does_not_move_threshold():
    trainer = _trainer(adaptive_switch_threshold=True, switch_threshold_ratio=0.5)

    for sample_wait_seconds in [2.0, 0.0] * 4:
        _run_step(trainer, sample_wait_seconds=sample_wait_seconds)

    assert trainer._switch_threshold_ratio == pytest.approx(0.5)


def test_trainer_idle_is_reported():
    trainer = _trainer(switch_threshold_ratio=0.5)

    _run_step(trainer, sample_wait_seconds=2.0)

    assert trainer._pending_sync_metrics["separate_async/switch/idle"] == 1.0
    assert trainer._step_threshold == 32
    assert trainer._step_sample_wait_seconds == pytest.approx(2.0)
    assert trainer._switch_threshold_ratio == pytest.approx(0.5)
