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
"""CPU test for the colocated reward-model step of the v1 diffusion trainer."""

import os
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf, open_dict
from transfer_queue import KVBatchMeta
from verl import DataProto
from verl.trainer.utils.skip import SkipManager
from verl.utils.tensor import tensordict_utils as tu
from verl.workers.rollout.llm_server import LLMServerManager

import verl_omni
from verl_omni.trainer.diffusion.v1 import trainer_colocate_async as module
from verl_omni.trainer.diffusion.v1.streaming_dataloader import (
    DiffusionStreamingDataloaderAsync,
    resolve_watermark_batches,
)
from verl_omni.trainer.diffusion.v1.trainer_colocate_async import PolicyGradientDiffusionTrainerV1ColocateAsync
from verl_omni.workers.rollout.diffusion_llm_server import (
    DEFAULT_REQUEST_TIMEOUT_S,
    DiffusionWholeSampleRetryLLMServerClient,
)

CONFIG_DIR = os.path.join(os.path.dirname(os.path.abspath(verl_omni.__file__)), "trainer", "config")


def compose_cfg(overrides):
    with initialize_config_dir(config_dir=CONFIG_DIR, version_base=None):
        return compose(config_name="diffusion_trainer", overrides=overrides)


class _Stop(Exception):
    pass


def _remote(fn):
    return SimpleNamespace(remote=fn)


class _PoolEngines:
    """Engines of one pool: whether the balancer routes to them, they sleep and their generation gate is shut."""

    def __init__(self):
        self.routed = True
        self.asleep = False
        self.generation_blocked = False


class _PoolStateMachineManager:
    """Actor-handle fake for the one-manager pool model: each pool RPC moves its pool and is recorded."""

    def __init__(self, events: list):
        self.events = events
        self.engines = {LLMServerManager.HYBRID_POOL: _PoolEngines(), LLMServerManager.STANDALONE_POOL: _PoolEngines()}
        self.on_disable: dict = {}
        self.disable_pool = _remote(self._disable_pool)
        self.enable_pool = _remote(self._enable_pool)
        self.unrout_pool = _remote(self._unrout_pool)
        self.abort_pool = _remote(self._abort_pool)
        self.resume_generation_pool = _remote(self._resume_generation_pool)
        self.wake_up_pool = _remote(self._wake_up_pool)
        self.clear_sticky_cache = _remote(lambda: {})

    def _disable_pool(self, name):
        engines = self.engines[name]
        engines.routed = False
        engines.generation_blocked = True
        engines.asleep = True
        self.events.append(f"disable_{name}")
        if hook := self.on_disable.get(name):
            hook()

    def _enable_pool(self, name, clear_sticky_cache=False):
        del clear_sticky_cache
        self.engines[name].routed = True
        self.events.append(f"enable_{name}")

    def _unrout_pool(self, name):
        self.engines[name].routed = False
        self.events.append(f"unrout_{name}")

    def _abort_pool(self, name, reject_request=False):
        self.engines[name].generation_blocked = True
        self.events.append(f"abort_{name}" + ("_rejecting" if reject_request else ""))

    def _resume_generation_pool(self, name):
        self.engines[name].generation_blocked = False
        self.events.append(f"resume_generation_{name}")

    def _wake_up_pool(self, name):
        self.engines[name].asleep = False
        self.events.append(f"wake_{name}")

    def serving(self, name) -> bool:
        """A request routed to the pool now finds awake engines that generate."""
        engines = self.engines[name]
        return engines.routed and not engines.asleep and not engines.generation_blocked


class _NonNaiveStandaloneCheckpointManager:
    """Stands in for the standalone checkpoint manager: its weight sync neither sleeps, wakes nor resumes engines."""

    def __init__(self, manager: _PoolStateMachineManager):
        self._manager = manager
        self.asleep_at_sync: list[bool] = []

    def update_weights(self, global_steps: int) -> dict:
        self.asleep_at_sync.append(self._manager.engines[LLMServerManager.STANDALONE_POOL].asleep)
        self._manager.events.append("standalone_update_weights")
        return {}

    def wait_for_weight_update(self) -> None:
        self.asleep_at_sync.append(self._manager.engines[LLMServerManager.STANDALONE_POOL].asleep)
        self._manager.events.append("standalone_wait_for_weight_update")

    def resume_generation_replicas(self) -> None:
        self._manager.resume_generation_pool.remote(LLMServerManager.STANDALONE_POOL)


def test_colocate_reward_keeps_trajectory_fields(monkeypatch):
    from verl_omni.trainer.diffusion.v1.trainer_sync import PolicyGradientDiffusionTrainerV1Sync

    trainer = PolicyGradientDiffusionTrainerV1Sync(compose_cfg(["reward.reward_model.enable=true"]))
    assert trainer.use_rm

    data = DataProto.from_tensordict(tu.get_tensordict({"all_timesteps": torch.zeros(2, 4)}))
    reward = DataProto.from_tensordict(tu.get_tensordict({"rm_scores": torch.ones(2, 1)}))
    trainer.tokenizer = SimpleNamespace(pad_token_id=0)
    trainer.reward_loop_manager = SimpleNamespace(reward_loop_worker_handles=None)
    checkpoint_calls = []
    trainer.checkpoint_manager = SimpleNamespace(
        sleep_replicas=lambda: checkpoint_calls.append("sleep"),
        update_weights=lambda step: checkpoint_calls.append(("update_weights", step)),
    )
    trainer.global_steps = 1
    monkeypatch.setattr(
        "verl_omni.trainer.diffusion.v1.trainer_base.diffusion_tq_batch_to_dataproto",
        lambda meta, pad_token_id: data,
    )
    monkeypatch.setattr(trainer, "_compute_reward_colocate", lambda d: reward)
    captured = {}

    def stop_at_balance(d, metrics):
        captured["data"] = d
        raise _Stop

    monkeypatch.setattr(trainer, "_balance_batch", stop_at_balance)

    with pytest.raises(_Stop):
        trainer._train_sampled_batch({}, {}, object())

    assert "all_timesteps" in captured["data"].batch
    assert "rm_scores" in captured["data"].batch
    assert checkpoint_calls == []


NAMED_REWARD = [
    "reward.reward_model.enable=false",
    "+reward.models.quality.backend=native",
    "+reward.models.quality.placement.devices=[0]",
    "+reward.models.quality.executor.model=example:Model",
]


@pytest.mark.parametrize("named", [False, True], ids=["legacy", "named"])
@pytest.mark.parametrize("trainer_mode", ["sync", "colocate_async"])
def test_colocate_reward_keeps_rollout_asleep_through_actor_update(monkeypatch, trainer_mode, named):
    """Both colocated modes keep rollout asleep through the actor update.

    ``update_weights`` resumes the rollout replicas' GPU weights (~55GB for
    Qwen-Image at rollout TP=1). If it runs between the reward phase and the
    actor update, every training phase (old log-prob, ref, advantage, actor
    update) executes next to the resident rollout weights and OOMs. In both
    colocated modes, waking and weight-syncing belongs to ``on_step_end``, after the
    actor update.
    """
    from verl_omni.trainer.diffusion.v1 import get_diffusion_trainer_cls

    reward_overrides = NAMED_REWARD if named else ["reward.reward_model.enable=true"]
    trainer = get_diffusion_trainer_cls(trainer_mode)(
        compose_cfg([*reward_overrides, f"trainer.v1.trainer_mode={trainer_mode}"])
    )
    assert trainer.use_rm

    calls: list[str] = []
    trainer.checkpoint_manager = _ColocatedReplicas(calls)
    trainer.global_steps = 1
    trainer.timing_raw = {}
    if trainer_mode == "colocate_async":
        # disable_pool is what sleeps the hybrid engines: route it through the replica recorder.
        trainer.llm_server_manager = SimpleNamespace(
            disable_pool=_remote(lambda name: trainer.checkpoint_manager.sleep_replicas()),
            enable_pool=_remote(lambda name: None),
        )
        monkeypatch.setattr(module.ray, "get", lambda result: result)
    _stub_batch_scoring(monkeypatch, trainer, calls)
    monkeypatch.setattr(trainer, "_balance_batch", lambda d, metrics: d)
    old_log_prob = DataProto.from_tensordict(tu.get_tensordict({"old_log_probs": torch.zeros(2, 4)}))
    monkeypatch.setattr(trainer, "_compute_old_log_prob", lambda d: (calls.append("old_log_prob"), old_log_prob)[1])
    monkeypatch.setattr(
        "verl_omni.trainer.diffusion.v1.trainer_base.compute_rollout_corr_metrics_from_batch",
        lambda data, bypass_mode: {},
    )
    monkeypatch.setattr(trainer, "_compute_advantage", lambda d: (calls.append("advantage"), d)[1])

    def update_actor(data):
        assert "rm_scores" in data.batch
        assert trainer.checkpoint_manager.asleep
        calls.append("update_actor")
        return DataProto.from_dict(meta_info={"metrics": {}})

    monkeypatch.setattr(trainer, "_update_actor", update_actor)
    trainer.on_sample_end()
    train_one_batch(trainer)
    trainer.on_step_end()
    assert calls == ["sleep", "reward", "old_log_prob", "advantage", "update_actor", "update_weights"]


def test_routing_stays_closed_from_abort_through_weight_commit(monkeypatch):
    """Failed weight commits never expose rollout replicas to new requests."""
    trainer = PolicyGradientDiffusionTrainerV1ColocateAsync(
        compose_cfg(
            [
                "trainer.v1.trainer_mode=colocate_async",
                "data.train_batch_size=4",
                "actor_rollout_ref.actor.ppo_mini_batch_size=2",
            ]
        )
    )
    events = []
    trainer.global_steps = 3
    trainer.timing_raw = {}
    trainer.llm_server_manager = SimpleNamespace(
        disable_pool=_remote(lambda name: events.append(("disable", name))),
        enable_pool=_remote(lambda name: events.append(("enable", name))),
    )
    trainer.checkpoint_manager = SimpleNamespace(
        update_weights=lambda step: events.append(("commit", step)),
        resume_generation_replicas=lambda: events.append("resume"),
    )
    monkeypatch.setattr(module.ray, "get", lambda result: result)
    trainer.on_sample_end()
    events.append("actor update")
    trainer.on_step_end()
    # disable_pool closes routing, aborts and sleeps before the actor owns the GPUs; the pool is
    # routed again only after the weight commit and the resume.
    assert events == [
        ("disable", LLMServerManager.HYBRID_POOL),
        "actor update",
        ("commit", 3),
        "resume",
        ("enable", LLMServerManager.HYBRID_POOL),
    ]

    # A failed sync never reopens routing.
    events.clear()
    trainer.checkpoint_manager.update_weights = lambda step: (_ for _ in ()).throw(RuntimeError("sync failed"))
    with pytest.raises(RuntimeError, match="sync failed"):
        trainer.on_step_end()
    assert events == []


@pytest.mark.parametrize(
    ("overrides", "expected_timeout_s"),
    [([], DEFAULT_REQUEST_TIMEOUT_S), (["+trainer.v1.colocate_async.request_timeout_s=12.5"], 12.5)],
    ids=["default-timeout", "configured-timeout"],
)
def test_colocate_async_llm_client_waits_for_hybrid_routing_with_the_configured_timeout(overrides, expected_timeout_s):
    """The client is built on the manager actor handle: whole-sample retries, hybrid-only, bounded by the timeout."""
    trainer = PolicyGradientDiffusionTrainerV1ColocateAsync(
        compose_cfg(
            [
                "trainer.v1.trainer_mode=colocate_async",
                "data.train_batch_size=4",
                "actor_rollout_ref.actor.ppo_mini_batch_size=2",
                *overrides,
            ]
        )
    )
    # The manager is a plain actor handle: it hosts no client factory of its own.
    trainer.llm_server_manager = object()

    client = trainer.get_llm_client()

    assert isinstance(client, DiffusionWholeSampleRetryLLMServerClient)
    assert client.config is trainer.config
    assert client._load_balancer is trainer.llm_server_manager
    assert client.only_hybrid is True
    assert client.request_timeout_s == expected_timeout_s


@pytest.mark.parametrize("replay", [False, True], ids=["capture", "replay"])
def test_colocate_warmup_is_the_data_actor_watermark_and_only_replay_skips_it(monkeypatch, replay):
    """Warmup is the data actor's watermark refill; a capture-mode rollout skip still dispatches."""
    config = OmegaConf.create(
        {
            "data": {"train_batch_size": 4},
            "algorithm": {},
            "actor_rollout_ref": {"rollout": {"n": 2}},
            "trainer": {
                "v1": {
                    "trainer_mode": "colocate_async",
                    "colocate_async": {"num_warmup_batches": 1},
                    "sampler": {},
                }
            },
        }
    )
    with open_dict(config):
        # __init__ resolves the diffusion num_warmup_batches fallback before verl reads watermark_batches.
        config.trainer.v1.colocate_async.watermark_batches = resolve_watermark_batches(config.trainer.v1.colocate_async)
    actor = DiffusionStreamingDataloaderAsync.__new__(DiffusionStreamingDataloaderAsync)
    actor.config = config
    actor.trainer_mode = "colocate_async"
    actor.global_steps = 1
    actor.train_batch_size = 4
    actor._init_replay_state(
        max_off_policy_threshold=8,
        max_off_policy_strategy="drop",
        sampler_kwargs={},
        poll_interval=0.05,
    )
    actor._init_refill_policy()
    dispatched = []
    actor._refill_exact = lambda count: dispatched.append(count) or count
    skip = SimpleNamespace(is_enabled=lambda: True, is_async_replay_step=lambda step: replay)
    monkeypatch.setattr(SkipManager, "skip_instances", {"rollout_tq": skip})

    assert actor._refill_to_watermark() == (0 if replay else 4)
    assert dispatched == ([] if replay else [4])


@pytest.mark.parametrize(
    ("scenario", "free_cache"),
    [("dedicated", True), ("colocated", True), ("colocated", False), ("reward_error", True)],
)
def test_validation_reclaims_rollout_only_for_colocated_reward(monkeypatch, scenario, free_cache):
    """Dedicated reward GPUs do not require a rollout ownership switch during validation."""
    separate_reward = scenario == "dedicated"
    trainer = PolicyGradientDiffusionTrainerV1ColocateAsync(
        compose_cfg(
            [
                "trainer.v1.trainer_mode=colocate_async",
                "data.train_batch_size=4",
                "actor_rollout_ref.actor.ppo_mini_batch_size=2",
                "reward.reward_model.enable=true",
                f"reward.reward_model.enable_resource_pool={str(separate_reward).lower()}",
                f"actor_rollout_ref.rollout.free_cache_engine={str(free_cache).lower()}",
            ]
        )
    )
    events = []
    trainer.timing_raw = {"colocate_handoff_to_actor": 1.0, "update_weights": 2.0}

    def record(name):
        return lambda *_args: events.append(name)

    trainer.llm_server_manager = SimpleNamespace(
        disable_pool=_remote(record("disable")),
        enable_pool=_remote(record("enable")),
    )
    trainer.checkpoint_manager = SimpleNamespace(
        sleep_replicas=record("sleep"),
        wake_up_replicas=record("wake"),
        resume_generation_replicas=record("resume"),
    )
    monkeypatch.setattr(module.ray, "get", lambda result, **kwargs: result)
    data = DataProto.from_dict(tensors={"prompts": torch.ones(1, 2)})

    def compute_reward(value):
        events.append("reward")
        if scenario == "reward_error":
            raise RuntimeError("validation reward failed")
        return value

    trainer._compute_reward_colocate = compute_reward
    if scenario == "reward_error":
        with pytest.raises(RuntimeError, match="validation reward failed"):
            trainer._compute_validation_reward(data)
    else:
        assert trainer._compute_validation_reward(data) is data
    expected = ["disable", "reward", *(["wake"] if free_cache else []), "resume", "enable"]
    assert events == (["reward"] if separate_reward else expected)
    assert trainer.timing_raw == {"colocate_handoff_to_actor": 1.0, "update_weights": 2.0}


SEPARATE_ASYNC = [
    "reward.reward_model.enable=true",
    "trainer.use_v1=true",
    "trainer.v1.trainer_mode=separate_async",
    "trainer.v1.separate_async.parameter_sync_step=1",
    "actor_rollout_ref.rollout.nnodes=1",
    "actor_rollout_ref.rollout.n_gpus_per_node=1",
    "actor_rollout_ref.rollout.checkpoint_engine.backend=nccl",
    "data.train_batch_size=8",
    "actor_rollout_ref.actor.ppo_mini_batch_size=8",
]


class _ColocatedReplicas:
    """Records the colocated checkpoint-manager calls and whether the replicas are asleep."""

    def __init__(self, calls: list):
        self.calls = calls
        self.asleep = False

    def sleep_replicas(self):
        self.calls.append("sleep_while_asleep" if self.asleep else "sleep")
        self.asleep = True

    def update_weights(self, step):
        self.calls.append("update_weights")
        self.asleep = False

    def abort_replicas(self, reject_request=False):
        pass

    def resume_generation_replicas(self):
        pass


def _stub_batch_scoring(monkeypatch, trainer, calls):
    trainer.tokenizer = SimpleNamespace(pad_token_id=0)

    def compute_rm_score(data):
        assert trainer.checkpoint_manager.asleep
        calls.append("reward")
        return DataProto.from_dict(tensors={"rm_scores": torch.ones(len(data), 1)})

    trainer.reward_loop_manager = SimpleNamespace(reward_loop_worker_handles=None, compute_rm_score=compute_rm_score)
    monkeypatch.setattr(
        "verl_omni.trainer.diffusion.v1.trainer_base.diffusion_tq_batch_to_dataproto",
        lambda meta, pad_token_id: DataProto.from_dict(tensors={"all_timesteps": torch.zeros(len(meta.keys), 4)}),
    )


def make_separate_async_trainer(monkeypatch, calls: list, overrides=()):
    from verl_omni.trainer.diffusion.v1 import trainer_separate_async
    from verl_omni.trainer.diffusion.v1.trainer_separate_async import PolicyGradientDiffusionTrainerV1SeparateAsync

    trainer = PolicyGradientDiffusionTrainerV1SeparateAsync(compose_cfg(SEPARATE_ASYNC + list(overrides)))
    assert trainer.use_rm
    replicas = _ColocatedReplicas(calls)
    trainer.checkpoint_manager = replicas
    trainer.standalone_checkpoint_manager = SimpleNamespace(
        wait_for_weight_update=lambda: None, update_weights=lambda step: {}
    )
    trainer.llm_server_manager = SimpleNamespace(
        # disable_pool is what sleeps the hybrid engines: keep the recorder's asleep tracking.
        disable_pool=_remote(lambda name: replicas.sleep_replicas()),
        enable_pool=_remote(lambda name: None),
        clear_sticky_cache=_remote(lambda: {}),
    )
    trainer.sync_compatible = False  # set in _setup
    trainer.timing_raw = {}
    trainer.global_steps = 1
    _stub_batch_scoring(monkeypatch, trainer, calls)
    old_log_prob = DataProto.from_tensordict(tu.get_tensordict({"old_log_probs": torch.zeros(2, 4)}))
    monkeypatch.setattr(
        "verl_omni.trainer.diffusion.v1.trainer_base.compute_rollout_corr_metrics_from_batch",
        lambda data, bypass_mode: {},
    )
    monkeypatch.setattr(trainer_separate_async, "marked_timer", lambda *args, **kwargs: nullcontext())
    monkeypatch.setattr(trainer_separate_async.ray, "get", lambda value, **kwargs: value)
    monkeypatch.setattr(trainer, "_balance_batch", lambda d, metrics: d)
    monkeypatch.setattr(trainer, "_compute_old_log_prob", lambda d: old_log_prob)
    monkeypatch.setattr(trainer, "_compute_advantage", lambda d: d)

    def update_actor(data):
        assert "rm_scores" in data.batch
        assert replicas.asleep
        calls.append("update_actor_asleep")
        return DataProto.from_dict(meta_info={"metrics": {}})

    monkeypatch.setattr(trainer, "_update_actor", update_actor)
    return trainer


def train_one_batch(trainer):
    meta = KVBatchMeta(
        partition_id="train",
        keys=["a_0_0", "b_0_0"],
        tags=[{"gen_batch_seq": 0, "prompt_index": 0}, {"gen_batch_seq": 0, "prompt_index": 1}],
    )
    trainer._train_sampled_batch({}, {}, meta)


def test_separate_async_colocate_reward_keeps_replicas_asleep_across_steps(monkeypatch):
    """Through the real hooks, no sleep hits a sleeping replica and no actor update runs next to awake ones.

    switch disabled: on_train_begin reclaims the replicas, validation lends them
    to generation, and the next on_step_begin reclaims them again.
    """
    from verl_omni.trainer.diffusion.v1.trainer_separate_async import HybridEngineMode

    calls: list[str] = []
    trainer = make_separate_async_trainer(monkeypatch, calls)
    assert not trainer.hybrid_rollout_config.enable_switch
    trainer.current_mode = HybridEngineMode.ROLLOUT  # as _setup leaves it

    trainer.on_train_begin()
    for _ in range(2):
        trainer.on_step_begin()
        train_one_batch(trainer)
    trainer.on_validate_begin()
    trainer.on_step_begin()
    train_one_batch(trainer)

    assert calls == [
        "sleep",  # on_train_begin
        "reward",
        "update_actor_asleep",
        "reward",
        "update_actor_asleep",
        "update_weights",  # on_validate_begin -> switch_to_rollout
        "sleep",  # on_step_begin -> switch_to_trainer
        "reward",
        "update_actor_asleep",
    ]


def test_separate_async_colocate_reward_keeps_replicas_asleep_with_switching(monkeypatch):
    """With switching on, on_step_end lends the replicas to generation and the next step reclaims them asleep."""
    from verl_omni.trainer.diffusion.v1.trainer_separate_async import HybridEngineMode

    calls: list[str] = []
    trainer = make_separate_async_trainer(
        monkeypatch,
        calls,
        [
            "trainer.v1.separate_async.hybrid_rollout.enable_switch=true",
            "trainer.v1.separate_async.sync_compatible=false",
        ],
    )
    assert trainer.hybrid_rollout_config.enable_switch
    sampleable = {"count": trainer.config.data.train_batch_size}
    trainer.streaming_dataloader = SimpleNamespace(
        count_sampleable=SimpleNamespace(remote=lambda step: sampleable["count"]),
        wait_sampleable=SimpleNamespace(remote=lambda step, threshold: {}),
    )
    trainer.curr_step_profile = False
    trainer.total_training_steps = 3
    trainer.current_mode = HybridEngineMode.ROLLOUT  # as _setup leaves it

    trainer.on_step_begin()  # enough sampleable groups: reclaim now
    trainer._wait_for_sampleable_and_switch()
    train_one_batch(trainer)
    sampleable["count"] = 0
    trainer.on_step_end()  # the next step's groups are missing: lend the replicas
    assert trainer.current_mode == HybridEngineMode.ROLLOUT
    trainer.global_steps = 2
    trainer.on_step_begin()
    trainer._wait_for_sampleable_and_switch()  # reclaim once the groups are sampleable
    train_one_batch(trainer)

    assert calls == [
        "sleep",  # on_step_begin -> switch_to_trainer
        "reward",
        "update_actor_asleep",
        "update_weights",  # on_step_end -> switch_to_rollout
        "sleep",  # _wait_for_sampleable_and_switch -> switch_to_trainer
        "reward",
        "update_actor_asleep",
    ]


def test_separate_async_sync_compatible_only_resumes_standalone_after_actor_update(monkeypatch):
    from verl_omni.trainer.diffusion.v1.trainer_separate_async import HybridEngineMode

    calls: list[str] = []
    trainer = make_separate_async_trainer(
        monkeypatch,
        calls,
        [
            *NAMED_REWARD,
            "trainer.v1.separate_async.sync_compatible=true",
            "trainer.v1.separate_async.num_warmup_batches=0",
        ],
    )
    trainer.sync_compatible = True
    trainer._standalone_paused = False
    trainer.current_mode = HybridEngineMode.ROLLOUT
    pool_calls = []

    def update_standalone(step):
        assert step == trainer.global_steps
        assert trainer.checkpoint_manager.asleep
        calls.append("update standalone")
        return {}

    manager = trainer.llm_server_manager
    disable_hybrid = manager.disable_pool.remote

    def disable_pool(name):
        pool_calls.append(("disable", name))
        if name == LLMServerManager.HYBRID_POOL:
            return disable_hybrid(name)  # sleeps the hybrid replicas through the recorder
        return None

    manager.disable_pool = _remote(disable_pool)
    manager.enable_pool = _remote(lambda name: pool_calls.append(("enable", name)))
    manager.unrout_pool = _remote(lambda name: pool_calls.append(("unroute", name)))
    manager.abort_pool = _remote(lambda name: pool_calls.append(("abort", name)))
    trainer.standalone_checkpoint_manager = SimpleNamespace(
        update_weights=update_standalone,
        resume_generation_replicas=lambda: calls.append("resume standalone"),
    )

    trainer.on_step_begin()
    trainer.on_sample_begin()
    trainer.on_sample_end()
    train_one_batch(trainer)
    trainer.on_step_end()

    assert calls == [
        "sleep",
        "reward",
        "update_actor_asleep",
        "update standalone",
        "resume standalone",
    ]
    # Hybrid is reclaimed at step begin; the standalone pause takes its servers out of routing and aborts
    # its requests, all through pool RPCs on the same manager.
    assert pool_calls == [
        ("disable", LLMServerManager.HYBRID_POOL),
        ("unroute", LLMServerManager.STANDALONE_POOL),
        ("abort", LLMServerManager.STANDALONE_POOL),
        ("enable", LLMServerManager.STANDALONE_POOL),
    ]
    assert trainer.checkpoint_manager.asleep
    assert not trainer._standalone_paused


@pytest.mark.parametrize(
    ("resume_hook", "expected_events"),
    [
        (
            "on_step_end",
            [
                "disable_hybrid",  # on_step_begin reclaims the colocated replicas
                "unrout_standalone",  # on_sample_end pauses the standalone pool
                "abort_standalone",
                "standalone_update_weights",
                "resume_generation_standalone",  # resumed first, routed right after
                "enable_standalone",
            ],
        ),
        (
            "on_validate_begin",
            [
                "disable_hybrid",
                "unrout_standalone",  # on_sample_end pauses the standalone pool
                "abort_standalone",
                "enable_hybrid",  # on_validate_begin lends the colocated replicas to generation
                "standalone_wait_for_weight_update",
                "resume_generation_standalone",
                "enable_standalone",
            ],
        ),
    ],
)
def test_separate_async_sync_compatible_keeps_standalone_awake_and_resumes_it_before_routing(
    monkeypatch, resume_hook, expected_events
):
    """The standalone engines stay awake across the pause and the weight sync, and serve before they are routed."""
    from verl_omni.trainer.diffusion.v1.trainer_separate_async import HybridEngineMode

    calls: list[str] = []
    trainer = make_separate_async_trainer(
        monkeypatch,
        calls,
        [
            *NAMED_REWARD,
            "trainer.v1.separate_async.sync_compatible=true",
            "trainer.v1.separate_async.num_warmup_batches=0",
        ],
    )
    trainer.sync_compatible = True
    trainer._standalone_paused = False
    trainer.current_mode = HybridEngineMode.ROLLOUT
    events: list[str] = []
    manager = _PoolStateMachineManager(events)
    manager.on_disable[LLMServerManager.HYBRID_POOL] = trainer.checkpoint_manager.sleep_replicas
    trainer.llm_server_manager = manager
    standalone = _NonNaiveStandaloneCheckpointManager(manager)
    trainer.standalone_checkpoint_manager = standalone

    trainer.on_step_begin()
    trainer.on_sample_begin()
    trainer.on_sample_end()
    if resume_hook == "on_step_end":
        train_one_batch(trainer)
    getattr(trainer, resume_hook)()

    assert events == expected_events
    assert standalone.asleep_at_sync == [False]
    assert manager.serving(LLMServerManager.STANDALONE_POOL)
    assert not trainer._standalone_paused
