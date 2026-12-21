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

from copy import deepcopy
from types import MethodType, SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import torch
import transfer_queue as tq
from omegaconf import OmegaConf
from verl.trainer.ppo.v1.replay_buffer import ReplayBuffer, ReplayBufferAsync

from tests.utils.fake_transfer_queue import FakeTQClient
from verl_omni.agent_loop.diffusion_agent_loop_tq import DiffusionAgentLoopWorkerTQ
from verl_omni.pipelines.rollout_media import ArtifactContractError
from verl_omni.trainer.diffusion.v1 import trainer_base as trainer_base_module
from verl_omni.trainer.diffusion.v1 import trainer_colocate_async as colocate_module
from verl_omni.trainer.diffusion.v1.trainer_base import PolicyGradientDiffusionTrainerV1
from verl_omni.trainer.diffusion.v1.trainer_colocate_async import PolicyGradientDiffusionTrainerV1ColocateAsync
from verl_omni.trainer.main_diffusion_v1 import DiffusionTaskRunnerV1
from verl_omni.utils.tq_publication import SealedReplayBuffer, SealedReplayBufferAsync


class _FakeTransferQueue:
    def __init__(self, items):
        self.items = {"train": items, "val": {}}
        self._next_prompt_index = 0

    def kv_list(self):
        return deepcopy(self.items)

    def kv_clear(self, *, partition_id, keys):
        for key in keys:
            self.items.setdefault(partition_id, {}).pop(key, None)

    def add_group(
        self,
        uid: str,
        *,
        status: str,
        trajectories: int,
        global_steps: int = 1,
    ):
        prompt_index = self._next_prompt_index
        self._next_prompt_index += 1
        self.items["train"][uid] = {"is_prompt": True, "status": status, "global_steps": global_steps}
        for session_id in range(trajectories):
            self.items["train"][f"{uid}_{session_id}_0"] = {
                "is_prompt": False,
                "global_steps": global_steps,
                "seq_len": 1,
                "gen_batch_seq": 0,
                "prompt_index": prompt_index,
            }


def _make_config(
    *,
    drop_incomplete_groups: bool,
    trainer_mode: str = "sync",
    max_refill_rounds: int = 3,
    train_batch_size: int = 3,
):
    return OmegaConf.create(
        {
            "data": {"train_batch_size": train_batch_size},
            "reward": {},
            "trainer": {
                "v1": {
                    "trainer_mode": trainer_mode,
                    trainer_mode: {"parameter_sync_step": 1},
                    "sampler": {
                        "max_off_policy_threshold": 8,
                        "max_off_policy_strategy": "drop",
                        "sampler_kwargs": {},
                        "drop_incomplete_groups": drop_incomplete_groups,
                        "max_incomplete_group_refill_rounds": max_refill_rounds,
                    },
                }
            },
        }
    )


def _make_upstream_buffer(trainer_mode="sync"):
    return ReplayBuffer(
        trainer_mode=trainer_mode,
        trainer_config={},
        max_off_policy_threshold=8,
        max_off_policy_strategy="drop",
        sampler_kwargs={},
        poll_interval=0,
    )


def _make_trainer(
    *,
    refill_fn,
    drop_incomplete_groups=True,
    max_refill_rounds=3,
    train_batch_size=3,
    trainer_mode="sync",
):
    trainer = SimpleNamespace(
        config=_make_config(
            drop_incomplete_groups=drop_incomplete_groups,
            trainer_mode=trainer_mode,
            max_refill_rounds=max_refill_rounds,
            train_batch_size=train_batch_size,
        ),
        trainer_mode=trainer_mode,
        global_steps=1,
        replay_buffer=(SealedReplayBuffer if trainer_mode == "sync" else SealedReplayBufferAsync)(
            trainer_mode=trainer_mode,
            trainer_config={},
            max_off_policy_threshold=8,
            max_off_policy_strategy="drop",
            sampler_kwargs={},
            poll_interval=0,
            require_complete_groups=trainer_mode != "sync" or drop_incomplete_groups,
        ),
        _add_prompts_to_generate=refill_fn,
        _trajectory_uid=PolicyGradientDiffusionTrainerV1._trajectory_uid,
    )
    trainer._sample_rollout_batch = MethodType(PolicyGradientDiffusionTrainerV1._sample_rollout_batch, trainer)
    return trainer


def _patch_transfer_queue(monkeypatch, fake_tq):
    monkeypatch.setattr(trainer_base_module.tq, "kv_list", fake_tq.kv_list)
    monkeypatch.setattr(trainer_base_module.tq, "kv_clear", fake_tq.kv_clear)


def _sample(trainer, batch_size):
    return PolicyGradientDiffusionTrainerV1._sample_training_batch(trainer, batch_size)


def test_wandb_validation_logging_rejects_non_uint8_images():
    calls = []
    trainer = SimpleNamespace(
        config=OmegaConf.create(
            {
                "trainer": {
                    "log_val_generations": 1,
                    "logger": ["wandb"],
                    "video_fps": 24,
                    "validation_data_dir": None,
                    "default_local_dir": None,
                }
            }
        ),
        global_steps=1,
        validation_generations_logger=SimpleNamespace(log=lambda *args: calls.append(args)),
    )

    with pytest.raises(ValueError, match="uint8"):
        PolicyGradientDiffusionTrainerV1._maybe_log_val_generations(
            trainer,
            inputs=["prompt"],
            outputs=torch.zeros(1, 3, 8, 8),
            scores=[0.0],
            media_kinds=["image"],
        )
    assert calls == []


def test_sample_evicts_partial_failure_and_refills_exact_prompt_count(monkeypatch):
    main_tq = _FakeTransferQueue({})
    main_tq.add_group("finished", status="finished", trajectories=2)
    main_tq.add_group("partial", status="failure", trajectories=1)
    _patch_transfer_queue(monkeypatch, main_tq)

    main_batch, main_metrics = _make_upstream_buffer().sample(global_steps=1, partition_id="train", batch_size=2)

    assert {key.rsplit("_", 2)[0] for key in main_batch.keys} == {"finished", "partial"}
    assert len(main_batch.keys) == 3
    assert main_metrics == {}

    fake_tq = _FakeTransferQueue({})
    fake_tq.add_group("finished", status="finished", trajectories=2)
    fake_tq.add_group("partial", status="failure", trajectories=1)
    refill_calls = []

    def refill(num_prompts):
        refill_calls.append(num_prompts)
        fake_tq.add_group("replacement", status="finished", trajectories=2)
        return num_prompts

    _patch_transfer_queue(monkeypatch, fake_tq)
    batch, metrics = _sample(_make_trainer(refill_fn=refill), batch_size=2)

    assert refill_calls == [1]
    assert {key.rsplit("_", 2)[0] for key in batch.keys} == {"finished", "replacement"}
    assert "partial" not in fake_tq.items["train"]
    assert "partial_0_0" not in fake_tq.items["train"]
    assert metrics == {
        "training/rollout_failure/evicted_groups": 1,
        "training/rollout_failure/evicted_trajectories": 1,
        "training/rollout_failure/refilled_prompts": 1,
        "training/rollout_failure/refill_rounds": 1,
    }


def test_sample_refills_multiple_failed_groups_in_one_exact_call(monkeypatch):
    fake_tq = _FakeTransferQueue({})
    fake_tq.add_group("finished", status="finished", trajectories=1)
    fake_tq.add_group("failed-a", status="failure", trajectories=0)
    fake_tq.add_group("failed-b", status="failure", trajectories=1)
    refill_calls = []

    def refill(num_prompts):
        refill_calls.append(num_prompts)
        for index in range(num_prompts):
            fake_tq.add_group(f"replacement-{index}", status="finished", trajectories=1)
        return num_prompts

    _patch_transfer_queue(monkeypatch, fake_tq)
    batch, metrics = _sample(_make_trainer(refill_fn=refill), batch_size=3)

    assert refill_calls == [2]
    assert len({key.rsplit("_", 2)[0] for key in batch.keys}) == 3
    assert metrics["training/rollout_failure/evicted_groups"] == 2
    assert metrics["training/rollout_failure/refilled_prompts"] == 2


def test_sample_stops_after_bounded_failed_refill_rounds(monkeypatch):
    fake_tq = _FakeTransferQueue({})
    fake_tq.add_group("failed-initial", status="failure", trajectories=0)
    refill_calls = []

    def refill(num_prompts):
        refill_calls.append(num_prompts)
        fake_tq.add_group(f"failed-refill-{len(refill_calls)}", status="failure", trajectories=0)
        return num_prompts

    _patch_transfer_queue(monkeypatch, fake_tq)
    trainer = _make_trainer(refill_fn=refill, max_refill_rounds=2)

    with pytest.raises(RuntimeError, match="Exceeded max_incomplete_group_refill_rounds=2"):
        _sample(trainer, batch_size=1)

    assert refill_calls == [1, 1]


def test_sample_accumulates_metrics_across_successive_refill_rounds(monkeypatch):
    fake_tq = _FakeTransferQueue({})
    fake_tq.add_group("failed-initial", status="failure", trajectories=1)
    refill_calls = []

    def refill(num_prompts):
        refill_calls.append(num_prompts)
        if len(refill_calls) == 1:
            fake_tq.add_group("failed-again", status="failure", trajectories=0)
        else:
            fake_tq.add_group("replacement", status="finished", trajectories=1)
        return num_prompts

    _patch_transfer_queue(monkeypatch, fake_tq)
    batch, metrics = _sample(_make_trainer(refill_fn=refill), batch_size=1)

    assert batch.keys == ["replacement_0_0"]
    assert refill_calls == [1, 1]
    assert metrics == {
        "training/rollout_failure/evicted_groups": 2,
        "training/rollout_failure/evicted_trajectories": 1,
        "training/rollout_failure/refilled_prompts": 2,
        "training/rollout_failure/refill_rounds": 2,
    }


def test_sample_does_not_refill_unselected_failed_groups(monkeypatch):
    fake_tq = _FakeTransferQueue({})
    fake_tq.add_group("old-finished", status="finished", trajectories=1, global_steps=0)
    fake_tq.add_group("new-failed", status="failure", trajectories=0, global_steps=1)
    refill_calls = []
    _patch_transfer_queue(monkeypatch, fake_tq)

    batch, metrics = _sample(
        _make_trainer(refill_fn=lambda count: refill_calls.append(count), train_batch_size=1),
        batch_size=1,
    )

    assert batch.keys == ["old-finished_0_0"]
    assert metrics == {}
    assert refill_calls == []
    assert "new-failed" in fake_tq.items["train"]


def test_validation_preserves_upstream_failure_sampling(monkeypatch):
    fake_tq = _FakeTransferQueue({})
    fake_tq.items["val"] = {
        "failed": {"is_prompt": True, "status": "failure", "global_steps": 1},
        "failed_0_0": {"is_prompt": False, "global_steps": 1, "seq_len": 1},
    }
    _patch_transfer_queue(monkeypatch, fake_tq)

    batch, metrics = _make_upstream_buffer().sample(global_steps=1, partition_id="val", batch_size=1)

    assert batch.keys == ["failed_0_0"]
    assert metrics == {}


def test_disabled_sync_policy_preserves_upstream_training_failure_sampling(monkeypatch):
    fake_tq = _FakeTransferQueue({})
    fake_tq.add_group("failed", status="failure", trajectories=1)
    _patch_transfer_queue(monkeypatch, fake_tq)
    trainer = _make_trainer(refill_fn=None, drop_incomplete_groups=False)

    batch, metrics = _sample(trainer, batch_size=1)

    assert batch.keys == ["failed_0_0"]
    assert metrics == {}


@pytest.mark.parametrize("trainer_mode", ["separate_async", "colocate_async"])
def test_async_uses_upstream_exact_eviction_and_refill(monkeypatch, trainer_mode):
    """Both async modes replace only evicted groups through the upstream refill path."""
    fake_tq = _FakeTransferQueue({})
    fake_tq.add_group("stale", status="finished", trajectories=1, global_steps=0)
    fake_tq.add_group("failed", status="failure", trajectories=1, global_steps=5)
    fake_tq.add_group("fresh", status="finished", trajectories=1, global_steps=5)
    refill_calls = []

    def refill(num_prompts):
        refill_calls.append(num_prompts)
        for index in range(num_prompts):
            fake_tq.add_group(f"replacement-{index}", status="finished", trajectories=1, global_steps=5)
        return num_prompts

    _patch_transfer_queue(monkeypatch, fake_tq)
    config = _make_config(
        drop_incomplete_groups=False,
        trainer_mode=trainer_mode,
        train_batch_size=3,
    )
    config.trainer.v1.sampler.max_off_policy_threshold = 2
    trainer = SimpleNamespace(
        config=config,
        trainer_mode=trainer_mode,
        _add_prompts_to_generate=refill,
    )
    replay_buffer = PolicyGradientDiffusionTrainerV1._build_replay_buffer(trainer)
    replay_buffer.poll_interval = 0

    batch, metrics = replay_buffer.sample(global_steps=5, partition_id="train", batch_size=3)

    assert refill_calls == [2]
    assert {key.rsplit("_", 2)[0] for key in batch.keys} == {"fresh", "replacement-0", "replacement-1"}
    assert metrics["training/off_policy/evicted_samples"] == 1
    assert metrics["training/off_policy/evicted_samples_staleness/mean"] == pytest.approx(6.0)
    assert metrics["training/rollout_failure/evicted_samples"] == 1


@pytest.mark.parametrize("persistent", [False, True])
def test_colocate_failed_group_refills_are_bounded_without_replacing_the_buffer(monkeypatch, persistent):
    fake_tq = _FakeTransferQueue({})
    fake_tq.add_group("initial", status="failure", trajectories=0, global_steps=5)
    _patch_transfer_queue(monkeypatch, fake_tq)
    clock = iter((0.0, 0.1, 0.5, 1.1))
    monkeypatch.setattr(colocate_module, "time", SimpleNamespace(monotonic=lambda: next(clock)), raising=False)
    calls = []

    def refill(count):
        calls.append(count)
        assert len(calls) <= 2, "persistent rollout failure was refilled without a bound"
        finished = not persistent and len(calls) == 2
        fake_tq.add_group(
            f"replacement-{len(calls)}",
            status="finished" if finished else "failure",
            trajectories=1 if finished else 0,
            global_steps=5,
        )
        return count

    trainer = object.__new__(PolicyGradientDiffusionTrainerV1ColocateAsync)
    trainer.config = _make_config(drop_incomplete_groups=False, trainer_mode="colocate_async", train_batch_size=1)
    trainer.config.trainer.v1.colocate_async.request_timeout_s = 1
    trainer.trainer_mode = "colocate_async"
    trainer.global_steps = 5
    trainer._add_prompts_to_generate = refill
    trainer.replay_buffer = PolicyGradientDiffusionTrainerV1._build_replay_buffer(trainer)
    if persistent:
        with pytest.raises(TimeoutError, match="refill deadline"):
            trainer._sample_training_batch(1)
    else:
        batch, _ = trainer._sample_training_batch(1)
        assert len(batch.keys) == 1
    assert trainer.replay_buffer.refill_fn is refill


@pytest.mark.parametrize(
    ("trainer_mode", "drop_incomplete_groups", "expected_type", "upstream_base"),
    [
        ("sync", False, SealedReplayBuffer, ReplayBuffer),
        ("separate_async", False, SealedReplayBufferAsync, ReplayBufferAsync),
        ("colocate_async", False, SealedReplayBufferAsync, ReplayBufferAsync),
        ("sync", True, SealedReplayBuffer, ReplayBuffer),
    ],
)
def test_trainer_factory_selects_sealed_replay_buffer(
    trainer_mode, drop_incomplete_groups, expected_type, upstream_base
):
    config = _make_config(
        drop_incomplete_groups=drop_incomplete_groups,
        trainer_mode=trainer_mode,
    )
    trainer = SimpleNamespace(config=config, trainer_mode=trainer_mode, _add_prompts_to_generate=lambda count: count)

    replay_buffer = PolicyGradientDiffusionTrainerV1._build_replay_buffer(trainer)

    assert type(replay_buffer) is expected_type
    assert isinstance(replay_buffer, upstream_base)
    assert replay_buffer.require_complete_groups is (trainer_mode != "sync" or drop_incomplete_groups)


@pytest.mark.parametrize(
    ("trainer_mode", "expected_poll_interval"),
    [
        ("sync", 0.05),
        ("separate_async", 2.0),
    ],
)
def test_trainer_factory_poll_interval_defaults_by_mode(trainer_mode, expected_poll_interval):
    config = _make_config(drop_incomplete_groups=False, trainer_mode=trainer_mode)
    trainer = SimpleNamespace(config=config, trainer_mode=trainer_mode, _add_prompts_to_generate=lambda count: count)

    replay_buffer = PolicyGradientDiffusionTrainerV1._build_replay_buffer(trainer)

    assert replay_buffer.poll_interval == expected_poll_interval


def test_trainer_factory_respects_explicit_poll_interval():
    for trainer_mode, expected in (("sync", 0.5), ("separate_async", 0.5)):
        config = _make_config(drop_incomplete_groups=False, trainer_mode=trainer_mode)
        config.trainer.v1.sampler.poll_interval = 0.5
        trainer = SimpleNamespace(
            config=config, trainer_mode=trainer_mode, _add_prompts_to_generate=lambda count: count
        )

        replay_buffer = PolicyGradientDiffusionTrainerV1._build_replay_buffer(trainer)

        assert replay_buffer.poll_interval == expected


def test_sample_rejects_non_exact_refill_result(monkeypatch):
    fake_tq = _FakeTransferQueue({})
    fake_tq.add_group("failed", status="failure", trajectories=0)
    _patch_transfer_queue(monkeypatch, fake_tq)

    with pytest.raises(RuntimeError, match="refill submitted 0 prompts, expected 1"):
        _sample(_make_trainer(refill_fn=lambda _count: 0), batch_size=1)


def test_factory_rejects_non_sync_policy_and_invalid_round_limit():
    config = _make_config(drop_incomplete_groups=True, trainer_mode="separate_async")
    trainer = SimpleNamespace(config=config, trainer_mode="separate_async")
    with pytest.raises(ValueError, match="only supported with trainer_mode='sync'"):
        PolicyGradientDiffusionTrainerV1._build_replay_buffer(trainer)

    config = _make_config(drop_incomplete_groups=True, max_refill_rounds=0)
    trainer = SimpleNamespace(config=config, trainer_mode="sync")
    with pytest.raises(ValueError, match="must be a positive integer"):
        PolicyGradientDiffusionTrainerV1._build_replay_buffer(trainer)


def _streaming_config():
    return OmegaConf.create(
        {
            "transfer_queue": {"enable": True},
            "trainer": {"use_v1": True, "v1": {"trainer_mode": "sync"}},
            "reward": {
                "streaming": {"enabled": True},
                "models": {"quality": {"backend": "native", "offload": False}},
                "reward_model": {"enable_resource_pool": True},
            },
        }
    )


@pytest.mark.parametrize("partition_id", ["train", "val"])
@pytest.mark.parametrize("empty", [False, True])
def test_streaming_contract_failure_overrides_sample_or_empty_error(partition_id, empty):
    calls = []

    def sample(**kwargs):
        calls.append(kwargs)
        if empty:
            raise RuntimeError("no materializable trajectories")
        return "partial sibling batch", {}

    def check():
        raise ArtifactContractError("preview artifact is absent")

    trainer = SimpleNamespace(
        config=_streaming_config(),
        global_steps=7,
        replay_buffer=SimpleNamespace(sample=sample),
        agent_loop_manager=SimpleNamespace(raise_if_reward_failed=check),
    )
    with pytest.raises(ArtifactContractError, match="preview artifact is absent"):
        PolicyGradientDiffusionTrainerV1._sample_rollout_batch(trainer, partition_id=partition_id, batch_size=2)
    assert calls == [{"global_steps": 7, "partition_id": partition_id, "batch_size": 2}]


def test_streaming_contract_failure_prevents_incomplete_group_refill(monkeypatch):
    fake_tq = _FakeTransferQueue({})
    fake_tq.add_group("broken", status="failure", trajectories=1)
    _patch_transfer_queue(monkeypatch, fake_tq)
    refill_calls = []
    trainer = _make_trainer(refill_fn=lambda n: refill_calls.append(n), train_batch_size=1)
    trainer.config.reward = _streaming_config().reward
    trainer.config.trainer.use_v1 = True

    def check():
        raise ArtifactContractError("preview artifact is absent")

    trainer.agent_loop_manager = SimpleNamespace(raise_if_reward_failed=check)
    with pytest.raises(ArtifactContractError, match="preview artifact is absent"):
        _sample(trainer, 1)
    assert not refill_calls
    assert "broken_0_0" in fake_tq.items["train"]


@pytest.mark.asyncio
@pytest.mark.parametrize("media_failure", [False, True])
async def test_required_engine_failure_prevents_prompt_replacement(monkeypatch, media_failure):
    fake_tq = FakeTQClient().install(monkeypatch)
    fake_tq.seed_prompt("broken", step=1)
    worker = object.__new__(DiffusionAgentLoopWorkerTQ.__ray_metadata__.modified_class)
    worker.background_tasks = set()
    worker._closing = False
    worker._fatal_reward_error = None
    worker._unresolved_publications = {}
    worker._orphaned_rows = set()
    worker.rollout_config = SimpleNamespace(n=2)
    worker.config = OmegaConf.create(
        {
            "algorithm": {},
            "trainer": {"v1": {"trainer_mode": "sync", "sampler": {"drop_incomplete_groups": True}}},
        }
    )
    worker.async_reward_client = SimpleNamespace(
        requires_drain=True, compute_score=AsyncMock(side_effect=RuntimeError("Required sub-reward 'ocr' failed"))
    )

    async def run(params, *, session_id, **kwargs):
        if session_id == 1:
            if media_failure:
                raise ArtifactContractError("missing preview")
            return SimpleNamespace(reward_score=1.0)
        output = SimpleNamespace(reward_score=None, num_turns=1, extra_fields={})
        await worker._compute_score(output, torch.ones(1, 2), torch.zeros(1, 3, 2, 2), {})

    worker._run_agent_loop = run
    worker._write_trajectories_to_tq = AsyncMock()
    await worker._run_prompt({"uid": "broken"}, {}, {"validate": False}, 0)
    assert fake_tq.tags()["broken"]["status"] == "failure"

    trainer = _make_trainer(refill_fn=lambda n: pytest.fail("unexpected replacement"), train_batch_size=1)
    trainer.config.trainer.use_v1 = True
    trainer.config.reward = _streaming_config().reward
    trainer.config.reward.models = {"ocr": {"backend": "engine", "offload": False, "rollout": {"name": "vllm"}}}
    trainer.agent_loop_manager = worker
    error, message = (ArtifactContractError, "missing preview") if media_failure else (RuntimeError, "ocr")
    with pytest.raises(error, match=message):
        _sample(trainer, 1)
    worker._write_trajectories_to_tq.assert_not_awaited()
    assert list(fake_tq.tags()) == ["broken"]


@pytest.mark.parametrize("failure", [None, "init", "fit", "close", "models", "fit_and_close"])
def test_runner_failure_orders_streaming_shutdown(monkeypatch, failure):
    events = []

    def phase(name):
        events.append(name)
        if failure == name or (failure == "fit_and_close" and name in {"fit", "close"}):
            raise ValueError(name)

    async def close_models():
        phase("models")

    trainer = SimpleNamespace(
        init=lambda: phase("init"),
        fit=lambda _: phase("fit"),
        reward_loop_manager=SimpleNamespace(
            multi_reward_model_manager=SimpleNamespace(close_native_models=close_models)
        ),
    )
    monkeypatch.setattr("verl_omni.trainer.main_diffusion_v1.available_physical_cores", lambda: 2)
    runner = DiffusionTaskRunnerV1.__ray_metadata__.modified_class()
    worker = SimpleNamespace(close_reward_streaming=SimpleNamespace(remote=lambda: "agent"))
    manager = SimpleNamespace(agent_loop_workers=[worker])
    monkeypatch.setattr(runner, "init_agent_loop_manager", lambda: setattr(runner, "agent_loop_manager", manager))
    monkeypatch.setattr("verl_omni.trainer.diffusion.v1.get_diffusion_trainer_cls", lambda mode: lambda config: trainer)
    monkeypatch.setattr("verl_omni.trainer.main_diffusion_v1.ray.wait", lambda refs, **kwargs: phase("settled"))
    monkeypatch.setattr("verl_omni.trainer.main_diffusion_v1.ray.get", lambda refs: phase("close"))
    monkeypatch.setattr(tq, "init", lambda _: phase("tq_init"))
    monkeypatch.setattr(tq, "close", lambda: phase("tq_close"))

    if failure == "fit_and_close":
        with pytest.raises(BaseExceptionGroup) as errors:
            runner.run(_streaming_config())
        assert [str(error) for error in errors.value.exceptions] == ["fit", "close"]
    elif failure:
        with pytest.raises(ValueError, match=failure):
            runner.run(_streaming_config())
    else:
        runner.run(_streaming_config())
    expected = ["tq_init", "init"]
    if failure != "init":
        expected += ["fit", "settled", "close"]
    expected += ["models", "tq_close"]
    assert events == expected
