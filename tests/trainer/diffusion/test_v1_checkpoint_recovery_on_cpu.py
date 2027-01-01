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
"""Checkpoint round-trip and in-flight recovery of the diffusion data actor."""

import logging
import os
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import transfer_queue as tq
from omegaconf import OmegaConf, open_dict
from tensordict import NonTensorData
from verl.trainer.utils.skip import SkipManager
from verl.utils.tensor import tensordict_utils as tu

from verl_omni.trainer.diffusion.v1.streaming_dataloader import (
    DiffusionStreamingDataloaderAsync,
    resolve_watermark_batches,
)

ASYNC_MODES = ["separate_async", "colocate_async"]


def _async_actor(trainer_mode="colocate_async", **config) -> DiffusionStreamingDataloaderAsync:
    """Build the async diffusion data actor without a dataset or coordinator."""
    actor = DiffusionStreamingDataloaderAsync.__new__(DiffusionStreamingDataloaderAsync)
    actor.config = OmegaConf.create({"data": {}, "trainer": {"v1": {"sampler": {}}}, **config})
    actor.trainer_mode = trainer_mode
    actor.global_steps = 0
    actor._sample_refill_deadline = None
    actor._init_replay_state(
        max_off_policy_threshold=8,
        max_off_policy_strategy="drop",
        sampler_kwargs={},
        poll_interval=2.0,
    )
    return actor


@pytest.mark.parametrize("trainer_mode", ASYNC_MODES)
def test_async_checkpoint_round_trips_dataloader_and_transfer_queue(monkeypatch, tmp_path, caplog, trainer_mode):
    actor = _async_actor(trainer_mode)
    checkpoint_dir = tmp_path / "global_step_4"
    restored_cursors = []
    actor.train_dataloader = SimpleNamespace(state_dict=lambda: {"cursor": 2}, load_state_dict=restored_cursors.append)
    saved, loaded, reissued = [], [], []

    def save_transfer_queue(path, **kwargs):
        Path(path).mkdir(parents=True)
        saved.append((path, kwargs))

    monkeypatch.setattr(tq, "save_checkpoint", save_transfer_queue, raising=False)
    monkeypatch.setattr(tq, "load_checkpoint", loaded.append, raising=False)
    monkeypatch.setattr(SkipManager, "set_step", lambda step: None)
    actor._reissue_inflight_prompts = lambda partition_id="train": reissued.append(partition_id) or 0
    actor._ensure_coordinator = lambda: None  # the background coordinator loop is not under test

    actor.save_checkpoint(str(checkpoint_dir), 4)
    assert actor.load_checkpoint(str(checkpoint_dir), 4) == {"streaming_dataloader/reissued_groups": 0.0}

    tq_checkpoint = os.path.join(os.path.abspath(str(checkpoint_dir)), "transfer_queue")
    assert saved == [(tq_checkpoint, {"metadata": {"global_steps": 4}})]
    assert loaded == [tq_checkpoint]
    assert restored_cursors == [{"cursor": 2}]
    assert actor.global_steps == 4
    assert reissued == ["train"]

    # A missing TransferQueue checkpoint only warns: the cursor is restored, in-flight state is not.
    Path(tq_checkpoint).rmdir()
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="verl.trainer.ppo.v1.streaming_dataloader"):
        actor.load_checkpoint(str(checkpoint_dir), 4)
    assert "Skipping TransferQueue restore because" in caplog.text
    assert loaded == [tq_checkpoint]

    # A missing dataloader cursor is fatal for an async restore.
    Path(checkpoint_dir, "data.pt").unlink()
    with pytest.raises(RuntimeError, match="StreamingDataloader restore requires"):
        actor.load_checkpoint(str(checkpoint_dir), 4)


def test_reissue_restarts_only_inflight_prompt_groups(monkeypatch):
    pending = "pending"
    running = "running"
    finished = "finished"
    items = {
        pending: {"is_prompt": True, "status": "pending", "global_steps": 2},
        running: {"is_prompt": True, "status": "running", "global_steps": 2},
        finished: {"is_prompt": True, "status": "finished", "global_steps": 2},
        f"{pending}_0_0": {"is_prompt": False, "global_steps": 2},
        f"{running}_0_0": {"is_prompt": False, "global_steps": 2},
        f"{finished}_0_0": {"is_prompt": False, "global_steps": 2},
        "consumed_0_0": {"is_prompt": False, "global_steps": 2},
    }
    prompt_batch = tu.get_tensordict(
        {
            "uid": [pending, running],
            "raw_prompt": ["prompt-pending", "prompt-running"],
            "index": torch.tensor([0, 1]),
        }
    )
    tu.assign_non_tensor_data(prompt_batch, "global_steps", 2)
    cleared, updated, submitted = [], [], []

    monkeypatch.setattr(tq, "kv_list", lambda partition_id: {partition_id: deepcopy(items)})
    monkeypatch.setattr(tq, "kv_batch_get", lambda *, keys, partition_id: prompt_batch)
    monkeypatch.setattr(tq, "kv_clear", lambda *, keys, partition_id: cleared.extend(keys))
    monkeypatch.setattr(tq, "kv_batch_put", lambda **kwargs: updated.append(kwargs))

    actor = _async_actor(actor_rollout_ref={"rollout": {"seed": None}})
    actor.global_steps = 8
    actor.agent_loop_manager = SimpleNamespace(generate_sequences=submitted.append)

    def fail_clear(*, keys, partition_id):
        raise ConnectionError("trajectory cleanup failed")

    with monkeypatch.context() as failure:
        failure.setattr(tq, "kv_clear", fail_clear)
        with pytest.raises(ConnectionError, match="trajectory cleanup failed"):
            actor._reissue_inflight_prompts()
    assert not updated and not submitted

    assert actor._reissue_inflight_prompts() == 2
    assert set(cleared) == {f"{pending}_0_0", f"{running}_0_0", "consumed_0_0"}
    assert f"{finished}_0_0" not in cleared
    assert len(updated) == 1
    assert updated[0]["keys"] == [pending, running]
    assert updated[0]["tags"] == [
        {"is_prompt": True, "status": "pending", "global_steps": 8},
        {"is_prompt": True, "status": "pending", "global_steps": 8},
    ]
    assert set(updated[0]["fields"].keys()) == {"uid", "raw_prompt", "index"}
    assert submitted == [prompt_batch]


@pytest.mark.parametrize("seed", [None, 7])
def test_reissue_uses_the_resumed_steps_rollout_seed(monkeypatch, seed):
    inflight = ["pending", "running"]
    items = {uid: {"is_prompt": True, "status": "pending", "global_steps": 2} for uid in inflight}
    prompt_batch = tu.get_tensordict(
        {
            "uid": inflight,
            "raw_prompt": ["prompt-pending", "prompt-running"],
            "index": torch.tensor([0, 0]),
            "rollout_seed_index": torch.tensor([4, 5]),
            "rollout_seed": torch.tensor([40, 41]),
        }
    )
    updated, submitted = [], []

    monkeypatch.setattr(tq, "kv_list", lambda partition_id: {partition_id: deepcopy(items)})
    monkeypatch.setattr(tq, "kv_batch_get", lambda *, keys, partition_id: prompt_batch)
    monkeypatch.setattr(tq, "kv_batch_put", lambda **kwargs: updated.append(kwargs))

    actor = _async_actor(data={"train_batch_size": 2}, actor_rollout_ref={"rollout": {"seed": seed}})
    actor.global_steps = 8
    actor._rollout_seed_step = None
    actor._rollout_seed_next_index = 0
    actor.agent_loop_manager = SimpleNamespace(generate_sequences=submitted.append)

    assert actor._reissue_inflight_prompts() == 2
    assert "rollout_seed" not in updated[0]["fields"].keys()
    if seed is None:
        assert "rollout_seed" not in submitted[0].keys()
        return

    resumed_seed = submitted[0].get("rollout_seed")
    assert isinstance(resumed_seed, NonTensorData) and resumed_seed.data == seed + 8 - 1
    assert [int(v) for v in submitted[0]["rollout_seed_index"]] == [0, 1]
    assert [int(v) for v in updated[0]["fields"]["rollout_seed_index"]] == [0, 1]

    # Watermark prompts submitted after the reissue in the same step take the next positions.
    actor.train_dataloader_it = iter([{"raw_prompt": np.array(["p0", "p1"], dtype=object)}])
    actor._gen_batch_seq = 0
    actor._effective_generation_batch_size = 2
    actor.gen_batch_size = 2
    warmup = actor._next_train_batch(2)
    assert warmup["rollout_seed"] == resumed_seed.data
    assert [int(v) for v in warmup["rollout_seed_index"]] == [2, 3]


@pytest.mark.parametrize("trainer_mode", ASYNC_MODES)
@pytest.mark.parametrize(
    ("statuses", "expected_prompts"),
    [([], 4), (["finished"], 4), (["running", "finished"], 3), (["pending"] * 4, 0)],
)
def test_watermark_refill_counts_unfinished_sessions_only(monkeypatch, trainer_mode, statuses, expected_prompts):
    """The watermark tracks pending/running sessions; finished groups awaiting sampling do not reduce it."""
    actor = _async_actor(
        trainer_mode,
        data={"train_batch_size": 2},
        algorithm={},
        actor_rollout_ref={"rollout": {"n": 1}},
        trainer={"v1": {trainer_mode: {"num_warmup_batches": 2}, "sampler": {}}},
    )
    with open_dict(actor.config):
        # __init__ resolves the diffusion num_warmup_batches fallback before verl reads watermark_batches.
        mode_cfg = actor.config.trainer.v1[trainer_mode]
        mode_cfg.watermark_batches = resolve_watermark_batches(mode_cfg)
    actor._init_refill_policy()
    assert actor.watermark_sessions == 4
    for index, status in enumerate(statuses):
        getattr(actor, f"{status}_keys")["train"].add(f"prompt-{index}")

    dispatched = []
    actor._refill_exact = lambda count: dispatched.append(count) or count

    assert actor._refill_to_watermark() == expected_prompts
    assert dispatched == ([expected_prompts] if expected_prompts else [])
