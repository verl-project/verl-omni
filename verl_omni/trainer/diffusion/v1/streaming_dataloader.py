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
"""Diffusion StreamingDataloader actors on top of verl's V1 data actors.

The diffusion trainer keeps its data-path semantics here instead of the trainer:
verl-omni datasets and collate, the ``index`` / ``gen_batch_seq`` row fields,
rollout seed assignment, the sync ``drop_incomplete_groups`` replacement policy,
and the diffusion agent-loop manager.
"""

import asyncio
import logging
import os
import time
import uuid
from collections import Counter, defaultdict
from collections.abc import Mapping
from typing import Any

import numpy as np
import ray
import torch
import transfer_queue as tq
from omegaconf import DictConfig, open_dict
from torchdata.stateful_dataloader import StatefulDataLoader
from verl.trainer.ppo.v1 import tq_schema
from verl.trainer.ppo.v1.streaming_dataloader import (
    StreamingDataloader,
    StreamingDataloaderAsync,
    _accumulate_eviction_metrics,
    _RequestKind,
)
from verl.trainer.utils.skip import SkipManager
from verl.utils.misc.import_utils import load_class_from_fqn
from verl.utils.tensor import tensordict_utils as tu

from verl_omni.agent_loop.diffusion_agent_loop_tq import DiffusionAgentLoopManagerTQ, wait_for_agent_rpcs
from verl_omni.trainer.utils.skip.manager import upstream_skip_config
from verl_omni.utils.dataset.rl_dataset import create_rl_dataset, create_rl_sampler, get_collate_fn
from verl_omni.utils.distributed.determinism import determinism_generator
from verl_omni.utils.distributed.tq_publication import (
    TAG_PUBLICATION_ATTEMPT_ID,
    TAG_PUBLICATION_EXPECTED_COUNT,
    validate_committed_group,
    validate_publication_version,
)
from verl_omni.workers.config.reward import named_streaming_enabled
from verl_omni.workers.rollout.diffusion_llm_server import DEFAULT_REQUEST_TIMEOUT_S

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))


def resolve_poll_interval(trainer_mode: str, configured) -> float:
    """Return the TQ poll cadence; ``None`` keeps the diffusion defaults (fast sync, 2 s separate_async)."""
    if configured is None:
        return 2.0 if trainer_mode == "separate_async" else 0.05
    return float(configured)


def resolve_watermark_batches(mode_config, default: float = 2) -> float:
    """Return the in-flight watermark in batches, honouring a configured ``num_warmup_batches`` fallback."""
    watermark = mode_config.get("watermark_batches", None)
    if watermark is None:
        watermark = mode_config.get("num_warmup_batches", None)
    return float(default if watermark is None else watermark)


class _DiffusionDataloaderMixin:
    """Dataset, prompt dispatch and manager defaults shared by the sync and async diffusion actors."""

    def _init_replay_state(self, **kwargs) -> None:
        super()._init_replay_state(**kwargs)
        self._discardable_keys: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))

    def _register_prompt_group(
        self,
        partition_id: str,
        uid: str,
        prompt_tag: Mapping[str, Any],
        uid_rows: Mapping[str, dict[str, Any]],
    ) -> None:
        self.prompt_global_steps[partition_id][uid] = prompt_tag["global_steps"]
        status = prompt_tag["status"]
        allow_partial = partition_id == "val" or (self.trainer_mode == "sync" and not self.drop_incomplete_groups)
        is_valid, keep_keys, discard_keys = validate_committed_group(
            uid, prompt_tag, uid_rows, allow_partial=allow_partial
        )
        if not is_valid and (status == "finished" or (status == "failure" and allow_partial)):
            logger.warning(
                "Rejecting incomplete or mismatched group uid=%s in partition=%s "
                "(status=%r, expected=%r, attempt_id=%r, observed_rows=%d)",
                uid,
                partition_id,
                status,
                prompt_tag.get(TAG_PUBLICATION_EXPECTED_COUNT),
                prompt_tag.get(TAG_PUBLICATION_ATTEMPT_ID),
                len(uid_rows),
            )
        if status == "pending":
            self.pending_keys[partition_id].add(uid)
        elif status == "running":
            self.running_keys[partition_id].add(uid)
        elif status == "finished":
            (self.finished_keys if is_valid else self.failure_keys)[partition_id].add(uid)
        elif status == "failure":
            self.failure_keys[partition_id].add(uid)
        else:
            raise ValueError(f"Unknown status: {status}")

        partition = self.partitions[partition_id]
        partition.update((key, tag) for key, tag in uid_rows.items() if key in keep_keys)
        if discard_keys:
            self._discardable_keys[partition_id][uid].update(discard_keys)

    def _sync_metadata_from_transfer_queue(self) -> None:
        """Validate prompt manifests and trajectory tags from the same queue snapshot."""
        self.partitions.clear()
        self.prompt_global_steps.clear()
        self._discardable_keys.clear()
        for status_keys in (*self._prompt_status_sets(), *self._session_status_sets()):
            status_keys.clear()
        session_buckets = {
            tq_schema.SESSION_RUNNING: self.running_session_keys,
            tq_schema.SESSION_FINISHED: self.finished_session_keys,
            tq_schema.SESSION_FAILURE: self.failure_session_keys,
        }
        for partition_id, items in (tq.kv_list() or {}).items():
            prompts = {}
            rows: dict[str, dict[str, dict]] = defaultdict(dict)
            for key, tag in items.items():
                if tq_schema.is_prompt_tag(tag):
                    prompts[key] = tag
                elif tq_schema.is_session_tag(tag):
                    if tag["status"] not in session_buckets:
                        raise ValueError(f"Unknown session status: {tag['status']}")
                    session_buckets[tag["status"]][partition_id].add(key)
                else:
                    rows[tq_schema.uid_of(key)][key] = tag
            for uid, prompt in prompts.items():
                self._register_prompt_group(partition_id, uid, prompt, rows.pop(uid, {}))
            for orphaned in rows.values():
                for key, tag in orphaned.items():
                    validate_publication_version(tag, key=key)

    def _clear_rejected_rows(self, partition_id: str, uids: set[str]) -> None:
        rejected = self._discardable_keys[partition_id]
        keys = [key for uid in uids for key in rejected.get(uid, ())]
        if keys:
            tq.kv_clear(partition_id=partition_id, keys=keys)
            for uid in uids:
                rejected.pop(uid, None)

    def _clear_groups(self, partition_id: str, uids: set[str]) -> None:
        self._clear_rejected_rows(partition_id, uids)
        super()._clear_groups(partition_id, uids)

    def _materialize_batch(
        self, partition_id: str, selected_prompt_uids: list[str], partition_snapshot: dict[str, dict]
    ) -> tq.KVBatchMeta:
        self._clear_rejected_rows(partition_id, set(selected_prompt_uids))
        return super()._materialize_batch(partition_id, selected_prompt_uids, partition_snapshot)

    def _build_train_dataloader(self, tokenizer, processor) -> None:
        config = self.config
        self.gen_batch_size = self._generation_batch_size()
        train_dataset = create_rl_dataset(
            config.data.train_files,
            config.data,
            tokenizer,
            processor,
            max_samples=config.data.get("train_max_samples", -1),
        )
        self.train_dataset_size = len(train_dataset)
        self.steps_per_epoch = self.train_dataset_size // config.data.train_batch_size
        self.train_dataloader = StatefulDataLoader(
            dataset=train_dataset,
            batch_size=self.gen_batch_size,
            num_workers=config.data["dataloader_num_workers"],
            drop_last=True,
            collate_fn=get_collate_fn(config.data),
            sampler=create_rl_sampler(config.data, train_dataset),
            generator=determinism_generator(config),
        )
        self.train_dataloader_it = None
        # Per-run monotonic generation-batch number; pairs with the batch-local
        # ``index`` so TQ row ordering survives multi-batch sampling paths.
        self._gen_batch_seq = 0
        # Prompts already given a rollout seed position in ``_rollout_seed_step``.
        self._rollout_seed_step = None
        self._rollout_seed_next_index = 0

    def _generation_batch_size(self) -> int:
        if (cached := getattr(self, "_effective_generation_batch_size", None)) is not None:
            return cached
        sampler_config = self.config.trainer.v1.sampler
        exact_refill = (
            sampler_config.get("drop_incomplete_groups", False)
            or sampler_config.get("sync_refill_failed_groups", False)
            or self.trainer_mode != "sync"
        )
        if exact_refill:
            configured_batch_size = self.config.data.get("gen_batch_size", None)
            if configured_batch_size not in (None, 1):
                logger.warning(
                    "data.gen_batch_size=%s is overridden to 1 because exact replay-buffer refill is enabled",
                    configured_batch_size,
                )
            effective_batch_size = 1
        else:
            effective_batch_size = self.config.data.get("gen_batch_size", None) or self.config.data.train_batch_size
        self._effective_generation_batch_size = effective_batch_size
        return effective_batch_size

    def init_agent_loop_manager(
        self,
        *,
        llm_client,
        teacher_client=None,
        reward_loop_worker_handles=None,
    ) -> dict[str, int | None]:
        """Attach the diffusion agent-loop manager (or the configured subclass) and its clients."""
        manager_fqn = self.config.actor_rollout_ref.rollout.get("agent", {}).get("agent_loop_manager_class")
        manager_cls = (
            load_class_from_fqn(manager_fqn, "AgentLoopManager") if manager_fqn else DiffusionAgentLoopManagerTQ
        )
        self.agent_loop_manager = manager_cls.create(
            config=self.config,
            llm_client=llm_client,
            teacher_client=teacher_client,
            reward_loop_worker_handles=reward_loop_worker_handles,
        )
        return self.get_train_dataloader_info()

    def shutdown(self) -> None:
        manager = getattr(self, "agent_loop_manager", None)
        if manager is not None:
            if named_streaming_enabled(self.config):
                wait_for_agent_rpcs(worker.close_reward_streaming.remote() for worker in manager.agent_loop_workers)
            elif self._agent_loop_workers_close(manager):
                wait_for_agent_rpcs((worker.close.remote() for worker in manager.agent_loop_workers), timeout=30)
        super().shutdown()

    def _agent_loop_workers_close(self, manager) -> bool:
        """The default manager's workers close; a custom manager's only when their class defines ``close``."""
        if not self.config.actor_rollout_ref.rollout.agent.get("agent_loop_manager_class"):
            return True
        worker_cls = getattr(manager, "agent_loop_workers_class", None)
        return callable(getattr(worker_cls, "close", None))

    def _raise_fatal_reward_error(self) -> None:
        """Surface a fatal background reward error from the agent-loop workers."""
        manager = getattr(self, "agent_loop_manager", None)
        if manager is not None and named_streaming_enabled(self.config):
            manager.raise_if_reward_failed()

    def _refill_exact(self, num_prompts: int) -> int:
        # A failed required reward stops the sample before any failed group is replaced.
        self._raise_fatal_reward_error()
        return super()._refill_exact(num_prompts)

    async def sample(self, global_steps: int, batch_size: int, partition_id: str = "train", prompts=None):
        """Propagate fatal background reward errors even if replay cannot materialize a batch."""
        try:
            return await super().sample(global_steps, batch_size, partition_id, prompts)
        finally:
            self._raise_fatal_reward_error()

    def _fetch_one_gen_batch(self) -> tu.TensorDict:
        if self.train_dataloader_it is None:
            self.train_dataloader_it = iter(self.train_dataloader)
        try:
            batch_dict = next(self.train_dataloader_it)
        except StopIteration:
            self.train_dataloader_it = iter(self.train_dataloader)
            batch_dict = next(self.train_dataloader_it)
        batch_dict["uid"] = np.array([str(uuid.uuid4()) for _ in range(len(batch_dict["raw_prompt"]))], dtype=object)
        batch_dict["index"] = np.arange(len(batch_dict["raw_prompt"]))
        batch_dict["gen_batch_seq"] = np.full(len(batch_dict["raw_prompt"]), self._gen_batch_seq)
        self._gen_batch_seq += 1
        return tu.get_tensordict(batch_dict)

    def _next_train_batch(self, num_prompts: int) -> tu.TensorDict:
        if num_prompts <= 0 or num_prompts % self.gen_batch_size != 0:
            raise ValueError(
                f"num_prompts ({num_prompts}) must be a positive multiple of gen_batch_size ({self.gen_batch_size})"
            )
        chunks = [self._fetch_one_gen_batch() for _ in range(num_prompts // self.gen_batch_size)]
        batch = chunks[0] if len(chunks) == 1 else tu.concat_tensordict(chunks)
        tu.assign_non_tensor_data(batch, "global_steps", self.global_steps)
        self._assign_rollout_seed(batch, num_prompts)
        return batch

    def _assign_rollout_seed(self, batch: tu.TensorDict, num_prompts: int) -> None:
        rollout_seed_cfg = self.config.actor_rollout_ref.rollout.get("seed")
        if rollout_seed_cfg is None:
            return
        tu.assign_non_tensor_data(batch, "rollout_seed", int(rollout_seed_cfg) + self.global_steps - 1)
        # ``index`` restarts in every generation batch, and refills reuse this
        # step's seed base, so seed from the position among the step's prompts.
        if self._rollout_seed_step != self.global_steps:
            self._rollout_seed_step = self.global_steps
            self._rollout_seed_next_index = 0
        start = self._rollout_seed_next_index
        self._rollout_seed_next_index += num_prompts
        batch["rollout_seed_index"] = torch.arange(start, start + num_prompts, dtype=torch.int64)

    def _validate_drop_incomplete_groups(self) -> None:
        """``drop_incomplete_groups`` is a sync-only policy with a positive refill-round limit."""
        sampler_cfg = self.config.trainer.v1.sampler
        self.drop_incomplete_groups = bool(sampler_cfg.get("drop_incomplete_groups", False))
        max_refill_rounds = sampler_cfg.get("max_incomplete_group_refill_rounds", 3)
        if self.drop_incomplete_groups:
            if self.trainer_mode != "sync":
                raise ValueError("drop_incomplete_groups is only supported with trainer_mode='sync'")
            if isinstance(max_refill_rounds, bool) or not isinstance(max_refill_rounds, int) or max_refill_rounds <= 0:
                raise ValueError("max_incomplete_group_refill_rounds must be a positive integer")
        self.max_incomplete_group_refill_rounds = max_refill_rounds

    @staticmethod
    def _trajectory_uid(key: str) -> str:
        parts = key.rsplit("_", 2)
        return parts[0] if len(parts) == 3 else key

    def _reissue_inflight_prompts(self, partition_id: str = "train") -> int:
        """Restart checkpointed pending and running prompt groups as whole groups with fresh seeds."""
        items = (tq.kv_list(partition_id) or {}).get(partition_id, {})
        inflight_uids = [
            key
            for key, tag in items.items()
            if tag.get("is_prompt", False) and tag.get("status") in ("pending", "running")
        ]
        prompt_uids = {key for key, tag in items.items() if tag.get("is_prompt", False)}
        inflight_uid_set = set(inflight_uids)
        # Checkpoints precede the sampled rows' final clear in fit(). Rows
        # without a prompt were already consumed; unfinished groups restart.
        discarded_trajectory_keys = [
            key
            for key, tag in items.items()
            if not tag.get("is_prompt", False)
            and (self._trajectory_uid(key) in inflight_uid_set or self._trajectory_uid(key) not in prompt_uids)
        ]
        if discarded_trajectory_keys:
            tq.kv_clear(keys=discarded_trajectory_keys, partition_id=partition_id)
        if not inflight_uids:
            return 0

        batch = tq.kv_batch_get(keys=inflight_uids, partition_id=partition_id)
        tu.assign_non_tensor_data(batch, "global_steps", self.global_steps)
        # Checkpoints from earlier builds may contain per-prompt seeds.
        batch.pop("rollout_seed", None)
        self._assign_rollout_seed(batch, len(inflight_uids))
        tags = [{"is_prompt": True, "status": "pending", "global_steps": self.global_steps} for _ in inflight_uids]
        from tensordict.tensorclass import NonTensorData

        tq.kv_batch_put(
            keys=inflight_uids,
            partition_id=partition_id,
            tags=tags,
            fields=batch.select(*[key for key in batch.keys() if not isinstance(batch.get(key), NonTensorData)]),
        )
        self.agent_loop_manager.generate_sequences(batch)

        logger.info(
            "Re-issued %d in-flight prompts for step %d; cleared %d discarded trajectories",
            len(inflight_uids),
            self.global_steps,
            len(discarded_trajectory_keys),
        )
        return len(inflight_uids)


class DiffusionStreamingDataloader(_DiffusionDataloaderMixin, StreamingDataloader):
    """Sync diffusion data actor: on-demand dispatch, fast polling and optional failed-group replacement."""

    def __init__(
        self,
        *,
        config: DictConfig,
        tokenizer,
        processor,
        llm_client=None,
        teacher_client=None,
        reward_loop_worker_handles=None,
        filter_groups_metric: str | None = None,
    ):
        with open_dict(config):
            sampler_cfg = config.trainer.v1.sampler
            sampler_cfg.poll_interval = resolve_poll_interval(
                config.trainer.v1.trainer_mode, sampler_cfg.get("poll_interval", None)
            )
        super().__init__(
            config=upstream_skip_config(config),
            tokenizer=tokenizer,
            processor=processor,
            llm_client=llm_client,
            teacher_client=teacher_client,
            reward_loop_worker_handles=reward_loop_worker_handles,
            filter_groups_metric=filter_groups_metric,
        )

    def _init_refill_policy(self) -> None:
        super()._init_refill_policy()
        self._validate_drop_incomplete_groups()
        self._failed_refill_rounds = 0

    async def _execute_sample(self, global_steps, batch_size, partition_id, prompts):
        """Sync sampling with exact failed-group replacement (no DAPO path in the diffusion trainer)."""
        self.global_steps = global_steps
        SkipManager.set_step(global_steps)
        if prompts is not None:
            self._submit_batch_to_rollout(prompts, partition_id)
        elif partition_id == "train":
            self._refill_exact(batch_size)
        self._failed_refill_rounds = 0
        acc_metrics: dict = {}
        while True:
            sampleable_keys, metrics, _, failed_count = self._poll_and_evict(global_steps, partition_id)
            if metrics:
                _accumulate_eviction_metrics(acc_metrics, metrics)
            if failed_count > 0 and partition_id != "val":
                # Every dropped group is replaced one-for-one, even when enough finished groups remain.
                self._refill_exact(failed_count)
                continue
            if len(sampleable_keys) >= batch_size:
                break
            self._maybe_log_progress(partition_id)
            await asyncio.sleep(self.poll_interval)

        selected_uids, partition_snapshot, _ = self._select_prompt_uids(partition_id, sampleable_keys, batch_size)
        selected_set = set(selected_uids)
        if partition_id != "val" and not any(tq_schema.uid_of(key) in selected_set for key in partition_snapshot):
            message = "Sync sampling selected terminal groups with no materializable trajectories."
            if not self.sync_refill_failed_groups:
                message += " Enable trainer.v1.sampler.sync_refill_failed_groups to replace failed groups."
            raise RuntimeError(message)
        batch = self._materialize_batch(partition_id, selected_uids, partition_snapshot)
        return batch, acc_metrics, len(batch)

    def _terminal_eviction_reasons(
        self, global_steps: int, partition_id: str
    ) -> tuple[set[str], set[str], set[str], Counter]:
        if not (self.drop_incomplete_groups and partition_id != "val"):
            return super()._terminal_eviction_reasons(global_steps, partition_id)
        # Any failed session drops the whole group; the sample loop submits exact replacements.
        return set(), set(), set(self.failure_keys[partition_id]), Counter()

    def _evict_terminal_groups(
        self, global_steps: int, partition_id: str, eviction_reasons
    ) -> tuple[set[str], int, int, dict]:
        failed_uids = eviction_reasons[2]
        if not (self.drop_incomplete_groups and failed_uids):
            return super()._evict_terminal_groups(global_steps, partition_id, eviction_reasons)
        self._failed_refill_rounds += 1
        max_refill_rounds = self.max_incomplete_group_refill_rounds
        if self._failed_refill_rounds > max_refill_rounds:
            raise RuntimeError(
                f"Exceeded max_incomplete_group_refill_rounds={max_refill_rounds} while replacing failed rollout groups"
            )
        failed_trajectory_keys = [
            key for key in self.partitions[partition_id] if self._trajectory_uid(key) in failed_uids
        ]
        rejected = self._discardable_keys[partition_id]
        failed_trajectory_keys.extend(key for uid in failed_uids for key in rejected.get(uid, ()))
        num_failed = len(failed_uids)
        result = super()._evict_terminal_groups(global_steps, partition_id, eviction_reasons)
        result[3].update(
            {
                "training/rollout_failure/evicted_groups": num_failed,
                "training/rollout_failure/evicted_trajectories": len(failed_trajectory_keys),
                "training/rollout_failure/refilled_prompts": num_failed,
                "training/rollout_failure/refill_rounds": 1,
            }
        )
        logger.warning(
            "Evicted %d incomplete rollout groups and submitted exact replacements (round %d/%d)",
            num_failed,
            self._failed_refill_rounds,
            max_refill_rounds,
        )
        return result


class DiffusionStreamingDataloaderAsync(_DiffusionDataloaderMixin, StreamingDataloaderAsync):
    """Async diffusion data actor: watermark coordinator with the diffusion dataset, seeds and manager."""

    def __init__(
        self,
        *,
        config: DictConfig,
        tokenizer,
        processor,
        llm_client=None,
        teacher_client=None,
        reward_loop_worker_handles=None,
        filter_groups_metric: str | None = None,
    ):
        with open_dict(config):
            sampler_cfg = config.trainer.v1.sampler
            sampler_cfg.poll_interval = resolve_poll_interval(
                config.trainer.v1.trainer_mode, sampler_cfg.get("poll_interval", None)
            )
            mode_cfg = config.trainer.v1[config.trainer.v1.trainer_mode]
            mode_cfg.watermark_batches = resolve_watermark_batches(mode_cfg)
        self._sample_refill_deadline: float | None = None
        super().__init__(
            config=upstream_skip_config(config),
            tokenizer=tokenizer,
            processor=processor,
            llm_client=llm_client,
            teacher_client=teacher_client,
            reward_loop_worker_handles=reward_loop_worker_handles,
            filter_groups_metric=filter_groups_metric,
        )

    def _init_replay_state(self, **kwargs) -> None:
        super()._init_replay_state(**kwargs)
        self._refresh_after_eviction = False

    def _init_refill_policy(self) -> None:
        super()._init_refill_policy()
        self._validate_drop_incomplete_groups()

    async def sample_after_reclaim(
        self, global_steps: int, batch_size: int, prompts: tu.TensorDict | None = None
    ) -> tuple[tq.KVBatchMeta, dict, int]:
        """Sample the first training batch after a verified hybrid switch."""
        self._refresh_after_eviction = True
        try:
            return await self.sample(global_steps, batch_size, "train", prompts)
        finally:
            self._refresh_after_eviction = False

    def poll_once(self, global_steps: int, partition_id: str, target_count: int) -> tuple[set[str], dict, bool]:
        keys, metrics, ready = super().poll_once(global_steps, partition_id, target_count)
        if self._refresh_after_eviction and target_count > 0:
            self._refresh_after_eviction = False
            if metrics and ready:
                # A separate count would have removed evictions before selecting among equal-age groups.
                keys, extra, ready = super().poll_once(global_steps, partition_id, target_count)
                _accumulate_eviction_metrics(metrics, extra)
        return keys, metrics, ready

    async def _submit_request(self, kind, global_steps, partition_id, **kwargs):
        if self.trainer_mode == "colocate_async" and kind is _RequestKind.SAMPLE and partition_id == "train":
            timeout_s = self.config.trainer.v1.colocate_async.get("request_timeout_s", DEFAULT_REQUEST_TIMEOUT_S)
            self._sample_refill_deadline = time.monotonic() + timeout_s
        return await super()._submit_request(kind, global_steps, partition_id, **kwargs)

    def _finish_request(self, request, *, result=None, error=None):
        self._sample_refill_deadline = None
        super()._finish_request(request, result=result, error=error)

    def _refill_exact(self, num_prompts: int) -> int:
        # A colocate sample never refills past its deadline.
        deadline = self._sample_refill_deadline
        if num_prompts > 0 and deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("colocate_async sampling exhausted its rollout refill deadline")
        return super()._refill_exact(num_prompts)


DiffusionStreamingDataloaderActor = ray.remote(max_concurrency=1)(DiffusionStreamingDataloader)
DiffusionStreamingDataloaderAsyncActor = ray.remote(max_concurrency=1)(DiffusionStreamingDataloaderAsync)


def create_diffusion_streaming_dataloader_actor_cls(config):
    """Return the diffusion data actor class for the configured trainer mode."""
    if config.trainer.v1.trainer_mode == "sync":
        return DiffusionStreamingDataloaderActor
    return DiffusionStreamingDataloaderAsyncActor
