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
"""Base class of the omni v1 trainers (``omni_sync``/``omni_separate_async``).

``PPOTrainer._setup`` exposes no rendezvous-port hook. Whenever the verl pin moves,
re-diff all faithful copies against the pinned ``PPOTrainer`` methods:
``_compute_old_log_prob``, ``_init_resource_pool_mgr``, ``_setup``, and ``_step_once``.
Local changes are DIFF-marked.
"""

from __future__ import annotations

import asyncio
import logging
import math
import numbers
import sys
import tempfile
import uuid
from collections import defaultdict
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import ray
import torch
import transfer_queue as tq
from omegaconf import DictConfig, OmegaConf
from tensordict import NonTensorData, NonTensorStack, TensorDict
from transfer_queue import KVBatchMeta
from verl.checkpoint_engine import CheckpointEngineManager, RolloutPoolHandle
from verl.experimental.reward_loop import RewardLoopManager
from verl.experimental.teacher_loop import MultiTeacherModelManager
from verl.protocol import DataProto
from verl.single_controller.ray import (
    RayClassWithInitArgs,
    RayWorkerGroup,
    ResourcePoolManager,
    create_colocated_worker_cls,
)
from verl.trainer.distillation import is_distillation_enabled
from verl.trainer.ppo.core_algos import agg_loss
from verl.trainer.ppo.utils import Role, need_critic, need_reference_policy
from verl.trainer.ppo.v1.trainer_base import PPOTrainer
from verl.trainer.ppo.v1.trainer_separate_async import PPOTrainerSeparateAsync
from verl.trainer.utils.debug.metrics import calculate_debug_metrics
from verl.utils.logger.metric import reduce_metrics
from verl.utils.misc.config import omega_conf_to_dataclass
from verl.utils.misc.py_functional import rename_dict
from verl.utils.profiler import marked_timer
from verl.utils.tensor.padding import response_from_nested, response_to_nested
from verl.workers.config import CriticConfig, DistillationConfig, TrainingWorkerConfig
from verl.workers.engine_workers import ActorRolloutRefWorker, TrainingWorker
from verl.workers.utils.losses import value_loss

from verl_omni.trainer.distillation.self_distillation import (
    MEDIA_BLOCK_SPECS,
    MEDIA_BLOCK_TYPES,
    TeacherContextDecision,
    align_teacher_sequence_outputs,
    build_multimodal_teacher_prompt,
    build_neutral_teacher_outputs,
    extract_sequence_rewards,
    select_teacher_contexts,
    summarize_self_distillation_metrics,
)
from verl_omni.trainer.omni.advantage_gates import apply_advantage_gates
from verl_omni.trainer.utils.nsight import GpuMetricsProfiler
from verl_omni.trainer.utils.perf_profiler_trigger import (
    PerfProfilerTriggerController,
    ProfileWindowMixin,
    build_perf_profiler_controller,
)
from verl_omni.trainer.utils.rollout_consistency import compute_rollout_corr_metrics_from_batch
from verl_omni.trainer.utils.training_watchdog import (
    TrainingWatchdog,
    build_training_watchdog,
    report_training_watchdog,
)
from verl_omni.utils.agentic.image_gen_rollout_parse import last_user_prompt
from verl_omni.utils.distributed.net_utils import worker_group_port_ranges
from verl_omni.utils.logger.tracking import ValidationAudio, export_validation_audio, log_validation_audio
from verl_omni.utils.misc.config import resolve_lora_config
from verl_omni.workers.config.omni.distillation import is_self_distillation_enabled
from verl_omni.workers.rollout.replica import OmniLLMServerManager as LLMServerManager

__all__ = ["OmniPPOTrainer"]

logger = logging.getLogger(__name__)


def _reward_extra_step_metrics(reward_extra_infos: list[Mapping[str, Any] | None]) -> dict[str, float]:
    """Per-step aggregation of every numeric reward-extra column.

    Args:
        reward_extra_infos: One scorer-returned metrics mapping per episode
            (``extra_fields["reward_extra_info"]``), or ``None`` where a
            sample carries none.

    Returns:
        ``reward/<key>``: the column's mean over its finite values (columns
        are per-axis and sparse — a key exists only on the episodes that
        measured it — so missing and non-finite entries are skipped), and
        ``reward/<key>_never_share``: the non-finite share when any value is
        NaN or inf, so an ``inf`` latency (never spoke / never yielded) or
        an all-NaN column surfaces instead of silently averaging away.
    """
    columns: dict[str, list[float]] = defaultdict(list)
    for info in reward_extra_infos:
        if not isinstance(info, Mapping):
            continue
        for key, value in info.items():
            if isinstance(value, bool) or not isinstance(value, numbers.Real):
                continue
            columns[str(key)].append(float(value))
    metrics: dict[str, float] = {}
    for key, values in sorted(columns.items()):
        finite = [value for value in values if math.isfinite(value)]
        non_finite = len(values) - len(finite)
        if finite:
            metrics[f"reward/{key}"] = sum(finite) / len(finite)
        if non_finite:
            metrics[f"reward/{key}_never_share"] = non_finite / len(values)
    return metrics


def _extract_non_tensor_list(data: Any, field: str, batch_size: int) -> list[Any] | None:
    """Return a plain Python list of length ``batch_size`` for a non-tensor TransferQueue field."""
    if field not in data.keys():
        return None
    raw = data[field]
    if isinstance(raw, NonTensorStack):
        items = [item.data if isinstance(item, NonTensorData) else item for item in raw]
    elif isinstance(raw, NonTensorData):
        items = [raw.data] * batch_size
    elif isinstance(raw, np.ndarray):
        items = raw.tolist()
    else:
        items = [item.data if isinstance(item, NonTensorData) else item for item in list(raw)]
    return [item.item() if isinstance(item, np.generic) else item for item in items]


def _extract_sequence_rows(tensor: torch.Tensor) -> list[torch.Tensor]:
    """Unbind a jagged nested tensor or 2D tensor into per-sample 1D tensors."""
    if tensor.is_nested:
        return list(tensor.unbind())
    return [tensor[i] for i in range(tensor.size(0))]


def _extract_media_payload(item: dict[str, Any], primary_key: str, url_key: str) -> Any:
    """Extract an inline media object or URL/path from a chat content block."""
    value = item.get(primary_key)
    if value is None:
        value = item.get(url_key)
    if isinstance(value, dict) and "url" in value:
        return value["url"]
    return value


def _extract_inline_multimodal_data(raw_prompt: Any) -> dict[str, list[Any]]:
    """Collect already-decoded media payloads or URLs directly from structured chat messages."""
    if not isinstance(raw_prompt, list):
        return {}
    buckets: dict[str, list[Any]] = {}
    for msg in raw_prompt:
        content = msg.get("content") if isinstance(msg, dict) else None
        if not isinstance(content, list):
            continue
        for item in content:
            spec = MEDIA_BLOCK_SPECS.get(item.get("type")) if isinstance(item, dict) else None
            if spec is None:
                continue
            bucket, primary_key, url_key = spec
            payload = _extract_media_payload(item, primary_key, url_key)
            if payload is not None:
                buckets.setdefault(bucket, []).append(payload)
    return buckets


def _raw_prompt_has_media_blocks(raw_prompt: Any) -> bool:
    """Return True if a structured message list contains any image, video, or audio block."""
    if not isinstance(raw_prompt, list):
        return False
    for msg in raw_prompt:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for item in content:
            if isinstance(item, dict) and item.get("type") in MEDIA_BLOCK_TYPES:
                return True
    return False


def _final_validation_keys(keys: list[str], limit: int) -> list[str]:
    """Match PPOTrainer._validate's final-output order for the keyless table callback."""
    final = {}
    for position, key in enumerate(keys):
        parts = key.rsplit("_", 2)
        session, index = (f"{parts[0]}_{parts[1]}", int(parts[2])) if len(parts) == 3 else (key, 0)
        if session not in final or index > final[session][0]:
            final[session] = (index, position)
    return [keys[i] for i in sorted(pos for _, pos in final.values())[:limit]]


class OmniPPOTrainer(ProfileWindowMixin, PPOTrainer):
    """``PPOTrainer`` whose worker groups get rendezvous port sub-ranges.

    Must be the first base so this ``_setup`` precedes ``PPOTrainer._setup`` in the MRO.
    """

    _training_watchdog: TrainingWatchdog | None = None
    _perf_profiler_controller: PerfProfilerTriggerController | None = None
    _profile_window_active: bool = False
    _validation_audio: dict[str, ValidationAudio | None] | None = None

    def __init__(self, config: Any) -> None:
        super().__init__(config)
        self._training_watchdog = build_training_watchdog(config)
        self._init_profile_state()
        trainer_mode = getattr(self, "trainer_mode", None)
        if trainer_mode is None:
            trainer_mode = OmegaConf.select(config, "trainer.v1.trainer_mode", default="")
        self._perf_profiler_controller = build_perf_profiler_controller(
            config,
            trainer_mode=str(trainer_mode).removeprefix("omni_"),
            role_profilers=self._profile_role_configs(),
        )

    def _profile_role_configs(self) -> dict[str, DictConfig | None]:
        config = getattr(self, "config", None)
        roles = OmegaConf.select(config, "actor_rollout_ref") if config is not None else None
        if roles is None:
            return {}
        actor = OmegaConf.select(roles, "actor.profiler")
        profilers = {"train": actor}
        if getattr(self, "use_reference_policy", False):
            model = roles.get("model")
            ref_in_actor = model is not None and resolve_lora_config(model).enabled
            standalone = not ref_in_actor and not getattr(self, "_enable_hybrid_replicas", True)
            profilers["ref"] = OmegaConf.select(roles, "ref.profiler") if standalone else actor
        if getattr(self, "use_critic", False):
            profilers["critic"] = OmegaConf.select(config, "critic.profiler")
        profilers["rollout"] = OmegaConf.select(roles, "rollout.profiler")
        return profilers

    def _profile_worker_groups(self, roles: set[str] | None = None) -> list[tuple[str, Any, dict[str, Any]]]:
        groups = [("train", self.actor_rollout_wg, {"role": "train", "profile_step": self.global_steps})]
        if self.use_reference_policy and getattr(self, "ref_policy_wg", None) is not None:
            groups.append(("ref", self.ref_policy_wg, {"profile_step": self.global_steps}))
        if self.use_critic and getattr(self, "critic_wg", None) is not None:
            groups.append(("critic", self.critic_wg, {"profile_step": self.global_steps}))

        distinct_groups = []
        seen = set()
        for role, worker_group, kwargs in groups:
            if worker_group is None or id(worker_group) in seen or (roles is not None and role not in roles):
                continue
            seen.add(id(worker_group))
            distinct_groups.append((role, worker_group, kwargs))
        return distinct_groups

    def _profile_worker_roles(self) -> set[str]:
        return {role for role, _, _ in self._profile_worker_groups()}

    def fit(self, streaming_dataloader: Any) -> Any:
        """Close continuous windows if training exits between steps."""
        try:
            return super().fit(streaming_dataloader)
        finally:
            self._cleanup_active_profiling()

    def step(self, metrics: dict[str, Any], timing_raw: dict[str, Any]) -> Any:
        """Remember interruptions even when the training loop handles them before teardown."""
        self._step_aborted = False
        try:
            return super().step(metrics, timing_raw)
        except BaseException:
            self._step_aborted = True
            raise

    def _start_profiling(self) -> None:
        self._step_aborted = False
        entry_exc = sys.exception()
        self._step_entry_exception_id = id(entry_exc) if entry_exc is not None else None
        self._on_profiling_step_start()

    def _consume_step_failure(self) -> bool:
        active_exc = sys.exception()
        entry_exc_id = getattr(self, "_step_entry_exception_id", None)
        self._step_entry_exception_id = None
        aborted = getattr(self, "_step_aborted", False)
        self._step_aborted = False
        return aborted or (active_exc is not None and id(active_exc) != entry_exc_id)

    def _stop_profiling(self) -> None:
        profiler = self.config.global_profiler
        static_steps = profiler.steps or []
        this_step_profile = self.curr_step_profile
        self.next_step_profile = self.global_steps + 1 in static_steps
        is_last_step = self.global_steps >= self.total_training_steps
        self.curr_step_profile = self.next_step_profile

        # PPOTrainer catches DataLoaderExhausted before this finally hook runs.
        if self._consume_step_failure() and this_step_profile:
            self.prev_step_profile = False
            self._cleanup_active_profiling()
            return

        controller = self._perf_profiler_controller
        if controller is not None:
            self.prev_step_profile = controller.on_step_end(
                self.global_steps,
                this_step_profile=this_step_profile,
                next_step_profile=self.next_step_profile,
                is_last_step=is_last_step,
                step_limit=self.total_training_steps,
                static_steps=static_steps,
                profile_continuous_steps=profiler.profile_continuous_steps,
                has_active_worker_targets=bool(self._active_profile_targets),
                worker_roles=self._profile_worker_roles(),
                has_rollout_managers=bool(self._rollout_server_managers()),
                close_window=self._close_profile_window,
            )
            return

        self.prev_step_profile = this_step_profile
        if this_step_profile and (not profiler.profile_continuous_steps or not self.next_step_profile or is_last_step):
            profiled_steps = [step for step in static_steps if step <= self.total_training_steps]
            run_command = bool(profiled_steps and (self.global_steps == max(profiled_steps) or is_last_step))
            self._close_profile_window(run_command=run_command, close_rollout=True)

    def _perf_trigger_workload(self) -> dict[str, object]:
        data = self.config.data
        return {
            "train_batch_size": data.train_batch_size,
            "rollout_n": self.config.actor_rollout_ref.rollout.n,
            "max_prompt_length": data.max_prompt_length,
            "max_response_length": data.max_response_length,
            "parameter_sync_step": self.parameter_sync_step,
        }

    def on_train_begin(self) -> None:
        """Reset observations and profiling windows for each fit."""
        super().on_train_begin()
        if self._training_watchdog is not None:
            self._training_watchdog.reset()
        self._init_profile_state()
        if self._perf_profiler_controller is not None:
            self._perf_profiler_controller.reset()

    def on_train_end(self) -> None:
        """Close unfinished windows even if the mode-specific teardown fails."""
        try:
            super().on_train_end()
            self._on_profiling_train_end()
        finally:
            self._cleanup_active_profiling()

    @contextmanager
    def _old_log_prob_weight_context(self) -> Iterator[None]:
        yield

    def _compute_old_log_prob(self, batch: Any, metrics: dict[str, Any]) -> Any:
        """Compute old log probabilities and rollout diagnostics from one queue read."""
        # Faithful copy of pinned verl's PPOTrainer._compute_old_log_prob for generated FSDP Omni
        # with calculate_log_probs=true and bypass_mode=false.
        # DIFF vs upstream: delegate bypass and calculate_log_probs=false to super() instead of inlining bypass.
        rollout_corr_config = self.config.algorithm.get("rollout_correction", None)
        bypass_mode = bool(rollout_corr_config and rollout_corr_config.get("bypass_mode", False))
        if bypass_mode or not bool(self.config.actor_rollout_ref.rollout.get("calculate_log_probs", False)):
            return super()._compute_old_log_prob(batch, metrics)

        batch.extra_info.update(
            {
                "calculate_entropy": True,
                "compute_loss": False,
                "temperature": self.config.actor_rollout_ref.rollout.temperature,
            }
        )
        # DIFF vs upstream: SeparateAsync wraps computation and length validation in CPU snapshot save/restore.
        with self._old_log_prob_weight_context():
            output = self.actor_rollout_wg.compute_log_prob(batch)
            assert len(output) == len(batch)

        # DIFF vs upstream: calculate_log_probs is already true, so always fetch all five fields.
        data = tq.kv_batch_get(
            keys=batch.keys,
            partition_id=batch.partition_id,
            select_fields=["entropy", "log_probs", "response_mask", "responses", "rollout_log_probs"],
        )
        data["old_log_probs"] = response_from_nested(data.pop("log_probs"), data["response_mask"])
        data["entropy"] = response_from_nested(data.pop("entropy"), data["response_mask"])
        batch = tq.kv_batch_put(
            keys=batch.keys, partition_id=batch.partition_id, fields=data.select("old_log_probs", "entropy")
        )

        data = DataProto(batch=data.to_padded_tensor())
        actor_config = self.config.actor_rollout_ref.actor
        entropy_agg = agg_loss(
            loss_mat=data.batch["entropy"],
            loss_mask=data.batch["response_mask"],
            loss_agg_mode=actor_config.loss_agg_mode,
            loss_scale_factor=actor_config.loss_scale_factor,
        )
        metrics["actor/entropy"] = entropy_agg.detach().item()
        metrics.update(calculate_debug_metrics(data))
        # DIFF vs upstream: emit shared rollout_corr/* metrics from the same padded batch.
        metrics.update(compute_rollout_corr_metrics_from_batch(data, bypass_mode=False))
        return batch

    def _compute_metrics(
        self,
        batch: Any,
        metric_data: dict[str, Any],
        metrics: dict[str, Any],
        timing_raw: dict[str, Any],
        global_steps: int,
        epoch: int,
    ) -> None:
        super()._compute_metrics(batch, metric_data, metrics, timing_raw, global_steps, epoch)
        metrics.update(_reward_extra_step_metrics(metric_data.get("reward_extra_infos") or []))
        report_training_watchdog(self._training_watchdog, global_steps, metrics, logger)
        controller = self._perf_profiler_controller
        if controller is not None and controller.on_step_metrics(
            global_steps,
            metrics,
            workload=self._perf_trigger_workload(),
            prev_step_profile=self.prev_step_profile,
            next_step_profile=self.curr_step_profile,
            step_limit=self.total_training_steps,
            maintenance="save_checkpoint" in timing_raw or "testing" in timing_raw,
            worker_roles=self._profile_worker_roles(),
            has_rollout_managers=bool(self._rollout_server_managers()),
        ):
            self.curr_step_profile = True

    def _validate(self) -> dict[str, float]:
        trainer = self.config.trainer
        enabled = trainer.v1.get("log_val_audio", False)
        if not isinstance(enabled, bool):
            raise ValueError("trainer.v1.log_val_audio must be a boolean.")
        if not enabled or trainer.log_val_generations <= 0:
            return super()._validate()
        loggers = [trainer.logger] if isinstance(trainer.logger, str) else trainer.logger
        if not trainer.get("validation_data_dir") and {"wandb", "swanlab"}.isdisjoint(loggers):
            return super()._validate()

        self._validation_audio = {}
        try:
            return super()._validate()
        finally:
            self._validation_audio = None

    def _sample_replay(
        self,
        *,
        global_steps: int,
        partition_id: str,
        batch_size: int,
        prompts: TensorDict | None = None,
    ) -> tuple[KVBatchMeta, dict, int]:
        # verl clears each validation batch before the table and JSONL hooks run.
        batch, metrics, exhausted = super()._sample_replay(
            global_steps=global_steps, partition_id=partition_id, batch_size=batch_size, prompts=prompts
        )
        if partition_id == "val" and self._validation_audio is not None:
            try:
                self._collect_validation_audio(batch.keys)
            except BaseException:
                tq.kv_clear(keys=batch.keys, partition_id=batch.partition_id)
                raise
        return batch, metrics, exhausted

    def _collect_validation_audio(self, batch_keys: list[str]) -> None:
        samples = self._validation_audio
        limit = self.config.trainer.log_val_generations
        if samples is None or len(samples) >= limit:
            return
        keys = _final_validation_keys(batch_keys, limit - len(samples))
        if not keys:
            return
        data = tq.kv_batch_get(keys=keys, partition_id="val", select_fields=["raw_prompt", "extra_fields"])
        prompts = _extract_non_tensor_list(data, "raw_prompt", len(keys)) or [None] * len(keys)
        extras = _extract_non_tensor_list(data, "extra_fields", len(keys)) or [None] * len(keys)
        for key, prompt, extra in zip(keys, prompts, extras, strict=True):
            if not isinstance(extra, dict) or extra.get("audio") is None:
                # Text-only sessions still occupy a row in the validator's score list.
                samples[key] = None
                continue
            if prompt is None or extra.get("audio_sample_rate") is None:
                raise ValueError(f"Validation audio requires raw_prompt and audio_sample_rate for {key}.")
            text = prompt if isinstance(prompt, str) else last_user_prompt(prompt)
            samples[key] = ValidationAudio(text, extra["audio"], extra["audio_sample_rate"])

    def _maybe_log_val_generations(self, inputs: list[str], outputs: list[str], scores: list[float]) -> None:
        samples = self._validation_audio
        if samples is None:
            return super()._maybe_log_val_generations(inputs, outputs, scores)
        rows = [
            (clip.prompt if clip else inputs[i], outputs[i], scores[i], clip) for i, clip in enumerate(samples.values())
        ]
        log_validation_audio(self.validation_generations_logger, self.config.trainer.logger, rows, self.global_steps)

    def _dump_generations(
        self,
        inputs: list[str],
        outputs: list[str],
        gts: list[Any],
        scores: list[float],
        reward_extra_infos_dict: dict[str, list],
        dump_path: str,
    ) -> None:
        samples = self._validation_audio
        if samples is not None:
            if "validation_audio_path" in reward_extra_infos_dict:
                raise ValueError("Reward diagnostics conflict with the reserved validation_audio_path field.")
            keys = reward_extra_infos_dict["uid"]
            paths = export_validation_audio(samples, Path(dump_path), self.global_steps)
            inputs = [
                clip.prompt if (clip := samples.get(key)) else text for key, text in zip(keys, inputs, strict=True)
            ]
            reward_extra_infos_dict = {
                **reward_extra_infos_dict,
                "validation_audio_path": [paths.get(key) for key in keys],
            }
        super()._dump_generations(inputs, outputs, gts, scores, reward_extra_infos_dict, dump_path)

    @staticmethod
    def _write_generations(
        inputs: list[str],
        outputs: list[str],
        gts: list[Any],
        scores: list[float],
        reward_extra_infos_dict: dict[str, list],
        dump_path: str,
        global_steps: int,
    ) -> None:
        """Publish a complete audio manifest even when validation repeats a checkpoint step."""
        args = inputs, outputs, gts, scores, reward_extra_infos_dict
        if "validation_audio_path" not in reward_extra_infos_dict:
            return PPOTrainer._write_generations(*args, dump_path, global_steps)

        root = Path(dump_path)
        root.mkdir(parents=True, exist_ok=True)
        filename = f"{global_steps}.jsonl"
        with tempfile.TemporaryDirectory(dir=root, prefix=".validation-") as staging:
            PPOTrainer._write_generations(*args, staging, global_steps)
            published = (Path(staging) / filename).replace(root / filename)
        logger.info("Published validation audio manifest to %s", published)

    def _fetch_metric_data(self, batch: Any) -> dict[str, Any]:
        """verl's metric fields plus the scorer's reward extras, read before the batch is cleared."""
        metric_data = super()._fetch_metric_data(batch)
        metric_data["reward_extra_infos"] = self._reward_extra_infos(batch)
        return metric_data

    def _reward_extra_infos(self, batch: Any) -> list[Mapping[str, Any] | None]:
        """One ``reward_extra_info`` mapping per batch row, or ``None`` where the row carries none.

        verl's ``_compute_metrics`` reports only its fixed column set; a scorer's
        numeric extras ride each sample's ``extra_fields["reward_extra_info"]``
        in the TransferQueue store. A padded row carries a deep copy of a real
        sample's extras and reads as ``None``.
        """
        data = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id, select_fields=["extra_fields"])
        extra_fields = data.pop("extra_fields").tolist()
        non_padding = [not tag.get("is_padding", False) for tag in batch.tags]
        return [
            extra_field.get("reward_extra_info") if keep and isinstance(extra_field, Mapping) else None
            for extra_field, keep in zip(extra_fields, non_padding, strict=True)
        ]

    def _compute_advantage(self, batch: Any, metrics: dict[str, Any]) -> Any:
        """verl's advantage computation, then the agent loop's advantage gates.

        A recipe whose agent loop exports no gate columns gets verl's batch
        unchanged and gains only the two zero-valued ``advantage/*`` step metrics.
        """
        batch = super()._compute_advantage(batch, metrics=metrics)
        metrics.update(self._apply_advantage_gates(batch))
        return batch

    def _apply_advantage_gates(self, batch: Any) -> dict[str, float]:
        """Apply the batch's ``extra_fields`` advantage-gate columns to the scored batch.

        Reads the gated fields back from the store verl just wrote, applies
        :func:`apply_advantage_gates`, and writes ``advantages`` and ``returns``
        back nested. Without a gate column on any row nothing is written.
        """
        reward_field = "token_level_rewards" if self.config.algorithm.use_kl_in_reward else "rm_scores"
        fields = ["uid", "response_mask", "advantages", "returns", "extra_fields", reward_field]
        data = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id, select_fields=fields)
        extra_fields = data.pop("extra_fields").tolist()
        non_padding = [not tag.get("is_padding", False) for tag in batch.tags]
        # A padded row carries a deep copy of a real sample's extras; it is
        # nulled so the sequence stays aligned with the batch's rows while
        # only real samples gate.
        aligned = [
            extra_field if keep and isinstance(extra_field, Mapping) else None
            for extra_field, keep in zip(extra_fields, non_padding, strict=True)
        ]
        if not any(
            extras is not None and ("advantage_mask" in extras or "advantage_exclude" in extras) for extras in aligned
        ):
            return {"advantage/gated_token_share": 0.0, "advantage/excluded_sample_share": 0.0}
        uid = data.pop("uid")
        response_mask = data["response_mask"]
        data = DataProto(batch=data.to_padded_tensor(), non_tensor_batch={"uid": np.array(uid.tolist(), dtype=object)})
        # verl writes ``token_level_rewards`` back only under KL; the gates read that name.
        data.batch["token_level_rewards"] = data.batch.pop(reward_field)
        gate_metrics = apply_advantage_gates(
            data,
            aligned,
            adv_estimator=self.config.algorithm.adv_estimator,
            norm_adv_by_std_in_grpo=self.config.algorithm.get("norm_adv_by_std_in_grpo", True),
        )
        output = {field: response_to_nested(data.batch[field], response_mask) for field in ("advantages", "returns")}
        tq.kv_batch_put(
            keys=batch.keys, partition_id=batch.partition_id, fields=TensorDict(output, batch_size=len(batch))
        )
        return gate_metrics

    def _init_resource_pool_mgr(self) -> None:
        """Initialize resource pools, skipping external ``Role.TeacherModel`` for self-distillation."""
        # Faithful copy of verl's PPOTrainer._init_resource_pool_mgr; deltas are DIFF-marked.
        config = self.config
        self.role_worker_mapping = {}
        self.mapping = {}

        # DIFF vs upstream: resolve_lora_config also resolves pipeline-owned lora config shapes.
        ref_in_actor = resolve_lora_config(config.actor_rollout_ref.model).enabled

        if not getattr(self, "_enable_hybrid_replicas", True):
            role = Role.Actor
        else:
            role = Role.ActorRolloutRef if need_reference_policy(config) and not ref_in_actor else Role.ActorRollout
        self.role_worker_mapping[role] = ray.remote(ActorRolloutRefWorker)
        self.mapping[role] = "global_pool"
        if role == Role.Actor and need_reference_policy(config) and not ref_in_actor:
            self.role_worker_mapping[Role.RefPolicy] = ray.remote(ActorRolloutRefWorker)
            self.mapping[Role.RefPolicy] = "global_pool"

        if need_critic(config):
            self.role_worker_mapping[Role.Critic] = ray.remote(TrainingWorker)
            self.mapping[Role.Critic] = "global_pool"

        resource_pool_spec = {
            "global_pool": [config.trainer.n_gpus_per_node] * config.trainer.nnodes,
        }

        if config.reward.reward_model.enable_resource_pool:
            if config.reward.reward_model.n_gpus_per_node <= 0:
                raise ValueError("config.reward.reward_model.n_gpus_per_node must be greater than 0")
            if config.reward.reward_model.nnodes <= 0:
                raise ValueError("config.reward.reward_model.nnodes must be greater than 0")
            resource_pool_spec["reward_pool"] = [
                config.reward.reward_model.n_gpus_per_node
            ] * config.reward.reward_model.nnodes
            self.mapping[Role.RewardModel] = "reward_pool"
        else:
            config.reward.reward_model.nnodes = config.trainer.nnodes
            config.reward.reward_model.n_gpus_per_node = config.trainer.n_gpus_per_node
            self.mapping[Role.RewardModel] = "global_pool"

        distillation_config = config.get("distillation")
        # DIFF vs upstream: self-distillation reuses the policy rollout pool rather than
        # allocating a separate Role.TeacherModel resource pool.
        if is_distillation_enabled(distillation_config) and not is_self_distillation_enabled(distillation_config):
            if distillation_config.n_gpus_per_node <= 0:
                raise ValueError("config.distillation.n_gpus_per_node must be greater than 0")
            if distillation_config.nnodes <= 0:
                raise ValueError("config.distillation.nnodes must be greater than 0")
            resource_pool_spec["teacher_pool"] = [distillation_config.n_gpus_per_node] * distillation_config.nnodes
            self.mapping[Role.TeacherModel] = "teacher_pool"

        self.resource_pool_manager = ResourcePoolManager(resource_pool_spec=resource_pool_spec, mapping=self.mapping)

    def get_teacher_client(self):
        """Return external teacher server clients, or ``None`` for self-distillation."""
        if getattr(self, "teacher_model_manager", None) is None:
            return None
        return super().get_teacher_client()

    def _uses_ema_self_teacher(self) -> bool:
        """Return True when self-distillation is configured to score against the EMA adapter."""
        return (
            is_self_distillation_enabled(self.distillation_config)
            and self.distillation_config.self_teacher.teacher_source == "ema"
        )

    def _validate_self_teacher_trainer_config(self) -> None:
        """Cross-section validation for self-distillation at trainer init (read-only)."""
        trainer_mode = OmegaConf.select(self.config, "trainer.v1.trainer_mode", default=None)
        if trainer_mode == "omni_colocate_async":
            raise NotImplementedError(
                "distillation.self_teacher is not supported with trainer.v1.trainer_mode='omni_colocate_async'. "
                "Use omni_sync."
            )
        self_cfg = self.distillation_config.self_teacher
        is_separate_async = self._is_separate_async()
        if self_cfg.teacher_source == "ema":
            if is_separate_async:
                raise NotImplementedError(
                    "distillation.self_teacher.teacher_source='ema' is not supported with omni_separate_async "
                    "because standalone rollout replicas serve live policy rollouts concurrently. "
                    "Use teacher_source='policy' for omni_separate_async or switch to omni_sync for EMA."
                )
            strategy = OmegaConf.select(self.config, "actor_rollout_ref.actor.strategy", default=None)
            if strategy not in ("fsdp", "fsdp2"):
                raise NotImplementedError(
                    "distillation.self_teacher.teacher_source='ema' requires FSDP/FSDP2 actor strategy "
                    f"(Megatron does not mix in LoRAAdapterMixin); got actor.strategy={strategy!r}."
                )
            model_cfg = OmegaConf.select(self.config, "actor_rollout_ref.model", default=None)
            lora_settings = resolve_lora_config(model_cfg)
            if not lora_settings.enabled:
                raise ValueError(
                    "distillation.self_teacher.teacher_source='ema' requires LoRA to be enabled "
                    "(set actor_rollout_ref.model.lora_rank > 0 or lora_adapter_path) with "
                    "actor_rollout_ref.model.policy_state_adapters=['default', 'ema']."
                )
            if "ema" not in lora_settings.adapters:
                raise ValueError(
                    "distillation.self_teacher.teacher_source='ema' requires 'ema' in "
                    f"actor_rollout_ref.model.policy_state_adapters (got {list(lora_settings.adapters)})."
                )
            if lora_settings.merge:
                raise ValueError(
                    "distillation.self_teacher.teacher_source='ema' requires adapter-mode rollout sync "
                    "(actor_rollout_ref.model.lora.merge=False); merge=True exports only the active 'default' adapter."
                )

        loss_cfg = self.distillation_config.distillation_loss
        if not loss_cfg.loss_settings.use_topk:
            return
        rollout_cfg = self.config.actor_rollout_ref.rollout
        engine_kwargs = rollout_cfg.get("engine_kwargs", {}) or {}
        engine_key = str(rollout_cfg.get("name", "vllm_omni"))
        backend_kwargs = engine_kwargs.get(engine_key, {}) or {}
        max_logprobs = backend_kwargs.get("max_logprobs")
        if max_logprobs is not None and int(max_logprobs) < int(loss_cfg.topk):
            raise ValueError(
                f"rollout engine_kwargs.{engine_key}.max_logprobs ({max_logprobs}) must be >= "
                f"distillation_loss.topk ({loss_cfg.topk}) for top-k self-distillation."
            )

    def _init_teacher_loop_manager(self) -> None:
        """Initialize either self-distillation config or external multi-teacher manager."""
        # DIFF vs upstream: self-distillation (SDPO/OPSD) scores against the student's
        # own rollout servers rather than launching an external MultiTeacherModelManager.
        if is_self_distillation_enabled(self.config.get("distillation")):
            self.use_teacher_policy = False
            self.teacher_model_manager = None
            self.distillation_config = omega_conf_to_dataclass(self.config.distillation)
            self._validate_self_teacher_trainer_config()
            return
        if self.use_teacher_policy:
            teacher_resource_pool = self.resource_pool_manager.get_resource_pool(Role.TeacherModel)
            self.teacher_model_manager = MultiTeacherModelManager(
                config=self.config,
                resource_pool=teacher_resource_pool,
            )
            self.distillation_config: DistillationConfig = omega_conf_to_dataclass(self.config.distillation)
            return
        self.teacher_model_manager = None
        self.distillation_config = None

    def _configure_worker_nsight_options(self, wg_kwargs: dict[str, Any]) -> None:
        if self._perf_profiler_controller is not None:
            self._perf_profiler_controller.configure_nsight_options(wg_kwargs)

    def _setup(self):
        # Faithful copy of verl's PPOTrainer._setup; deltas are DIFF-marked.
        self._init_tokenizer()
        self._init_dataloader()
        self._init_dump_executor()
        self._init_resource_pool_mgr()
        self.resource_pool_manager.create_resource_pool()
        self.resource_pool_to_cls = {pool: {} for pool in self.resource_pool_manager.resource_pool_dict.values()}

        # if ref_in_actor is True, the reference policy will be actor without lora applied
        # DIFF vs upstream: resolve_lora_config also resolves pipeline-owned lora config shapes.
        self.ref_in_actor = resolve_lora_config(self.config.actor_rollout_ref.model).enabled

        # 1. define actor and rollout class
        if Role.Actor in self.role_worker_mapping:
            actor_role = Role.Actor
        elif Role.ActorRolloutRef in self.role_worker_mapping:
            actor_role = Role.ActorRolloutRef
        else:
            actor_role = Role.ActorRollout
        actor_rollout_resource_pool = self.resource_pool_manager.get_resource_pool(actor_role)
        actor_rollout_cls = RayClassWithInitArgs(
            cls=self.role_worker_mapping[actor_role],
            config=self.config.actor_rollout_ref,
            distillation_config=self.config.get("distillation"),
            role=str(actor_role),
        )
        self.resource_pool_to_cls[actor_rollout_resource_pool][str(actor_role)] = actor_rollout_cls

        if actor_role == Role.Actor and self.use_reference_policy and not self.ref_in_actor:
            ref_resource_pool = self.resource_pool_manager.get_resource_pool(Role.RefPolicy)
            ref_policy_cls = RayClassWithInitArgs(
                cls=self.role_worker_mapping[Role.RefPolicy],
                config=self.config.actor_rollout_ref,
                role=str(Role.RefPolicy),
            )
            self.resource_pool_to_cls[ref_resource_pool][str(Role.RefPolicy)] = ref_policy_cls

        # 2. define critic class
        if self.use_critic:
            critic_cfg: CriticConfig = omega_conf_to_dataclass(self.config.critic)
            critic_cfg.engine.infer_max_token_len_per_gpu = critic_cfg.ppo_infer_max_token_len_per_gpu
            critic_cfg.engine.max_token_len_per_gpu = critic_cfg.ppo_infer_max_token_len_per_gpu

            # Wire the critic profiler config via the hydra path (real dataclass tool_config), so the
            # standalone critic TrainingWorker gets a working DistProfiler instead of a silent no-op.
            critic_omega_profiler_config = self.config.critic.get("profiler", {})
            critic_profiler_config = (
                omega_conf_to_dataclass(critic_omega_profiler_config) if critic_omega_profiler_config else None
            )

            worker_cfg = TrainingWorkerConfig(
                model_type="value_model",
                model_config=critic_cfg.model,
                engine_config=critic_cfg.engine,
                optimizer_config=critic_cfg.optim,
                checkpoint_config=critic_cfg.checkpoint,
                profiler_config=critic_profiler_config,
            )
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.Critic)
            critic_cls = RayClassWithInitArgs(cls=self.role_worker_mapping[Role.Critic], config=worker_cfg)
            self.resource_pool_to_cls[resource_pool][str(Role.Critic)] = critic_cls

        # 3. create worker group for actor rollout and critic
        all_wg = {}
        wg_kwargs = {}  # Setting up kwargs for RayWorkerGroup
        if OmegaConf.select(self.config.global_profiler, "steps") is not None:
            wg_kwargs["profile_steps"] = OmegaConf.select(self.config.global_profiler, "steps")
            # Only require nsight worker options when tool is nsys
            if OmegaConf.select(self.config.global_profiler, "tool") == "nsys":
                assert (
                    OmegaConf.select(self.config.global_profiler.global_tool_config.nsys, "worker_nsight_options")
                    is not None
                ), "worker_nsight_options must be set when using nsys with profile_steps"
                wg_kwargs["worker_nsight_options"] = OmegaConf.to_container(
                    OmegaConf.select(self.config.global_profiler.global_tool_config.nsys, "worker_nsight_options")
                )
                # DIFF vs upstream: reserve Nsight ranges for dynamic captures at worker launch.
                self._configure_worker_nsight_options(wg_kwargs)
        wg_kwargs["device_name"] = self.config.trainer.device
        logger.info(f"worker group kwargs: {wg_kwargs}")

        # 4. Create the rollout manager: one actor that owns every rollout pool and routes
        # requests to them, created before the trainer so a pool can start while it initializes.
        self.llm_server_manager: LLMServerManager = LLMServerManager.create(config=self.config)
        pending_pools = list(self._start_pools_before_trainer_init())

        # DIFF vs upstream: one disjoint sub-range of ray_master_port_range per group.
        pools = [(pool, class_dict) for pool, class_dict in self.resource_pool_to_cls.items() if class_dict]
        master_port_range = OmegaConf.select(self.config.trainer, "ray_master_port_range")
        port_ranges = worker_group_port_ranges(master_port_range, len(pools))
        for (resource_pool, class_dict), port_range in zip(pools, port_ranges, strict=True):
            if port_range is not None:
                wg_kwargs["master_port_range"] = port_range
            worker_dict_cls = create_colocated_worker_cls(class_dict=class_dict)
            wg_dict = RayWorkerGroup(
                resource_pool=resource_pool,
                ray_cls_with_init=worker_dict_cls,
                **wg_kwargs,
            )
            spawn_wg = wg_dict.spawn(prefix_set=class_dict.keys())
            all_wg.update(spawn_wg)
            logger.info(f"create worker group {spawn_wg.keys()}")

        # 5. initialize critic model engine
        if self.use_critic:
            self.critic_wg = all_wg[str(Role.Critic)]
            self.critic_wg.reset()
            value_loss_ = partial(value_loss, config=critic_cfg)
            self.critic_wg.set_loss_fn(value_loss_)
            logger.info("critic model engine initialized")

        # 6. initialize actor and ref model engine
        self.actor_rollout_wg = all_wg[str(actor_role)]
        self.actor_rollout_wg.init_model()
        logger.info("actor and ref model engine initialized")

        if self.use_reference_policy and not self.ref_in_actor:
            if actor_role == Role.Actor:
                self.ref_policy_wg = all_wg[str(Role.RefPolicy)]
                self.ref_policy_wg.init_model()
            else:
                self.ref_policy_wg = all_wg[str(actor_role)]
        if self.ref_in_actor:
            self.ref_policy_wg = self.actor_rollout_wg

        # 7. initialize reward loop manager
        resource_pool = (
            self.resource_pool_manager.get_resource_pool(Role.RewardModel)
            if self.config.reward.reward_model.enable
            else None
        )
        self.reward_loop_manager = RewardLoopManager(
            config=self.config,
            rm_resource_pool=resource_pool,
        )
        logger.info("reward loop manager initialized")

        # 8. initialize teacher loop manager
        self._init_teacher_loop_manager()
        self._gpu_metrics_profiler = GpuMetricsProfiler.from_config(self.config.global_profiler)

        # 9. start the pools that need neither the hybrid pool nor the checkpoint, then the
        # hybrid pool and the checkpoint manager over it
        self._init_hybrid_pool_and_checkpoint_manager(actor_rollout_resource_pool, pending_pools)

        # Put the hybrid engines to sleep to free their memory for the checkpoint.
        if self.checkpoint_manager is not None:
            self.checkpoint_manager.sleep_replicas()
        # DIFF vs upstream: seed the EMA self-teacher adapter from default before checkpoint resume.
        if self._uses_ema_self_teacher():
            self.actor_rollout_wg.copy_adapter(source="default", target="ema")
        self._load_checkpoint()
        ray.get(pending_pools)

        logger.info("all initialize finished, ready to fit")

    def _init_hybrid_pool_and_checkpoint_manager(self, actor_rollout_resource_pool, pending_pools: list) -> None:
        """Start the remaining rollout pools and the checkpoint manager over the hybrid pool."""
        pending_pools += self._start_pools_before_checkpoint()
        checkpoint_engine_config = omega_conf_to_dataclass(self.config.actor_rollout_ref.rollout.checkpoint_engine)
        checkpoint_engine_config.backend = "naive"
        # Trainers that set ``_enable_hybrid_replicas = False`` (separate_async with
        # hybrid_rollout.enable_switch=False) get no hybrid pool on the training GPUs.
        if getattr(self, "_enable_hybrid_replicas", True):
            hybrid_pool = self.llm_server_manager.init_hybrid_pool.remote(
                worker_handles=self.actor_rollout_wg.workers,
                rollout_resource_pool=actor_rollout_resource_pool,
            )
            # Wait for the hybrid pool, but stop as soon as it or a pool started above fails.
            waiting = [hybrid_pool, *pending_pools]
            while hybrid_pool in waiting:
                ready, waiting = ray.wait(waiting, num_returns=1)
                ray.get(ready)
            # A pool that failed by now is reported before the checkpoint loads; the others
            # are waited for once it is loaded.
            if pending_pools:
                ray.get(ray.wait(pending_pools, num_returns=len(pending_pools), timeout=0)[0])
            self.checkpoint_manager: CheckpointEngineManager = CheckpointEngineManager(
                config=checkpoint_engine_config,
                actor_wg=self.actor_rollout_wg,
                rollout=RolloutPoolHandle(self.llm_server_manager, LLMServerManager.HYBRID_POOL),
            )
            logger.info("checkpoint engine manager initialized")
        else:
            # Nothing on the training side receives weights.
            self.checkpoint_manager = None
            logger.info("hybrid rollout replicas are disabled: no checkpoint engine manager")

    def _ensure_teacher_unembeds(self) -> None:
        """Load teacher lm_head unembedding matrices onto actor workers once for nitrobrew."""
        if getattr(self, "_teacher_unembeds", None) is not None:
            return

        from verl_omni.trainer.omni.lm_head import load_lm_head_weight

        teacher_models = self.distillation_config.teacher_models
        unembeds = {}
        for key, teacher_config in teacher_models.items():
            w = load_lm_head_weight(teacher_config.model_path)
            unembeds[key] = w.to(dtype=torch.bfloat16).contiguous()

        self._teacher_unembeds = unembeds
        self.actor_rollout_wg.set_teacher_unembeds(unembeds)

    async def _resolve_self_teacher_multimodal_data(
        self,
        raw_prompt: Any,
        existing_mm_data: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Resolve raw images/videos/audios for reprompting when TransferQueue omits ``multi_modal_data``."""
        if isinstance(existing_mm_data, dict) and any(existing_mm_data.get(k) for k in ("images", "videos", "audios")):
            return existing_mm_data
        if not isinstance(raw_prompt, list):
            return {}
        inline_mm = _extract_inline_multimodal_data(raw_prompt)
        if _raw_prompt_has_media_blocks(raw_prompt) and getattr(self, "processor", None) is not None:
            from verl.utils.dataset.rl_dataset import get_dataset_class

            dataset_cls = get_dataset_class(self.config.data)
            image_patch_size = getattr(getattr(self.processor, "image_processor", None), "patch_size", 14)
            if hasattr(dataset_cls, "process_multi_modal_info"):
                images, videos, audios = await dataset_cls.process_multi_modal_info(
                    raw_prompt, image_patch_size=image_patch_size, config=self.config.data
                )
            else:
                images, videos = await dataset_cls.process_vision_info(
                    raw_prompt, image_patch_size=image_patch_size, config=self.config.data
                )
                audios = inline_mm.get("audios") or None
            loaded: dict[str, Any] = {}
            if images is not None:
                loaded["images"] = images
            if videos is not None:
                loaded["videos"] = videos
            if audios is not None:
                loaded["audios"] = audios
            if loaded:
                return loaded
        return inline_mm

    @staticmethod
    def _merge_self_teacher_reward_extra_infos(
        batch_size: int,
        extra_fields_list: list[Any] | None,
        top_reward_extra_infos: list[Any] | None,
        flat_feedbacks: list[Any] | None,
        fb_key: str,
    ) -> list[Any] | None:
        if top_reward_extra_infos is None and extra_fields_list is None and flat_feedbacks is None:
            return None
        merged_reward_extra: list[Any] = []
        for i in range(batch_size):
            merged_entry: dict[str, Any] = {}
            extra_fields = extra_fields_list[i] if extra_fields_list is not None else None
            nested_rei = extra_fields.get("reward_extra_info") if isinstance(extra_fields, dict) else None
            if isinstance(nested_rei, dict):
                merged_entry.update(nested_rei)
            top_rei = top_reward_extra_infos[i] if top_reward_extra_infos is not None else None
            if isinstance(top_rei, dict):
                merged_entry.update(top_rei)
            if flat_feedbacks is not None and flat_feedbacks[i] is not None and fb_key not in merged_entry:
                merged_entry[fb_key] = flat_feedbacks[i]
            merged_reward_extra.append(merged_entry if merged_entry else None)
        return merged_reward_extra if any(entry is not None for entry in merged_reward_extra) else None

    def _resolve_self_teacher_rollout_limit(self) -> int | None:
        rollout_cfg = OmegaConf.select(self.config, "actor_rollout_ref.rollout", default=None)
        if rollout_cfg is not None:
            max_model_len = OmegaConf.select(rollout_cfg, "max_model_len", default=None)
            if max_model_len is not None:
                return int(max_model_len)
            r_prompt = OmegaConf.select(rollout_cfg, "prompt_length", default=None)
            r_resp = OmegaConf.select(rollout_cfg, "response_length", default=None)
            if r_prompt is not None and r_resp is not None:
                return int(r_prompt) + int(r_resp)
        d_prompt = OmegaConf.select(self.config, "data.max_prompt_length", default=None)
        d_resp = OmegaConf.select(self.config, "data.max_response_length", default=None)
        if d_prompt is not None and d_resp is not None:
            return int(d_prompt) + int(d_resp)
        return None

    def _resolve_self_teacher_raw_prompt(
        self,
        *,
        index: int,
        raw_prompts: list[Any] | None,
        extra_fields_list: list[Any] | None,
    ) -> list[dict[str, Any]]:
        """Return structured chat messages for one self-teacher sample, or raise on contract violations."""
        sample_extra_fields = (
            extra_fields_list[index]
            if extra_fields_list is not None and isinstance(extra_fields_list[index], dict)
            else {}
        )
        turn_messages = sample_extra_fields.get("messages") or sample_extra_fields.get("turn_messages")
        if turn_messages is not None:
            if not isinstance(turn_messages, list):
                raise ValueError(
                    f"Self-distillation requires structured message list in turn messages for sample {index}, "
                    f"got {type(turn_messages).__name__}."
                )
            return turn_messages
        turn_index = sample_extra_fields.get("turn_idx", sample_extra_fields.get("turn_index", 0))
        if isinstance(turn_index, int) and turn_index > 0:
            raise ValueError(
                f"Multi-turn self-distillation (turn_idx={turn_index}) requires turn-specific "
                "'messages' or 'turn_messages' in extra_fields."
            )
        if raw_prompts is None or not isinstance(raw_prompts[index], list):
            actual_type = "None" if raw_prompts is None else type(raw_prompts[index]).__name__
            raise ValueError(
                f"Self-distillation requires structured 'raw_prompt' message lists in TransferQueue "
                f"(sample {index} got {actual_type})."
            )
        return raw_prompts[index]

    def _is_separate_async(self) -> bool:
        """Separate-async trainers serve rollout from a standalone pool that never sleeps."""
        return isinstance(self, PPOTrainerSeparateAsync)

    def _get_self_teacher_llm_client(self):
        """Return an ``LLMServerClient`` that forwards ``prompt_ids`` and ``prompt_logprobs``.

        ``PPOTrainerSeparateAsync.get_llm_client()`` returns ``FullyAsyncLLMServerClient``, whose
        ``generate()`` drops prompt-logprob ``extra_fields``; request the base client instead.
        """
        if self._is_separate_async():
            return LLMServerManager.build_client(self.llm_server_manager, self.config)
        return self.get_llm_client()

    def _wake_colocated_rollout_replicas(self) -> None:
        self.checkpoint_manager.update_weights(getattr(self, "global_steps", 0))
        resume_fn = getattr(self.checkpoint_manager, "resume_generation_replicas", None)
        if callable(resume_fn):
            resume_fn()

    def _run_self_teacher_scoring(
        self,
        self_cfg,
        has_any_teacher_query: bool,
        score_all_coro,
        *,
        replicas_asleep: bool = False,
    ) -> tuple[list, bool]:
        """Run self-teacher scoring and return ``(results, replicas_awake_after)``."""
        is_separate_async = self._is_separate_async()
        if not has_any_teacher_query:
            return asyncio.run(score_all_coro()), not replicas_asleep

        if self_cfg.teacher_source != "ema":
            if replicas_asleep and not is_separate_async:
                self._wake_colocated_rollout_replicas()
                return asyncio.run(score_all_coro()), True
            return asyncio.run(score_all_coro()), not replicas_asleep

        # Colocated rollout replicas must be asleep before syncing the EMA adapter.
        if not replicas_asleep and not is_separate_async:
            self.checkpoint_manager.sleep_replicas()
        self.actor_rollout_wg.set_rollout_adapter("ema")
        try:
            self._wake_colocated_rollout_replicas()
            return asyncio.run(score_all_coro()), True
        finally:
            self.actor_rollout_wg.set_rollout_adapter("default")

    def _compute_self_teacher_log_probs(self, batch, metrics: dict, *, replicas_asleep: bool = False):
        """Build reprompted multimodal teacher sequences and score them on the student's rollout server."""
        self_cfg = self.distillation_config.self_teacher
        fb_key = self_cfg.environment_feedback_key
        desired_fields = [
            "prompts",
            "responses",
            "response_mask",
            "uid",
            "rm_scores",
            "raw_prompt",
            "extra_info",
            "extra_fields",
            "reward_model",
            "reward_extra_info",
            "multi_modal_data",
            "mm_processor_kwargs",
        ]
        if fb_key and fb_key not in desired_fields:
            desired_fields.append(fb_key)
        select_fields = [f for f in desired_fields if f in set(batch.fields)] if batch.fields is not None else None

        data = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id, select_fields=select_fields)
        batch_size = len(batch)

        prompt_rows = _extract_sequence_rows(data["prompts"])
        response_rows = _extract_sequence_rows(data["responses"])
        response_mask_rows = _extract_sequence_rows(data["response_mask"])
        student_prompt_lens = [int(p.numel()) for p in prompt_rows]

        uids = _extract_non_tensor_list(data, "uid", batch_size) or [str(i) for i in range(batch_size)]
        rewards = extract_sequence_rewards(data["rm_scores"]) if "rm_scores" in data.keys() else [0.0] * batch_size
        responses_text = [
            self.tokenizer.decode(
                resp[mask.bool()].tolist() if mask.numel() == resp.numel() else resp.tolist(),
                skip_special_tokens=True,
            )
            for resp, mask in zip(response_rows, response_mask_rows, strict=True)
        ]

        raw_prompts = _extract_non_tensor_list(data, "raw_prompt", batch_size)
        extra_infos = _extract_non_tensor_list(data, "extra_info", batch_size)
        extra_fields_list = _extract_non_tensor_list(data, "extra_fields", batch_size)
        reward_extra_infos = self._merge_self_teacher_reward_extra_infos(
            batch_size=batch_size,
            extra_fields_list=extra_fields_list,
            top_reward_extra_infos=_extract_non_tensor_list(data, "reward_extra_info", batch_size),
            flat_feedbacks=_extract_non_tensor_list(data, fb_key, batch_size) if fb_key else None,
            fb_key=fb_key,
        )
        reward_models = _extract_non_tensor_list(data, "reward_model", batch_size)
        multi_modal_datas = _extract_non_tensor_list(data, "multi_modal_data", batch_size)
        mm_processor_kwargs_list = _extract_non_tensor_list(data, "mm_processor_kwargs", batch_size)

        decisions = select_teacher_contexts(
            uids=uids,
            response_texts=responses_text,
            rewards=rewards,
            config=self_cfg,
            extra_infos=extra_infos,
            reward_extra_infos=reward_extra_infos,
            reward_models=reward_models,
        )

        loss_cfg = self.distillation_config.distillation_loss
        use_topk = bool(loss_cfg.loss_settings.use_topk)
        width = int(loss_cfg.topk) if use_topk else 1
        pad_token_id = getattr(self.tokenizer, "pad_token_id", None)
        if pad_token_id is None:
            pad_token_id = getattr(self.tokenizer, "eos_token_id", 0) or 0
        sampling_params = {
            "max_tokens": 1,
            "temperature": 1.0,
            "prompt_logprobs": width if use_topk else 0,
            "detokenize": False,
        }
        default_mm_kwargs = dict(self.config.data.get("mm_processor_kwargs", {}) or {})
        effective_rollout_limit = self._resolve_self_teacher_rollout_limit()
        llm_client = self._get_self_teacher_llm_client()

        def _neutral_row(student_prompt_len: int, response_len: int):
            neutral_ids, neutral_lps = build_neutral_teacher_outputs(
                student_prompt_len=student_prompt_len,
                response_len=response_len,
                topk=width,
                pad_token_id=pad_token_id,
            )
            return neutral_ids, neutral_lps, None, False

        async def _score_one(i: int):
            student_prompt_ids = prompt_rows[i].tolist()
            student_prompt_len = student_prompt_lens[i]
            response_ids = response_rows[i].tolist()
            response_len = len(response_ids)
            decision = decisions[i]
            per_sample_max_prompt = (
                effective_rollout_limit - response_len - 1 if effective_rollout_limit is not None else None
            )
            if not decision.has_context or (per_sample_max_prompt is not None and per_sample_max_prompt <= 0):
                return _neutral_row(student_prompt_len, response_len)

            sample_raw_prompt = self._resolve_self_teacher_raw_prompt(
                index=i,
                raw_prompts=raw_prompts,
                extra_fields_list=extra_fields_list,
            )
            sample_mm_data = await self._resolve_self_teacher_multimodal_data(
                sample_raw_prompt,
                multi_modal_datas[i] if multi_modal_datas is not None else None,
            )
            sample_mm_kwargs = (
                dict(mm_processor_kwargs_list[i])
                if mm_processor_kwargs_list is not None and isinstance(mm_processor_kwargs_list[i], dict)
                else dict(default_mm_kwargs)
            )
            reprompted = build_multimodal_teacher_prompt(
                raw_prompt=sample_raw_prompt,
                student_prompt_ids=student_prompt_ids,
                privileged_text=decision.privileged_text,
                tokenizer=self.tokenizer,
                processor=getattr(self, "processor", None),
                multi_modal_data=sample_mm_data,
                mm_processor_kwargs=sample_mm_kwargs,
                config=self_cfg,
                max_prompt_tokens=per_sample_max_prompt,
                reprompt_template=decision.reprompt_template,
            )
            if not reprompted.context_retained:
                return _neutral_row(student_prompt_len, response_len)

            teacher_output = await llm_client.generate(
                request_id=uuid.uuid4().hex,
                prompt_ids=reprompted.teacher_prompt_ids + response_ids,
                sampling_params=sampling_params,
                image_data=reprompted.multi_modal_data.get("images"),
                video_data=reprompted.multi_modal_data.get("videos"),
                audio_data=reprompted.multi_modal_data.get("audios"),
                mm_processor_kwargs=reprompted.mm_processor_kwargs or None,
            )
            raw_ids = torch.as_tensor(teacher_output.extra_fields["prompt_ids"], dtype=torch.int32)
            raw_lps = torch.as_tensor(teacher_output.extra_fields["prompt_logprobs"], dtype=torch.float32)
            server_teacher_prompt_len = int(raw_ids.shape[0]) - response_len
            aligned_ids, aligned_lps = align_teacher_sequence_outputs(
                teacher_ids=raw_ids,
                teacher_logprobs=raw_lps,
                teacher_prompt_len=server_teacher_prompt_len,
                student_prompt_len=student_prompt_len,
                response_len=response_len,
                pad_token_id=pad_token_id,
            )
            return aligned_ids, aligned_lps, server_teacher_prompt_len - student_prompt_len, True

        async def _score_all():
            return await asyncio.gather(*[_score_one(i) for i in range(batch_size)])

        results, self._self_teacher_replicas_awake = self._run_self_teacher_scoring(
            self_cfg,
            any(d.has_context for d in decisions),
            _score_all,
            replicas_asleep=replicas_asleep,
        )

        teacher_ids_list = [row[0] for row in results]
        teacher_logprobs_list = [row[1] for row in results]
        added_prompt_tokens = [row[2] for row in results if row[2] is not None]
        effective_mask = [bool(row[3]) for row in results]
        effective_decisions = [
            decisions[i] if effective_mask[i] else TeacherContextDecision(has_context=False, source="none")
            for i in range(batch_size)
        ]

        write_back = TensorDict(
            {
                "teacher_ids": torch.nested.as_nested_tensor(teacher_ids_list, layout=torch.jagged),
                "teacher_logprobs": torch.nested.as_nested_tensor(teacher_logprobs_list, layout=torch.jagged),
                "self_distill_mask": torch.tensor(effective_mask, dtype=torch.bool),
            },
            batch_size=batch_size,
        )
        batch = tq.kv_batch_put(keys=batch.keys, partition_id=batch.partition_id, fields=write_back)
        metrics.update(
            summarize_self_distillation_metrics(
                effective_decisions,
                added_prompt_tokens=added_prompt_tokens,
                fallback_to_pg=self_cfg.fallback_to_pg,
            )
        )
        return batch

    def _step_once(self, metrics: dict, timing_raw: dict, sample_batch_size: int):
        """Run one V1 step, inserting self-teacher scoring while rollout servers are awake.

        Faithful copy of verl's ``PPOTrainer._step_once``; deltas are DIFF-marked.
        """
        if not is_self_distillation_enabled(getattr(self, "distillation_config", None)):
            return super()._step_once(metrics, timing_raw, sample_batch_size)

        is_separate_async = self._is_separate_async()
        colocated_rm = self.reward_loop_manager.reward_loop_worker_handles is None

        # 1. sample batch from replay buffer
        # DIFF vs upstream: defer on_sample_end() until after self-teacher scoring when
        # the async reward loop already populated rm_scores and rollout replicas are awake.
        with marked_timer("gen", timing_raw, color="red"):
            self.on_sample_begin()
            batch, off_policy_metrics, _ = ray.get(
                self.streaming_dataloader.sample.remote(self.global_steps, sample_batch_size, "train")
            )
            metrics.update(off_policy_metrics)
            batch.extra_info["temperature"] = self.config.actor_rollout_ref.rollout.temperature
            if colocated_rm or is_separate_async:
                self.on_sample_end()

        # 2. [OPTIONAL] compute reward score with colocated reward model
        if colocated_rm:
            with marked_timer("reward", timing_raw, color="yellow"):
                batch = self._compute_reward_colocate(batch, metrics=metrics)

        # 2.5 [DIFF vs upstream] score reprompted self-teacher sequences on student rollout servers
        replicas_asleep = colocated_rm and not is_separate_async
        with marked_timer("self_teacher", timing_raw, color="magenta"):
            batch = self._compute_self_teacher_log_probs(
                batch,
                metrics=metrics,
                replicas_asleep=replicas_asleep,
            )
        if not is_separate_async and getattr(self, "_self_teacher_replicas_awake", not replicas_asleep):
            self.on_sample_end()

        # 3. balance batch across data parallel groups
        batch = self._balance_batch(batch, metrics=metrics)

        # 4. Compute old_log_prob.
        with marked_timer("old_log_prob", timing_raw, color="blue"):
            batch = self._compute_old_log_prob(batch, metrics=metrics)

        # 5. [OPTIONAL] Compute ref_log_prob.
        if self.use_reference_policy:
            with marked_timer("ref", timing_raw, color="olive"):
                batch = self._compute_ref_log_prob(batch, metrics=metrics)

        # 6. [OPTIONAL] Compute critic values.
        if self.use_critic:
            with marked_timer("values", timing_raw, color="cyan"):
                batch = self._compute_values(batch, metrics=metrics)

        # 7. Compute advantage and return (used for task rewards and PG fallback groups).
        with marked_timer("adv", timing_raw, color="brown"):
            batch = self._compute_advantage(batch, metrics=metrics)

        # 8. [OPTIONAL] Update critic.
        if self.use_critic:
            with marked_timer("update_critic", timing_raw, color="pink"):
                batch = self._update_critic(batch, metrics=metrics)

        # 9. Update actor.
        if self.config.trainer.critic_warmup <= self.global_steps:
            with marked_timer("update_actor", timing_raw, color="red"):
                batch = self._update_actor(batch, metrics=metrics)
            # DIFF vs upstream: refresh the EMA self-teacher adapter after actor updates.
            if self._uses_ema_self_teacher():
                decay = float(self.distillation_config.self_teacher.ema_decay)
                self.actor_rollout_wg.ema_update_adapter(source="default", target="ema", decay=decay)
                metrics["self_distillation/ema_decay"] = decay

        return batch

    def _update_actor(self, batch, metrics):
        """Mark the logits processor as needed for hidden-state and self-distillation paths.

        Verl keys its logits-processor dispatch off ``distillation_use_topk``
        (== ``loss_settings.use_topk``). Hidden-state (nitrobrew) modes set that
        flag False but still need the full ``student_logits`` tensor in the
        processor, so expand the trigger to ``use_topk or use_hidden_states``.
        """
        if not is_distillation_enabled(self.config.get("distillation")):
            return super()._update_actor(batch, metrics)

        calculate_entropy = self.config.actor_rollout_ref.actor.calculate_entropy or (
            self.config.actor_rollout_ref.actor.entropy_coeff != 0.0
        )
        loss_settings = self.distillation_config.distillation_loss.loss_settings
        distillation_use_topk = bool(loss_settings.use_topk or getattr(loss_settings, "use_hidden_states", False))
        distillation_loss_cfg = self.distillation_config.distillation_loss
        needs_pg_fallback = bool(
            is_self_distillation_enabled(self.distillation_config)
            and self.distillation_config.self_teacher.fallback_to_pg
        )
        distillation_only = (
            distillation_use_topk
            and not distillation_loss_cfg.use_task_rewards
            and not distillation_loss_cfg.use_policy_gradient
            and not needs_pg_fallback
        )

        if distillation_loss_cfg.loss_mode in ("nitrobrew", "nitrobrew_reverse_kl"):
            self._ensure_teacher_unembeds()

        ppo_mini_batch_size = self.config.actor_rollout_ref.actor.ppo_mini_batch_size
        ppo_mini_batch_size = ppo_mini_batch_size * self.config.actor_rollout_ref.rollout.n
        score_centering = OmegaConf.select(
            self.config, "actor_rollout_ref.actor.policy_loss.rollout_correction.score_centering", default=None
        )
        extra_info = {
            "calculate_entropy": calculate_entropy,
            "distillation_use_topk": distillation_use_topk,
            "distillation_only": distillation_only,
            "global_batch_size": ppo_mini_batch_size,
            "mini_batch_size": ppo_mini_batch_size,
            "epochs": self.config.actor_rollout_ref.actor.ppo_epochs,
            "seed": self.config.actor_rollout_ref.actor.data_loader_seed,
            "dataloader_kwargs": {"shuffle": self.config.actor_rollout_ref.actor.shuffle},
            "temperature": self.config.actor_rollout_ref.rollout.temperature,
        }
        if score_centering is not None:
            extra_info["score_centering"] = bool(score_centering)
        batch.extra_info.update(extra_info)

        output = self.actor_rollout_wg.update_actor(batch)
        output = rename_dict(output["metrics"], "actor/")
        output["perf/mfu/actor"] = output.pop("actor/mfu")
        actor_metrics = reduce_metrics(output)
        metrics.update(actor_metrics)
        return batch
