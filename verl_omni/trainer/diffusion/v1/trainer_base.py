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

import logging
import math
import os
import uuid
from abc import ABC, abstractmethod
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import cached_property
from numbers import Integral
from pprint import pprint
from typing import Any, Literal

import numpy as np
import ray
import torch
import transfer_queue as tq
from omegaconf import DictConfig, OmegaConf, open_dict
from packaging.version import InvalidVersion, Version
from torchdata.stateful_dataloader import StatefulDataLoader
from tqdm import tqdm
from transfer_queue import KVBatchMeta
from verl import DataProto
from verl.checkpoint_engine import CheckpointEngineManager
from verl.experimental.agent_loop import AgentLoopManager
from verl.protocol import pad_dataproto_to_divisor
from verl.single_controller.ray import (
    RayClassWithInitArgs,
    RayWorkerGroup,
    ResourcePoolManager,
    create_colocated_worker_cls,
)
from verl.single_controller.ray.base import split_resource_pool
from verl.trainer.distillation import is_distillation_enabled
from verl.trainer.ppo.metric_utils import compute_variance_proxy_metrics, process_validation_metrics
from verl.trainer.ppo.utils import Role, need_reference_policy
from verl.trainer.ppo.v1.replay_buffer import ReplayBuffer, ReplayBufferAsync
from verl.trainer.ppo.v1.utils import MetricsAggregator
from verl.utils import tensordict_utils as tu
from verl.utils.checkpoint.checkpoint_manager import find_latest_ckpt_path
from verl.utils.config import omega_conf_to_dataclass
from verl.utils.debug import marked_timer
from verl.utils.metric import reduce_metrics
from verl.utils.py_functional import rename_dict
from verl.utils.skip import SkipManager
from verl.utils.tracking import Tracking, ValidationGenerationsLogger

from verl_omni.agent_loop.composite_agent_loop_tq import composite_ar_partition, composite_ar_row_keys
from verl_omni.pipelines.rollout_media import (
    MediaArtifact,
    previews_from_batch,
    resolve_batch_media_kind,
    resolve_is_video,
    validate_previews,
    validate_visual_media_batch_rank,
)
from verl_omni.trainer.diffusion.diffusion_algos import get_diffusion_loss_fn
from verl_omni.trainer.diffusion.diffusion_metric_utils import (
    compute_data_metrics_diffusion,
    compute_old_policy_metrics,
    compute_reward_extra_metrics_diffusion,
    compute_throughput_metrics_diffusion,
    compute_timing_metrics_diffusion,
)
from verl_omni.trainer.diffusion.diffusion_trainer_utils import (
    extract_reward,
    old_policy_decay,
    reuse_proximal_anchor,
    skip_old_log_prob,
    track_nonfinite_grad_streak,
)
from verl_omni.trainer.diffusion.ray_diffusion_trainer import (
    BaseRayDiffusionTrainer,
    _resolve_rollout_media_field,
    _to_diffusion_worker_tensordict,
    _validate_generation_outputs,
    compute_advantage,
    dump_generations,
)
from verl_omni.trainer.diffusion.rollout_correction import (
    apply_bypass_mode_to_diffusion_batch,
    apply_rollout_correction_to_diffusion_batch,
    compute_rollout_corr_metrics_from_batch,
    rollout_correction_enabled,
)
from verl_omni.trainer.diffusion.teacher_manager import DiffusionTeacherManager
from verl_omni.trainer.diffusion.v1.tq_utils import (
    DiffusionStepSidecar,
    canonicalize_diffusion_tq_meta,
    diffusion_dump_tq_fields,
    diffusion_metric_tq_fields,
    diffusion_tq_batch_to_dataproto,
    sort_diffusion_tq_meta_keys,
)
from verl_omni.trainer.perf_profiler_trigger import (
    PerfProfilerTriggerController,
    ProfileWindowMixin,
    build_perf_profiler_controller,
)
from verl_omni.trainer.training_watchdog import build_training_watchdog, report_training_watchdog
from verl_omni.utils.config import resolve_lora_config, validate_composite_v1_config
from verl_omni.utils.determinism import determinism_generator
from verl_omni.utils.net_utils import worker_group_port_ranges
from verl_omni.utils.skip import annotate_stage, init_skip_manager, log_skip_summary
from verl_omni.utils.tracking import batch_items, validate_audio_batch
from verl_omni.workers.config import DiffusionTDMConfig
from verl_omni.workers.config.diffusion.model import (
    DIFFUSION_TQ_DRIVER_FIELDS,
    DIFFUSION_TQ_DRIVER_REQUIRED,
    DIFFUSION_TQ_KEYS,
)
from verl_omni.workers.config.reward import (
    named_streaming_enabled,
    reward_is_enabled,
    reward_pool_is_separate,
    reward_role_required,
    reward_scoring_configured,
    streaming_reward_enabled,
)
from verl_omni.workers.engine_workers import ActorRolloutRefWorker, resolve_teacher_infer_micro_batch_size
from verl_omni.workers.rollout.replica import DiffusionLLMServerManager as LLMServerManager
from verl_omni.workers.utils.padding import embeds_padding_2_no_padding

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))

_RATIO_LOSS_MODES = frozenset({"flow_grpo", "dance_grpo", "flow_dppo", "grpo_guard"})


def _tq_supports_checkpoint() -> bool:
    """Return whether TransferQueue supports saving and loading checkpoints."""
    try:
        version_supported = Version(getattr(tq, "__version__", "")) >= Version("0.1.9")
    except InvalidVersion:
        return False
    return (
        version_supported
        and callable(getattr(tq, "save_checkpoint", None))
        and callable(getattr(tq, "load_checkpoint", None))
    )


DIFFUSION_TRAINER_REGISTRY: dict[str, type] = {}


def register_diffusion_trainer(name: str):
    """Class decorator that registers a PolicyGradientDiffusionTrainerV1 subclass."""

    def decorator(cls):
        DIFFUSION_TRAINER_REGISTRY[name] = cls
        return cls

    return decorator


def get_diffusion_trainer_cls(name: str):
    """Return the diffusion v1 trainer class registered under ``name``."""
    try:
        return DIFFUSION_TRAINER_REGISTRY[name]
    except KeyError:
        available = ", ".join(sorted(DIFFUSION_TRAINER_REGISTRY)) or "<none>"
        raise ValueError(f"Unknown diffusion trainer '{name}'. Available: {available}.") from None


def _copy_media_to_cpu(value):
    """Return an independent CPU snapshot safe for background media export."""
    if isinstance(value, torch.Tensor):
        return value.detach().to(device="cpu", copy=True)
    if isinstance(value, MediaArtifact):
        return replace(value, data=_copy_media_to_cpu(value.data))
    if isinstance(value, list):
        return [_copy_media_to_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_copy_media_to_cpu(item) for item in value)
    return value


class PolicyGradientDiffusionTrainerV1(ProfileWindowMixin, ABC):
    """Base class for v1 policy-gradient diffusion trainers.

    Mirrors the upstream ``PPOTrainer`` v1 lifecycle (replay buffer, TransferQueue
    rollout handoff, mode hooks, ``fit``/``step``) while keeping the diffusion
    ``DataProto`` compute contract. Subclasses only define mode-specific hooks
    (when rollout replicas sleep, abort, resume, or receive updated weights).
    """

    _perf_profiler_controller: PerfProfilerTriggerController | None = None
    _is_composite: bool = False

    def __init__(self, config: DictConfig) -> None:
        self.config = config
        self._is_distillation = config.algorithm.get("trainer_type", "policy_gradient") == "distillation"
        if self._is_distillation:
            self._configure_tdm_trainer(config)
        self.trainer_mode = config.trainer.v1.trainer_mode
        self.parameter_sync_step = config.trainer.v1.get(self.trainer_mode, {}).get("parameter_sync_step", 1)
        loss_mode = config.actor_rollout_ref.actor.diffusion_loss.loss_mode
        self._is_direct_preference = config.algorithm.get("trainer_type", "policy_gradient") == "direct_preference"
        if self._is_direct_preference:
            if config.algorithm.get("sample_source", "online") == "offline":
                raise NotImplementedError(
                    "Diffusion offline DPO stays on the v0 trainer by design. Use "
                    "`python -m verl_omni.trainer.main_diffusion` (the legacy v0 entrypoint)."
                )
            self._loss_fn = get_diffusion_loss_fn(loss_mode)
            self._loss_fn.validate_trainer_config(config)
            self._has_old_adapter = "old" in resolve_lora_config(config.actor_rollout_ref.model).adapters
            if self._has_old_adapter:
                self._validate_old_adapter_config()
        else:
            self._loss_fn = None
            self._has_old_adapter = False
        # DPO needs trainer-side ref noise preds even when KL is disabled.
        self.use_reference_policy = need_reference_policy(config) or (loss_mode == "dpo")
        self.use_rm = reward_is_enabled(config)
        self.use_teacher_policy = is_distillation_enabled(config.get("distillation"))
        self.worker_side_trajectory = config.trainer.v1.get("worker_side_trajectory", False)
        if not isinstance(self.worker_side_trajectory, bool):
            raise ValueError("trainer.v1.worker_side_trajectory must be a boolean")
        if self.worker_side_trajectory and self.trainer_mode != "sync":
            raise ValueError("worker_side_trajectory currently requires trainer.v1.trainer_mode=sync")
        if self.worker_side_trajectory and (
            self._is_direct_preference or self.use_teacher_policy or not streaming_reward_enabled(config)
        ):
            raise ValueError(
                "worker_side_trajectory currently requires policy-gradient training with rollout-side rewards "
                "and no teacher; direct-preference and driver-side reward consumers require full trajectories."
            )
        if self.worker_side_trajectory:
            fields = omega_conf_to_dataclass(config.actor_rollout_ref.model.trajectory_fields)
            if not fields.required:
                raise ValueError("worker_side_trajectory requires actor_rollout_ref.model.trajectory_fields.required")
        self.distillation_config = omega_conf_to_dataclass(config.distillation) if self.use_teacher_policy else None
        self._perf_profiler_controller = build_perf_profiler_controller(
            config,
            trainer_mode=self.trainer_mode,
            role_profilers=self._profile_role_configs(),
        )
        self.skip_old_log_prob = skip_old_log_prob(config)
        validate_composite_v1_config(config)
        self._is_composite = config.algorithm.get("trainer_type", "policy_gradient") == "composite_policy_gradient"
        self.freeze_diffusion = (
            bool(OmegaConf.select(config, "actor_rollout_ref.model.freeze_diffusion", default=False))
            and self._is_composite
        )
        if self.skip_old_log_prob and self._is_composite:
            logger.info(
                "The DiT loss reads no log-probs; skipping DiT old_log_prob only "
                "(AR old_log_prob still runs for the AR update)."
            )
        elif self.skip_old_log_prob:
            logger.info("The actor loss reads no log-probs; skipping the old_log_prob stage.")
        self.reuse_proximal_anchor = reuse_proximal_anchor(config)
        self._teacher_one_step_off = self.use_teacher_policy and self.distillation_config.scheduler == "one_step_off"
        self._pending_teacher_batch = None
        self.replay_buffer = self._build_replay_buffer()
        self._step_sidecar = DiffusionStepSidecar()

        # ref_in_actor: reference policy is the actor without lora applied.
        self.ref_in_actor = resolve_lora_config(config.actor_rollout_ref.model).enabled

        self.checkpoint_manager = None
        self.global_steps = 0
        # Local update index within the parameter-sync cycle.
        self.local_trigger_step = 0
        self._nonfinite_grad_streak = 0
        self.timing_raw = {}
        self.curr_step_profile = False
        self._init_profile_state()
        default_ratio_rules = loss_mode in _RATIO_LOSS_MODES
        self._training_watchdog = build_training_watchdog(
            config,
            defaults={
                "enable_reward_zero_grad": default_ratio_rules,
                "enable_ratio_out_of_bounds": default_ratio_rules,
            },
        )

    def _configure_tdm_trainer(self, config) -> None:
        self.tdm_config = omega_conf_to_dataclass(config.tdm, DiffusionTDMConfig)
        with open_dict(config):
            config.actor_rollout_ref.actor.optim.lr = float(self.tdm_config.student_lr)
            config.actor_rollout_ref.actor.optim.clip_grad = float(self.tdm_config.max_grad_norm)
        self._configure_reward_workers(config)
        self._validate_tdm_batch_geometry(config)

    @staticmethod
    def _configure_reward_workers(config) -> None:
        if not reward_scoring_configured(config):
            with open_dict(config):
                config.reward.num_workers = 0

    @staticmethod
    def _validate_tdm_batch_geometry(config) -> None:
        mini_batch = int(config.actor_rollout_ref.actor.ppo_mini_batch_size)
        mini_batch *= max(int(config.actor_rollout_ref.rollout.n), 1)
        world_size = int(config.trainer.n_gpus_per_node) * int(config.trainer.nnodes)
        ulysses = int(config.actor_rollout_ref.actor.fsdp_config.get("ulysses_sequence_parallel_size", 1) or 1)
        if ulysses <= 0 or world_size % ulysses != 0:
            raise ValueError(f"Cannot derive the data-parallel size from {world_size} GPUs and ulysses={ulysses}.")
        dp_size = world_size // ulysses
        if mini_batch % dp_size != 0:
            raise ValueError(
                f"data-parallel size ({dp_size}) must divide ppo_mini_batch_size * rollout.n ({mini_batch}); "
                "adjust NUM_GPUS or the batch size."
            )

    def _set_tdm_update_metadata(self, data) -> None:
        tdm = self.tdm_config
        data.meta_info.update(
            {
                "tdm_fake_score_lr": float(tdm.fake_score_lr),
                "tdm_fake_score_betas": tuple(tdm.fake_score_betas),
                "tdm_max_grad_norm": float(tdm.max_grad_norm),
                "tdm_teacher_guidance_scale": float(tdm.teacher_guidance_scale),
                "tdm_score_weight": float(tdm.score_weight),
                "tdm_normalization_epsilon": float(tdm.normalization_epsilon),
                "tdm_objective_variant": tdm.objective_variant,
                "tdm_seed": int(self.config.actor_rollout_ref.actor.data_loader_seed),
                "tdm_update_index": int(self.global_steps),
            }
        )
        if tdm.huber_c is not None:
            data.meta_info["tdm_huber_c"] = float(tdm.huber_c)
        if tdm.ema_decay is not None:
            data.meta_info["tdm_ema_decay"] = float(tdm.ema_decay)

    def _train_tdm_batch(
        self,
        metrics: dict,
        timing_raw: dict,
        batch_meta: KVBatchMeta,
        data: DataProto,
    ) -> KVBatchMeta:
        if "sample_level_rewards" not in data.batch:
            data.batch["sample_level_rewards"] = torch.zeros(len(data), dtype=torch.float32)
        if "sample_level_scores" not in data.batch:
            data.batch["sample_level_scores"] = data.batch["sample_level_rewards"]
        self._set_tdm_update_metadata(data)
        with marked_timer("update_actor", timing_raw, color="red"):
            actor_output = self._update_actor(data)
            metrics.update(reduce_metrics(actor_output.meta_info["metrics"]))
        return batch_meta

    def _build_replay_buffer(self) -> ReplayBuffer:
        sampler_config = self.config.trainer.v1.sampler
        if sampler_config.get("drop_incomplete_groups", False):
            if self.trainer_mode != "sync":
                raise ValueError("drop_incomplete_groups is only supported with trainer_mode='sync'")
            max_refill_rounds = sampler_config.get("max_incomplete_group_refill_rounds", 3)
            if isinstance(max_refill_rounds, bool) or not isinstance(max_refill_rounds, int) or max_refill_rounds <= 0:
                raise ValueError("max_incomplete_group_refill_rounds must be a positive integer")

        replay_buffer_cls = ReplayBuffer if self.trainer_mode == "sync" else ReplayBufferAsync
        # ReplayBuffer.sample() discovers finished groups by sleeping a fixed
        # poll_interval between tq.kv_list() calls. The upstream 2.0s default
        # quantizes sync gen: sample() returns only on a poll boundary, so a
        # rollout finishing mid-sleep idles the trainer for the remainder
        # (observed +1.15s/step on Qwen-Image FlowGRPO). Sync mode has nothing
        # to overlap with the wait, so poll fast unless configured otherwise.
        poll_interval = sampler_config.get("poll_interval", None)
        if poll_interval is None:
            poll_interval = 2.0 if self.trainer_mode == "separate_async" else 0.05
        return replay_buffer_cls(
            trainer_mode=self.trainer_mode,
            trainer_config=self.config.trainer.v1.get(self.trainer_mode, {}),
            max_off_policy_threshold=sampler_config.max_off_policy_threshold,
            max_off_policy_strategy=sampler_config.max_off_policy_strategy,
            sampler_kwargs=sampler_config.sampler_kwargs,
            refill_fn=self._add_prompts_to_generate,
            poll_interval=float(poll_interval),
        )

    def init(self):
        """Initialize workers, rollout server, reward loop, checkpoint engine."""
        self._setup()
        self.on_init_end()

    def _policy_adapter_specs(self) -> tuple[tuple[str, str], ...]:
        """Return adapter names and their algorithm config prefixes."""
        specs = self._loss_fn.extra_ema_adapters if self._loss_fn is not None else ()
        if self._has_old_adapter:
            specs += (("old", "old_policy"),)
        return specs

    def _initialize_policy_adapters(self):
        """Initialize snapshots before checkpoint restoration can replace them."""
        for target, _ in self._policy_adapter_specs():
            self.actor_rollout_wg.copy_adapter(source="default", target=target)

    @property
    def _training_step_limit(self) -> int:
        """Last step allowed by both the epoch and configured step limits."""
        return min(self.total_training_steps, self.steps_per_epoch * self.config.trainer.total_epochs)

    def _rollout_server_managers(self) -> list:
        """LLM server managers whose inference engines take part in rollout profiling.

        Subclasses owning additional replicas (e.g. the standalone rollout of separate-async
        training) extend this list so those engines are profiled as well.
        """
        managers = [getattr(self, "llm_server_manager", None)]
        return [manager for manager in managers if manager is not None]

    def _profile_role_configs(self) -> dict[str, DictConfig | None]:
        roles = self.config.actor_rollout_ref
        actor = OmegaConf.select(roles, "actor.profiler")
        profilers = {"train": actor}
        if self.use_reference_policy:
            profilers["ref"] = actor
        if self.use_teacher_policy:
            profilers["teacher"] = (
                OmegaConf.select(roles, "ref.profiler")
                if self.distillation_config is not None and self.distillation_config.nnodes > 0
                else actor
            )
        profilers["rollout"] = OmegaConf.select(roles, "rollout.profiler")
        return profilers

    def _profile_worker_groups(self, roles: set[str] | None = None) -> list[tuple[object, dict]]:
        """Return distinct training worker groups and their profiler start arguments."""
        groups = [(self.actor_rollout_wg, {"role": "train", "profile_step": self.global_steps})]

        if self.use_reference_policy and self.ref_policy_wg is not None:
            groups.append((self.ref_policy_wg, {"role": "ref", "profile_step": self.global_steps}))

        if self.use_teacher_policy:
            groups.extend(
                (worker_group, {"role": "teacher", "profile_step": self.global_steps})
                for worker_group in self.teacher_model_manager.teacher_wg.values()
            )

        distinct_groups = []
        seen = set()
        for worker_group, kwargs in groups:
            if id(worker_group) in seen or (roles is not None and kwargs["role"] not in roles):
                continue
            seen.add(id(worker_group))
            distinct_groups.append((worker_group, kwargs))
        return distinct_groups

    def _profile_worker_roles(self) -> set[str]:
        return {kwargs["role"] for worker_group, kwargs in self._profile_worker_groups() if worker_group is not None}

    def _on_profiling_step_end(self) -> None:
        """Advance profiling step state and close a window at its boundary."""
        profiler = self.config.global_profiler
        static_steps = profiler.steps or []
        step_limit = self._training_step_limit
        this_step_profile = self.curr_step_profile
        self.next_step_profile = self.global_steps + 1 in static_steps
        is_last_step = self.global_steps >= step_limit
        self.curr_step_profile = self.next_step_profile

        controller = self._perf_profiler_controller
        if controller is not None:
            self.prev_step_profile = controller.on_step_end(
                self.global_steps,
                this_step_profile=this_step_profile,
                next_step_profile=self.next_step_profile,
                is_last_step=is_last_step,
                step_limit=step_limit,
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
            profiled_steps = [step for step in static_steps if step <= step_limit]
            run_command = bool(profiled_steps and (self.global_steps == max(profiled_steps) or is_last_step))
            self._close_profile_window(run_command=run_command)

    def fit(self, agent_loop_manager: AgentLoopManager) -> None:
        """Run the v1 training loop, mirroring upstream ``PPOTrainer.fit``."""
        self.agent_loop_manager = agent_loop_manager
        self._init_profile_state()
        controller = self._perf_profiler_controller
        if controller is not None:
            controller.reset()

        # initialize SkipManager (verl rollout skip + verl-omni stage skip; no-op until configured).
        init_skip_manager(self.config)

        self.logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )
        self.validation_generations_logger = ValidationGenerationsLogger(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
        )

        val_only = self.config.trainer.get("val_only", False)
        if val_only or self.config.trainer.get("val_before_train", True):
            self.on_validate_begin()
            val_metrics = self._validate()
            self.on_validate_end()
            assert val_metrics, f"{val_metrics=}"
            pprint(f"Initial validation metrics: {val_metrics}")
            self.logger.log(data=val_metrics, step=self.global_steps)
            if val_only:
                self._shutdown_dump_executor()
                self._shutdown_dataloaders()
                return

        if self._training_watchdog is not None:
            self._training_watchdog.reset()
        current_epoch = self.global_steps // self.steps_per_epoch
        progress_bar = tqdm(total=self.total_training_steps, initial=self.global_steps, desc="Diffusion Training")

        self.global_steps += 1
        SkipManager.set_step(self.global_steps)
        self._reissue_inflight_prompts()
        self.prev_step_profile = False
        self.curr_step_profile = (
            self.global_steps in self.config.global_profiler.steps
            if self.config.global_profiler.steps is not None
            else False
        )
        self.next_step_profile = False

        try:
            self.on_train_begin()
            last_val_metrics = None
            while self.global_steps <= self._training_step_limit:
                # Final checkpoint/validation use the configured step cap.
                is_step_limit_reached = self.global_steps >= self.total_training_steps
                metrics: dict = {}
                self.timing_raw: dict = {}
                with marked_timer("step", self.timing_raw):
                    self.on_step_begin()
                    self._on_profiling_step_start()
                    batch = self.step(metrics, self.timing_raw)
                    did_save_checkpoint = self.config.trainer.save_freq > 0 and (
                        is_step_limit_reached or self.global_steps % self.config.trainer.save_freq == 0
                    )
                    if did_save_checkpoint:
                        with marked_timer("save_checkpoint", self.timing_raw, color="green"):
                            self._save_checkpoint()
                    self.on_step_end()
                    self._on_profiling_step_end()
                    metrics.update(self._consume_sync_metrics())

                did_validate = self.config.trainer.test_freq > 0 and (
                    is_step_limit_reached or self.global_steps % self.config.trainer.test_freq == 0
                )
                if did_validate:
                    with marked_timer("testing", self.timing_raw, color="green"):
                        self.on_validate_begin()
                        val_metrics = self._validate()
                        self.on_validate_end()
                        if is_step_limit_reached:
                            last_val_metrics = val_metrics
                    metrics.update(val_metrics)

                self._compute_metrics(batch, metrics, self.timing_raw, self.global_steps, current_epoch)

                self._report_training_watchdog(metrics)
                if controller is not None:
                    rollout = self.config.actor_rollout_ref.rollout
                    pipeline = rollout.pipeline
                    if controller.on_step_metrics(
                        self.global_steps,
                        metrics,
                        workload={
                            "trainer_type": self.config.algorithm.get("trainer_type", "policy_gradient"),
                            "train_batch_size": self.config.data.train_batch_size,
                            "num_images": metrics.get("perf/total_num_images"),
                            "rollout_n": rollout.n,
                            "height": pipeline.height,
                            "width": pipeline.width,
                            "num_frames": pipeline.num_frames,
                            "num_inference_steps": pipeline.num_inference_steps,
                        },
                        prev_step_profile=self.prev_step_profile,
                        next_step_profile=self.next_step_profile,
                        step_limit=self._training_step_limit,
                        maintenance=did_save_checkpoint or did_validate,
                        worker_roles=self._profile_worker_roles(),
                        has_rollout_managers=bool(self._rollout_server_managers()),
                    ):
                        self.curr_step_profile = True

                rollout_data_dir = self.config.trainer.get("rollout_data_dir", None)
                rollout_data_save_freq = self.config.trainer.get("rollout_data_save_freq", 1)
                if rollout_data_dir and rollout_data_save_freq > 0 and self.global_steps % rollout_data_save_freq == 0:
                    self._log_rollout_data(batch, self.timing_raw, rollout_data_dir)

                tq.kv_clear(keys=batch.keys, partition_id=batch.partition_id)
                self._clear_composite_ar_rows_for_step(batch)
                sidecar = getattr(self, "_step_sidecar", None)
                if sidecar is not None:
                    sidecar.evict(batch.partition_id, batch.keys)

                self.logger.log(data=metrics, step=self.global_steps)
                progress_bar.update(1)
                self.global_steps += 1
                SkipManager.set_step(self.global_steps)
                current_epoch = (self.global_steps - 1) // self.steps_per_epoch
                if is_step_limit_reached:
                    pprint(f"Final validation metrics: {last_val_metrics}")
                    progress_bar.close()
                    break

            self.on_train_end()
            self._on_profiling_train_end()
            log_skip_summary(self.logger, self.global_steps)
            self._shutdown_dump_executor()
            self._shutdown_dataloaders()
        finally:
            sidecar = getattr(self, "_step_sidecar", None)
            if sidecar is not None:
                sidecar.clear()
            self._cleanup_active_profiling()

    def _report_training_watchdog(self, metrics: dict[str, Any]) -> None:
        if self._training_watchdog is None:
            return
        report_training_watchdog(self._training_watchdog, self.global_steps, metrics, logger)

    def step(self, metrics: dict, timing_raw: dict) -> KVBatchMeta:
        """Feed one train batch and run ``parameter_sync_step`` local updates."""
        train_batch_size = self.config.data.train_batch_size
        assert train_batch_size % self.parameter_sync_step == 0, (
            f"train_batch_size ({train_batch_size}) must be divisible by "
            f"parameter_sync_step ({self.parameter_sync_step})"
        )
        sample_batch_size = train_batch_size // self.parameter_sync_step

        prepare_metrics = self.prepare_step()

        metrics_aggregator = MetricsAggregator()
        metrics_aggregator.aggregation_rules["sum"].extend(
            [
                "training/rollout_failure/evicted_groups",
                "training/rollout_failure/evicted_trajectories",
                "training/rollout_failure/refilled_prompts",
                "training/rollout_failure/refill_rounds",
            ]
        )
        if prepare_metrics:
            metrics_aggregator.add_step_metrics(prepare_metrics)
        prefetched_batches = None
        if self._should_prefetch_local_batches():
            prefetched_batches = []
            with marked_timer("gen", timing_raw, color="red"):
                self.on_sample_begin()
                for trigger_idx in range(self.parameter_sync_step):
                    self.local_trigger_step = trigger_idx
                    prefetched_batches.append(self._sample_training_batch(sample_batch_size))
                self.on_sample_end()

        combined_keys: list = []
        combined_tags: list = []
        combined_partition_id = "train"
        for trigger_idx in range(self.parameter_sync_step):
            self.local_trigger_step = trigger_idx
            iter_metrics: dict = {}
            if prefetched_batches is None:
                batch = self._step_once(iter_metrics, timing_raw, sample_batch_size)
            else:
                batch_meta, off_policy_metrics = prefetched_batches[trigger_idx]
                iter_metrics.update(off_policy_metrics)
                batch = self._train_sampled_batch(iter_metrics, timing_raw, batch_meta)
            sample_count = sum(not tag.get("is_padding", False) for tag in batch.tags)
            metrics_aggregator.add_step_metrics(iter_metrics, sample_count=sample_count)
            combined_keys.extend(batch.keys)
            combined_tags.extend(batch.tags)
            combined_partition_id = batch.partition_id

        metrics.update(metrics_aggregator.get_aggregated_metrics())
        return KVBatchMeta(partition_id=combined_partition_id, keys=combined_keys, tags=combined_tags)

    def prepare_step(self) -> dict:
        """Submit this step's prompt batch before any mini-batch is sampled."""
        with marked_timer("feed", self.timing_raw):
            self._add_batch_to_generate()
        return {}

    def _step_once(self, metrics: dict, timing_raw: dict, sample_batch_size: int) -> KVBatchMeta:
        """Sample one mini-batch from the replay buffer and run the diffusion PG pipeline."""
        batch_meta = self._sample_batch(metrics, timing_raw, sample_batch_size)
        if not self._teacher_one_step_off:
            return self._train_sampled_batch(metrics, timing_raw, batch_meta)

        # One-step-off: teacher scoring of the batch sampled here overlaps the actor
        # update on the previously sampled batch. The first step samples twice to
        # fill the pipeline; the last sampled batch is never trained.
        prev, self._pending_teacher_batch = self._pending_teacher_batch, self._convert_and_dispatch(batch_meta)
        if prev is None:
            next_meta = self._sample_batch(metrics, timing_raw, sample_batch_size)
            prev, self._pending_teacher_batch = self._pending_teacher_batch, self._convert_and_dispatch(next_meta)
        batch_meta, data, teacher_handle = prev
        return self._train_sampled_batch(metrics, timing_raw, batch_meta, data=data, teacher_handle=teacher_handle)

    def _sample_batch(self, metrics: dict, timing_raw: dict, sample_batch_size: int) -> KVBatchMeta:
        """Sample one mini-batch from the replay buffer inside the rollout-mode hooks."""
        with marked_timer("gen", timing_raw, color="red"):
            self.on_sample_begin()
            batch_meta, off_policy_metrics = self._sample_training_batch(sample_batch_size)
            metrics.update(off_policy_metrics)
            self.on_sample_end()
        return batch_meta

    def _read_training_batch(self, batch_meta: KVBatchMeta) -> DataProto:
        """Read training data; projected batches carry row keys, not KVBatchMeta, to workers."""
        pad_token_id = self.tokenizer.pad_token_id or 0
        if not self.worker_side_trajectory:
            return diffusion_tq_batch_to_dataproto(batch_meta, pad_token_id=pad_token_id)

        batch = diffusion_tq_batch_to_dataproto(
            batch_meta, pad_token_id=pad_token_id, select_fields=list(DIFFUSION_TQ_DRIVER_FIELDS)
        )
        available = set(batch.batch.keys())
        if "uid" in batch.non_tensor_batch:
            available.add("uid")
        if missing := DIFFUSION_TQ_DRIVER_REQUIRED - available:
            raise ValueError(f"Projected training read is missing required driver fields: {sorted(missing)}")
        # The converter uses the same order; the keys then follow DataProto slicing and padding.
        order = sort_diffusion_tq_meta_keys(batch_meta)
        batch.non_tensor_batch[DIFFUSION_TQ_KEYS] = np.array([batch_meta.keys[i] for i in order], dtype=object)
        return batch

    def _convert_and_dispatch(self, batch_meta: KVBatchMeta):
        """Convert a sampled batch and start teacher scoring without waiting on it."""
        data = self._read_training_batch(batch_meta)
        return batch_meta, data, self.teacher_model_manager.dispatch_prev_sample_mean(data)

    def _record_step_sidecar(
        self,
        batch_meta: KVBatchMeta,
        data: DataProto,
        algorithm: Literal["policy_gradient", "direct_preference"],
    ) -> None:
        if getattr(self, "_step_sidecar", None) is None:
            self._step_sidecar = DiffusionStepSidecar()
        self._step_sidecar.record(batch_meta, data, algorithm)

    def _train_sampled_batch(
        self,
        metrics: dict,
        timing_raw: dict,
        batch_meta: KVBatchMeta,
        data: DataProto | None = None,
        teacher_handle=None,
    ) -> KVBatchMeta:
        """Run one diffusion policy-gradient update on an already sampled mini-batch."""
        if self._is_composite:
            # Drop before converting so AR and DiT rows stay aligned for reward extract.
            rollout = self.config.actor_rollout_ref.rollout
            batch_meta = self._drop_incomplete_composite_groups(batch_meta, m=int(rollout.m), n=int(rollout.n))
            if not batch_meta.keys:
                raise ValueError(
                    "Composite training sampled no complete diffusion groups "
                    f"(expected rollout.m * rollout.n = {int(rollout.m) * int(rollout.n)} "
                    "rows per prompt). Enable trainer.v1.sampler.drop_incomplete_groups "
                    "so failure-tagged leftovers are refilled."
                )
        if data is None:
            data = self._read_training_batch(batch_meta)
        if getattr(self, "_is_distillation", False):
            return self._train_tdm_batch(metrics, timing_raw, batch_meta, data)

        # [OPTIONAL] colocated reward model
        if self.reward_loop_manager.reward_loop_worker_handles is None and self.use_rm:
            with marked_timer("reward", timing_raw, color="yellow"):
                # The mode hooks (sync on_sample_end, separate_async switch_to_trainer)
                # already put the colocated replicas to sleep; they stay asleep through
                # training (~55GB of Qwen-Image weights at rollout TP=1 would OOM next to
                # the actor update), and the hook that next hands them to generation
                # wakes and weight-syncs them.
                data = data.union(self._compute_reward_colocate(data))

        if self._is_direct_preference:
            return self._train_direct_preference_batch(metrics, timing_raw, batch_meta, data)
        if self._is_composite:
            return self._train_composite_batch(metrics, timing_raw, batch_meta, data)

        data = self._balance_batch(data, metrics=metrics)

        # Bypass mode: skip old_log_prob recompute (2 policies).
        rollout_corr_config = self.config.algorithm.get("rollout_correction", None)
        bypass_recomputing_logprobs = bool(rollout_corr_config and rollout_corr_config.get("bypass_mode", False))
        if bypass_recomputing_logprobs:
            apply_bypass_mode_to_diffusion_batch(data)
        elif not self.skip_old_log_prob:
            reused = self._proximal_anchor_rows(data)
            if self.reuse_proximal_anchor:
                metrics["actor/proximal_anchor_reused"] = 0.0 if reused is None else float(reused.mean())
            if reused is None or not reused.all():
                with marked_timer("old_log_prob", timing_raw, color="blue"):
                    old_log_prob = self._compute_old_log_prob(data if reused is None else data.select_idxs(~reused))
                    metrics.update(old_log_prob.meta_info.pop("metrics", {}))
                    if reused is not None:
                        anchor = {}
                        for key, value in old_log_prob.batch.items():
                            anchor[key] = value.new_zeros((len(data), *value.shape[1:]))
                            anchor[key][torch.from_numpy(~reused)] = value
                        old_log_prob = DataProto.from_dict(tensors=anchor)
                    data = data.union(old_log_prob)
                assert "old_log_probs" in data.batch, f'"old_log_probs" not in {data.batch.keys()}'
            if reused is not None:
                num_timesteps = data.batch["all_timesteps"].shape[1]
                data.batch["reuse_proximal_anchor"] = torch.from_numpy(reused)[:, None].repeat(1, num_timesteps)

        data = self._apply_rollout_correction(
            data,
            metrics=metrics,
            timing_raw=timing_raw,
            rollout_corr_config=rollout_corr_config,
            bypass_mode=bypass_recomputing_logprobs,
        )

        if self.use_reference_policy:
            with marked_timer("ref", timing_raw, color="olive"):
                ref_log_prob = self._compute_ref_log_prob(data)
                data = data.union(ref_log_prob)

        if self.use_teacher_policy:
            if teacher_handle is not None:
                # one-step-off: scoring was dispatched when this batch was sampled
                with marked_timer("wait_prev_teacher", timing_raw, color="olive"):
                    data = data.union(self.teacher_model_manager.collect_prev_sample_mean(teacher_handle))
            else:
                # score the rollout trajectories with the frozen teacher
                with marked_timer("teacher", timing_raw, color="olive"):
                    data = data.union(self.teacher_model_manager.compute_prev_sample_mean(data))

        with marked_timer("adv", timing_raw, color="brown"):
            data = self._compute_advantage(data)

        with marked_timer("update_actor", timing_raw, color="red"):
            actor_output = self._update_actor(data)
            actor_metrics = reduce_metrics(actor_output.meta_info["metrics"])
            metrics.update(actor_metrics)

        n_keys = len(batch_meta.keys)
        self._record_step_sidecar(batch_meta, data[:n_keys] if len(data) > n_keys else data, "policy_gradient")
        return batch_meta

    def _validate_old_adapter_config(self):
        """Require the NFT old-adapter rollout/loss contract."""
        rollout_cfg = self.config.actor_rollout_ref.rollout
        actor_loss_cfg = self.config.actor_rollout_ref.actor.diffusion_loss
        if rollout_cfg.rollout_adapter != "old":
            raise ValueError("Old-adapter algorithms require actor_rollout_ref.rollout.rollout_adapter=old.")
        if not get_diffusion_loss_fn(actor_loss_cfg.loss_mode).uses_old_adapter:
            raise ValueError(
                "Old-adapter algorithms require an actor_rollout_ref.actor.diffusion_loss.loss_mode that trains "
                f"against the old adapter, got {actor_loss_cfg.loss_mode}."
            )

    def _prepare_actor_batch(self, batch: DataProto, reward_tensor: torch.Tensor) -> DataProto:
        """Delegate algorithm-specific rollout-to-actor batch preparation."""
        reward_tensor = reward_tensor.squeeze(-1).float() if reward_tensor.ndim > 1 else reward_tensor.float()
        return self._loss_fn.prepare_actor_batch(batch, reward_tensor, self.config)

    @annotate_stage("ref_log_prob")
    def _compute_ref_noise_pred(self, data: DataProto) -> DataProto | None:
        """Reference transformer output and shared flow tensors for DPO."""
        batch_td = _to_diffusion_worker_tensordict(data)
        batch_td = embeds_padding_2_no_padding(batch_td)
        metadata = {
            "compute_loss": False,
            "height": self.config.actor_rollout_ref.model.pipeline.height,
            "width": self.config.actor_rollout_ref.model.pipeline.width,
            "vae_scale_factor": self.config.actor_rollout_ref.model.get("vae_scale_factor", 8),
        }
        if self.ref_in_actor:
            metadata["no_lora_adapter"] = True
        tu.assign_non_tensor(batch_td, **metadata)
        if self.ref_in_actor:
            output = self.actor_rollout_wg.infer_actor_batch(batch_td)
        else:
            output = self.ref_policy_wg.infer_ref_batch(batch_td)
        if output is None:
            return None

        noise_pred = tu.get(output, "noise_pred")
        if noise_pred is None:
            raise RuntimeError(
                "Reference infer returned noise_pred=None. Diffusion DPO requires "
                "model_type=diffusion_dpo_model so infer_actor_batch / infer_ref_batch "
                "emit noise_pred rather than SDE log_probs."
            )
        if noise_pred.ndim >= 2 and noise_pred.shape[1] == 1:
            noise_pred = noise_pred[:, 0]
        noise = tu.get(output, "noise")
        if noise.ndim >= 2 and noise.shape[1] == 1:
            noise = noise[:, 0]
        timesteps = tu.get(output, "timesteps")
        if timesteps.ndim >= 2 and timesteps.shape[1] == 1:
            timesteps = timesteps[:, 0]
        ref_output = {
            "ref_noise_pred": noise_pred.float(),
            "noise": noise.float(),
            "timesteps": timesteps.float(),
        }
        return DataProto.from_tensordict(tu.get_tensordict(ref_output))

    def _update_policy_adapters(self) -> dict[str, float]:
        """Refresh each policy snapshot on its own schedule and report its metrics."""
        algo_cfg = self.config.algorithm
        metrics = {}
        for target, prefix in self._policy_adapter_specs():
            if self.global_steps % getattr(algo_cfg, f"{prefix}_update_interval") != 0:
                metrics.update(compute_old_policy_metrics((False, 0.0, "none"), prefix=prefix))
                continue
            decay = getattr(algo_cfg, f"{prefix}_decay")
            if decay is None:
                decay = old_policy_decay(self.global_steps, getattr(algo_cfg, f"{prefix}_decay_schedule"))
            if decay == 0:
                self.actor_rollout_wg.copy_adapter(source="default", target=target)
                update_type = "copy"
            else:
                self.actor_rollout_wg.ema_update_adapter(source="default", target=target, decay=decay)
                update_type = "ema"
            metrics.update(compute_old_policy_metrics((True, float(decay), update_type), prefix=prefix))
        return metrics

    def _train_direct_preference_batch(
        self, metrics: dict, timing_raw: dict, batch_meta: KVBatchMeta, data: DataProto
    ) -> KVBatchMeta:
        """Online DPO / DiffusionNFT update: pair (or NFT-prep) then ref noise + actor.

        Unlike Flow-GRPO, DPO does not recompute SDE ``old_log_probs``. The DPO
        engine returns ``noise_pred`` from ``infer_actor_batch``, so the PG
        old-log-prob hop would crash with ``log_probs is None``.
        """
        with marked_timer("prepare_actor_batch", timing_raw, color="brown"):
            reward_tensor, reward_extra_infos_dict = extract_reward(data)
            data.batch["sample_level_scores"] = reward_tensor
            if reward_extra_infos_dict:
                data.non_tensor_batch.update({k: np.array(v) for k, v in reward_extra_infos_dict.items()})
            # Metrics cover every sampled row, including those omitted by pairing.
            data.batch["sample_level_rewards"] = data.batch["sample_level_scores"]
            n_keys = len(batch_meta.keys)
            self._record_step_sidecar(
                batch_meta,
                data[:n_keys] if len(data) > n_keys else data,
                "direct_preference",
            )
            data = self._prepare_actor_batch(data, reward_tensor)
            data.batch["sample_level_rewards"] = data.batch["sample_level_scores"]

        if self.use_reference_policy:
            with marked_timer("ref", timing_raw, color="olive"):
                ref_infer_res = self._compute_ref_noise_pred(data)
                if ref_infer_res is not None:
                    data = data.union(ref_infer_res)

        with marked_timer("update_actor", timing_raw, color="red"):
            actor_output = self._update_actor(data)
            actor_metrics = reduce_metrics(actor_output.meta_info["metrics"])
            metrics.update(actor_metrics)
            metrics.update(self._update_policy_adapters())

        return batch_meta

    def on_init_end(self):
        """Called after initialization ends."""
        return

    def on_train_begin(self):
        """Called before the training loop starts."""
        return

    def on_train_end(self):
        """Called after the training loop ends."""
        return

    def on_validate_begin(self):
        """Called before validation."""
        return

    def on_validate_end(self):
        """Called after validation."""
        return

    def on_step_begin(self):
        """Called at the beginning of each training step."""
        return

    def _should_prefetch_local_batches(self) -> bool:
        """Whether to collect the full parameter-sync cycle before training."""
        return False

    def on_sample_begin(self):
        """Called at the beginning of sampling from the replay buffer."""
        return

    @abstractmethod
    def on_step_end(self):
        """Called at the end of each training step."""
        return

    def _consume_sync_metrics(self) -> dict:
        """Weight-sync stats stashed by ``on_step_end``, merged into this step's logged metrics."""
        metrics = getattr(self, "_pending_sync_metrics", None) or {}
        self._pending_sync_metrics = {}
        return metrics

    @abstractmethod
    def on_sample_end(self):
        """Called after sampling a batch from the replay buffer."""
        return

    def _get_n_gpus_for_throughput(self) -> int:
        """Return the total number of GPUs used for throughput normalization."""
        return self.resource_pool_manager.get_n_gpus()

    def release_rollout_cache_for_weight_sync(self) -> None:
        """No-op for pure diffusion models (no KV cache)."""
        return

    def resume_rollout_cache_after_weight_sync(self) -> None:
        """No-op for pure diffusion models (no KV cache)."""
        return

    def _setup(self):
        self._init_tokenizer()
        self._init_dataloader()
        self._init_dump_executor()
        self._init_resource_pool_mgr()
        self.resource_pool_manager.create_resource_pool()
        self.resource_pool_to_cls = {pool: {} for pool in self.resource_pool_manager.resource_pool_dict.values()}
        self._normalize_dynamic_bsz_config()

        actor_rollout_resource_pool = self._init_colocated_workers()
        self._init_online_rollout_stack(actor_rollout_resource_pool)
        self.checkpoint_manager.sleep_replicas()
        self._initialize_policy_adapters()
        self._load_checkpoint()

        logger.info("diffusion v1 trainer initialized, ready to fit")

    def _init_tokenizer(self):
        import json

        from verl.utils import hf_processor, hf_tokenizer

        from verl_omni.utils.fs import resolve_model_local_dir

        local_path = resolve_model_local_dir(
            self.config.actor_rollout_ref.model.path,
            use_shm=self.config.actor_rollout_ref.model.get("use_shm", False),
        )
        trust_remote_code = self.config.data.get("trust_remote_code", False)

        if self.config.actor_rollout_ref.model.tokenizer_path is None:
            tokenizer_path = os.path.join(local_path, "tokenizer")
            self.config.actor_rollout_ref.model.tokenizer_path = (
                tokenizer_path if os.path.exists(tokenizer_path) else local_path
            )
        self.tokenizer = hf_tokenizer(
            self.config.actor_rollout_ref.model.tokenizer_path, trust_remote_code=trust_remote_code
        )

        # Resolve the diffusion architecture and let the pipeline adapter prepare
        # processor files before loading the processor (mirrors main_diffusion.py).
        model_config = self.config.actor_rollout_ref.model
        architecture = model_config.get("architecture")
        if architecture is None:
            model_index_path = os.path.join(local_path, "model_index.json")
            try:
                with open(model_index_path) as model_index_file:
                    architecture = json.load(model_index_file)["_class_name"]
            except (OSError, KeyError, json.JSONDecodeError) as exc:
                raise ValueError(
                    f"Unable to infer the diffusion architecture from {model_index_path}. "
                    "Set actor_rollout_ref.model.architecture explicitly."
                ) from exc

        from verl_omni.pipelines.model_base import DiffusionModelBase

        model_adapter = DiffusionModelBase.get_class_by_name(
            architecture,
            model_config.algorithm,
            model_config.get("external_lib"),
        )
        prepared_processor_path = model_adapter.prepare_processor_files(local_path)
        processor_path = os.path.join(local_path, "processor")
        if prepared_processor_path is not None:
            processor_path = prepared_processor_path
        if not os.path.exists(processor_path):
            processor_path = local_path
        self.processor = hf_processor(processor_path, trust_remote_code=trust_remote_code, use_fast=True)

    def _normalize_dynamic_bsz_config(self) -> None:
        actor_cfg = OmegaConf.select(self.config, "actor_rollout_ref.actor")
        rollout_cfg = OmegaConf.select(self.config, "actor_rollout_ref.rollout")
        if actor_cfg is None or rollout_cfg is None:
            return

        rollout_dynamic_bsz = OmegaConf.select(self.config, "actor_rollout_ref.rollout.log_prob_use_dynamic_bsz")
        rollout_max_tokens = OmegaConf.select(self.config, "actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu")

        with open_dict(self.config):
            if rollout_dynamic_bsz is None:
                self.config.actor_rollout_ref.rollout.log_prob_use_dynamic_bsz = False
            if rollout_max_tokens is None:
                self.config.actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu = 16384

    def _init_dataloader(self):
        from verl_omni.utils.dataset.rl_dataset import (
            create_rl_dataset,
            create_rl_sampler,
            get_collate_fn,
        )

        self.train_dataset = create_rl_dataset(
            self.config.data.train_files,
            self.config.data,
            self.tokenizer,
            self.processor,
            max_samples=self.config.data.get("train_max_samples", -1),
        )
        self.val_dataset = create_rl_dataset(
            self.config.data.val_files,
            self.config.data,
            self.tokenizer,
            self.processor,
            max_samples=self.config.data.get("val_max_samples", -1),
        )

        gen_batch_size = self._generation_batch_size()
        self.train_dataloader = StatefulDataLoader(
            dataset=self.train_dataset,
            batch_size=gen_batch_size,
            num_workers=self.config.data["dataloader_num_workers"],
            drop_last=True,
            collate_fn=get_collate_fn(self.config.data),
            sampler=create_rl_sampler(self.config.data, self.train_dataset),
            generator=determinism_generator(self.config),
        )
        self.train_dataloader_it = None
        # Per-run monotonic generation-batch number; pairs with the batch-local
        # ``index`` so TQ row ordering survives multi-batch sampling paths.
        self._gen_batch_seq = 0
        # Prompts already given a rollout seed position in ``_rollout_seed_step``.
        self._rollout_seed_step = None
        self._rollout_seed_next_index = 0
        val_batch_size = self.config.data.val_batch_size or len(self.val_dataset)
        self.val_dataloader = StatefulDataLoader(
            dataset=self.val_dataset,
            batch_size=val_batch_size,
            num_workers=self.config.data["dataloader_num_workers"],
            shuffle=self.config.data.get("validation_shuffle", True),
            drop_last=False,
            collate_fn=get_collate_fn(self.config.data),
            generator=determinism_generator(self.config),
        )

        self.steps_per_epoch = len(self.train_dataset) // self.config.data.train_batch_size
        total_training_steps = self.steps_per_epoch * self.config.trainer.total_epochs
        if self.config.trainer.total_training_steps is not None:
            total_training_steps = self.config.trainer.total_training_steps
        self.total_training_steps = total_training_steps
        logger.info(f"Total diffusion training steps: {self.total_training_steps}")

        try:
            OmegaConf.set_struct(self.config, True)
            with open_dict(self.config):
                if OmegaConf.select(self.config, "actor_rollout_ref.actor.optim"):
                    self.config.actor_rollout_ref.actor.optim.total_training_steps = (
                        total_training_steps * self.parameter_sync_step
                    )
        except (KeyError, TypeError, AttributeError, OmegaConf.errors.OmegaConfBaseException) as e:
            raise RuntimeError("Failed to propagate trainer.total_training_steps to actor optimizer config.") from e

    def _init_dump_executor(self):
        self._dump_executor = ThreadPoolExecutor(max_workers=1)
        self._dump_futures = []

    @staticmethod
    def _report_dump_failure(future, global_step: int) -> None:
        """Log a completed media-dump failure without interrupting training."""
        try:
            future.result()
        except Exception as error:
            logger.warning(
                "Ignoring background media dump failure at step %s: %s",
                global_step,
                error,
                exc_info=(type(error), error, error.__traceback__),
            )

    def _drain_dump_futures(self) -> None:
        still_pending = []
        for future, global_step in self._dump_futures:
            if future.done():
                self._report_dump_failure(future, global_step)
            else:
                still_pending.append((future, global_step))
        self._dump_futures = still_pending

    def _shutdown_dump_executor(self):
        self._dump_executor.shutdown(wait=True)
        for future, global_step in self._dump_futures:
            self._report_dump_failure(future, global_step)
        self._dump_futures.clear()

    def _shutdown_dataloaders(self):
        for attr in ("train_dataloader", "val_dataloader"):
            loader = getattr(self, attr, None)
            if loader is None:
                continue
            iterator = getattr(loader, "_iterator", None)
            if iterator is None:
                # name-mangled private iterator in some torch versions
                iterator = getattr(loader, "_DataLoader__iterator", None)
            shutdown = getattr(iterator, "_shutdown_workers", None)
            if callable(shutdown):
                try:
                    shutdown()
                except Exception as e:
                    logger.debug(f"Ignoring error shutting down {attr} workers: {e}")
            # Drop references so the implicit __del__ during teardown is a no-op
            try:
                loader._iterator = None
            except Exception:
                pass
        self.train_dataloader_it = None

    def _init_resource_pool_mgr(self):
        self.role_worker_mapping = {}
        self.mapping = {}
        role = Role.ActorRolloutRef if self.use_reference_policy and not self.ref_in_actor else Role.ActorRollout
        self.role_worker_mapping[role] = ray.remote(ActorRolloutRefWorker)
        self.mapping[role] = "global_pool"

        global_pool_id = "global_pool"
        resource_pool_spec = {global_pool_id: [self.config.trainer.n_gpus_per_node] * self.config.trainer.nnodes}

        if reward_role_required(self.config) and reward_pool_is_separate(self.config):
            reward_gpus = self.config.reward.reward_model.n_gpus_per_node
            reward_nnodes = self.config.reward.reward_model.nnodes
            reward_pool = [reward_gpus] * reward_nnodes
            resource_pool_spec["reward_pool"] = reward_pool
            self.mapping[Role.RewardModel] = "reward_pool"
        else:
            if reward_role_required(self.config):
                self.config.reward.reward_model.nnodes = self.config.trainer.nnodes
                self.config.reward.reward_model.n_gpus_per_node = self.config.trainer.n_gpus_per_node
            if reward_role_required(self.config):
                self.mapping[Role.RewardModel] = "global_pool"

        if self.use_teacher_policy and self.distillation_config.nnodes > 0:
            if self.distillation_config.n_gpus_per_node <= 0:
                raise ValueError("config.distillation.n_gpus_per_node must be greater than 0")
            self.role_worker_mapping[Role.TeacherModel] = ray.remote(ActorRolloutRefWorker)
            self.mapping[Role.TeacherModel] = "teacher_pool"
            resource_pool_spec["teacher_pool"] = [
                self.distillation_config.n_gpus_per_node
            ] * self.distillation_config.nnodes
        self.resource_pool_manager = ResourcePoolManager(resource_pool_spec=resource_pool_spec, mapping=self.mapping)

    def _init_colocated_workers(self):
        """Create the colocated actor/ref worker group (diffusion has no critic)."""
        actor_role = Role.ActorRolloutRef if Role.ActorRolloutRef in self.role_worker_mapping else Role.ActorRollout
        actor_rollout_resource_pool = self.resource_pool_manager.get_resource_pool(actor_role)
        actor_rollout_cls = RayClassWithInitArgs(
            cls=self.role_worker_mapping[actor_role],
            config=self.config.actor_rollout_ref,
            distillation_config=self.config.get("distillation"),
            role=str(actor_role),
        )
        self.resource_pool_to_cls[actor_rollout_resource_pool][str(actor_role)] = actor_rollout_cls

        # standalone teachers: one sub-pool and worker group per teacher
        if self.use_teacher_policy and Role.TeacherModel in self.role_worker_mapping:
            teacher_pool = self.resource_pool_manager.get_resource_pool(Role.TeacherModel)
            teacher_models = self.distillation_config.teacher_models
            split_pools = split_resource_pool(teacher_pool, split_size=[t.world_size for t in teacher_models.values()])
            for key, pool in zip(teacher_models, split_pools, strict=True):
                self.resource_pool_to_cls[pool] = {
                    self._teacher_wg_name(key): RayClassWithInitArgs(
                        self.role_worker_mapping[Role.TeacherModel],
                        config=self.config.actor_rollout_ref,
                        distillation_config=self.config.get("distillation"),
                        role=str(Role.TeacherModel),
                        teacher_key=key,
                    )
                }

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
                if self._perf_profiler_controller is not None:
                    self._perf_profiler_controller.configure_nsight_options(wg_kwargs)
        wg_kwargs["device_name"] = self.config.trainer.device
        pools = [(pool, class_dict) for pool, class_dict in self.resource_pool_to_cls.items() if class_dict]
        master_port_range = OmegaConf.select(self.config.trainer, "ray_master_port_range")
        port_ranges = worker_group_port_ranges(master_port_range, len(pools))
        for (resource_pool, class_dict), port_range in zip(pools, port_ranges, strict=True):
            if port_range is not None:
                wg_kwargs["master_port_range"] = port_range
            worker_dict_cls = create_colocated_worker_cls(class_dict=class_dict)
            wg_dict = RayWorkerGroup(resource_pool=resource_pool, ray_cls_with_init=worker_dict_cls, **wg_kwargs)
            spawn_wg = wg_dict.spawn(prefix_set=class_dict.keys())
            all_wg.update(spawn_wg)

        self.actor_rollout_wg = all_wg[str(actor_role)]
        self.actor_rollout_wg.init_model()
        if self.use_reference_policy and not self.ref_in_actor:
            self.ref_policy_wg = self.actor_rollout_wg
        if self.ref_in_actor:
            self.ref_policy_wg = self.actor_rollout_wg

        if self.use_teacher_policy:
            if Role.TeacherModel in self.role_worker_mapping:
                teacher_wg = {
                    key: all_wg[self._teacher_wg_name(key)] for key in self.distillation_config.teacher_models
                }
                for wg in teacher_wg.values():
                    wg.init_model()
            else:
                teacher_wg = {key: self.actor_rollout_wg for key in self.distillation_config.teacher_models}
            self.teacher_model_manager = DiffusionTeacherManager(
                self.distillation_config,
                self.config.actor_rollout_ref.model,
                teacher_wg,
                infer_micro_batch_size_per_gpu=resolve_teacher_infer_micro_batch_size(self.config.actor_rollout_ref),
            )

        return actor_rollout_resource_pool

    @staticmethod
    def _teacher_wg_name(key: str) -> str:
        return f"teacher_{key.replace('/', '_')}"

    def _init_online_rollout_stack(self, actor_rollout_resource_pool):
        """Initialize reward loop, LLM server, and checkpoint engine managers."""
        from verl_omni.reward_loop import OmniRewardLoopManager

        resource_pool = (
            self.resource_pool_manager.get_resource_pool(Role.RewardModel)
            if reward_role_required(self.config)
            else None
        )
        self.reward_loop_manager = OmniRewardLoopManager(
            config=self.config,
            rm_resource_pool=resource_pool,
            accelerator_resource_pool=actor_rollout_resource_pool,
        )

        self.llm_server_manager = LLMServerManager.create(
            config=self.config,
            worker_group=self.actor_rollout_wg,
            rollout_resource_pool=actor_rollout_resource_pool,
        )

        checkpoint_engine_config = omega_conf_to_dataclass(self.config.actor_rollout_ref.rollout.checkpoint_engine)
        self.checkpoint_manager = CheckpointEngineManager(
            config=checkpoint_engine_config,
            actor_wg=self.actor_rollout_wg,
            replicas=self.llm_server_manager.get_replicas(),
        )

    def get_llm_client(self):
        return self.llm_server_manager.get_client()

    def get_reward_handles(self):
        """Borrow the reward manager's per-sample worker handles, or None when disabled."""
        if getattr(self, "_is_distillation", False) and not reward_scoring_configured(self.config):
            return None
        return self.reward_loop_manager.reward_loop_worker_handles

    def _fetch_one_gen_batch(self):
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

    def _generation_batch_size(self) -> int:
        cached_batch_size = getattr(self, "_effective_generation_batch_size", None)
        if cached_batch_size is not None:
            return cached_batch_size

        sampler_config = self.config.trainer.v1.sampler
        exact_refill = sampler_config.get("drop_incomplete_groups", False) or self.trainer_mode != "sync"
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

    def _next_train_batch(self, num_prompts: int | None = None) -> tu.TensorDict:
        train_batch_size = self.config.data.train_batch_size
        if num_prompts is None:
            num_prompts = train_batch_size
        gen_batch_size = self._generation_batch_size()
        if num_prompts <= 0 or num_prompts % gen_batch_size != 0:
            raise ValueError(
                f"num_prompts ({num_prompts}) must be a positive multiple of gen_batch_size ({gen_batch_size})"
            )
        chunks = [self._fetch_one_gen_batch() for _ in range(num_prompts // gen_batch_size)]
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

    @staticmethod
    def _trajectory_uid(key: str) -> str:
        parts = key.rsplit("_", 2)
        return parts[0] if len(parts) == 3 else key

    def _sample_rollout_batch(self, *, partition_id: str, batch_size: int) -> tuple[KVBatchMeta, dict]:
        """Propagate fatal background reward errors even if replay cannot materialize a batch."""
        try:
            return self.replay_buffer.sample(
                global_steps=self.global_steps, partition_id=partition_id, batch_size=batch_size
            )
        finally:
            if named_streaming_enabled(self.config):
                self.agent_loop_manager.raise_if_reward_failed()

    def _sample_training_batch(self, batch_size: int) -> tuple[KVBatchMeta, dict]:
        """Use the upstream replay buffer and replace only selected failed groups."""
        sampler_config = self.config.trainer.v1.sampler
        if not sampler_config.get("drop_incomplete_groups", False):
            batch_meta, off_policy_metrics = self._sample_rollout_batch(
                partition_id="train",
                batch_size=batch_size,
            )
            # Restore the v0 prompt-major row order before any consumer reads
            # or writes these keys (TQ key order is storage-arbitrary).
            return canonicalize_diffusion_tq_meta(batch_meta), off_policy_metrics

        max_refill_rounds = sampler_config.get("max_incomplete_group_refill_rounds", 3)
        remaining_batch_size = batch_size
        refill_rounds = 0
        keys: list[str] = []
        tags: list[dict] = []
        sampling_metrics: dict = {}
        failure_metrics: Counter = Counter()

        while remaining_batch_size > 0:
            try:
                batch, current_metrics = self._sample_rollout_batch(
                    partition_id="train",
                    batch_size=remaining_batch_size,
                )
            except RuntimeError as e:
                if "Sync replay buffer selected terminal groups with no materializable trajectories" in str(
                    e
                ) and "sync_refill_failed_groups" in str(e):
                    batch = KVBatchMeta(partition_id="train", keys=[], tags=[])
                    current_metrics = {}
                else:
                    raise
            sampling_metrics.update(current_metrics)

            prompt_global_steps = self.replay_buffer.prompt_global_steps["train"]
            sampleable_uids = sorted(
                self.replay_buffer.finished_keys["train"] | self.replay_buffer.failure_keys["train"],
                key=lambda uid: prompt_global_steps.get(uid, 0),
            )
            selected_uids = set(sampleable_uids[:remaining_batch_size])
            failed_uids = selected_uids & self.replay_buffer.failure_keys["train"]
            if not failed_uids:
                keys.extend(batch.keys)
                tags.extend(batch.tags)
                break

            if refill_rounds >= max_refill_rounds:
                raise RuntimeError(
                    f"Exceeded max_incomplete_group_refill_rounds={max_refill_rounds} "
                    "while replacing failed rollout groups"
                )

            num_failed = len(failed_uids)
            for key, tag in zip(batch.keys, batch.tags, strict=False):
                if self._trajectory_uid(key) not in failed_uids:
                    keys.append(key)
                    tags.append(tag)

            failed_trajectory_keys = [
                key for key in self.replay_buffer.partitions["train"] if self._trajectory_uid(key) in failed_uids
            ]
            tq.kv_clear(partition_id="train", keys=[*failed_uids, *failed_trajectory_keys])

            refilled = self._add_prompts_to_generate(num_failed)
            if refilled != num_failed:
                raise RuntimeError(f"refill submitted {refilled} prompts, expected {num_failed}")

            refill_rounds += 1
            remaining_batch_size = num_failed
            failure_metrics["training/rollout_failure/evicted_groups"] += num_failed
            failure_metrics["training/rollout_failure/evicted_trajectories"] += len(failed_trajectory_keys)
            failure_metrics["training/rollout_failure/refilled_prompts"] += refilled
            failure_metrics["training/rollout_failure/refill_rounds"] += 1
            logger.warning(
                "Evicted %d incomplete rollout groups and submitted exact replacements (round %d/%d)",
                num_failed,
                refill_rounds,
                max_refill_rounds,
            )

        return canonicalize_diffusion_tq_meta(KVBatchMeta(partition_id="train", keys=keys, tags=tags)), {
            **sampling_metrics,
            **failure_metrics,
        }

    def _submit_batch_to_rollout(self, batch) -> int:
        tags = [{"is_prompt": True, "status": "pending", "global_steps": self.global_steps} for _ in range(len(batch))]
        if self.trainer_mode != "sync":
            from tensordict.tensorclass import NonTensorData

            tq.kv_batch_put(
                keys=list(batch["uid"]),
                partition_id="train",
                tags=tags,
                fields=batch.select(*[k for k in batch.keys() if not isinstance(batch.get(k), NonTensorData)]),
            )
        else:
            tq.kv_batch_put(keys=list(batch["uid"]), partition_id="train", tags=tags)
        self.agent_loop_manager.generate_sequences(batch)
        return len(batch)

    def _add_prompts_to_generate(self, num_prompts: int) -> int:
        batch = self._next_train_batch(num_prompts)
        return self._submit_batch_to_rollout(batch)

    @SkipManager.annotate_tq(role="rollout_tq", phase="submit")
    def _add_batch_to_generate(self):
        batch = self._next_train_batch()
        self._submit_batch_to_rollout(batch)

    def _compute_validation_reward(self, data: DataProto) -> DataProto:
        shared_gpu = not reward_pool_is_separate(self.config)
        if shared_gpu:
            self.checkpoint_manager.sleep_replicas()
        reward = self._compute_reward_colocate(data)
        if shared_gpu:
            self.checkpoint_manager.update_weights(self.global_steps)
        return reward

    @annotate_stage("reward")
    def _compute_reward_colocate(self, data: DataProto, *, on_release=None) -> DataProto:
        """Compute reward score with a colocated reward model on a DataProto batch."""
        assert self.reward_loop_manager is not None, "RewardLoopManager is None"
        if on_release is not None:
            return self.reward_loop_manager.compute_rm_score(data, on_release=on_release)
        return self.reward_loop_manager.compute_rm_score(data)

    @cached_property
    def _actor_dp_size(self) -> int:
        """Actor DP size, queried once: the dispatch mapping is fixed for the worker group's lifetime."""
        dispatch = self.actor_rollout_wg._query_dispatch_info("actor")
        return max(info.dp_rank for info in dispatch) + 1

    def _balance_batch(self, data: DataProto, metrics: dict, *, samples_per_prompt: int | None = None) -> DataProto:
        dp_size = self._actor_dp_size
        group_size = self.config.actor_rollout_ref.rollout.n if samples_per_prompt is None else samples_per_prompt
        actor_global_mini_batch_size = self.config.actor_rollout_ref.actor.ppo_mini_batch_size
        actor_global_mini_batch_size *= group_size
        if self.trainer_mode == "separate_async":
            if len(data) != actor_global_mini_batch_size:
                raise ValueError(
                    "separate_async local batch must contain exactly "
                    f"ppo_mini_batch_size * rollout.n = {actor_global_mini_batch_size} trajectories, "
                    f"but received {len(data)}; refusing to pad copied trajectories"
                )
            if len(data) % dp_size != 0:
                raise ValueError(
                    f"separate_async local batch size {len(data)} must be divisible by actor DP size {dp_size}"
                )
            return data

        batch_multiple = math.lcm(dp_size, actor_global_mini_batch_size)
        if len(data) % batch_multiple != 0:
            # pad_dataproto_to_divisor pads by duplicating real rows, uid included,
            # which would skew rollout correction and group advantage statistics and
            # carry real advantages into the unmasked FlowGRPO loss mean. Mark the
            # duplicated tail so rollout correction, _compute_advantage, and
            # _compute_ar_advantage leave it out of batch statistics and zero its outputs.
            data, pad_size = pad_dataproto_to_divisor(data, size_divisor=batch_multiple)
            is_pad = np.zeros(len(data), dtype=bool)
            is_pad[-pad_size:] = True
            data.non_tensor_batch["_balance_is_pad"] = is_pad
        return data

    def _proximal_anchor_rows(self, data: DataProto) -> np.ndarray | None:
        """Return a ``(B,)`` mask of the rows whose own training forward supplies the proximal anchor.

        These are the rows of each rank's first mini-batch, which run before any optimizer step. Dispatch gives
        every actor DP rank a contiguous chunk, and an unshuffled epoch walks that chunk in order.
        """
        if not self.reuse_proximal_anchor or "_balance_is_pad" in data.non_tensor_batch:
            return None
        actor = self.config.actor_rollout_ref.actor
        rollout = self.config.actor_rollout_ref.rollout
        rows_per_rank = len(data) // self._actor_dp_size
        reused_per_rank = actor.ppo_mini_batch_size * rollout.n // self._actor_dp_size
        infer_micro_batch_size = rollout.log_prob_micro_batch_size_per_gpu or actor.ppo_micro_batch_size_per_gpu
        if (rows_per_rank - reused_per_rank) % infer_micro_batch_size != 0:
            return None
        return np.arange(len(data)) % rows_per_rank < reused_per_rank

    @annotate_stage("old_log_prob")
    def _compute_old_log_prob(self, data: DataProto) -> DataProto:
        """Recompute old log-probs over diffusion latents with the actor engine."""
        batch_td = _to_diffusion_worker_tensordict(data)
        batch_td = embeds_padding_2_no_padding(batch_td)
        tu.assign_non_tensor(
            batch_td,
            compute_loss=False,
            height=self.config.actor_rollout_ref.model.pipeline.height,
            width=self.config.actor_rollout_ref.model.pipeline.width,
            vae_scale_factor=self.config.actor_rollout_ref.model.get("vae_scale_factor", 8),
        )
        output = self.actor_rollout_wg.infer_actor_batch(batch_td)
        log_probs = tu.get(output, "log_probs")
        if log_probs is None:
            raise RuntimeError(
                "Actor infer_actor_batch returned log_probs=None. Direct-preference "
                "algorithms (DPO / DiffusionNFT) must set algorithm.trainer_type="
                "direct_preference so the trainer skips old-log-prob recomputation."
            )
        old_log_prob_dict = {"old_log_probs": log_probs.float()}
        prev_sample_mean = tu.get(output, "prev_sample_mean")
        if prev_sample_mean is not None:
            old_log_prob_dict["old_prev_sample_mean"] = prev_sample_mean.float()
        old_log_prob = DataProto.from_tensordict(tu.get_tensordict(old_log_prob_dict))
        if (mfu := tu.get(output, "metrics").pop("mfu", None)) is not None:
            old_log_prob.meta_info["metrics"] = {"perf/mfu/actor_infer": mfu}
        return old_log_prob

    @annotate_stage("ref_log_prob")
    def _compute_ref_log_prob(self, data: DataProto) -> DataProto:
        """Compute reference log-probs over diffusion latents."""
        batch_td = _to_diffusion_worker_tensordict(data)
        batch_td = embeds_padding_2_no_padding(batch_td)
        metadata = {
            "compute_loss": False,
            "height": self.config.actor_rollout_ref.model.pipeline.height,
            "width": self.config.actor_rollout_ref.model.pipeline.width,
            "vae_scale_factor": self.config.actor_rollout_ref.model.get("vae_scale_factor", 8),
        }
        if self.ref_in_actor:
            metadata["no_lora_adapter"] = True
        tu.assign_non_tensor(batch_td, **metadata)
        if self.ref_in_actor:
            output = self.actor_rollout_wg.infer_actor_batch(batch_td)
        else:
            output = self.ref_policy_wg.infer_ref_batch(batch_td)
        log_probs = tu.get(output, "log_probs")
        prev_sample_mean = tu.get(output, "prev_sample_mean")
        ref_dict = {"ref_log_prob": log_probs.float()}
        if prev_sample_mean is not None:
            ref_dict["ref_prev_sample_mean"] = prev_sample_mean.float()
        return DataProto.from_tensordict(tu.get_tensordict(ref_dict))

    def _apply_rollout_correction(
        self,
        data: DataProto,
        *,
        metrics: dict,
        timing_raw: dict,
        rollout_corr_config,
        bypass_mode: bool,
    ) -> DataProto:
        """Compute driver-side rollout-correction diagnostics and weights without duplicated pad rows."""
        if bypass_mode:
            return data

        is_pad = data.non_tensor_batch.get("_balance_is_pad", None)
        reused = data.batch.get("reuse_proximal_anchor", None) if data.batch is not None else None
        excluded = is_pad if reused is None else reused[:, 0].numpy()
        rc_data = data
        if excluded is not None and data.batch is not None:
            rc_keys = [key for key in ("old_log_probs", "rollout_log_probs", "all_timesteps") if key in data.batch]
            if rc_keys:
                rc_data = data.select(batch_keys=rc_keys, non_tensor_batch_keys=[]).select_idxs(~excluded)

        metrics.update(
            compute_rollout_corr_metrics_from_batch(
                rc_data,
                bypass_mode=False,
            )
        )

        if rollout_correction_enabled(rollout_corr_config):
            with marked_timer("rollout_corr", timing_raw, color="cyan"):
                rc_data, rollout_corr_metrics = apply_rollout_correction_to_diffusion_batch(
                    rc_data, rollout_corr_config
                )
                metrics.update(rollout_corr_metrics)
            if is_pad is None:
                return rc_data
            if "rollout_is_weights" in rc_data.batch:
                real_weights = rc_data.batch["rollout_is_weights"]
                weights = real_weights.new_zeros((len(data), *real_weights.shape[1:]))
                weights[torch.from_numpy(~is_pad).to(weights.device)] = real_weights
                data.batch["rollout_is_weights"] = weights

        return data

    @annotate_stage("advantage")
    def _compute_advantage(self, data: DataProto) -> DataProto:
        """Compute diffusion (Flow-GRPO) advantages on the driver.

        Rows padded by ``_balance_batch`` are left out of the advantage statistics and get zero advantages.
        """
        reward_tensor, reward_extra_infos_dict = extract_reward(data)
        data.batch["sample_level_scores"] = reward_tensor
        if reward_extra_infos_dict:
            data.non_tensor_batch.update({k: np.array(v) for k, v in reward_extra_infos_dict.items()})

        num_timesteps = data.batch["all_timesteps"].shape[1]
        data.batch["sample_level_rewards"] = data.batch["sample_level_scores"].expand(-1, num_timesteps)

        is_pad = data.non_tensor_batch.pop("_balance_is_pad", None)
        advantage_data = data
        if is_pad is not None:
            batch_keys = [key for key in ("sample_level_rewards", "reward_baselines") if key in data.batch]
            advantage_data = data.select(batch_keys=batch_keys, non_tensor_batch_keys=["uid"])
            advantage_data = advantage_data.select_idxs(~is_pad)
        norm_adv_by_std_in_grpo = self.config.algorithm.get("norm_adv_by_std_in_grpo", True)
        advantage_data = compute_advantage(
            advantage_data,
            adv_estimator=self.config.algorithm.adv_estimator,
            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
            global_std=self.config.algorithm.global_std,
            config=self.config.algorithm,
        )
        if is_pad is None:
            return advantage_data

        is_real = torch.from_numpy(~is_pad)
        # KL terms do not consume advantages, so keep row validity through shuffling and micro-batching.
        data.batch["valid_trajectory"] = is_real.to(advantage_data.batch["advantages"].device)
        for key in ("advantages", "returns"):
            real_values = advantage_data.batch[key]
            values = real_values.new_zeros((len(data), *real_values.shape[1:]))
            values[is_real.to(values.device)] = real_values
            data.batch[key] = values
        return data

    @annotate_stage("actor_update")
    def _update_actor(self, data: DataProto) -> DataProto:
        """Update the diffusion actor network."""
        rollout_config = self.config.actor_rollout_ref.rollout
        data.meta_info["multi_turn"] = rollout_config.multi_turn.enable
        batch_td = _to_diffusion_worker_tensordict(data)
        batch_td = embeds_padding_2_no_padding(batch_td)
        ppo_mini_batch_size = self.config.actor_rollout_ref.actor.ppo_mini_batch_size
        paired = bool(self.config.algorithm.get("paired_preference", False)) and getattr(
            self, "_is_direct_preference", False
        )
        if paired:
            ppo_mini_batch_size = ppo_mini_batch_size * 2
        else:
            ppo_mini_batch_size = ppo_mini_batch_size * self.config.actor_rollout_ref.rollout.n
        ppo_epochs = self.config.actor_rollout_ref.actor.ppo_epochs
        seed = self.config.actor_rollout_ref.actor.data_loader_seed
        shuffle = self.config.actor_rollout_ref.actor.shuffle
        loss_mode = OmegaConf.select(self.config, "actor_rollout_ref.actor.diffusion_loss.loss_mode")
        keep_groups = paired or (loss_mode is not None and get_diffusion_loss_fn(loss_mode).requires_whole_groups)
        if keep_groups and shuffle:
            logger.warning(
                "Shuffle is not supported for direct preference during actor update."
                "This is to prevent chosen/rejected pairs and rollout groups from being split across "
                "different micro batches."
                "Setting shuffle to False."
            )
            shuffle = False
        tu.assign_non_tensor(
            batch_td,
            global_batch_size=ppo_mini_batch_size,
            mini_batch_size=ppo_mini_batch_size,
            epochs=ppo_epochs,
            seed=seed,
            dataloader_kwargs={"shuffle": shuffle},
            height=self.config.actor_rollout_ref.model.pipeline.height,
            width=self.config.actor_rollout_ref.model.pipeline.width,
            vae_scale_factor=self.config.actor_rollout_ref.model.get("vae_scale_factor", 8),
        )
        anchored_by_update = "reuse_proximal_anchor" in data.batch and "old_log_probs" not in data.batch
        if anchored_by_update:
            tu.assign_non_tensor(batch_td, return_model_output=True)
        output = self.actor_rollout_wg.update_actor(batch_td)
        actor_output = rename_dict(tu.get(output, "metrics"), "actor/")
        if (actor_mfu := actor_output.pop("actor/mfu", None)) is not None:
            actor_output["perf/mfu/actor"] = actor_mfu
        if anchored_by_update:
            data.batch["old_log_probs"] = output["log_probs"].float()
            actor_output.update(compute_rollout_corr_metrics_from_batch(data, bypass_mode=False))
        return DataProto.from_single_dict(data={}, meta_info={"metrics": actor_output})

    def _composite_prompt_uids(self, batch_meta: KVBatchMeta) -> list[str]:
        """Prompt uids in canonical diffusion-row order, each prompt once."""
        ordered = []
        seen = set()
        for index in sort_diffusion_tq_meta_keys(batch_meta):
            uid = self._trajectory_uid(batch_meta.keys[index])
            if uid not in seen:
                seen.add(uid)
                ordered.append(uid)
        return ordered

    def _drop_incomplete_composite_groups(self, batch_meta: KVBatchMeta, *, m: int, n: int) -> KVBatchMeta:
        """Drop prompts that lack ``m * n`` diffusion rows and clear their TQ leftovers.

        Failed composite writes can leave a partial diffusion set tagged ``failure``.
        Training relies on ``drop_incomplete_groups`` to refill those prompts; validation
        still samples failure groups, so drop them here before the hard group-count check.
        """
        expected = m * n
        counts = Counter(self._trajectory_uid(key) for key in batch_meta.keys)
        keep_keys: list[str] = []
        keep_tags: list[dict] = []
        drop_keys: list[str] = []
        drop_uids: set[str] = set()
        for key, tag in zip(batch_meta.keys, batch_meta.tags, strict=True):
            uid = self._trajectory_uid(key)
            if counts[uid] == expected:
                keep_keys.append(key)
                keep_tags.append(tag)
            else:
                drop_keys.append(key)
                drop_uids.add(uid)
        if not drop_uids:
            return batch_meta

        logger.warning(
            "Dropping %d incomplete composite diffusion rows across %d prompts (expected %d rows per prompt); uids=%s",
            len(drop_keys),
            len(drop_uids),
            expected,
            sorted(drop_uids),
        )
        clear_keys = list(dict.fromkeys([*drop_keys, *sorted(drop_uids)]))
        tq.kv_clear(keys=clear_keys, partition_id=batch_meta.partition_id)
        ar_keys = composite_ar_row_keys(sorted(drop_uids), m)
        if ar_keys:
            tq.kv_clear(keys=ar_keys, partition_id=composite_ar_partition(batch_meta.partition_id))
        return KVBatchMeta(partition_id=batch_meta.partition_id, keys=keep_keys, tags=keep_tags)

    def _require_composite_group_counts(self, batch_meta: KVBatchMeta, *, m: int, n: int) -> list[str]:
        """Require every sampled prompt to carry ``m * n`` diffusion rows."""
        uids = self._composite_prompt_uids(batch_meta)
        counts = Counter(self._trajectory_uid(key) for key in batch_meta.keys)
        expected = m * n
        incomplete = {uid: counts[uid] for uid in uids if counts[uid] != expected}
        if incomplete:
            raise ValueError(
                "Composite rollout group must contain "
                f"rollout.m * rollout.n = {expected} diffusion rows per prompt; got {incomplete}."
            )
        return uids

    def _read_composite_ar_batch(self, batch_meta: KVBatchMeta, *, m: int, n: int) -> DataProto:
        """Load the AR traces that belong to the sampled diffusion rows."""
        uids = self._require_composite_group_counts(batch_meta, m=m, n=n)
        keys = composite_ar_row_keys(uids, m)
        ar_meta = KVBatchMeta(
            partition_id=composite_ar_partition(batch_meta.partition_id),
            keys=keys,
            tags=[{}] * len(keys),
        )
        ar_batch = diffusion_tq_batch_to_dataproto(
            ar_meta,
            pad_token_id=self.tokenizer.pad_token_id or 0,
            preserve_key_order=True,
        )
        if len(ar_batch) != len(keys):
            raise ValueError(f"Composite AR partition returned {len(ar_batch)} rows for {len(keys)} trace keys.")
        self._unpack_ar_reward_extra_info(ar_batch)
        return ar_batch

    @staticmethod
    def _unpack_ar_reward_extra_info(ar_batch: DataProto) -> None:
        """Promote packed AR ``reward_extra_info`` dicts into ``extract_reward`` columns."""
        packed = ar_batch.non_tensor_batch.pop("reward_extra_info", None)
        if packed is None:
            return
        infos = [info if isinstance(info, dict) else {} for info in packed]
        reward_extra_keys = list(dict.fromkeys(key for info in infos for key in info))
        if not reward_extra_keys:
            return
        for key in reward_extra_keys:
            ar_batch.non_tensor_batch[key] = np.array([info.get(key) for info in infos])
        ar_batch.meta_info["reward_extra_keys"] = reward_extra_keys

    def _clear_composite_ar_rows_for_step(self, batch_meta: KVBatchMeta) -> None:
        if self._is_composite:
            self._clear_composite_ar_rows(batch_meta, m=int(self.config.actor_rollout_ref.rollout.m))

    def _clear_composite_ar_rows(self, batch_meta: KVBatchMeta, *, m: int) -> None:
        uids = self._composite_prompt_uids(batch_meta)
        keys = composite_ar_row_keys(uids, m)
        if not keys:
            return
        tq.kv_clear(keys=keys, partition_id=composite_ar_partition(batch_meta.partition_id))

    def _extract_ar_reward_tensor(self, batch_reward: DataProto, ar_batch: DataProto, avg_size: int) -> None:
        """Average the ``n`` diffusion scores of each trace into the AR reward."""
        if "rm_scores" in ar_batch.batch.keys():
            return
        detach_from_diffusion = "reward/ar" in batch_reward.non_tensor_batch
        reward_key = "reward/ar" if detach_from_diffusion else "reward/combined"
        if reward_key not in batch_reward.non_tensor_batch:
            raise AssertionError("AR reward needs reward/ar, or reward/combined when no separate AR term is configured")

        reward_scores = batch_reward.non_tensor_batch[reward_key]
        if detach_from_diffusion:
            batch_reward.non_tensor_batch.pop(reward_key)

        num_rewards = ar_batch.batch["responses"].shape[0]
        if reward_scores.ndim != 1 or num_rewards * avg_size != reward_scores.shape[0]:
            raise AssertionError(
                f"reward_scores shape: {reward_scores.shape}, num_rewards: {num_rewards}, avg_size: {avg_size}"
            )
        reward_mean = reward_scores.reshape(num_rewards, avg_size, 1).mean(axis=1)
        ar_batch.batch["rm_scores"] = torch.from_numpy(np.asarray(reward_mean)).float()
        ar_batch.non_tensor_batch[reward_key] = reward_mean

        reward_extra_keys = list(batch_reward.meta_info.get("reward_extra_keys") or [])
        if detach_from_diffusion and reward_key in reward_extra_keys:
            reward_extra_keys.remove(reward_key)
            batch_reward.meta_info["reward_extra_keys"] = reward_extra_keys
        ar_reward_extra_keys = [reward_key]
        sub_prefix = f"{reward_key}/" if detach_from_diffusion else "reward/"
        for key in list(reward_extra_keys):
            if not key.startswith(sub_prefix):
                continue
            sub_scores = batch_reward.non_tensor_batch[key]
            if detach_from_diffusion:
                batch_reward.non_tensor_batch.pop(key)
                reward_extra_keys.remove(key)
                batch_reward.meta_info["reward_extra_keys"] = reward_extra_keys
            is_number = sub_scores.size > 0 and isinstance(sub_scores.flat[0], np.number)
            if is_number:
                if sub_scores.ndim == 1:
                    sub_scores = sub_scores.reshape(-1, 1)
                sub_reward = sub_scores.reshape(num_rewards, avg_size, sub_scores.shape[1]).mean(axis=1)
            else:
                sub_reward = sub_scores[::avg_size]
            ar_batch.non_tensor_batch[key] = sub_reward
            ar_reward_extra_keys.append(key)
        ar_batch.meta_info["reward_extra_keys"] = ar_reward_extra_keys

    def _compute_ar_advantage(self, ar_batch: DataProto) -> DataProto:
        """GRPO over the ``m`` traces of each prompt, then repeat the scalar across tokens.

        Rows padded by ``_balance_batch`` are left out of the advantage statistics and get
        zero advantages. Their ``response_mask`` is cleared so token-mean loss does not
        count copied tokens in ``batch_num_tokens``.
        """
        ar_reward_tensor, ar_reward_extra_infos_dict = extract_reward(ar_batch)
        ar_scores = ar_reward_tensor
        # Outcome reward is one scalar per AR row. Collapse accidental trailing
        # singleton dims (e.g. TQ per-row ``[[score]]`` stacked to ``[B, 1, 1]``).
        while ar_scores.ndim > 2 and ar_scores.shape[-1] == 1:
            ar_scores = ar_scores.squeeze(-1)
        if ar_scores.ndim == 1:
            ar_scores = ar_scores.unsqueeze(-1)
        if ar_scores.ndim != 2 or ar_scores.shape[-1] != 1:
            raise ValueError(f"AR outcome rewards must have shape [B, 1], got {tuple(ar_scores.shape)}")
        ar_batch.batch["sample_level_scores"] = ar_scores
        ar_batch.batch["sample_level_rewards"] = ar_scores
        if ar_reward_extra_infos_dict:
            ar_batch.non_tensor_batch.update(
                {key: np.array(value) for key, value in ar_reward_extra_infos_dict.items()}
            )

        is_pad = ar_batch.non_tensor_batch.pop("_balance_is_pad", None)
        advantage_data = ar_batch
        if is_pad is not None:
            batch_keys = [key for key in ("sample_level_rewards", "reward_baselines") if key in ar_batch.batch]
            advantage_data = ar_batch.select(batch_keys=batch_keys, non_tensor_batch_keys=["uid"])
            advantage_data = advantage_data.select_idxs(~is_pad)

        norm_adv_by_std_in_grpo = self.config.algorithm.get("norm_adv_by_std_in_grpo", True)
        advantage_data = compute_advantage(
            advantage_data,
            adv_estimator=self.config.algorithm.adv_estimator,
            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
            global_std=self.config.algorithm.global_std,
            config=self.config.algorithm,
        )
        response_length = ar_batch.batch["old_log_probs"].shape[1]
        if is_pad is None:
            ar_batch = advantage_data
            ar_batch.batch["advantages"] = ar_batch.batch["advantages"].expand(-1, response_length).contiguous()
            ar_batch.batch["returns"] = ar_batch.batch["returns"].expand(-1, response_length).contiguous()
            return ar_batch

        is_real = torch.from_numpy(~is_pad)
        for key in ("advantages", "returns"):
            real_values = advantage_data.batch[key]
            values = real_values.new_zeros((len(ar_batch), *real_values.shape[1:]))
            values[is_real.to(values.device)] = real_values
            ar_batch.batch[key] = values.expand(-1, response_length).contiguous()
        response_mask = ar_batch.batch["response_mask"]
        ar_batch.batch["response_mask"] = response_mask.masked_fill(
            torch.from_numpy(is_pad).to(response_mask.device).unsqueeze(-1), 0
        )
        return ar_batch

    def _attach_diffusion_sample_rewards(self, data: DataProto) -> DataProto:
        """Record diffusion rewards for metrics without a DiT advantage."""
        reward_tensor, reward_extra_infos_dict = extract_reward(data)
        data.batch["sample_level_scores"] = reward_tensor
        if reward_extra_infos_dict:
            data.non_tensor_batch.update({key: np.array(value) for key, value in reward_extra_infos_dict.items()})
        if "all_timesteps" in data.batch:
            num_timesteps = data.batch["all_timesteps"].shape[1]
            scores = reward_tensor if reward_tensor.ndim > 1 else reward_tensor.unsqueeze(-1)
            data.batch["sample_level_rewards"] = scores.expand(-1, num_timesteps)
        else:
            scores = reward_tensor if reward_tensor.ndim > 1 else reward_tensor.unsqueeze(-1)
            data.batch["sample_level_rewards"] = scores
        return data

    @annotate_stage("old_log_prob")
    def _compute_ar_old_log_prob(self, batch: DataProto) -> DataProto:
        """Recompute AR token log-probs. This infer call advances the composite stage."""
        from verl.workers.utils.padding import left_right_2_no_padding, no_padding_2_padding

        batch_td = batch.to_tensordict()
        batch_td = left_right_2_no_padding(batch_td)
        tu.assign_non_tensor(
            batch_td,
            calculate_entropy=True,
            compute_loss=False,
            temperature=self.config.actor_rollout_ref.rollout.ar.temperature,
        )
        output = self.actor_rollout_wg.infer_actor_batch(batch_td)
        entropy = no_padding_2_padding(tu.get(output, "entropy"), batch_td)
        log_probs = no_padding_2_padding(tu.get(output, "log_probs"), batch_td)
        result = DataProto.from_tensordict(
            tu.get_tensordict({"old_log_probs": log_probs.float(), "entropys": entropy.float()})
        )
        metrics = tu.get(output, "metrics") or {}
        if (mfu := metrics.get("mfu")) is not None:
            result.meta_info["metrics"] = {"perf/ar/mfu/actor_infer": mfu}
        return result

    @annotate_stage("actor_update")
    def _update_ar_actor(self, batch: DataProto) -> DataProto:
        """Update the AR policy. Mini-batches cover ``ppo_mini_batch_size * rollout.m`` traces."""
        from verl.workers.utils.padding import left_right_2_no_padding

        rollout_config = self.config.actor_rollout_ref.rollout
        batch.meta_info["multi_turn"] = rollout_config.multi_turn.enable
        batch.meta_info["temperature"] = rollout_config.ar.temperature
        batch_td = left_right_2_no_padding(batch.to_tensordict())
        ar_actor = self.config.actor_rollout_ref.actor.ar
        calculate_entropy = ar_actor.calculate_entropy or (ar_actor.entropy_coeff != 0.0)
        ppo_mini_batch_size = self.config.actor_rollout_ref.actor.ppo_mini_batch_size * rollout_config.m
        tu.assign_non_tensor(
            batch_td,
            calculate_entropy=calculate_entropy,
            global_batch_size=ppo_mini_batch_size,
            mini_batch_size=ppo_mini_batch_size,
            epochs=self.config.actor_rollout_ref.actor.ppo_epochs,
            seed=self.config.actor_rollout_ref.actor.data_loader_seed,
            dataloader_kwargs={"shuffle": self.config.actor_rollout_ref.actor.shuffle},
            compute_loss=True,
        )
        actor_output = tu.get(self.actor_rollout_wg.update_actor(batch_td), "metrics")
        actor_output = rename_dict(actor_output, "actor/ar/")
        if (actor_mfu := actor_output.pop("actor/ar/mfu", None)) is not None:
            actor_output["perf/ar/mfu/actor"] = actor_mfu
        return DataProto.from_single_dict(data={}, meta_info={"metrics": actor_output})

    def _train_composite_batch(
        self,
        metrics: dict,
        timing_raw: dict,
        batch_meta: KVBatchMeta,
        data: DataProto,
    ) -> KVBatchMeta:
        """Update AR, then DiT, on one sampled prompt group.

        ``freeze_diffusion`` still rolls out diffusion samples for the AR reward
        and skips the DiT infer and the DiT update. The engine stays on AR.
        """
        rollout = self.config.actor_rollout_ref.rollout
        rollout_m = int(rollout.m)
        rollout_n = int(rollout.n)
        ar_batch = self._read_composite_ar_batch(batch_meta, m=rollout_m, n=rollout_n)
        if "rm_scores" not in ar_batch.batch:
            self._extract_ar_reward_tensor(data, ar_batch, avg_size=rollout_n)

        data = self._balance_batch(data, metrics=metrics)
        ar_batch = self._balance_batch(ar_batch, metrics=metrics, samples_per_prompt=rollout_m)

        with marked_timer("old_log_prob", timing_raw, color="blue"):
            ar_old_log_prob = self._compute_ar_old_log_prob(ar_batch)
            metrics.update(ar_old_log_prob.meta_info.pop("metrics", {}))
            ar_batch = ar_batch.union(ar_old_log_prob)
            if not self.freeze_diffusion and not self.skip_old_log_prob:
                old_log_prob = self._compute_old_log_prob(data)
                metrics.update(old_log_prob.meta_info.pop("metrics", {}))
                data = data.union(old_log_prob)
        if "old_log_probs" not in ar_batch.batch:
            raise AssertionError(f'"old_log_probs" not in {ar_batch.batch.keys()=}')
        if not self.freeze_diffusion and not self.skip_old_log_prob and "old_log_probs" not in data.batch:
            raise AssertionError(f'"old_log_probs" not in {data.batch.keys()=}')

        if not self.freeze_diffusion:
            rollout_corr_config = self.config.algorithm.get("rollout_correction", None)
            data = self._apply_rollout_correction(
                data,
                metrics=metrics,
                timing_raw=timing_raw,
                rollout_corr_config=rollout_corr_config,
                bypass_mode=False,
            )

        with marked_timer("adv", timing_raw, color="brown"):
            if self.freeze_diffusion:
                data = self._attach_diffusion_sample_rewards(data)
            else:
                data = self._compute_advantage(data)
            ar_batch = self._compute_ar_advantage(ar_batch)

        with marked_timer("update_actor", timing_raw, color="red"):
            ar_actor_output = self._update_ar_actor(ar_batch)
            if self.freeze_diffusion:
                actor_output = DataProto.from_single_dict(data={}, meta_info={"metrics": {}})
            else:
                actor_output = self._update_actor(data)
            metrics.update(reduce_metrics(actor_output.meta_info["metrics"]))
            metrics.update(reduce_metrics(ar_actor_output.meta_info["metrics"]))

        n_keys = len(batch_meta.keys)
        self._record_step_sidecar(batch_meta, data[:n_keys] if len(data) > n_keys else data, "policy_gradient")
        return batch_meta

    def _validate(self) -> dict:
        """Validation via TransferQueue: dispatch, sample, convert, reward, dump media."""
        sample_inputs: list[str] = []
        sample_outputs: list[torch.Tensor] = []
        sample_audios: list = []
        sample_audio_sample_rates: list = []
        sample_media_kinds: list = []
        sample_previews: list = []
        sample_gts: list = []
        sample_scores: list[float] = []
        sample_turns: list = []
        sample_uids: list = []
        data_sources: list = []
        reward_extra_infos_dict: dict[str, list] = defaultdict(list)
        ar_sample_inputs: list[str] = []
        ar_sample_outputs: list = []
        ar_sample_gts: list = []
        ar_sample_scores: list[float] = []
        ar_sample_turns: list = []
        ar_sample_uids: list = []
        ar_data_sources: list = []
        ar_reward_extra_infos_dict: dict[str, list] = defaultdict(list)

        for batch_dict in self.val_dataloader:
            batch_dict["uid"] = np.array(
                [str(uuid.uuid4()) for _ in range(len(batch_dict["raw_prompt"]))], dtype=object
            )
            batch_dict["index"] = np.arange(len(batch_dict["raw_prompt"]))
            batch_dict["gen_batch_seq"] = np.full(len(batch_dict["raw_prompt"]), self._gen_batch_seq)
            self._gen_batch_seq += 1
            batch = tu.get_tensordict(batch_dict)
            tu.assign_non_tensor_data(batch, "global_steps", self.global_steps)
            tu.assign_non_tensor_data(batch, "validate", True)
            tags = [
                {"is_prompt": True, "status": "pending", "global_steps": self.global_steps} for _ in range(len(batch))
            ]
            tq.kv_batch_put(keys=list(batch["uid"]), partition_id="val", tags=tags)
            self.agent_loop_manager.generate_sequences(batch)

            batch_meta, _ = self._sample_rollout_batch(partition_id="val", batch_size=len(batch))
            batch_meta = canonicalize_diffusion_tq_meta(batch_meta)
            if self._is_composite:
                # Validation samples failure groups; drop incomplete leftovers before
                # converting so `_collect_composite_validation_ar` never hits a partial m*n.
                val_rollout = self.config.actor_rollout_ref.rollout.val_kwargs
                batch_meta = self._drop_incomplete_composite_groups(
                    batch_meta, m=int(val_rollout.m), n=int(val_rollout.n)
                )
            # Full payload on purpose: the colocated reward model receives this
            # DataProto and may read any pipeline-emitted row field.
            data = diffusion_tq_batch_to_dataproto(batch_meta, pad_token_id=self.tokenizer.pad_token_id or 0)

            # Skip empty validation batches (e.g. all trajectories were dropped
            # by the off-policy sampler) instead of crashing on downstream
            # tensor indexing with batch_size=0.
            if len(data) == 0:
                logger.warning(
                    "Validation produced no trajectories for this batch (step=%d); skipping.",
                    self.global_steps,
                )
                tq.kv_clear(keys=batch_meta.keys, partition_id=batch_meta.partition_id)
                continue

            # Stage-skip decorators bypass marked calls: validation must never poison training caches.
            data.meta_info["validate"] = True

            if self.use_rm and self.reward_loop_manager.reward_loop_worker_handles is None:
                data = data.union(self._compute_validation_reward(data))

            input_ids = data.batch["prompts"]
            input_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in input_ids]
            output_images = data.batch["responses"]
            # Distinguish real generations from aborted/empty ones so the
            # trainer logs clearly whether validation produced real images.
            num_real = (
                int(output_images.numel() > 0 and output_images.shape[-1] > 0)
                if isinstance(output_images, torch.Tensor)
                else 0
            )
            logger.info(
                "Validation batch (step=%d): %d trajectories, responses shape=%s, real_media=%s",
                self.global_steps,
                len(data),
                tuple(output_images.shape) if isinstance(output_images, torch.Tensor) else None,
                num_real,
            )
            sample_inputs.extend(input_texts)
            sample_outputs.append(output_images)
            sample_previews.extend(previews_from_batch(data) or [None] * len(output_images))
            tool_extra = data.non_tensor_batch.get("tool_extra_fields")
            sample_audios.extend(_resolve_rollout_media_field(data, tool_extra, "audio"))
            sample_audio_sample_rates.extend(_resolve_rollout_media_field(data, tool_extra, "audio_sample_rate"))
            sample_media_kinds.extend(_resolve_rollout_media_field(data, tool_extra, "media_kind"))
            uids = data.non_tensor_batch.get("uid")
            sample_uids.extend(list(uids) if uids is not None else [None] * len(data))

            reward_tensor, reward_extra_info = extract_reward(data)
            scores = reward_tensor.sum(-1).cpu().tolist()
            sample_scores.extend(scores)
            reward_extra_infos_dict["reward"].extend(scores)
            self._extend_aligned_reward_extra_infos(reward_extra_infos_dict, reward_extra_info, num_rows=len(scores))

            if "__num_turns__" in data.non_tensor_batch:
                sample_turns.append(data.non_tensor_batch["__num_turns__"])
            data_sources.append(data.non_tensor_batch.get("data_source", ["unknown"] * len(data)))

            rm_meta = data.non_tensor_batch.get("reward_model")
            if rm_meta is not None:
                sample_gts.extend([item.get("ground_truth", None) for item in rm_meta.tolist()])
            else:
                sample_gts.extend([None] * len(data))

            if self._is_composite:
                self._collect_composite_validation_ar(
                    data,
                    batch_meta,
                    ar_sample_inputs,
                    ar_sample_outputs,
                    ar_sample_gts,
                    ar_sample_scores,
                    ar_sample_turns,
                    ar_sample_uids,
                    ar_data_sources,
                    ar_reward_extra_infos_dict,
                )

            tq.kv_clear(keys=batch_meta.keys, partition_id=batch_meta.partition_id)

        sample_outputs = torch.cat(sample_outputs, dim=0) if sample_outputs else torch.empty(0)
        self._maybe_log_val_generations(
            inputs=sample_inputs,
            outputs=sample_outputs,
            scores=sample_scores,
            audios=sample_audios,
            audio_sample_rates=sample_audio_sample_rates,
            media_kinds=sample_media_kinds,
            previews=sample_previews,
        )

        val_data_dir = self.config.trainer.get("validation_data_dir", None)
        if val_data_dir and len(sample_outputs) > 0:
            self._dump_generations(
                inputs=sample_inputs,
                outputs=sample_outputs,
                gts=sample_gts,
                scores=sample_scores,
                reward_extra_infos_dict=reward_extra_infos_dict,
                dump_path=val_data_dir,
                max_samples=self.config.trainer.get("validation_data_max_samples", None),
                fps=int(self.config.trainer.get("video_fps", 24)),
                audios=sample_audios,
                audio_sample_rates=sample_audio_sample_rates,
                media_kind=resolve_batch_media_kind(sample_media_kinds),
                previews=sample_previews,
            )

        data_sources_arr = np.concatenate(data_sources, axis=0) if data_sources else np.array([])
        metric_dict = self._val_metrics_update(data_sources_arr, sample_uids, reward_extra_infos_dict, sample_turns)
        if self._is_composite and ar_sample_uids:
            self._maybe_log_ar_val_generations(
                sample_inputs, sample_previews, ar_sample_inputs, ar_sample_outputs, ar_sample_scores
            )
            if val_data_dir:
                self._dump_ar_generations(
                    inputs=ar_sample_inputs,
                    outputs=ar_sample_outputs,
                    gts=ar_sample_gts,
                    scores=ar_sample_scores,
                    reward_extra_infos_dict=ar_reward_extra_infos_dict,
                    dump_path=val_data_dir,
                    max_samples=self.config.trainer.get("validation_data_max_samples", None),
                )
            ar_data_sources_arr = np.concatenate(ar_data_sources, axis=0)
            metric_dict.update(
                self._val_metrics_update(
                    ar_data_sources_arr,
                    ar_sample_uids,
                    ar_reward_extra_infos_dict,
                    ar_sample_turns,
                    metric_prefix="val-ar",
                )
            )
        return metric_dict

    def _maybe_log_val_generations(
        self,
        inputs,
        outputs,
        scores,
        audios=None,
        audio_sample_rates=None,
        media_kinds=None,
        previews=None,
    ):
        """Use the shared image/video tracker path with declared media metadata."""
        return BaseRayDiffusionTrainer._maybe_log_val_generations(
            self,
            inputs,
            outputs,
            scores,
            audios=audios,
            audio_sample_rates=audio_sample_rates,
            media_kinds=media_kinds,
            previews=previews,
        )

    def _dump_generations(
        self,
        inputs,
        outputs,
        gts,
        scores,
        reward_extra_infos_dict,
        dump_path,
        max_samples=None,
        fps=24,
        audios=None,
        audio_sample_rates=None,
        media_kind=None,
        previews=None,
    ):
        """Validate media synchronously, then submit best-effort I/O with a step snapshot."""
        previews = validate_previews(previews, len(inputs))
        if previews == []:
            return
        effective_media_kind = previews[0].spec.modality if previews is not None else media_kind
        if previews is None:
            _validate_generation_outputs(outputs)
            resolve_is_video(effective_media_kind)
            validate_visual_media_batch_rank(outputs.ndim, effective_media_kind)
        if effective_media_kind == "video":
            validate_audio_batch(audios, audio_sample_rates, len(inputs), context="generation dump")
        self._drain_dump_futures()
        if self._dump_futures:
            logger.warning("Skipping media dump at step %s: previous dump is still running", self.global_steps)
            return
        full_count = len(inputs)
        retained_count = full_count if max_samples is None else min(max_samples, full_count)
        if retained_count != full_count:
            inputs = list(inputs)[:retained_count]
            gts = list(gts)[:retained_count]
            scores = list(scores)[:retained_count]
            reward_extra_infos_dict = {
                key: list(values)[:retained_count] if len(values) == full_count else values
                for key, values in reward_extra_infos_dict.items()
            }
            audios = batch_items(audios, full_count, "audio")[:retained_count]
            audio_sample_rates = batch_items(audio_sample_rates, full_count, "audio_sample_rate")[:retained_count]
            if previews is not None:
                previews = previews[:retained_count]
            else:
                outputs = outputs[:retained_count]
            max_samples = None
        global_step = self.global_steps
        outputs_to_dump = None if previews is not None else _copy_media_to_cpu(outputs)
        audios_to_dump = _copy_media_to_cpu(audios)
        audio_sample_rates_to_dump = _copy_media_to_cpu(audio_sample_rates)
        previews_to_dump = _copy_media_to_cpu(previews)
        future = self._dump_executor.submit(
            dump_generations,
            global_step,
            inputs,
            outputs_to_dump,
            gts,
            scores,
            reward_extra_infos_dict,
            dump_path,
            max_samples,
            fps,
            audios_to_dump,
            audio_sample_rates_to_dump,
            media_kind,
            previews_to_dump,
        )
        self._dump_futures.append((future, global_step))

    def _log_rollout_data(self, batch_meta: KVBatchMeta, timing_raw: dict, rollout_data_dir: str):
        """Dump projected rollout rows with their per-sample scores."""
        with marked_timer("dump_rollout_generations", timing_raw, color="green"):
            sidecar = getattr(self, "_step_sidecar", None)
            sidecar_scores = sidecar.get_sample_level_scores(batch_meta) if sidecar is not None else None
            select_fields = diffusion_dump_tq_fields(batch_meta)
            if sidecar_scores is not None:
                select_fields = [field for field in select_fields if field not in {"sample_level_scores", "rm_scores"}]
            data = diffusion_tq_batch_to_dataproto(
                batch_meta,
                pad_token_id=self.tokenizer.pad_token_id or 0,
                select_fields=select_fields,
            )
            inputs = self.tokenizer.batch_decode(data.batch["prompts"], skip_special_tokens=True)
            outputs = data.batch["responses"]
            if sidecar_scores is not None:
                scores = sidecar_scores
            elif "sample_level_scores" in data.batch:
                scores = data.batch["sample_level_scores"].sum(-1).cpu().tolist()
            elif "rm_scores" in data.batch:
                scores = data.batch["rm_scores"].sum(-1).cpu().tolist()
            else:
                scores = [0.0] * len(data)
            rm_meta = data.non_tensor_batch.get("reward_model")
            gts = (
                [item.get("ground_truth", None) for item in rm_meta.tolist()]
                if rm_meta is not None
                else [None] * len(data)
            )
            tool_extra = data.non_tensor_batch.get("tool_extra_fields")
            audios = _resolve_rollout_media_field(data, tool_extra, "audio")
            audio_sample_rates = _resolve_rollout_media_field(data, tool_extra, "audio_sample_rate")
            media_kinds = _resolve_rollout_media_field(data, tool_extra, "media_kind")
            previews = previews_from_batch(data)

            sort_idx = sort_diffusion_tq_meta_keys(batch_meta)
            # The converter orders rollout rows canonically, while sidecar scores follow batch_meta.keys.
            if sidecar_scores is not None:
                scores = [scores[i] for i in sort_idx]
            reward_extra_infos_dict = {"uid": [batch_meta.keys[i] for i in sort_idx]}
            self._dump_generations(
                inputs=inputs,
                outputs=outputs,
                gts=gts,
                scores=scores,
                reward_extra_infos_dict=reward_extra_infos_dict,
                dump_path=rollout_data_dir,
                max_samples=self.config.trainer.get("rollout_data_max_samples", None),
                fps=int(self.config.trainer.get("video_fps", 24)),
                audios=audios,
                audio_sample_rates=audio_sample_rates,
                media_kind=resolve_batch_media_kind(media_kinds),
                previews=previews,
            )

    def _collect_composite_validation_ar(
        self,
        data: DataProto,
        batch_meta: KVBatchMeta,
        ar_sample_inputs: list,
        ar_sample_outputs: list,
        ar_sample_gts: list,
        ar_sample_scores: list,
        ar_sample_turns: list,
        ar_sample_uids: list,
        ar_data_sources: list,
        ar_reward_extra_infos_dict: dict[str, list],
    ) -> None:
        """Score and record the AR traces that produced this validation diffusion batch."""
        rollout = self.config.actor_rollout_ref.rollout
        trace_count = int(rollout.val_kwargs.m)
        images_per_trace = int(rollout.val_kwargs.n)
        ar_batch = self._read_composite_ar_batch(batch_meta, m=trace_count, n=images_per_trace)
        if "rm_scores" not in ar_batch.batch:
            self._extract_ar_reward_tensor(data, ar_batch, avg_size=images_per_trace)
        self._clear_composite_ar_rows(batch_meta, m=trace_count)

        text_outputs = ar_batch.non_tensor_batch.get("text_encoder_responses")
        ar_sample_outputs.extend(text_outputs.tolist() if text_outputs is not None else [""] * len(ar_batch))
        ar_input_ids = ar_batch.batch["prompts"]
        ar_sample_inputs.extend(
            self.tokenizer.decode(token_ids, skip_special_tokens=True) for token_ids in ar_input_ids
        )
        uids = ar_batch.non_tensor_batch.get("uid")
        ar_sample_uids.extend(list(uids) if uids is not None else [None] * len(ar_batch))

        ar_reward_tensor, ar_reward_extra_info = extract_reward(ar_batch)
        ar_scores = ar_reward_tensor.sum(-1).cpu().tolist()
        ar_sample_scores.extend(ar_scores)
        ar_reward_extra_infos_dict["reward"].extend(ar_scores)
        self._extend_aligned_reward_extra_infos(
            ar_reward_extra_infos_dict, ar_reward_extra_info, num_rows=len(ar_scores)
        )
        if "__num_turns__" in ar_batch.non_tensor_batch:
            ar_sample_turns.append(ar_batch.non_tensor_batch["__num_turns__"])
        ar_data_sources.append(ar_batch.non_tensor_batch.get("data_source", ["unknown"] * len(ar_batch)))
        reward_model = ar_batch.non_tensor_batch.get("reward_model")
        if reward_model is not None:
            ar_sample_gts.extend(
                item.get("ground_truth", None) if isinstance(item, dict) else None for item in reward_model.tolist()
            )
        else:
            ar_sample_gts.extend([None] * len(ar_batch))

    @staticmethod
    def _extend_aligned_reward_extra_infos(
        reward_extra_infos_dict: dict[str, list],
        reward_extra_info: dict,
        *,
        num_rows: int,
    ) -> None:
        """Append one batch of reward diagnostics, keeping every column length-aligned.

        Optional keys such as ``reward/ar/errors`` may appear in only some batches.
        ``process_validation_metrics`` indexes every column by sample, so missing
        keys are back-filled with ``None`` for prior rows and for the current batch.
        """
        present: set[str] = set()
        prior_rows = max(0, len(reward_extra_infos_dict.get("reward", [])) - num_rows)
        for key, values in reward_extra_info.items():
            column = values.tolist() if isinstance(values, np.ndarray) else values
            if not isinstance(column, list):
                column = [column]
            if key not in reward_extra_infos_dict:
                reward_extra_infos_dict[key] = [None] * prior_rows
            reward_extra_infos_dict[key].extend(column)
            present.add(key)
        for key in reward_extra_infos_dict:
            if key == "reward" or key in present:
                continue
            reward_extra_infos_dict[key].extend([None] * num_rows)

    def _maybe_log_ar_val_generations(self, inputs, previews, ar_inputs, ar_outputs, ar_scores):
        generations_to_log = self.config.trainer.log_val_generations
        if generations_to_log == 0 or len(inputs) == 0:
            return
        if validate_previews(previews, len(inputs)) == []:
            return

        samples = list(zip(ar_inputs, ar_outputs, ar_scores, strict=True))
        samples.sort(key=lambda sample: sample[0])
        rng = np.random.RandomState(42)
        rng.shuffle(samples)
        samples = samples[:generations_to_log]

        ar_logger = self.config.trainer.logger.copy()
        if "wandb" in ar_logger:
            from verl_omni.utils.tracking import log_ar_generations_to_wandb

            ar_logger.remove("wandb")
            log_ar_generations_to_wandb(self.validation_generations_logger, samples, self.global_steps)
        if "swanlab" in ar_logger:
            from verl_omni.utils.tracking import log_ar_generations_to_swanlab

            ar_logger.remove("swanlab")
            log_ar_generations_to_swanlab(self.validation_generations_logger, samples, self.global_steps)
        self.validation_generations_logger.log(ar_logger, samples, self.global_steps)

    def _dump_ar_generations(self, inputs, outputs, gts, scores, reward_extra_infos_dict, dump_path, max_samples=None):
        """Dump AR validation samples as JSONL under ``{dump_path}/ar``."""
        from verl.trainer.ppo.v1.trainer_base import PPOTrainer

        full_count = len(inputs)
        retained = full_count if max_samples is None else min(max_samples, full_count)
        if retained != full_count:
            inputs = list(inputs)[:retained]
            outputs = list(outputs)[:retained]
            gts = list(gts)[:retained]
            scores = list(scores)[:retained]
            reward_extra_infos_dict = {
                key: list(values)[:retained] if len(values) == full_count else values
                for key, values in reward_extra_infos_dict.items()
            }
        PPOTrainer._write_generations(
            inputs,
            outputs,
            gts,
            scores,
            reward_extra_infos_dict,
            os.path.join(dump_path, "ar"),
            self.global_steps,
        )

    def _val_metrics_update(
        self,
        data_sources,
        sample_uids,
        reward_extra_infos_dict,
        sample_turns,
        *,
        metric_prefix: str = "val",
    ) -> dict:
        data_src2var2metric2val = process_validation_metrics(data_sources, sample_uids, reward_extra_infos_dict)
        metric_dict = {}
        for data_source, var2metric2val in data_src2var2metric2val.items():
            core_var = "acc" if "acc" in var2metric2val else "reward"
            for var_name, metric2val in var2metric2val.items():
                n_max = max([int(name.split("@")[-1].split("/")[0]) for name in metric2val.keys()])
                for metric_name, metric_val in metric2val.items():
                    if (
                        (var_name == core_var)
                        and any(metric_name.startswith(pfx) for pfx in ["mean", "maj", "best"])
                        and (f"@{n_max}" in metric_name)
                    ):
                        metric_sec = f"{metric_prefix}-core"
                    else:
                        metric_sec = f"{metric_prefix}-aux"
                    metric_dict[f"{metric_sec}/{data_source}/{var_name}/{metric_name}"] = metric_val
        if len(sample_turns) > 0:
            sample_turns = np.concatenate(sample_turns)
            metric_dict[f"{metric_prefix}-aux/num_turns/min"] = sample_turns.min()
            metric_dict[f"{metric_prefix}-aux/num_turns/max"] = sample_turns.max()
            metric_dict[f"{metric_prefix}-aux/num_turns/mean"] = sample_turns.mean()
        return metric_dict

    def _compute_metrics(self, batch_meta: KVBatchMeta, metrics, timing_raw, global_steps, epoch):
        if getattr(self, "_is_distillation", False):
            metrics.update({"training/global_step": global_steps, "training/epoch": epoch})
            for key, value in timing_raw.items():
                metrics.setdefault(f"timing/{key}", value)
            return metrics
        sidecar = getattr(self, "_step_sidecar", None)
        data = sidecar.build_metrics_dataproto(batch_meta) if sidecar is not None else None
        if data is None:
            data = diffusion_tq_batch_to_dataproto(
                batch_meta,
                pad_token_id=self.tokenizer.pad_token_id or 0,
                select_fields=diffusion_metric_tq_fields(
                    "direct_preference" if self._is_direct_preference else "policy_gradient"
                ),
            )
        metrics.update({"training/global_step": global_steps, "training/epoch": epoch})
        metrics.update(compute_data_metrics_diffusion(batch=data))
        n_gpus = self._get_n_gpus_for_throughput()
        num_images = (
            data.batch["advantages"].shape[0]
            if "advantages" in data.batch
            else data.batch["sample_level_scores"].shape[0]
        )
        response_shape_tags = [tag for tag in batch_meta.tags if not tag.get("is_padding", False)]
        response_shapes = []
        for tag in response_shape_tags:
            shape = tag.get("response_shape") if isinstance(tag, dict) else None
            if (
                not isinstance(shape, list | tuple)
                or not shape
                or any(isinstance(dim, bool) or not isinstance(dim, Integral) or dim <= 0 for dim in shape)
            ):
                response_shapes = []
                break
            response_shapes.append(tuple(int(dim) for dim in shape))
        if (
            response_shapes
            and len(response_shapes) == len(response_shape_tags)
            and len({len(s) for s in response_shapes}) == 1
        ):
            responses_shape = (
                len(response_shapes),
                *(max(dims) for dims in zip(*response_shapes, strict=True)),
            )
        else:
            # Shape is observability metadata, not a training input. Historical
            # and custom TQ writers may omit it; never re-read large responses.
            responses_shape = None
            logger.warning(
                "Train step=%d: response_shape telemetry is unavailable; continuing without image-shape logging.",
                global_steps,
            )
        metrics["training/tq_response_shape_unavailable"] = float(responses_shape is None)
        real_images = responses_shape[0] if responses_shape is not None and len(responses_shape) >= 4 else "unknown"
        logger.info(
            "Train step=%d: %d trajectories, %s real images, responses shape=%s",
            global_steps,
            len(data),
            real_images,
            responses_shape,
        )
        metrics.update(compute_timing_metrics_diffusion(timing_raw=timing_raw, num_images=num_images))
        metrics.update(compute_throughput_metrics_diffusion(batch=data, timing_raw=timing_raw, n_gpus=n_gpus))
        reward_extra_infos_dict = {}
        if "reward_extra_info" in data.non_tensor_batch:
            infos = [info if isinstance(info, dict) else {} for info in data.non_tensor_batch["reward_extra_info"]]
            keys = dict.fromkeys(key for info in infos for key in info)
            for key in keys:
                reward_extra_infos_dict[key] = [info.get(key) for info in infos]
        metrics.update(compute_reward_extra_metrics_diffusion(reward_extra_infos_dict))
        gradient_norm = metrics.get("actor/grad_norm", None)
        if "advantages" in data.batch:
            metrics.update(compute_variance_proxy_metrics(batch=data, gradient_norm=gradient_norm))
        self._nonfinite_grad_streak = track_nonfinite_grad_streak(self._nonfinite_grad_streak, gradient_norm)
        metrics["train/nonfinite_grad_steps"] = self._nonfinite_grad_streak

        # off-policy staleness metrics (model-version units)
        non_padding = np.array([not tag.get("is_padding", False) for tag in batch_meta.tags], dtype=bool)
        if non_padding.any():
            min_gs = np.array([tag["min_global_steps"] for tag in batch_meta.tags], dtype=int)[non_padding]
            max_gs = np.array([tag["max_global_steps"] for tag in batch_meta.tags], dtype=int)[non_padding]
            spans = max_gs - min_gs + 1
            staleness = (global_steps - 1) - max_gs
            staleness_worst = (global_steps - 1) - min_gs
            metrics.update(
                {
                    "training/off_policy/trajectory_spans/mean": spans.mean(),
                    "training/off_policy/trajectory_spans/max": spans.max(),
                    "training/off_policy/trajectory_spans/min": spans.min(),
                    "training/off_policy/trajectory_staleness/mean": staleness.mean(),
                    "training/off_policy/trajectory_staleness/max": staleness.max(),
                    "training/off_policy/trajectory_staleness/min": staleness.min(),
                    "training/off_policy/trajectory_staleness_worst/mean": staleness_worst.mean(),
                    "training/off_policy/trajectory_staleness_worst/max": staleness_worst.max(),
                    "training/off_policy/trajectory_staleness_worst/min": staleness_worst.min(),
                }
            )

    def _save_checkpoint(self):
        from verl.utils.fs import local_mkdir_safe

        local_global_step_folder = os.path.join(
            self.config.trainer.default_local_dir, f"global_step_{self.global_steps}"
        )
        logger.info(f"Saving diffusion checkpoint to {local_global_step_folder}")
        actor_local_path = os.path.join(local_global_step_folder, "actor")
        actor_remote_path = (
            None
            if self.config.trainer.default_hdfs_dir is None
            else os.path.join(self.config.trainer.default_hdfs_dir, f"global_step_{self.global_steps}", "actor")
        )
        max_actor_ckpt_to_keep = self.config.trainer.get("max_actor_ckpt_to_keep", None)
        self.actor_rollout_wg.save_checkpoint(
            actor_local_path, actor_remote_path, self.global_steps, max_ckpt_to_keep=max_actor_ckpt_to_keep
        )

        local_mkdir_safe(local_global_step_folder)
        torch.save(self.train_dataloader.state_dict(), os.path.join(local_global_step_folder, "data.pt"))

        if self.trainer_mode != "sync" and _tq_supports_checkpoint():
            tq.save_checkpoint(
                os.path.join(local_global_step_folder, "transfer_queue"),
                metadata={"global_steps": self.global_steps},
            )

        latest = os.path.join(self.config.trainer.default_local_dir, "latest_checkpointed_iteration.txt")
        with open(latest, "w") as f:
            f.write(str(self.global_steps))

    def _load_checkpoint(self):
        self.global_steps = 0
        if self.config.trainer.resume_mode == "disable":
            return
        if self.config.trainer.resume_mode == "auto":
            checkpoint_folder = self.config.trainer.default_local_dir
            if not os.path.isabs(checkpoint_folder):
                checkpoint_folder = os.path.join(os.getcwd(), checkpoint_folder)
            global_step_folder = find_latest_ckpt_path(checkpoint_folder)
            if global_step_folder is None:
                logger.info("Training from scratch")
                return
        elif self.config.trainer.resume_mode == "resume_path":
            assert isinstance(self.config.trainer.resume_from_path, str), "resume ckpt must be str type"
            global_step_folder = self.config.trainer.resume_from_path
            if not os.path.isabs(global_step_folder):
                global_step_folder = os.path.join(os.getcwd(), global_step_folder)
        else:
            raise ValueError(
                f"Unknown trainer.resume_mode={self.config.trainer.resume_mode!r}. "
                "Available options: ['disable', 'auto', 'resume_path']."
            )

        self.global_steps = int(global_step_folder.split("global_step_")[-1])
        logger.info(f"Resuming diffusion from {global_step_folder}, global_steps={self.global_steps}")
        self.actor_rollout_wg.load_checkpoint(
            os.path.join(global_step_folder, "actor"),
            del_local_after_load=self.config.trainer.del_local_ckpt_after_load,
        )
        dataloader_path = os.path.join(global_step_folder, "data.pt")
        if os.path.exists(dataloader_path):
            self.train_dataloader.load_state_dict(torch.load(dataloader_path, weights_only=False))
        else:
            logger.warning(f"No dataloader state at {dataloader_path}, starting from scratch")

        if self.trainer_mode != "sync":
            tq_checkpoint = os.path.join(global_step_folder, "transfer_queue")
            if not _tq_supports_checkpoint():
                logger.warning(
                    "TransferQueue checkpoint recovery is unavailable; async queue state will start empty. "
                    "TransferQueue >= 0.1.9 with save_checkpoint/load_checkpoint is required."
                )
            elif os.path.exists(tq_checkpoint):
                logger.info(f"Loading TransferQueue state from {tq_checkpoint}")
                tq.load_checkpoint(tq_checkpoint)
            else:
                logger.warning(f"No TransferQueue state at {tq_checkpoint}; async queue state will start empty")

    def _reissue_inflight_prompts(self, partition_id: str = "train") -> int:
        """Restart checkpointed pending and running prompt groups."""
        if self.trainer_mode == "sync" or not _tq_supports_checkpoint():
            return 0

        data = tq.kv_list(partition_id)
        if not data:
            return 0
        items = data.get(partition_id, {})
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
        # Checkpoints from earlier colocate_async builds may contain per-prompt seeds.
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
