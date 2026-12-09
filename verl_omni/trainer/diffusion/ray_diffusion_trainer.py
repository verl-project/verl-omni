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
"""
Flow-GRPO / diffusion trainer with a Ray-based single controller.
This trainer supports model-agnostic model initialization with Hugging Face.
"""

import json
import logging
import os
import subprocess
import uuid
from abc import ABC, abstractmethod
from collections import defaultdict
from pprint import pprint
from typing import Any, Literal, Optional

import numpy as np
import ray
import torch
from omegaconf import OmegaConf, open_dict
from PIL import Image
from torch.utils.data import Dataset, Sampler
from torchdata.stateful_dataloader import StatefulDataLoader
from tqdm import tqdm
from verl import DataProto
from verl.checkpoint_engine import CheckpointEngineManager
from verl.plugin.platform import get_platform
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
from verl.single_controller.ray import RayClassWithInitArgs, RayWorkerGroup, ResourcePoolManager
from verl.single_controller.ray.base import create_colocated_worker_cls, split_resource_pool
from verl.trainer.distillation import is_distillation_enabled
from verl.trainer.ppo.metric_utils import compute_variance_proxy_metrics, process_validation_metrics
from verl.trainer.ppo.reward import extract_reward
from verl.trainer.ppo.utils import Role, WorkerType, need_reference_policy
from verl.utils import tensordict_utils as tu
from verl.utils.checkpoint.checkpoint_manager import find_latest_ckpt_path, should_save_ckpt_esi
from verl.utils.config import omega_conf_to_dataclass
from verl.utils.debug import marked_timer
from verl.utils.import_utils import load_class_from_fqn
from verl.utils.metric import reduce_metrics
from verl.utils.py_functional import rename_dict
from verl.utils.skip import SkipManager
from verl.utils.tracking import ValidationGenerationsLogger

from verl_omni.pipelines.rollout_media import (
    previews_from_batch,
    resolve_batch_media_kind,
    resolve_is_video,
    validate_previews,
    validate_visual_media_batch_rank,
)
from verl_omni.trainer.config import DiffusionAlgoConfig
from verl_omni.trainer.diffusion.diffusion_algos import (
    compute_flow_grpo_outcome_advantage,
    get_diffusion_adv_estimator_fn,
    get_diffusion_loss_fn,
)
from verl_omni.trainer.diffusion.diffusion_metric_utils import (
    compute_data_metrics_diffusion,
    compute_old_policy_metrics,
    compute_reward_extra_metrics_diffusion,
    compute_throughput_metrics_diffusion,
    compute_timing_metrics_diffusion,
)
from verl_omni.trainer.diffusion.diffusion_trainer_utils import (
    NoOpCheckpointManager,
    _to_diffusion_worker_tensordict,
    old_policy_decay,
    skip_old_log_prob,
    track_nonfinite_grad_streak,
    validate_distillation_config,
)
from verl_omni.trainer.diffusion.rollout_correction import (
    apply_bypass_mode_to_diffusion_batch,
    apply_rollout_correction_to_diffusion_batch,
    compute_rollout_corr_metrics_from_batch,
    rollout_correction_enabled,
)
from verl_omni.trainer.diffusion.teacher_manager import DiffusionTeacherManager
from verl_omni.utils.config import resolve_lora_config
from verl_omni.utils.net_utils import worker_group_port_ranges
from verl_omni.utils.skip import init_skip_manager, log_skip_summary
from verl_omni.utils.tracking import (
    _export_video,
    batch_items,
    log_val_samples,
    validate_audio_batch,
)
from verl_omni.workers.config.reward import reward_is_enabled, reward_role_required, streaming_reward_enabled
from verl_omni.workers.rollout.replica import DiffusionLLMServerManager as LLMServerManager
from verl_omni.workers.utils.padding import embeds_padding_2_no_padding

sys_logger = logging.getLogger(__name__)


def _json_encode_default(obj):
    """Encode NumPy values retained in rollout metadata for JSONL dumps."""
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if hasattr(obj, "tolist"):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def validate_composite_policy_gradient_config(config) -> None:
    """Validate the composite policy gradient configuration.

    ``algorithm.trainer_type=composite_policy_gradient`` selects the composite trainer
    and requires ``actor_rollout_ref.model.train_ar=true``.
    ``actor_rollout_ref.model.freeze_diffusion`` only applies on that composite path and
    also requires a non-dummy ``actor_rollout_ref.rollout.load_format``.
    """
    trainer_type = OmegaConf.select(config, "algorithm.trainer_type", default="policy_gradient")
    if trainer_type != "composite_policy_gradient":
        return
    train_ar = bool(OmegaConf.select(config, "actor_rollout_ref.model.train_ar", default=False))
    freeze_diffusion = bool(OmegaConf.select(config, "actor_rollout_ref.model.freeze_diffusion", default=False))
    if freeze_diffusion and not train_ar:
        raise ValueError("actor_rollout_ref.model.freeze_diffusion requires actor_rollout_ref.model.train_ar=true.")
    if not train_ar:
        raise ValueError(
            "algorithm.trainer_type='composite_policy_gradient' requires actor_rollout_ref.model.train_ar=true."
        )
    if freeze_diffusion:
        # Require pretrained DiT weights when weight sync cannot supply them.
        # ``str(None)`` is ``"None"`` and would slip past a substring check.
        load_format = OmegaConf.select(config, "actor_rollout_ref.rollout.load_format", default="dummy")
        if not isinstance(load_format, str) or "dummy" in load_format:
            raise ValueError(
                "actor_rollout_ref.model.freeze_diffusion=true skips the DiT training engine, so the first "
                "weight sync exports only text_encoder.* and cannot supply DiT weights to a dummy-loaded rollout. "
                "Set actor_rollout_ref.rollout.load_format to a non-dummy format (for example safetensors) so the "
                f"rollout loads pretrained DiT weights; got {load_format!r}."
            )


def validate_composite_v1_config(config) -> None:
    """Validate composite policy gradient settings for the v1 trainer.

    The composite engine advances its AR/DiT stage on every infer and on every
    actor update. v1 therefore runs one AR infer, one DiT infer, one AR update,
    and one DiT update, in that order, and only on the synchronous trainer.
    """
    validate_composite_policy_gradient_config(config)
    trainer_type = OmegaConf.select(config, "algorithm.trainer_type", default="policy_gradient")
    if trainer_type != "composite_policy_gradient":
        return

    from verl_omni.agent_loop.composite_agent_loop_tq import COMPOSITE_V1_AGENT_LOOP_MANAGER
    from verl_omni.utils.config import resolve_lora_config

    if OmegaConf.select(config, "trainer.v1.trainer_mode", default="sync") != "sync":
        raise ValueError("Composite v1 training requires trainer.v1.trainer_mode=sync.")
    if bool(OmegaConf.select(config, "actor_rollout_ref.separate", default=False)):
        raise ValueError("Composite v1 training requires actor_rollout_ref.separate=false.")
    if bool(OmegaConf.select(config, "trainer.v1.worker_side_trajectory", default=False)):
        raise ValueError("Composite v1 training requires trainer.v1.worker_side_trajectory=false.")
    if need_reference_policy(config):
        raise ValueError("Composite trainer does not support a reference model.")
    if is_distillation_enabled(config.get("distillation")):
        raise ValueError("Composite trainer does not support a teacher model.")

    rollout_corr = OmegaConf.select(config, "algorithm.rollout_correction", default=None)
    if rollout_corr is not None and bool(rollout_corr.get("bypass_mode", False)):
        raise ValueError(
            "Composite v1 training does not support algorithm.rollout_correction.bypass_mode. "
            "Skipping one of the paired infer calls would leave the composite engine on the wrong stage."
        )

    freeze_diffusion = bool(OmegaConf.select(config, "actor_rollout_ref.model.freeze_diffusion", default=False))
    if not freeze_diffusion and skip_old_log_prob(config):
        raise ValueError(
            "Composite joint training cannot skip the DiT old_log_prob stage. "
            "The composite engine advances stage on every infer call."
        )

    lora_settings = resolve_lora_config(config.actor_rollout_ref.model)
    if lora_settings.enabled and not lora_settings.merge:
        raise ValueError(
            "Composite v1 LoRA training requires actor_rollout_ref.model.lora.merge=true "
            "so AR and DiT sync merged weights."
        )

    manager_fqn = OmegaConf.select(config, "actor_rollout_ref.rollout.agent.agent_loop_manager_class", default=None)
    if manager_fqn != COMPOSITE_V1_AGENT_LOOP_MANAGER:
        raise ValueError(
            "Composite v1 training requires "
            f"actor_rollout_ref.rollout.agent.agent_loop_manager_class={COMPOSITE_V1_AGENT_LOOP_MANAGER}."
        )

    rollout_m = int(OmegaConf.select(config, "actor_rollout_ref.rollout.m", default=1))
    rollout_n = int(OmegaConf.select(config, "actor_rollout_ref.rollout.n", default=1))
    if rollout_m < 1 or rollout_n < 1:
        raise ValueError("Composite training requires actor_rollout_ref.rollout.m >= 1 and rollout.n >= 1.")


def validate_separate_config(config) -> None:
    """Validate the synchronous separate trainer/generator topology."""
    separate = OmegaConf.select(config, "actor_rollout_ref.separate", default=False)
    if not isinstance(separate, bool):
        raise ValueError("actor_rollout_ref.separate must be a bool.")
    if not separate:
        return

    if (config.algorithm.trainer_type, config.algorithm.sample_source) != ("policy_gradient", "online"):
        raise ValueError(
            "Separate mode requires algorithm.trainer_type='policy_gradient' and algorithm.sample_source='online'."
        )
    if config.actor_rollout_ref.hybrid_engine:
        raise ValueError("Separate mode requires actor_rollout_ref.hybrid_engine=false.")

    # A resolver ValueError means LoRA was requested in some spelling; its flat-key
    # hint is a dead end where the flat key is refused too.
    separate_lora_error = (
        "Separate mode currently supports full finetuning only; "
        "actor_rollout_ref.model.lora.rank, actor_rollout_ref.model.lora_rank, and "
        "actor_rollout_ref.model.lora_adapter_path must respectively be 0, 0, and null."
    )
    try:
        lora_settings = resolve_lora_config(config.actor_rollout_ref.model)
    except ValueError as e:
        raise ValueError(separate_lora_error) from e
    if lora_settings.enabled:
        raise ValueError(separate_lora_error)

    rollout = config.actor_rollout_ref.rollout
    if rollout.nnodes <= 0 or rollout.n_gpus_per_node <= 0:
        raise ValueError("Separate mode requires positive rollout nnodes and n_gpus_per_node.")
    if rollout.checkpoint_engine.backend == "naive":
        raise ValueError("Separate mode requires a non-naive checkpoint engine backend.")


def compute_advantage(
    data: DataProto,
    adv_estimator: str,
    norm_adv_by_std_in_grpo: bool = True,
    global_std: bool = True,
    config: Optional[DiffusionAlgoConfig] = None,
) -> DataProto:
    """Compute advantage estimates for diffusion policy optimization.

    This function computes advantage estimates for diffusion models using the registered
    advantage estimator (e.g., Flow-GRPO). The advantage estimates are used to guide
    policy optimization across denoising timesteps.

    Args:
        data (DataProto): The data containing batched diffusion model outputs and inputs.
        adv_estimator (str): Name of the advantage estimator to use (e.g., Flow-GRPO).
        norm_adv_by_std_in_grpo (bool, optional): Whether to normalize advantages by standard
            deviation in GRPO. Defaults to True.
        global_std (bool, optional): Whether to use global standard deviation for normalization.
            Defaults to True.
        config (DiffusionAlgoConfig, optional): Configuration object for algorithm settings.
            Defaults to None.

    Returns:
        DataProto: The updated data with computed ``advantages`` and ``returns`` in its batch.
    """
    adv_kwargs = {
        "sample_level_rewards": data.batch["sample_level_rewards"],
        "config": config,
    }
    if "uid" in data.non_tensor_batch:
        raw_uid = data.non_tensor_batch["uid"]
        adv_kwargs["index"] = np.array(
            [str(item.data) if hasattr(item, "data") and not isinstance(item, str) else str(item) for item in raw_uid],
            dtype=object,
        )
    if "reward_baselines" in data.batch:
        adv_kwargs["reward_baselines"] = data.batch["reward_baselines"]

    adv_estimator_fn = get_diffusion_adv_estimator_fn(adv_estimator)
    if adv_estimator_fn is compute_flow_grpo_outcome_advantage:
        adv_kwargs["norm_adv_by_std_in_grpo"] = norm_adv_by_std_in_grpo
        adv_kwargs["global_std"] = global_std
    advantages, returns = adv_estimator_fn(**adv_kwargs)

    data.batch["advantages"] = advantages
    data.batch["returns"] = returns
    return data


def _validate_generation_outputs(outputs) -> None:
    """Reject non-pixel outputs before best-effort logging or async submission."""
    if not isinstance(outputs, torch.Tensor) or outputs.dtype != torch.uint8:
        dtype = getattr(outputs, "dtype", type(outputs))
        raise ValueError(f"Expected generation outputs to be a uint8 tensor, got {dtype}.")


def _media_values_match(left, right) -> bool:
    """Compare rollout media from the tensor and metadata envelopes."""
    if isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor):
        return left.device == right.device and torch.equal(left, right)
    try:
        return np.array_equal(left, right)
    except (TypeError, ValueError):
        return False


def _resolve_rollout_media_field(batch: DataProto, tool_extra, key: str):
    """Prefer current batch media and reject conflicting tool-envelope values."""
    sources = [batch.batch.get(key), batch.non_tensor_batch.get(key)]
    if tool_extra is not None:
        sources.append([item.get(key) if isinstance(item, dict) else None for item in tool_extra])

    values = [None] * len(batch)
    for source in sources:
        if source is None:
            continue
        for index, value in enumerate(batch_items(source, len(batch), key)):
            if value is None:
                continue
            if values[index] is not None and not _media_values_match(values[index], value):
                raise ValueError(f"Conflicting rollout media field {key!r} in batch and tool_extra_fields")
            if values[index] is None:
                values[index] = value
    return values


def dump_generations(
    global_steps,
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
    """Dump samples to disk as media files plus a JSONL index.

    Named decoded ``previews`` take precedence over ``outputs``. Legacy ``outputs``
    is a batch of images ``[N, C, H, W]`` (-> ``{i}.jpg``) or videos
    ``[N, T, C, H, W]`` (-> ``{i}.mp4`` at ``fps``). ``max_samples`` caps how many
    are written (``None`` = all). Optional generated audio is muxed into video files.
    Failed video exports are preserved as ``{i}.pt`` fallback payloads when possible.
    Media failures are recorded in JSONL; filesystem failures warn and skip the dump.
    """
    previews = validate_previews(previews, len(inputs))
    if previews == []:
        return
    if previews is not None:
        # Previews are already validated and normalized; stacking them would abort the
        # dump when one sample's resolution or frame count differs from another's.
        batch_ndim = previews[0].data.ndim + 1
        media_kind = previews[0].spec.modality
        n_full = len(previews)
    else:
        _validate_generation_outputs(outputs)
        batch_ndim = outputs.ndim
        n_full = outputs.shape[0]
    visual_folder = os.path.join(dump_path, f"{global_steps}")

    n = n_full if max_samples is None else min(max_samples, n_full)
    # Prefer the adapter-declared media kind over legacy rank/layout inference.
    validate_visual_media_batch_rank(batch_ndim, media_kind)
    is_video = resolve_is_video(media_kind)

    if is_video:
        audios, audio_sample_rates = validate_audio_batch(audios, audio_sample_rates, n_full, context="generation dump")

    try:
        os.makedirs(visual_folder, exist_ok=True)
    except OSError as error:
        sys_logger.warning("Skipping media dump at step %s: %s", global_steps, error)
        return

    output_paths = []
    output_fallback_paths = [None] * n
    video_export_errors = [None] * n
    image_export_errors = [None] * n
    if is_video:
        for i in range(n):
            video_path = os.path.join(visual_folder, f"{i}.mp4")
            try:
                _export_video(
                    previews[i] if previews is not None else outputs[i],
                    video_path,
                    fps=fps,
                    audio=audios[i],
                    audio_sample_rate=audio_sample_rates[i],
                )
            except (OSError, subprocess.SubprocessError, ValueError) as error:
                error_message = f"{type(error).__name__}: {error}"
                fallback_path = os.path.join(visual_folder, f"{i}.pt")
                fallback_audio = audios[i]
                if isinstance(fallback_audio, torch.Tensor):
                    fallback_audio = fallback_audio.detach().cpu()
                fallback = {
                    "video": (previews[i].data if previews is not None else outputs[i]).detach().cpu(),
                    "audio": fallback_audio,
                    "audio_sample_rate": audio_sample_rates[i],
                }
                try:
                    torch.save(fallback, fallback_path)
                except Exception as fallback_error:
                    fallback_path = None
                    error_message = (
                        f"{error_message}; fallback save failed: {type(fallback_error).__name__}: {fallback_error}"
                    )
                else:
                    output_fallback_paths[i] = fallback_path
                video_export_errors[i] = error_message
                sys_logger.warning(
                    "Failed to export rollout video at step %s sample %s: %s",
                    global_steps,
                    i,
                    error_message,
                )
                output_paths.append(None)
            else:
                output_paths.append(video_path)
    else:
        for i in range(n):
            image_path = os.path.join(visual_folder, f"{i}.jpg")
            try:
                pixels = previews[i].data if previews is not None else outputs[i]
                image = pixels.detach().cpu().permute(1, 2, 0).numpy()
                image = Image.fromarray(image.squeeze(-1) if image.shape[-1] == 1 else image)
                image.convert("RGB").save(image_path)
            except (OSError, TypeError, ValueError, RuntimeError) as error:
                image_export_errors[i] = f"{type(error).__name__}: {error}"
                sys_logger.warning("Failed to export rollout image at step %s sample %s: %s", global_steps, i, error)
                output_paths.append(None)
            else:
                output_paths.append(image_path)

    filename = os.path.join(dump_path, f"{global_steps}.jsonl")
    base_data = {
        "input": list(inputs)[:n],
        "output": output_paths,
        "gts": list(gts)[:n],
        "score": list(scores)[:n],
        "step": [global_steps] * n,
    }
    for k, v in reward_extra_infos_dict.items():
        if len(v) == n_full:
            base_data[k] = list(v)[:n]
    if any(video_export_errors):
        base_data["output_fallback"] = output_fallback_paths
        base_data["video_export_error"] = video_export_errors
    if any(image_export_errors):
        base_data["image_export_error"] = image_export_errors

    try:
        lines = []
        for i in range(n):
            entry = {k: v[i] for k, v in base_data.items()}
            lines.append(json.dumps(entry, ensure_ascii=False, default=_json_encode_default))
        with open(filename, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
    except (OSError, TypeError, ValueError) as error:
        sys_logger.warning("Skipping media index at step %s (%s): %s", global_steps, filename, error)
        return
    print(f"Dumped generations to {filename}")


class BaseRayDiffusionTrainer(ABC):
    """Common Ray trainer infrastructure for diffusion training.

    Paradigm-specific trainers own the training loop while sharing worker
    initialization, validation, checkpointing, and logging behavior.
    """

    def __init__(
        self,
        config,
        tokenizer,
        role_worker_mapping: dict[Role, WorkerType],
        resource_pool_manager: ResourcePoolManager,
        ray_worker_group_cls: type[RayWorkerGroup] = RayWorkerGroup,
        processor=None,
        train_dataset: Optional[Dataset] = None,
        val_dataset: Optional[Dataset] = None,
        collate_fn=None,
        train_sampler: Optional[Sampler] = None,
        device_name=None,
    ):
        """
        Initialize distributed PPO trainer with Ray backend.
        Note that this trainer runs on the driver process on a single CPU/GPU node.

        Args:
            config: Configuration object containing training parameters.
            tokenizer: Tokenizer used for encoding and decoding text.
            role_worker_mapping (dict[Role, WorkerType]): Mapping from roles to worker classes.
            resource_pool_manager (ResourcePoolManager): Manager for Ray resource pools.
            ray_worker_group_cls (RayWorkerGroup, optional): Class for Ray worker groups. Defaults to RayWorkerGroup.
            processor: Optional data processor, used for multimodal data
            train_dataset (Optional[Dataset], optional): Training dataset. Defaults to None.
            val_dataset (Optional[Dataset], optional): Validation dataset. Defaults to None.
            collate_fn: Function to collate data samples into batches.
            train_sampler (Optional[Sampler], optional): Sampler for the training dataset. Defaults to None.
            device_name (str, optional): Device name for training (e.g., "cuda", "cpu"). Defaults to None.
        """

        # Store the tokenizer for text processing
        self.tokenizer = tokenizer
        self.processor = processor
        self.config = config

        self.separate = OmegaConf.select(config, "actor_rollout_ref.separate", default=False)
        self.hybrid_engine = config.actor_rollout_ref.hybrid_engine
        if config.algorithm.sample_source == "online":
            if self.separate:
                if Role.Actor not in role_worker_mapping:
                    raise ValueError("Separate mode requires role_worker_mapping to contain Role.Actor.")
            else:
                if not self.hybrid_engine:
                    raise ValueError("Online colocated training requires actor_rollout_ref.hybrid_engine=true.")
                if Role.ActorRollout not in role_worker_mapping and Role.ActorRolloutRef not in role_worker_mapping:
                    raise ValueError(
                        "Online colocated training requires role_worker_mapping to contain "
                        "Role.ActorRollout or Role.ActorRolloutRef."
                    )
        elif Role.Actor not in role_worker_mapping:
            raise ValueError("Offline training requires role_worker_mapping to contain Role.Actor.")

        self.role_worker_mapping = role_worker_mapping
        self.resource_pool_manager = resource_pool_manager
        self.use_reference_policy = need_reference_policy(self.config)

        self.use_rm = reward_is_enabled(self.config)
        self.ray_worker_group_cls = ray_worker_group_cls
        self.device_name = device_name if device_name else self.config.trainer.device
        self.validation_generations_logger = ValidationGenerationsLogger(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
        )

        # if ref_in_actor is True, the reference policy will be actor without lora applied
        self.ref_in_actor = resolve_lora_config(config.actor_rollout_ref.model).enabled
        if self.separate and self.use_reference_policy and not self.ref_in_actor:
            if Role.RefPolicy not in role_worker_mapping:
                raise ValueError(
                    "Separate mode with a standalone reference policy requires "
                    "role_worker_mapping to contain Role.RefPolicy."
                )

        self.use_teacher_policy = is_distillation_enabled(config.get("distillation"))
        self.distillation_config = omega_conf_to_dataclass(config.distillation) if self.use_teacher_policy else None
        validate_distillation_config(config)
        self.skip_old_log_prob = skip_old_log_prob(config)
        if self.skip_old_log_prob:
            sys_logger.info("The actor loss reads no log-probs; skipping the old_log_prob stage.")

        self._create_dataloader(train_dataset, val_dataset, collate_fn, train_sampler)

        self.checkpoint_manager = None
        controller_nsight_options = OmegaConf.select(
            self.config,
            "global_profiler.global_tool_config.nsys.controller_nsight_options",
            default={},
        )
        self._controller_nsys_profile_enabled = (
            OmegaConf.select(self.config, "global_profiler.tool") == "nsys"
            and controller_nsight_options.get("capture-range") == "cudaProfilerApi"
        )
        self._controller_nsys_profile_active = False

        # initialize SkipManager (verl rollout skip + verl-omni stage skip; no-op until configured).
        init_skip_manager(self.config)

    def _create_dataloader(self, train_dataset, val_dataset, collate_fn, train_sampler: Optional[Sampler]):
        """
        Creates the train and validation dataloaders.
        """
        # TODO: we have to make sure the batch size is divisible by the dp size
        from verl_omni.utils.dataset.rl_dataset import create_rl_dataset, create_rl_sampler, get_collate_fn

        if train_dataset is None:
            train_dataset = create_rl_dataset(
                self.config.data.train_files,
                self.config.data,
                self.tokenizer,
                self.processor,
                max_samples=self.config.data.get("train_max_samples", -1),
            )
        if val_dataset is None:
            val_dataset = create_rl_dataset(
                self.config.data.val_files,
                self.config.data,
                self.tokenizer,
                self.processor,
                max_samples=self.config.data.get("val_max_samples", -1),
            )
        self.train_dataset, self.val_dataset = train_dataset, val_dataset

        if train_sampler is None:
            train_sampler = create_rl_sampler(self.config.data, self.train_dataset)
        if collate_fn is None:
            collate_fn = get_collate_fn(self.config.data)

        num_workers = self.config.data["dataloader_num_workers"]

        self.train_dataloader = StatefulDataLoader(
            dataset=self.train_dataset,
            batch_size=self.config.data.get("gen_batch_size", self.config.data.train_batch_size),
            num_workers=num_workers,
            drop_last=True,
            collate_fn=collate_fn,
            sampler=train_sampler,
        )

        val_batch_size = self.config.data.val_batch_size  # Prefer config value if set
        if val_batch_size is None:
            val_batch_size = len(self.val_dataset)

        self.val_dataloader = StatefulDataLoader(
            dataset=self.val_dataset,
            batch_size=val_batch_size,
            num_workers=num_workers,
            shuffle=self.config.data.get("validation_shuffle", True),
            drop_last=False,
            collate_fn=collate_fn,
        )

        assert len(self.train_dataloader) >= 1, "Train dataloader is empty!"
        assert len(self.val_dataloader) >= 1, "Validation dataloader is empty!"

        print(
            f"Size of train dataloader: {len(self.train_dataloader)}, Size of val dataloader: "
            f"{len(self.val_dataloader)}"
        )

        total_training_steps = len(self.train_dataloader) * self.config.trainer.total_epochs

        if self.config.trainer.total_training_steps is not None:
            total_training_steps = self.config.trainer.total_training_steps

        self.total_training_steps = total_training_steps
        print(f"Total training steps: {self.total_training_steps}")

        try:
            OmegaConf.set_struct(self.config, True)
            with open_dict(self.config):
                if OmegaConf.select(self.config, "actor_rollout_ref.actor.optim"):
                    self.config.actor_rollout_ref.actor.optim.total_training_steps = total_training_steps
        except (KeyError, TypeError, AttributeError, OmegaConf.errors.OmegaConfBaseException) as e:
            raise RuntimeError("Failed to propagate trainer.total_training_steps to actor optimizer config.") from e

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
        """Dump media with the shared exporter at the current training step."""
        return dump_generations(
            self.global_steps,
            inputs,
            outputs,
            gts,
            scores,
            reward_extra_infos_dict,
            dump_path,
            max_samples=max_samples,
            fps=fps,
            audios=audios,
            audio_sample_rates=audio_sample_rates,
            media_kind=media_kind,
            previews=previews,
        )

    def _log_rollout_data(
        self, batch: DataProto, reward_extra_infos_dict: dict, timing_raw: dict, rollout_data_dir: str
    ):
        """Log rollout data to disk.
        Args:
            batch (DataProto): The batch containing rollout data
            reward_extra_infos_dict (dict): Additional reward information to log
            timing_raw (dict): Timing information for profiling
            rollout_data_dir (str): Directory path to save the rollout data
        """
        with marked_timer("dump_rollout_generations", timing_raw, color="green"):
            inputs = self.tokenizer.batch_decode(batch.batch["prompts"], skip_special_tokens=True)
            outputs = batch.batch["responses"]
            scores = batch.batch["sample_level_scores"].sum(-1).cpu().tolist()
            sample_gts = [item.non_tensor_batch.get("reward_model", {}).get("ground_truth", None) for item in batch]

            reward_extra_infos_to_dump = {
                k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in reward_extra_infos_dict.items()
            }
            if "request_id" in batch.non_tensor_batch:
                reward_extra_infos_to_dump.setdefault(
                    "request_id",
                    batch.non_tensor_batch["request_id"].tolist(),
                )

            tool_extra = batch.non_tensor_batch.get("tool_extra_fields", None)
            audios_to_dump = _resolve_rollout_media_field(batch, tool_extra, "audio")
            audio_rates_to_dump = _resolve_rollout_media_field(batch, tool_extra, "audio_sample_rate")
            media_kind_values = _resolve_rollout_media_field(batch, tool_extra, "media_kind")
            media_kind = resolve_batch_media_kind(media_kind_values or [])

            self._dump_generations(
                inputs=inputs,
                outputs=outputs,
                gts=sample_gts,
                scores=scores,
                reward_extra_infos_dict=reward_extra_infos_to_dump,
                dump_path=rollout_data_dir,
                max_samples=self.config.trainer.get("rollout_data_max_samples", None),
                fps=int(self.config.trainer.get("video_fps", 24)),
                audios=audios_to_dump,
                audio_sample_rates=audio_rates_to_dump,
                media_kind=media_kind,
                previews=previews_from_batch(batch),
            )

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
        """Log a table of validation samples to the configured logger (wandb or swanlab)."""

        generations_to_log = self.config.trainer.log_val_generations

        if generations_to_log == 0 or len(inputs) == 0:
            return
        previews = validate_previews(previews, len(inputs))
        if previews == []:
            return
        if previews is not None:
            outputs = previews
            media_kinds = [preview.spec.modality for preview in previews]
        else:
            _validate_generation_outputs(outputs)

        import numpy as np

        audios = batch_items(audios, len(inputs), "audio")
        audio_sample_rates = batch_items(audio_sample_rates, len(inputs), "audio_sample_rate")
        media_kinds = batch_items(media_kinds, len(inputs), "media_kind")
        resolve_batch_media_kind(media_kinds)
        samples = list(zip(inputs, list(outputs), scores, audios, audio_sample_rates, media_kinds, strict=True))
        samples.sort(key=lambda x: x[0])  # Sort by input text

        # Use fixed random seed for deterministic shuffling
        rng = np.random.RandomState(42)
        rng.shuffle(samples)

        # Take first N samples after shuffling
        samples = samples[:generations_to_log]

        log_val_samples(
            self.validation_generations_logger,
            self.config.trainer.logger,
            samples,
            self.global_steps,
            fps=int(self.config.trainer.get("video_fps", 24)),
            media_root=self.config.trainer.get("validation_data_dir", None)
            or self.config.trainer.get("default_local_dir", None),
        )

    def _get_gen_batch(self, batch: DataProto) -> DataProto:
        reward_keys = set({"data_source", "reward_model", "extra_info", "uid"}) & batch.non_tensor_batch.keys()

        # pop those keys for generation
        batch_keys_to_pop = []
        non_tensor_batch_keys_to_pop = set(batch.non_tensor_batch.keys()) - reward_keys
        gen_batch = batch.pop(
            batch_keys=batch_keys_to_pop,
            non_tensor_batch_keys=list(non_tensor_batch_keys_to_pop),
        )

        # For agent loop, we need reward model keys to compute score.
        gen_batch.non_tensor_batch.update(batch.non_tensor_batch)

        return gen_batch

    @SkipManager.annotate(role="reward")
    def _compute_reward_colocate(self, batch: DataProto) -> tuple[torch.Tensor, dict[str, Any]] | torch.Tensor:
        """
        compute reward use colocate reward model
        """
        assert self.reward_loop_manager is not None, "RewardLoopManager is None"
        batch_reward = self.reward_loop_manager.compute_rm_score(batch)
        return batch_reward

    def _validate(self):
        data_source_lst = []
        reward_extra_infos_dict: dict[str, list] = defaultdict(list)

        # Lists to collect samples for the table
        sample_inputs = []
        sample_outputs = []
        sample_audios = []
        sample_audio_sample_rates = []
        sample_media_kinds = []
        sample_previews = []
        sample_gts = []
        sample_scores = []
        sample_turns = []
        sample_uids = []

        for test_data in self.val_dataloader:
            test_batch = DataProto.from_single_dict(test_data)

            if "uid" not in test_batch.non_tensor_batch:
                test_batch.non_tensor_batch["uid"] = np.array(
                    [str(uuid.uuid4()) for _ in range(len(test_batch.batch))], dtype=object
                )

            # repeat test batch
            val_n = self.config.actor_rollout_ref.rollout.val_kwargs.n
            num_prompts = len(test_batch)
            test_batch = test_batch.repeat(repeat_times=val_n, interleave=True)
            test_batch.non_tensor_batch["_val_repeat_idx"] = np.tile(np.arange(val_n, dtype=np.int64), num_prompts)

            ground_truths = [
                item.non_tensor_batch.get("reward_model", {}).get("ground_truth", None) for item in test_batch
            ]
            sample_gts.extend(ground_truths)

            test_gen_batch = self._get_gen_batch(test_batch)
            test_gen_batch.meta_info = {
                "recompute_log_prob": False,
                "validate": True,
                "global_steps": self.global_steps,
            }
            print(f"test_gen_batch meta info: {test_gen_batch.meta_info}")

            # pad to be divisible by dp_size
            size_divisor = self.config.actor_rollout_ref.rollout.agent.num_workers
            test_gen_batch_padded, pad_size = pad_dataproto_to_divisor(test_gen_batch, size_divisor)
            test_output_gen_batch_padded = self.async_rollout_manager.generate_sequences(test_gen_batch_padded)

            if self.use_rm and "rm_scores" not in test_output_gen_batch_padded.batch.keys():
                # Stage-skip decorators bypass marked calls: validation must never poison training caches.
                test_output_gen_batch_padded.meta_info["validate"] = True
                # for colocate reward models, we need to sleep rollout model
                # to spare GPU memory for reward model
                if not self.separate:
                    self.checkpoint_manager.sleep_replicas()
                batch_reward = self._compute_reward_colocate(test_output_gen_batch_padded)
                test_output_gen_batch_padded = test_output_gen_batch_padded.union(batch_reward)
                # wake up rollout model
                # replace with wake_up method once supported
                if not self.separate:
                    self.checkpoint_manager.update_weights(self.global_steps)

            # unpad
            test_output_gen_batch = unpad_dataproto(test_output_gen_batch_padded, pad_size=pad_size)

            print("validation generation end")

            # Store generated outputs
            output_images = test_output_gen_batch.batch["responses"]
            sample_outputs.append(output_images)
            sample_previews.extend(previews_from_batch(test_output_gen_batch) or [None] * len(output_images))
            tool_extra = test_output_gen_batch.non_tensor_batch.get("tool_extra_fields")
            sample_audios.extend(_resolve_rollout_media_field(test_output_gen_batch, tool_extra, "audio"))
            sample_audio_sample_rates.extend(
                _resolve_rollout_media_field(test_output_gen_batch, tool_extra, "audio_sample_rate")
            )
            sample_media_kinds.extend(_resolve_rollout_media_field(test_output_gen_batch, tool_extra, "media_kind"))

            test_batch = test_batch.union(test_output_gen_batch)
            test_batch.meta_info["validate"] = True

            # Store original inputs
            input_ids = test_batch.batch["prompts"]
            input_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in input_ids]
            sample_inputs.extend(input_texts)
            sample_uids.extend(test_batch.non_tensor_batch["uid"])

            # evaluate using reward_function
            reward_tensor, reward_extra_info = extract_reward(test_batch)

            scores = reward_tensor.sum(-1).cpu().tolist()
            sample_scores.extend(scores)

            reward_extra_infos_dict["reward"].extend(scores)
            for key, values in reward_extra_info.items():
                if key not in reward_extra_infos_dict:
                    reward_extra_infos_dict[key] = []
                if isinstance(values, np.ndarray):
                    reward_extra_infos_dict[key].extend(values.tolist())
                else:
                    reward_extra_infos_dict[key].extend(values if isinstance(values, list) else [values])

            # collect num_turns of each prompt
            if "__num_turns__" in test_batch.non_tensor_batch:
                sample_turns.append(test_batch.non_tensor_batch["__num_turns__"])

            data_source_lst.append(test_batch.non_tensor_batch.get("data_source", ["unknown"] * reward_tensor.shape[0]))

        sample_outputs = torch.cat(sample_outputs, dim=0)
        self._maybe_log_val_generations(
            inputs=sample_inputs,
            outputs=sample_outputs,
            scores=sample_scores,
            audios=sample_audios,
            audio_sample_rates=sample_audio_sample_rates,
            media_kinds=sample_media_kinds,
            previews=sample_previews,
        )

        # dump generations
        val_data_dir = self.config.trainer.get("validation_data_dir", None)
        if val_data_dir:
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

        for key_info, lst in reward_extra_infos_dict.items():
            assert len(lst) == 0 or len(lst) == len(sample_scores), f"{key_info}: {len(lst)=}, {len(sample_scores)=}"

        data_sources = np.concatenate(data_source_lst, axis=0)
        return self._val_metrics_update(data_sources, sample_uids, reward_extra_infos_dict, sample_turns)

    def _val_metrics_update(
        self,
        data_sources,
        sample_uids,
        reward_extra_infos_dict,
        sample_turns,
        *,
        metric_prefix: str = "val",
    ):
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
                    pfx = f"{metric_sec}/{data_source}/{var_name}/{metric_name}"
                    metric_dict[pfx] = metric_val

        if len(sample_turns) > 0:
            sample_turns = np.concatenate(sample_turns)
            metric_dict[f"{metric_prefix}-aux/num_turns/min"] = sample_turns.min()
            metric_dict[f"{metric_prefix}-aux/num_turns/max"] = sample_turns.max()
            metric_dict[f"{metric_prefix}-aux/num_turns/mean"] = sample_turns.mean()

        return metric_dict

    def init_workers(self):
        """Initialize distributed training workers using Ray backend."""
        actor_rollout_resource_pool = self._init_colocated_workers()
        if self.config.algorithm.sample_source == "offline":
            return
        self._init_online_rollout_stack(actor_rollout_resource_pool)

    @staticmethod
    def _teacher_wg_name(key: str) -> str:
        return f"teacher_{key.replace('/', '_')}"

    def _init_colocated_workers(self):
        """Create Ray pools and colocated actor/ref worker groups (online and offline)."""
        self.resource_pool_manager.create_resource_pool()

        self.resource_pool_to_cls = {pool: {} for pool in self.resource_pool_manager.resource_pool_dict.values()}

        # create actor and rollout (offline uses Role.Actor only; online uses hybrid actor_rollout roles)
        if Role.Actor in self.role_worker_mapping:
            actor_role = Role.Actor
        elif Role.ActorRolloutRef in self.role_worker_mapping:
            actor_role = Role.ActorRolloutRef
        else:
            actor_role = Role.ActorRollout
        if self.hybrid_engine or actor_role == Role.Actor:
            actor_rollout_resource_pool = self.resource_pool_manager.get_resource_pool(actor_role)
            actor_rollout_cls = RayClassWithInitArgs(
                cls=self.role_worker_mapping[actor_role],
                config=self.config.actor_rollout_ref,
                distillation_config=self.config.get("distillation"),
                role=str(actor_role),
            )
            self.resource_pool_to_cls[actor_rollout_resource_pool][str(actor_role)] = actor_rollout_cls
        else:
            raise NotImplementedError

        # create reference policy if needed
        if self.use_reference_policy and Role.RefPolicy in self.role_worker_mapping:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.RefPolicy)
            ref_policy_cls = RayClassWithInitArgs(
                self.role_worker_mapping[Role.RefPolicy],
                config=self.config.actor_rollout_ref,
                role=str(Role.RefPolicy),
            )
            self.resource_pool_to_cls[resource_pool][str(Role.RefPolicy)] = ref_policy_cls

        # create standalone teachers if needed, one sub-pool per teacher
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

        # initialize WorkerGroup
        # NOTE: if you want to use a different resource pool for each role, which can support different parallel size,
        # you should not use `create_colocated_worker_cls`.
        # Instead, directly pass different resource pool to different worker groups.
        # See https://github.com/volcengine/verl/blob/master/examples/ray/tutorial.ipynb for more information.
        all_wg = {}
        wg_kwargs = {}  # Setting up kwargs for RayWorkerGroup
        if OmegaConf.select(self.config.trainer, "ray_wait_register_center_timeout") is not None:
            wg_kwargs["ray_wait_register_center_timeout"] = self.config.trainer.ray_wait_register_center_timeout
        # Forward profiling steps and (when nsys is selected) per-worker Nsight options to the
        # Ray worker group so that workers can be launched under nsys with the right capture range.
        if OmegaConf.select(self.config, "global_profiler.steps") is not None:
            wg_kwargs["profile_steps"] = OmegaConf.select(self.config.global_profiler, "steps")
            if OmegaConf.select(self.config.global_profiler, "tool") == "nsys":
                worker_nsight_options = OmegaConf.select(
                    self.config.global_profiler.global_tool_config.nsys, "worker_nsight_options"
                )
                assert worker_nsight_options is not None, (
                    "global_profiler.global_tool_config.nsys.worker_nsight_options must be set "
                    "when using nsys with global_profiler.steps"
                )
                wg_kwargs["worker_nsight_options"] = OmegaConf.to_container(worker_nsight_options)
        wg_kwargs["device_name"] = self.device_name

        pools = [(pool, class_dict) for pool, class_dict in self.resource_pool_to_cls.items() if class_dict]
        master_port_range = OmegaConf.select(self.config.trainer, "ray_master_port_range")
        port_ranges = worker_group_port_ranges(master_port_range, len(pools))
        for (resource_pool, class_dict), port_range in zip(pools, port_ranges, strict=True):
            if port_range is not None:
                wg_kwargs["master_port_range"] = port_range
            worker_dict_cls = create_colocated_worker_cls(class_dict=class_dict)
            wg_dict = self.ray_worker_group_cls(
                resource_pool=resource_pool,
                ray_cls_with_init=worker_dict_cls,
                **wg_kwargs,
            )
            spawn_wg = wg_dict.spawn(prefix_set=class_dict.keys())
            all_wg.update(spawn_wg)

        if self.use_reference_policy and not self.ref_in_actor:
            if str(Role.RefPolicy) in all_wg:
                self.ref_policy_wg = all_wg[str(Role.RefPolicy)]
                self.ref_policy_wg.init_model()
            else:
                # Model engine: ActorRolloutRefWorker
                assert str(Role.ActorRolloutRef) in all_wg, f"{all_wg.keys()=}"
                self.ref_policy_wg = all_wg[str(Role.ActorRolloutRef)]

        # we should create rollout at the end so that vllm can have a better estimation of kv cache memory
        self.actor_rollout_wg = all_wg[str(actor_role)]
        self.actor_rollout_wg.init_model()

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
            from verl_omni.workers.engine_workers import resolve_teacher_infer_micro_batch_size

            self.teacher_model_manager = DiffusionTeacherManager(
                self.distillation_config,
                self.config.actor_rollout_ref.model,
                teacher_wg,
                infer_micro_batch_size_per_gpu=resolve_teacher_infer_micro_batch_size(self.config.actor_rollout_ref),
            )

        return actor_rollout_resource_pool

    def _init_online_rollout_stack(self, actor_rollout_resource_pool):
        """Initialize rollout, reward, and checkpoint engines (online sampling only)."""
        # create reward loop manager
        from verl_omni.reward_loop import OmniRewardLoopManager

        # initalize reward loop manager
        # reward model (colocate or standalone): get resource_pool
        # no reward model: resource_pool = None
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

        # create async rollout manager and request scheduler
        # Support custom AgentLoopManager via config
        manager_class_fqn = self.config.actor_rollout_ref.rollout.get("agent", {}).get("agent_loop_manager_class")
        if manager_class_fqn:
            AgentLoopManager = load_class_from_fqn(manager_class_fqn, "AgentLoopManager")
        else:
            from verl.experimental.agent_loop import AgentLoopManager

            from verl_omni.agent_loop import DiffusionAgentLoopWorker

            AgentLoopManager.agent_loop_workers_class = ray.remote(DiffusionAgentLoopWorker)

        # infrastructure overview: https://verl.readthedocs.io/en/latest/advance/reward_loop.html#architecture-design
        # agent_reward_loop: streaming reward computation with actor rollout
        # two conditions satisfied: (1) no reward model, or (2) reward model with extra resource pool
        self.enable_agent_reward_loop = streaming_reward_enabled(self.config)

        # if enable_agent_reward_loop, we directly pass reward_loop_workers to agent loop manager
        # to stream reward computation with actor rollout
        reward_loop_worker_handles = (
            self.reward_loop_manager.reward_loop_workers if self.enable_agent_reward_loop else None
        )

        self.llm_server_manager = LLMServerManager.create(
            config=self.config,
            worker_group=None if self.separate else self.actor_rollout_wg,
            rollout_resource_pool=None if self.separate else actor_rollout_resource_pool,
        )
        self.async_rollout_manager = AgentLoopManager.create(
            config=self.config,
            llm_client=self.llm_server_manager.get_client(),
            reward_loop_worker_handles=reward_loop_worker_handles,
        )

        checkpoint_engine_config = omega_conf_to_dataclass(self.config.actor_rollout_ref.rollout.checkpoint_engine)
        self.checkpoint_manager = CheckpointEngineManager(
            config=checkpoint_engine_config,
            actor_wg=self.actor_rollout_wg,
            replicas=self.llm_server_manager.get_replicas(),
        )

        # sleep all replicas to load checkpoint
        if not self.separate:
            self.checkpoint_manager.sleep_replicas()

    def _maybe_save_checkpoint(self, is_last_step: bool, timing_raw: dict) -> None:
        """Save when ``save_freq`` is positive and this step, the period, or ESI requires it."""
        esi_close_to_expiration = should_save_ckpt_esi(
            max_steps_duration=self.max_steps_duration,
            redundant_time=self.config.trainer.esi_redundant_time,
        )
        if self.config.trainer.save_freq > 0 and (
            is_last_step or self.global_steps % self.config.trainer.save_freq == 0 or esi_close_to_expiration
        ):
            if esi_close_to_expiration:
                print("Force saving checkpoint: ESI instance expiration approaching.")
            with marked_timer("save_checkpoint", timing_raw, color="green"):
                self._save_checkpoint()

    def _save_checkpoint(self):
        from verl.utils.fs import local_mkdir_safe

        # path: given_path + `/global_step_{global_steps}` + `/actor`
        local_global_step_folder = os.path.join(
            self.config.trainer.default_local_dir, f"global_step_{self.global_steps}"
        )

        print(f"local_global_step_folder: {local_global_step_folder}")
        actor_local_path = os.path.join(local_global_step_folder, "actor")

        actor_remote_path = (
            None
            if self.config.trainer.default_hdfs_dir is None
            else os.path.join(self.config.trainer.default_hdfs_dir, f"global_step_{self.global_steps}", "actor")
        )

        remove_previous_ckpt_in_save = self.config.trainer.get("remove_previous_ckpt_in_save", False)
        if remove_previous_ckpt_in_save:
            print("Warning: remove_previous_ckpt_in_save is deprecated," + " set max_actor_ckpt_to_keep=1 instead")
        max_actor_ckpt_to_keep = (
            self.config.trainer.get("max_actor_ckpt_to_keep", None) if not remove_previous_ckpt_in_save else 1
        )
        self.actor_rollout_wg.save_checkpoint(
            actor_local_path, actor_remote_path, self.global_steps, max_ckpt_to_keep=max_actor_ckpt_to_keep
        )

        # save dataloader
        local_mkdir_safe(local_global_step_folder)
        dataloader_local_path = os.path.join(local_global_step_folder, "data.pt")
        dataloader_state_dict = self.train_dataloader.state_dict()
        torch.save(dataloader_state_dict, dataloader_local_path)

        # latest checkpointed iteration tracker (for atomic usage)
        if (
            hasattr(self.config.actor_rollout_ref.actor.checkpoint, "async_save")
            and self.config.actor_rollout_ref.actor.checkpoint.async_save
        ) or (
            "async_save" in self.config.actor_rollout_ref.actor.checkpoint
            and self.config.actor_rollout_ref.actor.checkpoint["async_save"]
        ):
            print("skip write latest_checkpointed_iteration.txt when async_save is True")
            return
        local_latest_checkpointed_iteration = os.path.join(
            self.config.trainer.default_local_dir, "latest_checkpointed_iteration.txt"
        )
        with open(local_latest_checkpointed_iteration, "w") as f:
            f.write(str(self.global_steps))

    def _load_checkpoint(self):
        if self.config.trainer.resume_mode == "disable":
            return 0

        # load from hdfs
        if self.config.trainer.default_hdfs_dir is not None:
            raise NotImplementedError("load from hdfs is not implemented yet")
        else:
            checkpoint_folder = self.config.trainer.default_local_dir
            if not os.path.isabs(checkpoint_folder):
                working_dir = os.getcwd()
                checkpoint_folder = os.path.join(working_dir, checkpoint_folder)
            global_step_folder = find_latest_ckpt_path(checkpoint_folder)  # None if no latest

        # find global_step_folder
        if self.config.trainer.resume_mode == "auto":
            if global_step_folder is None:
                print("Training from scratch")
                return 0
        else:
            if self.config.trainer.resume_mode == "resume_path":
                assert isinstance(self.config.trainer.resume_from_path, str), "resume ckpt must be str type"
                assert "global_step_" in self.config.trainer.resume_from_path, (
                    "resume ckpt must specify the global_steps"
                )
                global_step_folder = self.config.trainer.resume_from_path
                if not os.path.isabs(global_step_folder):
                    working_dir = os.getcwd()
                    global_step_folder = os.path.join(working_dir, global_step_folder)
            else:
                raise ValueError(
                    f"Unknown trainer.resume_mode={self.config.trainer.resume_mode!r}. "
                    "Available options: ['disable', 'auto', 'resume_path']."
                )
        print(f"Load from checkpoint folder: {global_step_folder}")
        # set global step
        self.global_steps = int(global_step_folder.split("global_step_")[-1])

        print(f"Setting global step to {self.global_steps}")
        print(f"Resuming from {global_step_folder}")

        actor_path = os.path.join(global_step_folder, "actor")
        # load actor
        self.actor_rollout_wg.load_checkpoint(
            actor_path, del_local_after_load=self.config.trainer.del_local_ckpt_after_load
        )

        # load dataloader,
        dataloader_local_path = os.path.join(global_step_folder, "data.pt")
        if os.path.exists(dataloader_local_path):
            dataloader_state_dict = torch.load(dataloader_local_path, weights_only=False)
            self.train_dataloader.load_state_dict(dataloader_state_dict)
        else:
            print(f"Warning: No dataloader state found at {dataloader_local_path}, will start from scratch")

    @SkipManager.annotate(role="actor_update")
    def _update_actor(self, batch: DataProto) -> DataProto:
        rollout_config = self.config.actor_rollout_ref.rollout
        batch.meta_info["multi_turn"] = rollout_config.multi_turn.enable
        # update actor
        batch_td = _to_diffusion_worker_tensordict(batch)
        # step 2: convert from padding to no-padding
        batch_td = embeds_padding_2_no_padding(batch_td)
        ppo_mini_batch_size = self.config.actor_rollout_ref.actor.ppo_mini_batch_size
        ppo_mini_batch_size = ppo_mini_batch_size * self.config.actor_rollout_ref.rollout.n
        ppo_epochs = self.config.actor_rollout_ref.actor.ppo_epochs
        seed = self.config.actor_rollout_ref.actor.data_loader_seed
        shuffle = self.config.actor_rollout_ref.actor.shuffle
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

        actor_output = self.actor_rollout_wg.update_actor(batch_td)
        actor_output = tu.get(actor_output, "metrics")
        actor_output = rename_dict(actor_output, "actor/")
        if (actor_mfu := actor_output.pop("actor/mfu", None)) is not None:
            actor_output["perf/mfu/actor"] = actor_mfu
        return DataProto.from_single_dict(data={}, meta_info={"metrics": actor_output})

    def _start_profiling(self, do_profile: bool) -> None:
        """Start profiling for all worker groups if profiling is enabled."""
        if not do_profile:
            return

        controller_profile_started = False
        try:
            if self._controller_nsys_profile_enabled:
                if self._controller_nsys_profile_active:
                    raise RuntimeError("Controller Nsight profiling is already active")
                get_platform().profiler_start()
                self._controller_nsys_profile_active = True
                controller_profile_started = True

            self.actor_rollout_wg.start_profile(role="e2e", profile_step=self.global_steps)
            if self.use_reference_policy and not self.ref_in_actor:
                self.ref_policy_wg.start_profile(profile_step=self.global_steps)
            if self.use_teacher_policy and Role.TeacherModel in self.role_worker_mapping:
                for wg in self.teacher_model_manager.teacher_wg.values():
                    wg.start_profile(profile_step=self.global_steps)
        except Exception:
            if controller_profile_started:
                try:
                    get_platform().profiler_stop()
                finally:
                    self._controller_nsys_profile_active = False
            raise

    def _stop_profiling(self, do_profile: bool) -> None:
        """Stop profiling for all worker groups if profiling is enabled."""
        if not do_profile:
            return

        try:
            self.actor_rollout_wg.stop_profile()
            if self.use_reference_policy and not self.ref_in_actor:
                self.ref_policy_wg.stop_profile()
            if self.use_teacher_policy and Role.TeacherModel in self.role_worker_mapping:
                for wg in self.teacher_model_manager.teacher_wg.values():
                    wg.stop_profile()
        finally:
            if self._controller_nsys_profile_active:
                try:
                    get_platform().profiler_stop()
                finally:
                    self._controller_nsys_profile_active = False

    @abstractmethod
    def fit(self):
        """Run the trainer-type-specific training loop."""
        pass


class PolicyGradientRayTrainer(BaseRayDiffusionTrainer):
    """Policy-gradient diffusion trainer for FlowGRPO, MixGRPO, DanceGRPO, GRPO-Guard, etc."""

    @SkipManager.annotate(role="ref_log_prob")
    def _compute_ref_log_prob(self, batch: DataProto) -> DataProto:
        batch_td = _to_diffusion_worker_tensordict(batch)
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
        # gather output
        log_probs = tu.get(output, "log_probs")
        prev_sample_mean = tu.get(output, "prev_sample_mean")
        ref_log_prob = tu.get_tensordict(
            {"ref_log_prob": log_probs.float(), "ref_prev_sample_mean": prev_sample_mean.float()}
        )
        return DataProto.from_tensordict(ref_log_prob)

    @SkipManager.annotate(role="old_log_prob")
    def _compute_old_log_prob(self, batch: DataProto) -> tuple[DataProto, Optional[float]]:
        batch_td = _to_diffusion_worker_tensordict(batch)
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
        old_log_prob_dict = {"old_log_probs": log_probs.float()}
        prev_sample_mean = tu.get(output, "prev_sample_mean")
        if prev_sample_mean is not None:
            old_log_prob_dict["old_prev_sample_mean"] = prev_sample_mean.float()
        old_log_prob = tu.get_tensordict(old_log_prob_dict)
        old_log_prob_mfu = tu.get(output, "metrics").get("mfu")
        return DataProto.from_tensordict(old_log_prob), old_log_prob_mfu

    def fit(self):
        """
        The training loop of FlowGRPO.
        The driver process only need to call the compute functions of the worker group through RPC
        to construct the PPO dataflow.
        The light-weight advantage computation is done on the driver process.
        """
        from omegaconf import OmegaConf
        from verl.utils.tracking import Tracking

        logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )

        self.global_steps = 0

        # load checkpoint and update weights before doing anything
        self._load_checkpoint()
        self.checkpoint_manager.update_weights(self.global_steps)

        current_epoch = self.global_steps // len(self.train_dataloader)

        # perform validation before training
        # currently, we only support validation using the reward_function.
        if self.config.trainer.get("val_before_train", True):
            val_metrics = self._validate()
            assert val_metrics, f"{val_metrics=}"
            pprint(f"Initial validation metrics: {val_metrics}")
            logger.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get("val_only", False):
                return

        # add tqdm
        progress_bar = tqdm(total=self.total_training_steps, initial=self.global_steps, desc="Training Progress")

        # we start from step 1
        self.global_steps += 1
        SkipManager.set_step(self.global_steps)
        last_val_metrics = None
        self.max_steps_duration = 0
        self._nonfinite_grad_streak = 0

        # Profiler step state machine. Mirrors verl/trainer/ppo/ray_trainer.py.
        prev_step_profile = False
        curr_step_profile = (
            self.global_steps in self.config.global_profiler.steps
            if self.config.global_profiler.steps is not None
            else False
        )
        next_step_profile = False

        for epoch in range(current_epoch, self.config.trainer.total_epochs):
            for batch_dict in self.train_dataloader:
                if hasattr(self.actor_rollout_wg, "async_calls_finalize_fn_exec"):
                    self.actor_rollout_wg.async_calls_finalize_fn_exec(blocking=False)
                metrics = {}
                timing_raw = {}

                with marked_timer("start_profile", timing_raw):
                    self._start_profiling(
                        not prev_step_profile and curr_step_profile
                        if self.config.global_profiler.profile_continuous_steps
                        else curr_step_profile
                    )

                batch: DataProto = DataProto.from_single_dict(batch_dict)

                # add uid to batch
                batch.non_tensor_batch["uid"] = np.array(
                    [str(uuid.uuid4()) for _ in range(len(batch.batch))], dtype=object
                )

                gen_batch = self._get_gen_batch(batch)

                # Pass step metadata to rollout before expansion.
                gen_batch.meta_info["global_steps"] = self.global_steps

                # Per-step rollout seed for reproducibility
                rollout_seed_cfg = self.config.actor_rollout_ref.rollout.get("seed")
                if rollout_seed_cfg is not None:
                    gen_batch.meta_info["rollout_seed"] = int(rollout_seed_cfg) + self.global_steps - 1

                gen_batch_output = gen_batch.repeat(
                    repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True
                )
                gen_batch_output.non_tensor_batch["_rollout_seed_global_idx"] = np.arange(
                    len(gen_batch_output), dtype=np.int64
                )

                is_last_step = self.global_steps >= self.total_training_steps
                with marked_timer("step", timing_raw):
                    # generate a batch
                    with marked_timer("gen", timing_raw, color="red"):
                        if curr_step_profile:
                            self.llm_server_manager.start_profile()
                            # streaming reward scores inside the gen window; colocate in the reward phase
                            if self.enable_agent_reward_loop:
                                self.reward_loop_manager.start_profile()
                        gen_batch_output = self.async_rollout_manager.generate_sequences(gen_batch_output)
                        if not self.separate:
                            self.checkpoint_manager.sleep_replicas()
                        if curr_step_profile:
                            self.llm_server_manager.stop_profile()
                            if self.enable_agent_reward_loop:
                                self.reward_loop_manager.stop_profile()

                        timing_raw.update(gen_batch_output.meta_info["timing"])
                        gen_batch_output.meta_info.pop("timing", None)

                    # repeat to align with repeated responses in rollout
                    batch = batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True)
                    batch = batch.union(gen_batch_output)

                    with marked_timer("reward", timing_raw, color="yellow"):
                        # compute reward model score
                        if self.use_rm and "rm_scores" not in batch.batch.keys():
                            if curr_step_profile:
                                self.reward_loop_manager.start_profile()
                            batch_reward = self._compute_reward_colocate(batch)
                            if curr_step_profile:
                                self.reward_loop_manager.stop_profile()
                            batch = batch.union(batch_reward)

                        # extract reward_tensor and reward_extra_infos_dict for training
                        reward_tensor, reward_extra_infos_dict = extract_reward(batch)

                    # Bypass mode: skip old_log_prob recompute (2 policies).
                    # Decoupled mode: recompute old_log_probs as proximal anchor (3 policies).
                    rollout_corr_config = self.config.algorithm.get("rollout_correction", None)
                    bypass_recomputing_logprobs = rollout_corr_config and rollout_corr_config.get("bypass_mode", False)
                    if bypass_recomputing_logprobs:  # Use `rollout_log_probs`
                        apply_bypass_mode_to_diffusion_batch(batch)
                    elif not self.skip_old_log_prob:  # Recompute old_log_probs
                        with marked_timer("old_log_prob", timing_raw, color="blue"):
                            old_log_prob, old_log_prob_mfu = self._compute_old_log_prob(batch)
                            if old_log_prob_mfu is not None:
                                metrics.update({"perf/mfu/actor_infer": old_log_prob_mfu})
                            batch = batch.union(old_log_prob)
                        assert "old_log_probs" in batch.batch, f'"old_log_probs" not in {batch.batch.keys()=}'

                    metrics.update(
                        compute_rollout_corr_metrics_from_batch(
                            batch,
                            bypass_mode=bool(bypass_recomputing_logprobs),
                        )
                    )

                    # Decoupled-mode rollout correction (old vs rollout).
                    # In bypass mode old == rollout, so correction runs per-step in ``diffusion_loss``.
                    if not bypass_recomputing_logprobs and rollout_correction_enabled(rollout_corr_config):
                        with marked_timer("rollout_corr", timing_raw, color="cyan"):
                            batch, rollout_corr_metrics = apply_rollout_correction_to_diffusion_batch(
                                batch, rollout_corr_config
                            )
                            metrics.update(rollout_corr_metrics)

                    if self.use_reference_policy:
                        # compute reference log_prob
                        with marked_timer(str(Role.RefPolicy), timing_raw, color="olive"):
                            ref_log_prob = self._compute_ref_log_prob(batch)
                            batch = batch.union(ref_log_prob)

                    if self.use_teacher_policy:
                        # score the rollout trajectories with the frozen teacher
                        with marked_timer("teacher", timing_raw, color="olive"):
                            batch = batch.union(self.teacher_model_manager.compute_prev_sample_mean(batch))

                    with marked_timer("adv", timing_raw, color="brown"):
                        # we combine with rule-based rm
                        reward_extra_infos_dict: dict[str, list]
                        batch.batch["sample_level_scores"] = reward_tensor

                        if reward_extra_infos_dict:
                            batch.non_tensor_batch.update({k: np.array(v) for k, v in reward_extra_infos_dict.items()})

                        num_timesteps = batch.batch["all_timesteps"].shape[1]
                        batch.batch["sample_level_rewards"] = batch.batch["sample_level_scores"].expand(
                            -1, num_timesteps
                        )

                        # compute advantages, executed on the driver process
                        norm_adv_by_std_in_grpo = self.config.algorithm.get(
                            "norm_adv_by_std_in_grpo", True
                        )  # GRPO adv normalization factor

                        batch = compute_advantage(
                            batch,
                            adv_estimator=self.config.algorithm.adv_estimator,
                            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
                            global_std=self.config.algorithm.global_std,
                            config=self.config.algorithm,
                        )

                    # update actor
                    with marked_timer("update_actor", timing_raw, color="red"):
                        actor_output = self._update_actor(batch)

                    self._maybe_save_checkpoint(is_last_step, timing_raw)

                    # update weights from trainer to rollout
                    with marked_timer("update_weights", timing_raw, color="red"):
                        self.checkpoint_manager.update_weights(self.global_steps)

                    actor_output_metrics = reduce_metrics(actor_output.meta_info["metrics"])
                    metrics.update(actor_output_metrics)

                    # Log rollout generations if enabled
                    rollout_data_dir = self.config.trainer.get("rollout_data_dir", None)
                    save_freq = self.config.trainer.get("rollout_data_save_freq", 1)
                    if rollout_data_dir and save_freq > 0 and self.global_steps % save_freq == 0:
                        self._log_rollout_data(batch, reward_extra_infos_dict, timing_raw, rollout_data_dir)

                # validate
                if self.config.trainer.test_freq > 0 and (
                    is_last_step or self.global_steps % self.config.trainer.test_freq == 0
                ):
                    with marked_timer("testing", timing_raw, color="green"):
                        val_metrics: dict = self._validate()
                        if is_last_step:
                            last_val_metrics = val_metrics
                    metrics.update(val_metrics)

                with marked_timer("stop_profile", timing_raw):
                    next_step_profile = (
                        self.global_steps + 1 in self.config.global_profiler.steps
                        if self.config.global_profiler.steps is not None
                        else False
                    )
                    self._stop_profiling(
                        curr_step_profile and not next_step_profile
                        if self.config.global_profiler.profile_continuous_steps
                        else curr_step_profile
                    )
                    prev_step_profile = curr_step_profile
                    curr_step_profile = next_step_profile

                steps_duration = timing_raw["step"]
                self.max_steps_duration = max(self.max_steps_duration, steps_duration)

                # training metrics
                metrics.update(
                    {
                        "training/global_step": self.global_steps,
                        "training/epoch": epoch,
                    }
                )
                # collect metrics
                metrics.update(compute_data_metrics_diffusion(batch=batch))
                n_gpus = self.resource_pool_manager.get_n_gpus()
                num_images = batch.batch["advantages"].shape[0]
                metrics.update(compute_timing_metrics_diffusion(timing_raw=timing_raw, num_images=num_images))
                metrics.update(compute_throughput_metrics_diffusion(batch=batch, timing_raw=timing_raw, n_gpus=n_gpus))
                metrics.update(compute_reward_extra_metrics_diffusion(reward_extra_infos_dict))
                # compute variance proxy metrics
                gradient_norm = metrics.get("actor/grad_norm", None)
                metrics.update(compute_variance_proxy_metrics(batch=batch, gradient_norm=gradient_norm))
                self._nonfinite_grad_streak = track_nonfinite_grad_streak(self._nonfinite_grad_streak, gradient_norm)
                metrics["train/nonfinite_grad_steps"] = self._nonfinite_grad_streak

                logger.log(data=metrics, step=self.global_steps)

                progress_bar.update(1)
                self.global_steps += 1
                SkipManager.set_step(self.global_steps)

                if is_last_step:
                    if hasattr(self.actor_rollout_wg, "async_calls_finalize_fn_exec"):
                        self.actor_rollout_wg.async_calls_finalize_fn_exec(blocking=True)
                    log_skip_summary(logger, self.global_steps)
                    pprint(f"Final validation metrics: {last_val_metrics}")
                    progress_bar.close()
                    return

                # this is experimental and may be changed/removed in the future
                # in favor of a general-purpose data buffer pool
                if hasattr(self.train_dataset, "on_batch_end"):
                    # The dataset may be changed after each training batch
                    self.train_dataset.on_batch_end(batch=batch)


class DirectPreferenceRayTrainer(BaseRayDiffusionTrainer):
    """Direct-preference diffusion trainer for DPO, DiffusionNFT, AWM, etc."""

    def __init__(
        self,
        config,
        *args,
        **kwargs,
    ):
        super().__init__(config, *args, **kwargs)
        self.is_offline = config.algorithm.get("sample_source", "online") == "offline"
        loss_mode = config.actor_rollout_ref.actor.diffusion_loss.loss_mode
        # DPO needs trainer-side ref noise preds; DiffusionNFT computes ref in the actor engine.
        self.use_reference_policy = need_reference_policy(self.config) or (loss_mode == "dpo")
        self._has_old_adapter = "old" in resolve_lora_config(config.actor_rollout_ref.model).adapters
        if self._has_old_adapter:
            self._validate_old_adapter_config()
        self._loss_fn = get_diffusion_loss_fn(loss_mode)
        self._loss_fn.validate_trainer_config(config)

    def _validate_old_adapter_config(self):
        rollout_cfg = self.config.actor_rollout_ref.rollout
        actor_loss_cfg = self.config.actor_rollout_ref.actor.diffusion_loss
        if rollout_cfg.rollout_adapter != "old":
            raise ValueError("Old-adapter algorithms require actor_rollout_ref.rollout.rollout_adapter=old.")
        if not get_diffusion_loss_fn(actor_loss_cfg.loss_mode).uses_old_adapter:
            raise ValueError(
                "Old-adapter algorithms require an actor_rollout_ref.actor.diffusion_loss.loss_mode that trains "
                f"against the old adapter, got {actor_loss_cfg.loss_mode}."
            )

    def init_workers(self):
        """Initialize actor-only workers for offline, or full stack for online preference training."""
        actor_rollout_resource_pool = self._init_colocated_workers()
        if self.is_offline:
            self.reward_loop_manager = None
            self.llm_server_manager = None
            self.enable_agent_reward_loop = False
            self.checkpoint_manager = NoOpCheckpointManager()
            return
        self._init_online_rollout_stack(actor_rollout_resource_pool)

    def _validate(self):
        if self.is_offline and not hasattr(self, "async_rollout_manager"):
            print("Skipping validation generation because offline rollout is disabled.")
            return {"val/offline/skipped": 1.0}
        return super()._validate()

    @SkipManager.annotate(role="actor_update")
    def _update_actor(self, batch: DataProto) -> DataProto:
        rollout_config = self.config.actor_rollout_ref.rollout
        batch.meta_info["multi_turn"] = rollout_config.multi_turn.enable
        batch_td = _to_diffusion_worker_tensordict(batch)
        batch_td = embeds_padding_2_no_padding(batch_td)
        ppo_mini_batch_size = self.config.actor_rollout_ref.actor.ppo_mini_batch_size
        paired = self.config.algorithm.get("paired_preference", False)
        ppo_mini_batch_size = (
            ppo_mini_batch_size * 2 if paired else ppo_mini_batch_size * self.config.actor_rollout_ref.rollout.n
        )  # direct preference has a pair per prompt
        ppo_epochs = self.config.actor_rollout_ref.actor.ppo_epochs
        seed = self.config.actor_rollout_ref.actor.data_loader_seed
        shuffle = self.config.actor_rollout_ref.actor.shuffle
        loss_mode = OmegaConf.select(self.config, "actor_rollout_ref.actor.diffusion_loss.loss_mode")
        keep_groups = paired or (loss_mode is not None and get_diffusion_loss_fn(loss_mode).requires_whole_groups)
        if keep_groups and shuffle:
            sys_logger.warning(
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

        actor_output = self.actor_rollout_wg.update_actor(batch_td)
        actor_output = tu.get(actor_output, "metrics")
        actor_output = rename_dict(actor_output, "actor/")
        if (actor_mfu := actor_output.pop("actor/mfu", None)) is not None:
            actor_output["perf/mfu/actor"] = actor_mfu
        return DataProto.from_single_dict(data={}, meta_info={"metrics": actor_output})

    @SkipManager.annotate(role="ref_log_prob")
    def _compute_ref_noise_pred(self, batch: DataProto) -> Optional[DataProto]:
        """Reference transformer output and shared flow tensors."""
        batch_td = _to_diffusion_worker_tensordict(batch)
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

    def _prepare_actor_batch(self, batch: DataProto, reward_tensor: torch.Tensor) -> DataProto:
        """Delegate algorithm-specific rollout-to-actor batch preparation."""
        reward_tensor = reward_tensor.squeeze(-1).float() if reward_tensor.ndim > 1 else reward_tensor.float()
        return self._loss_fn.prepare_actor_batch(batch, reward_tensor, self.config)

    def _update_old_policy(self) -> tuple[bool, float, Literal["none", "copy", "ema"]]:
        algo_cfg = self.config.algorithm
        if self.global_steps % algo_cfg.old_policy_update_interval != 0:
            return False, 0.0, "none"

        decay = algo_cfg.old_policy_decay
        if decay is None:
            decay = old_policy_decay(self.global_steps, algo_cfg.old_policy_decay_schedule)

        if decay == 0:
            self.actor_rollout_wg.copy_adapter(source="default", target="old")
            return True, float(decay), "copy"
        else:
            self.actor_rollout_wg.ema_update_adapter(source="default", target="old", decay=decay)
            return True, float(decay), "ema"

    def fit(self):
        """
        Training loop for direct-preference algorithms (DPO, DiffusionNFT, etc.).
        Offline algorithms read pre-computed rewards from the dataset.
        Online algorithms generate rollouts and compute rewards live.
        """
        from omegaconf import OmegaConf
        from verl.utils.tracking import Tracking

        logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )

        self.global_steps = 0

        # load checkpoint and update weights before doing anything
        self._load_checkpoint()
        if self._has_old_adapter:
            self.actor_rollout_wg.copy_adapter(source="default", target="old")
        self.checkpoint_manager.update_weights(self.global_steps)

        current_epoch = self.global_steps // len(self.train_dataloader)

        # perform validation before training
        # currently, we only support validation using the reward_function.
        if self.config.trainer.get("val_before_train", True):
            val_metrics = self._validate()
            assert val_metrics, f"{val_metrics=}"
            pprint(f"Initial validation metrics: {val_metrics}")
            logger.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get("val_only", False):
                return

        # add tqdm
        progress_bar = tqdm(total=self.total_training_steps, initial=self.global_steps, desc="Training Progress")

        # we start from step 1
        self.global_steps += 1
        SkipManager.set_step(self.global_steps)
        last_val_metrics = None
        self.max_steps_duration = 0
        self._nonfinite_grad_streak = 0

        # Profiler step state machine. Mirrors verl/trainer/ppo/ray_trainer.py.
        prev_step_profile = False
        curr_step_profile = (
            self.global_steps in self.config.global_profiler.steps
            if self.config.global_profiler.steps is not None
            else False
        )
        next_step_profile = False

        for epoch in range(current_epoch, self.config.trainer.total_epochs):
            for batch_dict in self.train_dataloader:
                if hasattr(self.actor_rollout_wg, "async_calls_finalize_fn_exec"):
                    self.actor_rollout_wg.async_calls_finalize_fn_exec(blocking=False)
                metrics = {}
                timing_raw = {}

                with marked_timer("start_profile", timing_raw):
                    self._start_profiling(
                        not prev_step_profile and curr_step_profile
                        if self.config.global_profiler.profile_continuous_steps
                        else curr_step_profile
                    )

                batch: DataProto = DataProto.from_single_dict(batch_dict)
                if "uid" not in batch.non_tensor_batch:
                    batch.non_tensor_batch["uid"] = np.array(
                        [str(uuid.uuid4()) for _ in range(len(batch.batch))], dtype=object
                    )

                is_last_step = self.global_steps >= self.total_training_steps
                with marked_timer("step", timing_raw):
                    reward_extra_infos_dict: dict[str, list] = {}

                    if self.is_offline:
                        reward_tensor = batch.batch["sample_level_scores"]

                        with marked_timer("adv", timing_raw, color="brown"):
                            batch.batch["sample_level_scores"] = reward_tensor
                            if reward_extra_infos_dict:
                                batch.non_tensor_batch.update(
                                    {k: np.array(v) for k, v in reward_extra_infos_dict.items()}
                                )

                        batch.batch["sample_level_rewards"] = batch.batch["sample_level_scores"]
                        if self.use_reference_policy:
                            with marked_timer(str(Role.RefPolicy), timing_raw, color="olive"):
                                ref_infer_res = self._compute_ref_noise_pred(batch)
                                if ref_infer_res is not None:
                                    batch = batch.union(ref_infer_res)

                        with marked_timer("update_actor", timing_raw, color="red"):
                            actor_output = self._update_actor(batch)
                    else:
                        gen_batch = self._get_gen_batch(batch)
                        gen_batch.meta_info["global_steps"] = self.global_steps
                        rollout_seed_cfg = self.config.actor_rollout_ref.rollout.get("seed")
                        if rollout_seed_cfg is not None:
                            gen_batch.meta_info["rollout_seed"] = int(rollout_seed_cfg) + self.global_steps - 1

                        gen_batch_output = gen_batch.repeat(
                            repeat_times=self.config.actor_rollout_ref.rollout.n,
                            interleave=True,
                        )
                        gen_batch_output.non_tensor_batch["_rollout_seed_global_idx"] = np.arange(
                            len(gen_batch_output), dtype=np.int64
                        )

                        with marked_timer("gen", timing_raw, color="red"):
                            if curr_step_profile:
                                self.llm_server_manager.start_profile()
                                # streaming reward scores inside the gen window; colocate in the reward phase
                                if self.enable_agent_reward_loop:
                                    self.reward_loop_manager.start_profile()
                            gen_batch_output = self.async_rollout_manager.generate_sequences(gen_batch_output)
                            self.checkpoint_manager.sleep_replicas()
                            if curr_step_profile:
                                self.llm_server_manager.stop_profile()
                                if self.enable_agent_reward_loop:
                                    self.reward_loop_manager.stop_profile()
                            timing_raw.update(gen_batch_output.meta_info["timing"])
                            gen_batch_output.meta_info.pop("timing", None)

                        batch = batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True)
                        batch = batch.union(gen_batch_output)

                        with marked_timer("reward", timing_raw, color="yellow"):
                            if self.use_rm and "rm_scores" not in batch.batch.keys():
                                if curr_step_profile:
                                    self.reward_loop_manager.start_profile()
                                batch_reward = self._compute_reward_colocate(batch)
                                if curr_step_profile:
                                    self.reward_loop_manager.stop_profile()
                                batch = batch.union(batch_reward)
                            reward_tensor, reward_extra_infos_dict = extract_reward(batch)

                        with marked_timer("prepare_actor_batch", timing_raw, color="brown"):
                            batch.batch["sample_level_scores"] = reward_tensor
                            if reward_extra_infos_dict:
                                batch.non_tensor_batch.update(
                                    {k: np.array(v) for k, v in reward_extra_infos_dict.items()}
                                )
                            batch = self._prepare_actor_batch(batch, reward_tensor)

                        batch.batch["sample_level_rewards"] = batch.batch["sample_level_scores"]
                        if self.use_reference_policy:
                            with marked_timer(str(Role.RefPolicy), timing_raw, color="olive"):
                                ref_infer_res = self._compute_ref_noise_pred(batch)
                                if ref_infer_res is not None:
                                    batch = batch.union(ref_infer_res)

                        with marked_timer("update_actor", timing_raw, color="red"):
                            actor_output = self._update_actor(batch)
                            if self._has_old_adapter:
                                metrics.update(compute_old_policy_metrics(self._update_old_policy()))

                    self._maybe_save_checkpoint(is_last_step, timing_raw)

                    # update weights from trainer to rollout
                    with marked_timer("update_weights", timing_raw, color="red"):
                        self.checkpoint_manager.update_weights(self.global_steps)

                    actor_output_metrics = reduce_metrics(actor_output.meta_info["metrics"])
                    metrics.update(actor_output_metrics)

                    # Log rollout generations if enabled
                    rollout_data_dir = self.config.trainer.get("rollout_data_dir", None)
                    save_freq = self.config.trainer.get("rollout_data_save_freq", 1)
                    if (
                        rollout_data_dir
                        and not self.is_offline
                        and save_freq > 0
                        and self.global_steps % save_freq == 0
                    ):
                        self._log_rollout_data(batch, reward_extra_infos_dict, timing_raw, rollout_data_dir)

                # validate
                if self.config.trainer.test_freq > 0 and (
                    is_last_step or self.global_steps % self.config.trainer.test_freq == 0
                ):
                    with marked_timer("testing", timing_raw, color="green"):
                        val_metrics: dict = self._validate()
                        if is_last_step:
                            last_val_metrics = val_metrics
                    metrics.update(val_metrics)

                with marked_timer("stop_profile", timing_raw):
                    next_step_profile = (
                        self.global_steps + 1 in self.config.global_profiler.steps
                        if self.config.global_profiler.steps is not None
                        else False
                    )
                    self._stop_profiling(
                        curr_step_profile and not next_step_profile
                        if self.config.global_profiler.profile_continuous_steps
                        else curr_step_profile
                    )
                    prev_step_profile = curr_step_profile
                    curr_step_profile = next_step_profile

                steps_duration = timing_raw["step"]
                self.max_steps_duration = max(self.max_steps_duration, steps_duration)

                # training metrics
                metrics.update(
                    {
                        "training/global_step": self.global_steps,
                        "training/epoch": epoch,
                    }
                )
                # collect metrics
                metrics.update(compute_data_metrics_diffusion(batch=batch))
                n_gpus = self.resource_pool_manager.get_n_gpus()
                num_images = (
                    batch.batch["advantages"].shape[0]
                    if "advantages" in batch.batch
                    else batch.batch["sample_level_scores"].shape[0]
                )
                metrics.update(compute_timing_metrics_diffusion(timing_raw=timing_raw, num_images=num_images))
                metrics.update(compute_throughput_metrics_diffusion(batch=batch, timing_raw=timing_raw, n_gpus=n_gpus))
                gradient_norm = metrics.get("actor/grad_norm", None)
                if "advantages" in batch.batch:
                    metrics.update(compute_variance_proxy_metrics(batch=batch, gradient_norm=gradient_norm))
                self._nonfinite_grad_streak = track_nonfinite_grad_streak(self._nonfinite_grad_streak, gradient_norm)
                metrics["train/nonfinite_grad_steps"] = self._nonfinite_grad_streak

                logger.log(data=metrics, step=self.global_steps)

                progress_bar.update(1)
                self.global_steps += 1
                SkipManager.set_step(self.global_steps)

                if is_last_step:
                    if hasattr(self.actor_rollout_wg, "async_calls_finalize_fn_exec"):
                        self.actor_rollout_wg.async_calls_finalize_fn_exec(blocking=True)
                    log_skip_summary(logger, self.global_steps)
                    pprint(f"Final validation metrics: {last_val_metrics}")
                    progress_bar.close()
                    return

                # this is experimental and may be changed/removed in the future
                # in favor of a general-purpose data buffer pool
                if hasattr(self.train_dataset, "on_batch_end"):
                    # The dataset may be changed after each training batch
                    self.train_dataset.on_batch_end(batch=batch)


class CompositePolicyGradientRayTrainer(PolicyGradientRayTrainer):
    """Policy-gradient trainer that updates an autoregressive text encoder and a diffusion DiT.

    It samples ``rollout.m`` AR traces per prompt and ``rollout.n`` images per
    trace, then applies policy-gradient loss to the AR and to the DiT respectively.
    The composite engine alternates those stages on one worker.

    With ``actor_rollout_ref.model.freeze_diffusion=true``, DiT old_log_prob /
    policy-gradient update are skipped (images are still rolled out for AR
    rewards). ``CompositeFSDPEngine`` reads the same flag, skips building the
    DiT training engine, and keeps the stage fixed on AR.

    A reference model or teacher is not supported in this trainer.
    """

    def __init__(self, config, *args, **kwargs):
        """Preserve the configured AR trace count and reject unsupported policies."""
        super().__init__(config, *args, **kwargs)

        if self.use_reference_policy or self.use_teacher_policy:
            raise ValueError("Composite trainer does not support a reference model or teacher yet.")

        self.freeze_diffusion = bool(
            OmegaConf.select(config, "actor_rollout_ref.model.freeze_diffusion", default=False)
        )
        if self.skip_old_log_prob:
            # Base trainer logs a full old_log_prob skip; AR still recomputes for the AR update.
            sys_logger.info(
                "The DiT loss reads no log-probs; skipping DiT old_log_prob only "
                "(AR old_log_prob still runs for the AR update)."
            )

    def _builtin_agent_loop_manager(self):
        """Return the agent loop that emits one AR trace and its diffusion samples."""
        from verl_omni.agent_loop.composite_agent_loop import CompositeAgentLoopManager

        return CompositeAgentLoopManager

    @SkipManager.annotate(role="old_log_prob")
    def _compute_ar_old_log_prob(self, batch: DataProto) -> tuple[DataProto, Optional[float]]:
        from verl.workers.utils.padding import left_right_2_no_padding, no_padding_2_padding

        # TODO: remove step 1, 2, 4 after we make the whole training tensordict and padding free
        # step 1: convert dataproto to tensordict.
        batch_td = batch.to_tensordict()
        # step 2: convert from padding to nopadding
        batch_td = left_right_2_no_padding(batch_td)
        # step 3: add meta info
        tu.assign_non_tensor(
            batch_td,
            calculate_entropy=True,
            compute_loss=False,
            temperature=self.config.actor_rollout_ref.rollout.ar.temperature,
        )
        output = self.actor_rollout_wg.infer_actor_batch(batch_td)
        # gather output
        entropy = tu.get(output, "entropy")
        log_probs = tu.get(output, "log_probs")
        old_log_prob_mfu = tu.get(output, "metrics")["mfu"]
        # step 4. No padding to padding
        entropy = no_padding_2_padding(entropy, batch_td)
        log_probs = no_padding_2_padding(log_probs, batch_td)
        # step 5: rebuild a tensordict and convert to dataproto
        result = {"old_log_probs": log_probs.float(), "entropys": entropy.float()}
        old_log_prob = tu.get_tensordict(result)
        old_log_prob = DataProto.from_tensordict(old_log_prob)
        return old_log_prob, old_log_prob_mfu

    def _extract_ar_reward_tensor(self, batch_reward: Any, ar_batch: DataProto, avg_size: int) -> Any:
        if "rm_scores" not in ar_batch.batch.keys():
            # A dedicated ``ar`` term (weight 0) is averaged and removed from the diffusion
            # metrics. Without it, the AR advantage is the mean of the combined reward and
            # the per-sample diffusion metrics stay in place.
            detach_from_diffusion = "reward/ar" in batch_reward.non_tensor_batch
            reward_key = "reward/ar" if detach_from_diffusion else "reward/combined"
            assert reward_key in batch_reward.non_tensor_batch.keys(), (
                "AR reward needs reward/ar, or reward/combined when no separate AR term is configured"
            )

            reward_scores = batch_reward.non_tensor_batch[reward_key]
            if detach_from_diffusion:
                batch_reward.non_tensor_batch.pop(reward_key)

            # compute average score for each raw-refined prompt pairs
            num_rewards = ar_batch.batch["responses"].shape[0]
            assert (reward_scores.ndim == 1) and (num_rewards * avg_size == reward_scores.shape[0]), (
                f"reward_scores shape: {reward_scores.shape}, num_rewards: {num_rewards}, avg_size: {avg_size}"
            )
            reward_mean = reward_scores.reshape(num_rewards, avg_size, 1).mean(axis=1)
            ar_batch.batch["rm_scores"] = torch.from_numpy(reward_mean).float()
            ar_batch.non_tensor_batch[reward_key] = reward_mean

            if detach_from_diffusion:
                batch_reward.meta_info["reward_extra_keys"].remove(reward_key)
            all_reward_keys = list(batch_reward.meta_info["reward_extra_keys"])
            reward_extra_keys = [reward_key]
            sub_prefix = f"{reward_key}/" if detach_from_diffusion else "reward/"
            for key in all_reward_keys:
                if key.startswith(sub_prefix):
                    sub_scores = batch_reward.non_tensor_batch[key]
                    if detach_from_diffusion:
                        batch_reward.non_tensor_batch.pop(key)
                        batch_reward.meta_info["reward_extra_keys"].remove(key)
                    is_number = sub_scores.size > 0 and isinstance(sub_scores.flat[0], np.number)
                    if is_number:
                        if sub_scores.ndim == 1:
                            sub_scores = sub_scores.reshape(-1, 1)
                        sub_reward = sub_scores.reshape(num_rewards, avg_size, sub_scores.shape[1]).mean(axis=1)
                    else:
                        sub_reward = sub_scores[::avg_size]
                    ar_batch.non_tensor_batch[key] = sub_reward
                    reward_extra_keys.append(key)
            ar_batch.meta_info["reward_extra_keys"] = reward_extra_keys

    @SkipManager.annotate(role="actor_update")
    def _update_ar_actor(self, batch: DataProto) -> DataProto:
        from verl.workers.utils.padding import left_right_2_no_padding

        rollout_config = self.config.actor_rollout_ref.rollout
        batch.meta_info["multi_turn"] = rollout_config.multi_turn.enable
        batch.meta_info["temperature"] = rollout_config.ar.temperature
        # update actor
        batch_td = batch.to_tensordict()
        # step 2: convert from padding to no-padding
        batch_td = left_right_2_no_padding(batch_td)
        calculate_entropy = self.config.actor_rollout_ref.actor.ar.calculate_entropy or (
            self.config.actor_rollout_ref.actor.ar.entropy_coeff != 0.0
        )
        ppo_mini_batch_size = self.config.actor_rollout_ref.actor.ppo_mini_batch_size
        ppo_mini_batch_size = ppo_mini_batch_size * self.config.actor_rollout_ref.rollout.m
        ppo_epochs = self.config.actor_rollout_ref.actor.ppo_epochs
        seed = self.config.actor_rollout_ref.actor.data_loader_seed
        shuffle = self.config.actor_rollout_ref.actor.shuffle
        tu.assign_non_tensor(
            batch_td,
            calculate_entropy=calculate_entropy,
            global_batch_size=ppo_mini_batch_size,
            mini_batch_size=ppo_mini_batch_size,
            epochs=ppo_epochs,
            seed=seed,
            dataloader_kwargs={"shuffle": shuffle},
            compute_loss=True,
        )
        actor_output = self.actor_rollout_wg.update_actor(batch_td)
        actor_output = tu.get(actor_output, "metrics")
        actor_output = rename_dict(actor_output, "actor/ar/")
        # modify key name
        actor_output["perf/ar/mfu/actor"] = actor_output.pop("actor/ar/mfu")
        actor_output = DataProto.from_single_dict(data={}, meta_info={"metrics": actor_output})

        return actor_output

    def _maybe_log_ar_val_generations(self, inputs, previews, ar_inputs, ar_outputs, ar_scores):
        generations_to_log = self.config.trainer.log_val_generations
        if generations_to_log == 0 or len(inputs) == 0:
            return
        if validate_previews(previews, len(inputs)) == []:
            return

        samples = list(zip(ar_inputs, ar_outputs, ar_scores, strict=True))
        samples.sort(key=lambda x: x[0])
        rng = np.random.RandomState(42)
        rng.shuffle(samples)
        samples = samples[:generations_to_log]

        ar_logger = self.config.trainer.logger.copy()
        if "wandb" in ar_logger:
            from verl_omni.utils.tracking import log_ar_generations_to_wandb

            ar_logger.remove("wandb")  # table set output as wandb image already
            log_ar_generations_to_wandb(self.validation_generations_logger, samples, self.global_steps)
        if "swanlab" in ar_logger:
            from verl_omni.utils.tracking import log_ar_generations_to_swanlab

            ar_logger.remove("swanlab")  # "val-generations" table set output as media already
            log_ar_generations_to_swanlab(self.validation_generations_logger, samples, self.global_steps)

        self.validation_generations_logger.log(ar_logger, samples, self.global_steps)  # other loggers

    def _dump_ar_generations(self, inputs, outputs, gts, scores, reward_extra_infos_dict, dump_path, max_samples=None):
        """Dump AR validation samples as JSONL under ``{dump_path}/ar``."""
        from verl.trainer.ppo.ray_trainer import RayPPOTrainer

        n_full = len(inputs)
        n = n_full if max_samples is None else min(max_samples, n_full)
        if n != n_full:
            inputs = list(inputs)[:n]
            outputs = list(outputs)[:n]
            gts = list(gts)[:n]
            scores = list(scores)[:n]
            reward_extra_infos_dict = {
                key: list(values)[:n] if len(values) == n_full else values
                for key, values in reward_extra_infos_dict.items()
            }

        dump_path = os.path.join(dump_path, "ar")
        RayPPOTrainer._write_generations(
            inputs,
            outputs,
            gts,
            scores,
            reward_extra_infos_dict,
            dump_path,
            self.global_steps,
        )

    def _validate(self):
        data_source_lst = []
        reward_extra_infos_dict: dict[str, list] = defaultdict(list)
        ar_data_source_lst = []
        ar_reward_extra_infos_dict: dict[str, list] = defaultdict(list)

        sample_inputs = []
        sample_outputs = []
        sample_audios = []
        sample_audio_sample_rates = []
        sample_media_kinds = []
        sample_previews = []
        sample_gts = []
        sample_scores = []
        sample_turns = []
        sample_uids = []
        ar_sample_inputs = []
        ar_sample_outputs = []
        ar_sample_gts = []
        ar_sample_scores = []
        ar_sample_turns = []
        ar_sample_uids = []

        rollout_cfg = self.config.actor_rollout_ref.rollout
        val_n = rollout_cfg.val_kwargs.n
        val_m = rollout_cfg.val_kwargs.m

        for test_data in self.val_dataloader:
            test_batch = DataProto.from_single_dict(test_data)

            if "uid" not in test_batch.non_tensor_batch:
                test_batch.non_tensor_batch["uid"] = np.array(
                    [str(uuid.uuid4()) for _ in range(len(test_batch.batch))], dtype=object
                )

            # One AR trace group, then ``val_n`` images per trace for the diffusion metrics.
            num_prompts = len(test_batch)
            test_batch = test_batch.repeat(repeat_times=val_m, interleave=True)
            test_batch.non_tensor_batch["_val_repeat_idx"] = np.tile(np.arange(val_m, dtype=np.int64), num_prompts)
            ar_sample_gts.extend(
                [item.non_tensor_batch.get("reward_model", {}).get("ground_truth", None) for item in test_batch]
            )
            ground_truths = [
                item.non_tensor_batch.get("reward_model", {}).get("ground_truth", None)
                for item in test_batch.repeat(repeat_times=val_n, interleave=True)
            ]
            sample_gts.extend(ground_truths)

            test_gen_batch = self._get_gen_batch(test_batch)
            test_gen_batch.meta_info = {
                "recompute_log_prob": False,
                "validate": True,
                "global_steps": self.global_steps,
            }
            print(f"test_gen_batch meta info: {test_gen_batch.meta_info}")

            size_divisor = rollout_cfg.agent.num_workers
            test_gen_batch_padded, pad_size = pad_dataproto_to_divisor(test_gen_batch, size_divisor)
            ar_output_gen_batch_padded, test_output_gen_batch_padded = self.async_rollout_manager.generate_sequences(
                test_gen_batch_padded
            )

            if self.use_rm and "rm_scores" not in test_output_gen_batch_padded.batch.keys():
                # Stage-skip decorators bypass marked calls: validation must never poison training caches.
                test_output_gen_batch_padded.meta_info["validate"] = True
                # for colocate reward models, we need to sleep rollout model
                # to spare GPU memory for reward model
                if not self.separate:
                    self.checkpoint_manager.sleep_replicas()
                batch_reward = self._compute_reward_colocate(test_output_gen_batch_padded)
                self._extract_ar_reward_tensor(batch_reward, ar_output_gen_batch_padded, avg_size=val_n)
                test_output_gen_batch_padded = test_output_gen_batch_padded.union(batch_reward)
                # wake up rollout model
                # replace with wake_up method once supported
                if not self.separate:
                    self.checkpoint_manager.update_weights(self.global_steps)

            ar_output_gen_batch = unpad_dataproto(ar_output_gen_batch_padded, pad_size=pad_size)
            test_output_gen_batch = unpad_dataproto(test_output_gen_batch_padded, pad_size=pad_size * val_n)

            print("validation generation end")

            output_images = test_output_gen_batch.batch["responses"]
            sample_outputs.append(output_images)
            sample_previews.extend(previews_from_batch(test_output_gen_batch) or [None] * len(output_images))
            tool_extra = test_output_gen_batch.non_tensor_batch.get("tool_extra_fields")
            sample_audios.extend(_resolve_rollout_media_field(test_output_gen_batch, tool_extra, "audio"))
            sample_audio_sample_rates.extend(
                _resolve_rollout_media_field(test_output_gen_batch, tool_extra, "audio_sample_rate")
            )
            sample_media_kinds.extend(_resolve_rollout_media_field(test_output_gen_batch, tool_extra, "media_kind"))

            # copy batch
            ar_test_batch = DataProto(
                batch=test_batch.batch.copy(),
                non_tensor_batch=test_batch.non_tensor_batch.copy(),
                meta_info=test_batch.meta_info.copy(),
            )
            ar_batch = ar_test_batch.union(ar_output_gen_batch)
            ar_batch.meta_info["validate"] = True
            test_batch = test_batch.repeat(repeat_times=val_n, interleave=True)
            test_batch = test_batch.union(test_output_gen_batch)
            test_batch.meta_info["validate"] = True

            input_ids = test_batch.batch["prompts"]
            input_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in input_ids]
            sample_inputs.extend(input_texts)
            sample_uids.extend(test_batch.non_tensor_batch["uid"])

            reward_tensor, reward_extra_info = extract_reward(test_batch)
            scores = reward_tensor.sum(-1).cpu().tolist()
            sample_scores.extend(scores)
            reward_extra_infos_dict["reward"].extend(scores)
            for key, values in reward_extra_info.items():
                if key not in reward_extra_infos_dict:
                    reward_extra_infos_dict[key] = []
                if isinstance(values, np.ndarray):
                    reward_extra_infos_dict[key].extend(values.tolist())
                else:
                    reward_extra_infos_dict[key].extend(values if isinstance(values, list) else [values])

            if "__num_turns__" in test_batch.non_tensor_batch:
                sample_turns.append(test_batch.non_tensor_batch["__num_turns__"])
            data_source_lst.append(test_batch.non_tensor_batch.get("data_source", ["unknown"] * reward_tensor.shape[0]))

            # AR part
            # store generated outputs
            ar_sample_outputs.extend(ar_batch.non_tensor_batch["text_encoder_responses"].tolist())
            ar_input_ids = ar_batch.batch["prompts"]
            ar_input_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in ar_input_ids]
            ar_sample_inputs.extend(ar_input_texts)
            ar_sample_uids.extend(ar_batch.non_tensor_batch["uid"])

            # evaluate using reward_function
            ar_reward_tensor, ar_reward_extra_info = extract_reward(ar_batch)
            ar_scores = ar_reward_tensor.sum(-1).cpu().tolist()
            ar_sample_scores.extend(ar_scores)
            ar_reward_extra_infos_dict["reward"].extend(ar_scores)
            for key, values in ar_reward_extra_info.items():
                if key not in ar_reward_extra_infos_dict:
                    ar_reward_extra_infos_dict[key] = []
                if isinstance(values, np.ndarray):
                    ar_reward_extra_infos_dict[key].extend(values.tolist())
                else:
                    ar_reward_extra_infos_dict[key].extend(values if isinstance(values, list) else [values])

            if "__num_turns__" in ar_batch.non_tensor_batch:
                ar_sample_turns.append(ar_batch.non_tensor_batch["__num_turns__"])
            ar_data_source_lst.append(
                ar_batch.non_tensor_batch.get("data_source", ["unknown"] * ar_reward_tensor.shape[0])
            )

        sample_outputs = torch.cat(sample_outputs, dim=0)
        self._maybe_log_val_generations(
            inputs=sample_inputs,
            outputs=sample_outputs,
            scores=sample_scores,
            audios=sample_audios,
            audio_sample_rates=sample_audio_sample_rates,
            media_kinds=sample_media_kinds,
            previews=sample_previews,
        )
        self._maybe_log_ar_val_generations(
            sample_inputs, sample_previews, ar_sample_inputs, ar_sample_outputs, ar_sample_scores
        )
        val_data_dir = self.config.trainer.get("validation_data_dir", None)
        if val_data_dir:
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
            self._dump_ar_generations(
                inputs=ar_sample_inputs,
                outputs=ar_sample_outputs,
                gts=ar_sample_gts,
                scores=ar_sample_scores,
                reward_extra_infos_dict=ar_reward_extra_infos_dict,
                dump_path=val_data_dir,
                max_samples=self.config.trainer.get("validation_data_max_samples", None),
            )

        for key_info, lst in reward_extra_infos_dict.items():
            assert len(lst) == 0 or len(lst) == len(sample_scores), f"{key_info}: {len(lst)=}, {len(sample_scores)=}"

        data_sources = np.concatenate(data_source_lst, axis=0)
        metric_dict = self._val_metrics_update(data_sources, sample_uids, reward_extra_infos_dict, sample_turns)

        for key_info, lst in ar_reward_extra_infos_dict.items():
            assert len(lst) == 0 or len(lst) == len(ar_sample_uids), (
                f"ar {key_info}: {len(lst)=}, {len(ar_sample_uids)=}"
            )
        ar_data_sources = np.concatenate(ar_data_source_lst, axis=0)
        metric_dict.update(
            self._val_metrics_update(
                ar_data_sources,
                ar_sample_uids,
                ar_reward_extra_infos_dict,
                ar_sample_turns,
                metric_prefix="val-ar",
            )
        )
        return metric_dict

    def fit(self):
        """Run joint training: AR and diffusion policy gradient in one step.

        AR and DiT may return batches with different batch sizes and shapes.
        When ``freeze_diffusion`` is set, only the AR policy is updated.
        """
        from omegaconf import OmegaConf
        from verl.utils.tracking import Tracking

        logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )

        self.global_steps = 0

        # load checkpoint and update weights before doing anything
        self._load_checkpoint()
        self.checkpoint_manager.update_weights(self.global_steps)

        current_epoch = self.global_steps // len(self.train_dataloader)

        # perform validation before training
        # currently, we only support validation using the reward_function.
        if self.config.trainer.get("val_before_train", True):
            val_metrics = self._validate()
            assert val_metrics, f"{val_metrics=}"
            pprint(f"Initial validation metrics: {val_metrics}")
            logger.log(data=val_metrics, step=self.global_steps)
            if self.config.trainer.get("val_only", False):
                return

        # add tqdm
        progress_bar = tqdm(total=self.total_training_steps, initial=self.global_steps, desc="Training Progress")

        # we start from step 1
        self.global_steps += 1
        SkipManager.set_step(self.global_steps)
        last_val_metrics = None
        self.max_steps_duration = 0
        self._nonfinite_grad_streak = 0

        # Profiler step state machine. Mirrors verl/trainer/ppo/ray_trainer.py.
        prev_step_profile = False
        curr_step_profile = (
            self.global_steps in self.config.global_profiler.steps
            if self.config.global_profiler.steps is not None
            else False
        )
        next_step_profile = False

        for epoch in range(current_epoch, self.config.trainer.total_epochs):
            for batch_dict in self.train_dataloader:
                if hasattr(self.actor_rollout_wg, "async_calls_finalize_fn_exec"):
                    self.actor_rollout_wg.async_calls_finalize_fn_exec(blocking=False)
                metrics = {}
                timing_raw = {}

                with marked_timer("start_profile", timing_raw):
                    self._start_profiling(
                        not prev_step_profile and curr_step_profile
                        if self.config.global_profiler.profile_continuous_steps
                        else curr_step_profile
                    )

                batch: DataProto = DataProto.from_single_dict(batch_dict)

                # add uid to batch
                batch.non_tensor_batch["uid"] = np.array(
                    [str(uuid.uuid4()) for _ in range(len(batch.batch))], dtype=object
                )

                gen_batch = self._get_gen_batch(batch)

                # Pass step metadata to rollout before expansion.
                gen_batch.meta_info["global_steps"] = self.global_steps

                # Per-step rollout seed for reproducibility
                rollout_seed_cfg = self.config.actor_rollout_ref.rollout.get("seed")
                if rollout_seed_cfg is not None:
                    gen_batch.meta_info["rollout_seed"] = int(rollout_seed_cfg) + self.global_steps - 1

                rollout_m = self.config.actor_rollout_ref.rollout.m
                rollout_n = self.config.actor_rollout_ref.rollout.n
                gen_batch_for_rollout = gen_batch.repeat(repeat_times=rollout_m, interleave=True)
                gen_batch_for_rollout.non_tensor_batch["_rollout_seed_global_idx"] = np.arange(
                    len(gen_batch_for_rollout), dtype=np.int64
                )

                is_last_step = self.global_steps >= self.total_training_steps
                with marked_timer("step", timing_raw):
                    # generate a batch
                    with marked_timer("gen", timing_raw, color="red"):
                        if curr_step_profile:
                            self.llm_server_manager.start_profile()
                            # streaming reward scores inside the gen window; colocate in the reward phase
                            if self.enable_agent_reward_loop:
                                self.reward_loop_manager.start_profile()
                        ar_gen_batch_output, gen_batch_output = self.async_rollout_manager.generate_sequences(
                            gen_batch_for_rollout
                        )
                        if not self.separate:
                            self.checkpoint_manager.sleep_replicas()
                        if curr_step_profile:
                            self.llm_server_manager.stop_profile()
                            if self.enable_agent_reward_loop:
                                self.reward_loop_manager.stop_profile()

                        timing_raw.update(gen_batch_output.meta_info["timing"])
                        gen_batch_output.meta_info.pop("timing", None)

                    batch = batch.repeat(repeat_times=rollout_m, interleave=True)
                    # copy batch
                    ar_batch = DataProto(
                        batch=batch.batch.copy(),
                        non_tensor_batch=batch.non_tensor_batch.copy(),
                        meta_info=batch.meta_info.copy(),
                    )
                    ar_batch = ar_batch.union(ar_gen_batch_output)
                    if rollout_n > 1:
                        batch = batch.repeat(repeat_times=rollout_n, interleave=True)
                    batch = batch.union(gen_batch_output)

                    with marked_timer("reward", timing_raw, color="yellow"):
                        # compute reward model score
                        if self.use_rm and "rm_scores" not in batch.batch.keys():
                            if curr_step_profile:
                                self.reward_loop_manager.start_profile()
                            batch_reward = self._compute_reward_colocate(batch)
                            if curr_step_profile:
                                self.reward_loop_manager.stop_profile()
                            self._extract_ar_reward_tensor(batch_reward, ar_batch, avg_size=rollout_n)
                            batch = batch.union(batch_reward)

                        # extract reward_tensor and reward_extra_infos_dict for training
                        reward_tensor, reward_extra_infos_dict = extract_reward(batch)
                        ar_reward_tensor, ar_reward_extra_infos_dict = extract_reward(ar_batch)

                    # Bypass mode: skip old_log_prob recompute (2 policies).
                    # Decoupled mode: recompute old_log_probs as proximal anchor (3 policies).
                    rollout_corr_config = self.config.algorithm.get("rollout_correction", None)
                    bypass_recomputing_logprobs = rollout_corr_config and rollout_corr_config.get("bypass_mode", False)
                    if bypass_recomputing_logprobs:  # Use `rollout_log_probs`
                        ar_batch.batch["old_log_probs"] = ar_batch.batch["rollout_ar_log_probs"]
                        if not self.freeze_diffusion:
                            apply_bypass_mode_to_diffusion_batch(batch)
                    else:
                        # AR always needs old_log_probs for the AR update.
                        with marked_timer("old_log_prob", timing_raw, color="blue"):
                            ar_old_log_prob, ar_old_log_prob_mfu = self._compute_ar_old_log_prob(ar_batch)
                            if ar_old_log_prob_mfu is not None:
                                metrics.update({"perf/ar/mfu/actor_infer": ar_old_log_prob_mfu})
                            ar_batch = ar_batch.union(ar_old_log_prob)
                            if not self.freeze_diffusion and not self.skip_old_log_prob:
                                old_log_prob, old_log_prob_mfu = self._compute_old_log_prob(batch)
                                if old_log_prob_mfu is not None:
                                    metrics.update({"perf/mfu/actor_infer": old_log_prob_mfu})
                                batch = batch.union(old_log_prob)

                    assert "old_log_probs" in ar_batch.batch, f'"old_log_probs" not in {ar_batch.batch.keys()=}'
                    if not self.freeze_diffusion and not self.skip_old_log_prob:
                        assert "old_log_probs" in batch.batch, f'"old_log_probs" not in {batch.batch.keys()=}'

                    # TODO: add AR rollout correction metrics computation
                    if not self.freeze_diffusion:
                        metrics.update(
                            compute_rollout_corr_metrics_from_batch(
                                batch,
                                bypass_mode=bool(bypass_recomputing_logprobs),
                            )
                        )

                    # Decoupled-mode rollout correction (old vs rollout).
                    # In bypass mode old == rollout, so correction runs per-step in ``diffusion_loss``.
                    if (
                        not self.freeze_diffusion
                        and not bypass_recomputing_logprobs
                        and rollout_correction_enabled(rollout_corr_config)
                    ):
                        with marked_timer("rollout_corr", timing_raw, color="cyan"):
                            batch, rollout_corr_metrics = apply_rollout_correction_to_diffusion_batch(
                                batch, rollout_corr_config
                            )
                            metrics.update(rollout_corr_metrics)

                    with marked_timer("adv", timing_raw, color="brown"):
                        # we combine with rule-based rm
                        reward_extra_infos_dict: dict[str, list]
                        batch.batch["sample_level_scores"] = reward_tensor

                        if reward_extra_infos_dict:
                            batch.non_tensor_batch.update({k: np.array(v) for k, v in reward_extra_infos_dict.items()})

                        num_timesteps = batch.batch["all_timesteps"].shape[1]
                        batch.batch["sample_level_rewards"] = batch.batch["sample_level_scores"].expand(
                            -1, num_timesteps
                        )

                        # compute advantages, executed on the driver process
                        norm_adv_by_std_in_grpo = self.config.algorithm.get(
                            "norm_adv_by_std_in_grpo", True
                        )  # GRPO adv normalization factor

                        if not self.freeze_diffusion:
                            batch = compute_advantage(
                                batch,
                                adv_estimator=self.config.algorithm.adv_estimator,
                                norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
                                global_std=self.config.algorithm.global_std,
                                config=self.config.algorithm,
                            )

                        # One scalar per trace. Repeating it across response tokens before
                        # the group std counts each reward once per token, including pads.
                        ar_scores = ar_reward_tensor
                        if ar_scores.ndim == 1:
                            ar_scores = ar_scores.unsqueeze(-1)  # (batch, 1)
                        ar_batch.batch["sample_level_scores"] = ar_scores
                        ar_batch.batch["sample_level_rewards"] = ar_scores
                        if ar_reward_extra_infos_dict:
                            ar_batch.non_tensor_batch.update(
                                {k: np.array(v) for k, v in ar_reward_extra_infos_dict.items()}
                            )
                        ar_batch = compute_advantage(
                            ar_batch,
                            adv_estimator=self.config.algorithm.adv_estimator,
                            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
                            global_std=self.config.algorithm.global_std,
                            config=self.config.algorithm,
                        )
                        response_length = ar_batch.batch["old_log_probs"].shape[1]
                        ar_batch.batch["advantages"] = (
                            ar_batch.batch["advantages"].expand(-1, response_length).contiguous()
                        )
                        ar_batch.batch["returns"] = ar_batch.batch["returns"].expand(-1, response_length).contiguous()

                    # update actor
                    with marked_timer("update_actor", timing_raw, color="red"):
                        ar_actor_output = self._update_ar_actor(ar_batch)
                        if self.freeze_diffusion:
                            # Composite engine stays on AR when freeze_diffusion is set.
                            actor_output = DataProto.from_single_dict(data={}, meta_info={"metrics": {}})
                        else:
                            actor_output = self._update_actor(batch)

                    self._maybe_save_checkpoint(is_last_step, timing_raw)

                    # update weights from trainer to rollout
                    with marked_timer("update_weights", timing_raw, color="red"):
                        self.checkpoint_manager.update_weights(self.global_steps)

                    actor_output_metrics = reduce_metrics(actor_output.meta_info["metrics"])
                    metrics.update(actor_output_metrics)
                    ar_actor_output_metrics = reduce_metrics(ar_actor_output.meta_info["metrics"])
                    metrics.update(ar_actor_output_metrics)

                    # Log rollout generations if enabled
                    rollout_data_dir = self.config.trainer.get("rollout_data_dir", None)
                    save_freq = self.config.trainer.get("rollout_data_save_freq", 1)
                    if rollout_data_dir and save_freq > 0 and self.global_steps % save_freq == 0:
                        self._log_rollout_data(batch, reward_extra_infos_dict, timing_raw, rollout_data_dir)

                # validate
                if self.config.trainer.test_freq > 0 and (
                    is_last_step or self.global_steps % self.config.trainer.test_freq == 0
                ):
                    with marked_timer("testing", timing_raw, color="green"):
                        val_metrics: dict = self._validate()
                        if is_last_step:
                            last_val_metrics = val_metrics
                    metrics.update(val_metrics)

                with marked_timer("stop_profile", timing_raw):
                    next_step_profile = (
                        self.global_steps + 1 in self.config.global_profiler.steps
                        if self.config.global_profiler.steps is not None
                        else False
                    )
                    self._stop_profiling(
                        curr_step_profile and not next_step_profile
                        if self.config.global_profiler.profile_continuous_steps
                        else curr_step_profile
                    )
                    prev_step_profile = curr_step_profile
                    curr_step_profile = next_step_profile

                steps_duration = timing_raw["step"]
                self.max_steps_duration = max(self.max_steps_duration, steps_duration)

                # training metrics
                metrics.update(
                    {
                        "training/global_step": self.global_steps,
                        "training/epoch": epoch,
                    }
                )
                # collect metrics
                metrics.update(compute_data_metrics_diffusion(batch=batch))
                n_gpus = self.resource_pool_manager.get_n_gpus()
                num_images = batch.batch["sample_level_rewards"].shape[0]
                metrics.update(compute_timing_metrics_diffusion(timing_raw=timing_raw, num_images=num_images))
                metrics.update(compute_throughput_metrics_diffusion(batch=batch, timing_raw=timing_raw, n_gpus=n_gpus))
                metrics.update(compute_reward_extra_metrics_diffusion(reward_extra_infos_dict))
                # compute variance proxy metrics (DiT PG only)
                if not self.freeze_diffusion:
                    gradient_norm = metrics.get("actor/grad_norm", None)
                    metrics.update(compute_variance_proxy_metrics(batch=batch, gradient_norm=gradient_norm))
                    self._nonfinite_grad_streak = track_nonfinite_grad_streak(
                        self._nonfinite_grad_streak, gradient_norm
                    )
                    metrics["train/nonfinite_grad_steps"] = self._nonfinite_grad_streak

                logger.log(data=metrics, step=self.global_steps)

                progress_bar.update(1)
                self.global_steps += 1
                SkipManager.set_step(self.global_steps)

                if is_last_step:
                    if hasattr(self.actor_rollout_wg, "async_calls_finalize_fn_exec"):
                        self.actor_rollout_wg.async_calls_finalize_fn_exec(blocking=True)
                    log_skip_summary(logger, self.global_steps)
                    pprint(f"Final validation metrics: {last_val_metrics}")
                    progress_bar.close()
                    return

                # this is experimental and may be changed/removed in the future
                # in favor of a general-purpose data buffer pool
                if hasattr(self.train_dataset, "on_batch_end"):
                    # The dataset may be changed after each training batch
                    self.train_dataset.on_batch_end(batch=batch)
