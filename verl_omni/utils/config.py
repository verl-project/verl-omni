# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");

"""Fail-fast validation shared by VeRL-Omni trainer entrypoints."""

from __future__ import annotations

import os
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any

from omegaconf import OmegaConf


def _select(config: Any, path: str, default: Any = None) -> Any:
    """Read a dotted path from an OmegaConf node or a plain config object.

    OmegaConf (hydra) nodes go through ``OmegaConf.select`` so struct flags and
    interpolations behave exactly as in the composed trainer config;
    instantiated dataclasses fall back to attribute access. A ``None`` result
    collapses to ``default`` either way.
    """
    if OmegaConf.is_config(config):
        value = OmegaConf.select(config, path, default=default)
        return default if value is None else value
    value = config
    for part in path.split("."):
        if value is None:
            return default
        if hasattr(value, "get"):
            value = value.get(part, default)
        else:
            value = getattr(value, part, default)
    return default if value is None else value


def is_diffusion_step_execution_enabled(rollout_config: Any) -> bool:
    """Detect rollout or engine options that select diffusion step execution."""
    if _select(rollout_config, "step_execution", False):
        return True

    omni_kwargs = _select(rollout_config, "engine_kwargs.vllm_omni")
    if not hasattr(omni_kwargs, "items"):
        return False

    mode_keys = {"step_execution", "streaming_output", "diffusion_streaming_output"}
    for key, value in omni_kwargs.items():
        if not isinstance(key, str):
            continue
        key = key.replace("-", "_")
        if re.sub(r"^stage_[0-9]+_", "", key) in mode_keys and value:
            return True
        if key == "stage_overrides" and isinstance(value, Mapping):
            if any(
                isinstance(stage_key, str) and stage_key.replace("-", "_") in mode_keys and enabled
                for stage in value.values()
                if isinstance(stage, Mapping)
                for stage_key, enabled in stage.items()
            ):
                return True
    return False


def _validate_delta_sharded(config: Any) -> None:
    """Fail-fast gates for the ``omni_delta_sharded`` checkpoint engine backend (RFC #38).

    The delta path syncs full weights to standalone rollout replicas and diffs each
    rank's shard against the last export, so it is only defined for full-weight
    separate_async runs; anything else raises here instead of degrading silently.
    """
    backend = _select(config, "actor_rollout_ref.rollout.checkpoint_engine.backend")
    if backend == "delta_sharded":
        raise ValueError(
            "checkpoint_engine.backend='delta_sharded' is verl's sglang-only delta backend; verl's "
            "CheckpointEngineWorker rejects it for the vllm_omni rollout. Use backend='omni_delta_sharded': "
            "verl-omni registers the same DeltaShardedCheckpointEngine under that name and consumes its "
            "flushes in the vllm-omni worker extension."
        )
    if backend != "omni_delta_sharded":
        return

    mode = _select(config, "trainer.v1.trainer_mode")
    valid_modes = ("separate_async", "omni_separate_async")
    if mode not in valid_modes:
        raise ValueError(
            f"actor_rollout_ref.rollout.checkpoint_engine.backend='omni_delta_sharded' requires "
            f"trainer.v1.trainer_mode in {list(valid_modes)} (got {mode!r})."
        )
    if mode == "separate_async" and not _select(config, "trainer.use_v1", False):
        raise ValueError(
            "checkpoint_engine.backend='omni_delta_sharded' requires the v1 diffusion trainer "
            "(trainer.use_v1=true); the legacy trainer does not drive the delta sync flow."
        )

    model_key = "actor_rollout_ref.model"
    # A resolver ValueError means LoRA was requested in some spelling; its flat-key
    # hint is a dead end where the flat key is refused too.
    delta_lora_error = (
        "checkpoint_engine.backend='omni_delta_sharded' requires full-weight training; LoRA is "
        "refused in either merge mode because the shard export's names and values differ "
        "from the adapter (merge=false) and merged (merge=true) full exports."
    )
    try:
        settings = resolve_lora_config(_select(config, model_key))
    except ValueError as e:
        raise ValueError(delta_lora_error) from e
    if settings.enabled:
        raise ValueError(
            f"{delta_lora_error} Resolved LoRA settings for {model_key}: "
            f"rank={settings.rank}, adapter_path={settings.adapter_path!r}, merge={settings.merge}."
        )

    for qat_path in ("actor_rollout_ref.actor.fsdp_config.qat.enable", "actor_rollout_ref.actor.megatron.qat.enable"):
        if _select(config, qat_path, False):
            raise ValueError(
                f"checkpoint_engine.backend='omni_delta_sharded' does not support QAT ({qat_path}=true): "
                "the quantized, fused full export does not share coordinates with the shard export."
            )


def reject_engine_side_expert_parallel(
    omni_kwargs: Any,
    *,
    prefix: str = "actor_rollout_ref.rollout",
) -> None:
    """Refuse engine-side EP flags, which bypass the parallel-size accounting.

    The flat spelling is overwritten by verl's ``launch_server`` on the AR path
    and forwarded unvalidated by the diffusion ingress; the nested one is copied
    into the engine arguments verbatim; and the ``stage_overrides`` resolver
    applies its entries over the generated deploy config's stage values. All
    three can turn EP on or off regardless of the validated size, so all three
    are refused. Both layers check because the rollout replica is validated
    independently of the driver.

    Args:
        omni_kwargs: The ``engine_kwargs.vllm_omni`` mapping.
        prefix: Config path used in error messages.

    Raises:
        ValueError: If any spelling requests expert parallelism.
    """
    if not hasattr(omni_kwargs, "get"):
        return
    if omni_kwargs.get("enable_expert_parallel", False):
        raise ValueError(
            f"{prefix}.engine_kwargs.vllm_omni.enable_expert_parallel is not a supported spelling: "
            "verl's launch_server overwrites the engine arg from "
            f"{prefix}.expert_parallel_size, and the vLLM-Omni CLI rejects --enable-expert-parallel "
            f"under --omni. Set {prefix}.expert_parallel_size instead — the rollout writes the "
            "per-stage flag into the generated deploy config."
        )
    parallel_config = omni_kwargs.get("parallel_config") or {}
    if hasattr(parallel_config, "get") and parallel_config.get("enable_expert_parallel", False):
        raise ValueError(
            f"{prefix}.engine_kwargs.vllm_omni.parallel_config.enable_expert_parallel bypasses the "
            f"parallel-size accounting: the rollout replica sizes its ranks from "
            f"{prefix}.expert_parallel_size, and the engine-side flag is then set from that size. "
            f"Set {prefix}.expert_parallel_size instead and drop the engine_kwargs entry."
        )
    for key, value in (omni_kwargs.get("stage_overrides") or {}).items():
        if hasattr(value, "get") and value.get("enable_expert_parallel", False):
            raise ValueError(
                f"{prefix}.engine_kwargs.vllm_omni.stage_overrides[{key!r}].enable_expert_parallel "
                "bypasses the parallel-size accounting: the vLLM-Omni resolver applies stage "
                "overrides over the generated deploy config, so the flag would be honored without "
                f"accounting. Set {prefix}.expert_parallel_size instead and drop the "
                "stage_overrides entry."
            )


def coerce_expert_parallel_size(raw_ep_size: Any, *, prefix: str = "actor_rollout_ref.rollout") -> int:
    """Return the EP degree, treating an unset value as "off".

    Args:
        raw_ep_size: The configured size, before coercion.
        prefix: Config path used in error messages.

    Returns:
        int: The degree; 1 means EP is off.

    Raises:
        ValueError: If the value is not a whole positive integer.
    """
    if raw_ep_size is None:
        return 1
    if isinstance(raw_ep_size, bool):  # bool is an int subclass
        raise ValueError(f"{prefix}.expert_parallel_size must be a positive integer, got {raw_ep_size!r}.")
    if isinstance(raw_ep_size, float) and not raw_ep_size.is_integer():
        raise ValueError(f"{prefix}.expert_parallel_size must be a whole number, got {raw_ep_size!r}.")
    try:
        ep_size = int(raw_ep_size)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{prefix}.expert_parallel_size must be an integer, got {raw_ep_size!r}.") from exc
    if ep_size < 1:
        raise ValueError(f"{prefix}.expert_parallel_size must be a positive integer, got {raw_ep_size!r}.")
    return ep_size


def validate_expert_parallel_degree(
    raw_ep_size: Any,
    tp_size: int,
    dp_size: int,
    *,
    prefix: str = "actor_rollout_ref.rollout",
) -> int:
    """Validate an EP size against the parallel layout and return the degree.

    Single source of truth for the size contract shared by the driver gate and
    the rollout replica. vLLM derives the degree as TP x DP, and the vllm-omni
    deploy config cannot express DP, so only EP == TP with DP == 1 is honored.

    Args:
        raw_ep_size: The configured size, before coercion.
        tp_size: Tensor-parallel size of the rollout replica.
        dp_size: Data-parallel size of the rollout replica.
        prefix: Config path used in error messages.

    Returns:
        int: The validated degree (1 means EP is off).

    Raises:
        ValueError: If the size is not a positive integer, disagrees with TP x DP,
            or pairs a DP > 1 with EP.
    """
    ep_size = coerce_expert_parallel_size(raw_ep_size, prefix=prefix)
    if ep_size == 1:
        return ep_size
    if ep_size != tp_size * dp_size:
        raise ValueError(
            f"{prefix}.expert_parallel_size={ep_size} must equal tensor_model_parallel_size * "
            f"data_parallel_size (={tp_size} * {dp_size} = {tp_size * dp_size}): expert parallelism "
            "is a boolean over the existing TP x DP ranks, not an independent world dimension. "
            "Lower expert_parallel_size or raise the TP/DP sizes."
        )
    if dp_size != 1:
        raise ValueError(
            f"{prefix}.expert_parallel_size={ep_size} with data_parallel_size={dp_size} is not wired: "
            "the vllm-omni rollout realizes DP as separate TP-sized rollout replicas and the generated "
            "deploy config has no data_parallel_size field, so a stage can only shard experts over its "
            f"own TP ranks ({tp_size}). Set data_parallel_size=1 (expert_parallel_size then equals TP), "
            "or leave expert_parallel_size=1."
        )
    return ep_size


def _validate_expert_parallel(config: Any) -> None:
    """Honor-or-reject gate for rollout expert parallelism.

    Adds the driver-level rules that need the composed config: the diffusion
    rollout has no consumer for the knob, and both ``engine_kwargs.vllm_omni``
    spellings of the engine flag bypass the size accounting. The size contract is
    shared with the rollout replica via :func:`validate_expert_parallel_degree`;
    whether the model can run EP needs the architecture, so that half lives in
    the replica.
    """
    rollout = "actor_rollout_ref.rollout"
    raw_ep_size = _select(config, f"{rollout}.expert_parallel_size", 1)

    # Before the EP==1 early return: both spellings bypass the size accounting.
    reject_engine_side_expert_parallel(
        _select(config, f"{rollout}.engine_kwargs.vllm_omni", None) or {},
        prefix=rollout,
    )

    tp_size = int(_select(config, f"{rollout}.tensor_model_parallel_size", 1))
    dp_size = int(_select(config, f"{rollout}.data_parallel_size", 1))
    ep_size = validate_expert_parallel_degree(raw_ep_size, tp_size, dp_size, prefix=rollout)
    if ep_size == 1:
        return

    # Diffusion-only field; verl's RolloutConfig has no such key.
    if _select(config, f"{rollout}.rollout_attn_backend", None) is not None:
        raise ValueError(
            f"{rollout}.expert_parallel_size={ep_size} is not supported by the diffusion rollout: "
            "no diffusion stage consumes the knob and vLLM-Omni gates diffusion EP per pipeline, so a "
            "pipeline must opt in through its own stage config. Leave expert_parallel_size=1."
        )


# Settings under which rollout and actor log-probs are bitwise equal.
_TRUE_ON_POLICY_CONTRACT = {
    "actor_rollout_ref.rollout.temperature": 1.0,
    "actor_rollout_ref.rollout.top_p": 1.0,
    "actor_rollout_ref.rollout.top_k": -1,
    "actor_rollout_ref.rollout.tensor_model_parallel_size": 1,
    "actor_rollout_ref.rollout.calculate_log_probs": True,
    "actor_rollout_ref.rollout.enable_prefix_caching": False,
    "actor_rollout_ref.model.lora_rank": 0,
    "actor_rollout_ref.model.lora_adapter_path": None,
    "actor_rollout_ref.model.use_remove_padding": True,
    "actor_rollout_ref.actor.fsdp_config.batch_invariant": True,
    "actor_rollout_ref.actor.fsdp_config.ulysses_sequence_parallel_size": 1,
    "trainer.v1.trainer_mode": "omni_sync",
}


def _validate_true_on_policy(config: Any) -> None:
    violations = [
        f"{path}={_select(config, path)!r} (requires {expected!r})"
        for path, expected in _TRUE_ON_POLICY_CONTRACT.items()
        if _select(config, path) != expected
    ]
    strategy = _select(config, "actor_rollout_ref.actor.strategy")
    if strategy not in ("fsdp", "fsdp2"):
        violations.append(f"actor_rollout_ref.actor.strategy={strategy!r} (requires 'fsdp' or 'fsdp2')")
    if violations:
        raise ValueError("actor_rollout_ref.model.true_on_policy=true is not supported with: " + "; ".join(violations))


def _validate_omni_colocate_async(config: Any) -> None:
    # main_omni sets trainer.use_v1 after this check, so the mode name is the gate.
    if _select(config, "trainer.v1.trainer_mode") != "omni_colocate_async":
        return
    rollout = _select(config, "actor_rollout_ref.rollout")
    if _select(rollout, "nnodes") != 0 or _select(rollout, "checkpoint_engine.backend") != "naive":
        raise ValueError(
            "omni_colocate_async requires colocated rollout (nnodes=0) and checkpoint_engine.backend=naive"
        )


def _validate_diffusion_colocate_async(config: Any) -> None:
    if not _select(config, "trainer.use_v1", True) or _select(config, "trainer.v1.trainer_mode") != "colocate_async":
        return

    rollout = _select(config, "actor_rollout_ref.rollout")
    if _select(rollout, "nnodes") != 0 or _select(rollout, "checkpoint_engine.backend") != "naive":
        raise ValueError("colocate_async requires colocated rollout (nnodes=0) and checkpoint_engine.backend=naive")
    if not _select(rollout, "free_cache_engine") and _select(rollout, "step_execution"):
        raise ValueError("resident colocate_async requires request-level execution (step_execution=false)")
    colocate = _select(config, "trainer.v1.colocate_async", {})
    sync_step = (
        colocate.get("parameter_sync_step", 1)
        if isinstance(colocate, Mapping)
        else getattr(colocate, "parameter_sync_step", 1)
    )
    if sync_step != 1:
        raise ValueError("colocate_async supports one parameter sync per step (parameter_sync_step=1)")
    warmup = _select(colocate, "num_warmup_batches")
    if isinstance(warmup, bool) or not isinstance(warmup, int) or warmup < 0:
        raise ValueError("colocate_async.num_warmup_batches must be a nonnegative integer")
    if (
        _select(config, "algorithm.trainer_type") != "policy_gradient"
        or _select(config, "actor_rollout_ref.model.algorithm") != "flow_grpo"
    ):
        raise ValueError("colocate_async currently supports FlowGRPO policy-gradient training")
    train_batch_size = _select(config, "data.train_batch_size")
    mini_batch_size = _select(config, "actor_rollout_ref.actor.ppo_mini_batch_size")
    if any(
        isinstance(size, bool) or not isinstance(size, int) or size <= 0 for size in (train_batch_size, mini_batch_size)
    ):
        raise ValueError("colocate_async requires positive integer train_batch_size and ppo_mini_batch_size")
    if train_batch_size % mini_batch_size:
        raise ValueError("colocate_async requires train_batch_size divisible by ppo_mini_batch_size")


def _instantiate_algorithm_config(config: Any) -> None:
    """Build ``algorithm`` so its dataclass ``__post_init__`` runs before Ray.

    ``DiffusionAlgoConfig`` is not constructed on the launch path, so the
    ``trainer_type`` allowlist in ``__post_init__`` would otherwise never run.
    """
    algorithm = _select(config, "algorithm", None)
    if algorithm is None or not _select(algorithm, "_target_", None):
        return
    from verl.utils.config import omega_conf_to_dataclass

    omega_conf_to_dataclass(algorithm)


def _validate_composite_policy_gradient_config(config: Any) -> None:
    """Reject AR/DiT settings that the ordinary policy-gradient trainer would ignore.

    ``algorithm.trainer_type=composite_policy_gradient`` selects the composite trainer
    and requires ``actor_rollout_ref.model.train_ar=true`` and
    ``model.model_type=diffusion_composite_model``. ``train_ar=true`` and
    ``model.model_type=diffusion_composite_model`` require that trainer type.
    ``freeze_diffusion`` is composite-only and, when set, requires a non-dummy
    ``actor_rollout_ref.rollout.load_format``. ``freeze_diffusion=false`` requires a
    multi-reward manager that emits ``reward/combined`` (or ``reward/ar``), and a
    non-zero ``reward.reward_functions.ar`` weight is rejected. Omitting that term
    trains AR on the mean of ``reward/combined``. ``freeze_diffusion`` requiring
    ``train_ar`` is checked on ``DiffusionModelConfig`` before the checkpoint load.
    """
    trainer_type = _select(config, "algorithm.trainer_type", "policy_gradient")
    train_ar = bool(_select(config, "actor_rollout_ref.model.train_ar", False))
    freeze_diffusion = bool(_select(config, "actor_rollout_ref.model.freeze_diffusion", False))
    model_type = _select(config, "actor_rollout_ref.model.model_type", "diffusion_model")
    if freeze_diffusion and trainer_type != "composite_policy_gradient":
        raise ValueError(
            "actor_rollout_ref.model.freeze_diffusion=true requires algorithm.trainer_type='composite_policy_gradient'."
        )
    if train_ar and trainer_type != "composite_policy_gradient":
        raise ValueError(
            "actor_rollout_ref.model.train_ar=true requires algorithm.trainer_type='composite_policy_gradient'."
        )
    if model_type == "diffusion_composite_model" and trainer_type != "composite_policy_gradient":
        raise ValueError(
            "actor_rollout_ref.model.model_type='diffusion_composite_model' requires "
            "algorithm.trainer_type='composite_policy_gradient'."
        )
    if trainer_type != "composite_policy_gradient":
        return
    if not train_ar:
        raise ValueError(
            "algorithm.trainer_type='composite_policy_gradient' requires actor_rollout_ref.model.train_ar=true."
        )
    if model_type != "diffusion_composite_model":
        raise ValueError(
            "algorithm.trainer_type='composite_policy_gradient' requires "
            "actor_rollout_ref.model.model_type='diffusion_composite_model' so the composite engine "
            f"handles AR packed-token tensors; got {model_type!r}."
        )
    if not freeze_diffusion:
        # Joint AR reward is taken from diffusion extras (reward/ar, else mean of
        # reward/combined).
        manager_name = _select(config, "reward.reward_manager.name", None)
        if manager_name not in {"MultiVisualRewardManager", "MultiAudioRewardManager"}:
            raise ValueError(
                "Composite joint training (actor_rollout_ref.model.freeze_diffusion=false) requires "
                "reward.reward_manager.name=MultiVisualRewardManager or MultiAudioRewardManager so "
                "diffusion scores expose reward/combined (or reward/ar). The default single-scorer "
                f"managers only return reward_score/acc; got {manager_name!r}."
            )
        ar_cfg = _select(config, "reward.reward_functions.ar", None)
        if ar_cfg is not None:
            weight = float(ar_cfg.get("weight", 1.0))
            if weight != 0:
                raise ValueError(
                    "reward.reward_functions.ar.weight must be 0 when actor_rollout_ref.model.freeze_diffusion "
                    "is false, so the weighted AR score is not folded into the DiT reward/combined outcome; "
                    f"got {weight!r}. Omit reward.reward_functions.ar to train AR on the mean of reward/combined."
                )
    if freeze_diffusion:
        # Require pretrained DiT weights when weight sync cannot supply them.
        # ``str(None)`` is ``"None"`` and would slip past a substring check.
        load_format = _select(config, "actor_rollout_ref.rollout.load_format", "dummy")
        if not isinstance(load_format, str) or "dummy" in load_format:
            raise ValueError(
                "actor_rollout_ref.model.freeze_diffusion=true skips the DiT training engine, so the first "
                "weight sync exports only text_encoder.* and cannot supply DiT weights to a dummy-loaded rollout. "
                "Set actor_rollout_ref.rollout.load_format to a non-dummy format (for example safetensors) so the "
                f"rollout loads pretrained DiT weights; got {load_format!r}."
            )


def validate_composite_v1_config(config: Any) -> None:
    """Validate composite policy gradient settings for the v1 trainer.

    The composite engine advances its AR/DiT stage on every infer and on every
    actor update. v1 therefore runs one AR infer, one DiT infer, one AR update,
    and one DiT update, in that order, and only on the synchronous trainer.
    Shared composite constraints live in ``_validate_composite_policy_gradient_config``;
    this covers the v1-only topology and agent-loop requirements. Joint training
    also rejects ``omni_skip.old_log_prob`` / ``omni_skip.actor_update`` until
    stage replay can preserve engine state; ``freeze_diffusion`` is unchanged.
    """
    from verl.trainer.distillation import is_distillation_enabled
    from verl.trainer.ppo.utils import need_reference_policy

    from verl_omni.trainer.diffusion.diffusion_trainer_utils import skip_old_log_prob

    _validate_composite_policy_gradient_config(config)
    trainer_type = _select(config, "algorithm.trainer_type", "policy_gradient")
    if trainer_type != "composite_policy_gradient":
        return

    from verl_omni.agent_loop.composite_agent_loop_tq import COMPOSITE_V1_AGENT_LOOP_MANAGER

    if _select(config, "trainer.v1.trainer_mode", "sync") != "sync":
        raise ValueError("Composite v1 training requires trainer.v1.trainer_mode=sync.")
    if bool(_select(config, "actor_rollout_ref.separate", False)):
        raise ValueError("Composite v1 training requires actor_rollout_ref.separate=false.")
    if bool(_select(config, "trainer.v1.worker_side_trajectory", False)):
        raise ValueError("Composite v1 training requires trainer.v1.worker_side_trajectory=false.")
    if need_reference_policy(config):
        raise ValueError("Composite trainer does not support a reference model.")
    if is_distillation_enabled(_select(config, "distillation", None)):
        raise ValueError("Composite trainer does not support a teacher model.")

    rollout_corr = _select(config, "algorithm.rollout_correction", None)
    if rollout_corr is not None and bool(rollout_corr.get("bypass_mode", False)):
        raise ValueError(
            "Composite v1 training does not support algorithm.rollout_correction.bypass_mode. "
            "Skipping one of the paired infer calls would leave the composite engine on the wrong stage."
        )

    freeze_diffusion = bool(_select(config, "actor_rollout_ref.model.freeze_diffusion", False))
    if not freeze_diffusion and skip_old_log_prob(config):
        raise ValueError(
            "Composite joint training cannot skip the DiT old_log_prob stage. "
            "The composite engine advances stage on every infer call."
        )
    # Joint V1 runs AR then DiT under the same SkipManager role. Until replay can
    # restore composite engine state, caching either role can replay only one call
    # of the pair and leave the engine on the wrong stage. freeze_diffusion keeps
    # a single AR call per role, so those cache modes remain valid there.
    if not freeze_diffusion:
        for role in ("old_log_prob", "actor_update"):
            if bool(_select(config, f"omni_skip.{role}.enable", False)):
                raise ValueError(
                    f"Composite joint V1 training cannot enable omni_skip.{role}: "
                    "AR and DiT share that stage role, so cache/replay can skip only one "
                    "call of the pair and leave the composite engine on the wrong stage. "
                    "Disable the role until replay preserves engine state, or set "
                    "actor_rollout_ref.model.freeze_diffusion=true for AR-only updates."
                )

    lora_settings = resolve_lora_config(config.actor_rollout_ref.model)
    if lora_settings.enabled and not lora_settings.merge:
        raise ValueError(
            "Composite v1 LoRA training requires actor_rollout_ref.model.lora.merge=true "
            "so AR and DiT sync merged weights."
        )

    manager_fqn = _select(config, "actor_rollout_ref.rollout.agent.agent_loop_manager_class", None)
    if manager_fqn != COMPOSITE_V1_AGENT_LOOP_MANAGER:
        raise ValueError(
            "Composite v1 training requires "
            f"actor_rollout_ref.rollout.agent.agent_loop_manager_class={COMPOSITE_V1_AGENT_LOOP_MANAGER}."
        )

    rollout_m = int(_select(config, "actor_rollout_ref.rollout.m", 1))
    rollout_n = int(_select(config, "actor_rollout_ref.rollout.n", 1))
    if rollout_m < 1 or rollout_n < 1:
        raise ValueError("Composite training requires actor_rollout_ref.rollout.m >= 1 and rollout.n >= 1.")


def _validate_separate_config(config: Any) -> None:
    """Validate the synchronous separate trainer/generator topology."""
    separate = _select(config, "actor_rollout_ref.separate", False)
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


def _validate_distillation_config(config: Any) -> None:
    """Cross-check the distillation switch against the losses that consume teacher outputs.

    Omni actors have no ``diffusion_loss``; this gate is diffusion-only.
    """
    actor = _select(config, "actor_rollout_ref.actor", None)
    if actor is None or _select(actor, "diffusion_loss", None) is None:
        return

    from verl.trainer.distillation import is_distillation_enabled

    distill_active = actor.diffusion_loss.get("loss_mode", "flow_grpo") == "distill_kl" or actor.use_distill_loss
    enabled = is_distillation_enabled(_select(config, "distillation", None))
    if enabled and not distill_active:
        raise ValueError(
            "distillation.enabled=true but no distillation loss is active; set "
            "actor.diffusion_loss.loss_mode=distill_kl or actor.use_distill_loss=true."
        )
    if distill_active and not enabled:
        raise ValueError(
            "A distillation loss is active but no teacher is configured; set distillation.enabled=true "
            "and distillation.teacher_models.teacher_model.model_path."
        )
    if enabled:
        student_guidance_scale = config.actor_rollout_ref.rollout.pipeline.get("guidance_scale") or 0.0
        inherited_guidance_scale = config.actor_rollout_ref.model.pipeline.get("guidance_scale") or 0.0
        for name, teacher in config.distillation.teacher_models.items():
            teacher_guidance_scale = teacher.get("guidance_scale")
            if teacher_guidance_scale is None:
                teacher_guidance_scale = inherited_guidance_scale
            if teacher_guidance_scale > 1.0 and student_guidance_scale <= 1.0:
                raise ValueError(
                    f"distillation.teacher_models.{name} runs with guidance_scale={teacher_guidance_scale} (its own "
                    "value or the inherited actor_rollout_ref.model.pipeline.guidance_scale), which needs negative "
                    "prompt embeds that the rollout only produces with "
                    "actor_rollout_ref.rollout.pipeline.guidance_scale > 1."
                )
    if enabled and actor.use_distill_loss and actor.distill_loss_mode != "distill_kl":
        raise NotImplementedError(
            f"The teacher runtime produces teacher_prev_sample_mean, which only distill_kl consumes, "
            f"but got distill_loss_mode={actor.distill_loss_mode!r} (distill_fm_mse has no producer here)."
        )
    if enabled and config.algorithm.trainer_type != "policy_gradient":
        raise NotImplementedError("Diffusion distillation requires algorithm.trainer_type=policy_gradient.")
    if enabled and config.distillation.get("scheduler", "inline") == "one_step_off":
        v1 = config.trainer.get("use_v1", False) and config.trainer.v1.trainer_mode == "separate_async"
        if not v1 or config.distillation.nnodes <= 0:
            raise ValueError(
                "distillation.scheduler=one_step_off requires the v1 separate_async trainer and standalone "
                "teachers (distillation.nnodes > 0); colocated teachers share the actor GPUs and have "
                "nothing to overlap with."
            )
        if config.trainer.v1.separate_async.get("sync_compatible", False):
            raise ValueError(
                "distillation.scheduler=one_step_off contradicts "
                "trainer.v1.separate_async.sync_compatible=true, which emulates synchronous training."
            )
        if config.trainer.v1.separate_async.get("num_warmup_batches", 1) < 2:
            raise ValueError(
                "distillation.scheduler=one_step_off requires trainer.v1.separate_async.num_warmup_batches >= 2: "
                "the teacher pipeline consumes one batch of generation lead at start-up, and with less lead every "
                "sample waits on its own batch's generation."
            )


def validate_config(config: Any) -> None:
    """Validate configuration values that otherwise trigger silent fallbacks."""
    if _select(config, "reward.streaming") is not None:
        from verl_omni.workers.config.reward import streaming_reward_enabled

        streaming_reward_enabled(config)

    if _select(config, "actor_rollout_ref.actor.enable_timestep_staging", False):
        sp_size = _select(config, "actor_rollout_ref.actor.fsdp_config.ulysses_sequence_parallel_size", 1)
        if sp_size != 1:
            raise ValueError("Timestep staging requires ulysses_sequence_parallel_size=1.")

    _validate_expert_parallel(config)

    _validate_delta_sharded(config)

    _validate_omni_colocate_async(config)

    _validate_diffusion_colocate_async(config)

    if _select(config, "actor_rollout_ref.actor.use_no_sync_for_gradient_accumulation", False):
        strategy = _select(config, "actor_rollout_ref.actor.strategy")
        if strategy not in ("fsdp", "fsdp2"):
            raise ValueError(
                "actor.use_no_sync_for_gradient_accumulation=true requires actor.strategy "
                f"fsdp or fsdp2, got {strategy!r}."
            )

    if _select(config, "actor_rollout_ref.model.true_on_policy", False):
        _validate_true_on_policy(config)

    resume_mode = _select(config, "trainer.resume_mode")
    valid_resume_modes = ("disable", "auto", "resume_path")
    if resume_mode not in valid_resume_modes:
        raise ValueError(f"Unknown trainer.resume_mode={resume_mode!r}. Available options: {list(valid_resume_modes)}.")
    if resume_mode == "resume_path" and not _select(config, "trainer.resume_from_path"):
        raise ValueError("trainer.resume_from_path must be set when trainer.resume_mode='resume_path'.")

    total_steps = _select(config, "trainer.total_training_steps")
    if total_steps is not None:
        try:
            total_steps = int(total_steps)
        except (TypeError, ValueError) as exc:
            raise ValueError("trainer.total_training_steps must be a positive integer or null.") from exc
        if total_steps <= 0:
            raise ValueError("trainer.total_training_steps must be a positive integer or null.")

    _validate_dynamic_resource_scheduling(config)

    _instantiate_algorithm_config(config)
    _validate_composite_policy_gradient_config(config)
    _validate_separate_config(config)
    _validate_distillation_config(config)


def _validate_dynamic_resource_scheduling(config: Any) -> None:
    """Refuse the fully_async_policy scheduler on v1/v0 entrypoints.

    ``async_training.use_dynamic_resource_scheduling`` drives verl's
    ``DynamicResourceController`` (verl#6556) on the MessageQueue
    ``fully_async_policy`` stack. ``main_omni`` / ``main_diffusion`` /
    ``main_diffusion_v1`` never construct that controller, so the flag would
    be a silent no-op. The v1 analog is ``hybrid_rollout.enable_switch``.
    """
    if not _select(config, "async_training.use_dynamic_resource_scheduling", False):
        return
    raise ValueError(
        "async_training.use_dynamic_resource_scheduling=true is the fully_async_policy "
        "DynamicResourceController (verl#6556) and is not wired on main_omni / "
        "main_diffusion / main_diffusion_v1. For v1 separate_async, set "
        "trainer.v1.separate_async.hybrid_rollout.enable_switch=true instead."
    )


# ---------------------------------------------------------------------------
# LoRA config surface
# ---------------------------------------------------------------------------

# Nested model.lora keys consumed by the resolver or the upstream rollout. Other keys are
# either Megatron grammar (below) or a mistake.
NESTED_LORA_READ_KEYS = frozenset({"rank", "merge", "resync_base", "enable_tower_connector_lora"})

# Nested model.lora keys that verl's pinned default config tree injects into
# every composed config (origin: verl/trainer/config/model/hf_model.yaml).
# They are Megatron grammar no FSDP engine here reads: none of them is read
# (rank/merge live in NESTED_LORA_READ_KEYS; adapter_path raises via the
# resolver when set without its flat twin), and they are tolerated-but-unread
# until a verl pin bump prunes them at the source.
MEGATRON_PINNED_LORA_KEYS = frozenset(
    {
        "type",
        "alpha",
        "dropout",
        "target_modules",
        "exclude_modules",
        "dropout_position",
        "lora_A_init_method",
        "lora_B_init_method",
        "normalize_moe_lora",
        "share_expert_adapters",
        "experts_shared_outer_loras",
        "lora_plus_ratio",
        "a2a_experimental",
        "dtype",
        "adapter_path",
        "freeze_vision_model",
        "freeze_vision_projection",
        "freeze_language_model",
    }
)

KNOWN_POLICY_STATES = ("default", "old", "reference", "moving_reference", "ema")


@dataclass(frozen=True)
class LoRASettings:
    """Normalized LoRA policy resolved from ``actor_rollout_ref.model``.

    The single authority for LoRA configuration: trainer entry points read
    this instead of re-deriving the flat vs nested spellings. Engine wrap
    gates still read the raw keys until engine gating unifies.
    """

    rank: int  # flat lora_rank (a nested-only lora.rank raises in the resolver)
    alpha: int  # flat lora_alpha (the nested alpha key is Megatron-only, unread)
    adapter_path: str | None  # flat lora_adapter_path (a nested-only adapter_path raises)
    merge: bool  # nested lora.merge: fuse adapters into base weights before sync
    adapters: tuple[str, ...]  # normalized policy_state_adapters, "default" forced first
    enabled: bool  # rank > 0 or adapter_path is not None


def resolve_lora_config(model_config: Any) -> LoRASettings:
    """Resolve the flat and nested LoRA keys into one validated settings object.

    Accepts an OmegaConf node or the instantiated model config dataclass.
    Fail-closed: conflicting spellings and unread nested keys raise ``ValueError``.

    - rank: flat ``lora_rank`` only. A nested ``lora.rank`` > 0 without the flat
      key raises ("set the flat key"): every engine gate still reads the flat
      spelling, so adopting the nested value would let the trainer believe LoRA
      is enabled while the engine never wraps PEFT. Nested-only adoption returns
      when engine gating unifies through this resolver (#685).
    - adapter_path: flat ``lora_adapter_path`` only, same raise-on-nested-only
      rule as rank.
    - alpha: flat ``lora_alpha`` only. The nested ``lora.alpha`` key is Megatron
      grammar and is never read: every composed omni config still carries
      ``lora.alpha: 32`` next to ``lora_alpha: 16`` (both injected from verl's
      default tree), so a disagreeing nested alpha is ignored until one of
      those two defaults changes.
    """
    nested = _select(model_config, "lora", None) or {}
    if not hasattr(nested, "keys"):
        raise ValueError(f"actor_rollout_ref.model.lora must be a mapping, got {type(nested).__name__}.")
    allowed_keys = NESTED_LORA_READ_KEYS | MEGATRON_PINNED_LORA_KEYS
    for key in nested.keys():
        if key not in allowed_keys:
            raise ValueError(
                f"actor_rollout_ref.model.lora.{key!r} is not read by any verl-omni engine. "
                "Remove the override; if the key comes from a newer verl default config, "
                "this build needs a verl pin bump."
            )

    if nested.get("resync_base", False):
        raise ValueError("actor_rollout_ref.model.lora.resync_base=true is unsupported by verl-omni weight sync.")

    # A CLI override can arrive as the string "8"; compare ints, not the raw values.
    rank = int(_select(model_config, "lora_rank", 0) or 0)
    nested_rank = int(nested.get("rank", 0) or 0)
    if rank > 0 and nested_rank > 0 and rank != nested_rank:
        raise ValueError(
            f"actor_rollout_ref.model.lora.rank={nested_rank} conflicts with "
            f"actor_rollout_ref.model.lora_rank={rank}; set only one spelling."
        )
    if nested_rank > 0 and rank <= 0:
        raise ValueError(
            f"actor_rollout_ref.model.lora.rank={nested_rank} is Megatron grammar the "
            "engines do not gate on; set actor_rollout_ref.model.lora_rank instead "
            "(nested-only adoption returns with engine gating unification, #685)."
        )

    adapter_path = _select(model_config, "lora_adapter_path", None) or None
    nested_adapter_path = nested.get("adapter_path")
    if adapter_path and nested_adapter_path and adapter_path != nested_adapter_path:
        raise ValueError(
            f"actor_rollout_ref.model.lora.adapter_path={nested_adapter_path!r} conflicts with "
            f"actor_rollout_ref.model.lora_adapter_path={adapter_path!r}; set only one spelling."
        )
    if nested_adapter_path and not adapter_path:
        raise ValueError(
            f"actor_rollout_ref.model.lora.adapter_path={nested_adapter_path!r} is Megatron "
            "grammar the engines do not gate on; set actor_rollout_ref.model.lora_adapter_path "
            "instead (nested-only adoption returns with engine gating unification, #685)."
        )

    return LoRASettings(
        rank=int(rank),
        alpha=int(_select(model_config, "lora_alpha", 0) or 0),
        adapter_path=adapter_path,
        merge=bool(nested.get("merge", False)),
        adapters=_normalize_policy_state_adapters(_select(model_config, "policy_state_adapters", ("default",))),
        enabled=rank > 0 or adapter_path is not None,
    )


def _normalize_policy_state_adapters(value: Any) -> tuple[str, ...]:
    """Dedupe policy states, validate names, and force "default" first.

    "default" is the trained policy and must be the primary adapter; a config
    listing e.g. ["old", "default"] must not silently promote "old" to primary.
    """
    adapters: list[str] = []
    for adapter in value or ():
        if adapter not in KNOWN_POLICY_STATES:
            raise ValueError(f"Unknown policy state adapter {adapter!r}; expected one of {list(KNOWN_POLICY_STATES)}.")
        if adapter not in adapters:
            adapters.append(adapter)
    return ("default", *(adapter for adapter in adapters if adapter != "default"))


def _effective_engine_reward_rollout(base_rollout: Any, model_rollout: Any) -> dict[str, Any]:
    """Resolve effective determinism fields for a named engine reward model.

    Mirrors ``_prepare_engine_config`` inheritance from ``reward.reward_model.rollout``:
    per-model overrides win (including explicit ``full_determinism=False`` opt-out and
    explicit ``seed=None`` / ``seed=0``), while omitted keys inherit from ``base_rollout``.
    Reading through the attached nodes preserves Hydra interpolations without touching
    unrelated missing keys such as ``name: ???``.
    """
    effective: dict[str, Any] = {}
    for key in ("full_determinism", "seed"):
        if (
            model_rollout is not None
            and key in model_rollout
            and not (OmegaConf.is_config(model_rollout) and OmegaConf.is_missing(model_rollout, key))
        ):
            effective[key] = model_rollout.get(key)
        elif (
            base_rollout is not None
            and key in base_rollout
            and not (OmegaConf.is_config(base_rollout) and OmegaConf.is_missing(base_rollout, key))
        ):
            effective[key] = base_rollout.get(key)
    return effective


def iter_deterministic_rollouts(config: Any) -> Iterator[Any]:
    """Yield rollout configs with ``full_determinism=True`` across actor and reward models."""
    actor_rollout = OmegaConf.select(config, "actor_rollout_ref.rollout", default=None)
    if actor_rollout is not None and actor_rollout.get("full_determinism", False):
        yield actor_rollout

    rm_cfg = OmegaConf.select(config, "reward.reward_model", default=None)
    base_rm_rollout = rm_cfg.get("rollout", None) if rm_cfg is not None else None
    if rm_cfg is not None and rm_cfg.get("enable", False):
        if base_rm_rollout is not None and base_rm_rollout.get("full_determinism", False):
            yield base_rm_rollout

    models = OmegaConf.select(config, "reward.models", default=None) or {}
    for model_cfg in models.values():
        if model_cfg is None or model_cfg.get("backend") != "engine":
            continue
        effective_rollout = _effective_engine_reward_rollout(base_rm_rollout, model_cfg.get("rollout", None))
        if effective_rollout.get("full_determinism", False):
            yield effective_rollout


def determinism_requested(config: Any) -> bool:
    """Whether actor rollout or reward inference determinism is requested."""
    return any(iter_deterministic_rollouts(config))


def export_full_determinism_env(config: Any) -> bool:
    """Set job-wide determinism routing switch env vars before ``ray.init()`` when requested.

    Exports ``VERL_FULL_DETERMINISM=1`` (for deterministic router tie-breaking) and
    ``PYTHONHASHSEED`` only. ``VLLM_BATCH_INVARIANT`` is intentionally left to each
    opted-in rollout server (``vLLMOmniHttpServer._post_init`` /
    ``vLLMHttpServer.__init__``) before its engine starts, so enabling
    ``full_determinism`` on one component (for example, a diffusion actor) does not
    force batch-invariant kernels or disable TF32 on a co-running non-deterministic
    vLLM server (for example, an OCR reward worker with ``full_determinism=false``).

    Returns ``True`` if determinism env vars were exported, ``False`` otherwise.
    """
    deterministic_rollouts = list(iter_deterministic_rollouts(config))
    if not deterministic_rollouts:
        return False
    seed = 42
    for rollout_cfg in deterministic_rollouts:
        configured_seed = rollout_cfg.get("seed", None)
        if configured_seed is not None:
            seed = int(configured_seed)
            break
    os.environ["VERL_FULL_DETERMINISM"] = "1"
    os.environ["PYTHONHASHSEED"] = str(seed)
    return True
