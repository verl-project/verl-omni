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
"""MAGI-2 dual-modality unprojected DMD2 actor-update orchestration for FSDP2 LoRA."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from dataclasses import replace
from typing import Any, Callable

import torch
from tensordict import TensorDict
from verl.utils.logger.metric import Metric
from verl.utils.tensor import tensordict_utils as tu
from verl.workers.engine.utils import prepare_micro_batches

from verl_omni.trainer.diffusion.distillation.utils import standard_cfg, velocity_to_x0

from .sampler import Magi2EulerSchedule, sample_noise, sample_score_timesteps
from .sequence import Magi2GenerationConfig, Magi2Sequence, resolve_clip_geometry

__all__ = [
    "after_optimizer_step",
    "configure_optimizers",
    "ensure_fake_optimizer",
    "run_actor_update",
]


def _required_dmd(data: TensorDict, key: str) -> Any:
    value = tu.get_non_tensor_data(data, key, default=None)
    if value is None:
        raise KeyError(f"MAGI-2 DMD2 training batch is missing required metadata {key!r}.")
    return value


def _derive_seed(*parts: Any) -> int:
    payload = ":".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little") & ((1 << 63) - 1)


def _target_device(engine: Any) -> torch.device:
    for param in engine.module.parameters():
        if param.device.type != "meta":
            if param.device.type != "cpu":
                return param.device
            break
    for buf in engine.module.buffers():
        if buf.device.type != "meta":
            return buf.device
    return torch.device("cpu")


def _ensure_finite_loss(loss: torch.Tensor, engine: Any, message: str) -> None:
    finite = torch.isfinite(loss.detach())
    if hasattr(finite, "full_tensor"):
        finite = finite.full_tensor()
    finite = finite.to(dtype=torch.int32)
    group = engine.get_data_parallel_group()
    if group is not None and torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.all_reduce(finite, op=torch.distributed.ReduceOp.MIN, group=group)
    if not bool(finite.item()):
        raise FloatingPointError(message)


def _assert_no_active_dropout(module: torch.nn.Module) -> None:
    for submodule in module.modules():
        if isinstance(submodule, torch.nn.Dropout) and submodule.p > 0:
            raise ValueError(
                "MAGI-2 DMD2 requires zero LoRA dropout so detached backward-simulation targets "
                "match differentiable student forwards and Magi2ForTraining merged projections."
            )


def _apply_video_cfg(
    cond: torch.Tensor,
    uncond: torch.Tensor,
    guidance_scale: float,
    cfg_norm: str,
) -> torch.Tensor:
    """Apply ``standard_cfg`` over the channel axis of ``[C_v, T, H, W]`` video velocity."""
    guided = standard_cfg(
        cond.permute(1, 2, 3, 0),
        uncond.permute(1, 2, 3, 0),
        guidance_scale,
        cfg_norm=cfg_norm,
    )
    return guided.permute(3, 0, 1, 2)


def configure_optimizers(engine: Any) -> None:
    """Configure primary student optimizer on 'default' adapter and register 'fake' aux optimizer."""
    if not engine._is_lora:
        raise ValueError("MAGI-2 DMD2 requires model.lora_rank > 0 (default, fake, and optional ema adapters).")
    if engine.engine_config.strategy != "fsdp2":
        raise ValueError("MAGI-2 DMD2 requires strategy=fsdp2 for sharded loading and auxiliary optimizers.")
    from verl.workers.config.optimizer import build_optimizer

    student_params = engine._active_adapter_trainable_params("default")
    if not student_params:
        raise ValueError("MAGI-2 DMD2 found no trainable 'default' adapter parameters.")
    engine.optimizer = build_optimizer(student_params, engine.optimizer_config)
    engine.lr_scheduler = engine._build_lr_scheduler(engine.optimizer)
    engine.expected_aux_optimizers = ("fake",)
    engine.raise_on_non_finite_optimizer_step = True
    if "ema" in tuple(engine.model_config.get("policy_state_adapters", ())):
        engine.copy_adapter(source="default", target="ema")


def ensure_fake_optimizer(engine: Any, data: TensorDict) -> None:
    """Lazily construct the 'fake' critic optimizer on first batch and restore 'default' adapter."""
    if "fake" in engine.aux_optimizers:
        return
    lr = float(_required_dmd(data, "dmd_fake_score_lr"))
    betas = tuple(float(b) for b in _required_dmd(data, "dmd_fake_score_betas"))
    weight_decay = float(
        tu.get_non_tensor_data(data, "dmd_fake_score_weight_decay", default=engine.optimizer_config.weight_decay)
    )
    config = replace(engine.optimizer_config, lr=lr, betas=betas, weight_decay=weight_decay)
    params = engine._active_adapter_trainable_params("fake")
    if not params:
        raise ValueError("MAGI-2 DMD2 found no trainable 'fake' adapter parameters.")
    engine.ensure_aux_optimizer("fake", params, config)
    engine._active_adapter_trainable_params("default")


def _resolve_gen_config(engine: Any) -> Magi2GenerationConfig:
    base_module = getattr(engine.module, "_fsdp_wrapped_module", engine.module)
    mod_cfg = getattr(base_module, "config", None)
    arch = getattr(mod_cfg, "arch_config", None) or {}
    pipeline_cfg = getattr(engine.model_config, "pipeline", None)
    fps = float(getattr(pipeline_cfg, "frame_rate", 25.0) or 25.0)
    video_channels = int(arch.get("video_channels", 48))
    audio_channels = int(arch.get("audio_channels", 64))
    packed_width = int(arch.get("hidden", 6144)) * int(arch.get("streams", 4))
    # Released MAGI-2 uses 64-dim sinusoidal time features; shrink cleanly for tiny CPU test models.
    time_channel_dim = 64 if packed_width >= 64 else max(2, (packed_width // 2) & ~1)
    return Magi2GenerationConfig(
        fps=fps,
        video_latent_channels=video_channels,
        audio_latent_channels=audio_channels,
        time_channel_dim=time_channel_dim,
    )


def _sample_geometry(
    engine: Any,
    micro_batch: TensorDict,
    sample_idx: int,
    gen_cfg: Magi2GenerationConfig,
) -> tuple[tuple[int, int, int], int]:
    pipeline_cfg = getattr(engine.model_config, "pipeline", None)
    if "clip_width" in micro_batch and "clip_height" in micro_batch:
        width = int(micro_batch["clip_width"][sample_idx].item())
        height = int(micro_batch["clip_height"][sample_idx].item())
    else:
        width = int(getattr(pipeline_cfg, "width", 896) or 896)
        height = int(getattr(pipeline_cfg, "height", 512) or 512)

    if "clip_seconds" in micro_batch:
        seconds = float(micro_batch["clip_seconds"][sample_idx].item())
    else:
        num_frames = int(getattr(pipeline_cfg, "num_frames", 100) or 100)
        seconds = float(num_frames) / float(gen_cfg.fps) if num_frames > 1 else 4.0

    return resolve_clip_geometry(width=width, height=height, seconds=seconds, gen_config=gen_cfg)


def _extract_valid_text(embeds: torch.Tensor, mask: torch.Tensor | None, sample_idx: int) -> torch.Tensor:
    sample_embeds = embeds[sample_idx]
    if mask is None:
        return sample_embeds
    valid = sample_embeds[mask[sample_idx].bool()]
    if valid.shape[0] == 0:
        raise ValueError(f"Sample {sample_idx} has zero valid tokens in prompt_embeds_mask.")
    return valid


def _select_backward_step(step_sampling: str, num_steps: int, step_seed: int) -> int:
    if step_sampling == "fixed_last":
        return num_steps - 1
    if step_sampling == "uniform":
        step_gen = torch.Generator("cpu").manual_seed(step_seed)
        return int(torch.randint(0, num_steps, (1,), generator=step_gen).item())
    raise ValueError(f"Unsupported backward_sim_step_sampling: {step_sampling!r}")


def _prepare_microbatch(
    engine: Any,
    micro_batch: TensorDict,
    *,
    schedule: Magi2EulerSchedule,
    step_sampling: str,
    guidance_scale: float,
    gen_cfg: Magi2GenerationConfig,
    seed_base: int,
    rank: int,
    update_index: int,
    micro_idx: int,
    device: torch.device,
) -> list[dict[str, Any]]:
    prompt_embeds, prompt_mask = engine._prepare_prompt_tensor(
        tu.get(micro_batch, "prompt_embeds"),
        tu.get(micro_batch, "prompt_embeds_mask"),
        "prompt_embeds",
    )
    if prompt_embeds is None:
        raise KeyError("MAGI-2 DMD2 micro-batch is missing 'prompt_embeds'.")
    neg_embeds, neg_mask = engine._prepare_prompt_tensor(
        tu.get(micro_batch, "negative_prompt_embeds"),
        tu.get(micro_batch, "negative_prompt_embeds_mask"),
        "negative_prompt_embeds",
    )
    if guidance_scale != 1.0 and neg_embeds is None:
        raise ValueError(
            f"MAGI-2 teacher_guidance_scale={guidance_scale} != 1.0 requires 'negative_prompt_embeds' in the cache."
        )

    batch_size = int(prompt_embeds.shape[0])
    num_steps = int(schedule.video_delta.numel())
    prepared: list[dict[str, Any]] = []

    with torch.no_grad(), engine.use_adapter("default"):
        for sample_idx in range(batch_size):
            text = _extract_valid_text(prompt_embeds, prompt_mask, sample_idx).to(device=device)
            grid, audio_len = _sample_geometry(engine, micro_batch, sample_idx, gen_cfg)
            seq = Magi2Sequence(gen_cfg, grid=grid, audio_len=audio_len, text=text, device=device)

            neg_seq = None
            if guidance_scale != 1.0 and neg_embeds is not None:
                neg_text = _extract_valid_text(neg_embeds, neg_mask, sample_idx).to(device=device)
                neg_seq = Magi2Sequence(gen_cfg, grid=grid, audio_len=audio_len, text=neg_text, device=device)

            # Noise varies per rank; k_idx stays rank-invariant so every FSDP2 rank runs the same forward count.
            sample_seed = _derive_seed(seed_base, "rollout", rank, update_index, micro_idx, sample_idx)
            step_seed = _derive_seed(seed_base, "k_idx", update_index, micro_idx, sample_idx)
            cur_v = sample_noise(
                (gen_cfg.video_latent_channels, *grid), seed=sample_seed, stream="video", device=device
            )
            cur_a = sample_noise(
                (audio_len, gen_cfg.audio_latent_channels), seed=sample_seed, stream="audio", device=device
            )
            k_idx = _select_backward_step(step_sampling, num_steps, step_seed)

            for step_i in range(k_idx):
                v_v, v_a = seq.forward(
                    engine.module,
                    cur_v,
                    float(schedule.video_ts[step_i].item()),
                    cur_a,
                    float(schedule.audio_ts[step_i].item()),
                )
                cur_v = cur_v - v_v * schedule.video_delta[step_i]
                cur_a = cur_a - v_a * schedule.audio_delta[step_i]

            t_k_v = float(schedule.video_ts[k_idx].item())
            t_k_a = float(schedule.audio_ts[k_idx].item())
            v_last_v, v_last_a = seq.forward(engine.module, cur_v, t_k_v, cur_a, t_k_a)
            prepared.append(
                {
                    "seq": seq,
                    "neg_seq": neg_seq,
                    "x_prev_v": cur_v,
                    "x_prev_a": cur_a,
                    "t_k_v": t_k_v,
                    "t_k_a": t_k_a,
                    "x0_det_v": velocity_to_x0(cur_v, v_last_v, t_k_v),
                    "x0_det_a": velocity_to_x0(cur_a, v_last_a, t_k_a),
                    "sample_idx": sample_idx,
                }
            )
    return prepared


def _sample_score_pair(
    sample: dict[str, Any],
    *,
    score_cfg: dict[str, Any],
    seed: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator("cpu").manual_seed(_derive_seed(seed, "t"))
    t_v_batch, t_a_batch = sample_score_timesteps(
        1,
        mode=score_cfg["mode"],
        teacher_steps=score_cfg["teacher_steps"],
        video_shift=score_cfg["video_shift"],
        audio_shift=score_cfg["audio_shift"],
        sigma_min=score_cfg["sigma_min"],
        sigma_max=score_cfg["sigma_max"],
        generator=gen,
        device=device,
    )
    t_v, t_a = t_v_batch[0], t_a_batch[0]
    x0_v = sample["x0_det_v"].detach().float()
    x0_a = sample["x0_det_a"].detach().float()
    eps_v = sample_noise(tuple(x0_v.shape), seed=seed, stream="score_video", device=device)
    eps_a = sample_noise(tuple(x0_a.shape), seed=seed, stream="score_audio", device=device)
    return t_v, t_a, eps_v, eps_a, (1.0 - t_v) * x0_v + t_v * eps_v, (1.0 - t_a) * x0_a + t_a * eps_a


def _record_metrics(metrics: dict[str, list[float]], raw_metrics: dict[str, Any]) -> None:
    for key, value in raw_metrics.items():
        if isinstance(value, Metric):
            metrics[key].append(float(value.aggregate()))
        elif isinstance(value, torch.Tensor):
            metrics[key].append(float(value.detach().item()))
        else:
            metrics[key].append(float(value))


def _fake_phase(
    engine: Any,
    samples: list[dict[str, Any]],
    loss_function: Callable,
    metrics: dict[str, list[float]],
    *,
    total_samples: int,
    score_cfg: dict[str, Any],
    seed_base: int,
    rank: int,
    update_index: int,
    fake_step: int,
    micro_idx: int,
    device: torch.device,
) -> None:
    sp_size = engine.ulysses_sequence_parallel_size
    with engine.use_adapter("fake"):
        for sample in samples:
            seed = _derive_seed(seed_base, "fake", rank, update_index, fake_step, micro_idx, sample["sample_idx"])
            t_v, t_a, eps_v, eps_a, x_t_v, x_t_a = _sample_score_pair(
                sample, score_cfg=score_cfg, seed=seed, device=device
            )
            v_pred_v, v_pred_a = sample["seq"].forward(
                engine.module, x_t_v, float(t_v.item()), x_t_a, float(t_a.item())
            )
            loss_data = tu.get_tensordict({})
            tu.assign_non_tensor(
                loss_data,
                dmd_stage="fake_score",
                gradient_accumulation_steps=total_samples,
                sp_size=sp_size,
            )
            loss_fake, fake_metrics = loss_function(
                model_output={
                    "noise_pred": (v_pred_v.unsqueeze(0), v_pred_a.unsqueeze(0)),
                    "noise": (eps_v.unsqueeze(0), eps_a.unsqueeze(0)),
                    "generated_x0": (
                        sample["x0_det_v"].detach().unsqueeze(0),
                        sample["x0_det_a"].detach().unsqueeze(0),
                    ),
                },
                data=loss_data,
                dp_group=engine.get_data_parallel_group(),
            )
            _ensure_finite_loss(loss_fake, engine, "MAGI-2 fake-score loss is non-finite.")
            loss_fake.backward()
            _record_metrics(metrics, fake_metrics)


def _teacher_endpoints(
    engine: Any,
    sample: dict[str, Any],
    x_t_v: torch.Tensor,
    t_v: float,
    x_t_a: torch.Tensor,
    t_a: float,
    guidance_scale: float,
    cfg_norm: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.no_grad(), engine.disable_adapter():
        v_teacher_v, v_teacher_a = sample["seq"].forward(engine.module, x_t_v, t_v, x_t_a, t_a)
        if guidance_scale != 1.0:
            neg_seq = sample["neg_seq"]
            if neg_seq is None:
                raise ValueError("MAGI-2 teacher CFG requires negative prompt embeddings.")
            v_uncond_v, v_uncond_a = neg_seq.forward(engine.module, x_t_v, t_v, x_t_a, t_a)
            v_teacher_v = _apply_video_cfg(v_teacher_v, v_uncond_v, guidance_scale, cfg_norm)
            v_teacher_a = standard_cfg(v_teacher_a, v_uncond_a, guidance_scale, cfg_norm=cfg_norm)
        return velocity_to_x0(x_t_v, v_teacher_v, t_v), velocity_to_x0(x_t_a, v_teacher_a, t_a)


def _student_phase(
    engine: Any,
    samples: list[dict[str, Any]],
    loss_function: Callable,
    metrics: dict[str, list[float]],
    *,
    total_samples: int,
    score_cfg: dict[str, Any],
    guidance_scale: float,
    cfg_norm: str,
    norm_eps: float,
    seed_base: int,
    rank: int,
    update_index: int,
    micro_idx: int,
    device: torch.device,
) -> None:
    sp_size = engine.ulysses_sequence_parallel_size
    for sample in samples:
        seed = _derive_seed(seed_base, "student", rank, update_index, micro_idx, sample["sample_idx"])
        t_v, t_a, _, _, x_t_v, x_t_a = _sample_score_pair(sample, score_cfg=score_cfg, seed=seed, device=device)
        t_v_scalar, t_a_scalar = float(t_v.item()), float(t_a.item())

        teacher_x0_v, teacher_x0_a = _teacher_endpoints(
            engine, sample, x_t_v, t_v_scalar, x_t_a, t_a_scalar, guidance_scale, cfg_norm
        )
        with torch.no_grad(), engine.use_adapter("fake"):
            v_fake_v, v_fake_a = sample["seq"].forward(engine.module, x_t_v, t_v_scalar, x_t_a, t_a_scalar)
            fake_x0_v = velocity_to_x0(x_t_v, v_fake_v, t_v_scalar)
            fake_x0_a = velocity_to_x0(x_t_a, v_fake_a, t_a_scalar)

        with engine.use_adapter("default"):
            v_student_v, v_student_a = sample["seq"].forward(
                engine.module, sample["x_prev_v"], sample["t_k_v"], sample["x_prev_a"], sample["t_k_a"]
            )
            student_x0_v = velocity_to_x0(sample["x_prev_v"], v_student_v, sample["t_k_v"])
            student_x0_a = velocity_to_x0(sample["x_prev_a"], v_student_a, sample["t_k_a"])
            loss_data = tu.get_tensordict({})
            tu.assign_non_tensor(
                loss_data,
                dmd_stage="student",
                dmd_normalization_epsilon=norm_eps,
                gradient_accumulation_steps=total_samples,
                sp_size=sp_size,
            )
            loss_student, student_metrics = loss_function(
                model_output={
                    "generated_x0": (student_x0_v.unsqueeze(0), student_x0_a.unsqueeze(0)),
                    "teacher_x0": (teacher_x0_v.unsqueeze(0), teacher_x0_a.unsqueeze(0)),
                    "fake_x0": (fake_x0_v.unsqueeze(0), fake_x0_a.unsqueeze(0)),
                },
                data=loss_data,
                dp_group=engine.get_data_parallel_group(),
            )
            _ensure_finite_loss(loss_student, engine, "MAGI-2 student distillation loss is non-finite.")
            loss_student.backward()
        _record_metrics(metrics, student_metrics)


def after_optimizer_step(engine: Any, data: TensorDict) -> None:
    """Apply EMA update from 'default' to 'ema' adapter once update_index reaches ema_start_step."""
    decay = tu.get_non_tensor_data(data, "dmd_ema_decay", default=None)
    if decay is None or float(decay) <= 0.0:
        return
    if "ema" not in tuple(engine.model_config.get("policy_state_adapters", ())):
        raise ValueError("dmd.ema_decay > 0 requires the 'ema' policy-state adapter.")
    update_index = int(tu.get_non_tensor_data(data, "dmd_update_index", default=0))
    ema_start_step = int(tu.get_non_tensor_data(data, "dmd_ema_start_step", default=0))
    if update_index < ema_start_step:
        return
    if ema_start_step > 0 and update_index == ema_start_step:
        engine.copy_adapter(source="default", target="ema")
    else:
        engine.ema_update_adapter("default", "ema", float(decay))


def _extract_update_settings(data: TensorDict) -> dict[str, Any]:
    raw_mode = str(_required_dmd(data, "dmd_score_timestep_mode"))
    teacher_steps = int(_required_dmd(data, "dmd_teacher_num_inference_steps"))
    if raw_mode == "discrete":
        discrete_steps = int(tu.get_non_tensor_data(data, "dmd_score_discrete_steps", default=0))
        score_mode = "teacher_grid"
        if discrete_steps >= 2:
            teacher_steps = discrete_steps
    else:
        score_mode = raw_mode
    video_shift = float(_required_dmd(data, "dmd_video_timestep_shift"))
    audio_shift = float(_required_dmd(data, "dmd_audio_timestep_shift"))
    return {
        "fake_update_ratio": int(_required_dmd(data, "dmd_fake_update_ratio")),
        "clip_grad": float(_required_dmd(data, "dmd_max_grad_norm")),
        "guidance_scale": float(_required_dmd(data, "dmd_teacher_guidance_scale")),
        "cfg_norm": str(tu.get_non_tensor_data(data, "dmd_cfg_norm", default="none")),
        "norm_eps": float(tu.get_non_tensor_data(data, "dmd_normalization_epsilon", default=1e-6)),
        "video_shift": video_shift,
        "audio_shift": audio_shift,
        "sim_steps": int(_required_dmd(data, "dmd_backward_sim_steps")),
        "step_sampling": str(_required_dmd(data, "dmd_backward_sim_step_sampling")),
        "seed_base": int(_required_dmd(data, "dmd_seed")),
        "update_index": int(_required_dmd(data, "dmd_update_index")),
        "score_cfg": {
            "mode": score_mode,
            "teacher_steps": teacher_steps,
            "video_shift": video_shift,
            "audio_shift": audio_shift,
            "sigma_min": float(tu.get_non_tensor_data(data, "dmd_score_sigma_min", default=0.02)),
            "sigma_max": float(tu.get_non_tensor_data(data, "dmd_score_sigma_max", default=0.98)),
        },
    }


def run_actor_update(
    engine: Any,
    data: TensorDict,
    loss_function: Callable,
    forward_only: bool = False,
) -> dict[str, Any]:
    """Run one MAGI-2 unprojected DMD2 actor step: student rollout -> R critic steps -> 1 student step."""
    if forward_only:
        raise NotImplementedError("Offline MAGI-2 DMD2 runs validation offline on exported checkpoints.")
    _assert_no_active_dropout(engine.module)

    tu.assign_non_tensor(data, sp_size=engine.ulysses_sequence_parallel_size)
    tu.assign_non_tensor(data, use_dynamic_bsz=False)
    micro_batches, _ = prepare_micro_batches(
        data=data, dp_group=engine.get_data_parallel_group(), same_micro_num_in_dp=True
    )
    if not micro_batches:
        return {"loss": [0.0], "metrics": {}, "model_output": None}

    device = _target_device(engine)
    micro_batches = [mb.to(device) for mb in micro_batches]
    ensure_fake_optimizer(engine, data)

    cfg = _extract_update_settings(data)
    rank = engine.get_data_parallel_rank()
    gen_cfg = _resolve_gen_config(engine)
    schedule = Magi2EulerSchedule.create(
        steps=cfg["sim_steps"], video_shift=cfg["video_shift"], audio_shift=cfg["audio_shift"], device=device
    )

    prepared_per_mb = [
        _prepare_microbatch(
            engine,
            mb,
            schedule=schedule,
            step_sampling=cfg["step_sampling"],
            guidance_scale=cfg["guidance_scale"],
            gen_cfg=gen_cfg,
            seed_base=cfg["seed_base"],
            rank=rank,
            update_index=cfg["update_index"],
            micro_idx=micro_idx,
            device=device,
        )
        for micro_idx, mb in enumerate(micro_batches)
    ]
    total_samples = sum(len(samples) for samples in prepared_per_mb)
    metrics: dict[str, list[float]] = defaultdict(list)

    for fake_step in range(cfg["fake_update_ratio"]):
        for micro_idx, samples in enumerate(prepared_per_mb):
            _fake_phase(
                engine,
                samples,
                loss_function,
                metrics,
                total_samples=total_samples,
                score_cfg=cfg["score_cfg"],
                seed_base=cfg["seed_base"],
                rank=rank,
                update_index=cfg["update_index"],
                fake_step=fake_step,
                micro_idx=micro_idx,
                device=device,
            )
        metrics["fake_score/grad_norm"].append(float(engine.aux_optimizer_step("fake", cfg["clip_grad"])))

    for micro_idx, samples in enumerate(prepared_per_mb):
        _student_phase(
            engine,
            samples,
            loss_function,
            metrics,
            total_samples=total_samples,
            score_cfg=cfg["score_cfg"],
            guidance_scale=cfg["guidance_scale"],
            cfg_norm=cfg["cfg_norm"],
            norm_eps=cfg["norm_eps"],
            seed_base=cfg["seed_base"],
            rank=rank,
            update_index=cfg["update_index"],
            micro_idx=micro_idx,
            device=device,
        )

    metrics_out = {name: list(values) for name, values in metrics.items() if values}
    losses = [float(value) for value in metrics_out.get("dmd/loss", [0.0])]
    return {"loss": losses, "metrics": metrics_out, "model_output": None}
