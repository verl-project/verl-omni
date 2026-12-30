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

from collections import defaultdict
from collections.abc import Callable
from contextlib import nullcontext
from typing import Any

import torch
from tensordict import TensorDict
from torch import Tensor
from verl.utils.distributed.device import get_device_id
from verl.utils.logger.metric import Metric
from verl.utils.tensor import tensordict_utils as tu
from verl.workers.engine.utils import prepare_micro_batches

from verl_omni.pipelines.distillation import configure_optimizers, ensure_fake_optimizer, ensure_finite_loss
from verl_omni.pipelines.minimax_h3_diffusion_nft.common import (
    h3_ulysses_forward,
    h3_velocity_to_flow_match,
    validate_lora_target_modules,
)
from verl_omni.pipelines.minimax_h3_flow_grpo.common import split_joint_latents
from verl_omni.pipelines.minimax_h3_flow_grpo.diffusers_training_adapter import MiniMaxH3FlowGRPO
from verl_omni.pipelines.model_base import DiffusionModelBase
from verl_omni.trainer.diffusion.distillation.tdm import tdm_microbatch_seed, velocity_to_x0
from verl_omni.workers.config import DiffusionModelConfig


def _required(data: TensorDict, key: str):
    value = tu.get_non_tensor_data(data, key, default=None)
    if value is None:
        raise KeyError(f"PDMD training batch is missing {key!r}.")
    return value


def _prepare(engine, batch: TensorDict, generator: torch.Generator) -> tuple:
    steps = engine.model_config.pipeline.num_inference_steps
    times = batch["all_timesteps"]
    if times.shape != (1, steps) or batch["h3_audio_timesteps"].shape != times.shape:
        raise ValueError("PDMD requires one complete video/audio trajectory per microbatch.")
    if "ref_block_meta" in batch or not batch["h3_video_update_mask"].all():
        raise ValueError("MiniMax H3 PDMD supports unconditioned T2VA layouts only.")
    if batch["all_latents"].shape != batch["all_next_latents"].shape or batch["all_latents"].shape[:2] != times.shape:
        raise ValueError("PDMD requires matching current and next states for every transition.")
    if not torch.equal(batch["h3_step_indices"], torch.arange(steps, device=times.device)[None]):
        raise ValueError("PDMD requires ordered, contiguous transitions starting at step zero.")
    grid = torch.stack([sched.sigmas.to(times.device) for sched in engine.scheduler], dim=-1)
    recorded = torch.stack([times[0], batch["h3_audio_timesteps"][0]], dim=-1)
    if grid.shape != (steps + 1, 2) or not torch.allclose(1 - recorded.float(), grid[:-1], atol=1e-6):
        raise ValueError("PDMD rollout timesteps do not match the actor video/audio sigma schedules.")
    index = int(torch.randint(steps, (), generator=generator, device=times.device))
    inputs, _ = engine.prepare_model_inputs(batch, index)
    state = (inputs.pop("hidden_states").float(), inputs.pop("audio_hidden_states").float())
    endpoint = split_joint_latents(batch["all_next_latents"][:, -1], state[0].size(1), state[1].size(1))
    layout = {key: value for key, value in inputs.items() if not key.startswith("_h3_")}
    # H3 assigns video time to text and video rows, including when both sigmas coincide.
    indices = torch.zeros_like(layout["timestep_indices"])
    indices[layout["audio_indices"].long()] = 1
    layout["timestep_indices"] = indices
    return layout, state, tuple(x.detach().float() for x in endpoint), grid, index, generator


def _score_time(grid: Tensor, index: int, rng: torch.Generator) -> Tensor:
    """Keep video and audio at the same fraction of a shifted H3 interval."""
    ratio = torch.rand((), generator=rng, device=grid.device)
    return torch.lerp(grid[index], grid[index + 1], ratio)


def _predict(engine, layout: dict, state: tuple[Tensor, Tensor], sigma: Tensor) -> tuple[Tensor, Tensor]:
    inputs = dict(layout, hidden_states=state[0], audio_hidden_states=state[1], timestep=1 - sigma)
    video, audio = h3_ulysses_forward(engine.module, inputs, engine.ulysses_sequence_parallel_size)
    return h3_velocity_to_flow_match(video.float()), h3_velocity_to_flow_match(audio.float())


def _critic(engine, sample: tuple) -> dict:
    layout, _, endpoint, grid, _, rng = sample
    index = int(torch.randint(len(grid) - 1, (), generator=rng, device=grid.device))
    sigma = _score_time(grid, index, rng)
    target = tuple(torch.randn(x.shape, generator=rng, device=x.device) - x for x in endpoint)
    state = tuple(x + s * v for x, s, v in zip(endpoint, sigma, target, strict=True))
    return {"prediction": _predict(engine, layout, state, sigma), "target": target, "critic": None}


def _student(engine, sample: tuple) -> dict:
    layout, state, _, grid, index, rng = sample
    sigma = grid[index]
    velocity = _predict(engine, layout, state, sigma)
    clean = tuple(velocity_to_x0(x, v, s) for x, v, s in zip(state, velocity, sigma, strict=True))
    with torch.no_grad():
        tau = _score_time(grid, index, rng)
        # The score query lies on the student's Euler segment, without fresh noise.
        query = tuple(x + ds * v for x, ds, v in zip(state, tau - sigma, velocity, strict=True))
        with engine.disable_adapter():
            teacher = _predict(engine, layout, query, tau)
        with engine.use_adapter("fake"):
            fake = _predict(engine, layout, query, tau)
        target = tuple(velocity_to_x0(x, v, s) for x, v, s in zip(query, teacher, tau, strict=True))
        critic = tuple(velocity_to_x0(x, v, s) for x, v, s in zip(query, fake, tau, strict=True))
    return {"prediction": clean, "target": target, "critic": critic}


@DiffusionModelBase.register("MiniMaxH3Pipeline", algorithm="pdmd")
class MiniMaxH3PDMD(MiniMaxH3FlowGRPO):
    """Replay a deterministic H3 T2VA rollout with separate student and fake-score LoRAs."""

    @classmethod
    def validate_lora_config(cls, model_config: DiffusionModelConfig) -> None:
        """PDMD uses the Diffusers FSDP2 actor and its H3 weight mapping."""
        if model_config.lora_rank > 0:
            validate_lora_target_modules(model_config.target_modules)

    @classmethod
    def configure_optimizers(cls, engine: Any) -> None:
        """Keep the student on the engine's main optimizer."""
        configure_optimizers(engine)

    @classmethod
    def forward_backward_batch(
        cls, engine: Any, data: TensorDict, loss_function: Callable, forward_only: bool = False
    ) -> dict[str, Any]:
        """Fit the critic first, then accumulate one projected student gradient per microbatch."""
        if forward_only:
            raise NotImplementedError("PDMD validation runs via rollout.")
        group = engine.get_data_parallel_group()
        tu.assign_non_tensor(data, sp_size=engine.ulysses_sequence_parallel_size, use_dynamic_bsz=False)
        batches, _ = prepare_micro_batches(data=data, dp_group=group, same_micro_num_in_dp=True)
        if not batches:
            raise ValueError("Empty PDMD actor batch.")
        seed = _required(data, "pdmd_seed")
        update = _required(data, "pdmd_update_index")
        rank = engine.get_data_parallel_rank()
        device = get_device_id()
        prepared = []
        for i, batch in enumerate(batches):
            batch = batch.to(device)
            rng = torch.Generator(device=batch["all_timesteps"].device)
            rng.manual_seed(tdm_microbatch_seed(seed, rank, update, i))
            prepared.append(_prepare(engine, batch, rng))

        ensure_fake_optimizer(engine, _required(data, "pdmd_fake_score_lr"), tuple(engine.optimizer_config.betas))
        metadata = tu.get_tensordict({})
        tu.assign_non_tensor(
            metadata, sp_size=engine.ulysses_sequence_parallel_size, gradient_accumulation_steps=len(batches)
        )
        metrics = defaultdict(list)
        defer_sync = tu.get_non_tensor_data(data, "use_no_sync_for_gradient_accumulation", default=False)

        def backward_batch(forward: Callable) -> None:
            for i, sample in enumerate(prepared):
                is_last = i == len(prepared) - 1
                sync_ctx = engine._gradient_sync_context(is_last_micro_batch=is_last) if defer_sync else nullcontext()
                with sync_ctx:
                    loss, stats = loss_function(model_output=forward(engine, sample), data=metadata, dp_group=group)
                    ensure_finite_loss(loss, engine, "Non-finite PDMD loss.")
                    loss.backward()
                for key, value in stats.items():
                    metrics[key].append(value.aggregate() if isinstance(value, Metric) else float(value))

        for _ in range(_required(data, "pdmd_critic_steps")):
            with engine.use_adapter("fake"):
                backward_batch(_critic)
                metrics["pdmd/fake_grad_norm"].append(
                    engine.aux_optimizer_step("fake", engine.optimizer_config.clip_grad)
                )
        # Checkpointed layers must recompute under the same adapter used during forward.
        with engine.use_adapter("default"):
            backward_batch(_student)
        # The engine sums microbatch losses, while the named metrics are averaged.
        losses = [value / len(batches) for value in metrics["pdmd/student_loss"]]
        return {"loss": losses, "metrics": dict(metrics), "model_output": None}
