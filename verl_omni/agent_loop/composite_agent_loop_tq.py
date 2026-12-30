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
"""TransferQueue composite agent loop for v1 AR + DiT training.

One prompt uid owns ``rollout.m`` AR traces and ``rollout.m * rollout.n`` diffusion
samples. Diffusion rows stay on the train/val partition so the replay buffer can
group them. AR rows go to a side partition so they are not counted as diffusion
trajectories.
"""

import asyncio
import logging
import os
from typing import Any

import ray
import torch
import transfer_queue as tq
from tensordict import NonTensorData, TensorDict
from verl.utils.tensor.tensordict_utils import list_of_dict_to_tensordict

from verl_omni.agent_loop.composite_agent_loop import CompositeAgentLoopWorker, _config_to_sampling_dict
from verl_omni.agent_loop.diffusion_agent_loop_tq import (
    DiffusionAgentLoopWorkerTQ,
    _raise_reward_failure,
    _StreamingRewardError,
    write_diffusion_trajectories_to_tq,
)
from verl_omni.agent_loop.utils import (
    derive_validation_seed,
    maybe_per_rollout_seeds,
    maybe_validation_seeds,
    per_rollout_seeds_or_entropy,
)
from verl_omni.pipelines.rollout_media import ArtifactContractError
from verl_omni.utils.misc.asyncio_utils import await_owned

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))


def _row_tensor(value: torch.Tensor) -> torch.Tensor:
    """Drop a leading batch dim of 1 without collapsing a length-1 sequence."""
    if value.ndim >= 1 and value.shape[0] == 1:
        return value[0]
    return value


def composite_session_id(trace_idx: int, image_idx: int, images_per_trace: int) -> int:
    """Diffusion session id for one image of one AR trace. Trace-major, then image."""
    return trace_idx * images_per_trace + image_idx


def composite_ar_partition(diffusion_partition: str) -> str:
    """Return the AR side partition that pairs with a diffusion partition."""
    if diffusion_partition == "train":
        return "ar"
    if diffusion_partition == "val":
        return "val_ar"
    raise ValueError(f"Composite AR rows are stored beside train or val, got {diffusion_partition!r}.")


def composite_ar_row_keys(prompt_uids: list[str], traces_per_prompt: int) -> list[str]:
    """Return AR keys in prompt order, trace ``0 .. m-1`` within each prompt."""
    if traces_per_prompt < 1:
        raise ValueError(f"traces_per_prompt must be positive, got {traces_per_prompt}.")
    return [f"{uid}_{trace_idx}" for uid in prompt_uids for trace_idx in range(traces_per_prompt)]


@ray.remote
class CompositeAgentLoopWorkerTQ(CompositeAgentLoopWorker):
    """Composite worker that writes AR and diffusion rows to TransferQueue."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        tq.init()
        self.background_tasks = set()
        self._fatal_reward_error: tuple[type[Exception], str] | None = None

    def raise_if_reward_failed(self) -> None:
        """Surface fatal background scoring errors at the trainer's sampling boundary."""
        if self._fatal_reward_error is not None:
            error_type, message = self._fatal_reward_error
            raise error_type(message)

    async def _compute_score(self, *args, **kwargs) -> None:
        try:
            await super()._compute_score(*args, **kwargs)
        except ArtifactContractError:
            raise
        except Exception as exc:
            if self.async_reward_client.requires_drain:
                raise _StreamingRewardError(f"Streaming reward failed: {exc}") from exc
            raise

    async def close_reward_streaming(self) -> None:
        """Cancel unfinished composite prompts and drain reward work before teardown."""
        tasks = tuple(self.background_tasks)
        for task in tasks:
            task.cancel()
        await super().close_reward_streaming()
        if tasks:
            await await_owned(asyncio.gather(*tasks, return_exceptions=True))

    async def close(self):
        """Cancel and settle owned prompt tasks before TransferQueue closes."""
        await self.close_reward_streaming()

    async def generate_sequences(self, batch: TensorDict) -> None:
        """Fan out ``m`` traces per prompt and return without waiting for them."""
        self.raise_if_reward_failed()
        validate = batch["validate"] if "validate" in batch else False
        if isinstance(validate, NonTensorData):
            validate = validate.data
        batch.pop("validate", None)

        config = self.rollout_config
        global_steps = batch["global_steps"] if "global_steps" in batch else None
        if isinstance(global_steps, NonTensorData):
            global_steps = global_steps.data
        batch.pop("global_steps", None)

        sampling_params = self._composite_sampling_params(bool(validate), global_steps)
        if validate:
            trace_count = int(config.val_kwargs.m)
            images_per_trace = int(config.val_kwargs.n)
            rollout_base_seed = None
        else:
            trace_count = int(config.m)
            images_per_trace = int(config.n)
            rollout_seed_meta = batch.get("rollout_seed")
            rollout_base_seed = None
            if rollout_seed_meta is not None:
                rollout_base_seed = int(
                    rollout_seed_meta.data if isinstance(rollout_seed_meta, NonTensorData) else rollout_seed_meta
                )
            sampling_params["global_steps"] = global_steps

        if "agent_name" not in batch:
            batch["agent_name"] = NonTensorData(config.agent.default_agent_loop)

        index = batch["index"] if "index" in batch else list(range(len(batch)))
        seed_index = batch["rollout_seed_index"] if "rollout_seed_index" in batch else index

        for row in range(len(batch)):
            prompt = DiffusionAgentLoopWorkerTQ._extract_prompt(batch, row)
            task = asyncio.create_task(
                self._run_prompt(
                    prompt,
                    sampling_params,
                    validate=bool(validate),
                    prompt_index=int(seed_index[row]),
                    trace_count=trace_count,
                    images_per_trace=images_per_trace,
                    rollout_base_seed=rollout_base_seed,
                    global_steps=global_steps,
                )
            )
            self.background_tasks.add(task)
            task.add_done_callback(self.background_tasks.discard)

    def _composite_sampling_params(self, validate: bool, global_steps: int | None) -> dict[str, Any]:
        config = self.rollout_config
        sampling_params = {
            **_config_to_sampling_dict(config.pipeline),
            **_config_to_sampling_dict(config.algo),
            **_config_to_sampling_dict(config.ar),
            "logprobs": config.calculate_log_probs,
            "ar_logprobs": config.ar_calculate_log_probs,
        }
        if validate:
            sampling_params.update(_config_to_sampling_dict(config.val_kwargs.pipeline))
            sampling_params.update(_config_to_sampling_dict(config.val_kwargs.algo))
            sampling_params["seed"] = config.val_kwargs.seed
            sampling_params["logprobs"] = False
            sampling_params["top_p"] = config.val_kwargs.ar.top_p
            sampling_params["top_k"] = config.val_kwargs.ar.top_k
            sampling_params["temperature"] = config.val_kwargs.ar.temperature
            sampling_params["repetition_penalty"] = config.val_kwargs.ar.repetition_penalty
            sampling_params["response_length"] = config.val_kwargs.ar.response_length
            sampling_params["ar_logprobs"] = False
        if global_steps is not None:
            sampling_params["global_steps"] = global_steps
        return sampling_params

    async def _run_prompt(
        self,
        prompt: dict,
        sampling_params: dict,
        *,
        validate: bool,
        prompt_index: int,
        trace_count: int,
        images_per_trace: int,
        rollout_base_seed: int | None,
        global_steps: int | None,
    ) -> None:
        uid = prompt["uid"]
        partition_id = "val" if validate else "train"
        await tq.async_kv_put(key=uid, partition_id=partition_id, tag={"status": "running"})
        named = self.async_reward_client is not None and self.async_reward_client.requires_drain
        tasks = []
        try:
            tasks = [
                asyncio.create_task(
                    self._run_trace(
                        prompt,
                        sampling_params,
                        validate=validate,
                        prompt_index=prompt_index,
                        trace_idx=trace_idx,
                        images_per_trace=images_per_trace,
                        rollout_base_seed=rollout_base_seed,
                    )
                )
                for trace_idx in range(trace_count)
            ]
            outcomes = await asyncio.gather(*tasks, return_exceptions=True)
            tasks.clear()
            errors = [outcome for outcome in outcomes if isinstance(outcome, BaseException)]
            if named:
                _raise_reward_failure(errors)
            if errors:
                raise errors[0]
            results = sorted(outcomes, key=lambda item: item[0])
        except Exception as e:
            logger.exception("Composite rollout failed for uid=%s", uid)
            if (
                named
                and isinstance(e, ArtifactContractError | _StreamingRewardError)
                and self._fatal_reward_error is None
            ):
                error_type = ArtifactContractError if isinstance(e, ArtifactContractError) else RuntimeError
                self._fatal_reward_error = (error_type, str(e))
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            diffusion_keys = [f"{uid}_{session_id}_0" for session_id in range(trace_count * images_per_trace)]
            try:
                tq.kv_clear(keys=diffusion_keys, partition_id=partition_id)
            finally:
                await tq.async_kv_put(key=uid, partition_id=partition_id, tag={"status": "failure"})
            return
        # Cancellation waits for the whole write, so it cannot leave part of a prompt's rows behind.
        await await_owned(
            self._write_prompt(
                results,
                uid=uid,
                validate=validate,
                images_per_trace=images_per_trace,
                global_steps=global_steps,
                prompt=prompt,
            ),
            propagate=Exception,
        )

    async def _write_prompt(
        self,
        results,
        *,
        uid: str,
        validate: bool,
        images_per_trace: int,
        global_steps: int | None,
        prompt: dict,
    ) -> None:
        """Write a prompt's rows and tag it finished, or clear both partitions and tag it failed."""
        partition_id = "val" if validate else "train"
        try:
            await self._write_ar_rows(
                results,
                uid=uid,
                validate=validate,
                global_steps=global_steps,
                prompt=prompt,
            )
            diffusion_rows = []
            for trace_idx, _ar_output, diffusion_outputs in results:
                for image_idx, diffusion_output in enumerate(diffusion_outputs):
                    diffusion_rows.append(
                        (composite_session_id(trace_idx, image_idx, images_per_trace), diffusion_output)
                    )
            # ActorClass._write_trajectories_to_tq is already bound, so the module helper
            # is the callable composite workers can invoke with this instance.
            group_version = await write_diffusion_trajectories_to_tq(
                diffusion_rows,
                uid=uid,
                trajectory={"validate": validate, "step": global_steps},
                validate=validate,
                global_steps=global_steps,
                condition_row_fields=self.model_config.condition_row_fields,
                max_prompt_embed_length=self.max_prompt_embed_length,
                **{key: value for key, value in prompt.items() if key not in {"uid", "global_steps"}},
            )
            tag = {"status": "finished", "global_steps": group_version + 1}
            await tq.async_kv_put(key=uid, partition_id=partition_id, tag=tag)
        except Exception as write_error:
            logger.exception("Composite write failed for uid=%s", uid)
            clear_errors = await asyncio.gather(
                tq.async_kv_clear(
                    keys=composite_ar_row_keys([uid], len(results)),
                    partition_id=composite_ar_partition(partition_id),
                ),
                tq.async_kv_clear(
                    keys=[f"{uid}_{session_id}_0" for session_id in range(len(results) * images_per_trace)],
                    partition_id=partition_id,
                ),
                return_exceptions=True,
            )
            await tq.async_kv_put(key=uid, partition_id=partition_id, tag={"status": "failure"})
            for error in clear_errors:
                if error is not None:
                    raise error from write_error

    async def _run_trace(
        self,
        prompt: dict,
        sampling_params: dict,
        *,
        validate: bool,
        prompt_index: int,
        trace_idx: int,
        images_per_trace: int,
        rollout_base_seed: int | None,
    ):
        trace_kwargs = dict(prompt)
        agent_name = trace_kwargs.pop("agent_name")
        trace_kwargs["diffusion_n"] = images_per_trace
        ar_index = prompt_index * int(self.rollout_config.val_kwargs.m if validate else self.rollout_config.m)
        ar_index += trace_idx
        dit_indices = [ar_index * images_per_trace + image_idx for image_idx in range(images_per_trace)]
        task_sampling_params = dict(sampling_params)
        if validate:
            val_seed = self.rollout_config.val_kwargs.seed
            if val_seed is not None:
                task_sampling_params["seed"] = derive_validation_seed(val_seed, ar_index)
                trace_kwargs["per_rollout_seeds"] = [
                    derive_validation_seed(val_seed, dit_index) for dit_index in dit_indices
                ]
            else:
                trace_count = int(self.rollout_config.val_kwargs.m)
                fanout = trace_count > 1 or images_per_trace > 1
                trace_kwargs["per_rollout_seeds"] = maybe_validation_seeds(
                    None, images_per_trace, val_n=2 if fanout else 1
                )
        else:
            meta = {} if rollout_base_seed is None else {"rollout_seed": rollout_base_seed}
            ar_seeds = maybe_per_rollout_seeds(meta, 1, [ar_index])
            if ar_seeds is not None:
                task_sampling_params["seed"] = ar_seeds[0]
            trace_kwargs["per_rollout_seeds"] = per_rollout_seeds_or_entropy(meta, images_per_trace, dit_indices)
        ar_output, diffusion_outputs = await self._run_agent_loop(
            task_sampling_params,
            agent_name=agent_name,
            validate=validate,
            **trace_kwargs,
        )
        return trace_idx, ar_output, diffusion_outputs

    async def _write_ar_rows(
        self,
        results,
        *,
        uid: str,
        validate: bool,
        global_steps: int | None,
        prompt: dict,
    ) -> None:
        partition_id = composite_ar_partition("val" if validate else "train")
        keys = composite_ar_row_keys([uid], len(results))
        fields = []
        tags = []
        for trace_idx, ar_output, _diffusion_outputs in results:
            field: dict[str, Any] = {
                "prompts": _row_tensor(ar_output.prompt_ids),
                "responses": _row_tensor(ar_output.response_ids),
                "input_ids": _row_tensor(ar_output.input_ids),
                "attention_mask": _row_tensor(ar_output.attention_mask),
                "position_ids": _row_tensor(ar_output.position_ids),
                "response_mask": _row_tensor(ar_output.response_mask),
                "uid": uid,
                "ar_trace_index": torch.tensor([trace_idx], dtype=torch.int64),
            }
            if ar_output.ar_response_logprobs is not None:
                field["rollout_ar_log_probs"] = _row_tensor(ar_output.ar_response_logprobs)
            if ar_output.ar_reward_score is not None:
                # Per-row shape must be [1] so stacking yields [B, 1].
                field["rm_scores"] = torch.tensor([float(ar_output.ar_reward_score)], dtype=torch.float32)
            extra = {
                "text_encoder_responses": ar_output.extra_fields.get("text_encoder_responses"),
                "min_global_steps": global_steps,
                "max_global_steps": global_steps,
            }
            reward_extra = ar_output.extra_fields.get("reward_extra_info")
            if reward_extra is not None:
                extra["reward_extra_info"] = reward_extra
            for prompt_key in ("reward_model", "data_source", "raw_prompt", "extra_info"):
                if prompt_key in prompt:
                    extra[prompt_key] = prompt[prompt_key]
            field["extra_fields"] = extra
            fields.append(field)
            tags.append({"ar_trace_index": trace_idx, "global_steps": global_steps})
        await tq.async_kv_batch_put(
            keys=keys,
            fields=list_of_dict_to_tensordict(fields),
            tags=tags,
            partition_id=partition_id,
        )
