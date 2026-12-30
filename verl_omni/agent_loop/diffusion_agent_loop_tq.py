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

import asyncio
import logging
import os
import secrets
from collections.abc import Iterable, Sequence
from functools import partial
from typing import Any

import ray
import torch
import transfer_queue as tq
from tensordict import NonTensorData, NonTensorStack, TensorDict
from verl.experimental.agent_loop import get_trajectory_info
from verl.trainer.ppo.v1 import AgentLoopManagerTQ
from verl.utils.distributed.ray_utils import auto_await
from verl.utils.tensor.tensordict_utils import list_of_dict_to_tensordict

from verl_omni.agent_loop.diffusion_agent_loop import (
    DiffusionAgentLoopWorker,
    _config_to_sampling_dict,
    _InternalDiffusionAgentLoopOutput,
    _pad_condition_row_fields,
)
from verl_omni.agent_loop.utils import derive_rollout_seed, derive_validation_seed
from verl_omni.protocol.rollout_media import ROLLOUT_MEDIA_METADATA_KEYS, ArtifactContractError
from verl_omni.tools.tq_rollout_probe import CAPTURE_DIR_ENV, put_with_rollout_probe
from verl_omni.utils.misc.asyncio_utils import await_owned
from verl_omni.workers.config.reward import named_streaming_enabled

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))


async def write_diffusion_trajectories_to_tq(
    outputs: list[tuple[int, _InternalDiffusionAgentLoopOutput]],
    *,
    uid: str,
    trajectory: dict | None,
    validate: bool,
    global_steps: int | None = None,
    condition_row_fields: Sequence[str],
    max_prompt_embed_length: int,
    **kwargs,
) -> int:
    """Write the finished sessions of one prompt as batched TransferQueue rows.

    Kept as a module-level helper so composite (and other non-subclass) workers can
    call it directly. Accessing ``DiffusionAgentLoopWorkerTQ._write_trajectories_to_tq``
    returns a method already bound to the Ray ``ActorClass``, so
    ``ActorClass._write_trajectories_to_tq(self, ...)`` double-binds ``self`` and raises.
    """
    _pad_condition_row_fields(
        [internal.extra_fields for _, internal in outputs], condition_row_fields, max_prompt_embed_length
    )
    partition_id = "val" if validate else "train"
    # Track the rollout model version this trajectory was generated against.
    step = trajectory["step"] if trajectory else global_steps

    # Sessions of one group usually produce identical field sets; per-session
    # reward scoring can differ, so partition rows by field signature to keep
    # each put stackable.
    rows: dict[tuple[str, ...], list[tuple[str, dict[str, Any], dict[str, Any]]]] = {}
    for session_id, internal in outputs:
        # Diffusion single-turn agent loops produce one output per session.
        key = f"{uid}_{session_id}_0"

        field: dict[str, Any] = {
            "prompts": internal.prompt_ids.squeeze(0),
            "responses": internal.response_diffusion_output.squeeze(0),
            "__num_turns__": internal.num_turns,
            "uid": uid,
        }
        if internal.response_logprobs is not None:
            field["rollout_log_probs"] = internal.response_logprobs.squeeze(0)
        if internal.reward_score is not None:
            field["rm_scores"] = torch.tensor([internal.reward_score], dtype=torch.float32)

        extra = internal.extra_fields
        # Whole-sample retries may finish on a newer model than the prompt
        # submission. Each row carries the version of its actual sample.
        sample_step = extra.get("global_steps", step)
        min_step = extra.get("min_global_steps", sample_step)
        max_step = extra.get("max_global_steps", sample_step)
        for extra_key, value in extra.items():
            if isinstance(value, torch.Tensor):
                field[extra_key] = value.squeeze(0) if value.dim() >= 1 and value.shape[0] == 1 else value
            elif extra_key == "audio_sample_rate":
                field[extra_key] = value

        # Non-tensor dataset fields forwarded as-is.
        for non_tensor_key in ["reward_model", "reward_inputs", "data_source", "extra_info", "raw_prompt"]:
            if non_tensor_key in kwargs:
                field[non_tensor_key] = kwargs[non_tensor_key]

        field["extra_fields"] = DiffusionAgentLoopWorkerTQ._trajectory_metadata(extra, min_step, max_step)

        prompt_len = int(internal.prompt_ids.shape[-1])
        tag = {
            "status": "success",
            "prompt_len": prompt_len,
            "response_len": 1,
            "response_shape": tuple(int(dim) for dim in field["responses"].shape),
            "seq_len": prompt_len + 1,
            "global_steps": sample_step,
            "min_global_steps": min_step,
            "max_global_steps": max_step,
        }
        for name in ("rollout_retries", "rollout_retry_wait_s"):
            if name in extra:
                tag[name] = extra[name]
        # Identity of the prompt group for the trainer's v0 prompt-major
        # row reordering: position inside its generation batch plus the
        # per-run generation-batch number. ``index`` alone repeats across
        # generation batches (DAPO refills, incomplete-group replacement,
        # multi-chunk dispatches), so the pair is what stays unique.
        prompt_index = kwargs.get("index")
        if prompt_index is not None:
            tag["prompt_index"] = int(prompt_index)
        gen_batch_seq = kwargs.get("gen_batch_seq")
        if gen_batch_seq is not None:
            tag["gen_batch_seq"] = int(gen_batch_seq)
        rows.setdefault(tuple(field.keys()), []).append((key, field, tag))

    capture_dir = None if validate else os.getenv(CAPTURE_DIR_ENV)
    put_batch = tq.async_kv_batch_put
    if capture_dir:
        put_batch = partial(put_with_rollout_probe, put_batch, directory=capture_dir)
    for group_rows in rows.values():
        keys = [key for key, _field, _tag in group_rows]
        fields = list_of_dict_to_tensordict([field for _key, field, _tag in group_rows])
        tags = [tag for _key, _field, tag in group_rows]
        await put_batch(keys=keys, fields=fields, tags=tags, partition_id=partition_id)
    return min(tag["min_global_steps"] for group_rows in rows.values() for _key, _field, tag in group_rows)


class _StreamingRewardError(RuntimeError):
    """A named scoring failure must stop sampling even when failed rollouts can be replaced."""


def _raise_reward_failure(errors: list[BaseException]) -> None:
    for error_type in (ArtifactContractError, _StreamingRewardError):
        for error in errors:
            if isinstance(error, error_type):
                raise error


def wait_for_agent_rpcs(requests: Iterable[ray.ObjectRef], timeout: float | None = None) -> None:
    """Wait for submitted RPCs even if submitting a later one fails."""
    refs = []
    try:
        for request in requests:
            refs.append(request)
    finally:
        if refs:
            ray.wait(refs, num_returns=len(refs), timeout=timeout)
    ray.get(refs, timeout=timeout)


@ray.remote
class DiffusionAgentLoopWorkerTQ(DiffusionAgentLoopWorker):
    """TransferQueue-backed diffusion agent loop worker."""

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
        """Cancel unfinished prompts and drain accepted reward work before teardown."""
        tasks = tuple(self.background_tasks)
        for task in tasks:
            task.cancel()
        await super().close_reward_streaming()
        await await_owned(asyncio.gather(*tasks, return_exceptions=True))

    async def close(self):
        """Cancel and settle owned prompt tasks before TransferQueue closes."""
        await self.close_reward_streaming()

    async def generate_sequences(self, batch: TensorDict) -> None:
        """Spawn diffusion agent loops for each prompt in the batch without waiting."""
        self.raise_if_reward_failed()
        validate = batch["validate"] if "validate" in batch else False
        if isinstance(validate, NonTensorData):
            validate = validate.data
        batch.pop("validate", None)

        config = self.rollout_config
        sampling_params = {
            **_config_to_sampling_dict(config.pipeline),
            **_config_to_sampling_dict(config.algo),
            "logprobs": config.calculate_log_probs,
        }

        rollout_base_seed = None
        global_steps = batch["global_steps"] if "global_steps" in batch else None
        if isinstance(global_steps, NonTensorData):
            global_steps = global_steps.data
        if global_steps is not None:
            sampling_params["global_steps"] = global_steps

        if validate:
            sampling_params.update(_config_to_sampling_dict(config.val_kwargs.pipeline))
            sampling_params.update(_config_to_sampling_dict(config.val_kwargs.algo))
            sampling_params["seed"] = config.val_kwargs.seed
            sampling_params["logprobs"] = False
            # Re-assert global_steps in case the val_kwargs update above is ever
            # extended to carry a "global_steps" key in the future.
            if global_steps is not None:
                sampling_params["global_steps"] = global_steps
        else:
            sampling_params["global_steps"] = global_steps
            rollout_seed_meta = batch.get("rollout_seed")
            if rollout_seed_meta is not None:
                rollout_base_seed = int(
                    rollout_seed_meta.data if isinstance(rollout_seed_meta, NonTensorData) else rollout_seed_meta
                )

        # by default, we assume it's a single turn agent
        if "agent_name" not in batch:
            default_agent_loop = config.agent.default_agent_loop
            batch["agent_name"] = NonTensorData(default_agent_loop)

        index = batch["index"] if "index" in batch else list(range(len(batch)))
        seed_index = batch["rollout_seed_index"] if "rollout_seed_index" in batch else index
        trajectory_info = await get_trajectory_info(global_steps, index, bool(validate))

        for i in range(len(batch)):
            prompt = self._extract_prompt(batch, i)
            task = asyncio.create_task(
                self._run_prompt(
                    prompt,
                    sampling_params,
                    trajectory=trajectory_info[i],
                    prompt_index=int(seed_index[i]),
                    rollout_base_seed=rollout_base_seed,
                )
            )
            self.background_tasks.add(task)
            task.add_done_callback(self.background_tasks.discard)

    @staticmethod
    def _extract_prompt(batch: TensorDict, i: int) -> dict:
        """Extract per-sample fields from a TensorDict row."""
        prompt = {}
        reserved = {
            "condition_row_fields",
            "max_prompt_embed_length",
            "output",
            "outputs",
            "sampling_params",
            "session_id",
            "trajectory",
            "validate",
        }
        for k, v in batch.items():
            if k in reserved:
                raise ValueError(
                    f"Prompt field {k!r} is reserved by the diffusion agent-loop path; "
                    "rename or drop the dataset column."
                )
            if isinstance(v, torch.Tensor):
                prompt[k] = v[i]
            elif isinstance(v, NonTensorStack):
                prompt[k] = v[i].data
            elif isinstance(v, NonTensorData):
                prompt[k] = v.data
            else:
                logger.exception(f"Unsupported type {type(v)} for key {k}")
        return prompt

    async def _run_prompt(
        self,
        prompt: dict,
        sampling_params: dict,
        trajectory: dict,
        prompt_index: int,
        rollout_base_seed: int | None = None,
    ) -> None:
        """Spawn ``rollout.n`` sessions per prompt and write trajectories to TQ."""
        uid = prompt["uid"]
        partition_id = "val" if trajectory["validate"] else "train"
        await tq.async_kv_put(key=uid, partition_id=partition_id, tag={"status": "running"})
        named = self.async_reward_client is not None and self.async_reward_client.requires_drain
        tasks = []
        try:
            config = self.rollout_config
            n = config.val_kwargs.n if trajectory["validate"] else config.n
            group_size = None if trajectory["validate"] else getattr(config, "seed_group_size", None)
            if group_size is not None and rollout_base_seed is None:
                rollout_base_seed = secrets.randbits(63)
            for session_id in range(n):
                run_sampling_params = dict(sampling_params)
                if trajectory["validate"]:
                    if run_sampling_params.get("seed") is not None:
                        run_sampling_params["seed"] = derive_validation_seed(run_sampling_params["seed"], session_id)
                    elif n > 1:
                        run_sampling_params["seed"] = secrets.randbits(63)
                elif group_size is not None:
                    offset = prompt_index * n
                    run_sampling_params["seed"] = derive_rollout_seed(rollout_base_seed, 2 * (offset + session_id))
                    run_sampling_params["initial_seed"] = derive_rollout_seed(
                        rollout_base_seed, 2 * (offset + session_id // group_size) + 1
                    )
                elif rollout_base_seed is not None:
                    # Seed from the position among the step's prompts (v0
                    # semantics): each worker only sees a chunk of the batch, so
                    # a chunk-local position would reuse the same seed offsets
                    # in every worker and roll out duplicated noise.
                    run_sampling_params["seed"] = derive_rollout_seed(rollout_base_seed, prompt_index * n + session_id)
                else:
                    # Unseeded training sessions still need explicit, diverse
                    # seeds: vLLM-Omni fills absent request seeds with
                    # random.randint in the engine-server process, where
                    # Ray-forked replicas share RNG state and unseeded requests
                    # routed to different replicas would collide bit-exactly.
                    run_sampling_params["seed"] = secrets.randbits(63)
                task = asyncio.create_task(
                    self._run_agent_loop(
                        run_sampling_params,
                        session_id=session_id,
                        trajectory=trajectory,
                        **prompt,
                    )
                )
                tasks.append(task)

            results = await asyncio.gather(*tasks, return_exceptions=True)
            tasks.clear()
            successes = [
                (session_id, result)
                for session_id, result in enumerate(results)
                if not isinstance(result, BaseException)
            ]
            errors = [result for result in results if isinstance(result, BaseException)]
            if named:
                _raise_reward_failure(errors)
            for error in errors:
                logger.error("Session failed for uid=%s", uid, exc_info=error)
            # One put per prompt group instead of one per session: every TQ put
            # is a ZMQ roundtrip carrying the full image payload, and the
            # data actor waits for the whole group anyway, so per-session
            # puts serialize the gen tail (64 -> 16 puts at rollout.n=4).
            if successes:
                group_version = await self._write_trajectories_to_tq(
                    successes,
                    uid=uid,
                    trajectory=trajectory,
                    validate=trajectory["validate"],
                    global_steps=sampling_params.get("global_steps"),
                    **{k: v for k, v in prompt.items() if k not in {"uid", "global_steps"}},
                )
            # Replay counts training iterations: model version v is current at step v + 1.
            tag = {"status": "failure"} if errors else {"status": "finished", "global_steps": group_version + 1}
            await tq.async_kv_put(key=uid, partition_id=partition_id, tag=tag)
        except Exception as e:
            logger.exception(f"Error in _run_prompt for uid={uid}: {e}")
            if (
                named
                and isinstance(e, ArtifactContractError | _StreamingRewardError)
                and self._fatal_reward_error is None
            ):
                error_type = ArtifactContractError if isinstance(e, ArtifactContractError) else RuntimeError
                self._fatal_reward_error = (error_type, str(e))
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            await tq.async_kv_put(key=uid, partition_id=partition_id, tag={"status": "failure"})

    async def _run_agent_loop(
        self,
        sampling_params: dict[str, Any],
        *,
        agent_name: str,
        session_id: int = 0,
        trajectory: dict | None = None,
        **kwargs,
    ) -> _InternalDiffusionAgentLoopOutput:
        """Run one diffusion agent loop session; the TQ write is batched per prompt."""
        output = await super()._run_agent_loop(
            sampling_params,
            agent_name=agent_name,
            validate=trajectory["validate"] if trajectory else False,
            **kwargs,
        )
        if "initial_seed" in sampling_params:
            output.extra_fields["initial_seed"] = sampling_params["initial_seed"]
        return output

    @staticmethod
    def _trajectory_metadata(extra: dict[str, Any], min_step: int | None, max_step: int | None) -> dict[str, Any]:
        metadata: dict[str, Any] = {}
        if "initial_seed" in extra:
            metadata["initial_seed"] = extra["initial_seed"]
        if "img_shapes" in extra:
            metadata["img_shapes"] = extra["img_shapes"]
        if (reward_extra_info := extra.get("reward_extra_info")) is not None:
            metadata["reward_extra_info"] = reward_extra_info
        # Tensor payloads travel as TQ fields; declarations stay with the row metadata.
        for key in ROLLOUT_MEDIA_METADATA_KEYS:
            if key in extra and not isinstance(extra[key], torch.Tensor):
                metadata[key] = extra[key]
        metadata["min_global_steps"] = min_step
        metadata["max_global_steps"] = max_step
        return metadata

    async def _write_trajectories_to_tq(
        self,
        outputs: list[tuple[int, _InternalDiffusionAgentLoopOutput]],
        *,
        uid: str,
        trajectory: dict | None,
        validate: bool,
        global_steps: int | None = None,
        **kwargs,
    ) -> int:
        """Write the finished sessions of one prompt as batched TransferQueue rows."""
        return await write_diffusion_trajectories_to_tq(
            outputs,
            uid=uid,
            trajectory=trajectory,
            validate=validate,
            global_steps=global_steps,
            condition_row_fields=self.model_config.condition_row_fields,
            max_prompt_embed_length=self.max_prompt_embed_length,
            **kwargs,
        )


class DiffusionAgentLoopManagerTQ(AgentLoopManagerTQ):
    """Wait for all prompt registrations before returning dispatch failures."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.rollout_config.agent.default_agent_loop == "composite_single_turn_agent":
            from verl_omni.agent_loop.composite_agent_loop_tq import CompositeAgentLoopWorkerTQ

            self.agent_loop_workers_class = CompositeAgentLoopWorkerTQ
        else:
            self.agent_loop_workers_class = DiffusionAgentLoopWorkerTQ

    async def _init_agent_loop_workers(self):
        if named_streaming_enabled(self.config) and not all(
            callable(getattr(self.agent_loop_workers_class, method, None))
            for method in ("raise_if_reward_failed", "close_reward_streaming")
        ):
            raise ValueError(
                "Named reward streaming requires agent workers with callable "
                "raise_if_reward_failed and close_reward_streaming methods"
            )
        await super()._init_agent_loop_workers()

    def raise_if_reward_failed(self) -> None:
        """Check all workers before sampled trajectories reach training or validation."""
        ray.get([worker.raise_if_reward_failed.remote() for worker in self.agent_loop_workers])

    def generate_sequences(self, prompts: TensorDict) -> None:
        """Dispatch prompts and settle accepted RPCs before returning or raising."""
        chunks = prompts.chunk(len(self.agent_loop_workers))
        assignments = zip(self.agent_loop_workers, chunks, strict=False)
        wait_for_agent_rpcs(worker.generate_sequences.remote(chunk) for worker, chunk in assignments)


@auto_await
async def create_diffusion_agent_loop_manager(*args, **kwargs):
    """Build the TQ manager wired with diffusion agent workers."""
    return await DiffusionAgentLoopManagerTQ.create(*args, **kwargs)
