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
from collections.abc import Iterable, Mapping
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
)
from verl_omni.agent_loop.utils import derive_rollout_seed, derive_validation_seed
from verl_omni.pipelines.rollout_media import ROLLOUT_MEDIA_METADATA_KEYS, ArtifactContractError
from verl_omni.tools.tq_rollout_probe import CAPTURE_DIR_ENV, put_with_rollout_probe
from verl_omni.utils.distributed.tq_publication import PromptPublication, SupersededPublicationError
from verl_omni.utils.misc.asyncio_utils import await_owned, settle_owned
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
    publication: PromptPublication | None = None,
    pending_keys: list[str] | None = None,
    **kwargs,
) -> int | None:
    """Write the finished sessions of one prompt as batched TransferQueue rows.

    Kept as a module-level helper so composite (and other non-subclass) workers can
    call it directly. Accessing ``DiffusionAgentLoopWorkerTQ._write_trajectories_to_tq``
    returns a method already bound to the Ray ``ActorClass``, so
    ``ActorClass._write_trajectories_to_tq(self, ...)`` double-binds ``self`` and raises.
    """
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
            **(publication.row_tag(session_id) if publication is not None else {}),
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

    # Validate group_version before any TQ put so an invalid step never leaks partial rows.
    group_version = DiffusionAgentLoopWorkerTQ._resolve_group_version(
        rows, uid=uid, require_int=publication is not None and publication.is_complete
    )
    capture_dir = None if validate else os.getenv(CAPTURE_DIR_ENV)
    put_batch = tq.async_kv_batch_put
    if capture_dir:
        put_batch = partial(put_with_rollout_probe, put_batch, directory=capture_dir)
    tracked_keys = pending_keys if pending_keys is not None else []
    for group_rows in rows.values():
        keys = [key for key, _field, _tag in group_rows]
        fields = list_of_dict_to_tensordict([field for _key, field, _tag in group_rows])
        tags = [tag for _key, _field, tag in group_rows]
        # Track keys before awaiting so a mid-flight error or cancellation rolls back partial writes.
        tracked_keys.extend(keys)
        await put_batch(keys=keys, fields=fields, tags=tags, partition_id=partition_id)
    return group_version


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
        self._closing = False
        self._fatal_reward_error: tuple[type[Exception], str] | None = None
        self._unresolved_publications: dict[
            tuple[str, str], tuple[PromptPublication | None, tuple[str, ...], bool]
        ] = {}
        self._orphaned_rows: set[tuple[str, tuple[str, ...]]] = set()

    def raise_if_reward_failed(self) -> None:
        """Surface fatal background scoring errors at the trainer's sampling boundary."""
        if self._fatal_reward_error is not None:
            error_type, message = self._fatal_reward_error
            raise error_type(message)

    def _record_fatal_reward_error(self, error: BaseException) -> None:
        if self._fatal_reward_error is None and isinstance(error, ArtifactContractError | _StreamingRewardError):
            error_type = ArtifactContractError if isinstance(error, ArtifactContractError) else RuntimeError
            self._fatal_reward_error = (error_type, str(error))

    async def _compute_score(self, *args, **kwargs) -> None:
        try:
            await super()._compute_score(*args, **kwargs)
        except ArtifactContractError:
            raise
        except Exception as exc:
            if self.async_reward_client.requires_drain:
                raise _StreamingRewardError(f"Streaming reward failed: {exc}") from exc
            raise

    async def _flush_unresolved_publications(self) -> asyncio.CancelledError | None:
        cancel: asyncio.CancelledError | None = None
        for key, (publication, pending_keys, mark_failure) in list(self._unresolved_publications.items()):
            partition_id, uid = key
            if publication is None:
                _res, err, step_cancel = await settle_owned(PromptPublication.abort_unclaimed(uid, partition_id))
                resolved = err is None
            else:
                res, err, step_cancel = await settle_owned(
                    publication.abort(pending_keys=pending_keys, mark_failure=mark_failure)
                )
                resolved = err is None and bool(res)
            if err is not None:
                logger.warning("Teardown abort failed for uid=%s in partition=%s: %s", uid, partition_id, err)
            if cancel is None and step_cancel is not None:
                cancel = step_cancel
            if resolved:
                self._unresolved_publications.pop(key, None)
        for partition_id, keys in list(self._orphaned_rows):
            _res, err, step_cancel = await settle_owned(tq.async_kv_clear(keys=list(keys), partition_id=partition_id))
            if err is None:
                self._orphaned_rows.discard((partition_id, keys))
            else:
                logger.warning("Teardown failed to clear orphaned rows %s in partition=%s: %s", keys, partition_id, err)
            if cancel is None and step_cancel is not None:
                cancel = step_cancel
        return cancel

    async def close_reward_streaming(self) -> None:
        """Cancel unfinished prompts, drain reward work, and flush unresolved aborts and orphaned row clears."""
        self._closing = True
        tasks = tuple(self.background_tasks)
        for task in tasks:
            task.cancel()
        cancel: asyncio.CancelledError | None = None
        failed = False
        try:
            await super().close_reward_streaming()
        except BaseException:
            failed = True
            raise
        finally:
            tasks = tuple(dict.fromkeys((*tasks, *(t for t in self.background_tasks if not t.done()))))
            for task in tasks:
                task.cancel()
            while tasks:
                _res, _err, step_cancel = await settle_owned(asyncio.gather(*tasks, return_exceptions=True))
                if cancel is None and step_cancel is not None:
                    cancel = step_cancel
                self.background_tasks.difference_update(tasks)
                tasks = tuple(t for t in self.background_tasks if not t.done())
                for task in tasks:
                    task.cancel()
            self.background_tasks.clear()
            flush_cancel = await self._flush_unresolved_publications()
            if cancel is None and flush_cancel is not None:
                cancel = flush_cancel
            if cancel is not None and not failed:
                raise cancel
            if (self._unresolved_publications or self._orphaned_rows) and not failed:
                raise RuntimeError(
                    "Unresolved TransferQueue prompt publications at worker teardown: "
                    f"{sorted(self._unresolved_publications)}; orphaned rows: {sorted(self._orphaned_rows)}"
                )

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
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                prompt[k] = v[i]
            elif isinstance(v, NonTensorStack):
                prompt[k] = v[i].data
            elif isinstance(v, NonTensorData):
                prompt[k] = v.data
            else:
                logger.exception(f"Unsupported type {type(v)} for key {k}")
        return prompt

    def _allows_partial_groups(self, *, validate: bool) -> bool:
        if validate:
            return True
        v1_config = self.config.trainer.v1
        return v1_config.trainer_mode == "sync" and not v1_config.sampler.get("drop_incomplete_groups", False)

    async def _run_and_seal_session(
        self,
        publication: PromptPublication,
        session_id: int,
        run_sampling_params: dict[str, Any],
        *,
        trajectory: dict[str, Any],
        prompt: dict[str, Any],
    ) -> None:
        try:
            result = await self._run_agent_loop(
                run_sampling_params,
                session_id=session_id,
                trajectory=trajectory,
                **prompt,
            )
        except BaseException:
            publication.fail(session_id)
            raise
        publication.seal(session_id, result)

    async def _cancel_prompt_tasks(self, tasks: list[asyncio.Task[Any]], *, named: bool) -> None:
        if not tasks:
            return
        for task in tasks:
            task.cancel()
        results, _err, _cancel = await settle_owned(asyncio.gather(*tasks, return_exceptions=True))
        tasks.clear()
        if named and isinstance(results, list):
            # Same precedence as _raise_reward_failure: a contract error outranks a streaming failure.
            for res in sorted(results, key=lambda r: not isinstance(r, ArtifactContractError)):
                self._record_fatal_reward_error(res)

    async def _abort_prompt(
        self,
        uid: str,
        partition_id: str,
        *,
        publication: PromptPublication | None,
        tasks: list[asyncio.Task[Any]],
        pending_keys: list[str],
        named: bool,
        mark_failure: bool,
    ) -> None:
        await self._cancel_prompt_tasks(tasks, named=named)
        key = (partition_id, uid)
        if publication is None:
            if mark_failure:
                try:
                    await await_owned(PromptPublication.abort_unclaimed(uid, partition_id), propagate=(Exception,))
                except Exception:
                    self._unresolved_publications[key] = (None, (), True)
                    raise
            return
        pending = tuple(pending_keys)
        resolved, err, cancel = await settle_owned(publication.abort(pending_keys=pending, mark_failure=mark_failure))
        if err is not None or not resolved:
            self._unresolved_publications[key] = (publication, pending, mark_failure)
            if cancel is None and err is None and not self._closing:

                async def _reconcile() -> None:
                    await publication.reconcile_abort(pending_keys=pending, mark_failure=mark_failure)
                    self._unresolved_publications.pop(key, None)

                task = asyncio.create_task(_reconcile())
                self.background_tasks.add(task)
                task.add_done_callback(self.background_tasks.discard)
        if cancel is not None:
            raise asyncio.CancelledError
        if err is not None:
            raise err

    async def _retry_orphaned_row_clear(self, keys: tuple[str, ...], partition_id: str) -> None:
        delay = 0.05
        while True:
            await asyncio.sleep(delay)
            _res, err, cancel = await settle_owned(tq.async_kv_clear(keys=list(keys), partition_id=partition_id))
            if cancel is not None:
                raise cancel
            if err is None:
                self._orphaned_rows.discard((partition_id, keys))
                return
            logger.warning("Retry failed to clear orphaned rows %s in partition=%s: %s", keys, partition_id, err)
            delay = min(1.0, delay * 2.0)

    @staticmethod
    def _derive_session_sampling_params(
        sampling_params: Mapping[str, Any],
        *,
        session_id: int,
        n: int,
        validate: bool,
        prompt_index: int,
        rollout_base_seed: int | None,
        group_size: int | None,
    ) -> dict[str, Any]:
        run_sampling_params = dict(sampling_params)
        if validate:
            if run_sampling_params.get("seed") is not None:
                run_sampling_params["seed"] = derive_validation_seed(run_sampling_params["seed"], session_id)
            elif n > 1:
                run_sampling_params["seed"] = secrets.randbits(63)
        elif group_size is not None and rollout_base_seed is not None:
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
        return run_sampling_params

    async def _publish_prompt_outputs(
        self,
        outputs: list[tuple[int, _InternalDiffusionAgentLoopOutput]],
        *,
        uid: str,
        validate: bool,
        publication: PromptPublication,
        pending_keys: list[str],
        prompt: Mapping[str, Any],
        sampling_params: Mapping[str, Any],
        trajectory: dict[str, Any],
    ) -> None:
        if not outputs:
            await publication.commit(None)
            return
        group_version = await self._write_trajectories_to_tq(
            outputs,
            uid=uid,
            trajectory=trajectory,
            validate=validate,
            global_steps=sampling_params.get("global_steps"),
            publication=publication,
            pending_keys=pending_keys,
            **{k: v for k, v in prompt.items() if k not in {"uid", "global_steps"}},
        )
        # Replay counts training iterations: model version v is current at step v + 1.
        await publication.commit(group_version, written_keys=pending_keys)
        pending_keys.clear()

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
        validate = bool(trajectory["validate"])
        partition_id = "val" if validate else "train"
        named = self.async_reward_client is not None and self.async_reward_client.requires_drain
        publication: PromptPublication | None = None
        tasks: list[asyncio.Task[Any]] = []
        pending_keys: list[str] = []
        zero_survivor_failure = False
        try:
            config = self.rollout_config
            n = config.val_kwargs.n if validate else config.n
            group_size = None if validate else getattr(config, "seed_group_size", None)
            if group_size is not None and rollout_base_seed is None:
                rollout_base_seed = secrets.randbits(63)
            publication = PromptPublication(
                uid=uid,
                expected_count=n,
                allow_partial=self._allows_partial_groups(validate=validate),
                partition_id=partition_id,
            )
            await publication.begin()
            for session_id in range(n):
                run_sampling_params = self._derive_session_sampling_params(
                    sampling_params,
                    session_id=session_id,
                    n=n,
                    validate=validate,
                    prompt_index=prompt_index,
                    rollout_base_seed=rollout_base_seed,
                    group_size=group_size,
                )
                tasks.append(
                    asyncio.create_task(
                        self._run_and_seal_session(
                            publication,
                            session_id,
                            run_sampling_params,
                            trajectory=trajectory,
                            prompt=prompt,
                        )
                    )
                )

            results = await asyncio.gather(*tasks, return_exceptions=True)
            tasks.clear()
            errors = [result for result in results if isinstance(result, BaseException)]
            if named:
                _raise_reward_failure(errors)
            for error in errors:
                logger.error("Session failed for uid=%s", uid, exc_info=error)
            # One put per prompt group instead of one per session: every TQ put
            # is a ZMQ roundtrip carrying the full image payload, and the
            # data actor waits for the whole group anyway, so per-session
            # puts serialize the gen tail (64 -> 16 puts at rollout.n=4).
            outputs = publication.pop_buffered_outputs()
            zero_survivor_failure = not outputs
            await self._publish_prompt_outputs(
                outputs,
                uid=uid,
                validate=validate,
                publication=publication,
                pending_keys=pending_keys,
                prompt=prompt,
                sampling_params=sampling_params,
                trajectory=trajectory,
            )
        except SupersededPublicationError:
            if pending_keys:
                # The prompt left the queue before commit, so replay will never sample or clear these rows.
                logger.warning("Prompt uid=%s left partition=%s before commit; clearing its rows", uid, partition_id)
                _res, err, cancel = await settle_owned(
                    tq.async_kv_clear(keys=list(pending_keys), partition_id=partition_id)
                )
                if err is not None:
                    logger.warning(
                        "Failed to clear orphaned rows %s in partition=%s: %s", pending_keys, partition_id, err
                    )
                    self._orphaned_rows.add((partition_id, tuple(pending_keys)))
                    if cancel is None and not self._closing:
                        task = asyncio.create_task(self._retry_orphaned_row_clear(tuple(pending_keys), partition_id))
                        self.background_tasks.add(task)
                        task.add_done_callback(self.background_tasks.discard)
                if cancel is not None:
                    raise cancel from None
        except asyncio.CancelledError:
            await self._abort_prompt(
                uid,
                partition_id,
                publication=publication,
                tasks=tasks,
                pending_keys=pending_keys,
                named=named,
                mark_failure=zero_survivor_failure,
            )
            raise
        except Exception as e:
            logger.exception(f"Error in _run_prompt for uid={uid}: {e}")
            if named:
                self._record_fatal_reward_error(e)
            await self._abort_prompt(
                uid,
                partition_id,
                publication=publication,
                tasks=tasks,
                pending_keys=pending_keys,
                named=named,
                mark_failure=True,
            )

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

    @staticmethod
    def _resolve_group_version(
        rows: dict[tuple[str, ...], list[tuple[str, dict[str, Any], dict[str, Any]]]],
        *,
        uid: str,
        require_int: bool,
    ) -> int | None:
        steps = [tag["min_global_steps"] for group_rows in rows.values() for _key, _field, tag in group_rows]
        int_steps = [step for step in steps if isinstance(step, int) and not isinstance(step, bool)]
        if len(int_steps) == len(steps) and int_steps:
            return min(int_steps)
        if require_int:
            raise ValueError(f"Cannot commit prompt uid={uid!r} with non-integer min_global_steps={steps!r}")
        return min(int_steps) if int_steps else None

    async def _write_trajectories_to_tq(
        self,
        outputs: list[tuple[int, _InternalDiffusionAgentLoopOutput]],
        *,
        uid: str,
        trajectory: dict | None,
        validate: bool,
        global_steps: int | None = None,
        publication: PromptPublication | None = None,
        pending_keys: list[str] | None = None,
        **kwargs,
    ) -> int | None:
        """Write a prompt's finished sessions and return their oldest model version."""
        return await write_diffusion_trajectories_to_tq(
            outputs,
            uid=uid,
            trajectory=trajectory,
            validate=validate,
            global_steps=global_steps,
            publication=publication,
            pending_keys=pending_keys,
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
