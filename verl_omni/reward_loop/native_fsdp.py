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
"""Synchronous two-rank FSDP2 inference for PickScore and CLIPScore.

One verl RayWorkerGroup is one logical replica, with one process per shard.
The controller owns ordering and group termination. Scorers interpret raw features.
"""

from __future__ import annotations

import asyncio
import gc
import logging
import math
import os
import threading
import time
import uuid

import ray
import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor
from transformers import CLIPConfig, CLIPModel, CLIPProcessor
from verl.single_controller.base import Worker
from verl.single_controller.base.decorator import Dispatch, register
from verl.single_controller.ray import RayClassWithInitArgs, RayWorkerGroup
from verl.single_controller.ray.base import get_master_addr_port
from verl.utils.distributed.device import get_device_name, get_torch_device, is_cuda_available
from verl.utils.distributed.distributed import initialize_global_process_group_ray
from verl.workers.engine.fsdp.utils.fsdp_utils import apply_fsdp2, fsdp2_load_full_state_dict

from verl_omni.pipelines.rollout_media import ArtifactContractError
from verl_omni.utils.misc.asyncio_utils import await_owned
from verl_omni.utils.reward_score.image_preference_utils import clip_feature_tensor
from verl_omni.workers.config.reward import NativeRewardModelConfig

from .accelerator_reward_workers import _IndexedResourcePool
from .reward_model import NativeManagedRewardModel

logger = logging.getLogger(__name__)


_PICKSCORE = "verl_omni.utils.reward_score.pickscore_reward:PickScoreNativeModel"
_CLIPSCORE = "verl_omni.utils.reward_score.scorers.clipscore:CLIPScoreScorer"


class NativeFSDPGroupError(RuntimeError):
    """A logical replica is unusable; no rank-local retry is permitted."""


class NativeFSDPRequestError(RuntimeError):
    """A single request failed without invalidating the FSDP replica."""


def validate_executor_config(executor):
    """Validate the model-specific FSDP adapter outside shared worker config."""
    if executor.model not in {_PICKSCORE, _CLIPSCORE}:
        raise ValueError(f"Native FSDP executor.model must be {_PICKSCORE} or {_CLIPSCORE}")
    if set(executor.kwargs) - {"processor_path"}:
        raise ValueError("Native FSDP executor.kwargs supports processor_path only (float32 inference)")


def resolve_processor_path(model: NativeRewardModelConfig) -> str | None:
    """CLIPScore uses its own checkpoint by default. PickScore has a separate processor."""
    path = model.executor.kwargs.get("processor_path")
    if path is None and model.executor.model == _CLIPSCORE:
        return model.model_path
    return path


def _load_processor(processor_path):
    """Resolve the PickScore processor default inside its native adapter."""
    if processor_path is None:
        from verl_omni.utils.reward_score.pickscore_reward import _PROCESSOR_PATH

        processor_path = _PROCESSOR_PATH
    return CLIPProcessor.from_pretrained(processor_path)


def validate_timeout(value, name="timeout"):
    """Reject non-finite or non-positive deadlines before allocating workers."""
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a finite positive number")


def terminate_ranks(workers, timeout, status_method="__ray_ready__"):
    """Kill every owned actor and confirm death independently of model state."""
    errors = []
    for worker in workers:
        try:
            ray.kill(worker, no_restart=True)
        except BaseException as exc:
            errors.append(exc)
    deadline = time.monotonic() + timeout
    for worker in workers:
        try:
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("Unconfirmed FSDP rank termination")
                try:
                    ray.get(getattr(worker, status_method).remote(), timeout=remaining)
                except ray.exceptions.ActorDiedError:
                    break
        except BaseException as exc:
            errors.append(exc)
    if errors:
        raise BaseExceptionGroup("FSDP rank termination failed; job termination is required", errors)
    logger.info("Native FSDP: confirmed termination of %d rank actors", len(workers))


class PickScoreForward(torch.nn.Module):
    """Put CLIP's feature methods behind one FSDP-managed forward boundary."""

    def __init__(self, clip, *, include_logit_scale: bool = True):
        super().__init__()
        self.clip = clip.eval().requires_grad_(False)
        self.include_logit_scale = include_logit_scale
        # OpenAI CLIP checkpoints can load transposed projection weights that FSDP2 cannot shard.
        if not include_logit_scale:
            for projection in (clip.visual_projection, clip.text_projection):
                if not projection.weight.is_contiguous():
                    projection.weight = torch.nn.Parameter(projection.weight.contiguous(), requires_grad=False)
        # FSDP2 rejects scalar parameters. Preserve the value in a length-one tensor.
        self.clip.logit_scale = torch.nn.Parameter(clip.logit_scale.detach().reshape(1), requires_grad=False)
        # verl's FSDP2 wrap-target selection reads model.config.
        self.config = clip.config

    def forward(self, image_inputs, text_inputs):
        """Return raw paired features, retaining the existing native infer contract."""
        outputs = {
            "image_embeddings": clip_feature_tensor(self.clip.get_image_features(**image_inputs)),
            "text_embeddings": clip_feature_tensor(self.clip.get_text_features(**text_inputs)),
        }
        if self.include_logit_scale:
            outputs["logit_scale"] = self.clip.logit_scale.exp().squeeze(0)
        return outputs


class PickScoreFSDPRank(Worker):
    """One shard process; every rank receives every command in the same order."""

    def __init__(
        self,
        model_path: str,
        collective_timeout: int = 30,
        executor_model: str = _PICKSCORE,
        device_type: str = "accelerator",
        cpu_threads: int = 1,
    ):
        super().__init__()
        if device_type not in {"accelerator", "cpu"}:
            raise ValueError("FSDP rank device_type must be accelerator or cpu")
        torch.set_num_threads(cpu_threads if device_type == "cpu" else 4)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        self.model_path = model_path
        self.executor_model = executor_model
        self.model = None
        self.device = torch.device("cpu") if device_type == "cpu" else torch.device(get_device_name(), 0)
        if self.device.type != "cpu":
            get_torch_device().set_device(0)
        initialize_global_process_group_ray(
            timeout_second=collective_timeout, backend="gloo" if self.device.type == "cpu" else None
        )
        self.mesh = init_device_mesh(self.device.type, (dist.get_world_size(),))
        self.sequence = 0

    @register(dispatch_mode=Dispatch.ONE_TO_ALL, blocking=False)
    def wake_up(self):
        """Load once on rank zero, construct other ranks on meta, then shard."""
        if self.model is None:
            if dist.get_rank() == 0:
                clip = CLIPModel.from_pretrained(self.model_path, dtype=torch.float32)
            else:
                config = CLIPConfig.from_pretrained(self.model_path)
                with torch.device("meta"):
                    clip = CLIPModel(config)
            model = PickScoreForward(clip, include_logit_scale=self.executor_model == _PICKSCORE)
            full_state = model.state_dict() if dist.get_rank() == 0 else {}
            apply_fsdp2(
                model,
                {"mesh": self.mesh, "reshard_after_forward": True},
                {"wrap_policy": {"transformer_layer_cls_to_wrap": ["CLIPEncoderLayer"]}},
            )
            if self.device.type == "cpu":
                from torch.distributed.checkpoint.state_dict import StateDictOptions, set_model_state_dict

                if dist.get_rank() != 0:
                    model.to_empty(device="cpu")
                options = StateDictOptions(full_state_dict=True, broadcast_from_rank0=True)
                set_model_state_dict(model, full_state, options=options)
                # CLIP position IDs are non-persistent buffers and absent from the checkpoint.
                for _, buffer in sorted(model.named_buffers()):
                    dist.broadcast(buffer, src=0)
            else:
                fsdp2_load_full_state_dict(model, full_state, device_mesh=self.mesh)
            self.model = model
        return self.status()

    @register(dispatch_mode=Dispatch.ONE_TO_ALL, blocking=False)
    def infer(self, sequence: int, inputs):
        """Run the same complete batch on all ranks and publish only rank zero."""
        if self.model is None:
            raise RuntimeError("FSDP replica is asleep")
        if sequence != self.sequence:
            raise RuntimeError(f"Out-of-order request: expected {self.sequence}, got {sequence}")
        self.sequence += 1
        inputs = {
            key: {name: tensor.to(self.device) for name, tensor in value.items()} for key, value in inputs.items()
        }
        # Use no_grad: inference_mode disables version tracking needed by some FSDP versions.
        with torch.no_grad():
            output = self.model(**inputs)
        # Explicitly release the root's gathered parameters in forward-only mode too.
        self.model.reshard()
        if self.device.type != "cpu":
            get_torch_device().synchronize()
        return {key: value.detach().cpu() for key, value in output.items()} if dist.get_rank() == 0 else None

    @register(dispatch_mode=Dispatch.ONE_TO_ALL, blocking=False)
    def sleep(self):
        """Drop weights on every rank; wake reloads the immutable checkpoint."""
        self.model = None
        gc.collect()
        if self.device.type != "cpu":
            get_torch_device().empty_cache()
        return self.status()

    @register(dispatch_mode=Dispatch.ONE_TO_ALL, blocking=False)
    def status(self):
        """Expose local shard sizes and rank identity for acceptance checks."""
        parameters = list(self.model.parameters()) if self.model is not None else []
        return {
            "rank": dist.get_rank(),
            "pid": os.getpid(),
            "gpu_uuid": str(get_torch_device().get_device_properties(0).uuid) if self.device.type != "cpu" else None,
            "device_type": self.device.type,
            "world_size": dist.get_world_size(),
            "sequence": self.sequence,
            "awake": self.model is not None,
            "all_parameters_sharded": bool(parameters) and all(isinstance(p, DTensor) for p in parameters),
            "local_numel": sum(p.to_local().numel() for p in parameters),
            "global_numel": sum(p.numel() for p in parameters),
            "allocated_bytes": get_torch_device().memory_allocated() if self.device.type != "cpu" else None,
        }

    @register(dispatch_mode=Dispatch.ONE_TO_ALL, blocking=False)
    def close(self):
        """Release weights and the owned process group after synchronous drain."""
        self.sleep()
        dist.destroy_process_group()


class FSDPRewardReplica:
    """Serialize synchronous operations within one two-rank worker group.

    A rank failure, timeout, or partial submission invalidates the whole replica.
    All owned actors are terminated; this object never retries a collective or
    turns a failed group into a successful partial result.
    """

    def __init__(self, worker_group, processor, timeout: float = 120):
        if worker_group.world_size != 2:
            raise ValueError("The initial FSDP prototype requires exactly two ranks")
        validate_timeout(timeout)
        self.worker_group = worker_group
        self.processor = processor
        self.timeout = timeout
        self._lock = threading.Lock()
        self._closed = False
        self._awake = False
        self._sequence = 0
        self._termination_error = None

    def _terminate(self):
        self._closed = True
        self._awake = False
        try:
            terminate_ranks(self.worker_group.workers, min(self.timeout, 10))
        except BaseException as exc:
            self._termination_error = exc
            raise

    def _run(self, method, *args):
        try:
            refs = getattr(self.worker_group, method)(*args)
            return ray.get(refs, timeout=self.timeout)
        except BaseException as exc:
            try:
                self._terminate()
            except BaseException as cleanup:
                raise BaseExceptionGroup("FSDP operation and cleanup failed", [exc, cleanup]) from None
            if not isinstance(exc, Exception):
                raise
            raise NativeFSDPGroupError(f"FSDP {method} failed; the entire replica was terminated") from exc

    def wake_up(self):
        """Wake all ranks or invalidate the complete group."""
        with self._lock:
            if self._closed:
                raise NativeFSDPGroupError("FSDP replica is closed")
            result = self._run("wake_up")
            self._awake = True
            logger.info("Native FSDP group ready: %s", result)
            return result

    def infer(self, prompts, images):
        """Preprocess before collective admission and return one raw model result."""
        with self._lock:
            if self._closed or not self._awake:
                raise NativeFSDPGroupError("FSDP replica is not awake")
            if not prompts or len(prompts) != len(images):
                raise ValueError("Expected equally sized, non-empty prompts and images")
            inputs = {
                "image_inputs": dict(self.processor(images=images, return_tensors="pt")),
                "text_inputs": dict(
                    self.processor(text=prompts, padding=True, truncation=True, max_length=77, return_tensors="pt")
                ),
            }
            results = self._run("infer", self._sequence, inputs)
            self._sequence += 1
            if len(results) != 2 or results[0] is None or results[1] is not None:
                error = RuntimeError("Expected one result from logical replica rank zero")
                try:
                    self._terminate()
                except BaseException as cleanup:
                    raise BaseExceptionGroup("FSDP result and cleanup failed", [error, cleanup]) from None
                raise error
            return results[0]

    def sleep(self):
        """Wait behind accepted scoring, then unload every shard."""
        with self._lock:
            if self._closed:
                raise RuntimeError("FSDP replica is closed")
            result = self._run("sleep")
            self._awake = False
            return result

    def close(self):
        """Drain, close, and terminate only this replica's actors."""
        with self._lock:
            if self._closed:
                if self._termination_error is not None:
                    raise self._termination_error
                return
            try:
                self._run("close")
            finally:
                if not self._closed:
                    self._terminate()


class NativeFSDPExecutor:
    """Adapt one ordered group to the existing native scorer/lifecycle interface."""

    def __init__(self, replica, executor_model: str = _PICKSCORE):
        self.replica = replica
        self._batcher = None
        if executor_model == _CLIPSCORE:
            from verl_omni.utils.reward_score.scorers.clipscore import CLIPScoreScorer

            from .reward_model_executor import ScorerMicrobatcher

            scorer = CLIPScoreScorer()

            def score_batch(batch):
                results = scorer.score_with_encoder(batch, infer=replica.infer)
                return [
                    NativeFSDPRequestError(str(item))
                    if isinstance(item, Exception) and not isinstance(item, ArtifactContractError)
                    else item
                    for item in results
                ]

            self._batcher = ScorerMicrobatcher(
                score_batch,
                max_batch_size=scorer.max_batch_size,
                name="clipscore",
            )

    def get_runtime_stats(self) -> dict[str, int | float]:
        """Return cumulative CLIPScore counters without waking the replica."""
        return self._batcher.get_runtime_stats() if self._batcher is not None else {}

    async def score(self, request: dict) -> dict:
        """Submit a single request to the replica's shared scorer microbatcher."""
        if self._batcher is None:
            raise ValueError("PickScoreNativeModel expects infer()")
        return await self._batcher.submit(request)

    def reward_kwargs(self):
        """Keep score interpretation in the configured reward function."""
        return {"reward_model": self}

    async def infer(self, prompts, images):
        """Retain ownership through caller cancellation and return per-sample outputs."""
        output = await await_owned(asyncio.to_thread(self.replica.infer, prompts, images))
        return [
            {key: value if value.ndim == 0 else value[index] for key, value in output.items()}
            for index in range(len(prompts))
        ]

    async def wake_up(self):
        """Wake every rank before returning to the lifecycle owner."""
        states = await await_owned(asyncio.to_thread(self.replica.wake_up))
        if self._batcher is not None:
            await self._batcher.start()
        return states

    async def sleep(self):
        """Drain and unload every rank before returning."""
        if self._batcher is not None:
            await self._batcher.pause()
        return await await_owned(asyncio.to_thread(self.replica.sleep))

    async def close(self):
        """Drain, close, and confirm rank termination."""
        if self._batcher is not None:
            await self._batcher.close()
        return await await_owned(asyncio.to_thread(self.replica.close))


class NativeFSDPManagedRewardModel(NativeManagedRewardModel):
    """Retain termination ownership outside the scoring facade's failure domain."""

    def __init__(self, name, model):
        super().__init__(name, model)
        self.timeout = model.fsdp.timeout
        self.rank_workers = []
        self._termination_lock = threading.Lock()
        self._termination_error = None

    def build_cpu_ranks(self, model: NativeRewardModelConfig, strategy) -> list[ray.actor.ActorHandle]:
        """Place one Gloo pair on the controller node without reserving GPU bundles."""
        cpus_per_rank = model.placement.cpus_per_worker
        endpoint = get_master_addr_port.options(scheduling_strategy=strategy).remote()
        address, port = ray.get(endpoint, timeout=self.timeout)
        prefix = f"native_fsdp_cpu_{uuid.uuid4().hex[:8]}"
        workers = []
        for rank in range(2):
            env = {
                "RANK": str(rank),
                "WORLD_SIZE": "2",
                "LOCAL_RANK": "0",
                "LOCAL_WORLD_SIZE": "2",
                "MASTER_ADDR": address,
                "MASTER_PORT": str(port),
                "WG_PREFIX": prefix,
                "WG_BACKEND": "ray",
            }
            # CPU ranks have no accelerator IDs for Worker's optional manual device setup.
            env.update({key: "" for key in os.environ if key.startswith("RAY_EXPERIMENTAL_NOSET_")})
            worker = (
                ray.remote(PickScoreFSDPRank)
                .options(
                    num_cpus=cpus_per_rank,
                    num_gpus=0,
                    scheduling_strategy=strategy,
                    runtime_env={"env_vars": env},
                    name=f"{prefix}_{rank}",
                )
                .remote(model.model_path, model.fsdp.collective_timeout, model.executor.model, "cpu", cpus_per_rank)
            )
            self.rank_workers.append(worker)
            workers.append(worker)
        ray.get([worker.status.remote() for worker in workers], timeout=self.timeout)
        return workers

    def bind_rank_workers(self, workers):
        """Retain rank handles without creating a second collective controller."""
        self.rank_workers.extend(workers)

    def _terminate_owned(self):
        with self._termination_lock:
            if self._closed:
                if self._termination_error is not None:
                    raise self._termination_error
                return
            self._closed = True
            self._resident = False
            errors = []
            # Stop facade submissions before terminating possibly active collectives.
            for workers, probe in ((self._workers or [], "ready"), (self.rank_workers, "status")):
                try:
                    terminate_ranks(workers, min(self.timeout, 10), status_method=probe)
                except BaseException as exc:
                    errors.append(exc)
            if errors:
                self._termination_error = BaseExceptionGroup("FSDP owner cleanup failed", errors)
                raise self._termination_error

    async def _watch_facade(self, replica_index=0):
        while True:
            await asyncio.sleep(min(1, self.timeout))
            # Async scoring leaves the facade event loop available for this health RPC.
            await asyncio.wait_for(self._workers[replica_index].ready.remote(), timeout=self.timeout)

    async def run_rpc(self, method: str, *args: object, replica_index: int = 0) -> object:
        """Bound facade unresponsiveness and settle an accepted RPC after termination."""
        result = health = None
        try:
            if self._closed:
                raise NativeFSDPGroupError("FSDP deployment is closed")
            result = asyncio.ensure_future(getattr(self._workers[replica_index], method).remote(*args))
            health = asyncio.create_task(self._watch_facade(replica_index))
            done, _ = await asyncio.wait((result, health), return_when=asyncio.FIRST_COMPLETED)
            if health in done:
                health.result()
            return result.result()
        except NativeFSDPRequestError:
            raise
        except BaseException as primary:
            try:
                await await_owned(asyncio.to_thread(self._terminate_owned))
            except BaseException as cleanup:
                raise BaseExceptionGroup("FSDP facade operation and cleanup failed", [primary, cleanup]) from None
            raise
        finally:
            pending = [task for task in (result, health) if task is not None]
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)

    async def _run_worker_lifecycle(self, method):
        if self._workers is None:
            raise RuntimeError(f"Native reward model {self.name!r} has no bound workers")
        if len(self._workers) == 1:
            await self.run_rpc(method, self.name)
        else:
            results = await asyncio.gather(
                *(self.run_rpc(method, self.name, replica_index=index) for index in range(len(self._workers))),
                return_exceptions=True,
            )
            errors = [result for result in results if isinstance(result, BaseException)]
            if errors:
                raise BaseExceptionGroup("FSDP replica lifecycle failed", errors)
        if method == "close_reward_model":
            await await_owned(asyncio.to_thread(self._terminate_owned))

    async def _sleep(self):
        await super()._sleep()
        if self._closed:
            await asyncio.to_thread(self._terminate_owned)

    async def _close(self):
        """Wait for active termination before reporting its retained error."""
        await super()._close()
        await asyncio.to_thread(self._terminate_owned)


def attach_replica(workers, processor_path, timeout):
    """Bind the CPU scoring facade to existing rank actors without allocating ranks."""
    group = RayWorkerGroup(
        worker_handles=workers,
        ray_cls_with_init=RayClassWithInitArgs(ray.remote(PickScoreFSDPRank)),
        use_gpu=False,
    )
    return FSDPRewardReplica(group, _load_processor(processor_path), timeout)


class _RankPool(_IndexedResourcePool):
    def __call__(self):
        return self.store

    @property
    def store(self):
        return [2]


class _RankWorkerGroup(RayWorkerGroup):
    """Keep verl rank setup while mapping ranks to explicit single-node bundles."""

    def __init__(self, *args, cleanup_timeout, **kwargs):
        self._workers = []
        try:
            super().__init__(*args, **kwargs)
        except BaseException as exc:
            try:
                terminate_ranks(self._workers, cleanup_timeout)
            except BaseException as cleanup:
                raise BaseExceptionGroup("FSDP construction and rollback failed", [exc, cleanup]) from None
            raise

    def _get_master_addr_port(self, pg, bundle_index=0, master_port_range=None):
        return super()._get_master_addr_port(pg, self.resource_pool.bundle_indices[0], master_port_range)

    def _create_worker(self, rank, pg_idx, pg, local_rank, resource_pool, ray_cls_with_init, worker_env, detached):
        return super()._create_worker(
            rank, pg_idx, pg, resource_pool.bundle_indices[rank], resource_pool, ray_cls_with_init, worker_env, detached
        )


def build_replica(
    resource_pool,
    model_path: str,
    processor_path: str | None,
    timeout: float = 120,
    collective_timeout: float = 30,
    bundle_indices=None,
    _rank_class=None,
    executor_model: str = _PICKSCORE,
):
    """Build one two-rank replica; the caller retains ownership of the parent pool."""
    validate_timeout(timeout)
    validate_timeout(collective_timeout, "collective_timeout")
    if not is_cuda_available or not resource_pool.use_gpu or len(resource_pool.store) != 1:
        raise ValueError("FSDP rewards require a dedicated single-node GPU pool")
    indices = list(range(resource_pool.world_size)) if bundle_indices is None else list(bundle_indices)
    if (
        len(indices) != 2
        or len(set(indices)) != 2
        or any(
            isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < resource_pool.world_size
            for index in indices
        )
    ):
        raise ValueError("FSDP requires exactly two distinct valid parent-pool bundle indices")
    processor = _load_processor(processor_path)
    group = _RankWorkerGroup(
        resource_pool=_RankPool(resource_pool, indices),
        ray_cls_with_init=RayClassWithInitArgs(
            ray.remote(_rank_class or PickScoreFSDPRank), model_path, collective_timeout, executor_model
        ),
        name_prefix=f"native_fsdp_{uuid.uuid4().hex[:8]}",
        device_name=get_device_name(),
        cleanup_timeout=min(timeout, 10),
    )
    return FSDPRewardReplica(group, processor, timeout)
