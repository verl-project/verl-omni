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
import functools
import logging
import math
import os
import time
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import fields, replace
from functools import partial
from itertools import chain
from typing import Optional

import torch
from codetiming import Timer
from omegaconf import MISSING, DictConfig, open_dict
from tensordict import NonTensorData, TensorDict
from torch.distributed.device_mesh import init_device_mesh
from verl.checkpoint_engine import CheckpointEngineRegistry
from verl.single_controller.base import Worker
from verl.single_controller.base.decorator import Dispatch, make_nd_compute_dataproto_dispatch_fn, register
from verl.trainer.distillation import distillation_ppo_loss, is_distillation_enabled
from verl.utils import tensordict_utils as tu
from verl.utils.config import omega_conf_to_dataclass
from verl.utils.device import get_device_name, get_torch_device, is_npu_available, set_expandable_segments
from verl.utils.distributed import initialize_global_process_group_ray, set_numa_affinity
from verl.utils.flops_counter import FlopsCounter
from verl.utils.import_utils import import_external_libs
from verl.utils.memory_utils import aggressive_empty_cache
from verl.utils.metric.utils import Metric
from verl.utils.profiler import DistProfiler, DistProfilerExtension, ProfilerConfig, log_gpu_memory_usage
from verl.utils.py_functional import append_to_dict
from verl.utils.tensordict_utils import maybe_fix_3d_position_ids
from verl.utils.torch_functional import allgather_dict_into_dict
from verl.utils.tracking import RLInsightLogger
from verl.workers.config import (
    ActorConfig,
    DistillationConfig,
    HFModelConfig,
    MtpConfig,
    RolloutConfig,
    TrainingWorkerConfig,
)
from verl.workers.config.distillation import DistillationTeacherModelConfig
from verl.workers.rollout.base import BaseRollout, get_rollout_class
from verl.workers.rollout.vllm_rollout.bucketed_weight_transfer import BucketedWeightSender
from verl.workers.utils.losses import ppo_loss

# Register nitrobrew / nitrobrew_reverse_kl aggregate into verl's loss registry.
import verl_omni.trainer.distillation.losses as _omni_distill_losses  # noqa: E402, F401
from verl_omni.pipelines.utils import build_scheduler
from verl_omni.utils.config import LoRASettings, resolve_lora_config
from verl_omni.utils.mfu import (
    DiffusionFlopsCounter,
    allgather_diffusion_flops_meta,
    collect_diffusion_flops_meta,
)
from verl_omni.workers.config import (
    DiffusionActorConfig,
    DiffusionModelConfig,
    OmniModelConfig,
)
from verl_omni.workers.config.diffusion import DiffusionDistillationTeacherModelConfig
from verl_omni.workers.config.omni.distillation import HIDDEN_STATE_LOSS_MODES
from verl_omni.workers.lora_sync import SyncExport, resolve_lora_sync_plan
from verl_omni.workers.rollout.base import get_rollout_sequence_parallel_size
from verl_omni.workers.rollout.vllm_rollout.zmq_utils import make_update_zmq_handle, make_update_zmq_id
from verl_omni.workers.utils.losses import diffusion_loss, omni_loss

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


def _get_engine_lora_config(engine, adapter_name: str = "default") -> dict | None:
    """Read adapter metadata without gathering weights, including non-PEFT engines."""
    get_config = getattr(engine, "get_lora_peft_config", None)
    if callable(get_config):
        return get_config(adapter_name=adapter_name)
    module = getattr(engine, "module", None)
    module = getattr(module, "_fsdp_wrapped_module", module)
    config = getattr(module, "peft_config", {}).get(adapter_name)
    return config.to_dict() if config is not None else None


async def _timed_await(name: str, timings: dict, coro):
    """Await ``coro`` while recording its wall-clock duration into ``timings``."""
    start = time.perf_counter()
    try:
        return await coro
    finally:
        timings[name] = time.perf_counter() - start


def _iter_actor_lora_peft_models(engine, adapter_name: str = "default"):
    from verl.workers.engine.base import BaseEngine

    from verl_omni.workers.engine.fsdp.diffusers_impl import CompositeFSDPEngine

    def get_peft_model_from_engine(engine: BaseEngine) -> torch.nn.Module | None:
        module = getattr(engine, "module", None)
        peft_model = getattr(module, "_fsdp_wrapped_module", module) if module is not None else None
        if peft_model is not None and getattr(peft_model, "peft_config", None):
            if peft_model.peft_config.get(adapter_name) is not None:
                return peft_model
        return None

    if engine is None:
        return
    if isinstance(engine, CompositeFSDPEngine):
        for sub_engine in (engine.dit_engine, engine.ar_engine):
            peft_model = get_peft_model_from_engine(sub_engine)
            if peft_model is not None:
                yield peft_model
        return

    peft_model = get_peft_model_from_engine(engine)
    if peft_model is not None:
        yield peft_model


def _with_routing_replay_flag(enabled: bool):
    """Decorator to set 'enable_routing_replay' flag on the data TensorDict."""

    def decorator(func):
        @functools.wraps(func)
        def wrapper(self, data: TensorDict, *args, **kwargs):
            if self.enable_routing_replay:
                tu.assign_non_tensor_data(data, "enable_routing_replay", enabled)
            return func(self, data, *args, **kwargs)

        return wrapper

    return decorator


class TrainingWorker(Worker, DistProfilerExtension):
    """
    TrainingWorker provides a Tinker-like API (https://thinkingmachines.ai/tinker/) as a RayWorkerGroup
    to a single controller. Currently, we only provide more coarse grained APIs,
    and do not provide exact APIs as Tinker does. But this can be added in the future.
    """

    def __init__(self, config: TrainingWorkerConfig):
        Worker.__init__(self)

        from verl.workers.engine import BaseEngine, EngineRegistry

        # TODO(jhz): Switch to `set_expandable_segments` when the torch_npu library
        # supports `torch.npu.memory._set_allocator_settings`
        if is_npu_available:
            os.environ["PYTORCH_NPU_ALLOC_CONF"] = "expandable_segments:True"

        initialize_global_process_group_ray(timeout_second=None)

        set_numa_affinity()

        self.config = config
        self.model_config = self.config.model_config
        self.engine_config = self.config.engine_config
        self.optimizer_config = self.config.optimizer_config
        self.checkpoint_config = self.config.checkpoint_config
        self.device_name = get_device_name()

        if self.engine_config is None:
            assert self.optimizer_config is None
            if self.config.auto_select_engine_optim_fn is None:
                raise ValueError(
                    "engine_config is not provided and auto_select_engine_optim_fn is not set. "
                    "Cannot determine engine backend."
                )
            # Support automatically select engine backend given model config
            self.engine_config, self.optimizer_config = self.config.auto_select_engine_optim_fn(
                self.model_config, self.device_name
            )

        # we use the one defined in model
        # TODO: this is not elegant and should refactor later
        self.engine_config.use_remove_padding = self.model_config.get("use_remove_padding", False)
        self.engine_config.use_fused_kernels = self.model_config.get("use_fused_kernels", False)

        self.profiler_config = self.config.profiler_config
        if self.profiler_config is not None:
            self.profiler_tool_config = self.profiler_config.tool_config.get(self.profiler_config.tool, {})
        else:
            self.profiler_tool_config = None

        DistProfilerExtension.__init__(
            self, DistProfiler(rank=self.rank, config=self.profiler_config, tool_config=self.profiler_tool_config)
        )

        self.model_config.model_type = self.config.model_type
        self.engine: BaseEngine = EngineRegistry.new(
            model_type=self.config.model_type,
            backend=self.engine_config.strategy,
            model_config=self.model_config,
            engine_config=self.engine_config,
            optimizer_config=self.optimizer_config,
            checkpoint_config=self.checkpoint_config,
        )

        # build dispatch info
        self._register_dispatch_collect_info(
            mesh_name="train",
            dp_rank=self.engine.get_data_parallel_rank(),
            is_collect=self.engine.is_mp_src_rank_with_outputs(),
        )

        if getattr(self.model_config, "hf_config", None) is not None:
            self.flops_counter = FlopsCounter(self.model_config.hf_config)
        elif self.config.model_type in (
            "diffusion_model",
            "diffusion_composite_model",
            "diffusion_dpo_model",
            "diffusion_nft_model",
        ):
            self.flops_counter = DiffusionFlopsCounter(
                architecture=getattr(self.model_config, "architecture", None),
                transformer_config=getattr(self.model_config, "transformer_config", None),
            )
        else:
            self.flops_counter = None

        self.loss_fn = None

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def to(self, device, model=True, optimizer=True, grad=True):
        """Manual control of load/offload"""
        assert device in ["cpu", "device"]

        if device == "device":
            device = get_device_name()

        self.engine.to(device=device, model=model, optimizer=optimizer, grad=grad)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def set_loss_fn(self, loss_fn):
        self.loss_fn = loss_fn

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def reset(self):
        """
        Reset the model engine to the initial state. If the engine is not initialized,
        we initialize it. Otherwise, reload ckpt and reset states
        """
        self.engine.initialize()

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def copy_adapter(self, source: str = "default", target: str = "old"):
        if not hasattr(self.engine, "copy_adapter"):
            raise NotImplementedError(f"Engine {type(self.engine).__name__} does not support copy_adapter.")
        self.engine.copy_adapter(source=source, target=target)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def ema_update_adapter(self, source: str = "default", target: str = "old", decay: float = 0.0):
        if not hasattr(self.engine, "ema_update_adapter"):
            raise NotImplementedError(f"Engine {type(self.engine).__name__} does not support ema_update_adapter.")
        self.engine.ema_update_adapter(source=source, target=target, decay=decay)

    def _postprocess_output(
        self,
        output,
        *,
        global_token_num,
        delta_time,
        forward_only,
        images_seqlens,
        diffusion_flops_meta: Optional[dict] = None,
    ):
        """
        Args:
            output: a dictionary containing loss, model_outputs and metrics
            diffusion_flops_meta: optional dict consumed by ``DiffusionFlopsCounter``
                with keys ``latent_seqlens``, ``prompt_seqlens``, ``num_timesteps``,
                ``num_forward_passes``. Provided only on the diffusion path; ignored
                otherwise.
        """
        # TODO: whether to log memory
        # metrics["perf/max_memory_allocated_gb"] = get_torch_device().max_memory_allocated() / (1024 ** 3)
        # metrics["perf/max_memory_reserved_gb"] = get_torch_device().max_memory_reserved() / (1024 ** 3)
        # metrics["perf/cpu_memory_used_gb"] = psutil.virtual_memory().used / (1024 ** 3)

        metrics: dict = output.pop("metrics")
        dp_group = self.engine.get_data_parallel_group()

        # perform all gather in dp group to ensure that it's correct.
        # Here each metric in metrics can be a list (micro-batch metrics) or a singleton
        # we should always sum the loss of each micro-batch as we scale by global_bsz/global_token
        loss = torch.sum(torch.tensor(output.pop("loss"), device=self.device_name))
        if dp_group is not None:
            torch.distributed.all_reduce(loss, op=torch.distributed.ReduceOp.AVG, group=dp_group)
        loss = loss.item()

        # For grad_norm, we do not perform all reduce because it is already been done when clipping grad
        grad_norm = metrics.pop("grad_norm", None)
        lr = metrics.pop("lr", None)

        # For other metrics, we perform all gather in dp group (only if DP > 1)
        if dp_group is not None:
            final_metrics = allgather_dict_into_dict(data=metrics, group=dp_group)
        else:
            final_metrics = metrics
        final_metrics["loss"] = loss
        if grad_norm is not None:
            final_metrics["grad_norm"] = grad_norm
        if lr is not None:
            final_metrics["lr"] = lr

        # TODO: confirm the mtp loss IS same across dp
        for k, v in final_metrics.items():
            if k.startswith("mtp_losses"):
                flatten_v = [sublist[0] for sublist in v]  # sublist should be single element
                final_metrics[k] = sum(flatten_v) / len(flatten_v)
        # compute mfu
        mfu_divisor = torch.distributed.get_world_size(dp_group) if dp_group is not None else 1
        if isinstance(self.flops_counter, DiffusionFlopsCounter):
            if diffusion_flops_meta is not None:
                # Counter expects global (DP-allgathered) seqlens, matching the
                # convention used for ``global_token_num`` in the LLM path.
                global_meta = allgather_diffusion_flops_meta(
                    diffusion_flops_meta, self.engine.get_data_parallel_group()
                )
                estimated_flops, promised_flops = self.flops_counter.estimate_flops(
                    delta_time=delta_time, **global_meta
                )
                if promised_flops > 0:
                    final_metrics["mfu"] = estimated_flops / promised_flops / mfu_divisor
                    if forward_only:
                        final_metrics["mfu"] /= 3.0
        elif global_token_num is not None and self.flops_counter is not None:
            estimated_flops, promised_flops = self.flops_counter.estimate_flops(
                global_token_num, delta_time, images_seqlens=images_seqlens
            )
            final_metrics["mfu"] = estimated_flops / promised_flops / mfu_divisor
            if forward_only:
                final_metrics["mfu"] /= 3.0
        # model outputs
        model_output = output.pop("model_output", {})
        # We only return final_metrics
        final_output = tu.get_tensordict(tensor_dict=model_output, non_tensor_dict={"metrics": final_metrics})
        return final_output

    @register(dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="train"), blocking=False)
    def train_mini_batch(self, data: TensorDict) -> TensorDict:
        """Split a batch into N mini-batches run for multiple epochs

        Args:
            data:

        Returns:

        """
        maybe_fix_3d_position_ids(data)
        batch_size_per_dp = data.shape[0]
        disable_auto_offload = tu.pop(data, key="disable_auto_offload", default=False)
        mini_batch_size = tu.pop(data, key="mini_batch_size", default=None)
        num_mini_batch = tu.pop(data, key="num_mini_batch", default=None)
        epochs = tu.pop(data, key="epochs", default=1)
        seed = tu.pop(data, key="seed", default=42)
        dataloader_kwargs = tu.pop(data, key="dataloader_kwargs", default={})

        assert mini_batch_size is not None or num_mini_batch is not None

        if mini_batch_size is None:
            assert batch_size_per_dp % num_mini_batch == 0, f"Got {batch_size_per_dp=} and {num_mini_batch=}"
            mini_batch_size_per_gpu = batch_size_per_dp // num_mini_batch
        else:
            assert mini_batch_size % self.engine.get_data_parallel_size() == 0, (
                f"Got {mini_batch_size=} and {self.engine.get_data_parallel_size()=}"
            )
            mini_batch_size_per_gpu = mini_batch_size // self.engine.get_data_parallel_size()

        # make iterator
        dataloader = tu.make_iterator(
            data,
            mini_batch_size=mini_batch_size_per_gpu,
            epochs=epochs,
            seed=seed + self.engine.get_data_parallel_rank(),
            dataloader_kwargs=dataloader_kwargs,
        )

        with (
            self.engine.train_mode(disable_auto_offload=disable_auto_offload),
            Timer(name="train_batch", logger=None),
        ):
            # update
            output_lst = []
            total_num_iterations = data.shape[0] // mini_batch_size_per_gpu * epochs

            for batch_idx, mini_batch_td in enumerate(dataloader):
                # add global token num
                if "input_ids" in mini_batch_td:
                    global_token_num = mini_batch_td["input_ids"].offsets().diff().tolist()  # (total_nnz,)
                    # allgather from dp rank
                    global_token_num_output = [None] * torch.distributed.get_world_size(
                        self.engine.get_data_parallel_group()
                    )
                    torch.distributed.all_gather_object(
                        global_token_num_output, global_token_num, self.engine.get_data_parallel_group()
                    )
                    global_token_num = [x for xs in global_token_num_output for x in xs]
                else:
                    global_token_num = None

                tu.assign_non_tensor(
                    mini_batch_td,
                    global_token_num=NonTensorData(global_token_num),
                    update_lr_scheduler=batch_idx == total_num_iterations - 1,
                    disable_auto_offload=True,
                )
                with torch.profiler.record_function(f"mini_batch{batch_idx}"):
                    actor_output = self.train_batch(mini_batch_td)
                self.profiler.step()
                output_lst.append(actor_output)

            if self.engine.is_mp_src_rank_with_outputs():
                actor_output = [tu.get(output, "metrics") for output in output_lst]
                metrics = {}
                for output in actor_output:
                    for key, val in output.items():
                        # flattn dp and micro batch
                        if isinstance(val, list):
                            output[key] = (
                                Metric.aggregate_dp(val)
                                if isinstance(val[0], Metric)
                                else list(chain.from_iterable(val))
                            )
                    append_to_dict(metrics, output)

                output = tu.get_tensordict(tensor_dict={}, non_tensor_dict={"metrics": metrics}).cpu()
            else:
                output = None
        return output

    @register(dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="train"), blocking=False)
    @DistProfiler.annotate(color="red", role="train_batch")
    def train_batch(self, data: TensorDict) -> TensorDict:
        assert self.loss_fn is not None, "loss function can't be None when calling train_batch"
        assert not self.engine_config.forward_only, "Can't run `train_batch` when forward_only is in the engine config."
        # global_token_num should be a list of number of tokens of each seq in this batch
        global_token_num = tu.get(data, key="global_token_num")
        disable_auto_offload = tu.get(data, key="disable_auto_offload", default=False)
        images_seqlens = tu.get(data, key="images_seqlens", default=None)
        diffusion_flops_meta = collect_diffusion_flops_meta(
            self.flops_counter,
            data,
            pipeline_config=getattr(self.model_config, "pipeline", None),
        )

        # inject engineering parameters if not specified
        default_keys = dict(
            use_remove_padding=self.model_config.get("use_remove_padding", False),
            use_dynamic_bsz=self.engine_config.use_dynamic_bsz,
            max_token_len_per_gpu=self.engine_config.max_token_len_per_gpu,
            micro_batch_size_per_gpu=self.engine_config.micro_batch_size_per_gpu,
            use_fused_kernels=self.engine_config.use_fused_kernels,
        )

        for key, val in default_keys.items():
            if key not in data.keys():
                tu.assign_non_tensor(data, **{key: val})

        with (
            self.engine.train_mode(disable_auto_offload=disable_auto_offload),
            Timer(name="train_batch", logger=None) as timer,
        ):
            output = self.engine.train_batch(data, loss_function=self.loss_fn)
            # containing loss, model_output and metrics
            # for training, we only care about loss and metrics
        delta_time = timer.last

        update_lr_scheduler = tu.get(data, key="update_lr_scheduler", default=False)
        # update lr scheduler
        if update_lr_scheduler:
            lr = self.engine.lr_scheduler_step()
        else:
            lr = None

        if self.engine.is_mp_src_rank_with_outputs():
            # we don't need model_output in training. Maybe we change out mind later
            output.pop("model_output")
            if lr is not None:
                output["metrics"]["lr"] = lr
            final_output = self._postprocess_output(
                output,
                global_token_num=global_token_num,
                delta_time=delta_time,
                forward_only=False,
                images_seqlens=images_seqlens,
                diffusion_flops_meta=diffusion_flops_meta,
            ).cpu()
        else:
            final_output = None

        return final_output

    @register(dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="train"), blocking=False)
    def infer_batch(self, data: TensorDict) -> TensorDict:
        # add mfu calculator
        global_token_num = tu.get(data, key="global_token_num")
        compute_loss = tu.get(data, key="compute_loss", default=True)
        disable_auto_offload = tu.get(data, key="disable_auto_offload", default=False)
        no_lora_adapter = tu.pop(data, key="no_lora_adapter", default=False)
        images_seqlens = tu.get(data, key="images_seqlens", default=None)
        diffusion_flops_meta = collect_diffusion_flops_meta(
            self.flops_counter,
            data,
            pipeline_config=getattr(self.model_config, "pipeline", None),
        )

        default_keys = dict(
            use_remove_padding=self.model_config.get("use_remove_padding", False),
            use_dynamic_bsz=self.engine_config.use_dynamic_bsz,
            max_token_len_per_gpu=self.engine_config.infer_max_token_len_per_gpu,
            micro_batch_size_per_gpu=self.engine_config.infer_micro_batch_size_per_gpu,
            use_fused_kernels=self.engine_config.use_fused_kernels,
        )

        for key, val in default_keys.items():
            if key not in data.keys():
                tu.assign_non_tensor(data, **{key: val})

        # for sft training, we need to compute loss in eval
        loss_function = self.loss_fn if compute_loss else None

        with (
            self.engine.eval_mode(disable_auto_offload=disable_auto_offload),
            Timer(name="eval_batch", logger=None) as timer,
        ):
            adapter_ctx = self.engine.disable_adapter() if no_lora_adapter else nullcontext()
            with adapter_ctx:
                output = self.engine.infer_batch(data, loss_function=loss_function)
        delta_time = timer.last

        if self.engine.is_mp_src_rank_with_outputs():
            final_output = self._postprocess_output(
                output,
                global_token_num=global_token_num,
                delta_time=delta_time,
                forward_only=True,
                images_seqlens=images_seqlens,
                diffusion_flops_meta=diffusion_flops_meta,
            ).cpu()
        else:
            final_output = None

        return final_output

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def save_checkpoint(self, local_path, hdfs_path=None, global_step=0, max_ckpt_to_keep=None):
        return self.engine.save_checkpoint(local_path, hdfs_path, global_step, max_ckpt_to_keep)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def load_checkpoint(self, local_path, hdfs_path=None, del_local_after_load=False):
        return self.engine.load_checkpoint(local_path, hdfs_path, del_local_after_load)


def resolve_teacher_infer_micro_batch_size(config: DictConfig) -> Optional[int]:
    """Micro batch size the teacher engine splits its forward-only scoring into."""
    infer_micro_bsz = config.ref.get("log_prob_micro_batch_size_per_gpu", None)
    if infer_micro_bsz is None:
        infer_micro_bsz = config.ref.get("ppo_micro_batch_size_per_gpu", None)
    if infer_micro_bsz is None:
        infer_micro_bsz = config.actor.ppo_micro_batch_size_per_gpu
    return infer_micro_bsz


def build_teacher_training_config(
    config: DictConfig,
    model_config: DiffusionModelConfig,
    teacher_model_config: DiffusionDistillationTeacherModelConfig,
) -> TrainingWorkerConfig:
    """Derive the frozen teacher's training config from the ref-shaped scoring config."""
    teacher_config: DiffusionActorConfig = omega_conf_to_dataclass(config.ref)
    teacher_pipeline = model_config.pipeline
    if teacher_model_config.guidance_scale is not None:
        teacher_pipeline = replace(teacher_pipeline, guidance_scale=teacher_model_config.guidance_scale)
    teacher_config.model_config = replace(
        deepcopy(model_config),
        path=teacher_model_config.model_path,
        pipeline=teacher_pipeline,
        lora_rank=0,
        lora_adapter_path=None,
        lora={},
        load_tokenizer=False,
        tokenizer=None,
        processor=None,
        mtp=MtpConfig(enable=False),
    )
    teacher_training_config = TrainingWorkerConfig(
        model_type=teacher_config.model_config.get("model_type", "language_model"),
        model_config=teacher_config.model_config,
        engine_config=teacher_config.engine,
        optimizer_config=teacher_config.optim,
        checkpoint_config=teacher_config.checkpoint,
    )
    teacher_training_config.engine_config.infer_micro_batch_size_per_gpu = resolve_teacher_infer_micro_batch_size(
        config
    )
    return teacher_training_config


def _duplex_agent_loop_selected(rollout_cfg: DictConfig) -> bool:
    """True when the rollout runs the duplex agent loop.

    The duplex loop is the marker that batches carry ``duplex_replay``
    payloads: only then do forwards need the two-stage log-probability
    measure a training-side teacher must reproduce.
    """
    agent_cfg = rollout_cfg.get("agent", None) if rollout_cfg is not None else None
    if not agent_cfg:
        return False
    for key in ("default_agent_loop", "agent_loop"):
        value = agent_cfg.get(key, None)
        if value == "omni_duplex_agent":
            return True
    return False


def build_omni_teacher_training_config(
    config: DictConfig,
    model_config: OmniModelConfig,
    teacher_model_config: DistillationTeacherModelConfig,
) -> TrainingWorkerConfig:
    """Derive the frozen omni AR teacher's training config from the ref-shaped scoring config.

    The duplex teacher scores the same replay the actor consumes: its
    ``TrainingWorker`` keeps the student's model layout — the
    stage, the dense (non-packed) layout, the token budgets — but re-derives
    everything checkpoint-owned from the teacher's path: weights, tokenizer,
    processor, and HF config all load from the teacher directory, because the
    two-stage log-probability measure resolves its forbidden token ids through
    the teacher's own files. Training-only knobs (LoRA, MTP) are dropped — the
    teacher is frozen. The engine/optimizer/checkpoint blocks come from the
    ref-shaped scoring config, exactly like the frozen reference policy.
    """
    # Normalize the ref block's log_prob_* keys the way the reference-policy
    # construction does (init_model's ref branch): the raw schema stores the
    # scoring knobs as ``log_prob_*`` and FSDPActorConfig rejects them.
    with open_dict(config.ref):
        config.ref.ppo_mini_batch_size = config.actor.ppo_mini_batch_size
        config.ref.ppo_micro_batch_size_per_gpu = config.ref.pop("log_prob_micro_batch_size_per_gpu", None)
        config.ref.ppo_micro_batch_size = config.ref.pop("log_prob_micro_batch_size", None)
        config.ref.use_dynamic_bsz = config.ref.pop("log_prob_use_dynamic_bsz", False)
        config.ref.ppo_max_token_len_per_gpu = config.ref.pop("log_prob_max_token_len_per_gpu", None)
        # The omni adapters leave their frozen encoder towers unsharded
        # (``get_fsdp_ignored_module_names``) — an FSDP2-only layout — so the
        # teacher engine must run fsdp2 whatever the ref block says. The model
        # itself is fully frozen (``frozen_model``: the adapter freezes every
        # parameter at configure time, so the unsharded towers satisfy FSDP2's
        # frozen-required contract without LoRA's peft freezing). The config's
        # offload flags are reset here because they describe whole-module
        # residency the pinned engine does not follow: the FSDP2 engine
        # installs its own CPUOffloadPolicy for a forward-only teacher, so the
        # sharded weights still stream from CPU, while the unsharded encoder
        # towers stay resident on the teacher's dedicated GPUs next to the
        # replay's mel features.
        config.ref.strategy = "fsdp2"
        config.ref.fsdp_config.param_offload = False
        config.ref.fsdp_config.optimizer_offload = False
    teacher_config = omega_conf_to_dataclass(config.ref)
    re_derived = {
        # Resolved from the teacher's path by ``OmniModelConfig.__post_init__``.
        "path",
        "local_path",
        "hf_config_path",
        "local_hf_config_path",
        "tokenizer_path",
        "local_tokenizer_path",
        "tokenizer",
        "processor",
        "hf_config",
        "architecture",
        "architectures",
        "share_embeddings_and_output_weights",
        # The teacher is frozen: no LoRA targeting, no adapters, no MTP.
        "lora_rank",
        "lora_alpha",
        "lora",
        "lora_adapter_path",
        "target_modules",
        "target_parameters",
        "exclude_modules",
        "policy_state_adapters",
        "mtp",
    }
    carried = {}
    for field_info in fields(model_config):
        if field_info.name in re_derived:
            continue
        value = getattr(model_config, field_info.name)
        if value is MISSING:
            continue
        carried[field_info.name] = value
    carried["path"] = teacher_model_config.model_path
    carried["frozen_model"] = True
    teacher_model_cfg = OmniModelConfig(**carried)
    teacher_config.model_config = teacher_model_cfg
    teacher_training_config = TrainingWorkerConfig(
        model_type=teacher_model_cfg.get("model_type", "language_model"),
        model_config=teacher_model_cfg,
        engine_config=teacher_config.engine,
        optimizer_config=teacher_config.optim,
        checkpoint_config=teacher_config.checkpoint,
    )
    teacher_training_config.engine_config.infer_micro_batch_size_per_gpu = resolve_teacher_infer_micro_batch_size(
        config
    )
    teacher_training_config.engine_config.use_remove_padding = teacher_model_cfg.get("use_remove_padding", False)
    teacher_training_config.engine_config.use_dynamic_bsz = teacher_config.use_dynamic_bsz
    teacher_training_config.engine_config.infer_max_token_len_per_gpu = teacher_config.ppo_max_token_len_per_gpu
    return teacher_training_config


class ActorRolloutRefWorker(Worker, DistProfilerExtension):
    """Hybrid worker that includes actor model, rollout and optional ref model.
    For standalone actor or rollout, use ActorWorker or BaseRollout respectively.

    NOTE: ActorRolloutRefWorker no longer support spmd mode and run native server mode.
    """

    def __init__(
        self,
        config: DictConfig,
        role: str,
        distillation_config: Optional[DistillationConfig] = None,
        teacher_key: Optional[str] = None,
        **kwargs,
    ):
        Worker.__init__(self)
        self.config = config
        self.distillation_config = distillation_config
        self.distillation_enabled = is_distillation_enabled(distillation_config)
        self.teacher_key = teacher_key
        self.role = role
        self.actor: TrainingWorker = None
        self.ref: TrainingWorker = None
        self.teachers: dict[str, TrainingWorker] = {}
        self.rollout: BaseRollout = None
        assert self.role in ["actor", "rollout", "ref", "teacher", "actor_rollout", "actor_rollout_ref"]
        self._is_actor = self.role in ["actor", "actor_rollout", "actor_rollout_ref"]
        self._is_rollout = self.role in ["rollout", "actor_rollout", "actor_rollout_ref"]
        self._is_ref = self.role in ["ref", "actor_rollout_ref"]

        if self._is_actor:
            omega_profiler_config = config.actor.get("profiler", {})
        elif self._is_rollout:
            # NOTE: In colocation mode, rollout config may not take effect (follow the actor config)
            # This is for extendability in AsyncRL cases
            omega_profiler_config = config.rollout.get("profiler", {})
        else:
            omega_profiler_config = config.ref.get("profiler", {})

        profiler_config = omega_conf_to_dataclass(omega_profiler_config, dataclass_type=ProfilerConfig)
        if omega_profiler_config.get("tool", None) in ["npu", "nsys", "torch", "torch_memory", "precision_debugger"]:
            tool_config = omega_conf_to_dataclass(
                omega_profiler_config.get("tool_config", {}).get(omega_profiler_config.get("tool"))
            )
        else:
            tool_config = None

        self.enable_routing_replay = (
            self.config.actor.strategy == "megatron" and self.config.actor.megatron.router_replay.mode != "disabled"
        )

        DistProfilerExtension.__init__(
            self, DistProfiler(rank=self.rank, config=profiler_config, tool_config=tool_config)
        )

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def set_loss_fn(self, loss_fn):
        self.actor.set_loss_fn(loss_fn=loss_fn)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def to(self, device, model=True, optimizer=True, grad=True):
        """Manual control of load/offload"""
        self.actor.to(device=device, model=model, optimizer=optimizer, grad=grad)

    def _assign_actor_engine_config(
        self, actor_training_config: TrainingWorkerConfig, model_config, is_diffusion: bool
    ) -> None:
        """Fill the actor engine's micro-batch knobs from the rollout/actor config."""
        if is_diffusion:
            # Diffusion models don't use dynamic batching or token packing.
            # Only micro_batch_size_per_gpu configs are needed.
            actor_training_config.engine_config.micro_batch_size_per_gpu = (
                self.config.actor.ppo_micro_batch_size_per_gpu
            )
            actor_infer_micro_bsz = self.config.rollout.get("log_prob_micro_batch_size_per_gpu", None)
            if actor_infer_micro_bsz is None:
                actor_infer_micro_bsz = self.config.actor.ppo_micro_batch_size_per_gpu
            actor_training_config.engine_config.infer_micro_batch_size_per_gpu = actor_infer_micro_bsz
            assert actor_training_config.engine_config.infer_micro_batch_size_per_gpu is not None, (
                "Diffusion infer_batch requires rollout.log_prob_micro_batch_size_per_gpu or "
                "actor.ppo_micro_batch_size_per_gpu (used by prepare_micro_batches)."
            )
        else:
            actor_use_dynamic_bsz = self.config.actor.get("use_dynamic_bsz", False)
            rollout_log_prob_use_dynamic_bsz = self.config.rollout.get("log_prob_use_dynamic_bsz", False)
            assert actor_use_dynamic_bsz == rollout_log_prob_use_dynamic_bsz

            # assign engine configs
            actor_training_config.engine_config.use_dynamic_bsz = actor_use_dynamic_bsz
            actor_training_config.engine_config.infer_max_token_len_per_gpu = self.config.rollout.get(
                "log_prob_max_token_len_per_gpu", None
            )
            actor_training_config.engine_config.infer_micro_batch_size_per_gpu = self.config.rollout.get(
                "log_prob_micro_batch_size_per_gpu", None
            )
            actor_training_config.engine_config.max_token_len_per_gpu = self.config.actor.get(
                "ppo_max_token_len_per_gpu", None
            )
            actor_training_config.engine_config.micro_batch_size_per_gpu = (
                self.config.actor.ppo_micro_batch_size_per_gpu
            )
            actor_training_config.engine_config.use_remove_padding = model_config.get("use_remove_padding", False)

            if actor_use_dynamic_bsz:
                assert self.config.rollout.get("log_prob_max_token_len_per_gpu") is not None
                assert self.config.actor.get("ppo_max_token_len_per_gpu") is not None
            else:
                assert self.config.rollout.get("log_prob_micro_batch_size_per_gpu") is not None
                assert self.config.actor.ppo_micro_batch_size_per_gpu is not None

    def _build_reference_policy(self, model_config, is_diffusion: bool) -> None:
        """Build this worker's frozen reference TrainingWorker (role: ``ref``)."""
        ref_config: ActorConfig | DiffusionActorConfig = omega_conf_to_dataclass(self.config.ref)

        # The ref model does not need to enable MTP; force it to false.
        ref_config.model_config = deepcopy(model_config)
        if ref_config.model_config.get("model_type", "language_model") == "omni_model":
            ref_config.model_config.trainer_type = self.config.actor.get("trainer_type", "policy_gradient")
        ref_config.model_config.mtp = MtpConfig(enable=False)

        # construct TrainingWorkerConfig
        ref_training_config = TrainingWorkerConfig(
            model_type=ref_config.model_config.get("model_type", "language_model"),
            model_config=ref_config.model_config,
            engine_config=ref_config.engine,
            optimizer_config=ref_config.optim,
            checkpoint_config=ref_config.checkpoint,
            profiler_config=ref_config.profiler,
        )

        # assign engine configs
        ref_infer_micro_bsz = self.config.ref.ppo_micro_batch_size_per_gpu
        if ref_infer_micro_bsz is None and is_diffusion:
            # prepare_micro_batches requires a finite micro-batch; align with actor training micro-batch.
            ref_infer_micro_bsz = self.config.actor.ppo_micro_batch_size_per_gpu
        ref_training_config.engine_config.infer_micro_batch_size_per_gpu = ref_infer_micro_bsz
        ref_training_config.engine_config.use_remove_padding = model_config.get("use_remove_padding", False)
        if is_diffusion:
            assert ref_training_config.engine_config.infer_micro_batch_size_per_gpu is not None, (
                "Diffusion ref infer_batch requires ref.log_prob_micro_batch_size_per_gpu or "
                "actor.ppo_micro_batch_size_per_gpu (used by prepare_micro_batches)."
            )
        else:
            ref_training_config.engine_config.use_dynamic_bsz = self.config.ref.use_dynamic_bsz
            ref_training_config.engine_config.infer_max_token_len_per_gpu = self.config.ref.ppo_max_token_len_per_gpu

        self.ref = TrainingWorker(config=ref_training_config)
        self.ref.reset()
        self.set_dispatch_collect(mesh_name="ref", **self.ref.get_dispatch_collect())

    def _build_duplex_teacher(self, model_config) -> None:
        """Build this worker's frozen duplex-teacher TrainingWorkers (role: ``teacher``).

        Wraps the ref-shaped scoring config, loads each teacher checkpoint,
        and moves the unsharded encoder towers to the worker's device — the
        CPUOffloadPolicy the forward_only engine config forces streams the
        managed params per forward but leaves the towers wherever weight
        loading put them.
        """
        if self.config.actor.strategy not in ("fsdp", "fsdp2"):
            raise NotImplementedError(
                f"The duplex distillation teacher supports fsdp/fsdp2, got {self.config.actor.strategy!r}."
            )
        distillation_config = omega_conf_to_dataclass(self.distillation_config)
        if distillation_config.nnodes == 0:
            raise ValueError(
                "The duplex distillation teacher needs its own resource pool "
                "(distillation.nnodes > 0); the in-actor layout is not supported."
            )
        teacher_models = distillation_config.teacher_models
        if self.teacher_key is not None:
            teacher_models = {self.teacher_key: teacher_models[self.teacher_key]}
        for key, teacher_model_config in teacher_models.items():
            teacher_training_config = build_omni_teacher_training_config(
                config=self.config,
                model_config=model_config,
                teacher_model_config=teacher_model_config,
            )
            teacher = TrainingWorker(config=teacher_training_config)
            teacher.reset()
            self._move_unsharded_towers_to_device(teacher)
            self.teachers[key] = teacher
        # all teachers share the worker's DP layout, so one mesh serves every teacher
        self.set_dispatch_collect(mesh_name="teacher", **next(iter(self.teachers.values())).get_dispatch_collect())

    @staticmethod
    def _move_unsharded_towers_to_device(teacher: TrainingWorker) -> None:
        """Move the encoder towers the omni adapters keep unsharded onto the GPU."""
        from verl.utils.device import get_device_id

        device = get_device_id()
        for tower_name in ("apm", "vpm", "resampler"):
            tower = getattr(teacher.engine.module, tower_name, None)
            if tower is not None:
                tower.to(device)

    def _select_actor_loss_fn(self, actor_config, distillation_config, is_diffusion: bool):
        """Pick the actor's training loss: diffusion, omni DPO, distillation, or plain PPO."""
        # Diffusion distillation lives inside diffusion_loss; distillation_ppo_loss is token-level only.
        actor_model_type = actor_config.model_config.get("model_type", "language_model")
        if is_diffusion:
            return partial(diffusion_loss, config=actor_config)
        if actor_model_type == "omni_model" and getattr(actor_config, "trainer_type", "policy_gradient") == (
            "direct_preference"
        ):
            return partial(omni_loss, config=actor_config)
        if self.distillation_enabled:
            # Duplex OPD batches route through the omni entry for every
            # loss mode: it adds the all-masked-microbatch guard (failed
            # duplex episodes are retained as fully masked rows) on top of
            # verl's loss.
            from verl_omni.trainer.distillation.losses import omni_distillation_ppo_loss

            if distillation_config.distillation_loss.loss_mode in HIDDEN_STATE_LOSS_MODES or (
                _duplex_agent_loop_selected(self.config.rollout)
            ):
                return partial(
                    omni_distillation_ppo_loss,
                    config=actor_config,
                    distillation_config=distillation_config,
                )
            return partial(distillation_ppo_loss, config=actor_config, distillation_config=distillation_config)
        return partial(ppo_loss, config=actor_config)

    def _build_diffusion_teachers(self, model_config) -> None:
        """Build this worker's frozen diffusion-teacher TrainingWorkers (role: ``teacher``)."""
        distillation_config = omega_conf_to_dataclass(self.distillation_config)
        teacher_in_actor = distillation_config.nnodes == 0
        if "teacher" in self.role or ("actor" in self.role and teacher_in_actor):
            if self.config.actor.strategy not in ("fsdp", "fsdp2"):
                raise NotImplementedError(
                    f"The diffusion distillation teacher supports fsdp/fsdp2, got {self.config.actor.strategy!r}."
                )
            student_scheduler_config = build_scheduler(model_config).config
            teacher_models = distillation_config.teacher_models
            if self.teacher_key is not None:
                teacher_models = {self.teacher_key: teacher_models[self.teacher_key]}
            for key, teacher_model_config in teacher_models.items():
                teacher_training_config = build_teacher_training_config(
                    config=self.config,
                    model_config=model_config,
                    teacher_model_config=teacher_model_config,
                )
                teacher = TrainingWorker(config=teacher_training_config)
                teacher.reset()
                if teacher.engine.scheduler.config != student_scheduler_config:
                    raise ValueError(
                        "Teacher and student resolved different scheduler configs; the teacher must replay "
                        "the student's trajectories on the same noise schedule."
                    )
                self.teachers[key] = teacher
            # all teachers share the worker's DP layout, so one mesh serves every teacher
            self.set_dispatch_collect(mesh_name="teacher", **next(iter(self.teachers.values())).get_dispatch_collect())

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def init_model(self):
        model_config: HFModelConfig | DiffusionModelConfig | OmniModelConfig = omega_conf_to_dataclass(
            self.config.model
        )
        is_diffusion = model_config.get("model_type", "language_model") in (
            "diffusion_model",
            "diffusion_composite_model",
            "diffusion_dpo_model",
            "diffusion_nft_model",
        )

        # 1. build reference model
        if "ref" in self.role:
            # TODO: align ref config with actor config
            with open_dict(self.config.ref):
                self.config.ref.ppo_mini_batch_size = self.config.actor.ppo_mini_batch_size
                self.config.ref.ppo_micro_batch_size_per_gpu = self.config.ref.pop(
                    "log_prob_micro_batch_size_per_gpu", None
                )
                if not is_diffusion:
                    self.config.ref.ppo_micro_batch_size = self.config.ref.pop("log_prob_micro_batch_size", None)
                    self.config.ref.use_dynamic_bsz = self.config.ref.pop("log_prob_use_dynamic_bsz", False)
                    self.config.ref.ppo_max_token_len_per_gpu = self.config.ref.pop(
                        "log_prob_max_token_len_per_gpu", None
                    )
            self._build_reference_policy(model_config, is_diffusion)

        # 2. build actor model
        if "actor" in self.role:
            actor_config: ActorConfig = omega_conf_to_dataclass(self.config.actor)
            actor_config.model_config = model_config
            if actor_config.model_config.get("model_type", "language_model") == "omni_model":
                actor_config.model_config.trainer_type = getattr(actor_config, "trainer_type", "policy_gradient")
            distillation_config: Optional[DistillationConfig] = (
                omega_conf_to_dataclass(self.distillation_config) if self.distillation_enabled else None
            )

            actor_training_config = TrainingWorkerConfig(
                model_type=actor_config.model_config.get("model_type", "language_model"),
                model_config=actor_config.model_config,
                engine_config=actor_config.engine,
                optimizer_config=actor_config.optim,
                checkpoint_config=actor_config.checkpoint,
                profiler_config=actor_config.profiler,
            )

            self._assign_actor_engine_config(actor_training_config, model_config, is_diffusion)
            self.loss_fn = self._select_actor_loss_fn(actor_config, distillation_config, is_diffusion)
            self.actor = TrainingWorker(config=actor_training_config)
            self.actor.reset()
            self.actor.set_loss_fn(self.loss_fn)
            self.set_dispatch_collect(mesh_name="actor", **self.actor.get_dispatch_collect())

        # 2.5 build frozen teachers for diffusion on-policy distillation
        if self.distillation_enabled and is_diffusion:
            self._build_diffusion_teachers(model_config)
        # 2.6 build the frozen training-side teacher for duplex AR on-policy
        # distillation: the engine-side teacher loop cannot
        # produce the two-stage masked measure duplex actions need, so a
        # dedicated ``teacher``-role worker scores the same replay trainer-side.
        elif (
            self.distillation_enabled
            and model_config.get("model_type", "language_model") == "omni_model"
            and _duplex_agent_loop_selected(self.config.rollout)
        ):
            if "teacher" in self.role:
                self._build_duplex_teacher(model_config)

        # Rollout weight-sync knobs. Initialized for every role, not only when
        # "rollout" is in self.role: with a separate rollout, update_weights()
        # and the LoRA gather run on the actor worker and must not depend on
        # rollout-role-only attributes.
        self._init_weight_sync_knobs(model_config)

        # 3. build rollout engine
        if "rollout" in self.role:
            rollout_config: RolloutConfig = omega_conf_to_dataclass(self.config.rollout)

            # TODO: move rollout_device_mesh into ServerAdapter
            # 3.1 build rollout device mesh (sglang need only)
            infer_tp = (
                rollout_config.tensor_model_parallel_size
                * rollout_config.data_parallel_size
                * get_rollout_sequence_parallel_size(rollout_config)
            )
            infer_pp = rollout_config.pipeline_model_parallel_size
            infer_world_size = infer_tp * infer_pp
            dp = self.world_size // infer_world_size
            assert self.world_size % infer_world_size == 0, (
                f"rollout world_size: {self.world_size} is not divisible by infer_world_size: {infer_world_size}"
            )
            rollout_device_mesh = init_device_mesh(
                get_device_name(), mesh_shape=(dp, infer_tp, infer_pp), mesh_dim_names=["dp", "infer_tp", "infer_pp"]
            )

            # 3.2 initialize rollout engine
            rollout_cls: type[BaseRollout] = get_rollout_class(rollout_config.name, rollout_config.mode)
            self.rollout = rollout_cls(
                config=rollout_config, model_config=model_config, device_mesh=rollout_device_mesh
            )

        # 4. build checkpoint engine
        if "actor" in self.role:
            checkpoint_engine_config = omega_conf_to_dataclass(self.config.rollout.checkpoint_engine)
            backend = checkpoint_engine_config.backend
            bucket_size = checkpoint_engine_config.update_weights_bucket_megabytes << 20
            engine_kwargs = checkpoint_engine_config.engine_kwargs.get(backend, {})
            # If custom_backend_module is set, import it so plugins can register
            # in CheckpointEngineRegistry before the backend is instantiated.
            import_external_libs(checkpoint_engine_config.custom_backend_module or None)
            self.checkpoint_engine = CheckpointEngineRegistry.new(
                backend, is_master=(torch.distributed.get_rank() == 0), bucket_size=bucket_size, **engine_kwargs
            )

        # Free cached GPU memory so colocated vLLM processes can see it via cudaMemGetInfo
        aggressive_empty_cache(force_sync=True)

    def _init_weight_sync_knobs(self, model_config):
        """Set rollout weight-sync state needed by actor-side methods.

        update_weights() and the LoRA gather read these on workers whose role
        may not include "rollout" (separate rollout layout), so they are derived
        from config for every role instead of only when building the rollout
        engine.
        """
        # LoRA: True while the rollout already holds the base weights, so
        # adapter-only syncs can skip resending them. Only a dummy load_format
        # starts False (the rollout never loaded real base weights).
        self.base_sync_done: bool = "dummy" not in self.config.rollout.load_format
        self.layered_summon = self.config.rollout.get("layered_summon", False)
        # diffusion-only dual-adapter knob; the omni rollout config has no such field
        self.rollout_adapter: str = self.config.rollout.get("rollout_adapter", "default")
        self.lora_settings: LoRASettings = resolve_lora_config(model_config)
        self._zmq_update_seq = 0

    @register(dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="ref"))
    @DistProfiler.annotate(color="olive", role="infer_ref_batch")
    @_with_routing_replay_flag(enabled=False)
    def infer_ref_batch(self, data: TensorDict) -> TensorDict:
        output = self.ref.infer_batch(data=data)
        return output.cpu() if output is not None else None

    @register(dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="teacher"), blocking=False)
    @DistProfiler.annotate(color="olive", role="infer_teacher_batch")
    @_with_routing_replay_flag(enabled=False)
    def infer_teacher_batch(self, data: TensorDict) -> TensorDict:
        teacher_key = tu.pop(data, key="teacher_key")
        output = self.teachers[teacher_key].infer_batch(data=data)
        return output.cpu() if output is not None else None

    @register(dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="teacher"))
    @DistProfiler.annotate(color="olive", role="duplex_teacher_logprobs")
    @_with_routing_replay_flag(enabled=False)
    def compute_teacher_logprobs(self, data: TensorDict) -> TensorDict:
        """Score a duplex batch under the frozen teacher's two-stage joint.

        The duplex AR teacher path: the same replay the
        actor consumes — prompt, response, audio bounds, and the
        ``duplex_replay`` payloads riding the non-tensor columns — goes through
        the teacher's own forward. The pipeline hooks apply unchanged: the
        teacher's audio tower encodes the replay's mel clips and
        ``prepare_model_outputs`` converts the teacher logits to the engine's
        two-stage joint at every masked response position, so the teacher and
        the student are measured under the same probability-processing
        convention. No gradient flows through the teacher.
        """
        if not self.teachers:
            raise RuntimeError(
                "compute_teacher_logprobs reached a worker with no teacher built; the duplex OPD "
                "teacher requires a distillation resource pool (distillation.nnodes > 0)."
            )
        teacher_key = tu.pop(data, key="teacher_key", default=None)
        if teacher_key is None:
            if len(self.teachers) != 1:
                raise ValueError(
                    f"Multiple teachers configured ({sorted(self.teachers)}) but no teacher_key routed the batch; "
                    "set distillation.teacher_key."
                )
            teacher_key = next(iter(self.teachers))
        tu.assign_non_tensor(data, compute_loss=False, calculate_entropy=False)
        output = self.teachers[teacher_key].infer_batch(data=data)
        return output.cpu() if output is not None else None

    @register(dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="actor"))
    @DistProfiler.annotate(color="blue", role="infer_actor_batch")
    @_with_routing_replay_flag(enabled=True)
    def infer_actor_batch(self, data: TensorDict) -> TensorDict:
        output = self.actor.infer_batch(data)

        return output.cpu() if output is not None else None

    # Upstream v1 names: verl's PPO v1 trainers call compute_log_prob / compute_ref_log_prob;
    # the diffusion trainers call the infer_* names above.
    @register(dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="ref"))
    @DistProfiler.annotate(color="olive", role="ref_compute_log_prob")
    @_with_routing_replay_flag(enabled=False)
    def compute_ref_log_prob(self, data: TensorDict) -> TensorDict:
        output = self.ref.infer_batch(data=data)
        return output.cpu() if output is not None else None

    @register(dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="actor"))
    @DistProfiler.annotate(color="blue", role="actor_compute_log_prob")
    @_with_routing_replay_flag(enabled=True)
    def compute_log_prob(self, data: TensorDict) -> TensorDict:
        output = self.actor.infer_batch(data)
        return output.cpu() if output is not None else None

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def set_teacher_unembeds(self, teacher_unembeds: dict[str, torch.Tensor]) -> None:
        """Store teacher lm_head weights for hidden-state (nitrobrew) loss.

        Each entry is ``{teacher_key: W [V, D_t]}`` bf16.  Factored into the
        micro-batch on ``update_actor`` via a NonTensorData reference so the
        chunked KL kernel can reconstruct teacher logits on this rank.

        Args:
            teacher_unembeds: key -> unembedding matrix (CPU/any device).
        """
        assert "actor" in self.role, "set_teacher_unembeds is only valid for actor workers"
        self._teacher_unembeds: dict[str, torch.Tensor] = {
            key: W.detach().to(dtype=torch.bfloat16).cpu().contiguous() for key, W in teacher_unembeds.items()
        }
        self._teacher_key_vocab: list[str] = sorted(teacher_unembeds.keys())

    @register(dispatch_mode=make_nd_compute_dataproto_dispatch_fn(mesh_name="actor"))
    @DistProfiler.annotate(color="red", role="actor_update", scheduled=True)
    @_with_routing_replay_flag(enabled=True)
    def update_actor(self, data: TensorDict) -> TensorDict:
        tu.assign_non_tensor(data, enable_timestep_staging=self.config.actor.get("enable_timestep_staging", False))
        tu.assign_non_tensor(
            data,
            use_no_sync_for_gradient_accumulation=self.config.actor.get("use_no_sync_for_gradient_accumulation", False),
        )
        if getattr(self, "_teacher_unembeds", None):
            data["teacher_unembeds"] = NonTensorData(self._teacher_unembeds)
            data["teacher_key_to_id"] = NonTensorData({key: i for i, key in enumerate(self._teacher_key_vocab)})
        output = self.actor.train_mini_batch(data=data)
        return output.cpu() if output is not None else None

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def get_lora_peft_config(self):
        """Return the actor's LoRA ``peft_config`` dict, or ``None`` if not a LoRA run.

        Collective-free: ``peft_config`` is adapter metadata (r/alpha/target_modules),
        not a parameter, so it can be read without summoning FSDP params. Used by the
        checkpoint engine manager to forward ``peft_config`` to the standalone rollout
        so it applies LoRA deltas via ``add_lora`` instead of a full ``load_weights``.
        """
        if "actor" not in self.role:
            return None
        engine = getattr(self.actor, "engine", None)
        peft_config = _get_engine_lora_config(engine, self.rollout_adapter)
        # ``merge=True`` means LoRA deltas are merged into base weights before
        # sync, so the standalone rollout must use the full-weight path.
        plan = resolve_lora_sync_plan(
            self.lora_settings,
            adapter_name=self.rollout_adapter,
            has_adapter=peft_config is not None,
            base_sync_done=self.base_sync_done,
        )
        result = peft_config if plan.send_peft_config else None
        logger.debug("get_lora_peft_config role=%s -> %s", self.role, "LoRA" if result else "none")
        return result

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def get_lora_weight_checksum(self):
        """Return a lightweight checksum of the actor's LoRA adapter weights.

        Collective-free per rank: iterates the peft model's named parameters and
        sums every ``lora_A``/``lora_B`` tensor (as float32) plus a count. Used by
        the separate-async diffusion trainer to verify the same source LoRA
        weights are being pushed to both the colocated and standalone rollout
        replicas. Returns ``None`` when the actor is not training a LoRA adapter
        (e.g. ``lora_settings.merge=True`` or no LoRA), so the caller can skip the check.
        """
        if "actor" not in self.role:
            return None
        if self.lora_settings.merge:
            return None
        engine = getattr(self.actor, "engine", None)
        if _get_engine_lora_config(engine, self.rollout_adapter) is None:
            return None

        total_sum = 0.0
        num_tensors = 0
        first_lora_a = None
        first_lora_b = None
        last_name = None
        for peft_model in _iter_actor_lora_peft_models(engine, self.rollout_adapter):
            for name, param in peft_model.named_parameters():
                if "lora_A" in name or "lora_B" in name:
                    try:
                        total_sum += param.detach().float().sum().item()
                    except Exception:
                        # Sharded/flat params may not be directly summable; skip
                        # them but still count so the caller sees the path ran.
                        pass
                    num_tensors += 1
                    last_name = name
                    if first_lora_a is None and "lora_A" in name:
                        first_lora_a = name
                    if first_lora_b is None and "lora_B" in name:
                        first_lora_b = name
        if num_tensors == 0:
            return None
        return {
            "num_lora_tensors": num_tensors,
            "sum": total_sum,
            "first_lora_a": first_lora_a,
            "first_lora_b": first_lora_b,
            "last_name": last_name,
        }

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def copy_adapter(self, source: str = "default", target: str = "old"):
        assert "actor" in self.role, "copy_adapter only supports actor role"
        self.actor.copy_adapter(source=source, target=target)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def ema_update_adapter(self, source: str = "default", target: str = "old", decay: float = 0.0):
        assert "actor" in self.role, "ema_update_adapter only supports actor role"
        self.actor.ema_update_adapter(source=source, target=target, decay=decay)

    def _offload_actor_and_empty_cache(self, timings: Optional[dict] = None, device_index: Optional[int] = None):
        """Offload actor params to CPU and free cached GPU memory.

        Safe to run from a worker thread (via ``asyncio.to_thread``): FSDP param
        offload moves the local shard without collectives, and any gathered LoRA
        tensors live in separate allocations that are unaffected by moving the
        base param storage to CPU.
        """
        if device_index is not None:
            get_torch_device().set_device(device_index)
        start = time.perf_counter()
        if self.actor.engine.is_param_offload_enabled:
            self.actor.engine.to("cpu", model=True, optimizer=False, grad=False)
        get_torch_device().synchronize()
        get_torch_device().empty_cache()
        if timings is not None:
            timings["offload_actor_to_cpu"] = time.perf_counter() - start

    def _gather_lora_weights(self, timings: Optional[dict] = None, device_index: Optional[int] = None):
        """Gather LoRA adapter params into a CPU dict, without offloading the actor.

        ``collect_lora_params`` materializes the LoRA tensors in independent
        CPU allocations. The capacity-bound path gathers and releases the actor
        in one worker thread; the non-offload path also gathers in a worker thread.
        """
        if device_index is not None:
            get_torch_device().set_device(device_index)
        gather_start = time.perf_counter()
        per_tensor_param, peft_config = self.actor.engine.get_per_tensor_param(
            layered_summon=self.layered_summon,
            base_sync_done=True,
            adapter_name=self.rollout_adapter,
        )
        lora_weights = {name: tensor for name, tensor in per_tensor_param}
        if timings is not None:
            timings["get_per_tensor_param"] = time.perf_counter() - gather_start
        return lora_weights, peft_config

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def load_checkpoint(self, local_path, hdfs_path=None, del_local_after_load=False):
        assert "actor" in self.role, "load_checkpoint only support actor role"
        self.actor.load_checkpoint(local_path, hdfs_path, del_local_after_load)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL)
    def save_checkpoint(self, local_path, hdfs_path=None, global_step=0, max_ckpt_to_keep=None):
        assert "actor" in self.role, "save_checkpoint only support actor role"
        self.actor.save_checkpoint(local_path, hdfs_path, global_step, max_ckpt_to_keep)

    @register(dispatch_mode=Dispatch.ONE_TO_ALL, blocking=False)
    async def update_weights(self, global_steps: int = None, mode: str = "auto"):
        """Update weights from trainer to rollout.

        1. For sync training with colocated trainer and rollout (``mode="naive"``),
           update rollout directly from the model engine.
           - before update_weights: rollout should be in sleep mode.
           - after update_weights: rollout should be in wake_up mode.
        2. For async training with disaggregated trainer and rollout (any non-naive
           ``mode``), send weights only through the checkpoint engine.

        LoRA handling: the sync plan (``resolve_lora_sync_plan``) decides what to
        send. With ``model.lora.merge=True`` the engine returns merged full
        HF-keyed params with peft_config=None, so the rollout receives a standard
        weight update; adapter mode ships base weights plus ``peft_config`` on
        the first sync, then adapter-only deltas.

        Args:
            global_steps: Current global training step count, passed to rollout for
                logging/tracking.
            mode: Weight update strategy. ``"auto"`` resolves from
                ``config.rollout.checkpoint_engine.backend``; ``"naive"`` uses direct
                colocated sync; any other value delegates to
                ``checkpoint_engine.send_weights``.
        """

        # Resolve mode: "auto" falls back to config, explicit values take precedence
        effective_mode = mode if mode != "auto" else self.config.rollout.checkpoint_engine.backend

        # 0. send_weights only for async training with disaggregated trainer and rollout
        if effective_mode != "naive":
            if effective_mode == "omni_delta_sharded":
                # The delta engine owns the sync state machine (seed vs steady,
                # snapshot prime), so it drives the training engine itself.
                # Full-weight only: the engine's shard export raises under LoRA.
                with RLInsightLogger.trace_state("update_weights", state_lane_id=f"rank_{self.rank}"):
                    metrics = await self.checkpoint_engine.send_weights(self.actor.engine, global_steps=global_steps)
                return metrics or {}

            actor_has_lora = _get_engine_lora_config(self.actor.engine, self.rollout_adapter) is not None
            plan = resolve_lora_sync_plan(
                self.lora_settings,
                adapter_name=self.rollout_adapter,
                has_adapter=actor_has_lora,
                base_sync_done=self.base_sync_done,
            )
            if plan.export is SyncExport.ADAPTER:
                logger.debug(
                    "adapter-only LoRA send: backend=%s global_steps=%s adapter=%s",
                    effective_mode,
                    global_steps,
                    self.rollout_adapter,
                )
                per_tensor_param, _ = self.actor.engine.get_per_tensor_param(
                    base_sync_done=True,
                    adapter_name=self.rollout_adapter,
                )
                with RLInsightLogger.trace_state("update_weights", state_lane_id=f"rank_{self.rank}"):
                    await self.checkpoint_engine.send_weights(per_tensor_param, global_steps=global_steps)
                return
            if plan.send_peft_config:
                # The standalone rollout already holds the base weights it loaded
                # from ``load_format``; only adapter deltas can follow here.
                raise ValueError(
                    f"checkpoint engine backend {effective_mode!r} cannot stage the first adapter "
                    "sync: the rollout must load real base weights (a non-dummy rollout.load_format)."
                )
            per_tensor_param, _ = self.actor.engine.get_per_tensor_param(adapter_name=self.rollout_adapter)
            with RLInsightLogger.trace_state("update_weights", state_lane_id=f"rank_{self.rank}"):
                await self.checkpoint_engine.send_weights(per_tensor_param, global_steps=global_steps)
            return

        # Per-component wall-clock timings (seconds) for monitoring.
        timings: dict[str, float] = {}
        update_weights_start = time.perf_counter()

        set_expandable_segments(False)
        log_gpu_memory_usage("Before resume weights", logger=logger)

        # Read adapter metadata without triggering a collective parameter gather,
        # then resolve the one sync plan for this update.
        actor_has_lora = _get_engine_lora_config(self.actor.engine, self.rollout_adapter) is not None
        plan = resolve_lora_sync_plan(
            self.lora_settings,
            adapter_name=self.rollout_adapter,
            has_adapter=actor_has_lora,
            base_sync_done=self.base_sync_done,
        )
        self.rollout.sleep_level = plan.sleep_level
        # Adapter deltas ride the direct-IPC fast path (the rollout already holds
        # the base weights and stays at level-1 sleep); every other row is the
        # standard bucketed sync, which also stages the first base weights.
        use_lora_fast_path = plan.export is SyncExport.ADAPTER
        # With actor parameter offload, the actor and resumed rollout weights
        # cannot safely coexist on a capacity-bound colocated GPU.
        release_actor_before_resume = use_lora_fast_path and self.actor.engine.is_param_offload_enabled

        # 2. Resume early only when the actor need not be released first. Keep
        #    the existing overlap for all other paths.
        resume_weights_task = None
        if self.config.rollout.free_cache_engine and not release_actor_before_resume:
            resume_weights_task = asyncio.create_task(
                _timed_await("resume_weights", timings, self.rollout.resume(tags=["weights"]))
            )

        # 3. sync weights.
        offloaded = False
        offload_task = None
        kv_cache_resumed = False
        if use_lora_fast_path:
            torch_device = get_torch_device()
            device_index = torch_device.current_device() if torch_device.is_available() else None

            def run_on_caller_device(operation):
                if device_index is not None:
                    get_torch_device().set_device(device_index)
                return operation(timings)

            if release_actor_before_resume:
                # Gather and release belong to one thread, which must finish even
                # if its awaiting coroutine is cancelled. A worker thread does not
                # inherit the caller's current accelerator device.
                def gather_then_offload(timings):
                    try:
                        return self._gather_lora_weights(timings)
                    finally:
                        self._offload_actor_and_empty_cache(timings)

                gather_task = asyncio.create_task(asyncio.to_thread(run_on_caller_device, gather_then_offload))
                try:
                    lora_weights, peft_config = await asyncio.shield(gather_task)
                except asyncio.CancelledError as cancelled:
                    # Shielding keeps the thread alive; drain it before this RPC
                    # exits, including when cancellation is requested again.
                    while not gather_task.done():
                        try:
                            await asyncio.shield(gather_task)
                        except asyncio.CancelledError:
                            continue
                        except Exception:
                            break
                    worker_error = gather_task.exception()
                    if worker_error is not None:
                        raise cancelled from worker_error
                    raise
                offloaded = True
                log_gpu_memory_usage("After actor offload before resume weights", logger=logger)
                if self.config.rollout.free_cache_engine:
                    # The actor is released and the IPC bucket holds only the adapter, so the cache
                    # fits now; one server wake handshake replaces two on every sync.
                    await _timed_await("resume_weights", timings, self.rollout.resume(tags=["weights", "kv_cache"]))
                    kv_cache_resumed = True
            else:
                # Preserve gather/resume and offload/IPC overlap when the actor
                # does not offload parameters.
                gather_task = asyncio.create_task(asyncio.to_thread(run_on_caller_device, self._gather_lora_weights))
                if resume_weights_task is not None:
                    await resume_weights_task
                lora_weights, peft_config = await gather_task
                offload_task = asyncio.create_task(
                    asyncio.to_thread(run_on_caller_device, self._offload_actor_and_empty_cache)
                )
            log_gpu_memory_usage("After resume weights", logger=logger)

            try:
                # Use ZMQ IPC to transfer LoRA weights, bypassing Ray serialization.
                # Broadcast only the update id. Each vLLM worker combines it with its
                # rank-local base handle, preserving the one-sender/one-receiver route.
                sync_start = time.perf_counter()
                # update_weights is dispatched ONE_TO_ALL, so every actor rank advances
                # this sequence exactly once for the same LoRA update.
                zmq_update_id = make_update_zmq_id(global_steps, self._zmq_update_seq)
                self._zmq_update_seq += 1
                zmq_handle = make_update_zmq_handle(self.rollout.zmq_handle, zmq_update_id)
                future = await self.rollout._execute_method(
                    "update_weights_from_ipc",
                    non_block=True,
                    kwargs={
                        "peft_config": peft_config,
                        "base_sync_done": True,
                        "use_shm": self.rollout.use_shm,
                        "zmq_update_id": zmq_update_id,
                    },
                )
                # The sender allocates and IPC-maps a device buffer of the bucket size on every sync;
                # size it to the adapter payload rather than the full-weight bucket the config carries.
                lora_mb = math.ceil(sum(t.numel() * t.element_size() for t in lora_weights.values()) / (1 << 20))
                configured_mb = self.config.rollout.checkpoint_engine.update_weights_bucket_megabytes
                bucket_size_mb = max(1, min(configured_mb, lora_mb))
                sender = BucketedWeightSender(
                    zmq_handle=zmq_handle,
                    bucket_size_mb=bucket_size_mb,
                    use_shm=self.rollout.use_shm,
                )
                with RLInsightLogger.trace_state("update_weights", state_lane_id=f"rank_{self.rank}"):
                    await sender.async_send_weights(lora_weights.items())
                    if future is not None:
                        await future
                # Mirror ServerAdapter.update_weights: reset caches and stamp the weight version.
                if self.rollout.rollout_rank == 0 and self.rollout._ensure_server_handle():
                    await self.rollout.server_handle.clear_kv_cache.remote()
                    if global_steps is not None:
                        await self.rollout.server_handle.set_global_steps.remote(global_steps)
                timings["update_weights_sync"] = time.perf_counter() - sync_start
            except BaseException:
                if kv_cache_resumed:
                    # Sleep the rollout again so a failed sync cannot generate on stale weights.
                    await self.rollout.release()
                raise
        else:
            # Normal path: resume rollout weight memory, gather actor params and
            # sync via the standard bucketed-IPC pipeline.
            if resume_weights_task is not None:
                await resume_weights_task
            log_gpu_memory_usage("After resume weights", logger=logger)

            # First adapter sync: the base weights must land before the deltas so
            # the rollout never holds a PEFT wrapper without weights.
            if plan.send_peft_config:
                per_tensor_param_base, peft_config = self.actor.engine.get_per_tensor_param(
                    layered_summon=self.layered_summon,
                    base_sync_done=False,
                    adapter_name=self.rollout_adapter,
                )
                await self.rollout.update_weights(
                    per_tensor_param_base, peft_config=peft_config, base_sync_done=False, global_steps=global_steps
                )

            # sync weights: For SGLang, we need base first (when needed), then adapter/merged
            per_tensor_param, peft_config = self.actor.engine.get_per_tensor_param(
                layered_summon=self.layered_summon,
                base_sync_done=True,
                adapter_name=self.rollout_adapter,
            )

            with RLInsightLogger.trace_state("update_weights", state_lane_id=f"rank_{self.rank}"):
                await self.rollout.update_weights(
                    per_tensor_param, peft_config=peft_config, base_sync_done=True, global_steps=global_steps
                )

        log_gpu_memory_usage("After update_weights", logger=logger)

        # 4. Offload if not already done. The capacity-bound LoRA path released
        #    the actor before resume; the original overlap path awaits here.
        if offload_task is not None:
            await offload_task
        elif not offloaded:
            self._offload_actor_and_empty_cache(timings)
        log_gpu_memory_usage("After offload model to cpu", logger=logger)

        # 5. resume kv_cache
        if self.config.rollout.free_cache_engine and not kv_cache_resumed:
            await _timed_await("resume_kv_cache", timings, self.rollout.resume(tags=["kv_cache"]))
        log_gpu_memory_usage("After resume kv_cache", logger=logger)

        self.base_sync_done = True
        set_expandable_segments(True)

        timings["update_weights_total"] = time.perf_counter() - update_weights_start
        logger.debug(
            "update_weights timing (ms): %s",
            {k: round(v * 1000, 2) for k, v in timings.items()},
        )

    @register(dispatch_mode=Dispatch.DP_COMPUTE, blocking=False)
    def execute_checkpoint_engine(self, method: str, *args, **kwargs):
        """Execute checkpoint engine method.

        Args:
            method (str): Checkpoint engine method name.
            *args: Variable length argument list.
            **kwargs: Arbitrary keyword arguments.

        """
        return getattr(self.checkpoint_engine, method)(*args, **kwargs)
