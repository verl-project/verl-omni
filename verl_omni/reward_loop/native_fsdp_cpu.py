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

"""CPU/Gloo placement for the same frozen two-rank reward execution contract."""

import os
import uuid

import ray
import torch
import torch.distributed as dist
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy
from torch.distributed.checkpoint.state_dict import StateDictOptions, set_model_state_dict
from verl.single_controller.ray.base import get_master_addr_port

from verl_omni.workers.config.reward import NativeRewardModelConfig

from .native_fsdp import PickScoreFSDPRank, terminate_ranks


def load_cpu_state_dict(model: torch.nn.Module, full_state: dict) -> None:
    """Use PyTorch's public loader because pinned verl materializes on an accelerator."""
    if dist.get_rank() == 0:
        model.to("cpu")
    else:
        model.to_empty(device="cpu")
    set_model_state_dict(model, full_state, options=StateDictOptions(full_state_dict=True, broadcast_from_rank0=True))
    # CLIP position IDs are non-persistent buffers and absent from the checkpoint.
    for _, buffer in sorted(model.named_buffers()):
        dist.broadcast(buffer, src=0)


def build_cpu_ranks(model: NativeRewardModelConfig) -> list[ray.actor.ActorHandle]:
    """Place one Gloo pair on the controller node without reserving GPU bundles."""
    timeout = model.fsdp.timeout
    cpus_per_rank = model.placement.cpus_per_worker
    strategy = NodeAffinitySchedulingStrategy(node_id=ray.get_runtime_context().get_node_id(), soft=False)
    address, port = ray.get(get_master_addr_port.options(scheduling_strategy=strategy).remote(), timeout=timeout)
    workers = []
    prefix = f"native_fsdp_cpu_{uuid.uuid4().hex[:8]}"
    try:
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
            workers.append(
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
        return workers
    except BaseException as primary:
        try:
            terminate_ranks(workers, min(timeout, 10))
        except BaseException as cleanup:
            raise BaseExceptionGroup("CPU FSDP construction and cleanup failed", [primary, cleanup]) from None
        raise
