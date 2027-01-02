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
"""Two-step PE acceptance checks loaded only by the smoke launcher."""

import math

import ray
import transfer_queue as tq
from omegaconf import DictConfig
from tensordict import TensorDict

from verl_omni.agent_loop.prompt_enhancer_agent_loop import PromptEnhancerAgentLoopManager
from verl_omni.trainer.omni.ray_prompt_enhancer_trainer import PromptEnhancerTaskRunnerBase
from verl_omni.utils.config import resolve_lora_config


def verify_scores(config: DictConfig, prompts: TensorDict, partition: str) -> list[int]:
    """Count real single-turn writes before V1 consumes or pads the group."""
    rollout = config.actor_rollout_ref.rollout
    default_n = rollout.val_kwargs.n if partition == "val" else rollout.n
    expected = dict.fromkeys(prompts["uid"], default_n)
    if "__rollout_n__" in prompts:
        expected = {row["uid"]: int(row["__rollout_n__"]) for row in prompts}
    counts = dict.fromkeys(expected, 0)
    for key, tag in tq.kv_list(partition).get(partition, {}).items():
        uid = key.rsplit("_", 2)[0]
        if uid in counts and tag.get("status") == "success":
            counts[uid] += 1
    print(f"PE {partition} scored trajectories per prompt: {counts}", flush=True)
    if not counts or counts != expected:
        raise RuntimeError(f"Expected scored trajectories {expected}, got {counts}")
    return list(counts.values())


class SmokeAgentLoopManager(PromptEnhancerAgentLoopManager):
    """Observe the resident policy at each training and validation dispatch."""

    def bind_replicas(self, trainer) -> None:
        replicas = trainer.llm_server_manager.get_replicas()
        if not replicas or list(trainer.checkpoint_manager.replicas) != list(replicas):
            raise RuntimeError("Only AR replicas may participate in checkpoint synchronization")
        generators = trainer.generator.get_replicas()
        pools = trainer.resource_pool_manager.resource_pool_dict
        generator_pools = [pool for name, pool in pools.items() if name.startswith("generator_pool_")]
        if not generators or [replica.resource_pool for replica in generators] != generator_pools:
            raise RuntimeError("Every frozen replica must bind its own trainer-provided pool")
        for replica in generators:
            nodes = ray.get(
                [
                    worker.__ray_call__.remote(lambda _: ray.get_runtime_context().get_node_id())
                    for worker in replica.workers
                ],
                timeout=self.config.prompt_enhancer.startup_timeout,
            )
            if len(nodes) != replica.world_size or len(set(nodes)) != 1:
                raise RuntimeError(f"Frozen replica {replica.replica_rank} has unexpected worker placement: {nodes}")
        self.servers = [replica.server_handle for replica in replicas]
        self.previous = None
        self.observed = []
        self.pending_counts: dict[str, list[int]] = {}

    def _check_adapters(self, step: int) -> None:
        from verl.workers.rollout.vllm_rollout.utils import VLLM_LORA_INT_ID

        refs = [server.collective_rpc.remote("pe_adapter_digest", args=(VLLM_LORA_INT_ID,)) for server in self.servers]
        ranks = ray.get(refs, timeout=self.config.prompt_enhancer.batch_timeout)
        tp = self.config.actor_rollout_ref.rollout.tensor_model_parallel_size
        policies = []
        for group in ranks:
            ordered = sorted(group)
            if [rank for rank, _ in ordered] != list(range(tp)):
                raise RuntimeError(f"Expected one adapter digest per TP rank, got {group}")
            policies.append(tuple(digest for _, digest in ordered))
        print(f"PE AR adapter digests at step {step}: {policies}", flush=True)
        policy = policies[0]
        if any(other != policy for other in policies[1:]):
            raise RuntimeError(f"AR replicas disagree at step {step}: {policies}")
        if self.previous is not None:
            previous_step, previous = self.previous
            if (step == previous_step) != (policy == previous):
                raise RuntimeError(f"Unexpected AR adapter change or missed update at {previous_step} -> {step}")
        self.previous = step, policy

    def generate_sequences(self, prompts: TensorDict) -> None:
        if len(prompts) == 0:
            return
        validate = "validate" in prompts and prompts["validate"]
        partition = "val" if validate else "train"
        # Validation follows the update. The next training batch uses that same policy.
        step = prompts["global_steps"] if validate else prompts["global_steps"] - 1
        self._check_adapters(step)
        super().generate_sequences(prompts)
        counts = verify_scores(self.config, prompts, partition)
        # V1 drains metrics once per training step or full validation pass.
        if partition not in self.pending_counts:
            self.observed.append((partition, step))
        self.pending_counts.setdefault(partition, []).extend(counts)

    def pop_metrics(self, partition: str) -> dict[str, float]:
        """Compare the trainer's rollout counters with TQ writes observed before sampling."""
        metrics = super().pop_metrics(partition)
        counts = self.pending_counts.pop(partition)
        expected = {
            "requested": sum(counts),
            "scored": sum(counts),
            "groups": len(counts),
            "singleton_groups": counts.count(1),
            "success_rate": 1.0,
            "complete_group_fraction": 1.0,
        }
        for name, value in expected.items():
            key = f"pe/{partition}/{name}"
            if metrics[key] != value:
                raise RuntimeError(f"{key}: expected {value} from TQ, got {metrics[key]}")
        wall = "timing_s/pe_rollout" if partition == "train" else "timing_s/pe_val_rollout"
        for key in [wall, *(f"pe/{partition}/{stage}_request_s/mean" for stage in ("ar", "t2i", "reward"))]:
            if not math.isfinite(metrics[key]) or metrics[key] <= 0:
                raise RuntimeError(f"Expected a positive duration for {key}, got {metrics[key]}")
        return metrics


@ray.remote
class SmokeTaskRunner(PromptEnhancerTaskRunnerBase):
    def run(self, config: DictConfig) -> None:
        lora = resolve_lora_config(config.actor_rollout_ref.model)
        if not lora.enabled or lora.merge:
            raise ValueError("The PE smoke run requires unmerged AR LoRA")
        rollout = config.actor_rollout_ref.rollout
        if rollout.data_parallel_size != 1 or rollout.pipeline_model_parallel_size != 1:
            raise ValueError("The smoke check needs AR DP=1 and PP=1 to collect one adapter digest per TP rank")
        trainer = config.trainer
        if trainer.critic_warmup > 0 or trainer.resume_mode != "disable":
            raise ValueError("The smoke check requires a fresh run with no critic warmup")
        if (
            trainer.total_training_steps != 2
            or trainer.test_freq != 1
            or not trainer.val_before_train
            or trainer.val_only
        ):
            raise ValueError("Smoke requires two training steps with validation before training and after each update")
        super().run(config)
        expected = [("val", 0), ("train", 0), ("val", 1), ("train", 1), ("val", 2)]
        if self.agent_loop_manager.observed != expected:
            raise RuntimeError(f"Expected two updates with validation, got {self.agent_loop_manager.observed}")
        if self.agent_loop_manager.pending_counts:
            raise RuntimeError("The trainer did not collect all rollout metrics")

    def init_agent_loop_manager(self) -> None:
        super().init_agent_loop_manager()
        self.agent_loop_manager.bind_replicas(self.trainer)
