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

import ray
import transfer_queue as tq
from omegaconf import DictConfig
from tensordict import TensorDict

from verl_omni.agent_loop.prompt_enhancer import PromptEnhancerAgentLoopManager
from verl_omni.trainer.prompt_enhancer import PromptEnhancerTaskRunner
from verl_omni.utils.config import resolve_lora_config


def verify_scores(config: DictConfig, uids: list[str], partition: str) -> None:
    """Count real single-turn writes before V1 consumes or pads the group."""
    rollout = config.actor_rollout_ref.rollout
    expected = rollout.val_kwargs.n if partition == "val" else rollout.n
    counts = dict.fromkeys(uids, 0)
    for key, tag in tq.kv_list(partition)[partition].items():
        uid = key.rsplit("_", 2)[0]
        if uid in counts and tag.get("status") == "success":
            counts[uid] += 1
    print(f"PE {partition} scored trajectories per prompt: {counts}", flush=True)
    if not counts or any(count != expected for count in counts.values()):
        raise RuntimeError(f"Expected {expected} scored trajectories per prompt, got {counts}")


class SmokeAgentLoopManager(PromptEnhancerAgentLoopManager):
    """Observe the resident policy at each training and validation dispatch."""

    def bind_replicas(self, trainer) -> None:
        replicas = trainer.llm_server_manager.get_replicas()
        if not replicas or list(trainer.checkpoint_manager.replicas) != list(replicas):
            raise RuntimeError("Only AR replicas may participate in checkpoint synchronization")
        self.servers = [replica.server_handle for replica in replicas]
        self.previous = None
        self.observed = []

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
        validate = "validate" in prompts and prompts["validate"]
        partition = "val" if validate else "train"
        # Validation follows the update. The next training batch uses that same policy.
        step = prompts["global_steps"] if validate else prompts["global_steps"] - 1
        self._check_adapters(step)
        super().generate_sequences(prompts)
        verify_scores(self.config, list(prompts["uid"]), partition)
        self.observed.append((partition, step))


@ray.remote
class SmokeTaskRunner(PromptEnhancerTaskRunner.__ray_actor_class__):
    def run(self, config: DictConfig) -> None:
        lora = resolve_lora_config(config.actor_rollout_ref.model)
        if not lora.enabled or lora.merge:
            raise ValueError("The PE smoke run requires unmerged AR LoRA")
        if config.actor_rollout_ref.rollout.data_parallel_size != 1:
            raise ValueError("vLLM 0.33 collective_rpc does not report every DP result. Run smoke with AR DP=1.")
        super().run(config)
        expected = [("val", 0), ("train", 0), ("val", 1), ("train", 1), ("val", 2)]
        if self.agent_loop_manager.observed != expected:
            raise RuntimeError(f"Expected two updates with validation, got {self.agent_loop_manager.observed}")

    def init_agent_loop_manager(self) -> None:
        super().init_agent_loop_manager()
        self.agent_loop_manager.bind_replicas(self.trainer)
