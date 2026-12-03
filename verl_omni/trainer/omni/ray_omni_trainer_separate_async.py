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
"""Omni separate-async trainer: a thin ``PPOTrainerSeparateAsync`` subclass (RFC #320)."""

import logging
from copy import deepcopy

import numpy as np
import ray
import transfer_queue as tq
from verl.protocol import DataProto
from verl.trainer.distillation import is_distillation_enabled
from verl.trainer.ppo.core_algos import agg_loss
from verl.trainer.ppo.rollout_corr_helper import compute_rollout_corr_metrics_from_logprobs
from verl.trainer.ppo.utils import Role
from verl.trainer.ppo.v1.trainer_base import register_trainer
from verl.trainer.ppo.v1.trainer_separate_async import HybridEngineMode, PPOTrainerSeparateAsync
from verl.trainer.ppo.v1.utils import compute_advantage_for_multi_trajectories
from verl.utils.config import omega_conf_to_dataclass
from verl.utils.debug.metrics import calculate_debug_metrics
from verl.utils.metric import reduce_metrics
from verl.utils.py_functional import rename_dict
from verl.workers.rollout.llm_server import LLMServerManager
from verl.workers.rollout.utils import update_prometheus_config
from verl.workers.utils.padding import response_from_nested, response_to_nested

from verl_omni.pipelines.model_base import OmniModelBase
from verl_omni.trainer.omni.trainer_base import OmniPPOTrainer
from verl_omni.utils.config import resolve_lora_config
from verl_omni.workers.checkpoint_engine import OmniCheckpointEngineManager
from verl_omni.workers.config import OmniModelConfig
from verl_omni.workers.omni_engine_workers import OmniDetachActorWorker

logger = logging.getLogger(__name__)


@register_trainer("omni_separate_async")
class OmniPPOTrainerSeparateAsync(OmniPPOTrainer, PPOTrainerSeparateAsync):
    """``PPOTrainerSeparateAsync`` with omni tokenizer/processor wiring and LoRA-aware weight sync."""

    def __init__(self, config):
        super().__init__(config)
        # PPOTrainer reads v1.{trainer_mode}.parameter_sync_step (absent -> 1), but the
        # parent syncs on v1.separate_async; use the validated key. ReplayBuffer
        # staleness is gated by max_off_policy_threshold alone — do not write this knob.
        self.parameter_sync_step = config.trainer.v1.separate_async.get("parameter_sync_step", 1)

    def _can_reuse_proximal_anchor(self, batch):
        if self.config.trainer.get("reuse_proximal_anchor", False) is not True:
            return False

        ar = self.config.actor_rollout_ref
        actor, model, rollout = ar.actor, ar.model, ar.rollout
        algorithm = self.config.algorithm
        correction = algorithm.get("rollout_correction") or {}
        policy_correction = actor.policy_loss.get("rollout_correction") or {}
        if (
            actor.strategy != "megatron"
            or model.get("model_type") != "omni_model"
            or model.get("model_stage") != "thinker"
            or actor.get("trainer_type", "policy_gradient") != "policy_gradient"
            or actor.policy_loss.loss_mode not in {"vanilla", "gspo"}
            or algorithm.adv_estimator != "grpo"
            or algorithm.use_kl_in_reward
            or correction.get("bypass_mode")
            or correction.get("rollout_is") is not None
            or correction.get("rollout_rs") is not None
            or correction.get("score_centering", False)
            or policy_correction.get("score_centering", False)
            or self.use_critic
            or self.use_reference_policy
            or self.use_teacher_policy
            or is_distillation_enabled(self.config.get("distillation"))
            or resolve_lora_config(model).enabled
            or self._enable_hybrid_replicas
            or self.parameter_sync_step != 1
            or self.local_trigger_step != 0
            or self.global_steps < self.config.trainer.critic_warmup
            or actor.ppo_epochs != 1
            or actor.shuffle
            or not len(batch)
            or len(batch) != actor.ppo_mini_batch_size * rollout.n
        ):
            return False

        adapter = OmniModelBase.peek_class(self._model_architecture, model.model_stage)
        if adapter is None or not adapter.supports_proximal_anchor_reuse:
            return False

        engine = actor.megatron
        transformer = engine.override_transformer_config
        # The unfused Megatron router changes top-k ordering when autograd is disabled.
        return (
            transformer.get("moe_router_fusion") is True
            and transformer.get("moe_router_load_balancing_type") == "none"
            and transformer.get("moe_token_dispatcher_type") == "alltoall"
            and transformer.get("moe_router_enable_expert_bias", False) is False
            and transformer.get("moe_num_hash_layers", 0) == 0
            and transformer.get("moe_virtual_expert_load_balance", False) is False
            and transformer.get("fp8") is None
            and transformer.get("fp4") is None
            and not engine.get("qat", {}).get("enable", False)
            and engine.dtype == "bfloat16"
            and engine.context_parallel_size == 1
            and not engine.dynamic_context_parallel
            and engine.pipeline_model_parallel_size == 1
            and engine.virtual_pipeline_model_parallel_size in (None, 1)
            and engine.router_replay.mode == "disabled"
            and transformer.get("attention_dropout") == 0.0
            and transformer.get("hidden_dropout") == 0.0
            and transformer.get("moe_input_jitter_eps") in (None, 0.0)
            and transformer.get("moe_expert_capacity_factor") is None
            and transformer.get("freeze_vision_model") is True
            and transformer.get("freeze_audio_model") is True
            and not actor.use_dynamic_bsz
            and not rollout.log_prob_use_dynamic_bsz
            and actor.ppo_micro_batch_size_per_gpu == rollout.log_prob_micro_batch_size_per_gpu
        )

    def _compute_old_log_prob(self, batch, metrics):
        if self.config.trainer.get("reuse_proximal_anchor", False):
            reuse = self._can_reuse_proximal_anchor(batch)
            metrics["actor/proximal_anchor_reused"] = float(reuse)
            if reuse:
                batch.extra_info["reuse_proximal_anchor"] = True
                return batch
        return super()._compute_old_log_prob(batch, metrics)

    def _compute_advantage(self, batch, metrics):
        if not batch.extra_info.get("reuse_proximal_anchor", False):
            return super()._compute_advantage(batch, metrics)

        # GRPO with reward KL and rollout corrections disabled needs no anchor for advantages.
        fields = tq.kv_batch_get(
            keys=batch.keys, partition_id=batch.partition_id, select_fields=["uid", "response_mask", "rm_scores"]
        )
        response_mask = fields["response_mask"]
        algorithm = self.config.algorithm
        rollout = self.config.actor_rollout_ref.rollout
        if (
            algorithm.get("rollout_correction") is not None
            and rollout.calculate_log_probs
            and not response_mask.values().any()
        ):
            raise ValueError("response_mask must contain at least one valid token (1).")
        data = DataProto(batch=fields.to_padded_tensor())
        data.batch["token_level_scores"] = data.batch["rm_scores"]
        data.batch["token_level_rewards"] = data.batch["rm_scores"]
        data.non_tensor_batch["uid"] = np.array(data.batch.pop("uid").tolist(), dtype=object)
        data = compute_advantage_for_multi_trajectories(
            data,
            batch_keys=batch.keys,
            adv_estimator=algorithm.adv_estimator,
            gamma=algorithm.gamma,
            lam=algorithm.lam,
            num_repeat=rollout.n,
            norm_adv_by_std_in_grpo=algorithm.get("norm_adv_by_std_in_grpo", True),
            config=algorithm,
        )
        output = fields.select()
        for field in ("advantages", "returns"):
            output[field] = response_to_nested(data.batch[field], response_mask)
        batch = tq.kv_batch_put(keys=batch.keys, partition_id=batch.partition_id, fields=output)
        batch.extra_info["reuse_proximal_anchor"] = True
        return batch

    def _update_actor(self, batch, metrics):
        if not batch.extra_info.get("reuse_proximal_anchor", False):
            return super()._update_actor(batch, metrics)

        ar = self.config.actor_rollout_ref
        batch.extra_info.update(
            calculate_entropy=True,
            return_model_output=True,
            global_batch_size=len(batch),
            mini_batch_size=len(batch),
            epochs=1,
            seed=ar.actor.data_loader_seed,
            dataloader_kwargs={"shuffle": False},
            temperature=ar.rollout.temperature,
        )
        output = self.actor_rollout_wg.update_actor(batch)
        # TransferQueue collects one copy of the already DP-aggregated metrics per DP rank.
        actor_metrics = rename_dict(output.extra_info["metrics"][0], "actor/")
        actor_metrics["perf/mfu/actor"] = actor_metrics.pop("actor/mfu")
        metrics.update(reduce_metrics(actor_metrics))

        fields = ["response_mask", "log_probs", "entropy"]
        if ar.rollout.calculate_log_probs:
            fields.extend(["responses", "rollout_log_probs"])
        data = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id, select_fields=fields)
        mask = data["response_mask"]
        data["old_log_probs"] = response_from_nested(data.pop("log_probs"), mask)
        data["entropy"] = response_from_nested(data.pop("entropy"), mask)
        batch = tq.kv_batch_put(
            keys=batch.keys, partition_id=batch.partition_id, fields=data.select("old_log_probs", "entropy")
        )

        data = DataProto(batch=data.to_padded_tensor())
        metrics["actor/entropy"] = agg_loss(
            loss_mat=data.batch["entropy"],
            loss_mask=data.batch["response_mask"],
            loss_agg_mode=ar.actor.loss_agg_mode,
            loss_scale_factor=ar.actor.loss_scale_factor,
        ).item()
        if ar.rollout.calculate_log_probs:
            metrics.update(calculate_debug_metrics(data))
            if self.config.algorithm.get("rollout_correction") is not None:
                metrics.update(
                    compute_rollout_corr_metrics_from_logprobs(
                        log_prob=data.batch["old_log_probs"],
                        rollout_log_prob=data.batch["rollout_log_probs"],
                        response_mask=data.batch["response_mask"],
                    )
                )
        return batch

    def _init_tokenizer(self):
        # Skip super(): OmniModelConfig loads tokenizer/processor via the registered adapter.
        model_config: OmniModelConfig = omega_conf_to_dataclass(self.config.actor_rollout_ref.model, OmniModelConfig)
        self.tokenizer = model_config.tokenizer
        self.processor = model_config.processor
        self._model_architecture = model_config.architecture

    def _init_resource_pool_mgr(self):
        # The omni worker's LoRA-aware weight sync must win over upstream's (which
        # resends base weights under lora.merge=False); Detach adds CPU save/restore.
        super()._init_resource_pool_mgr()
        # Re-map whichever actor role the parent laid out: with hybrid replicas
        # disabled (the separate-async default) the mapping carries Role.Actor
        # (+ Role.RefPolicy), not Role.ActorRolloutRef.
        if Role.Actor in self.role_worker_mapping:
            self.role_worker_mapping[Role.Actor] = ray.remote(OmniDetachActorWorker)
            if Role.RefPolicy in self.role_worker_mapping:
                self.role_worker_mapping[Role.RefPolicy] = ray.remote(OmniDetachActorWorker)
        elif Role.ActorRolloutRef in self.role_worker_mapping:
            self.role_worker_mapping[Role.ActorRolloutRef] = ray.remote(OmniDetachActorWorker)
        elif Role.ActorRollout in self.role_worker_mapping:
            self.role_worker_mapping[Role.ActorRollout] = ray.remote(OmniDetachActorWorker)

    def _setup(self):
        # Faithful copy of verl's PPOTrainerSeparateAsync._setup; super() lands on
        # OmniPPOTrainer._setup (rendezvous port ranges) instead of PPOTrainer._setup.
        super()._setup()

        # initialize standalone rollout
        # TODO: make initialization parallel with super().init()
        hybrid_num_replicas = len(self.llm_server_manager.rollout_replicas)
        # Standalone replicas have dedicated GPUs; keep their memory budget
        # separate from the hybrid replicas that share GPUs with training.
        standalone_config = deepcopy(self.config)
        standalone_rollout_config = standalone_config.actor_rollout_ref.rollout
        standalone_memory = standalone_rollout_config.get("standalone_gpu_memory_utilization")
        if standalone_memory is not None:
            standalone_rollout_config.gpu_memory_utilization = standalone_memory
        self.standalone_server_manager: LLMServerManager = LLMServerManager.create(
            config=standalone_config, start_rank=hybrid_num_replicas
        )
        rollout_config = self.config.actor_rollout_ref.rollout
        if rollout_config.prometheus.enable:
            server_addresses = (
                self.llm_server_manager.server_addresses + self.standalone_server_manager.server_addresses
            )
            update_prometheus_config(rollout_config.prometheus, server_addresses, rollout_config.name)

        # create checkpoint engine manager for trainer and standalone rollout
        checkpoint_engine_config = omega_conf_to_dataclass(self.config.actor_rollout_ref.rollout.checkpoint_engine)
        # DIFF vs upstream: LoRA-aware manager pushes peft_config so replicas add_lora.
        self.standalone_checkpoint_manager = OmniCheckpointEngineManager(
            config=checkpoint_engine_config,
            actor_wg=self.actor_rollout_wg,
            replicas=self.standalone_server_manager.get_replicas(),
        )

        # hybrid engine is in rollout mode after initialization
        if self._enable_hybrid_replicas:
            self.current_mode = HybridEngineMode.ROLLOUT
            self.add_replicas_to_balancer()
        else:
            # No colocated replicas exist on the training GPUs (the default;
            # they are only created when hybrid_rollout.enable_switch=True):
            # rollout is served exclusively by the standalone pool, so never enter
            # ROLLOUT mode; the mode-switch hooks and balancer updates become no-ops.
            self.current_mode = HybridEngineMode.TRAINER
            logger.info(
                "[V1SepAsync] no hybrid replicas on the training GPUs "
                "(trainer.v1.separate_async.hybrid_rollout.enable_switch=False): "
                f"rollout served by {len(self.standalone_server_manager.get_replicas())} standalone replicas only"
            )
