Workers Interface
================================

Last updated: |today| (API docstrings are auto-generated).

VeRL-Omni workers wrap the Diffusers / FSDP training engine, the rollout
engine (vLLM-Omni), and the optional reference policy. The single-controller
trainer drives them through a unified RPC layer.

.. autosummary::
   :nosignatures:

   verl_omni.workers.engine_workers.TrainingWorker
   verl_omni.workers.engine_workers.ActorRolloutRefWorker
   verl_omni.workers.engine.fsdp.diffusers_impl.DiffusersFSDPEngine
   verl_omni.workers.engine.lora_adapter_mixin.LoRAAdapterMixin
   verl_omni.workers.engine.fsdp.diffusers_impl.PPODiffusersFSDPEngine
   verl_omni.workers.engine.fsdp.diffusers_impl.DPODiffusersFSDPEngine
   verl_omni.workers.engine.fsdp.diffusers_impl.NFTDiffusersFSDPEngine
   verl_omni.workers.engine.fsdp.diffusers_impl.CompositeFSDPEngine
   verl_omni.workers.engine.fsdp.diffusers_impl.CompositeARFSDPEngineWithLMHead
   verl_omni.workers.config.DiffusionModelConfig
   verl_omni.workers.config.DiffusionActorConfig
   verl_omni.workers.config.FSDPDiffusionActorConfig
   verl_omni.workers.config.DiffusionLossConfig
   verl_omni.workers.config.DiffusionRolloutConfig
   verl_omni.workers.config.DiffusionRolloutAlgoConfig
   verl_omni.workers.config.DiffusionPipelineConfig
   verl_omni.workers.config.DiffusionSamplingConfig

Engine Workers
~~~~~~~~~~~~~~~~~

.. autoclass:: verl_omni.workers.engine_workers.TrainingWorker
   :members: __init__, reset, set_loss_fn, to,
             train_mini_batch, train_batch, infer_batch,
             save_checkpoint, load_checkpoint, copy_adapter, ema_update_adapter

.. autoclass:: verl_omni.workers.engine_workers.ActorRolloutRefWorker
   :members: __init__, init_model,
             infer_actor_batch, infer_ref_batch,
             update_actor, update_weights, save_checkpoint, load_checkpoint,
             copy_adapter, ema_update_adapter

Diffusers FSDP Engine
~~~~~~~~~~~~~~~~~~~~~

:class:`~verl_omni.workers.engine.fsdp.diffusers_impl.DiffusersFSDPEngine`
is the abstract base that implements the :class:`verl.workers.engine.base.BaseEngine`
interface for diffusion transformer backbones (e.g. Qwen-Image), including
LoRA, mixed precision, and parameter / optimizer offloading.

.. autoclass:: verl_omni.workers.engine.fsdp.diffusers_impl.DiffusersFSDPEngine
   :members: __init__, initialize,
             train_mode, eval_mode,
             forward_step,
             optimizer_step, optimizer_zero_grad, lr_scheduler_step,
             get_data_parallel_rank, get_data_parallel_size, get_data_parallel_group,
             save_checkpoint, load_checkpoint, get_per_tensor_param,
             to, disable_adapter

Diffusers PPO FSDP Engine
~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`~verl_omni.workers.engine.fsdp.diffusers_impl.PPODiffusersFSDPEngine`
is the concrete engine registered for FlowGRPO-style training (FlowGRPO,
MixGRPO, GRPO-Guard). It subclasses
:class:`~verl_omni.workers.engine.fsdp.diffusers_impl.DiffusersFSDPEngine`
and adds PPO forward/backward and batch I/O helpers.

.. autoclass:: verl_omni.workers.engine.fsdp.diffusers_impl.PPODiffusersFSDPEngine
   :members: __init__, initialize,
             train_mode, eval_mode,
             forward_step, forward_backward_batch,
             prepare_model_inputs, prepare_model_outputs,
             optimizer_step, optimizer_zero_grad, lr_scheduler_step,
             get_data_parallel_rank, get_data_parallel_size, get_data_parallel_group,
             save_checkpoint, load_checkpoint, get_per_tensor_param,
             to, disable_adapter

Direct-Preference FSDP Engines
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`~verl_omni.workers.engine.fsdp.diffusers_impl.DPODiffusersFSDPEngine`
serves offline and online diffusion DPO. Like the engines above it dispatches
the adapter's ``prepare_model_inputs`` hook and the model's ``forward``; it
builds its pair inputs and outputs inside the subclass and dispatches none
of the four hooks listed below.
:class:`~verl_omni.workers.engine.fsdp.diffusers_impl.NFTDiffusersFSDPEngine`
serves forward-process direct-preference objectives (DiffusionNFT, DGPO, CRD,
AWM, DiffusionART) and dispatches the four adapter hooks
(``prepare_training_inputs``, ``prepare_model_outputs``,
``prepare_loss_inputs``, ``forward_reference``) from ``forward_step``.

.. autoclass:: verl_omni.workers.engine.fsdp.diffusers_impl.DPODiffusersFSDPEngine
   :members: initialize, forward_step,
             prepare_model_inputs, prepare_model_outputs, forward_backward_batch

.. autoclass:: verl_omni.workers.engine.fsdp.diffusers_impl.NFTDiffusersFSDPEngine
   :members: initialize, forward_step,
             prepare_model_inputs, prepare_model_outputs, forward_backward_batch

Composite FSDP Engines
~~~~~~~~~~~~~~~~~~~~~~

Composite (DualGRPO) training updates an autoregressive text encoder and a
diffusion DiT on one worker.
:class:`~verl_omni.workers.engine.fsdp.diffusers_impl.CompositeFSDPEngine`
delegates to the two backends and alternates their stages through
``next_stage``;
:class:`~verl_omni.workers.engine.fsdp.diffusers_impl.CompositeARFSDPEngineWithLMHead`
is the AR side, built on verl's ``FSDPEngineWithLMHead`` with pipeline setup
through ``DiffusionModelARBase``.

.. autoclass:: verl_omni.workers.engine.fsdp.diffusers_impl.CompositeFSDPEngine
   :members: initialize, next_stage,
             forward_backward_batch, train_batch, infer_batch,
             save_checkpoint, load_checkpoint

.. autoclass:: verl_omni.workers.engine.fsdp.diffusers_impl.CompositeARFSDPEngineWithLMHead

LoRA Adapter Mixin
~~~~~~~~~~~~~~~~~~

Reusable PEFT/LoRA helpers for named policy adapters (e.g. ``default`` and ``old``).
Used by :class:`~verl_omni.workers.engine.fsdp.diffusers_impl.DiffusersFSDPEngine`.

.. autoclass:: verl_omni.workers.engine.lora_adapter_mixin.LoRAAdapterMixin
   :members: copy_adapter, ema_update_adapter, use_adapter, disable_adapter

Loss Functions
~~~~~~~~~~~~~~~~~

.. automodule:: verl_omni.workers.utils.losses
   :members: diffusion_loss

Padding Utilities
~~~~~~~~~~~~~~~~~

.. automodule:: verl_omni.workers.utils.padding
   :members: embeds_padding_2_no_padding

Diffusion Training Helpers
~~~~~~~~~~~~~~~~~~~~~~~~~~

Convenience wrappers that dispatch to the registered subclass for the
current architecture. The Diffusers FSDP engine and the agent loop call
into these helpers rather than touching the registry directly.

.. automodule:: verl_omni.workers.utils.diffusion
   :members: build_scheduler, set_timesteps,
             prepare_model_inputs, forward_and_sample_previous_step

Worker Configs
~~~~~~~~~~~~~~~~~

The configs below are dataclass mirrors of the YAML / Hydra options consumed
by the engine workers. They are typically built from
:class:`omegaconf.DictConfig` via :func:`verl.utils.misc.config.omega_conf_to_dataclass`.

.. autoclass:: verl_omni.workers.config.DiffusionModelConfig
   :members:

.. autoclass:: verl_omni.workers.config.DiffusionActorConfig
   :members:

.. autoclass:: verl_omni.workers.config.FSDPDiffusionActorConfig
   :members:

.. autoclass:: verl_omni.workers.config.DiffusionLossConfig
   :members:

.. autoclass:: verl_omni.workers.config.DiffusionRolloutConfig
   :members:

.. autoclass:: verl_omni.workers.config.DiffusionRolloutAlgoConfig
   :members:

.. autoclass:: verl_omni.workers.config.DiffusionPipelineConfig
   :members:

.. autoclass:: verl_omni.workers.config.DiffusionSamplingConfig
   :members:
