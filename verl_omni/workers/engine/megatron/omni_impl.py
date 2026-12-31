# Copyright 2026 Bytedance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
"""Omni Megatron engine using pipeline-selected packed THD model forwards."""

from functools import partial

import torch
import verl.utils.tensor.torch_functional as verl_F
from verl.utils.dataset.dataset_utils import DatasetPadMode
from verl.utils.distributed.device import get_device_id
from verl.utils.tensor import tensordict_utils as tu
from verl.workers.engine.base import EngineRegistry
from verl.workers.engine.megatron.transformer_impl import MegatronEngineWithLMHead
from verl.workers.engine.megatron.utils.megatron_utils import unwrap_model
from verl.workers.utils.losses import ppo_loss

from verl_omni.pipelines.model_base import OmniModelBase
from verl_omni.workers.utils.losses import ppo_loss_with_proximal_anchor


@EngineRegistry.register(model_type="omni_model", backend="megatron")
class OmniMegatronEngine(MegatronEngineWithLMHead):
    """Use verl's LM flow with the registered pipeline's Megatron model call."""

    supports_cpu_optimizer_affinity = True

    def __init__(self, model_config, engine_config, optimizer_config, checkpoint_config):
        self.model_adapter_cls = OmniModelBase.get_class(model_config)
        model_config = self.model_adapter_cls.prepare_megatron_config(model_config, engine_config)
        self.model_forward = self.model_adapter_cls.bind_megatron_forward(model_config)
        super().__init__(model_config, engine_config, optimizer_config, checkpoint_config)

    @property
    def supports_training_model_output(self):
        """Use the inherited detached, row-ordered Megatron training outputs."""
        return not self.engine_config.dynamic_context_parallel

    def postprocess_micro_batch_func(self, output, data, forward_only, loss_function, local_cp_size=None):
        """Supply the proximal anchor to the existing loss for eligible training batches."""
        if tu.get_non_tensor_data(data, key="reuse_proximal_anchor", default=False):
            if forward_only or not isinstance(loss_function, partial) or loss_function.func is not ppo_loss:
                raise ValueError("Proximal anchor reuse requires the native PPO training loss.")
            loss_function = partial(ppo_loss_with_proximal_anchor, loss_function)
        return super().postprocess_micro_batch_func(output, data, forward_only, loss_function, local_cp_size)

    def forward_step(self, batch_iter, model, logits_processor_func, postprocess_micro_batch_func):
        """Use verl's non-fused LM flow, selecting Omni's direct packed THD model call."""
        batch = next(batch_iter).to(get_device_id())
        use_fused_kernels = tu.get_non_tensor_data(
            batch, key="use_fused_kernels", default=self.engine_config.use_fused_kernels
        )
        if use_fused_kernels:
            raise ValueError("Qwen3-Omni Megatron does not support fused kernels.")
        local_cp_size = tu.get_non_tensor_data(batch, key="local_cp_size", default=None)
        if local_cp_size is not None:
            raise ValueError("Qwen3-Omni Megatron does not support dynamic CP.")

        calculate_entropy = tu.get_non_tensor_data(batch, key="calculate_entropy", default=False)
        calculate_sum_pi_squared = tu.get_non_tensor_data(batch, key="calculate_sum_pi_squared", default=False)
        distillation_use_topk = tu.get_non_tensor_data(batch, key="distillation_use_topk", default=False)
        distillation_only = tu.get_non_tensor_data(batch, key="distillation_only", default=False)
        score_centering = tu.get_non_tensor_data(batch, key="score_centering", default=False)
        pad_mode = tu.get_non_tensor_data(batch, key="pad_mode", default=DatasetPadMode.NO_PADDING)
        if pad_mode != DatasetPadMode.NO_PADDING:
            raise NotImplementedError(f"Pad mode {pad_mode} is not supported for megatron engine")
        pad_to_length_bucket = self.engine_config.pad_to_length_bucket if self.engine_config.pad_to_length else None

        model_inputs = self.prepare_model_inputs(batch)
        input_ids = model_inputs["input_ids"]
        attention_mask = model_inputs["attention_mask"]
        loss_mask = model_inputs["loss_mask"]
        cp_layout = self._get_context_parallel_layout(unwrap_model(model))

        temperature = batch["temperature"]
        if not isinstance(temperature, torch.Tensor):
            temperature = torch.tensor([temperature] * input_ids.shape[0], device=input_ids.device)
        temperature = temperature.to(torch.float32)
        assert temperature.shape[0] == input_ids.shape[0]
        temperature = verl_F.expand_as_nested(temperature, input_ids)

        logits_processor = partial(
            self._lm_head_logits_processor,
            calculate_sum_pi_squared=calculate_sum_pi_squared,
            calculate_entropy=calculate_entropy,
            distillation_use_topk=distillation_use_topk,
            distillation_only=distillation_only,
            score_centering=score_centering,
            logits_processor_func=logits_processor_func,
            batch=batch,
            data_format="thd",
            pad_to_length_bucket=pad_to_length_bucket,
            cp_layout=cp_layout,
            local_cp_size=local_cp_size,
        )
        response_attention_mask = None
        if attention_mask is not None and not loss_mask.is_nested:
            response_attention_mask = attention_mask[:, -loss_mask.shape[-1] :]
        output = self.model_forward(
            model,
            input_ids,
            model_inputs["multi_modal_inputs"],
            logits_processor=logits_processor,
            logits_processor_args={
                "label": input_ids.clone(),
                "temperature": temperature,
                "loss_mask": loss_mask,
                "response_attention_mask": response_attention_mask,
            },
            pad_token_id=self.model_config.tokenizer.pad_token_id,
            local_cp_size=local_cp_size,
            pad_to_length_bucket=pad_to_length_bucket,
            cp_layout=cp_layout,
        )
        return output, partial(postprocess_micro_batch_func, data=batch, local_cp_size=local_cp_size)
