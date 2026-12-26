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
import copy
import json
import logging
import math
import os
import tempfile
from argparse import Namespace
from typing import Any, Optional

import yaml
from verl.utils.device import get_visible_devices_keyword
from verl.utils.tokenizer import normalize_token_ids
from verl.workers.config import RolloutConfig
from verl.workers.rollout.replica import TokenOutput
from verl.workers.rollout.vllm_rollout.utils import extract_prompt_logprobs, get_vllm_max_lora_rank
from verl.workers.rollout.vllm_rollout.vllm_async_server import vLLMHttpServer
from vllm import SamplingParams
from vllm_omni.config.stage_config import StageExecutionType
from vllm_omni.lora.request import LoRARequest

from verl_omni.pipelines.model_base import OmniRolloutPipelineBase
from verl_omni.pipelines.rollout_request import OmniRolloutRequest
from verl_omni.utils.config import reject_engine_side_expert_parallel, validate_expert_parallel_degree
from verl_omni.workers.config import OmniModelConfig
from verl_omni.workers.rollout.vllm_rollout.process_hidden_states import (
    RETURN_FLAG_KEY,
    extract_hidden_states,
)
from verl_omni.workers.rollout.vllm_rollout.vllm_omni_strategy_base import OmniStrategyBase

logger = logging.getLogger(__file__)
logger.setLevel(logging.INFO)

_SCORED_PROMPT_IDS_KEY = "_verl_omni_scored_prompt_ids"  # popped before the engine call


def lora_engine_extras(model_config: OmniModelConfig) -> dict[str, Any]:
    """Per-stage vLLM LoRA engine args for the policy stage of an AR pipeline.

    Mirrors verl's rollout LoRA predicate (``vllm_async_server.py``): rank from
    ``lora["rank"]`` with the ``lora_rank`` fallback; ``lora.merge`` configs
    keep the rollout engine LoRA-free. Returns ``{}`` without trainable LoRA.
    """
    lora_rank = model_config.lora.get("rank", 0)
    if lora_rank <= 0:
        lora_rank = model_config.lora_rank
    if model_config.lora.get("merge", False):
        lora_rank = 0
    if lora_rank <= 0:
        return {}
    extras: dict[str, Any] = {
        "enable_lora": True,
        "max_loras": 1,
        "max_lora_rank": get_vllm_max_lora_rank(lora_rank),
    }
    if model_config.lora.get("fully_sharded_loras", False):
        extras["fully_sharded_loras"] = True
    return extras


def _drop_none_mapping_values(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _drop_none_mapping_values(item) for key, item in value.items() if item is not None}
    if isinstance(value, list):
        return [_drop_none_mapping_values(item) for item in value]
    return value


class ARStrategy(OmniStrategyBase):
    """Concrete AR/thinker strategy.

    Token-centric I/O: converts configs to ``RolloutConfig``/``OmniModelConfig``,
    writes the deploy config, prepares token-id prompts, and produces
    ``TokenOutput`` from :meth:`process_output`.
    """

    rollout_config_cls = RolloutConfig
    model_config_cls = OmniModelConfig

    def __init__(self, server: Any) -> None:
        super().__init__(server)
        self._rollout_adapter: type[OmniRolloutPipelineBase] | None = None
        self._rollout_output_modalities: list[str] | None = None
        self._weight_sync_stage_ids: list[int] | None = None
        self._rollout_fields_by_request_id: dict[str, dict[str, Any]] = {}
        self._policy_stage_index = 0
        self._policy_sampling_constraints: dict[str, Any] = {}
        self._expert_parallel_stage_ids: frozenset[int] = frozenset()
        # Default for strategies whose engine kwargs are never preprocessed
        # (e.g. tests constructing the strategy directly).
        self._num_stages = 1

    def validate_configs(self) -> None:
        config = self.server.config
        if config.max_model_len is None:
            config.max_model_len = config.prompt_length + config.response_length
        # The launcher compares this field, so an unset value must become 1.
        if config.expert_parallel_size is None:
            config.expert_parallel_size = 1
        reject_engine_side_expert_parallel(self._omni_engine_kwargs())
        pipeline_name, pipeline_mode = self._pipeline_selection()
        self._validate_routing_replay()
        self._expert_parallel_stage_ids = self._resolve_expert_parallel_stage_ids(pipeline_name, pipeline_mode)

    def _omni_engine_kwargs(self) -> Any:
        """Return the configured ``engine_kwargs.vllm_omni`` mapping."""
        return (self.server.config.engine_kwargs or {}).get("vllm_omni", {}) or {}

    def _routing_replay_enabled(self) -> bool:
        """Whether R3 rollout routing replay is requested."""
        return bool(getattr(self.server.config, "enable_rollout_routing_replay", False))

    def _validate_routing_replay(self) -> None:
        """Reject configuration that cannot produce replayable rollout routes.

        vLLM keys routed-expert rows by prefix-cache block hash, so R3 requires
        prefix caching and PP=1.
        """
        if not self._routing_replay_enabled():
            return
        config = self.server.config
        enable_prefix_caching = self._omni_engine_kwargs().get("enable_prefix_caching")
        if enable_prefix_caching is None:
            enable_prefix_caching = getattr(config, "enable_prefix_caching", True)
        if not enable_prefix_caching:
            raise ValueError(
                "actor_rollout_ref.rollout.enable_rollout_routing_replay requires "
                "effective enable_prefix_caching=True: vLLM binds routed-expert rows to prefix-cache block hashes. "
                "Check both actor_rollout_ref.rollout.enable_prefix_caching and "
                "actor_rollout_ref.rollout.engine_kwargs.vllm_omni.enable_prefix_caching."
            )
        if int(getattr(config, "pipeline_model_parallel_size", 1) or 1) != 1:
            raise ValueError(
                "actor_rollout_ref.rollout.enable_rollout_routing_replay requires "
                "pipeline_model_parallel_size=1: vLLM rejects routed-experts capture with PP > 1."
            )

    def _pipeline_selection(self) -> tuple[Any, str]:
        """Return the configured ``(pipeline_name, pipeline_mode)``."""
        omni_kwargs = self._omni_engine_kwargs()
        return omni_kwargs.get("pipeline_name"), omni_kwargs.get("pipeline_mode", "thinker_only")

    def _resolve_expert_parallel_stage_ids(self, pipeline_name: Any, pipeline_mode: str) -> frozenset[int]:
        """Return the stages to run with expert parallelism, or refuse EP>1.

        vLLM-Omni takes EP as a per-stage boolean over the ranks a stage already
        spans, so it is honored only when the selected pipeline opts its policy
        stage in.

        Args:
            pipeline_name: The configured ``engine_kwargs.vllm_omni.pipeline_name``.
            pipeline_mode: The configured ``engine_kwargs.vllm_omni.pipeline_mode``.

        Returns:
            frozenset[int]: Stage IDs that may receive ``enable_expert_parallel``.

        Raises:
            ValueError: If the size is invalid or the pipeline does not opt in.
        """
        config = self.server.config
        ep_size = validate_expert_parallel_degree(
            config.expert_parallel_size,
            int(config.tensor_model_parallel_size),
            int(config.data_parallel_size),
        )
        if ep_size == 1:
            return frozenset()

        adapter_cls = OmniRolloutPipelineBase.get_class(pipeline_name)
        hook = getattr(adapter_cls, "expert_parallel_stage_ids", None)
        if hook is not None:
            supported = hook(pipeline_mode)
            policy_stage_id = adapter_cls.policy_stage_id(pipeline_mode=pipeline_mode)
            if policy_stage_id in supported:
                return frozenset({policy_stage_id})

        supported_pipelines = ", ".join(sorted(OmniRolloutPipelineBase.expert_parallel_pipelines())) or "none"
        raise ValueError(
            f"actor_rollout_ref.rollout.expert_parallel_size={ep_size} is not supported by the selected "
            f"rollout pipeline (pipeline_name={pipeline_name!r}, pipeline_mode={pipeline_mode!r}). "
            "vLLM-Omni enables expert parallelism per stage through the generated deploy config, so a "
            "pipeline has to opt its policy stage in. Set "
            "actor_rollout_ref.rollout.engine_kwargs.vllm_omni.pipeline_name to an expert-parallel "
            f"pipeline ({supported_pipelines}), or leave expert_parallel_size=1."
        )

    def apply_quantization(self) -> dict[str, Any]:
        return vLLMHttpServer._apply_quantization(self.server)

    def override_generation_config(self) -> dict[str, Any]:
        return vLLMHttpServer._get_override_generation_config(self.server)

    def worker_extension_cls(self, device_type: str) -> str:
        return "verl_omni.workers.rollout.vllm_rollout.utils.vLLMOmniColocateWorkerExtension"

    def preprocess_engine_kwargs(self, engine_kwargs: dict[str, Any]) -> None:
        super().preprocess_engine_kwargs(engine_kwargs)

        engine_kwargs.pop("custom_pipeline", None)
        # TODO (mike): drop this later. It should be inferred from the model config.
        pipeline_name = engine_kwargs.pop("pipeline_name", None)
        pipeline_mode = engine_kwargs.pop("pipeline_mode", "thinker_only")

        adapter_cls = OmniRolloutPipelineBase.get_class(pipeline_name)
        if adapter_cls is None and self.server.model_config.true_on_policy:
            raise ValueError(
                "actor_rollout_ref.model.true_on_policy=true requires a registered rollout pipeline, got "
                f"actor_rollout_ref.rollout.engine_kwargs.vllm_omni.pipeline_name={pipeline_name!r}."
            )
        if adapter_cls is not None:
            async_chunk = engine_kwargs.get("async_chunk", engine_kwargs.get("async-chunk", True))
            if not isinstance(async_chunk, bool):
                raise TypeError(f"async_chunk must be a boolean, got {type(async_chunk).__name__}.")
            if async_chunk and not adapter_cls.supports_async_chunk:
                raise ValueError(
                    f"{adapter_cls.__name__} requires async_chunk=false because chunked stage outputs "
                    "cannot be replayed by its actor adapter."
                )
            self._rollout_adapter = adapter_cls
            self._write_deploy_config(engine_kwargs, pipeline_name, adapter_cls, pipeline_mode)
            self.server._rollout_flags = adapter_cls.rollout_flags(pipeline_mode=pipeline_mode)
            adapter_overrides = adapter_cls.get_engine_hf_overrides(pipeline_mode=pipeline_mode)
            if adapter_overrides:
                hf_overrides = engine_kwargs.get("hf_overrides", {})
                if isinstance(hf_overrides, str):
                    hf_overrides = json.loads(hf_overrides)
                hf_overrides.update(adapter_overrides)
                engine_kwargs["hf_overrides"] = hf_overrides

        if self._routing_replay_enabled() and self._rollout_adapter is None:
            raise NotImplementedError(
                "actor_rollout_ref.rollout.enable_rollout_routing_replay requires a registered "
                "vLLM-Omni rollout pipeline (engine_kwargs.vllm_omni.pipeline_name): the generated "
                "per-stage deploy config is what selects Model Runner V2 for routed-experts capture."
            )

        stage_init_timeout = engine_kwargs.get("stage_init_timeout") or engine_kwargs.get("stage-init-timeout")
        init_timeout = engine_kwargs.get("init_timeout") or engine_kwargs.get("init-timeout")
        if stage_init_timeout is not None and init_timeout is None:
            engine_kwargs["init_timeout"] = max(int(stage_init_timeout), 600)

        for underscore_key in (
            "stage_configs_path",
            "deploy_config",
            "stage_overrides",
            "async_chunk",
            "stage_init_timeout",
            "init_timeout",
        ):
            if underscore_key in engine_kwargs:
                engine_kwargs[underscore_key.replace("_", "-")] = engine_kwargs.pop(underscore_key)

    def _write_deploy_config(
        self,
        engine_kwargs: dict[str, Any],
        pipeline_name: str,
        adapter_cls: Any,
        pipeline_mode: str,
    ) -> None:
        """Write a deploy config YAML from the adapter's stage topology."""
        expert_parallel_stage_ids = self._expert_parallel_stage_ids
        adapter_cls.ensure_pipeline_registered(pipeline_mode)
        stages = adapter_cls.build_stage_configs(pipeline_mode=pipeline_mode)
        stage_ids = [stage.stage_id for stage in stages]
        policy_stage_id = adapter_cls.policy_stage_id(pipeline_mode=pipeline_mode)
        if policy_stage_id not in stage_ids:
            raise ValueError(
                f"{adapter_cls.__name__}.policy_stage_id() returned unknown stage {policy_stage_id}; "
                f"available stages are {stage_ids}."
            )
        self._policy_stage_index = stage_ids.index(policy_stage_id)
        self._num_stages = len(stages)
        self._policy_sampling_constraints = dict(stages[self._policy_stage_index].sampling_constraints)

        routing_replay = self._routing_replay_enabled()
        if routing_replay:
            # R3 routes are captured by the policy stage's engine and must line
            # up with the policy token sequence the trainer replays.
            if len(stages) != 1:
                raise NotImplementedError(
                    "actor_rollout_ref.rollout.enable_rollout_routing_replay currently supports "
                    f"single-stage AR pipelines only; pipeline_mode={pipeline_mode!r} has "
                    f"{len(stages)} stages."
                )
            policy_stage = stages[self._policy_stage_index]
            if not policy_stage.final_output or policy_stage.execution_type != StageExecutionType.LLM_AR:
                raise NotImplementedError(
                    "actor_rollout_ref.rollout.enable_rollout_routing_replay requires the policy stage "
                    "to be the pipeline's final autoregressive output stage; "
                    f"pipeline_mode={pipeline_mode!r} sets final_output={policy_stage.final_output} and "
                    f"execution_type={policy_stage.execution_type}."
                )

        weight_sync_stage_ids = adapter_cls.weight_sync_stage_ids(pipeline_mode=pipeline_mode)
        if weight_sync_stage_ids is not None:
            unknown_stage_ids = sorted(set(weight_sync_stage_ids) - set(stage_ids))
            if unknown_stage_ids:
                raise ValueError(
                    f"{adapter_cls.__name__}.weight_sync_stage_ids() returned unknown stages {unknown_stage_ids}; "
                    f"available stages are {stage_ids}."
                )
        self._weight_sync_stage_ids = weight_sync_stage_ids

        pipeline_id = adapter_cls.get_pipeline_id(pipeline_mode)
        final_output_types = [stage.final_output_type for stage in stages if stage.final_output]
        adapter_combiner = getattr(adapter_cls.combine_engine_outputs, "__func__", adapter_cls.combine_engine_outputs)
        default_combiner = getattr(
            OmniRolloutPipelineBase.combine_engine_outputs,
            "__func__",
            OmniRolloutPipelineBase.combine_engine_outputs,
        )
        self._rollout_output_modalities = (
            list(dict.fromkeys(final_output_types))
            if len(final_output_types) > 1 and adapter_combiner is not default_combiner
            else None
        )
        stage_extras = {
            stage.stage_id: dict(
                adapter_cls.get_stage_engine_extras(
                    stage.stage_id, pipeline_mode=pipeline_mode, model_config=self.server.model_config
                )
            )
            for stage in stages
        }
        # vLLM LoRA is per LLM stage: the policy stage owns the rollout's LoRA
        # engine args, and adapter-delta syncs follow it (collective_rpc routing).
        lora_extras = lora_engine_extras(self.server.model_config)
        stage_extras[policy_stage_id].update(lora_extras)
        self.lora_stage_ids = [policy_stage_id] if lora_extras else None
        capacity_fields = ("max_model_len", "max_num_batched_tokens")
        if any(field in extras for extras in stage_extras.values() for field in capacity_fields):
            for extras in stage_extras.values():
                for field in capacity_fields:
                    extras.setdefault(field, getattr(self.server.config, field))
            for field in capacity_fields:
                engine_kwargs[field] = None

        device_control_env = get_visible_devices_keyword()
        visible_devices = os.environ.get(device_control_env, "")
        tp_size = self.server.config.tensor_model_parallel_size

        deploy_dict: dict[str, object] = {"pipeline": pipeline_id}
        # Default to serial execution: the orchestrator's async-chunk prewarm
        # submits unconditioned placeholder requests that crash downstream
        # stages whose preprocess needs bridge tensors (e.g. MiniCPM-o's talker).
        async_chunk = engine_kwargs.get("async_chunk", engine_kwargs.get("async-chunk"))
        deploy_dict["async_chunk"] = bool(async_chunk) if async_chunk is not None else False

        if visible_devices:
            device_count = len([device for device in visible_devices.split(",") if device.strip()])
            devices = ",".join(str(device_id) for device_id in range(device_count))
            text_encoder_tp_size = getattr(self.server.config, "text_encoder_tp_size", 1)
            deploy_dict["stages"] = [
                {
                    "stage_id": stage.stage_id,
                    "devices": devices,
                    "tensor_parallel_size": tp_size,
                    # Only diffusion stages own text_encoder_tp_size.
                    **(
                        {"text_encoder_tp_size": text_encoder_tp_size}
                        if getattr(stage, "execution_type", None) == StageExecutionType.DIFFUSION
                        else {}
                    ),
                    # vLLM-Omni takes expert parallelism as a per-stage flag over
                    # the ranks the stage already spans; the size itself is not a
                    # world dimension, so only opted-in stages get the flag.
                    **({"enable_expert_parallel": True} if stage.stage_id in expert_parallel_stage_ids else {}),
                    # Routed-experts capture (R3) lives on the vLLM Model Runner V2
                    # aux-output connector; routing replay is single-stage, so the
                    # only stage is the policy stage.
                    **({"model_runner": "v2"} if routing_replay else {}),
                    "engine_extras": stage_extras[stage.stage_id],
                }
                for stage in stages
            ]
        else:
            raise RuntimeError(
                f"Environment variable `{device_control_env}` is not set, cannot generate deploy config."
            )

        yaml_str = yaml.dump(deploy_dict).strip()
        logger.info("Generated deploy config:\n%s", yaml_str)
        self.server._temp_deploy_ctx = tempfile.TemporaryDirectory(prefix="verl_omni_deploy_")
        deploy_path = os.path.join(self.server._temp_deploy_ctx.name, f"{pipeline_name}.yaml")
        try:
            with open(deploy_path, "w") as file:
                file.write(yaml_str)
        except OSError as error:
            self.server._temp_deploy_ctx.cleanup()
            self.server._temp_deploy_ctx = None
            raise RuntimeError(f"Failed to write deploy config to {deploy_path}: {error}") from error
        engine_kwargs["deploy_config"] = deploy_path

    def prepare_engine_args(self, engine_args: dict[str, Any], args: Namespace) -> None:
        """Apply mode-specific engine arguments before the engine is created.

        ``enable_expert_parallel`` is dropped: the generated deploy config owns
        expert parallelism, and the global would reach non-MoE stages that
        cannot shard experts. The global LoRA flags are dropped only once that
        config re-routed them to the policy stage; without one the globals are
        the only carrier, and upstream accepts them on single-stage pipelines.
        """
        engine_args.pop("enable_expert_parallel", None)
        if self.lora_stage_ids is not None:
            # vLLM LoRA is per LLM stage; upstream rejects these as global
            # engine args on multi-stage pipelines.
            for lora_key in ("enable_lora", "max_loras", "max_lora_rank", "fully_sharded_loras"):
                engine_args.pop(lora_key, None)
        if self._rollout_output_modalities is not None:
            # The generated per-stage deploy config owns model_stage for
            # multi-output pipelines.
            engine_args["model_stage"] = None
        for timeout_key in ("stage_init_timeout", "init_timeout"):
            timeout_value = getattr(args, timeout_key, None)
            if timeout_value is not None:
                engine_args[timeout_key] = int(timeout_value)
        engine_args["logprobs_mode"] = getattr(self.server.config, "logprobs_mode", "processed_logprobs")
        omni_kwargs = getattr(self.server.config, "engine_kwargs", {}).get("vllm_omni", {})
        for key, value in omni_kwargs.items():
            if key in engine_args and value is not None:
                engine_args[key] = value

        if self._routing_replay_enabled():
            # Routed-experts capture is requested by the rollout config and must
            # survive the engine_kwargs overrides above.
            engine_args["enable_return_routed_experts"] = True

        if isinstance(engine_args.get("compilation_config"), dict):
            engine_args["compilation_config"] = _drop_none_mapping_values(engine_args["compilation_config"])

    def collective_rpc_stage_ids(self, method: Any) -> list[int] | None:
        if method in {"set_pending_lora_peft_config", "update_weights_from_ipc", "monkey_patch_model"}:
            return self._weight_sync_stage_ids
        return None

    def preprocess_input(
        self,
        request: OmniRolloutRequest,
        sampling_params: dict[str, Any],
        lora_request: Optional[LoRARequest],
    ) -> tuple[dict[str, Any], SamplingParams | list[Any]]:
        unsupported_fields = [
            name
            for name, value in (
                ("prompt_mask", request.prompt.mask),
                ("negative_prompt_ids", request.prompt.negative_token_ids),
                ("extra_prompt_ids", request.prompt.extra_token_ids),
                ("negative_extra_prompt_ids", request.prompt.negative_extra_token_ids),
            )
            if value is not None
        ]
        if unsupported_fields:
            raise ValueError(f"ARStrategy does not support request fields: {', '.join(unsupported_fields)}")

        prompt_ids = request.prompt.token_ids
        multi_modal_data = request.multi_modal_data()
        mm_processor_kwargs = request.prompt.mm_processor_kwargs
        if multi_modal_data:
            processor = getattr(self.server.model_config, "processor", None)
            if processor is not None and hasattr(processor, "dedup_pad_tokens"):
                prompt_ids = processor.dedup_pad_tokens(prompt_ids)

        prompt = None
        adapter_prepared_prompt = False
        if self._rollout_adapter is not None:
            prompt = self._rollout_adapter.prepare_engine_prompt(
                prompt_ids=prompt_ids,
                model_config=self.server.model_config,
                multi_modal_data=multi_modal_data,
                mm_processor_kwargs=mm_processor_kwargs,
            )
            adapter_prepared_prompt = prompt is not None
        if prompt is not None:
            if not isinstance(prompt, dict):
                raise TypeError(f"An omni rollout adapter must return a dict or None, got {type(prompt).__name__}.")
            if "prompt_token_ids" not in prompt:
                raise RuntimeError("An adapter-prepared omni prompt must contain prompt_token_ids.")
            effective_prompt_ids = prompt["prompt_token_ids"]
        else:
            effective_prompt_ids = prompt_ids
        if self._routing_replay_enabled():
            prompt_ids_match = normalize_token_ids(effective_prompt_ids) == normalize_token_ids(prompt_ids)
            if not prompt_ids_match:
                raise NotImplementedError(
                    "R3 routing replay requires prepare_engine_prompt() to preserve prompt_token_ids exactly."
                )
        max_possible_tokens = self.server.config.max_model_len - len(effective_prompt_ids)
        if max_possible_tokens <= 0:
            raise ValueError(
                f"Prompt length ({len(effective_prompt_ids)}) meets or exceeds the model's maximum context length "
                f"({self.server.config.max_model_len}), leaving no space for generation."
            )

        if "max_tokens" in sampling_params:
            max_tokens = sampling_params.pop("max_tokens")
        elif "max_new_tokens" in sampling_params:
            max_tokens = sampling_params.pop("max_new_tokens")
        else:
            max_tokens = min(
                self.server.config.response_length,
                self.server.config.prompt_length + self.server.config.response_length - len(effective_prompt_ids),
            )
        max_tokens = max(0, min(max_tokens, max_possible_tokens))

        logprobs = sampling_params.pop("logprobs", None)
        if logprobs is True:
            sampling_params["logprobs"] = 0
        elif isinstance(logprobs, int) and not isinstance(logprobs, bool):
            sampling_params["logprobs"] = logprobs
        else:
            sampling_params["logprobs"] = None
        sampling_params.setdefault("repetition_penalty", getattr(self.server.config, "repetition_penalty", 1.0))
        if getattr(self.server.config, "full_determinism", False) and sampling_params.get("seed") is None:
            sampling_params["seed"] = getattr(self.server.config, "seed", 42)
        return_hidden = bool(sampling_params.pop("return_hidden_states", False))
        if self._routing_replay_enabled():
            routed_experts_prompt_start = sampling_params.get("routed_experts_prompt_start", 0)
            if routed_experts_prompt_start != 0:
                raise ValueError(
                    "R3 routing replay requires routed_experts_prompt_start=0 to capture routes for the full sequence, "
                    f"got {routed_experts_prompt_start!r}."
                )
            sampling_params["routed_experts_prompt_start"] = 0
        policy_params = SamplingParams(max_tokens=max_tokens, **sampling_params)
        if self._rollout_output_modalities is not None or self._num_stages > 1:
            # A multi-stage engine requires one sampling-params entry per stage,
            # even when only the last stage is final (e.g. the MiniCPM-o
            # thinker->talker bridge): the engine errors on a single object.
            default_stage_sampling_params = self.server.engine.default_sampling_params_list
            if len(default_stage_sampling_params) <= 1 or self._policy_stage_index >= len(
                default_stage_sampling_params
            ):
                raise RuntimeError("A multi-output omni rollout requires per-stage sampling parameters.")
            params = list(default_stage_sampling_params)
            params[self._policy_stage_index] = copy.copy(params[self._policy_stage_index])
            for field in {"max_tokens", *sampling_params} - self._policy_sampling_constraints.keys():
                setattr(params[self._policy_stage_index], field, getattr(policy_params, field))
        else:
            params = policy_params

        if prompt is None:
            prompt = {"prompt_token_ids": prompt_ids}
        additional_information = prompt.get("additional_information")
        if isinstance(additional_information, dict):
            additional_information.setdefault("max_new_tokens", [max_tokens])
        if multi_modal_data:
            prompt.setdefault("multi_modal_data", multi_modal_data)
        if mm_processor_kwargs and not adapter_prepared_prompt:
            prompt.setdefault("mm_processor_kwargs", mm_processor_kwargs)
        if policy_params.prompt_logprobs is not None:
            # A teacher scores the request's own ids; the engine re-expands media itself,
            # so run_generation checks that it scored exactly these.
            prompt[_SCORED_PROMPT_IDS_KEY] = list(request.prompt.token_ids)
        if return_hidden:
            policy_stage_params = params[self._policy_stage_index] if isinstance(params, list) else params
            extra_args = dict(policy_stage_params.extra_args or {})
            extra_args[RETURN_FLAG_KEY] = True
            policy_stage_params.extra_args = extra_args
        return prompt, params

    async def run_generation(
        self,
        prompt: Any,
        params: Any,
        request_id: str,
        lora_request: Optional[LoRARequest],
        priority: int,
    ) -> Any:
        scored_prompt_ids = prompt.pop(_SCORED_PROMPT_IDS_KEY, None)
        generate_kwargs = dict(
            prompt=prompt,
            sampling_params_list=params,
            request_id=request_id,
            lora_request=lora_request,
            priority=priority,
        )
        if self._rollout_output_modalities is not None:
            generate_kwargs["output_modalities"] = self._rollout_output_modalities
        generator = self.server.engine.generate(**generate_kwargs)
        if self._rollout_output_modalities is None:
            final_res = await self._collect_last_output(generator)
        else:
            outputs = []
            async for output in generator:
                outputs.append(output)
            if self._rollout_adapter is None:
                raise RuntimeError("Retaining multiple stage outputs requires a registered rollout adapter.")
            final_res, rollout_fields = self._rollout_adapter.combine_engine_outputs(outputs, prompt)
            self._rollout_fields_by_request_id[request_id] = rollout_fields
        if scored_prompt_ids is not None and final_res is not None:
            req_output = getattr(final_res, "request_output", None) or final_res
            if list(getattr(req_output, "prompt_token_ids", None) or []) != scored_prompt_ids:
                raise RuntimeError(
                    "The omni teacher scored a different token sequence than the request carried; "
                    "its prompt log probabilities would not align with the student's tokens."
                )
        return final_res

    @staticmethod
    def _extract_routed_experts(req_output: Any) -> Any:
        """Return the terminal ``routed_experts`` array, if the engine sent one."""
        outputs = getattr(req_output, "outputs", None)
        if not outputs:
            return None
        return getattr(outputs[0], "routed_experts", None)

    def process_output(
        self,
        final_res: Any,
        params: SamplingParams | list[Any],
        sampling_params: dict[str, Any],
    ) -> TokenOutput:
        if final_res is None:
            raise RuntimeError("AR mode: vLLM-Omni engine yielded no output for the prompt.")

        rollout_fields = {}
        if self._rollout_output_modalities is not None:
            request_id = final_res.request_id
            try:
                rollout_fields = self._rollout_fields_by_request_id.pop(request_id)
            except KeyError:
                raise RuntimeError(f"Missing retained rollout fields for request {request_id!r}.") from None

        req_output = getattr(final_res, "request_output", None) or final_res
        if not req_output.outputs:
            raise RuntimeError("AR mode expects outputs with token IDs, but got None or empty.")

        extra_fields = {"global_steps": self.server.global_steps}
        extra_fields.update(rollout_fields)

        # Teacher hidden states ride CompletionOutput.multimodal_output when the
        # request opted in via sampling_params["return_hidden_states"].
        hidden = extract_hidden_states(req_output)
        if hidden is not None:
            extra_fields["teacher_hidden_states"] = hidden
        completion = req_output.outputs[0]
        token_ids = completion.token_ids
        log_probs = None
        policy_params = params[self._policy_stage_index] if isinstance(params, list) else params
        num_prompt_logprobs = getattr(policy_params, "prompt_logprobs", None)
        finish_reason = completion.finish_reason
        if finish_reason == "abort" and policy_params.logprobs is not None and not completion.logprobs:
            return TokenOutput(
                token_ids=token_ids,
                log_probs=[],
                stop_reason="aborted",
                num_preempted=self._extract_num_preempted(req_output),
                extra_fields=extra_fields,
            )
        if num_prompt_logprobs is not None:
            if getattr(req_output, "prompt_logprobs", None) is None:
                raise RuntimeError("The omni teacher did not return requested prompt log probabilities.")
            extract_prompt_logprobs(req_output, num_prompt_logprobs, extra_fields)
            if not all(math.isfinite(logprob) for row in extra_fields["prompt_logprobs"] for logprob in row):
                raise RuntimeError("The omni teacher returned non-finite prompt log probabilities.")
        if policy_params.logprobs is not None:
            log_probs = [logprobs[token_ids[index]].logprob for index, logprobs in enumerate(completion.logprobs)]

        stop_reason = self._map_stop_reason(finish_reason)
        num_preempted = self._extract_num_preempted(req_output)

        routed_experts = None
        if self._routing_replay_enabled():
            routed_experts = self._extract_routed_experts(req_output)
            if routed_experts is None and stop_reason != "aborted":
                # R3 must not silently degrade: the trainer would otherwise
                # replay another micro-batch's routes or run without replay.
                raise RuntimeError(
                    "rollout.enable_rollout_routing_replay=True but the vLLM-Omni engine returned "
                    "no 'routed_experts' on the completion output; routed-experts capture requires "
                    "Model Runner V2 with the aux-output connector."
                )

        return TokenOutput(
            token_ids=token_ids,
            log_probs=log_probs,
            routed_experts=routed_experts,
            stop_reason=stop_reason,
            num_preempted=num_preempted,
            extra_fields=extra_fields,
        )
