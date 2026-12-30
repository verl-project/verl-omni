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
from typing import Any
from uuid import uuid4

from verl.experimental.agent_loop.agent_loop import AgentLoopBase, AgentLoopOutput, register
from verl.experimental.agent_loop.single_turn_agent_loop import SingleTurnAgentLoop
from verl.utils.profiler import simple_timer
from verl.utils.tokenizer.chat_template import apply_chat_template as _apply_chat_template

from verl_omni.agent_loop.composite_agent_loop import ARAgentLoopOutput
from verl_omni.agent_loop.diffusion_agent_loop import DiffusionAgentLoopOutput
from verl_omni.agent_loop.diffusion_prompt import (
    DiffusionPreparedPrompt,
    DiffusionPromptRequest,
    pretokenized_prompt,
    resolve_diffusion_architecture,
)
from verl_omni.pipelines.model_base import OmniRolloutPipelineBase

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


@register("omni_single_turn_agent")
class OmniSingleTurnAgentLoop(SingleTurnAgentLoop):
    """Single-turn loop for an omni model's autoregressive Talker policy."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.rollout_adapter = self._resolve_rollout_adapter(self.rollout_config)

    @staticmethod
    def _resolve_rollout_adapter(rollout_config):
        try:
            pipeline_name = rollout_config.engine_kwargs["vllm_omni"]["pipeline_name"]
        except (KeyError, TypeError) as error:
            raise ValueError("omni_single_turn_agent requires engine_kwargs.vllm_omni.pipeline_name.") from error

        adapter = OmniRolloutPipelineBase.get_class(pipeline_name)
        if adapter is None:
            raise ValueError(
                "omni_single_turn_agent requires a registered "
                f"engine_kwargs.vllm_omni.pipeline_name, got {pipeline_name!r}."
            )
        return adapter

    async def run(self, sampling_params: dict[str, Any], **kwargs) -> AgentLoopOutput:
        """Run the standard flow, then map and validate the model's policy sequence."""
        output = await super().run(sampling_params, **kwargs)
        output = self.rollout_adapter.postprocess_agent_loop_output(
            output,
            tokenizer=self.tokenizer,
            response_length=self.response_length,
        )
        if not isinstance(output, AgentLoopOutput):
            raise TypeError(
                "OmniRolloutPipelineBase.postprocess_agent_loop_output must return an AgentLoopOutput, "
                f"got {type(output).__name__}."
            )

        policy_length = len(output.response_ids)
        if policy_length > self.response_length:
            raise ValueError(
                f"Omni policy output has {policy_length} tokens, exceeding response_length={self.response_length}."
            )
        if len(output.response_mask) != policy_length:
            raise ValueError(
                "Omni policy response_mask must align one-to-one with response_ids, "
                f"got {len(output.response_mask)} and {policy_length}."
            )
        if output.response_logprobs is not None and len(output.response_logprobs) != policy_length:
            raise ValueError(
                "Omni policy response_logprobs must align one-to-one with response_ids, "
                f"got {len(output.response_logprobs)} and {policy_length}."
            )
        if not isinstance(output.extra_fields, dict):
            raise TypeError(f"Omni policy extra_fields must be a dict, got {type(output.extra_fields).__name__}.")
        return output


@register("diffusion_single_turn_agent")
class DiffusionSingleTurnAgentLoop(AgentLoopBase):
    """Agent loop for diffusion model serving."""

    def __init__(
        self,
        *args,
        extra_tokenizer_map: dict[str, dict[str, Any]] | None = None,
        model_architecture: str | None = None,
        model_algorithm: str | None = None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.extra_tokenizer_map = extra_tokenizer_map or {}
        self._diffusion_prompt_preparer = self._lookup_prompt_preparer(model_architecture, model_algorithm)

    def _lookup_prompt_preparer(self, model_architecture: str | None, model_algorithm: str | None):
        """Return the rollout prompt hook, or None for Continuous Token prompts."""
        if model_architecture and model_algorithm:
            architecture: str | None = model_architecture
            algorithm: str | None = model_algorithm
        else:
            model = self.config.actor_rollout_ref.model
            architecture = resolve_diffusion_architecture(model)
            algorithm = model.algorithm
        if not architecture:
            return None
        if not algorithm:
            raise ValueError(
                "Diffusion prompt dispatch requires actor_rollout_ref.model.algorithm "
                f"when the model architecture is {architecture!r}."
            )
        import verl_omni.pipelines as registered_pipelines

        return registered_pipelines.model_base.VllmOmniPipelineBase.resolve_diffusion_prompt_preparer(
            architecture, algorithm
        )

    def _prompt_request(self, sampling_params: dict[str, Any], kwargs: dict[str, Any]) -> DiffusionPromptRequest:
        return DiffusionPromptRequest(
            sampling_params=sampling_params,
            raw_prompt=kwargs["raw_prompt"],
            raw_negative_prompt=kwargs.get("raw_negative_prompt"),
            prompt_token_ids=kwargs.get("prompt_token_ids"),
            tokenizer=self.tokenizer,
            processor=self.processor,
            dataset_cls=self.dataset_cls,
            data_config=self.data_config,
            rollout_config=self.rollout_config,
            loop=self.loop,
            ensure_multimodal_supported=self._assert_mm_supported,
            extract_multimodal=self.process_multi_modal_info,
        )

    async def _prepare_default_prompt(self, request: DiffusionPromptRequest) -> DiffusionPreparedPrompt:
        """Build Continuous Token prompt ids and processor-backed media."""
        raw_prompt = request.raw_prompt
        raw_negative_prompt = request.raw_negative_prompt
        multi_modal_data = await self.process_multi_modal_info(raw_prompt)
        images = multi_modal_data.get("images")
        videos = multi_modal_data.get("videos")
        audios = multi_modal_data.get("audios")
        self._assert_mm_supported(bool(multi_modal_data))
        pretokenized = pretokenized_prompt(request)
        if pretokenized is not None:
            prompt_ids, sampling_params = pretokenized
        else:
            sampling_params = request.sampling_params
            prompt_ids = await self.ct_build_initial_tokens(
                raw_prompt,
                images=images,
                videos=videos,
                audios=audios,
            )
        if raw_negative_prompt is not None:
            negative_prompt_ids = await self.ct_build_initial_tokens(
                raw_negative_prompt,
                images=images,
                videos=videos,
                audios=audios,
            )
        else:
            negative_prompt_ids = None
        return DiffusionPreparedPrompt(
            prompt_ids=prompt_ids,
            negative_prompt_ids=negative_prompt_ids,
            images=images,
            videos=videos,
            audios=audios,
            sampling_params=sampling_params,
        )

    async def _prepare_prompt(self, sampling_params: dict[str, Any], **kwargs) -> DiffusionPreparedPrompt:
        request = self._prompt_request(sampling_params, kwargs)
        preparer = self._diffusion_prompt_preparer
        if preparer is None:
            return await self._prepare_default_prompt(request)
        return await preparer(request)

    def _get_routing_request_id(self, sample_uid: Any | None) -> str:
        use_prompt_cache_affinity = bool(
            self.rollout_config.enable_prompt_embed_cache
            and self.rollout_config.enable_prompt_embed_cache_routing_affinity
            and sample_uid is not None
        )
        return str(sample_uid) if use_prompt_cache_affinity else uuid4().hex

    async def _tokenize_per_encoder(self, messages: list[dict]) -> dict[str, list[int]]:
        """Tokenize the rendered prompt once per configured text-encoder tokenizer.

        Returns unpadded token ids (with special tokens) per encoder name; the
        rollout pipeline pads each sequence with its own tokenizer's pad token.
        """

        def _tokenize() -> dict[str, list[int]]:
            processing_class = self.processor if self.processor is not None else self.tokenizer
            text = _apply_chat_template(
                processing_class,
                messages,
                tokenize=False,
                add_generation_prompt=True,
                **self.apply_chat_template_kwargs,
            )
            encoder_prompt_ids = {}
            for name, spec in self.extra_tokenizer_map.items():
                tokenizer = spec["tokenizer"]
                max_length = spec.get("max_length")
                encode_kwargs: dict[str, Any] = {"add_special_tokens": True}
                if max_length is not None:
                    encode_kwargs.update(truncation=True, max_length=max_length)
                encoder_prompt_ids[name] = tokenizer(text, **encode_kwargs)["input_ids"]
            return encoder_prompt_ids

        return await self.loop.run_in_executor(None, _tokenize)

    async def run(self, sampling_params: dict[str, Any], **kwargs) -> DiffusionAgentLoopOutput:
        """Run one diffusion generation turn and package agent-loop output.

        Args:
            sampling_params: Generation parameters forwarded to the server manager.
            **kwargs: Per-sample fields from the dataset, including ``raw_prompt``
                and optional ``raw_negative_prompt``.

        Returns:
            DiffusionAgentLoopOutput: Prompt ids, generated diffusion output,
            optional logprobs, runtime metrics, and extra fields.
        """
        raw_prompt = kwargs["raw_prompt"]
        raw_negative_prompt = kwargs.get("raw_negative_prompt")
        prepared = await self._prepare_prompt(sampling_params, **kwargs)
        sampling_params = prepared.sampling_params
        prompt_ids = prepared.prompt_ids
        negative_prompt_ids = prepared.negative_prompt_ids
        images = prepared.images
        videos = prepared.videos
        audios = prepared.audios

        extra_prompt_ids = None
        negative_extra_prompt_ids = None
        if self.extra_tokenizer_map:
            extra_prompt_ids = await self._tokenize_per_encoder(raw_prompt)
            if raw_negative_prompt is not None:
                negative_extra_prompt_ids = await self._tokenize_per_encoder(raw_negative_prompt)

        metrics = {}
        with simple_timer("generate_sequences", metrics):
            output = await self.server_manager.generate(
                request_id=self._get_routing_request_id(kwargs.get("uid")),
                prompt_ids=prompt_ids,
                sampling_params=sampling_params,
                image_data=images,
                video_data=videos,
                audio_data=audios,
                mm_processor_kwargs=self._get_mm_processor_kwargs(audios),
                negative_prompt_ids=negative_prompt_ids,
                extra_prompt_ids=extra_prompt_ids,
                negative_extra_prompt_ids=negative_extra_prompt_ids,
                **({"prompt_extra": prepared.prompt_extra} if prepared.prompt_extra is not None else {}),
            )
        if metrics.get("num_preempted") is None:
            metrics["num_preempted"] = output.num_preempted if output.num_preempted is not None else -1

        artifacts = getattr(output, "artifacts", None)
        if artifacts:
            from verl_omni.pipelines.rollout_media import artifact_fields

            fields = artifact_fields(artifacts, output.primary_artifact, output.preview_artifact)
            collisions = fields.keys() & output.extra_fields.keys()
            if collisions:
                raise ValueError(f"Artifact transport collides with rollout metadata: {sorted(collisions)}")
            output.extra_fields.update(fields)

        output = DiffusionAgentLoopOutput(
            prompt_ids=prompt_ids,
            response_diffusion_output=output.diffusion_output,
            response_logprobs=output.log_probs,
            num_turns=2,
            metrics=metrics,
            extra_fields=output.extra_fields,
        )
        return output


def _media_parts(messages: Any) -> list[dict[str, Any]]:
    """Return non-text content parts from chat messages."""
    if isinstance(messages, dict):
        messages = [messages]
    if not isinstance(messages, list):
        return []
    parts: list[dict[str, Any]] = []
    for message in messages:
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, list):
            continue
        parts.extend(item for item in content if isinstance(item, dict) and item.get("type") != "text")
    return parts


def _prompt_keeping_original_media(original: Any, refined: Any) -> Any:
    """Keep every original non-text part when a rewrite replaces the prompt text."""
    media = _media_parts(original)
    if not media or not isinstance(refined, list):
        return refined
    messages = []
    attached = False
    for message in refined:
        if attached or not isinstance(message, dict) or message.get("role") != "user":
            messages.append(message)
            continue
        content = message.get("content", "")
        if isinstance(content, str):
            text_parts = [{"type": "text", "text": content}] if content else []
        elif isinstance(content, list):
            text_parts = [item for item in content if not (isinstance(item, dict) and item.get("type") != "text")]
        else:
            messages.append(message)
            continue
        messages.append({**message, "content": [*media, *text_parts]})
        attached = True
    if not attached:
        messages.append({"role": "user", "content": list(media)})
    return messages


@register("composite_single_turn_agent")
class CompositeSingleTurnAgentLoop(DiffusionSingleTurnAgentLoop):
    """Agent loop for AR+Diffusion composite model staged serving."""

    async def _run_ar(self, sampling_params: dict[str, Any], **kwargs) -> ARAgentLoopOutput:
        # Stage 1: AR part. A registered prompt hook owns non-Continuous-Token prompts.
        generate_kwargs: dict[str, Any] = {}
        if self._diffusion_prompt_preparer is None:
            # TODO: (susan) add support for vision inputs for vision editing
            prompt_ids = await self.ct_build_initial_tokens(kwargs["raw_prompt"])
        else:
            prepared = await self._prepare_prompt(sampling_params, **kwargs)
            sampling_params = prepared.sampling_params
            prompt_ids = prepared.prompt_ids
            generate_kwargs = {
                "image_data": prepared.images,
                "video_data": prepared.videos,
                "audio_data": prepared.audios,
                "mm_processor_kwargs": self._get_mm_processor_kwargs(prepared.audios),
                **({"prompt_extra": prepared.prompt_extra} if prepared.prompt_extra is not None else {}),
            }
        metrics = {}
        with simple_timer("generate_sequences", metrics):
            output = await self.server_manager.generate(
                request_id=self._get_routing_request_id(kwargs.get("uid")),
                prompt_ids=prompt_ids,
                sampling_params=sampling_params,
                **generate_kwargs,
            )
        if metrics.get("num_preempted") is None:
            metrics["num_preempted"] = output.num_preempted if output.num_preempted is not None else -1

        ar_response_ids = output.extra_fields.pop("ar_response_ids")
        ar_response_mask = output.extra_fields.pop("ar_response_mask")
        ar_log_probs = output.extra_fields.pop("ar_all_log_probs", None)
        refined_prompt = output.extra_fields.pop("refined_prompt")
        text_encoder_responses = output.extra_fields.pop("text_encoder_responses")

        return ARAgentLoopOutput(
            prompt_ids=prompt_ids,
            response_ids=ar_response_ids,
            response_mask=ar_response_mask,
            ar_response_logprobs=ar_log_probs,
            refined_prompt=refined_prompt,
            num_turns=2,
            metrics=metrics,
            extra_fields={
                **output.extra_fields,
                "text_encoder_responses": text_encoder_responses,
            },
        )

    async def run(
        self, sampling_params: dict[str, Any], **kwargs
    ) -> tuple[ARAgentLoopOutput, list[DiffusionAgentLoopOutput]]:
        """Run two-stage ar generation->diffusion generation and package agent-loop output.
        Stage 1: Input one raw prompt, generate one refined prompt (chat messages).
        When the rollout class defines ``prepare_diffusion_prompt``, that hook tokenizes
        the AR prompt. Stage 2 generates ``diffusion_n`` samples from the refined prompt
        and, for that same hook, keeps non-text parts from the original prompt.

        Args:
            sampling_params: Generation parameters forwarded to the server manager.
            **kwargs: Per-sample fields from the dataset, including ``raw_prompt``
                and optional ``raw_negative_prompt``.

        Returns:
            tuple[ARAgentLoopOutput, list[DiffusionAgentLoopOutput]]: AR output and
            one diffusion output per ``diffusion_n`` sample.
        """
        # Stage 1: AR part LLM token generation
        sampling_params["stage"] = "ar"
        ar_output = await self._run_ar(sampling_params, **kwargs)

        # Stage 2: images generation using the refined prompt from stage 1.
        sampling_params["stage"] = "diffusion"
        diffusion_kwargs = {**kwargs, "raw_prompt": ar_output.refined_prompt}
        if self._diffusion_prompt_preparer is not None:
            diffusion_kwargs["raw_prompt"] = _prompt_keeping_original_media(
                kwargs.get("raw_prompt"), ar_output.refined_prompt
            )
            diffusion_kwargs.pop("prompt_token_ids", None)
        tasks = []
        diffusion_n = diffusion_kwargs.pop("diffusion_n")
        per_rollout_seeds = diffusion_kwargs.pop("per_rollout_seeds", None)
        for i in range(diffusion_n):
            task_sampling_params = sampling_params.copy()
            if per_rollout_seeds is not None:
                task_sampling_params["seed"] = per_rollout_seeds[i]
            tasks.append(asyncio.create_task(super().run(task_sampling_params, **diffusion_kwargs)))
        diffusion_outputs = await asyncio.gather(*tasks)

        return ar_output, list(diffusion_outputs)
