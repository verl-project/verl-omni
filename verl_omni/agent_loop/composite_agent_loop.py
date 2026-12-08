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
"""

Composite agent framework for multi-stage visual generation by
AR (LLM/MLLM) + DiT composite architecture, as well as for agentic RL.

- CompositeAgentLoopWorker extends DiffusionAgentLoopWorker with:
  - extra returns from AR generation, e.g., token-level log-probs and AR rewards derived from
    ``MultiVisualRewardManager`` diffusion rollout scores (``reward/ar``, or ``reward/combined``
    when no separate AR term is configured).

"""

import asyncio
from typing import Any, Optional

import numpy as np
import ray
import torch
from omegaconf import DictConfig, OmegaConf
from pydantic import BaseModel, ConfigDict
from tensordict import TensorDict
from verl.base_config import BaseConfig
from verl.experimental.agent_loop.agent_loop import (
    AgentLoopManager,
    AgentLoopMetrics,
    auto_await,
)
from verl.protocol import DataProto
from verl.utils.skip import SkipManager
from verl.workers.rollout.llm_server import LLMServerClient

from verl_omni.agent_loop.diffusion_agent_loop import (
    DiffusionAgentLoopOutput,
    DiffusionAgentLoopWorker,
    _InternalDiffusionAgentLoopOutput,
)
from verl_omni.agent_loop.utils import (
    derive_validation_seed,
    maybe_per_rollout_seeds,
    maybe_validation_seeds,
    per_rollout_seeds_or_entropy,
)
from verl_omni.pipelines.model_base import VllmOmniPipelineBase

AR_REWARD_KEY = "reward/ar"
COMBINED_REWARD_KEY = "reward/combined"


def _config_to_sampling_dict(config: Optional[BaseConfig]) -> dict:
    if config is None:
        return {}
    return {k: v for k, v in config.items() if not k.startswith("_")}


class ARAgentLoopOutput(BaseModel):
    """Agent loop output."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    prompt_ids: list[int]
    """Input ids of raw input prompt"""
    response_ids: list[int]
    """AR response token ids."""
    response_mask: list[int]
    """1 for generated AR tokens, 0 after EOS."""
    refined_prompt: Any
    """Refined rewritten prompt in chat-message form for diffusion."""
    ar_response_logprobs: Optional[Any] = None
    """Log probabilities for the response tokens."""
    ar_reward_score: Optional[float] = None
    """Reward score for the semantic reward."""
    num_turns: int = 0
    """Number of chat turns, including user, assistant, tool."""
    metrics: AgentLoopMetrics
    """Auxiliary performance metrics"""
    extra_fields: dict[str, Any] = {}
    """Extra fields for dynamic addition."""


class _InternalARAgentLoopOutput(ARAgentLoopOutput):
    """Internal agent loop output with padded sequences.
    Supplement additional fields for AR part.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    prompt_ids: torch.Tensor
    """Padded prompt token ids."""
    response_ids: torch.Tensor
    """Padded AR response token ids."""
    input_ids: torch.Tensor
    """Padded input ids(prompt_ids + response_ids)."""
    position_ids: torch.Tensor
    """Padded position ids; layout comes from the rollout adapter hook."""
    response_mask: torch.Tensor
    """Padded response mask."""
    attention_mask: torch.Tensor
    """Padded attention mask."""
    ar_response_logprobs: Optional[torch.Tensor] = None
    """Padded log probabilities for the response tokens."""


class CompositeAgentLoopWorker(DiffusionAgentLoopWorker):
    """Composite Agent loop worker takes a batch of messages and run each message in an agent loop.
    Two-stage rollout: LLM CoT+rewrite → prompt embeds → DiT sampling.

    Args:
        config (DictConfig): whole config for main entrypoint.
        llm_client (LLMServerClient): Client for the LLM server replicas, produced by
            ``LLMServerManager.get_client()`` in the trainer.
        teacher_client (dict[str, LLMServerClient]): Not used by diffusion training; accepted to
            keep the constructor signature compatible with verl's ``AgentLoopManager.create()``,
            which positionally forwards a teacher client argument to each worker.
        reward_loop_worker_handles (List[ray.actor.ActorHandle]): Optional. Actor handles for streaming
            reward computation (typically ``MultiVisualRewardManager`` for combined AR + DiT rewards).
    """

    def __init__(
        self,
        config: DictConfig,
        llm_client: LLMServerClient,
        teacher_client: dict[str, LLMServerClient] | None = None,
        reward_loop_worker_handles: list[ray.actor.ActorHandle] | None = None,
    ):
        super().__init__(config, llm_client, teacher_client, reward_loop_worker_handles)

        if self.reward_loop_worker_handles is not None:
            # When DiT is trained, DiT applies reward/combined as reward outcome.
            # When DiT is trained, and AR applies reward/ar as reward outcome, AR weight must be 0.
            # If AR does not apply reward/ar as reward outcome, AR applies reward/combined as reward outcome.
            ar_cfg = self.config.reward.get("reward_functions", {}).get("ar", None)
            freeze_diffusion = bool(
                OmegaConf.select(self.config, "actor_rollout_ref.model.freeze_diffusion", default=False)
            )
            if ar_cfg is not None and not freeze_diffusion:
                assert ar_cfg.get("weight", 1.0) == 0, (
                    "AR weight must be 0 when DiT is trained so reward/ar is not folded into reward/combined"
                )

    async def generate_sequences(self, batch: DataProto) -> tuple[DataProto, DataProto]:
        """Generate sequences from agent loop.

        Args:
            batch (DataProto): Input batch.

        Returns:
            tuple[DataProto, DataProto]: AR and diffusion outputs separately, since they
            may have different batch sizes (``n`` vs ``n * m``).

            AR ``DataProto`` batch fields (optional keys omitted when disabled):

            - ``prompts``: ``[ar_bsz, prompt_length]`` original prompt token ids.
            - ``responses``: ``[ar_bsz, ar_response_length]`` padded generated AR tokens.
            - ``response_mask``: ``[ar_bsz, ar_response_length]`` attention mask for padded response tokens.
            - ``input_ids``: ``[ar_bsz, prompt_length + ar_response_length]`` padded full response tokens.
            - ``attention_mask``: ``[ar_bsz, prompt_length + ar_response_length]`` attention mask for input_ids.
            - ``position_ids``: AR position ids; shape is defined by the registered
              rollout adapter's ``build_ar_position_ids`` hook (default ``[ar_bsz, seq_len]``).
            - ``rollout_ar_log_probs`` (optional): AR token log-probs.
            - ``rm_scores`` (optional): ``[ar_bsz, 1]`` AR reward scores.

            Diffusion ``DataProto`` batch fields match :class:`DiffusionAgentLoopWorker`.

            - ``prompts``: ``[dit_bsz, prompt_length]`` refined prompt token ids.
            - ``responses``: ``[dit_bsz, C, H, W]`` or ``[dit_bsz, T, C, H, W]``.
            - ``rm_scores`` (optional): ``[dit_bsz, 1]`` diffusion reward scores.
        """
        config = self.rollout_config

        # composite sampling configs for LLM and DiT
        sampling_params = {
            **_config_to_sampling_dict(config.pipeline),
            **_config_to_sampling_dict(config.algo),
            **_config_to_sampling_dict(config.ar),
            "logprobs": config.calculate_log_probs,
            "ar_logprobs": config.ar_calculate_log_probs,
        }

        is_validate = batch.meta_info.get("validate", False)
        per_rollout_seeds: Optional[list[int]] = None
        ar_seeds: Optional[list[int]] = None
        diffusion_n = config.val_kwargs.n if is_validate else config.n

        if is_validate:
            sampling_params.update(_config_to_sampling_dict(config.val_kwargs.pipeline))
            sampling_params.update(_config_to_sampling_dict(config.val_kwargs.algo))
            sampling_params["seed"] = config.val_kwargs.seed
            sampling_params["logprobs"] = False

            sampling_params["top_p"] = config.val_kwargs.ar.top_p
            sampling_params["top_k"] = config.val_kwargs.ar.top_k
            sampling_params["temperature"] = config.val_kwargs.ar.temperature
            sampling_params["repetition_penalty"] = config.val_kwargs.ar.repetition_penalty
            sampling_params["response_length"] = config.val_kwargs.ar.response_length
            sampling_params["ar_logprobs"] = False

            if config.val_kwargs.seed is not None:
                repeat_indices = batch.non_tensor_batch.get("_val_repeat_idx")
                if repeat_indices is not None:
                    ar_repeat_indices = np.asarray(repeat_indices, dtype=np.int64).reshape(-1)
                else:
                    ar_repeat_indices = np.zeros(len(batch), dtype=np.int64)
                ar_seeds = maybe_validation_seeds(config.val_kwargs.seed, len(batch), ar_repeat_indices)
                dit_repeat_indices = (ar_repeat_indices[:, None] * diffusion_n + np.arange(diffusion_n)).reshape(-1)
                per_rollout_seeds = [
                    derive_validation_seed(config.val_kwargs.seed, int(idx)) for idx in dit_repeat_indices
                ]
            elif diffusion_n > 1 or getattr(config.val_kwargs, "m", 1) > 1:
                # Mirror unseeded training below: DiT repeats draw fresh entropy seeds so
                # replicas do not collide, while AR sampling keeps unseeded behavior.
                per_rollout_seeds = maybe_validation_seeds(None, len(batch) * diffusion_n, val_n=2)
        else:
            sampling_params["global_steps"] = batch.meta_info["global_steps"]
            # Trainer sets one global id per AR row. Expand to diffusion_n DiT rows so
            # chunked workers keep disjoint seeds (local 0-based range would collide).
            global_indices = batch.non_tensor_batch.get("_rollout_seed_global_idx")
            ar_global_indices = None
            dit_global_indices = None
            if global_indices is not None:
                ar_global_indices = np.asarray(global_indices, dtype=np.int64).reshape(-1)
                dit_global_indices = (ar_global_indices[:, None] * diffusion_n + np.arange(diffusion_n)).reshape(-1)
            # Unseeded DiT rows fall back to per-row entropy seeds so engine-side
            # default seeding cannot collide across replicas; AR sampling keeps the
            # trainer-seeded-or-unseeded behavior (AR rollout diversity does not go
            # through vLLM-Omni's request seeding).
            per_rollout_seeds = per_rollout_seeds_or_entropy(
                batch.meta_info, len(batch) * diffusion_n, dit_global_indices
            )
            ar_seeds = maybe_per_rollout_seeds(batch.meta_info, len(batch), ar_global_indices)

        if "agent_name" not in batch.non_tensor_batch:
            default_agent_loop = config.agent.default_agent_loop
            batch.non_tensor_batch["agent_name"] = np.array([default_agent_loop] * len(batch), dtype=object)

        # two-stage generation: one batch row -> one AR output -> diffusion_n images
        tasks = []
        for i in range(len(batch)):
            kwargs = {k: v[i] for k, v in batch.non_tensor_batch.items()}
            kwargs["diffusion_n"] = diffusion_n
            if per_rollout_seeds is not None:
                kwargs["per_rollout_seeds"] = per_rollout_seeds[i * diffusion_n : (i + 1) * diffusion_n]
            else:
                kwargs["per_rollout_seeds"] = None
            task_sampling_params = sampling_params.copy()
            if ar_seeds is not None:
                task_sampling_params["seed"] = ar_seeds[i]
            tasks.append(
                asyncio.create_task(self._run_agent_loop(task_sampling_params, validate=is_validate, **kwargs))
            )
        outputs = await asyncio.gather(*tasks)

        ar_inputs: list[_InternalARAgentLoopOutput] = []
        diffusion_inputs: list[_InternalDiffusionAgentLoopOutput] = []
        for ar_output, diffusion_outputs in outputs:
            ar_inputs.append(ar_output)
            diffusion_inputs.extend(diffusion_outputs)

        ar_non_tensor_batch = None
        diffusion_non_tensor_batch = None
        if batch.non_tensor_batch:
            ar_non_tensor_batch = {k: v[: len(ar_inputs)] for k, v in batch.non_tensor_batch.items()}
            diffusion_non_tensor_batch = batch.repeat(diffusion_n, interleave=True).non_tensor_batch

        ar_output = self._postprocess_ar(ar_inputs, input_non_tensor_batch=ar_non_tensor_batch)
        diffusion_output = super()._postprocess(diffusion_inputs, input_non_tensor_batch=diffusion_non_tensor_batch)

        return ar_output, diffusion_output

    # copy from verl.experimental.agent_loop.agent_loop.AgentLoopWorker
    def _pad_token_ids(
        self,
        tokens: list[int],
        *,
        max_length: int,
        padding_side: str,
        return_attention_mask: bool,
    ) -> dict[str, torch.Tensor]:
        """Right/left pad a flat list of token ids to a ``(1, max_length)`` tensor."""
        # tokenizer.pad() with empty input returns dict with list values
        # instead of tensors, which breaks downstream .dim() calls.
        if not tokens:
            pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0
            result = {"input_ids": torch.full((1, max_length), pad_id, dtype=torch.long)}
            if return_attention_mask:
                result["attention_mask"] = torch.zeros((1, max_length), dtype=torch.long)
            return result
        self.tokenizer.padding_side = padding_side
        padded = self.tokenizer.pad(
            {"input_ids": tokens},
            padding="max_length",
            max_length=max_length,
            return_tensors="pt",
            return_attention_mask=return_attention_mask,
        )
        if padded["input_ids"].dim() == 1:
            padded["input_ids"] = padded["input_ids"].unsqueeze(0)
            if return_attention_mask:
                padded["attention_mask"] = padded["attention_mask"].unsqueeze(0)
        return padded

    async def _agent_loop_postprocess(
        self,
        output: tuple[ARAgentLoopOutput, list[DiffusionAgentLoopOutput]],
        validate: bool = False,
        **kwargs,
    ) -> tuple[_InternalARAgentLoopOutput, list[_InternalDiffusionAgentLoopOutput]]:
        """Perform post-processing operations on the output of each individual agent loop."""
        ar_output, diffusion_outputs = output

        # Diffusion post-processing (single reward worker; MultiVisualRewardManager scores AR + DiT).
        diffusion_internals: list[_InternalDiffusionAgentLoopOutput] = []
        for diffusion_output in diffusion_outputs:
            diffusion_output.prompt_ids = ar_output.prompt_ids  # use original prompt for reward
            diffusion_internal = await super()._agent_loop_postprocess(
                diffusion_output,
                validate=validate,
                **kwargs,
            )
            diffusion_internals.append(diffusion_internal)

        ar_internal = await self._agent_loop_ar_postprocess(ar_output, validate=validate, **kwargs)
        self._apply_ar_reward_from_diffusion_internals(ar_output, ar_internal, diffusion_internals)

        return ar_internal, diffusion_internals

    async def _agent_loop_ar_postprocess(
        self,
        output: ARAgentLoopOutput,
        validate: bool = False,
        **kwargs,
    ) -> _InternalARAgentLoopOutput:
        """Post-process a single AR agent-loop output."""

        # padding for general use
        # you can pad results during rollout generation
        # or pad them here for post-processing, depending on your preference
        # compute input ids (i.e., prompt+response), attention mask, position ids.

        prompt_output = self._pad_token_ids(
            output.prompt_ids,
            max_length=self.rollout_config.prompt_length,
            padding_side="left",
            return_attention_mask=True,
        )

        response_length = (
            self.rollout_config.val_kwargs.ar.response_length if validate else self.rollout_config.ar.response_length
        )
        response_output = self._pad_token_ids(
            output.response_ids,
            max_length=response_length,
            padding_side="right",
            return_attention_mask=True,
        )

        # Zero-pad the 0/1 mask. tokenizer.pad would write pad_token_id into the tail.
        if len(output.response_mask) > response_length:
            raise ValueError(
                f"AR response_mask length {len(output.response_mask)} exceeds response_length={response_length}."
            )
        response_mask = torch.zeros((1, response_length), dtype=torch.long)
        if output.response_mask:
            response_mask[0, : len(output.response_mask)] = torch.tensor(output.response_mask, dtype=torch.long)
        response_mask = response_mask * response_output["attention_mask"]

        # token ids and attention mask for prompt + response
        attention_mask = torch.cat([prompt_output["attention_mask"], response_output["attention_mask"]], dim=1)
        input_ids = torch.cat([prompt_output["input_ids"], response_output["input_ids"]], dim=1)

        position_ids = VllmOmniPipelineBase.resolve_ar_position_ids(
            self.model_config.architecture,
            self.model_config.algorithm,
            attention_mask,
        )

        ar_response_logprobs = None
        if output.ar_response_logprobs is not None:
            ar_response_logprobs = output.ar_response_logprobs
            if isinstance(ar_response_logprobs, list):
                pad_size = response_length - len(output.ar_response_logprobs)
                ar_response_logprobs = torch.tensor(ar_response_logprobs + [0.0] * pad_size).unsqueeze(0)
            elif ar_response_logprobs.dim() == 1:
                # Unbatch of (B, response_length) leaves one row.
                ar_response_logprobs = ar_response_logprobs.unsqueeze(0)

        prompt_ids = prompt_output["input_ids"]  # padded prompt ids

        extra_fields = dict(output.extra_fields)
        extra_fields["raw_prompt"] = kwargs["raw_prompt"]
        if "text_encoder_responses" not in extra_fields:
            extra_fields["text_encoder_responses"] = output.refined_prompt
        # if "reward_extra_info" in output.extra_fields:
        #     extra_fields["reward_extra_info"] = output.extra_fields["reward_extra_info"]

        return _InternalARAgentLoopOutput(
            prompt_ids=prompt_ids,
            response_ids=response_output["input_ids"],
            response_mask=response_mask,
            refined_prompt=output.refined_prompt,
            input_ids=input_ids,
            position_ids=position_ids,
            attention_mask=attention_mask,
            ar_response_logprobs=ar_response_logprobs,
            ar_reward_score=output.ar_reward_score,
            num_turns=output.num_turns,
            metrics=output.metrics,
            extra_fields=extra_fields,
        )

    def _apply_ar_reward_from_diffusion_internals(
        self,
        output: ARAgentLoopOutput,
        ar_internal: _InternalARAgentLoopOutput,
        diffusion_internals: list[_InternalDiffusionAgentLoopOutput],
    ) -> None:
        """Populate AR ``rm_scores`` from diffusion reward extras.

        A dedicated ``reward/ar`` term is averaged and removed from the diffusion metrics.
        Mirrors ``CompositePolicyGradientRayTrainer._extract_ar_reward_tensor`` for one AR row.

        Without ``reward/ar``, the AR score is the mean of ``reward/combined`` and the per-sample
        diffusion metrics stay in place.
        """
        if output.ar_reward_score is not None or self.reward_loop_worker_handles is None or not diffusion_internals:
            return

        reward_extra_infos = [item.extra_fields.get("reward_extra_info", {}) for item in diffusion_internals]
        detach_from_diffusion = all(AR_REWARD_KEY in info for info in reward_extra_infos)
        reward_key = AR_REWARD_KEY if detach_from_diffusion else COMBINED_REWARD_KEY
        if not all(reward_key in info for info in reward_extra_infos):
            raise AssertionError(
                "`ar` must be used as reward function name for ar reward computation when joint training is enabled."
            )

        avg_size = len(diffusion_internals)
        per_image_scores = np.array([float(info[reward_key]) for info in reward_extra_infos], dtype=np.float32)
        ar_reward_score = float(per_image_scores.mean())
        output.ar_reward_score = ar_reward_score
        ar_internal.ar_reward_score = ar_reward_score

        ar_reward_extra_info: dict[str, Any] = {AR_REWARD_KEY: ar_reward_score}
        sub_prefix = AR_REWARD_KEY if detach_from_diffusion else "reward/"

        # extract shared keys from all reward_extra_infos,
        # some images may have reward/<name>/errors while others don't.
        shared_keys = [key for key in reward_extra_infos[0] if all(key in info for info in reward_extra_infos)]
        for key in shared_keys:
            if key == reward_key or not key.startswith(sub_prefix):
                continue
            sub_scores = np.array([info[key] for info in reward_extra_infos], dtype=object)
            if sub_scores.ndim == 1:
                sub_scores = sub_scores.reshape(-1, 1)
            first_val = sub_scores.flat[0]
            is_number = isinstance(first_val, np.number) or isinstance(first_val, (int | float))
            if is_number:
                numeric = np.array([info[key] for info in reward_extra_infos], dtype=np.float32)
                if numeric.ndim == 1:
                    numeric = numeric.reshape(-1, 1)
                sub_reward = numeric.reshape(1, avg_size, numeric.shape[1]).mean(axis=1)[0]
                ar_reward_extra_info[key] = sub_reward[0].item()
            else:
                ar_reward_extra_info[key] = sub_scores.reshape(-1)[0]

        ar_internal.extra_fields["reward_extra_info"] = dict(ar_reward_extra_info)

        if not detach_from_diffusion:
            return
        for diffusion_internal in diffusion_internals:
            reward_extra_info = diffusion_internal.extra_fields.get("reward_extra_info")
            if not reward_extra_info:
                continue
            for key in list(reward_extra_info.keys()):
                if AR_REWARD_KEY in key:
                    del reward_extra_info[key]

    def _postprocess_ar(
        self,
        inputs: list[_InternalARAgentLoopOutput],
        input_non_tensor_batch: dict | None = None,
    ) -> DataProto:
        """Process padded AR outputs and combine them into a batch.
        Returns:
            Tensors include prompts, responses, response_mask, input_ids, attention_mask,
            position_ids, rollout_ar_log_probs, rm_scores
        """
        prompt_ids = torch.cat([input.prompt_ids for input in inputs], dim=0)
        position_ids = torch.cat([input.position_ids for input in inputs], dim=0)
        response_ids = torch.cat([input.response_ids for input in inputs], dim=0)
        response_mask = torch.cat([input.response_mask for input in inputs], dim=0)
        input_ids = torch.cat([input.input_ids for input in inputs], dim=0)
        attention_mask = torch.cat([input.attention_mask for input in inputs], dim=0)

        batch_dict: dict[str, torch.Tensor] = {
            "prompts": prompt_ids,
            "responses": response_ids,
            "input_ids": input_ids,
            "position_ids": position_ids,
            "response_mask": response_mask,
            "attention_mask": attention_mask,
        }
        if inputs[0].ar_response_logprobs is not None:
            batch_dict["rollout_ar_log_probs"] = torch.cat([input.ar_response_logprobs for input in inputs], dim=0)

        ar_scores = [input.ar_reward_score for input in inputs]
        if all(score is not None for score in ar_scores):
            batch_dict["rm_scores"] = torch.tensor(ar_scores, dtype=torch.float32).unsqueeze(-1)

        non_tensor_batch = {
            "__num_turns__": np.array([input.num_turns for input in inputs], dtype=np.int32),
        }
        if input_non_tensor_batch:
            non_tensor_batch.update(input_non_tensor_batch)

        reward_extra_infos = [input.extra_fields.get("reward_extra_info", {}) for input in inputs]
        reward_extra_keys = sorted(set.intersection(*(set(info) for info in reward_extra_infos)))
        for key in reward_extra_keys:
            non_tensor_batch[key] = np.array([info[key] for info in reward_extra_infos])

        text_encoder_responses = np.empty(len(inputs), dtype=object)
        text_encoder_responses[:] = [input.extra_fields.get("text_encoder_responses") for input in inputs]
        non_tensor_batch["text_encoder_responses"] = text_encoder_responses

        metrics = [input.metrics.model_dump() for input in inputs]
        if "rm_scores" in batch_dict:
            meta_info = {"metrics": metrics, "reward_extra_keys": reward_extra_keys}
        else:
            meta_info = {"metrics": metrics}

        return DataProto(
            batch=TensorDict(batch_dict, batch_size=len(inputs)),
            non_tensor_batch=non_tensor_batch,
            meta_info=meta_info,
        )


class CompositeAgentLoopManager(AgentLoopManager):
    def __init__(
        self,
        config: DictConfig,
        llm_client: LLMServerClient,
        teacher_client: dict[str, LLMServerClient] | None = None,
        reward_loop_worker_handles: list[ray.actor.ActorHandle] | None = None,
    ):
        self.agent_loop_workers_class = ray.remote(CompositeAgentLoopWorker)
        super().__init__(config, llm_client, teacher_client, reward_loop_worker_handles)

    @auto_await
    @SkipManager.annotate(role="rollout")
    async def generate_sequences(self, prompts: DataProto) -> tuple[DataProto, DataProto]:
        """Gather ``(ar_batch, diffusion_batch)`` tuples from composite workers."""

        # Attach per-sample priority before chunking so workers get disjoint ranges
        # without per-worker offsets (same as verl AgentLoopManager.generate_sequences).
        if "priority" not in prompts.non_tensor_batch:
            prompts.non_tensor_batch["priority"] = np.arange(len(prompts), dtype=np.int64)

        chunks = prompts.chunk(len(self.agent_loop_workers))
        outputs = await asyncio.gather(
            *[
                worker.generate_sequences.remote(chunk)
                for worker, chunk in zip(self.agent_loop_workers, chunks, strict=True)
            ]
        )

        # concatenate outputs
        ar_outputs = [output[0] for output in outputs]
        diffusion_outputs = [output[1] for output in outputs]

        ar_batch = DataProto.concat(ar_outputs)
        diffusion_batch = DataProto.concat(diffusion_outputs)

        # calculate performance metrics
        metrics = [output.meta_info.pop("metrics") for output in ar_outputs]
        ar_timing = self._performance_metrics(metrics, ar_batch)
        old_keys = list(ar_timing.keys())
        for key in old_keys:
            new_key = key.replace("agent_loop/", "agent_loop/ar/")
            ar_timing[new_key] = ar_timing.pop(key)
        ar_batch.meta_info = {"timing": ar_timing, **ar_outputs[0].meta_info}

        metrics = [output.meta_info.pop("metrics") for output in diffusion_outputs]
        diffusion_timing = self._performance_metrics(metrics, diffusion_batch)
        diffusion_batch.meta_info = {"timing": diffusion_timing, **diffusion_outputs[0].meta_info}

        return ar_batch, diffusion_batch
