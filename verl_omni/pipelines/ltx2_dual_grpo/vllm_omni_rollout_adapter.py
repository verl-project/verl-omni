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

"""Two-stage LTX-2.3 rollout: Gemma rewrite, then joint audio-video FlowGRPO."""

from __future__ import annotations

import logging
import re
from typing import Any

import torch
from verl.utils.tensor.torch_functional import get_response_mask
from vllm_omni.diffusion.data import DiffusionOutput
from vllm_omni.diffusion.request import OmniDiffusionRequest

from verl_omni.pipelines.ltx2_flow_grpo.vllm_omni_rollout_adapter import LTX23PipelineWithLogProb
from verl_omni.pipelines.model_base import VllmOmniPipelineBase
from verl_omni.pipelines.rollout_request import prompt_ids_from_payload

__all__ = ["LTX23PipelineWithDualLogProb"]

logger = logging.getLogger(__name__)

_REVISED_PROMPT = re.compile(r"Revised Prompt:\s*(.*)", re.DOTALL)


def extract_revised_prompt(text: str) -> str:
    """Return the text after ``Revised Prompt:``, or the full trace when it is absent."""
    match = _REVISED_PROMPT.search(text)
    if match is None:
        logger.warning("Revised Prompt marker missed; feeding the full trace into LTX.")
        return text.strip()
    return match.group(1).strip()


def _seed_rollout_device(seed: int, device: torch.device) -> None:
    """Seed the generator ``generate`` reads, without touching other devices."""
    if device.type == "cpu":
        torch.default_generator.manual_seed(seed)
        return
    device_mod = torch.get_device_module(device.type)
    with device_mod.device(device):
        device_mod.manual_seed(seed)


def _as_batch(token_ids: torch.Tensor | list[int], device: torch.device) -> torch.Tensor:
    if isinstance(token_ids, list):
        token_ids = torch.tensor(token_ids, dtype=torch.long)
    token_ids = token_ids.to(device=device, dtype=torch.long)
    if token_ids.ndim == 1:
        token_ids = token_ids.unsqueeze(0)
    return token_ids


@VllmOmniPipelineBase.register("LTX2Pipeline", algorithm="dual_grpo")
class LTX23PipelineWithDualLogProb(LTX23PipelineWithLogProb):
    """Sample a Gemma rewrite, then the existing LTX-2.3 audio-video trajectory.

    ``stage=ar`` returns token ids, masks, and log-probabilities with an empty
    media payload. ``stage=diffusion`` reuses the FlowGRPO forward on the
    rewritten prompt ids, including video and audio connector embeddings.
    """

    def _generate_text_response(
        self,
        prompt_ids: torch.Tensor,
        attention_mask: torch.Tensor | None,
        return_logprobs: bool = True,
        **ar_kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, str]:
        """Sample one Gemma continuation and right-pad it to ``max_new_tokens``."""
        if not hasattr(self.text_encoder, "generate"):
            raise TypeError(
                "LTX-2.3 DualGRPO requires a causal text encoder with generate(); "
                f"got {type(self.text_encoder).__name__}."
            )
        device = torch.device(self.device)
        prompt_ids = _as_batch(prompt_ids, device)
        if attention_mask is None:
            attention_mask = torch.ones_like(prompt_ids)
        else:
            attention_mask = _as_batch(attention_mask, device)

        seed = ar_kwargs.pop("seed", None)
        temperature = float(ar_kwargs.pop("temperature", 1.0))
        top_p = ar_kwargs.pop("top_p", None)
        top_k = ar_kwargs.pop("top_k", None)
        do_sample = temperature > 0
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = self.tokenizer.eos_token_id
        generate_kwargs: dict[str, Any] = {
            "input_ids": prompt_ids,
            "attention_mask": attention_mask,
            "do_sample": do_sample,
            "return_dict_in_generate": True,
            "pad_token_id": pad_id,
            "output_scores": return_logprobs,
            **ar_kwargs,
        }
        if do_sample:
            generate_kwargs["temperature"] = temperature
            if top_p is not None:
                generate_kwargs["top_p"] = top_p
            if top_k is not None:
                generate_kwargs["top_k"] = top_k

        fork_devices = [device] if seed is not None and device.type != "cpu" else []
        with torch.random.fork_rng(devices=fork_devices, enabled=seed is not None):
            if seed is not None:
                _seed_rollout_device(int(seed), device)
            outputs = self.text_encoder.generate(**generate_kwargs)

        max_new_tokens = ar_kwargs["max_new_tokens"]
        sequences = outputs.sequences
        pad_count = prompt_ids.shape[1] + max_new_tokens - sequences.shape[1]
        if pad_count > 0:
            padding = torch.full(
                (sequences.shape[0], pad_count),
                pad_id,
                dtype=sequences.dtype,
                device=sequences.device,
            )
            sequences = torch.cat((sequences, padding), dim=1)
        response_ids = sequences[:, prompt_ids.shape[1] :]
        eos_ids = getattr(self.text_encoder.generation_config, "eos_token_id", None)
        if eos_ids is None:
            eos_ids = self.tokenizer.eos_token_id
        response_mask = get_response_mask(response_id=response_ids, eos_token=eos_ids, dtype=attention_mask.dtype)

        logprobs = None
        if return_logprobs:
            scores = torch.stack(outputs.scores, dim=1)
            token_logprobs = torch.log_softmax(scores, dim=-1)
            generated = response_ids[:, : token_logprobs.shape[1]]
            token_logprobs = token_logprobs.gather(-1, generated.unsqueeze(-1)).squeeze(-1)
            missing = max_new_tokens - token_logprobs.shape[1]
            if missing > 0:
                token_logprobs = torch.nn.functional.pad(token_logprobs, (0, missing))
            logprobs = torch.where(response_mask.bool(), token_logprobs, torch.zeros_like(token_logprobs))

        text = self.tokenizer.batch_decode(response_ids, skip_special_tokens=True)[0]
        return response_ids, response_mask, logprobs, text

    def _forward_ar(self, request: OmniDiffusionRequest) -> DiffusionOutput:
        """Generate one reasoning trace and the revised prompt it contains."""
        payload = request.prompt if isinstance(request.prompt, dict) else {}
        prompt_ids = prompt_ids_from_payload(payload)
        if prompt_ids is None:
            return DiffusionOutput(output=None, to_cpu=True)

        extra = dict(request.sampling_params.extra_args or {})
        response_length = int(extra.get("response_length", 1024))
        response_ids, response_mask, logprobs, text = self._generate_text_response(
            prompt_ids,
            payload.get("prompt_mask"),
            max_new_tokens=response_length,
            temperature=float(extra.get("temperature", 1.0)),
            top_p=float(extra.get("top_p", 1.0)),
            top_k=int(extra.get("top_k", 0) or 0),
            repetition_penalty=float(extra.get("repetition_penalty", 1.0)),
            return_logprobs=bool(extra.get("ar_logprobs", True)),
            seed=None if request.sampling_params.seed is None else int(request.sampling_params.seed),
        )
        revised = extract_revised_prompt(text)
        logprob_value = None if logprobs is None else logprobs.detach().cpu()
        return DiffusionOutput(
            output={
                "payload": {},
                "metadata": {
                    "rl": {
                        "ar_response_ids": [response_ids[0].detach().cpu().tolist()],
                        "ar_response_mask": [response_mask[0].detach().cpu().tolist()],
                        "ar_all_log_probs": logprob_value,
                        "refined_prompt": [[{"role": "user", "content": revised}]],
                        "text_encoder_responses": [text],
                    }
                },
            },
            to_cpu=True,
        )

    @torch.no_grad()
    def forward(self, req, **kwargs: Any) -> DiffusionOutput | list[DiffusionOutput]:
        """Run the AR rewrite or the LTX audio-video diffusion stage."""
        if req.num_reqs != 1:
            raise ValueError(f"LTX-2.3 DualGRPO expects one request, got {req.num_reqs}.")
        request = req.requests[0]
        stage = (getattr(request.sampling_params, "extra_args", None) or {}).get("stage", "diffusion")
        if stage == "ar":
            return self._forward_ar(request)
        if stage != "diffusion":
            raise ValueError(f"LTX-2.3 DualGRPO stage must be 'ar' or 'diffusion', got {stage!r}.")
        return super().forward(req, **kwargs)
