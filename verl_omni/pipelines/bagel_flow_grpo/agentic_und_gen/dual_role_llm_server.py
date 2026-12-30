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
"""Dual-role LLM client: UND AR + GEN diffusion for Bagel Co-RL."""

from __future__ import annotations

import asyncio
import logging
import os
from typing import Any

from verl.workers.rollout.llm_server import LLMServerClient

from verl_omni.pipelines.bagel_flow_grpo.agentic_und_gen.serving import (
    build_gen_sampling_params,
    fill_und_ar_sampling_params,
)
from verl_omni.workers.rollout.diffusion_llm_server import DEFAULT_REQUEST_TIMEOUT_S

logger = logging.getLogger(__name__)

_GEN_SAMPLING_KEYS = frozenset(
    {
        "num_inference_steps",
        "noise_level",
        "sde_window_size",
        "sde_window_range",
        "sde_type",
        "height",
        "width",
        "cfg_text_scale",
        "cfg_img_scale",
    }
)


def is_bagel_gen_sampling_params(sampling_params: dict[str, Any] | None) -> bool:
    """True when the request is a GEN / FlowGRPO denoise (not UND AR decode)."""
    if not sampling_params:
        return False
    keys = set(sampling_params.keys())
    if keys & _GEN_SAMPLING_KEYS:
        return True
    role = sampling_params.get("bagel_role") or sampling_params.get("role")
    return str(role).lower() in {"gen", "diffusion", "generate_image"}


def _record_provenance(fields: dict[str, Any], server_id: str) -> None:
    step = fields.get("global_steps")
    low = fields.get("min_global_steps", step)
    high = fields.get("max_global_steps", step)
    if step is None:
        step = low
    if any(type(v) is not int or v != step for v in (step, low, high)) or step < 0:
        raise ValueError("Missing or inconsistent serving policy version")
    if type(server_id) not in (str, int) or server_id == "":
        raise ValueError("Missing serving replica identity")
    fields.update(
        min_global_steps=low,
        max_global_steps=high,
        rollout_policy_version=step,
        rollout_replica_id=server_id,
        serving_provenance_verified=True,
    )


class BagelDualRoleLLMServerClient(LLMServerClient):
    """Use the manager pool for generation and a separate client for understanding."""

    def __init__(
        self,
        config,
        load_balancer_handle=None,
        *,
        und_client,
        gen_client=None,
        request_timeout_s=DEFAULT_REQUEST_TIMEOUT_S,
        max_retries=1,
    ):
        super().__init__(config=config, load_balancer_handle=load_balancer_handle)
        if gen_client is None and load_balancer_handle is None:
            raise ValueError("A generation pool is required")
        if max_retries < 0 or request_timeout_s <= 0:
            raise ValueError("Invalid decode retry or timeout settings")
        self.gen_client = gen_client
        self.und_client = und_client
        self.request_timeout_s = request_timeout_s
        self.abort_timeout_s = float(os.getenv("VERL_OMNI_ABORT_ACK_TIMEOUT_S", "120")) + 10
        self.max_retries = max_retries

    def route(self, sampling_params):
        """Keep validation settings and remove routing hints before decoding."""
        is_gen = is_bagel_gen_sampling_params(sampling_params)
        sampling_params.pop("bagel_role", None)
        sampling_params.pop("role", None)
        if is_gen:
            rollout = self.config.actor_rollout_ref.rollout
            return self.gen_client or self, build_gen_sampling_params(rollout, base=sampling_params)
        params = fill_und_ar_sampling_params(sampling_params, self.config)
        for key in ("validate", "do_sample", "ar_logprobs"):
            params.pop(key, None)
        return self.und_client, params

    async def _abort_decode(self, server, engine_id: str) -> bool:
        try:
            async with asyncio.timeout(self.abort_timeout_s):
                ack = await server.abort_request.remote(engine_id)
            return isinstance(ack, dict) and ack.get("aborted") is True
        except Exception:
            logger.warning("Failed to abort decode %s", engine_id, exc_info=True)
            return False

    async def generate(self, request_id, *, prompt_ids, sampling_params, **kwargs):
        """Retry only after the replica acknowledges the abort and release has been submitted."""
        client, params = self.route(dict(sampling_params))
        kwargs.pop("mm_processor_output", None)
        for attempt in range(self.max_retries + 1):
            args = dict(kwargs, prompt_ids=prompt_ids, sampling_params=dict(params))
            server_id, server = await client._acquire_server(request_id, **args)
            try:
                engine_id = client._vllm_request_id(request_id)
                try:
                    async with asyncio.timeout(self.request_timeout_s):
                        output = await server.generate.remote(request_id=engine_id, session_id=request_id, **args)
                except (TimeoutError, asyncio.CancelledError) as exc:
                    aborted = await self._abort_decode(server, engine_id)
                    if not aborted or isinstance(exc, asyncio.CancelledError) or attempt == self.max_retries:
                        raise
                    continue
                _record_provenance(output.extra_fields, server_id)
                return output
            finally:
                client._release_server(server_id, request_id=request_id)
