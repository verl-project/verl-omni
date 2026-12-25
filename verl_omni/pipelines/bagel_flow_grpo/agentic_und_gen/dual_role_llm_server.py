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
import time
from typing import Any, Optional

from omegaconf import DictConfig
from verl.workers.rollout.llm_server import LLMServerClient
from verl.workers.rollout.replica import TokenOutput

from verl_omni.pipelines.bagel_flow_grpo.agentic_und_gen.serving import (
    _AR_ONLY_SAMPLING_KEYS,
    _force_info_logging,
    fill_und_ar_sampling_params,
)

logger = logging.getLogger(__name__)

_BAGEL_DUAL_ROLE_DEBUG = os.getenv("BAGEL_CORL_DEBUG") == "1"


def _env_float(name: str, default: float) -> float:
    """Read a float knob, treating an empty/unparseable value as ``default``."""
    raw = os.getenv(name)
    if raw is None or not str(raw).strip():
        return default
    try:
        return float(raw)
    except ValueError:
        logger.warning("ignoring non-numeric %s=%r", name, raw)
        return default


_DECODE_TIMEOUT_S = _env_float("BAGEL_CORL_DECODE_TIMEOUT_S", 600.0)
_DECODE_HEARTBEAT_S = _env_float("BAGEL_CORL_DECODE_HEARTBEAT_S", 30.0)
_DECODE_MAX_RECOVERIES = int(_env_float("BAGEL_CORL_DECODE_MAX_RECOVERIES", 1.0))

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


def summarize_prompt_embed_cache_counters(results: Any) -> dict[str, Any] | None:
    """Sum per-stage ``PromptEmbedCache.stats()`` payloads into one counter set."""
    if results is None:
        return None
    if isinstance(results, dict):
        results = [results]
    totals = {"hits": 0, "misses": 0, "bypassed": 0, "size": 0}
    seen = False
    for item in results:
        if not isinstance(item, dict):
            continue
        if "hits" not in item and "misses" not in item:
            continue
        seen = True
        for key in totals:
            try:
                totals[key] += int(item.get(key) or 0)
            except (TypeError, ValueError):
                logger.warning("prompt-embed cache stats: non-integer %s=%r ignored", key, item.get(key))
    if not seen:
        return None
    totals["installed"] = True
    return totals


_STALL_ERROR_MARKERS = (
    "AR decode stalled",
    "engine yielded no terminal output",
    "decode exceeded",
)


def _is_stall_error(exc: BaseException) -> bool:
    """True when ``exc`` is a stall marker raised by our own decode valve."""
    return any(marker in str(exc) for marker in _STALL_ERROR_MARKERS)


class BagelDualRoleLLMServerClient:
    """Routes ``generate`` between a GEN diffusion server pool and a UND AR pool."""

    def __init__(
        self,
        config: DictConfig,
        *,
        gen_client: LLMServerClient,
        und_client: LLMServerClient,
    ) -> None:
        self.config = config
        self.gen_client = gen_client
        self.und_client = und_client
        self._cancelled_decodes: set[asyncio.Task[Any]] = set()
        if _BAGEL_DUAL_ROLE_DEBUG:
            _force_info_logging()

    async def _cancel_decode(self, task: asyncio.Task[Any]) -> None:
        def settled(done):
            self._cancelled_decodes.discard(done)
            if not done.cancelled():
                done.exception()

        self._cancelled_decodes.add(task)
        task.add_done_callback(settled)
        task.cancel()
        await asyncio.wait({task}, timeout=1.0)

    async def _await_decode(self, task: asyncio.Task[Any], *, route: str, request_id: Any, timeout_s: float) -> Any:
        """Await one decode call, logging heartbeats and enforcing ``timeout_s``."""
        t0 = time.perf_counter()
        while True:
            wait_s = _DECODE_HEARTBEAT_S if _DECODE_HEARTBEAT_S > 0 else None
            if timeout_s > 0:
                remaining = max(0.0, timeout_s - (time.perf_counter() - t0))
                wait_s = remaining if wait_s is None else min(wait_s, remaining)
            done, _ = await asyncio.wait({task}, timeout=wait_s)
            if done:
                return task.result()
            elapsed = time.perf_counter() - t0
            if timeout_s > 0 and elapsed >= timeout_s:
                await self._cancel_decode(task)
                raise TimeoutError(f"decode exceeded {timeout_s:.0f}s")
            logger.warning(
                "bagel_dual_role_waiting route=%s request_id=%s elapsed_s=%.0f timeout_s=%.0f",
                route,
                str(request_id)[:48],
                elapsed,
                timeout_s,
            )

    async def generate(
        self,
        request_id: Any,
        *,
        prompt_ids: list[int],
        sampling_params: dict[str, Any],
        image_data: Optional[list[Any]] = None,
        video_data: Optional[list[Any]] = None,
        audio_data: Optional[list[Any]] = None,
        mm_processor_kwargs: Optional[dict[str, Any]] = None,
        **kwargs: Any,
    ) -> TokenOutput | Any:
        """Route one request to the GEN diffusion pool or UND AR pool."""
        params = dict(sampling_params or {})
        is_gen = is_bagel_gen_sampling_params(params)
        params.pop("bagel_role", None)
        if is_gen:
            for key in _AR_ONLY_SAMPLING_KEYS:
                params.pop(key, None)
            client = self.gen_client
        else:
            params = fill_und_ar_sampling_params(params, self.config)
            client = self.und_client
        route = "gen" if is_gen else "und"
        if _BAGEL_DUAL_ROLE_DEBUG:
            logger.info(
                "bagel_dual_role_enter route=%s request_id=%s prompt_len=%d images=%d params=%s",
                route,
                str(request_id)[:48],
                len(prompt_ids or ()),
                len(image_data or ()),
                sorted(params),
            )
        _t0 = time.perf_counter()
        recoveries = 0
        while True:
            task = asyncio.ensure_future(
                client.generate(
                    request_id,
                    prompt_ids=prompt_ids,
                    sampling_params=params,
                    image_data=image_data,
                    video_data=video_data,
                    audio_data=audio_data,
                    mm_processor_kwargs=mm_processor_kwargs,
                    **kwargs,
                )
            )
            try:
                output = await self._await_decode(task, route=route, request_id=request_id, timeout_s=_DECODE_TIMEOUT_S)
                break
            except BaseException as exc:  # noqa: BLE001 — only stall shapes are recovered below
                if isinstance(exc, asyncio.CancelledError):
                    await self._cancel_decode(task)
                    raise
                recoverable = isinstance(exc, asyncio.TimeoutError) or _is_stall_error(exc)
                if not recoverable:
                    raise
                recoveries += 1
                logger.error(
                    "bagel_dual_role_stalled route=%s request_id=%s elapsed_s=%.0f params=%s: %s",
                    route,
                    str(request_id)[:48],
                    time.perf_counter() - _t0,
                    sorted(params),
                    exc,
                )
                if recoveries > _DECODE_MAX_RECOVERIES:
                    raise RuntimeError(
                        f"Bagel Co-RL {route} decode stalled {recoveries} time(s) "
                        f"(watchdog {_DECODE_TIMEOUT_S:.0f}s); request_id={request_id}."
                    ) from exc
                logger.warning(
                    "bagel_dual_role_retry route=%s request_id=%s attempt=%d",
                    route,
                    str(request_id)[:48],
                    recoveries,
                )
        if _BAGEL_DUAL_ROLE_DEBUG:
            logger.info(
                "bagel_dual_role_done route=%s request_id=%s out_tokens=%d stop_reason=%s elapsed_s=%.1f",
                route,
                str(request_id)[:48],
                len(getattr(output, "token_ids", None) or []),
                getattr(output, "stop_reason", None),
                time.perf_counter() - _t0,
            )
        return output

    async def prompt_embed_cache_stats(self, routing_key: str) -> dict[str, Any] | None:
        """Conditioning-cache counters for the GEN replica ``routing_key`` pins to."""
        try:
            server_id, server = await self.gen_client._acquire_server(routing_key)
        except Exception as exc:  # noqa: BLE001 — metrics only
            logger.warning("prompt-embed cache stats: no GEN replica for key %r: %s", routing_key, exc)
            return None
        try:
            results = await server.prompt_embed_cache_stats.remote()
        except Exception as exc:  # noqa: BLE001 — metrics only
            logger.warning("prompt-embed cache stats probe failed on the GEN engine: %s", exc)
            return None
        finally:
            self.gen_client._release_server(server_id, request_id=routing_key)
        return summarize_prompt_embed_cache_counters(results)
