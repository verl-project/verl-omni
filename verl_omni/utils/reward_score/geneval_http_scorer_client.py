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

"""GenEval reward client for Flow-GRPO's detector-based scoring server.

The scorer is adapted from Flow-GRPO (https://github.com/yifan123/flow_grpo, MIT License)
and its GenEval server (https://github.com/yifan123/reward-server). Each GenEval row keeps
its Flow-GRPO metadata as a JSON string in ``reward_model.ground_truth``; see
``examples/flowgrpo_trainer/data_process/sd3_geneval.py``.
"""

import asyncio
import io
import json
import math
import pickle
from typing import NoReturn

import aiohttp
import torch

from verl_omni.utils.reward_score.image_preference_utils import decoded_reward_image


def _parse_geneval_metadata(ground_truth: str) -> dict:
    """Turn the row's ground_truth JSON string back into GenEval metadata."""
    try:
        metadata = json.loads(ground_truth)
    except (TypeError, json.JSONDecodeError) as error:
        raise ValueError(f"GenEval ground_truth is not JSON: {repr(ground_truth)[:80]}") from error
    if not isinstance(metadata, dict):
        raise ValueError("GenEval metadata must be a JSON object")
    for key in ("tag", "prompt"):  # the server reads both directly
        if not isinstance(metadata.get(key), str):
            raise ValueError(f"GenEval metadata needs a string {key!r}")
    include = metadata.get("include")
    if not isinstance(include, list) or not include:
        raise ValueError("GenEval metadata needs a non-empty 'include' list")
    for item in include:
        if not isinstance(item, dict) or not isinstance(item.get("class"), str):
            raise ValueError(f"GenEval include item needs a string 'class': {item!r}")
        count = item.get("count")
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError(f"GenEval include item needs a positive int 'count': {item!r}")
    return metadata


def _image_to_jpeg(solution_image, extra_info: dict | None) -> bytes:
    """Encode the rollout's one decoded image as JPEG, the only format the GenEval server opens."""
    image = decoded_reward_image(solution_image, extra_info, scorer="GenEval")  # an RGB PIL image
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG")  # PIL's default quality (75), same as Flow-GRPO's client
    return buffer.getvalue()


_SESSION: aiohttp.ClientSession | None = None
_SESSION_LOOP: asyncio.AbstractEventLoop | None = None


async def _session() -> aiohttp.ClientSession:
    """Reuse one HTTP session per event loop, like the other HTTP scorer clients."""
    global _SESSION, _SESSION_LOOP
    loop = asyncio.get_running_loop()
    if _SESSION is None or _SESSION.closed or _SESSION_LOOP is not loop:
        if _SESSION is not None and not _SESSION.closed:
            await _SESSION.close()
        _SESSION = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None))
        _SESSION_LOOP = loop
    return _SESSION


async def _post_with_retries(
    server_url: str, payload: bytes, timeout: float, max_retries: int, retry_backoff: float
) -> bytes:
    """POST the pickled request and return the raw response body, retrying failures that may pass next time."""
    last_error = None
    for attempt in range(max_retries + 1):
        try:
            session = await _session()
            request_timeout = aiohttp.ClientTimeout(total=timeout)
            # Following a redirect could send the image to another server and make us unpickle its reply.
            async with session.post(
                server_url, data=payload, timeout=request_timeout, allow_redirects=False
            ) as response:
                body = await response.read()
            if response.status == 200:
                return body
            # The server turns any exception into HTTP 500 with the traceback as text; its tail names the error.
            detail = body.decode(errors="replace")[-300:]
            error = RuntimeError(f"GenEval server returned HTTP {response.status}: {detail}")
            if response.status < 500:
                raise error  # a wrong URL or method fails the same way every time
            last_error = error
        except (TimeoutError, aiohttp.ClientError) as exc:
            last_error = exc
        if attempt < max_retries:
            await asyncio.sleep(retry_backoff * 2**attempt)
    raise RuntimeError(f"GenEval scoring failed after {max_retries + 1} attempts: {last_error}") from last_error


class _GenEvalUnpickler(pickle.Unpickler):
    """GenEval replies need no class or function lookups."""

    def find_class(self, module: str, name: str) -> NoReturn:
        raise pickle.UnpicklingError("Global references are forbidden in GenEval replies")


def _read_geneval_reply(body: bytes) -> tuple[float, float]:
    """Read one image's partial score and strict 0/1 result from the server's pickled reply."""
    try:
        reply = _GenEvalUnpickler(io.BytesIO(body)).load()
    except (pickle.UnpicklingError, EOFError) as error:
        raise RuntimeError("GenEval server reply is not pickled data or contains global references") from error
    if not isinstance(reply, dict):
        raise RuntimeError(f"GenEval server reply must be a dict, got {type(reply).__name__}")
    values = []
    for key in ("scores", "strict_rewards"):  # the partial score to train on, the strict result to log
        items = reply.get(key)
        if not isinstance(items, list) or len(items) != 1:
            raise RuntimeError(f"GenEval server must return one value in {key!r}, got {items!r}")
        try:
            value = float(items[0])
        except (TypeError, ValueError) as error:
            raise RuntimeError(f"GenEval server returned a non-numeric {key!r}: {items[0]!r}") from error
        if not math.isfinite(value):
            raise RuntimeError(f"GenEval server returned a non-finite {key!r}: {value}")
        values.append(value)
    score, strict = values
    if score > 1.0:  # every part of the partial score is at most 1, so their mean is too
        raise RuntimeError(f"GenEval server returned a partial score above 1: {score}")
    if strict not in (0.0, 1.0):
        raise RuntimeError(f"GenEval server returned a strict result other than 0 or 1: {strict}")
    return score, strict


async def compute_score_geneval(
    data_source: str,
    solution_image: torch.Tensor,
    ground_truth: str,
    extra_info: dict,
    server_url: str,
    timeout: float = 120.0,
    max_retries: int = 2,
    retry_backoff: float = 0.5,
    **kwargs,
) -> dict:
    """Score one decoded image with Flow-GRPO's GenEval server.

    ``ground_truth`` holds the row's Flow-GRPO metadata JSON and ``server_url`` comes from the
    scorer's kwargs. Returns the partial score Flow-GRPO trains on as ``score`` and the strict
    0/1 result as ``geneval_strict``.
    """
    del data_source, kwargs
    if timeout <= 0:
        raise ValueError(f"timeout must be positive, got {timeout}")
    if max_retries < 0:
        raise ValueError(f"max_retries must be non-negative, got {max_retries}")
    if retry_backoff < 0:
        raise ValueError(f"retry_backoff must be non-negative, got {retry_backoff}")
    metadata = _parse_geneval_metadata(ground_truth)
    # JPEG encoding is synchronous CPU work; keep it off the reward worker's event loop.
    jpeg = await asyncio.to_thread(_image_to_jpeg, solution_image, extra_info)
    # only_strict skips the server's official GenEval check, which training does not read.
    payload = pickle.dumps({"images": [jpeg], "meta_datas": [metadata], "only_strict": True})
    body = await _post_with_retries(server_url, payload, timeout, max_retries, retry_backoff)
    score, strict = _read_geneval_reply(body)
    return {"score": score, "geneval_strict": strict}
