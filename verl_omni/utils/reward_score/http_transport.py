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

"""HTTP helpers for remote reward scorers."""

import asyncio
from collections.abc import Awaitable, Callable
from typing import TypeVar

T = TypeVar("T")


class RetryableHTTPError(RuntimeError):
    """A failure the scorer has classified as transient."""


def is_transient_status(status: int) -> bool:
    """HTTP statuses retried by the generic image and audio scorers."""
    return status in {408, 429} or 500 <= status < 600


async def retry_request(
    request: Callable[[], Awaitable[T]],
    max_retries: int,
    retry_backoff: float,
    retry_on: tuple[type[Exception], ...],
    scorer: str,
) -> T:
    """Call request afresh for each attempt, backing off only on errors selected by the scorer."""
    last_error = None

    for attempt in range(max_retries + 1):
        try:
            return await request()
        except retry_on as exc:
            last_error = exc

        if attempt < max_retries:
            await asyncio.sleep(retry_backoff * 2**attempt)

    raise RuntimeError(f"{scorer} scoring failed after {max_retries + 1} attempts: {last_error}") from last_error
