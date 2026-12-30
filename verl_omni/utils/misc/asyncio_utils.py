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
"""Asyncio primitives shared across the reward loop."""

from __future__ import annotations

import asyncio
from typing import Any

__all__ = ["await_owned", "settle_owned"]


async def settle_owned(awaitable: Any) -> tuple[Any, BaseException | None, asyncio.CancelledError | None]:
    """Wait for completion and return the result, task error and first caller cancellation."""
    task = asyncio.ensure_future(awaitable)
    cancellation = None
    while not task.done():
        try:
            await asyncio.wait((task,))
        except asyncio.CancelledError as exc:
            if cancellation is None:
                cancellation = exc
    try:
        return task.result(), None, cancellation
    except BaseException as exc:
        return None, exc, cancellation


async def await_owned(awaitable: Any, *, propagate: type[BaseException] | tuple[type[BaseException], ...] = ()) -> Any:
    """Finish the operation before reporting cancellation. Errors in ``propagate`` take priority."""
    result, error, cancellation = await settle_owned(awaitable)
    if cancellation is not None and not isinstance(error, propagate):
        raise asyncio.CancelledError
    if error is not None:
        raise error
    return result
