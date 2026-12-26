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

"""CPU tests for HTTP reward retry and session lifetimes."""

import asyncio
from unittest.mock import AsyncMock, call

import pytest

from verl_omni.utils.reward_score.http_transport import SessionManager, retry_request


@pytest.mark.asyncio
@pytest.mark.parametrize(("retries", "waits"), [(0, []), (1, [call(0.25)])])
async def test_exhaustion_preserves_the_last_failure(monkeypatch, retries, waits):
    last_error = TimeoutError("timed out")
    request = AsyncMock(side_effect=[TimeoutError("first")] * retries + [last_error])
    sleep = AsyncMock()
    monkeypatch.setattr(asyncio, "sleep", sleep)

    with pytest.raises(RuntimeError, match=f"Audio scoring failed after {retries + 1} attempts: timed out") as error:
        await retry_request(request, max_retries=retries, retry_backoff=0.25, retry_on=(TimeoutError,), scorer="Audio")

    assert error.value.__cause__ is last_error
    assert request.await_count == retries + 1
    assert sleep.await_args_list == waits


@pytest.mark.asyncio
async def test_cancellation_during_backoff_stops_requests(monkeypatch):
    request = AsyncMock(side_effect=TimeoutError)
    monkeypatch.setattr(asyncio, "sleep", AsyncMock(side_effect=asyncio.CancelledError))

    with pytest.raises(asyncio.CancelledError):
        await retry_request(request, max_retries=2, retry_backoff=0.5, retry_on=(TimeoutError,), scorer="HTTP")
    request.assert_awaited_once()


@pytest.mark.asyncio
async def test_sessions_are_reused_within_one_scorer_and_isolated_between_scorers():
    first, second = SessionManager(), SessionManager()
    try:
        session = await first.get_session()
        other = await second.get_session()
        assert await first.get_session() is session
        assert other is not session

        await session.close()
        reopened = await first.get_session()
        assert not reopened.closed
        await first.close()
        assert reopened.closed
        assert await second.get_session() is other
        assert not other.closed
    finally:
        await first.close()
        await second.close()


def test_loop_change_replaces_and_closes_the_previous_session():
    manager = SessionManager()
    with asyncio.Runner() as original, asyncio.Runner() as current:
        previous = original.run(manager.get_session())
        try:
            replacement = current.run(manager.get_session())
            assert previous.closed
            assert not replacement.closed
            assert current.run(manager.get_session()) is replacement
        finally:
            current.run(manager.close())
