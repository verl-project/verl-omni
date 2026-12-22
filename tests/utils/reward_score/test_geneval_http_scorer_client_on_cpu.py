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

"""CPU tests for the GenEval HTTP scorer client."""

import asyncio
import contextlib
import io
import json
import pickle
import socket

import pytest
import torch
from aiohttp import web
from PIL import Image

from verl_omni.utils.reward_score import geneval_http_scorer_client as client
from verl_omni.utils.reward_score.geneval_http_scorer_client import (
    _parse_geneval_metadata,
    _read_geneval_reply,
    compute_score_geneval,
)

GOOD = {
    "tag": "counting",
    "include": [{"class": "surfboard", "count": 4}],
    "exclude": [{"class": "surfboard", "count": 5}],
    "prompt": "a photo of four surfboards",
}


def _changed(**fields):
    """GOOD as a JSON string with some fields replaced; None removes a field."""
    row = {**GOOD, **fields}
    return json.dumps({key: value for key, value in row.items() if value is not None})


def test_parse_metadata_round_trips_a_flow_grpo_row():
    assert _parse_geneval_metadata(json.dumps(GOOD)) == GOOD


@pytest.mark.parametrize(
    ("ground_truth", "reason"),
    [
        ("a photo of four surfboards", "not JSON"),
        (None, "not JSON"),
        (_changed(tag=None), "'tag'"),
        (_changed(prompt=None), "'prompt'"),
        (_changed(include=[]), "'include'"),
        (_changed(include=[{"class": "cat", "count": 0}]), "'count'"),  # the server divides by count
        (_changed(include=[{"class": "cat", "count": True}]), "'count'"),  # bool is a subclass of int
    ],
)
def test_parse_metadata_rejects_malformed_rows(ground_truth, reason):
    with pytest.raises(ValueError, match=reason):
        _parse_geneval_metadata(ground_truth)


def _reply(score, strict):
    """A pickled reply for one image with every field the GenEval server sends."""
    return pickle.dumps(
        {
            "scores": [score],
            "rewards": [0.0],  # the official check, skipped because the client sends only_strict=True
            "strict_rewards": [strict],
            "group_rewards": {"counting": [0.0]},
            "group_strict_rewards": {"counting": [strict]},
        }
    )


@contextlib.asynccontextmanager
async def _fake_server(handle):
    """Serve ``handle`` at POST / on a free local port, like the GenEval server, and yield its URL."""
    app = web.Application()
    app.router.add_post("/", handle)
    runner = web.AppRunner(app)
    await runner.setup()
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    await web.SockSite(runner, sock).start()
    try:
        yield f"http://127.0.0.1:{sock.getsockname()[1]}"
    finally:
        await runner.cleanup()


async def _score(server_url, **kwargs):
    """Score one blank image the way the reward manager calls the scorer."""
    image = torch.zeros(3, 8, 8, dtype=torch.uint8)
    try:
        return await compute_score_geneval(
            "geneval", image, json.dumps(GOOD), {"media_kind": "image"}, server_url=server_url, **kwargs
        )
    finally:
        # The client keeps one session per event loop; close it on this test's loop.
        if client._SESSION is not None:
            await client._SESSION.close()
        client._SESSION = client._SESSION_LOOP = None


@pytest.mark.asyncio
async def test_compute_score_sends_one_jpeg_and_reads_the_reply():
    requests = []

    async def handle(request):
        requests.append(pickle.loads(await request.read()))
        return web.Response(body=_reply(0.75, 0.0))

    async with _fake_server(handle) as url:
        assert await _score(url) == {"score": 0.75, "geneval_strict": 0.0}
    (request,) = requests
    assert request["meta_datas"] == [GOOD]
    assert request["only_strict"] is True
    (jpeg,) = request["images"]
    assert Image.open(io.BytesIO(jpeg)).format == "JPEG"


@pytest.mark.asyncio
async def test_compute_score_retries_server_errors_then_gives_up():
    state = {"attempts": 0, "failures": 1}

    async def handle(request):
        state["attempts"] += 1
        if state["attempts"] <= state["failures"]:
            # The server answers any exception with HTTP 500 and the traceback as text.
            return web.Response(status=500, text="Traceback (most recent call last): ... CUDA out of memory")
        return web.Response(body=_reply(0.5, 1.0))

    async with _fake_server(handle) as url:
        assert await _score(url, max_retries=2, retry_backoff=0) == {"score": 0.5, "geneval_strict": 1.0}
        assert state["attempts"] == 2

        state.update(attempts=0, failures=99)
        with pytest.raises(RuntimeError, match="failed after 3 attempts.*CUDA out of memory"):
            await _score(url, max_retries=2, retry_backoff=0)
        assert state["attempts"] == 3


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "body", "message"),
    [
        (404, "Not Found", "HTTP 404: Not Found"),
        (408, "Request Timeout", "HTTP 408"),
        (429, "Too Many Requests", "HTTP 429"),
        (200, "bad reply", "not pickled"),
    ],
)
async def test_compute_score_does_not_retry_client_errors_or_malformed_replies(status, body, message):
    attempts = []

    async def handle(request):
        attempts.append(request.path)
        return web.Response(status=status, text=body)

    async with _fake_server(handle) as url:
        with pytest.raises(RuntimeError, match=message):
            await _score(url, max_retries=2, retry_backoff=0)
    assert len(attempts) == 1


@pytest.mark.asyncio
async def test_compute_score_does_not_follow_redirects():
    attempts, redirected = [], []

    async def other_server(request):
        redirected.append(request.path)
        return web.Response(body=_reply(1.0, 1.0))

    async with _fake_server(other_server) as other_url:

        async def handle(request):
            attempts.append(request.path)
            # 307 asks the client to repeat the same POST, image included, at the other server.
            return web.Response(status=307, headers={"Location": other_url})

        async with _fake_server(handle) as url:
            with pytest.raises(RuntimeError, match="HTTP 307"):
                await _score(url, max_retries=2, retry_backoff=0)
    assert len(attempts) == 1  # a redirect fails the same way every time
    assert redirected == []  # the image never reached the other server


@pytest.mark.asyncio
async def test_compute_score_retries_timeouts():
    attempts = []

    async def handle(request):
        attempts.append(request.path)
        await asyncio.sleep(0.5)  # longer than the client's timeout
        return web.Response(body=_reply(1.0, 1.0))

    async with _fake_server(handle) as url:
        with pytest.raises(RuntimeError, match="failed after 2 attempts"):
            await _score(url, timeout=0.05, max_retries=1, retry_backoff=0)
    assert len(attempts) == 2


@pytest.mark.asyncio
async def test_compute_score_retries_a_dead_server_then_fails():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]  # nothing listens here once the socket is closed
    with pytest.raises(RuntimeError, match="failed after 2 attempts"):
        await _score(f"http://127.0.0.1:{port}", max_retries=1, retry_backoff=0)


@pytest.mark.parametrize(
    ("body", "reason"),
    [
        (b"<html>502 Bad Gateway</html>", "not pickled"),  # e.g. a proxy page instead of the server's reply
        (b"", "not pickled"),
        (pickle.dumps([0.5]), "must be a dict"),
        (pickle.dumps({"scores": [0.5]}), "'strict_rewards'"),
        (pickle.dumps({"scores": [0.5, 0.25], "strict_rewards": [0.0, 1.0]}), "one value in 'scores'"),
        (pickle.dumps({"scores": ["high"], "strict_rewards": [0.0]}), "non-numeric"),
        (pickle.dumps({"scores": [float("nan")], "strict_rewards": [0.0]}), "non-finite"),
        (pickle.dumps({"scores": [1.5], "strict_rewards": [1.0]}), "above 1"),
        (pickle.dumps({"scores": [0.5], "strict_rewards": [0.5]}), "other than 0 or 1"),
    ],
)
def test_read_reply_rejects_malformed_bodies(body, reason):
    with pytest.raises(RuntimeError, match=reason):
        _read_geneval_reply(body)


@pytest.mark.parametrize("reference", [len, range])
def test_read_reply_rejects_globals_in_unused_fields(reference):
    body = pickle.dumps({"scores": [0.5], "strict_rewards": [0.0], "extra": reference})
    with pytest.raises(RuntimeError, match="global reference"):
        _read_geneval_reply(body)


def test_read_reply_keeps_negative_partial_scores():
    # Finding 5 of 2 requested objects scores 1 - |2 - 5| / 2 = -0.5; Flow-GRPO trains on it unchanged.
    assert _read_geneval_reply(_reply(-0.5, 0.0)) == (-0.5, 0.0)


def test_read_reply_keeps_perfect_scores():
    # The upper bounds are inclusive: a perfect image scores 1.0 on both values.
    assert _read_geneval_reply(_reply(1.0, 1.0)) == (1.0, 1.0)
