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

"""End-to-end CPU test for HTTP scorer retries."""

import asyncio
import importlib.util
import pickle
import socket
from pathlib import Path

import pytest
import torch
from aiohttp import web


def _load_client_module():
    module_path = Path(__file__).parents[3] / "verl_omni/utils/reward_score/http_scorer_client.py"
    spec = importlib.util.spec_from_file_location("http_scorer_client_under_test", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


client = _load_client_module()


async def _run_retry_e2e(status):
    if hasattr(client.compute_score, "_session"):
        del client.compute_score._session

    state = {"attempts": 0, "always_fail": False}
    connections = set()

    async def score(request):
        connections.add(request.transport)
        payload = pickle.loads(await request.read())
        assert payload["prompts"] == ["prompt"]
        assert len(payload["images"]) == 1

        state["attempts"] += 1
        if state["always_fail"] or state["attempts"] <= 2:
            body = pickle.dumps({"error": "temporary scorer failure"})
            return web.Response(body=body, status=status)
        return web.Response(body=pickle.dumps({"scores": [0.75]}))

    app = web.Application()
    app.router.add_post("/score", score)
    runner = web.AppRunner(app)
    await runner.setup()
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    site = web.SockSite(runner, sock)
    await site.start()
    server_url = f"http://127.0.0.1:{sock.getsockname()[1]}/score"

    kwargs = {
        "solution_image": torch.zeros(3, 2, 2, dtype=torch.uint8),
        "ground_truth": "prompt",
        "server_url": server_url,
        "max_retries": 2,
        "retry_backoff": 0,
        "extra_info": {"media_kind": "image"},
    }
    try:
        assert await client.compute_score(**kwargs) == {"score": 0.75}
        assert state["attempts"] == 3

        state.update(attempts=0, always_fail=True)
        with pytest.raises(RuntimeError, match="failed after 3 attempts:.*temporary scorer failure"):
            await client.compute_score(**kwargs)
        assert state["attempts"] == 3
        assert len(connections) == 1
    finally:
        session = getattr(client.compute_score, "_session", None)
        if session is not None and not session.closed:
            await session.close()
        await runner.cleanup()


@pytest.mark.parametrize("status", [408, 429, 503])
def test_http_scorer_retry_e2e(status):
    """Verify recovery after two transient failures and failure after retry exhaustion."""
    asyncio.run(_run_retry_e2e(status))


@pytest.mark.asyncio
@pytest.mark.parametrize("metadata", ["absent", None, {}, {"media_kind": "latent"}])
async def test_http_scorer_rejects_undeclared_media_before_http(monkeypatch, metadata):
    from verl_omni.pipelines.rollout_media import ArtifactContractError

    def no_http(*args, **kwargs):
        pytest.fail("Invalid media reached HTTP session creation")

    monkeypatch.setattr(client.aiohttp, "ClientSession", no_http)
    monkeypatch.delattr(client.compute_score, "_session", raising=False)
    kwargs = {} if metadata == "absent" else {"extra_info": metadata}
    with pytest.raises(ArtifactContractError, match="media_kind"):
        await client.compute_score(
            torch.zeros(3, 2, 2, dtype=torch.uint8), "prompt", "http://localhost:19082", **kwargs
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("preview", [None, "latent"])
async def test_http_scorer_rejects_named_latent_before_http(monkeypatch, preview):
    from verl_omni.pipelines.rollout_media import ArtifactContractError, MediaArtifact, MediaSpec

    latent = torch.zeros(3, 2, 2)
    info = {
        "media_artifacts": {"latent": MediaArtifact(MediaSpec("image", "latent", "CHW"), latent)},
        "preview_artifact": preview,
    }

    def no_http(*args, **kwargs):
        pytest.fail("Latent media reached HTTP session creation")

    monkeypatch.setattr(client.aiohttp, "ClientSession", no_http)
    message = "preview artifact" if preview is None else "canonical decoded media"
    with pytest.raises(ArtifactContractError, match=message):
        await client.compute_score(latent, "prompt", "http://localhost:19082", extra_info=info)
