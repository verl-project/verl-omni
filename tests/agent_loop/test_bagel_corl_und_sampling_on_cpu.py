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
"""CPU regression: the UND AR lane must never decode with the engine's raw defaults."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from omegaconf import OmegaConf
from verl.workers.rollout.llm_server import LLMServerClient, LLMServerManager

from verl_omni.pipelines.bagel_flow_grpo.agentic_und_gen.dual_role_llm_server import BagelDualRoleLLMServerClient
from verl_omni.pipelines.bagel_flow_grpo.agentic_und_gen.serving import (
    UND_AR_SAMPLING_FALLBACK,
    UNTRAINED_AR_SAMPLING,
    config_sampling_value,
    fill_und_ar_sampling_params,
)

AS_TRAINED = dict(UNTRAINED_AR_SAMPLING)

AR_KNOBS = tuple(UND_AR_SAMPLING_FALLBACK)

GENERIC_WORKER_PARAMS = {
    "temperature": 0.7,
    "top_p": 0.9,
    "top_k": 50,
    "repetition_penalty": 1.0,
    "logprobs": 0,
}


@pytest.mark.parametrize("config", [None, OmegaConf.create({})], ids=["none", "empty"])
def test_omitted_knobs_get_the_mitigated_fallback(config):
    """A caller that sends nothing must still not land on the as-trained defaults."""
    filled = fill_und_ar_sampling_params({}, config)
    for name, expected in UND_AR_SAMPLING_FALLBACK.items():
        assert filled[name] == expected, f"{name} not filled from the fallback"
    assert filled != AS_TRAINED, "the fallback must not be the engine's untruncated defaults"


def test_the_generic_ar_worker_repetition_penalty_is_replaced():
    """The regression, exactly: the base worker's hardcoded ``repetition_penalty=1.0``."""
    filled = fill_und_ar_sampling_params(dict(GENERIC_WORKER_PARAMS), OmegaConf.create({"repetition_penalty": 1.05}))
    assert filled["repetition_penalty"] == 1.05, "the hardcoded 1.0 must not survive onto the UND route"
    assert filled["temperature"] == 0.7, "the config's own AR values must be left alone"
    assert filled["logprobs"] == 0, "non-AR keys must pass through untouched"


@pytest.mark.parametrize("name", sorted(UNTRAINED_AR_SAMPLING))
def test_untruncated_values_are_treated_as_unset(name):
    """Each untruncated default is the collapse, not a preference, so all four are replaced."""
    filled = fill_und_ar_sampling_params({name: UNTRAINED_AR_SAMPLING[name]}, OmegaConf.create({}))
    assert filled[name] == UND_AR_SAMPLING_FALLBACK[name]
    assert filled[name] != UNTRAINED_AR_SAMPLING[name]


def test_config_values_win_over_the_fallback():
    """``ROLLOUT_*`` / deploy-config values are the source of truth when present."""
    config = OmegaConf.create({"temperature": 0.9, "top_p": 0.95, "top_k": 8, "repetition_penalty": 1.02})
    filled = fill_und_ar_sampling_params(
        {"temperature": 1.0, "top_p": 1.0, "top_k": -1, "repetition_penalty": 1.0}, config
    )
    assert filled == {"temperature": 0.9, "top_p": 0.95, "top_k": 8, "repetition_penalty": 1.02}


def test_deliberate_caller_values_are_preserved():
    """A value that is *not* an untruncated default was chosen by someone; keep it."""
    sent = {
        "temperature": 0.2,
        "top_p": 0.85,
        "top_k": 8,
        "repetition_penalty": 1.2,
        "max_tokens": 64,
        "logprobs": None,
    }
    filled = fill_und_ar_sampling_params(dict(sent), OmegaConf.create({"temperature": 0.9}))
    assert filled["temperature"] == 0.2, "an explicit temperature must not be overwritten by config"
    assert filled["top_p"] == 0.85
    assert filled["top_k"] == 8
    assert filled["repetition_penalty"] == 1.2
    assert filled["max_tokens"] == 64, "non-AR keys must pass through untouched"
    assert filled["logprobs"] is None


def test_partial_caller_values_only_fill_the_gaps():
    """The realistic failure: the caller sent the diffusion knobs and no AR ones at all."""
    gen_only = {"num_inference_steps": 50, "noise_level": 0.7, "sde_window_size": 2}
    filled = fill_und_ar_sampling_params(dict(gen_only), OmegaConf.create({"top_k": 50}))
    assert all(name in filled for name in AR_KNOBS), "every AR knob must be present on the UND route"
    assert filled["num_inference_steps"] == 50, "GEN keys are stripped elsewhere, not here"


@pytest.mark.parametrize(
    "config",
    [
        OmegaConf.create({"actor_rollout_ref": {"rollout": {"temperature": 0.7}}}),
        OmegaConf.create({"rollout": {"temperature": 0.7}}),
        {"temperature": 0.7},
    ],
    ids=["trainer-config", "rollout-section", "plain-dict"],
)
def test_config_probe_reads_every_config_shape(config):
    """The probe must not assume one shape: the call site passes the *trainer* config."""
    assert config_sampling_value(config, "temperature") == 0.7


def test_config_probe_prefers_the_rollout_section_the_ar_engine_was_launched_with():
    """``actor_rollout_ref.rollout`` is what decides the decode, so it outranks the root."""
    config = OmegaConf.create(
        {
            "temperature": 1.0,
            "actor_rollout_ref": {"rollout": {"temperature": 0.7}},
            "rollout": {"temperature": 0.9},
        }
    )
    assert config_sampling_value(config, "temperature") == 0.7


def test_config_probe_returns_none_when_absent():
    """An absent knob must fall back, not raise, so a config probe can never fail a rollout."""
    assert config_sampling_value(OmegaConf.create({"temperature": 0.7}), "top_k") is None
    assert config_sampling_value(OmegaConf.create({"actor_rollout_ref": {"rollout": {}}}), "top_k") is None
    assert config_sampling_value(None, "temperature") is None


def test_rollout_defaults_and_explicit_validation():
    assert fill_und_ar_sampling_params({}, UNTRAINED_AR_SAMPLING) == UND_AR_SAMPLING_FALLBACK
    for flag in ({"temperature": 0}, {"validate": True}, {"do_sample": False}):
        params = dict(flag, top_p=1.0, top_k=-1)
        filled = fill_und_ar_sampling_params(params.copy(), {"top_p": 0.9, "top_k": 8})
        assert all(filled[k] == v for k, v in params.items())


@pytest.fixture
def pools():
    config = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "rollout": {
                    "calculate_log_probs": True,
                    "pipeline": {"num_inference_steps": 10},
                    "algo": {"noise_level": 0.7, "sde_window_size": 2},
                }
            }
        }
    )

    def pool(name):
        server = Mock()
        server.generate.remote = AsyncMock(return_value=SimpleNamespace(extra_fields={"global_steps": 7}))
        server.abort_request.remote = AsyncMock(return_value={"aborted": True})
        lb = Mock()
        lb.require_acquire_fields.remote = AsyncMock(return_value=[])
        lb.require_release_fields.remote = AsyncMock(return_value=["request_id"])
        lb.acquire_server.remote = AsyncMock(return_value=(name, server))
        lb.release_server.remote = Mock()
        return lb, server

    gen, image = pool("gen")
    und, text = pool("und")
    client = LLMServerManager.build_client(
        gen, config, client_cls=BagelDualRoleLLMServerClient, und_client=LLMServerClient(config, und)
    )
    return client, gen, image, und, text


@pytest.mark.asyncio
async def test_manager_routes_and_observes_versions(pools):
    client, gen, image, und, text = pools
    output = await client.generate("image", prompt_ids=[1], sampling_params={"bagel_role": "gen", "top_k": 3})
    params = image.generate.remote.await_args.kwargs["sampling_params"]
    assert params["num_inference_steps"] == 10 and params["noise_level"] == 0.7
    assert "bagel_role" not in params and "top_k" not in params
    assert output.extra_fields["rollout_replica_id"] == "gen"
    assert output.extra_fields["rollout_policy_version"] == 7
    assert output.extra_fields["serving_provenance_verified"] is True
    gen.release_server.remote.assert_called_once()
    text.generate.remote.return_value.extra_fields["max_global_steps"] = 8
    with pytest.raises(ValueError, match="version"):
        await client.generate("text", prompt_ids=[1], sampling_params={})
    assert text.generate.remote.await_args.kwargs["sampling_params"] == UND_AR_SAMPLING_FALLBACK
    und.release_server.remote.assert_called_once_with(server_id="und", request_id="text")


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [True, False])
async def test_abort_and_release_before_retry(pools, cancel):
    client, _, _, und, server = pools
    started = asyncio.Event()

    async def decode(**kwargs):
        if started.is_set():
            und.release_server.remote.assert_called_once_with(server_id="und", request_id="text")
            return SimpleNamespace(extra_fields={"global_steps": 8})
        started.set()
        await asyncio.Event().wait()

    server.generate.remote.side_effect = decode
    if not cancel:
        client.request_timeout_s = 0.05
    task = asyncio.create_task(client.generate("text", prompt_ids=[1], sampling_params={}))
    await asyncio.wait_for(started.wait(), timeout=2)
    if cancel:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        await task
    server.abort_request.remote.assert_awaited_once_with(server.generate.remote.await_args_list[0].kwargs["request_id"])
    assert und.release_server.remote.call_count == server.generate.remote.await_count == (1 if cancel else 2)


@pytest.mark.asyncio
async def test_und_consumes_validation_flags(pools):
    client, _, _, _, server = pools
    params = dict(validate=True, do_sample=False, ar_logprobs=False, top_k=-1, top_p=1.0, logprobs=True)
    await client.generate("text", prompt_ids=[1], sampling_params=params)
    sent = server.generate.remote.await_args.kwargs["sampling_params"]
    assert not {"validate", "do_sample", "ar_logprobs"}.intersection(sent)
    assert sent["logprobs"] is True and sent["top_k"] == -1 and sent["top_p"] == 1.0


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [TimeoutError, asyncio.CancelledError])
@pytest.mark.parametrize("abort", ["error", "stall", "rejected"])
async def test_failed_abort_preserves_decode_error(pools, failure, abort):
    client, _, _, und, server = pools
    client.abort_timeout_s = 0.02
    server.generate.remote.side_effect = failure("decode")

    async def abort_request(request_id):
        if abort == "error":
            raise RuntimeError("unreachable")
        if abort == "stall":
            await asyncio.Event().wait()
        return {"aborted": False}

    server.abort_request.remote.side_effect = abort_request
    with pytest.raises(failure, match="decode"):
        await asyncio.wait_for(client.generate("text", prompt_ids=[1], sampling_params={}), timeout=2)
    server.generate.remote.assert_awaited_once()
    server.abort_request.remote.assert_awaited_once()
    und.release_server.remote.assert_called_once_with(server_id="und", request_id="text")
