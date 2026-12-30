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
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from verl.protocol import DataProto

from verl_omni.pipelines.rollout_media import ArtifactContractError, MediaArtifact, MediaSpec, artifact_fields
from verl_omni.reward_loop.reward_manager.multi import MultiVisualRewardManager
from verl_omni.reward_loop.streaming import create_async_reward_client, merge_reward_outputs
from verl_omni.utils.misc.config import validate_config
from verl_omni.workers.config.reward import StreamingRewardConfig, get_streaming_reward_config, streaming_reward_enabled

MODELS = {"quality": {"backend": "native", "offload": False}}
JPEG = {"path": "pkg://verl_omni.utils.reward_score.jpeg_compressibility", "name": "compute_score", "weight": 0.3}


def _config(*, named=True, **streaming):
    return OmegaConf.create(
        {
            "trainer": {"resume_mode": "disable", "use_v1": True, "v1": {"trainer_mode": "sync"}},
            "transfer_queue": {"enable": True},
            "reward": {
                "streaming": streaming,
                "models": MODELS if named else {},
                "reward_model": {"enable": False, "enable_resource_pool": True},
            },
        }
    )


def _sample(index=0):
    return DataProto.from_dict(tensors={"responses": torch.tensor([[index]])})


def _worker(fn):
    async def batch(data):
        return [await fn(data)]

    return SimpleNamespace(compute_score_batch=SimpleNamespace(remote=lambda data: asyncio.create_task(batch(data))))


async def _score(client, data):
    async with client.sample_slot():
        return await client.compute_score(data)


@pytest.mark.parametrize(
    ("settings", "named", "error"),
    [
        ({"enabled": "true"}, True, "enabled"),
        ({"max_inflight": 0}, True, "max_inflight"),
        ({"max_inflight": True}, True, "max_inflight"),
        ({"max_inflight": 1.5}, True, "max_inflight"),
        ({"timeout": 0}, True, "timeout"),
        ({"timeout": True}, True, "timeout"),
        ({"timeout": float("inf")}, True, "timeout"),
        ({"timeout": float("nan")}, True, "timeout"),
        ({"extra_fields": "audio"}, True, "extra_fields"),
        ({"extra_fields": [""]}, True, "extra_fields"),
        ({"extra_fields": ["audio", "audio"]}, True, "extra_fields"),
        ({"extra_fields": [1]}, True, "extra_fields"),
        ({"extra_fields": [["audio"]]}, True, "extra_fields"),
        ({"prefer_local_workers": 1}, True, "prefer_local_workers.*boolean"),
        ({"prefer_local_workers": "true"}, True, "prefer_local_workers.*boolean"),
        ({"prefer_local_workers": True, "enabled": False}, True, "requires named reward streaming"),
        ({"prefer_local_workers": True}, False, "requires named reward.models"),
        ({"prefer_local_workers": True}, True, None),
        ({"enabled": True}, False, "named reward.models"),
        ({}, True, None),
        ({"enabled": None}, True, None),
        ({"enabled": False}, True, None),
        ({"enabled": True}, True, None),
    ],
)
def test_streaming_config(settings, named, error):
    config = _config(named=named, **settings)
    if error:
        with pytest.raises((ValueError, TypeError), match=error):
            streaming_reward_enabled(config)
    else:
        assert streaming_reward_enabled(config) is (settings.get("enabled") is not False)


@pytest.mark.parametrize("convert", [dict, OmegaConf.create, lambda value: StreamingRewardConfig(**value)])
def test_streaming_settings_without_target(convert):
    value = convert({"enabled": True, "max_inflight": 3, "timeout": 2})
    config = get_streaming_reward_config({"reward": {"streaming": value}})
    assert (config.enabled, config.max_inflight, config.timeout) == (True, 3, 2)
    if isinstance(value, StreamingRewardConfig):
        assert config is value


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        ("trainer.use_v1", False, "V1 synchronous"),
        ("trainer.v1.trainer_mode", "separate_async", "V1 synchronous"),
        ("trainer.v1.trainer_mode", "colocate_async", "V1 synchronous"),
        ("trainer.v1.trainer_mode", "omni_sync", "V1 synchronous"),
        ("algorithm.trainer_type", "direct_preference", "trainer_type=policy_gradient"),
        ("reward.aggregation", "preserve_components", "aggregation=weighted_sum"),
        ("reward.models.quality.backend", "unknown", "native or engine"),
        ("reward.models.quality.placement.resource", "cpu", "accelerator placement"),
        ("reward.models.quality.placement.replica_groups", [[0, 1]], "Native FSDP does not support streaming"),
        ("reward.reward_model.enable_resource_pool", False, "enable_resource_pool=true"),
        ("reward.models.quality.offload", True, "offload=false"),
    ],
)
def test_unsupported_streaming(path, value, message):
    config = _config(enabled=True)
    OmegaConf.update(config, path, value)
    with pytest.raises(ValueError, match=message):
        validate_config(OmegaConf.to_container(config) if path == "trainer.use_v1" else config)
    config.reward.streaming.enabled = None
    assert not streaming_reward_enabled(config)


@pytest.mark.parametrize(
    "path", ["actor_rollout_ref.rollout.agent.agent_loop_manager_class", "omni_skip.reward.enable"]
)
def test_auto_preserves_driver_reward_consumers(path):
    config = _config()
    OmegaConf.update(config, path, "custom.Manager" if path.endswith("class") else True)
    assert not streaming_reward_enabled(config)


@pytest.mark.parametrize("separate", [True, False])
@pytest.mark.parametrize("enabled", [None, False])
def test_legacy_streaming_ignores_named_switch(separate, enabled):
    config = _config(named=False, enabled=enabled)
    config.reward.reward_model.enable_resource_pool = separate
    assert streaming_reward_enabled(config)
    config.reward.reward_model.enable = True
    assert streaming_reward_enabled(config) is separate


@pytest.mark.parametrize(
    ("launcher", "backend", "message"),
    [
        ("v1", "unknown", "native or engine"),
        ("v0", "native", "V1 synchronous"),
        ("omni", "native", "Omni entrypoint"),
    ],
)
def test_launchers_reject_before_ray(monkeypatch, launcher, backend, message):
    from verl_omni.trainer import main_diffusion, main_diffusion_v1, main_omni

    config = _config(enabled=True)
    config.reward.models.quality.backend = backend
    monkeypatch.setattr(main_diffusion_v1.ray, "is_initialized", lambda: pytest.fail("Ray must not start"))
    launch = {"v0": main_diffusion.run_diffusion, "v1": main_diffusion_v1.run_diffusion_v1, "omni": main_omni.run_omni}
    with pytest.raises(ValueError, match=message):
        launch[launcher](config)


@pytest.mark.parametrize(
    ("enabled", "named", "missing"),
    [
        (True, True, "diffusion_base"),
        (True, True, "create"),
        (True, True, "raise_if_reward_failed"),
        (True, True, None),
        (False, True, "diffusion_base"),
        (False, False, "diffusion_base"),
    ],
)
def test_custom_manager_and_scorer_config(monkeypatch, enabled, named, missing):
    from verl_omni.agent_loop.diffusion_agent_loop_tq import DiffusionAgentLoopManagerTQ
    from verl_omni.trainer import main_diffusion_v1

    overrides = {missing: None} if missing else {}
    manager = (
        object if missing == "diffusion_base" else type("CustomManager", (DiffusionAgentLoopManagerTQ,), overrides)
    )
    config = _config(named=named, enabled=enabled)
    config.reward.reward_manager = {
        "name": "MultiVisualRewardManager",
        "source": "importlib",
        "module": {"path": "pkg://verl_omni.reward_loop.reward_manager"},
    }
    config.reward.scorers = {"jpeg": {**JPEG, "kwargs": {}}}
    OmegaConf.update(config, "actor_rollout_ref.rollout.agent.agent_loop_manager_class", "custom.Manager")
    monkeypatch.setattr(main_diffusion_v1, "load_class_from_fqn", lambda *_: manager)

    def check(normalized):
        assert normalized.reward.reward_functions.jpeg.weight == 0.3
        assert streaming_reward_enabled(normalized) == (enabled or not named)
        raise RuntimeError("validated config")

    monkeypatch.setattr(main_diffusion_v1, "enable_rl_insight", check)
    monkeypatch.setattr(main_diffusion_v1.ray, "is_initialized", lambda: pytest.fail("Ray must not start"))
    error = (
        (ValueError, "DiffusionAgentLoopManagerTQ.*callable")
        if enabled and missing
        else (RuntimeError, "validated config")
    )
    with pytest.raises(error[0], match=error[1]):
        main_diffusion_v1.run_diffusion_v1(config)


@pytest.mark.parametrize("engine", ["vllm", "sglang", "vllm_omni", "???"])
@pytest.mark.parametrize("mixed", [False, True])
def test_engine_streaming_requires_compatible_resident_groups(engine, mixed):
    config = _config(named=mixed)
    config.reward.reward_model.rollout = {"name": engine}
    config.reward.models.judge = {"backend": "engine", "offload": False}
    assert streaming_reward_enabled(config) is (engine != "vllm_omni")
    config.reward.models.judge.rollout = {"name": "???"}
    assert streaming_reward_enabled(config) is (engine != "vllm_omni")
    assert streaming_reward_enabled(OmegaConf.to_container(config)) is (engine != "vllm_omni")
    config.reward.streaming.enabled = True
    if engine == "vllm_omni":
        with pytest.raises(ValueError, match="vllm or sglang"):
            streaming_reward_enabled(config)
    config.reward.models.judge.rollout = {"name": "sglang"}
    assert streaming_reward_enabled(config)
    config.reward.streaming.enabled = False
    assert not streaming_reward_enabled(config)
    config.reward.streaming.enabled = None
    if mixed:
        config.reward.models.quality.offload = True
        assert not streaming_reward_enabled(config)
        config.reward.models.quality.offload = False
    del config.reward.models.judge.offload
    assert not streaming_reward_enabled(config)
    config.reward.models.judge.offload = True
    assert not streaming_reward_enabled(config)
    config.reward.streaming.enabled = True
    with pytest.raises(ValueError, match="offload=false"):
        streaming_reward_enabled(config)


@pytest.mark.parametrize("engine", ["vllm", "sglang"])
def test_named_engine_uses_managed_router_and_matches_batch(monkeypatch, engine):
    from verl_omni.reward_loop import reward_loop, reward_model
    from verl_omni.reward_loop.reward_manager import multi
    from verl_omni.reward_loop.reward_model_executor import build_engine_reward_executors

    config = _config(named=False)
    config.actor_rollout_ref = {"rollout": {"pipeline": {}}}
    config.reward.num_workers = 1
    config.reward.reward_model.rollout = {"response_length": 128}
    config.reward.models.judge = {
        "backend": "engine",
        "model_path": "judge-model",
        "offload": False,
        "rollout": {"name": engine, "response_length": 17},
    }
    config.reward.reward_functions = {
        "ocr": dict(
            path="test", name="judge", model="judge", required=True, weight=0.75, use_rollout_sampling_params=True
        ),
        "rule": dict(path="test", name="rule", weight=0.25, required=True),
    }
    calls = []

    async def judge(reward_router_address, model_name, sampling_params, ground_truth):
        calls.append((reward_router_address, model_name, sampling_params, ground_truth))
        return {"score": 2.0, "raw": 3.0}

    async def rule():
        return 1.0

    def workers(self, group_config, specs, name_prefix):
        async def score(sample):
            manager = MultiVisualRewardManager(group_config, tokenizer=None, compute_score=None)
            manager.set_reward_executors(build_engine_reward_executors(specs), {})
            return await manager.run_single(sample)

        return [_worker(score)]

    server = Mock()
    server.get_router_address.return_value = "judge-router"
    factory = Mock(return_value=server)
    monkeypatch.setattr(reward_model, "RewardModelManager", factory)
    monkeypatch.setattr(reward_model, "split_resource_pool", lambda pool, sizes: ["judge-pool"])
    monkeypatch.setattr(reward_loop, "resolve_reward_manager_cls", lambda _: MultiVisualRewardManager)
    monkeypatch.setattr(reward_loop.OmniRewardLoopManager, "_create_node_affinity_workers", workers)
    monkeypatch.setattr(multi, "load_extern_object", lambda path, name: rule if name == "rule" else judge)
    owner = reward_loop.OmniRewardLoopManager(config, rm_resource_pool=SimpleNamespace(world_size=1))
    deployment, pool = factory.call_args.args
    assert pool == "judge-pool" and deployment.rollout.name == engine
    assert not deployment.rollout.free_cache_engine and not deployment.rollout.enable_sleep_mode
    assert set(owner.reward_loop_worker_handles) == {"shared"}
    sample = DataProto.from_dict(
        tensors={"responses": torch.zeros(1, 3, 2, 2, dtype=torch.uint8)},
        non_tensors={"data_source": ["test"], "reward_model": [{"ground_truth": "abc"}], "media_kind": ["image"]},
    )

    async def compare():
        client = create_async_reward_client(owner.reward_loop_worker_handles, get_streaming_reward_config(config))
        try:
            streamed = await _score(client, sample)
            batch = await owner.async_compute_rm_score(sample)
            assert streamed["reward_score"] == batch.batch["rm_scores"].item() == 1.75
            assert streamed["reward_extra_info"] == {key: value[0] for key, value in batch.non_tensor_batch.items()}
        finally:
            await client.close()
            await owner.multi_reward_model_manager.close_native_models()

    asyncio.run(compare())
    assert calls == [("judge-router", "judge-model", {"max_tokens": 17}, "abc")] * 2
    factory.assert_called_once()
    server.wake_up.assert_not_called()
    server.sleep.assert_not_called()


@pytest.mark.parametrize("mode", ["disabled", "named", "legacy", "wake_failure", "double_failure"])
def test_manager_handles_and_wake_rollback(monkeypatch, mode):
    from verl_omni.reward_loop import reward_loop

    wake = RuntimeError("wake failed")
    close = RuntimeError("close failed")
    config = _config(named=mode != "legacy", enabled=mode not in {"legacy", "disabled"})
    config.reward.reward_functions = {"jpeg": JPEG}
    model_manager = SimpleNamespace(
        models=config.reward.models,
        wake_up=AsyncMock(side_effect=wake if mode.endswith("failure") else None),
        close_native_models=AsyncMock(side_effect=close if mode == "double_failure" else None),
    )
    workers = [object()]
    monkeypatch.setattr(reward_loop, "MultiRewardModelManager", lambda *a, **kw: model_manager)
    monkeypatch.setattr(reward_loop, "resolve_reward_manager_cls", lambda _: MultiVisualRewardManager)
    monkeypatch.setattr(reward_loop.ray, "remote", Mock())
    monkeypatch.setattr(
        reward_loop.OmniRewardLoopManager,
        "_init_reward_loop_workers",
        lambda self: setattr(self, "_reward_worker_groups", {"quality": workers}),
    )

    def init_legacy(self, config, **kwargs):
        self.config, self.reward_loop_workers = config, workers

    monkeypatch.setattr(reward_loop.RewardLoopManager, "__init__", init_legacy)
    if mode.endswith("failure"):
        with pytest.raises(BaseExceptionGroup if mode == "double_failure" else RuntimeError) as caught:
            reward_loop.OmniRewardLoopManager(config)
        assert (list(caught.value.exceptions) if mode == "double_failure" else [caught.value]) == (
            [wake, close] if mode == "double_failure" else [wake]
        )
        model_manager.close_native_models.assert_awaited_once_with()
    else:
        manager = reward_loop.OmniRewardLoopManager(config)
        assert (
            manager.reward_loop_worker_handles
            == {"disabled": None, "named": {"quality": tuple(workers)}, "legacy": workers}[mode]
        )
        model_manager.close_native_models.assert_not_awaited()
    assert model_manager.wake_up.await_count == int(config.reward.streaming.enabled)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("primary", "preview", "keys"),
    [
        ("image", "image", None),
        ("latent", "image", ["keep"]),
        ("latent", None, []),
        ("latent", "absent", []),
        ("latent", "missing_tensor", []),
    ],
)
async def test_named_payload_projection_and_batch_parity(primary, preview, keys):
    artifacts = {
        "image": MediaArtifact(MediaSpec("image", "decoded", "CHW"), torch.zeros(3, 4, 4, dtype=torch.uint8)),
        "latent": MediaArtifact(MediaSpec("image", "latent", "CHW"), torch.ones(16, 2, 2)),
    }
    fields = artifact_fields(artifacts, primary, preview if preview in artifacts else None)
    fields.update(
        audio=torch.ones(1, 12),
        audio_sample_rate=16_000,
        audio_layout="CT",
        img_shapes=[(1, 4, 4)],
        keep="scorer metadata",
        trajectory=torch.ones(8),
    )
    if preview in {"absent", "missing_tensor"}:
        fields["preview_artifact"] = "image" if preview == "missing_tensor" else "absent"
        if preview == "missing_tensor":
            del fields["media_artifact__image"]
    responses = artifacts[primary].data.unsqueeze(0)
    metadata = dict(
        data_source=["test"],
        reward_model=[{"ground_truth": "prompt"}],
        tool_extra_fields=[fields],
        extra_info=[{"index": 7}],
    )
    data = DataProto.from_dict(tensors={"responses": responses}, non_tensors=metadata, meta_info={"validate": True})
    config = _config()
    config.actor_rollout_ref = {"rollout": {"pipeline": {"output_type": "pt"}}}
    config.reward.reward_model.rollout = {}
    config.reward.reward_functions = {"jpeg": {**JPEG, "required": False}}
    manager = MultiVisualRewardManager(config, tokenizer=None, compute_score=None)

    async def score(projected):
        received = projected.non_tensor_batch["tool_extra_fields"][0]
        dropped = {"keep", "trajectory"} - set(keys) if keys is not None else set()
        assert set(received) == set(fields) - dropped
        for key in ("preview_artifact", "audio", "audio_layout", "audio_sample_rate"):
            assert received[key] is fields[key]
        assert projected.non_tensor_batch["extra_info"][0] == {"index": 7}
        assert projected.meta_info == data.meta_info
        torch.testing.assert_close(projected.batch["responses"], data.batch["responses"])
        return await manager.run_single(projected)

    client = create_async_reward_client({"jpeg": (_worker(score),)}, StreamingRewardConfig(extra_fields=keys))
    if preview in {None, "absent", "missing_tensor"}:
        with pytest.raises(ArtifactContractError) as batch_error:
            await manager.run_single(data)
        with pytest.raises(ArtifactContractError) as streaming_error:
            await _score(client, data)
        assert str(streaming_error.value) == str(batch_error.value)
    else:
        assert await _score(client, data) == await manager.run_single(data)
    assert data.non_tensor_batch["tool_extra_fields"][0] is fields and "trajectory" in fields
    await client.close()


@pytest.mark.asyncio
async def test_group_fanout_and_merge():
    calls = {"a": [], "b": []}

    async def score(group, data):
        index = data.batch["responses"].item()
        assert data.non_tensor_batch["uid"].item() == f"sample-{index}"
        assert data.meta_info == {"validate": True}
        calls[group].append(index)
        if group == "a":
            return {"reward_score": index + 1, "reward_extra_info": {"reward/a": index + 1, "reward/combined": 9}}
        return {"reward_score": -0.5}

    client = create_async_reward_client(
        {key: tuple(_worker(lambda data, key=key: score(key, data)) for _ in range(2)) for key in calls},
        StreamingRewardConfig(max_inflight=2),
    )
    samples = [_sample(i) for i in range(3)]
    for i, data in enumerate(samples):
        data.non_tensor_batch["uid"] = np.array([f"sample-{i}"])
        data.meta_info["validate"] = True
    with pytest.raises(ValueError, match="require one sample"):
        await _score(client, DataProto.concat(samples))
    assert calls == {"a": [], "b": []}
    results = await asyncio.gather(*(_score(client, data) for data in samples))
    assert calls == {"a": [0, 1, 2], "b": [0, 1, 2]}
    for i, result in enumerate(results):
        assert result == {"reward_score": i + 0.5, "reward_extra_info": {"reward/a": i + 1, "reward/combined": i + 0.5}}
    with pytest.raises(ValueError, match="Duplicate"):
        merge_reward_outputs([results[0]] * 2)


@pytest.mark.asyncio
@pytest.mark.parametrize("exit_kind", ["success", "failure", "cancel"])
async def test_local_routing_spills_while_busy_then_reuses_local_replica(monkeypatch, exit_kind):
    from verl_omni.reward_loop import streaming

    monkeypatch.setattr(streaming.ray, "get_runtime_context", lambda: SimpleNamespace(get_node_id=lambda: "agent-node"))
    local_started, release_local = asyncio.Event(), asyncio.Event()
    calls = {"local": [], "remote": [], "other": []}

    async def score(replica, data):
        index = data.batch["responses"].item()
        calls[replica].append(index)
        if replica == "local" and index == 1:
            local_started.set()
            await release_local.wait()
            if exit_kind == "failure":
                raise RuntimeError("local scorer failed")
        return {"reward_score": index}

    def worker(name, node):
        replica = _worker(lambda data: score(name, data))
        replica.get_score_node_id = SimpleNamespace(remote=AsyncMock(return_value=node))
        return replica

    local, remote = worker("local", "agent-node"), worker("remote", "other-node")
    singleton = worker("other", "other-node")
    groups = {"model": (remote, local), "other": (singleton,)}
    config = StreamingRewardConfig(prefer_local_workers=True, max_inflight=2)
    client = create_async_reward_client(groups, config)
    peer = create_async_reward_client(groups, config)
    first = asyncio.create_task(_score(client, _sample(1)))
    try:
        async with asyncio.timeout(5):
            await local_started.wait()
            if exit_kind == "cancel":
                first.cancel()
            spill, independent = await asyncio.gather(_score(client, _sample(2)), _score(peer, _sample(3)))
            assert (spill["reward_score"], independent["reward_score"]) == (4, 6)
            assert not first.done()
            release_local.set()
            if exit_kind == "failure":
                with pytest.raises(RuntimeError, match="local scorer failed"):
                    await first
            elif exit_kind == "cancel":
                with pytest.raises(asyncio.CancelledError):
                    await first
            else:
                assert (await first)["reward_score"] == 2
            assert (await _score(client, _sample(4)))["reward_score"] == 8
    finally:
        release_local.set()
        await asyncio.gather(first, return_exceptions=True)
        await asyncio.gather(client.close(), peer.close())

    assert calls["local"] == [1, 3, 4]
    assert calls["remote"] == [2]
    assert sorted(calls["other"]) == [1, 2, 3, 4]
    assert local.get_score_node_id.remote.await_count == remote.get_score_node_id.remote.await_count == 2
    singleton.get_score_node_id.remote.assert_not_called()


def _client_with_slow_probe(monkeypatch, timeout=None):
    from verl_omni.reward_loop import streaming

    monkeypatch.setattr(streaming.ray, "get_runtime_context", lambda: SimpleNamespace(get_node_id=lambda: "here"))
    started, release = asyncio.Event(), asyncio.Event()

    async def slow_probe():
        started.set()
        await release.wait()
        return "elsewhere"

    local, remote = Mock(), Mock()
    local.get_score_node_id.remote = AsyncMock(return_value="here")
    remote.get_score_node_id.remote = AsyncMock(side_effect=slow_probe)
    local.compute_score_batch.remote = AsyncMock(return_value=[{"reward_score": 1}])
    remote.compute_score_batch.remote = AsyncMock(return_value=[{"reward_score": 2}])
    config = StreamingRewardConfig(prefer_local_workers=True, timeout=timeout)
    client = create_async_reward_client({"model": (remote, local)}, config)
    return client, local, remote, started, release


@pytest.mark.asyncio
async def test_cancelled_discovery_wait_never_submits_score(monkeypatch):
    client, local, remote, started, release = _client_with_slow_probe(monkeypatch)
    first = asyncio.create_task(_score(client, _sample(1)))
    tasks = [first]
    try:
        async with asyncio.timeout(5):
            await started.wait()
            peer = asyncio.create_task(_score(client, _sample(2)))
            tasks.append(peer)
            await asyncio.sleep(0)
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
            local.compute_score_batch.remote.assert_not_called()
            release.set()
            assert (await peer)["reward_score"] == 1
            local.compute_score_batch.remote.assert_called_once()
            remote.compute_score_batch.remote.assert_not_called()
            remote.get_score_node_id.remote.assert_awaited_once()
    finally:
        release.set()
        await asyncio.gather(*tasks, return_exceptions=True)
        await client.close()


@pytest.mark.asyncio
async def test_slow_replica_probe_does_not_consume_scoring_timeout(monkeypatch):
    client, local, remote, _, _ = _client_with_slow_probe(monkeypatch, timeout=0.25)
    try:
        async with asyncio.timeout(5):
            result = await _score(client, _sample(1))
        assert result["reward_score"] == 1
        local.compute_score_batch.remote.assert_awaited_once()
        remote.compute_score_batch.remote.assert_not_called()
    finally:
        await client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("retry_outcome", ["recovered", "timeout", "close"])
async def test_timed_out_local_probe_retries_without_blocking_scoring(monkeypatch, retry_outcome):
    from verl_omni.reward_loop import streaming

    monkeypatch.setattr(streaming.ray, "get_runtime_context", lambda: SimpleNamespace(get_node_id=lambda: "here"))
    monkeypatch.setattr(streaming, "random", SimpleNamespace(choice=lambda candidates: candidates[0]))
    first_probe_started = asyncio.Event()
    retry_started, retry_release, retry_finished = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def probe_local():
        if not first_probe_started.is_set():
            first_probe_started.set()
            await asyncio.Future()
        retry_started.set()
        try:
            await retry_release.wait()
            return "here"
        finally:
            retry_finished.set()

    local, remote = Mock(), Mock()
    local.get_score_node_id.remote = AsyncMock(side_effect=probe_local)
    remote.get_score_node_id.remote = AsyncMock(return_value="elsewhere")
    local.compute_score_batch.remote = AsyncMock(return_value=[{"reward_score": 1}])
    remote.compute_score_batch.remote = AsyncMock(return_value=[{"reward_score": 2}])
    config = StreamingRewardConfig(prefer_local_workers=True, timeout=0.25)
    client = create_async_reward_client({"model": (remote, local)}, config)
    try:
        async with asyncio.timeout(5):
            assert (await _score(client, _sample(1)))["reward_score"] == 2
            await retry_started.wait()
            assert not retry_finished.is_set()
            assert (await _score(client, _sample(2)))["reward_score"] == 2
            if retry_outcome == "close":
                async with asyncio.timeout(0.5):
                    await client.close()
                assert retry_finished.is_set()
            else:
                if retry_outcome == "recovered":
                    retry_release.set()
                await retry_finished.wait()
                expected_score = 1 if retry_outcome == "recovered" else 2
                assert (await _score(client, _sample(3)))["reward_score"] == expected_score
    finally:
        await client.close()

    assert local.get_score_node_id.remote.await_count == 2
    remote.get_score_node_id.remote.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("close", [False, True])
async def test_unresponsive_node_probe_does_not_block_scoring_or_shutdown(monkeypatch, close):
    client, local, remote, started, release = _client_with_slow_probe(monkeypatch)
    first = asyncio.create_task(_score(client, _sample(1)))
    tasks = [first]
    try:
        async with asyncio.timeout(5):
            await started.wait()
            if close:
                tasks.append(asyncio.create_task(client.close()))
                await asyncio.wait(tasks)
                await tasks[1]
                with pytest.raises(asyncio.CancelledError):
                    await first
                local.compute_score_batch.remote.assert_not_called()
            else:
                await asyncio.wait({first})
                assert (await first)["reward_score"] == 1
                local.compute_score_batch.remote.assert_called_once()
            remote.compute_score_batch.remote.assert_not_called()
    finally:
        release.set()
        await asyncio.gather(*tasks, return_exceptions=True)
        await client.close()


@pytest.mark.asyncio
async def test_legacy_adapter_preserves_concurrency_and_cancel():
    config = StreamingRewardConfig(max_inflight=1, timeout=0.001)
    assert create_async_reward_client(None, config) is None
    entered, release = asyncio.Event(), asyncio.Event()
    calls = []
    result = {"reward_score": 3.0}

    async def score(data):
        calls.append(data.batch["responses"].item())
        if len(calls) == 2:
            entered.set()
        await release.wait()
        return result

    remote = Mock(side_effect=lambda data: asyncio.create_task(score(data)))
    client = create_async_reward_client([SimpleNamespace(compute_score=SimpleNamespace(remote=remote))], config)
    first, second = (asyncio.create_task(_score(client, _sample(i))) for i in range(2))
    try:
        async with asyncio.timeout(5):
            await entered.wait()
            assert not client.requires_drain
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
            release.set()
            assert await second is result and calls == [0, 1]
    finally:
        release.set()
        await asyncio.gather(first, second, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("exit_kind", ["timeout", "submission", "fatal_timeout", "fatal_cancel", "close"])
async def test_late_contract_error_survives_drain(exit_kind):
    entered, release = asyncio.Event(), asyncio.Event()
    fatal = exit_kind.startswith("fatal")
    expires = exit_kind.endswith("timeout")
    calls = []

    async def score(data):
        calls.append(data.batch["responses"].item())
        entered.set()
        await release.wait()
        if fatal:
            raise ArtifactContractError("late media error")
        return {"reward_score": 1}

    async def peer(_):
        raise RuntimeError("peer failed")

    groups = {"score": (_worker(score),)}
    if fatal or exit_kind == "submission":
        worker = _worker(peer)
        if exit_kind == "submission":
            worker.compute_score_batch.remote = Mock(side_effect=RuntimeError("peer failed"))
        groups["peer"] = (worker,)
    client = create_async_reward_client(
        groups, StreamingRewardConfig(max_inflight=1, timeout=0.005 if expires else None)
    )
    first = asyncio.create_task(_score(client, _sample(1)))
    tasks = [first]
    try:
        async with asyncio.timeout(5):
            await entered.wait()
            queued = asyncio.create_task(_score(client, _sample(2)))
            tasks.append(queued)
            await asyncio.sleep(0)
            assert calls == [1]
            if exit_kind != "close":
                queued.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await queued
            if exit_kind.endswith("cancel"):
                first.cancel()
                await asyncio.sleep(0)
                first.cancel()
            if expires:
                while not first.cancelling():
                    await asyncio.sleep(0)
            close = asyncio.create_task(client.close()) if exit_kind == "close" else None
            if close:
                tasks.append(close)
            await asyncio.sleep(0)
            assert not first.done() and (close is None or not close.done())
            release.set()
            if close:
                await first
                await close
                with pytest.raises(RuntimeError, match="admission is closed"):
                    await queued
            else:
                error = ArtifactContractError if fatal else TimeoutError if expires else RuntimeError
                with pytest.raises(error):
                    await first
                async with client.sample_slot():
                    await client.close()
                    with pytest.raises(RuntimeError, match="admission is closed"):
                        await client.compute_score(_sample())
            assert calls == [1]
    finally:
        release.set()
        await asyncio.gather(*tasks, return_exceptions=True)
        await client.close()
