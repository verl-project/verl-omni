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
"""Opt-in configuration, construction rollback, and trainer cleanup contracts."""

import asyncio
import inspect
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import torch
from omegaconf import OmegaConf
from verl.protocol import DataProto

from verl_omni.reward_loop import native_fsdp
from verl_omni.reward_loop import reward_loop as reward_loop_module
from verl_omni.reward_loop.native_fsdp import (
    FSDPRewardReplica,
    NativeFSDPExecutor,
    NativeFSDPRequestError,
    terminate_ranks,
)
from verl_omni.reward_loop.replica_dispatch import dispatch_reward_groups
from verl_omni.reward_loop.reward_loop import OmniFSDPRewardLoopWorker, OmniRewardLoopManager, OmniRewardLoopWorker
from verl_omni.reward_loop.reward_model import MultiRewardModelManager
from verl_omni.trainer import main_diffusion_v1 as main_module
from verl_omni.trainer.main_diffusion_v1 import finish_training_resources
from verl_omni.utils.reward_score.image_preference_utils import SingleImageRequiredError
from verl_omni.workers.config.reward import (
    NativeRewardFSDPConfig,
    NativeRewardModelConfig,
    parse_reward_model_config,
    validate_reward_model_terms,
)


def config():
    """The smallest supported synchronous, dedicated two-rank deployment."""
    return OmegaConf.create(
        {
            "trainer": {"use_v1": True, "v1": {"trainer_mode": "sync"}},
            "reward": {
                "num_workers": 1,
                "reward_model": {"enable": False, "enable_resource_pool": True, "nnodes": 1},
                "models": {
                    "pickscore": {
                        "backend": "native",
                        "model_path": "immutable-checkpoint",
                        "placement": {"replica_groups": [[0, 1]]},
                        "executor": {"model": "verl_omni.utils.reward_score.pickscore_reward:PickScoreNativeModel"},
                    }
                },
                "reward_functions": {
                    "pickscore": {
                        "path": "pkg://verl_omni.utils.reward_score.pickscore_reward",
                        "name": "compute_score_pickscore_native",
                        "required": True,
                    }
                },
            },
        }
    )


def test_rank_order_is_explicit_and_flat_devices_remain_complete_replicas():
    cfg = config()
    cfg.reward.models.pickscore.placement.replica_groups = [[3, 1], [0, 2]]
    model = parse_reward_model_config("pickscore", cfg.reward.models.pickscore)
    assert model.placement.bundle_indices == [3, 1, 0, 2] and model.fsdp.timeout == 120
    flat = OmegaConf.to_container(cfg.reward.models.pickscore)
    flat["placement"] = {"devices": [3, 1]}
    ordinary = parse_reward_model_config("pickscore", flat)
    assert ordinary.placement.devices == [3, 1] and ordinary.fsdp is None


@pytest.mark.parametrize(
    ("group", "fields", "valid"),
    [
        (False, {}, True),
        (False, {"fsdp": None}, True),
        (False, {"fsdp": {}}, False),
        (True, {}, True),
        (True, {"fsdp": None}, True),
        (True, {"fsdp": {"timeout": 9}}, True),
        (True, {"fsdp": {"timeout": 0}}, False),
    ],
)
def test_mapping_and_direct_fsdp_defaults_agree(group, fields, valid):
    model = OmegaConf.to_container(config().reward.models.pickscore)
    if not group:
        model["placement"] = {"devices": [0, 1]}
    model.update(fields)

    def construct(direct):
        if not direct:
            return parse_reward_model_config("pickscore", model)
        parsed = parse_reward_model_config("pickscore", {key: value for key, value in model.items() if key != "fsdp"})
        values = dict(parsed)
        values.pop("fsdp")
        if "fsdp" in fields:
            values["fsdp"] = None if fields["fsdp"] is None else NativeRewardFSDPConfig(**fields["fsdp"])
        return NativeRewardModelConfig(**values)

    for direct in (False, True):
        if not valid:
            with pytest.raises(ValueError):
                construct(direct)
        else:
            parsed = construct(direct)
            if group:
                assert parsed.fsdp.timeout == (fields.get("fsdp") or {}).get("timeout", 120)
                assert parsed.fsdp.collective_timeout == 30
            else:
                assert parsed.fsdp is None


@pytest.mark.parametrize(
    "placement",
    [
        {"devices": [0], "replica_groups": [[0, 1]]},
        {"replica_groups": [[0, 0]]},
        {"replica_groups": [[0]]},
        {"replica_groups": [[0, 1], [2, 1]]},
        {"replica_groups": [[0, 1], [2]]},
        {"resource": "cpu", "num_replicas": 1, "replica_groups": [[0, 1]]},
    ],
)
def test_invalid_placement_is_rejected(placement):
    model = OmegaConf.to_container(config().reward.models.pickscore)
    model["placement"] = placement
    with pytest.raises(ValueError):
        parse_reward_model_config("pickscore", model)


def test_cpu_groups_reach_sync_trainer_without_accelerator_pool(monkeypatch):
    cfg = config()
    cfg.reward.reward_model.enable_resource_pool = False
    cfg.reward.models.pickscore.placement = {"resource": "cpu", "replica_groups": [[3, 0], [1, 2]]}
    monkeypatch.setattr(main_module, "auto_set_device", lambda config: None)
    monkeypatch.setattr(main_module, "validate_config", lambda config: None)
    monkeypatch.setattr(main_module, "validate_attention_consistency", lambda config: None)
    monkeypatch.setattr(main_module, "is_cuda_available", False)
    selected = []
    monkeypatch.setattr(main_module, "run_diffusion_v1", selected.append)
    main_module.main.__wrapped__(cfg)
    manager = MultiRewardModelManager(selected[0])
    assert manager.native_resource_pools == {}
    assert manager.models["pickscore"].placement.bundle_indices == [3, 0, 1, 2]


def test_optional_terms_are_rejected_before_resource_allocation():
    cfg = config()
    cfg.reward.reward_functions.pickscore.required = False
    with pytest.raises(ValueError, match="required=true"):
        validate_reward_model_terms(cfg)


@pytest.mark.parametrize("invalid", ["legacy", "executor", "kwargs"])
def test_entrypoint_rejects_fsdp_before_trainer_selection(monkeypatch, invalid):
    cfg = config()
    cfg.reward.reward_model.n_gpus_per_node = 2
    if invalid == "legacy":
        cfg.trainer.use_v1 = False
    elif invalid == "executor":
        cfg.reward.models.pickscore.executor.model = "unsupported.Adapter"
    else:
        cfg.reward.models.pickscore.executor.kwargs = {"dtype": "float16"}
    monkeypatch.setattr(main_module, "auto_set_device", lambda config: None)
    monkeypatch.setattr(main_module, "validate_config", lambda config: None)
    monkeypatch.setattr(main_module, "validate_attention_consistency", lambda config: None)
    monkeypatch.setattr(main_module, "is_cuda_available", True)
    monkeypatch.setattr(main_module, "run_diffusion_v1", lambda config: pytest.fail("trainer selected"))
    monkeypatch.setattr(main_module.ray, "init", lambda **kwargs: pytest.fail("Ray allocated"))
    with pytest.raises(ValueError):
        main_module.main.__wrapped__(cfg)


@pytest.mark.asyncio
async def test_clipscore_batches_sharded_features_and_preserves_request_scales():
    calls = []

    def infer(prompts, images):
        calls.append(prompts)
        return {
            "text_embeddings": torch.tensor([[1.0], [1.0], [-1.0]]),
            "image_embeddings": torch.ones(3, 1),
        }

    replica = SimpleNamespace(infer=infer, wake_up=lambda: None, close=lambda: None)
    executor = NativeFSDPExecutor(replica, "verl_omni.utils.reward_score.scorers.clipscore:CLIPScoreScorer")
    worker = object.__new__(reward_loop_module.OmniFSDPRewardLoopWorker)
    worker.native_reward_executors = {"clipscore": executor, "pickscore": NativeFSDPExecutor(replica)}
    request = {"solution_image": torch.zeros(3, 8, 8, dtype=torch.uint8), "extra_info": {"media_kind": "image"}}
    await executor.wake_up()
    try:
        scores = await asyncio.gather(
            executor.score(dict(request, ground_truth="cat", scale_factor=3.0)),
            executor.score(dict(request, ground_truth="dog")),
            executor.score(dict(request, ground_truth="tree")),
        )
    finally:
        await executor.close()
    assert calls == [["cat", "dog", "tree"]]
    assert scores == [{"score": score, "clipscore_raw": score} for score in (3.0, 2.5, 0.0)]
    stats = worker.get_native_scorer_stats()
    assert set(stats) == {"clipscore"}
    assert stats["clipscore"]["batches"] == 1
    assert stats["clipscore"]["batch_requests"] == 3


def test_pinned_verl_worker_hooks_and_wrap_config_contract():
    from verl.single_controller.ray import RayWorkerGroup
    from verl.workers.engine.fsdp.utils.fsdp_utils import _select_fsdp2_wrap_targets

    for name in ("_get_master_addr_port", "_create_worker"):
        assert inspect.signature(getattr(native_fsdp._RankWorkerGroup, name)) == inspect.signature(
            getattr(RayWorkerGroup, name)
        )
    clip = torch.nn.Module()
    clip.config = SimpleNamespace(tie_word_embeddings=False)
    clip.logit_scale = torch.nn.Parameter(torch.zeros(()))
    clip.encoder = torch.nn.Linear(1, 1)
    model = native_fsdp.PickScoreForward(clip)
    assert _select_fsdp2_wrap_targets(model, ["Linear"]) == [clip.encoder]


@pytest.mark.parametrize("mode", ["shared", "streaming", "async", "multinode"])
def test_unsupported_modes_fail_before_allocation(mode):
    cfg = config()
    if mode == "shared":
        cfg.reward.reward_model.enable_resource_pool = False
    elif mode == "streaming":
        cfg.reward.streaming = {"enabled": True}
    elif mode == "async":
        cfg.trainer.v1.trainer_mode = "separate_async"
    else:
        cfg.reward.reward_model.nnodes = 2
    with pytest.raises(ValueError):
        validate_reward_model_terms(cfg)


def test_partial_worker_group_construction_rolls_back_accepted_ranks(monkeypatch):
    calls = []

    def init(group, *args, **kwargs):
        group._workers = ["rank0"]
        raise ValueError("rank1 submission failed")

    monkeypatch.setattr(native_fsdp.RayWorkerGroup, "__init__", init)
    monkeypatch.setattr(native_fsdp, "terminate_ranks", lambda workers, timeout: calls.extend(workers))
    with pytest.raises(ValueError, match="rank1"):
        native_fsdp._RankWorkerGroup(cleanup_timeout=1)
    assert calls == ["rank0"]


def test_trainer_cleanup_closes_fsdp_and_queue_even_on_fit_or_close_failure():
    calls = []

    async def close():
        calls.append("models")
        raise RuntimeError("model close failed")

    def queue():
        calls.append("queue")

    def close_agent_loops():
        calls.append("agent loops")
        raise RuntimeError("agent close failed")

    trainer = SimpleNamespace(
        reward_loop_manager=SimpleNamespace(multi_reward_model_manager=SimpleNamespace(close_native_models=close))
    )
    with pytest.raises(BaseExceptionGroup) as error:
        finish_training_resources(trainer, config(), queue, ValueError("fit failed"), close_agent_loops)
    assert [str(exc) for exc in error.value.exceptions] == ["fit failed", "agent close failed", "model close failed"]
    assert calls == ["agent loops", "models", "queue"]


@pytest.mark.asyncio
async def test_lifecycle_reaches_both_replica_facades(monkeypatch):
    cfg = config()
    cfg.reward.models.pickscore.placement.replica_groups = [[3, 1], [0, 2]]
    owner = MultiRewardModelManager(cfg, SimpleNamespace(world_size=4)).models["pickscore"]
    facades = [AsyncMock(), AsyncMock()]
    owner.bind_workers(facades)
    monkeypatch.setattr(native_fsdp, "terminate_ranks", Mock())

    await owner.wake_up()
    await owner.sleep()
    await owner.close()

    for facade in facades:
        facade.wake_up_reward_model.remote.assert_awaited_once_with("pickscore")
        facade.sleep_reward_model.remote.assert_awaited_once_with("pickscore")
        facade.close_reward_model.remote.assert_awaited_once_with("pickscore")


@pytest.mark.asyncio
@pytest.mark.parametrize("cause", [SingleImageRequiredError, NativeFSDPRequestError])
async def test_invalid_scoring_request_keeps_deployment_open(monkeypatch, cause):
    owner = MultiRewardModelManager(config(), SimpleNamespace(world_size=2)).models["pickscore"]
    facade = object.__new__(OmniFSDPRewardLoopWorker)
    facade._replica = SimpleNamespace(_closed=False)
    invalid, valid = object(), object()
    scores = [{"score": 1.0}]

    async def compute_score_batch(self, data):
        if data is invalid:
            raise RuntimeError("required reward failed") from cause("invalid input")
        assert data is valid
        return scores

    monkeypatch.setattr(OmniRewardLoopWorker, "compute_score_batch", compute_score_batch)
    owner.bind_workers([SimpleNamespace(compute_score_batch=SimpleNamespace(remote=facade.compute_score_batch))])
    with pytest.raises(NativeFSDPRequestError, match="required reward failed"):
        await owner.run_rpc("compute_score_batch", invalid)

    assert not owner._closed
    assert await owner.run_rpc("compute_score_batch", valid) == scores


@pytest.mark.asyncio
@pytest.mark.parametrize("fatal_replica", [0, 1])
async def test_rank_failure_and_cleanup_error_take_precedence_over_request_rejection(monkeypatch, fatal_replica):
    cfg = config()
    cfg.reward.models.pickscore.placement.replica_groups = [[0, 1], [2, 3]]
    owner = MultiRewardModelManager(cfg, SimpleNamespace(world_size=4)).models["pickscore"]
    fatal = RuntimeError("rank failed")
    cleanup = TimeoutError("rank termination unconfirmed")
    reject = NativeFSDPRequestError("invalid prompt")
    submitted = asyncio.Event()

    async def invalid(data):
        submitted.set()
        raise reject

    async def broken(data):
        await submitted.wait()
        raise fatal

    rpcs = [invalid, invalid]
    rpcs[fatal_replica] = broken
    facades = [SimpleNamespace(compute_score_batch=SimpleNamespace(remote=rpc)) for rpc in rpcs]
    ranks = [object() for _ in range(4)]
    owner.bind_workers(facades)
    owner.bind_rank_workers(ranks)

    terminate = Mock(side_effect=[None, cleanup])
    monkeypatch.setattr(native_fsdp, "terminate_ranks", terminate)
    data = DataProto.from_dict(tensors={"x": torch.arange(2)})
    with pytest.raises(ExceptionGroup, match="FSDP facade operation and cleanup failed") as error:
        await dispatch_reward_groups(data, {"pickscore": facades}, {}, rpc_owners={"pickscore": owner})
    assert owner._closed
    assert error.value.exceptions == (fatal, owner._termination_error)
    assert owner._termination_error.exceptions == (cleanup,)
    assert [call.args[0] for call in terminate.call_args_list] == [facades, ranks]


@pytest.mark.parametrize("stage", ["submit", "readiness", "native"])
def test_mixed_cpu_fsdp_startup_releases_shared_workers(monkeypatch, stage):
    cfg = config()
    cfg.reward.reward_model.enable_resource_pool = False
    cfg.reward.models.pickscore.placement.resource = "cpu"
    cfg.reward.models.pickscore.fsdp = {"timeout": 7}
    cfg.reward.reward_functions.rule = {"path": "rule", "name": "score"}
    manager = object.__new__(OmniRewardLoopManager)
    manager.config = cfg
    manager.multi_reward_model_manager = MultiRewardModelManager(cfg)
    worker = SimpleNamespace(__ray_ready__=SimpleNamespace(remote=Mock(return_value="ready")))
    primary = TimeoutError("startup failed")

    def create(*args):
        yield worker
        if stage == "submit":
            raise primary

    monkeypatch.setattr(manager, "_create_node_affinity_workers", create)
    monkeypatch.setattr(manager, "_check_cpu_fsdp_capacity", Mock())
    wait = Mock(side_effect=primary if stage == "readiness" else None)
    monkeypatch.setattr(reward_loop_module.ray, "get", wait)
    start_native = Mock(side_effect=primary)
    monkeypatch.setattr(manager, "_register_native_worker_groups", start_native)
    terminate = Mock()
    monkeypatch.setattr(native_fsdp, "terminate_ranks", terminate)

    with pytest.raises(TimeoutError) as error:
        manager._init_reward_loop_workers()

    assert error.value is primary
    if stage != "submit":
        wait.assert_called_once_with(["ready"], timeout=7)
    else:
        wait.assert_not_called()
    assert start_native.call_count == (stage == "native")
    terminate.assert_called_once_with([worker], 7)


@pytest.mark.asyncio
async def test_facade_timeout_terminates_owned_ranks_before_return(monkeypatch):
    owner = MultiRewardModelManager(config(), SimpleNamespace(world_size=2)).models["pickscore"]
    owner.timeout = 0.01
    calls = []

    async def blocked(*args):
        await asyncio.Future()

    facade = SimpleNamespace(compute_score_batch=SimpleNamespace(remote=blocked), ready=SimpleNamespace(remote=blocked))

    def unexpected(*args):
        pytest.fail("RPC or health probe reached the wrong replica")

    healthy = SimpleNamespace(
        compute_score_batch=SimpleNamespace(remote=unexpected), ready=SimpleNamespace(remote=unexpected)
    )
    owner.bind_workers([healthy, facade])
    ranks = [object() for _ in range(4)]
    owner.bind_rank_workers(ranks)
    monkeypatch.setattr(native_fsdp, "terminate_ranks", lambda workers, timeout, status_method: calls.append(workers))
    with pytest.raises(TimeoutError):
        await owner.run_rpc("compute_score_batch", object(), replica_index=1)
    assert calls == [[healthy, facade], ranks] and owner._closed
    await owner.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(("failure", "cancel"), [(False, False), (True, True)])
async def test_concurrent_close_waits_for_scoring_cleanup(monkeypatch, failure, cancel):
    manager = object.__new__(OmniRewardLoopManager)
    manager._score_lock = asyncio.Lock()
    manager.multi_reward_model_manager = MultiRewardModelManager(config(), SimpleNamespace(world_size=2))
    owner = manager.multi_reward_model_manager.models["pickscore"]
    entered, release = threading.Event(), threading.Event()
    calls = []
    on_release = Mock()

    async def score(data, **kwargs):
        return await owner.run_rpc("compute_score_batch", data)

    manager._compute_named_model_scores = score
    facade = Mock()
    facade.wake_up_reward_model.remote = AsyncMock()
    facade.compute_score_batch.remote = AsyncMock(side_effect=RuntimeError("scoring failed"))
    owner.bind_workers([facade])
    owner.bind_rank_workers([object(), object()])

    def terminate(workers, timeout, status_method):
        calls.append(status_method)
        if status_method == "ready":
            entered.set()
            assert release.wait(5)
            if failure:
                raise TimeoutError("facade death unconfirmed")

    monkeypatch.setattr(native_fsdp, "terminate_ranks", terminate)
    scoring = asyncio.create_task(manager.async_compute_rm_score(object(), on_release=on_release))
    closing = []
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        closing = [asyncio.create_task(owner.close()) for _ in range(2)]
        closing.append(asyncio.create_task(owner.sleep()))
        await asyncio.sleep(0.02)
        assert all(not task.done() for task in closing)
        if cancel:
            closing[0].cancel()
            closing[0].cancel()
            await asyncio.sleep(0.02)
            assert not closing[0].done()
    finally:
        release.set()
        results = await asyncio.gather(scoring, *closing, return_exceptions=True)
    assert calls == ["ready", "status"]
    assert isinstance(results[0], BaseExceptionGroup if failure else RuntimeError)
    if cancel:
        assert isinstance(results[1], asyncio.CancelledError)
    for result in results[2:] if cancel else results[1:]:
        assert result is owner._termination_error
    if failure:
        on_release.assert_not_called()
        with pytest.raises(BaseExceptionGroup) as repeated:
            await owner.close()
        assert repeated.value is owner._termination_error
    else:
        on_release.assert_called_once_with()
        await owner.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["success", "submit", "ready"])
async def test_construction_records_facade_before_readiness_and_rolls_back(monkeypatch, phase):
    cfg = config()
    groups = [[3, 1], [0, 2]]
    cfg.reward.models.pickscore.placement.replica_groups = groups
    manager = object.__new__(OmniRewardLoopManager)
    manager.multi_reward_model_manager = MultiRewardModelManager(cfg, SimpleNamespace(world_size=4))
    owner = manager.multi_reward_model_manager.models["pickscore"]
    model = parse_reward_model_config("pickscore", cfg.reward.models.pickscore)
    spec = manager.multi_reward_model_manager.reward_model_specs["pickscore"]
    ranks, facades, calls = [], [], []
    primary = RuntimeError("construction failed")

    def build(*args, bundle_indices, **kwargs):
        assert bundle_indices == groups[len(ranks) // 2]
        ranks.extend([object(), object()])
        return SimpleNamespace(worker_group=SimpleNamespace(workers=ranks[-2:]))

    def submit(*args):
        if facades and phase == "submit":
            raise primary
        facades.append(SimpleNamespace(ready=SimpleNamespace(remote=lambda: "ready")))
        return facades[-1]

    def ready(*args, **kwargs):
        assert owner._workers == facades and owner.rank_workers == ranks
        if len(facades) == 2 and phase == "ready":
            raise primary

    def terminate(workers, timeout, status_method):
        calls.append(workers)
        if phase == "ready" and status_method == "ready":
            raise TimeoutError("facade death unconfirmed")

    monkeypatch.setattr(native_fsdp, "build_replica", build)
    monkeypatch.setattr(reward_loop_module.ray, "remote", lambda cls: SimpleNamespace(remote=submit))
    monkeypatch.setattr(reward_loop_module.ray, "get", ready)
    monkeypatch.setattr(native_fsdp, "terminate_ranks", terminate)
    if phase == "success":
        assert manager._create_fsdp_workers(cfg, spec, model) == facades
        assert len(facades) == 2 and len(ranks) == 4
        assert not calls and not owner._closed
    else:
        with pytest.raises(BaseExceptionGroup) as error:
            manager._create_fsdp_workers(cfg, spec, model)
        assert error.value.exceptions[0] is primary and owner._closed
        assert len(ranks) == 4 and calls == [facades, ranks]
        assert len(facades) == (1 if phase == "submit" else 2)
        if phase == "ready":
            assert error.value.exceptions[1] is owner._termination_error
            with pytest.raises(BaseExceptionGroup) as repeated:
                await owner.close()
            assert repeated.value is owner._termination_error
        else:
            await owner.close()


@pytest.mark.parametrize("failure", ["rank", "shape", "shape_cleanup"])
def test_partial_submission_and_rank_failure_terminate_whole_group(monkeypatch, failure):
    calls = []
    ranks = [object(), object()]

    def partial(*args):
        if failure == "rank":
            raise RuntimeError("rank failed")
        return [None, None]

    group = SimpleNamespace(world_size=2, workers=ranks, wake_up=lambda: [None, None], infer=partial)
    model = FSDPRewardReplica(group, lambda **kwargs: {})
    monkeypatch.setattr("verl_omni.reward_loop.native_fsdp.ray.get", lambda refs, **kwargs: refs)
    cleanup = TimeoutError("rank death unconfirmed")

    def terminate(workers, timeout):
        calls.extend(workers)
        if failure == "shape_cleanup":
            raise cleanup

    monkeypatch.setattr(native_fsdp, "terminate_ranks", terminate)
    model.wake_up()
    with pytest.raises(BaseExceptionGroup if failure == "shape_cleanup" else RuntimeError) as error:
        model.infer(["prompt"], [object()])
    if failure == "shape_cleanup":
        assert "rank zero" in str(error.value.exceptions[0])
        assert error.value.exceptions[1] is cleanup
    assert calls == ranks
    with pytest.raises(RuntimeError, match="closed"):
        model.wake_up()
    if failure == "shape_cleanup":
        with pytest.raises(TimeoutError) as repeated:
            model.close()
        assert repeated.value is cleanup
    else:
        model.close()


@pytest.mark.parametrize(
    "probe_error",
    [
        native_fsdp.ray.exceptions.ActorDiedError(),
        native_fsdp.ray.exceptions.ActorUnavailableError("unavailable", None),
        TimeoutError("rank did not exit"),
    ],
)
def test_only_confirmed_death_succeeds_and_every_rank_is_attempted(monkeypatch, probe_error):
    calls = []
    probes = []

    def closed_status():
        raise ValueError("Default process group has not been initialized")

    actors = [
        SimpleNamespace(
            status=SimpleNamespace(remote=closed_status),
            __ray_ready__=SimpleNamespace(remote=lambda index=index: index),
        )
        for index in range(2)
    ]
    monkeypatch.setattr("verl_omni.reward_loop.native_fsdp.ray.kill", lambda actor, **kwargs: calls.append(actor))
    monkeypatch.setattr(native_fsdp.time, "monotonic", lambda: 0)

    def probe(index, **kwargs):
        probes.append(index)
        raise probe_error if index == 0 else native_fsdp.ray.exceptions.ActorDiedError()

    monkeypatch.setattr("verl_omni.reward_loop.native_fsdp.ray.get", probe)
    if isinstance(probe_error, native_fsdp.ray.exceptions.ActorDiedError):
        terminate_ranks(actors, 0.1)
    else:
        with pytest.raises(BaseExceptionGroup, match="job termination") as error:
            terminate_ranks(actors, 0.1)
        assert error.value.exceptions == (probe_error,)
    assert calls == actors and probes == [0, 1]


@pytest.mark.asyncio
async def test_cancelled_native_handle_retains_accepted_work_until_settlement():
    entered, release = threading.Event(), threading.Event()
    finished = threading.Event()

    def infer(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        finished.set()
        return {
            "image_embeddings": torch.ones(1, 2),
            "text_embeddings": torch.ones(1, 2),
            "logit_scale": torch.ones(()),
        }

    handle = NativeFSDPExecutor(SimpleNamespace(infer=infer))
    task = asyncio.create_task(handle.infer(["prompt"], [object()]))
    assert await asyncio.to_thread(entered.wait, 5)
    task.cancel()
    await asyncio.sleep(0)
    task.cancel()
    await asyncio.sleep(0)
    assert not task.done()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 5)
    assert finished.is_set()
