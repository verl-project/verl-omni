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

from __future__ import annotations

import os
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest
import ray
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from transfer_queue import KVBatchMeta
from verl import DataProto
from verl.experimental.agent_loop.agent_loop import AgentLoopMetrics
from verl.trainer.ppo.metric_utils import process_validation_metrics

from verl_omni.agent_loop.composite_agent_loop import (
    CompositeAgentLoopManager,
    CompositeAgentLoopWorker,
    _InternalARAgentLoopOutput,
)
from verl_omni.agent_loop.diffusion_agent_loop import (
    DiffusionAgentLoopManager,
    DiffusionAgentLoopWorker,
    _InternalDiffusionAgentLoopOutput,
    align_reward_extra_chunks,
)
from verl_omni.reward_loop.reward_loop import OmniRewardLoopManager
from verl_omni.reward_loop.reward_manager.multi import MultiVisualRewardManager
from verl_omni.trainer.diffusion.diffusion_metric_utils import (
    compute_data_metrics_diffusion,
    compute_reward_extra_metrics_diffusion,
)
from verl_omni.trainer.diffusion.diffusion_trainer_utils import (
    extend_aligned_reward_extra_infos,
    extract_ar_reward_tensor,
    extract_reward,
)
from verl_omni.trainer.diffusion.ray_diffusion_trainer import (
    BaseRayDiffusionTrainer,
    CompositePolicyGradientRayTrainer,
)
from verl_omni.trainer.diffusion.v1 import tq_utils
from verl_omni.trainer.diffusion.v1.trainer_base import PolicyGradientDiffusionTrainerV1
from verl_omni.trainer.diffusion.v1.trainer_sync import PolicyGradientDiffusionTrainerV1Sync
from verl_omni.utils.reward_score.reward_utils import build_reward_extra_batch

THIS_MODULE = "tests/trainer/diffusion/test_conditional_rewards_on_cpu.py"


def reward_always_applicable(data_source, solution_image, ground_truth, extra_info):
    del data_source, solution_image, ground_truth, extra_info
    return {"score": 0.6, "applicable": True}


def reward_inapplicable(data_source, solution_image, ground_truth, extra_info):
    del data_source, solution_image, ground_truth, extra_info
    return {"score": 99.0, "applicable": False, "reason": "no_dialogue"}


def reward_inapplicable_without_score(data_source, solution_image, ground_truth, extra_info):
    del data_source, solution_image, ground_truth, extra_info
    return {"applicable": False}


def reward_bad_applicable_type(data_source, solution_image, ground_truth, extra_info):
    del data_source, solution_image, ground_truth, extra_info
    return {"score": 0.5, "applicable": "yes"}


def _make_config(reward_functions: dict) -> OmegaConf:
    with initialize_config_dir(config_dir=os.path.abspath("verl_omni/trainer/config"), version_base=None):
        config = compose(config_name="diffusion_trainer")
    config.reward.reward_functions = OmegaConf.create(reward_functions)
    config.reward.reward_model.enable = False
    return config


def _make_single_sample() -> DataProto:
    return DataProto.from_dict(
        tensors={"responses": torch.zeros(1, 3, 8, 8, dtype=torch.uint8)},
        non_tensors={
            "data_source": ["test"],
            "reward_model": [{"ground_truth": "prompt"}],
            "media_kind": ["image"],
            "extra_info": [{}],
        },
    )


def _make_diff_worker() -> DiffusionAgentLoopWorker:
    worker = object.__new__(DiffusionAgentLoopWorker)
    worker.max_prompt_embed_length = 8
    return worker


def _make_diff_output(score: float, extra_info: dict) -> _InternalDiffusionAgentLoopOutput:
    return _InternalDiffusionAgentLoopOutput(
        prompt_ids=torch.zeros(1, 4, dtype=torch.long),
        response_diffusion_output=torch.zeros(1, 3, 4, 4, dtype=torch.uint8),
        response_logprobs=None,
        reward_score=score,
        num_turns=1,
        metrics=AgentLoopMetrics(),
        extra_fields={"reward_extra_info": extra_info},
    )


def _make_ar_output(score: float, extra_info: dict) -> _InternalARAgentLoopOutput:
    return _InternalARAgentLoopOutput(
        prompt_ids=torch.zeros(1, 2, dtype=torch.long),
        response_ids=torch.zeros(1, 2, dtype=torch.long),
        response_mask=torch.ones(1, 2, dtype=torch.long),
        refined_prompt="p",
        input_ids=torch.zeros(1, 4, dtype=torch.long),
        position_ids=torch.arange(4, dtype=torch.long).unsqueeze(0),
        attention_mask=torch.ones(1, 4, dtype=torch.long),
        ar_reward_score=score,
        num_turns=1,
        metrics=AgentLoopMetrics(),
        extra_fields={"reward_extra_info": extra_info, "text_encoder_responses": "p"},
    )


def _make_fake_worker(result: object) -> SimpleNamespace:
    async def _remote(_chunk: DataProto) -> object:
        return result

    return SimpleNamespace(generate_sequences=SimpleNamespace(remote=_remote))


def _make_named_reward_manager(reward_names: list[str], groups: dict[str, list[dict]]) -> OmniRewardLoopManager:
    manager = object.__new__(OmniRewardLoopManager)
    manager._preserve_reward_components = True
    manager._reward_dispatch_batch_sizes = {}
    manager.config = OmegaConf.create({"reward": {"reward_functions": {name: {} for name in reward_names}}})
    manager._reward_worker_groups = {
        group_name: [SimpleNamespace(compute_score_batch=SimpleNamespace(remote=AsyncMock(return_value=outputs)))]
        for group_name, outputs in groups.items()
    }
    return manager


def _make_legacy_reward_manager(lifecycle: list[str] | None = None) -> OmniRewardLoopManager:
    mgr = object.__new__(OmniRewardLoopManager)
    mgr.multi_reward_model_manager = SimpleNamespace(models={})
    mgr.reward_model_manager = (
        SimpleNamespace(wake_up=lambda: lifecycle.append("wake"), sleep=lambda: lifecycle.append("sleep"))
        if lifecycle is not None
        else None
    )
    mgr.reward_manager_cls = MultiVisualRewardManager
    mgr.reward_loop_workers = [SimpleNamespace(compute_score_batch=SimpleNamespace(remote=lambda _c: "ref"))]
    return mgr


def _apply_ar_trace(worker: CompositeAgentLoopWorker, extra_infos: list[dict]) -> tuple[SimpleNamespace, list]:
    output_obj = SimpleNamespace(ar_reward_score=None)
    ar_internal = SimpleNamespace(ar_reward_score=None, extra_fields={})
    diff_internals = [SimpleNamespace(extra_fields={"reward_extra_info": dict(info)}) for info in extra_infos]
    worker._apply_ar_reward_from_diffusion_internals(output_obj, ar_internal, diff_internals)
    return ar_internal, diff_internals


@pytest.mark.asyncio
async def test_multi_reward_manager_skips_inapplicable_terms_without_polluting_score():
    config = _make_config(
        {
            "active": {"path": THIS_MODULE, "name": "reward_always_applicable", "weight": 0.5, "required": True},
            "speech": {"path": THIS_MODULE, "name": "reward_inapplicable", "weight": 0.3, "required": True},
            "anchor": {
                "path": THIS_MODULE,
                "name": "reward_inapplicable_without_score",
                "weight": 0.2,
                "required": True,
            },
        }
    )
    result = await MultiVisualRewardManager(config, MagicMock(), compute_score=None).run_single(_make_single_sample())

    assert result["reward_score"] == pytest.approx(0.3)
    extra = result["reward_extra_info"]
    assert extra["reward/active"] == pytest.approx(0.6)
    assert extra["reward/active/applicable"] is True
    assert "reward/speech" not in extra and extra["reward/speech/applicable"] is False
    assert extra["reward/speech/reason"] == "no_dialogue"
    assert "reward/anchor" not in extra and extra["reward/anchor/applicable"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize("required", [True, False])
async def test_multi_reward_manager_handles_non_bool_applicable(required: bool):
    config = _make_config(
        {"bad": {"path": THIS_MODULE, "name": "reward_bad_applicable_type", "weight": 1.0, "required": required}}
    )
    manager = MultiVisualRewardManager(config, MagicMock(), compute_score=None)
    if required:
        with pytest.raises(RuntimeError, match="applicable.*must be bool"):
            await manager.run_single(_make_single_sample())
    else:
        result = await manager.run_single(_make_single_sample())
        assert result["reward_score"] == pytest.approx(0.0)
        assert result["reward_extra_info"]["reward/bad"] == pytest.approx(0.0)
        assert result["reward_extra_info"]["reward/bad/errors"] == 1


@pytest.mark.asyncio
async def test_reward_loop_emits_valid_mask_and_handles_early_return_applicable():
    data = DataProto.from_dict(tensors={"responses": torch.zeros(2, 3, 2, 2, dtype=torch.uint8)})
    manager = _make_named_reward_manager(
        ["anchor", "quality"],
        {
            "anchor_group": [
                {"reward_score": 0.0, "reward_extra_info": {"reward/anchor/applicable": False}},
                {"reward_score": 0.9, "reward_extra_info": {"reward/anchor": 0.9}},
            ],
            "quality_group": [
                {"reward_score": 0.4, "reward_extra_info": {"reward/quality": 0.4}},
                {"reward_score": 0.6, "reward_extra_info": {"reward/quality": 0.6}},
            ],
        },
    )

    output = await manager._compute_named_model_scores(data)
    assert output.meta_info["reward_names"] == ["anchor", "quality"]
    torch.testing.assert_close(output.batch["rm_scores"], torch.tensor([[0.0, 0.4], [0.9, 0.6]]))
    torch.testing.assert_close(
        output.batch["reward_valid_mask"], torch.tensor([[False, True], [True, True]], dtype=torch.bool)
    )
    assert output.non_tensor_batch["reward/anchor"].tolist() == [None, pytest.approx(0.9)]
    assert output.non_tensor_batch["reward/anchor/applicable"].tolist() == [False, True]

    extra = compute_reward_extra_metrics_diffusion(
        {key: output.non_tensor_batch[key] for key in output.meta_info["reward_extra_keys"]}
    )
    assert extra["critic/reward/anchor/applicable/mean"] == pytest.approx(0.5)
    assert extra["critic/reward/anchor/mean"] == pytest.approx(0.9)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("anchor_info", "match"),
    [
        ({"reward/anchor/applicable": None, "reward/anchor": 0.5}, "applicability flag must be bool"),
        ({"reward/anchor/applicable": 1, "reward/anchor": 0.5}, "applicability flag must be bool"),
        ({"reward/anchor/applicable": True}, "Missing required component reward"),
        ({"reward/anchor/applicable": True, "reward/anchor": float("nan")}, "must be finite"),
    ],
)
async def test_reward_loop_rejects_invalid_component_applicability_and_scores(anchor_info: dict, match: str):
    data = DataProto.from_dict(tensors={"responses": torch.zeros(1, 3, 2, 2, dtype=torch.uint8)})
    manager = _make_named_reward_manager(["anchor"], {"g": [{"reward_score": 0.0, "reward_extra_info": anchor_info}]})
    with pytest.raises(ValueError, match=match):
        await manager._compute_named_model_scores(data)


@pytest.mark.asyncio
async def test_non_named_reward_loop_handles_conditional_rewards_and_lifecycle(monkeypatch):
    out_app = {
        "reward_score": 0.8,
        "reward_extra_info": {"reward/speech": 0.8, "reward/speech/applicable": True, "reward/combined": 0.8},
    }
    out_app_omit = {"reward_score": 0.8, "reward_extra_info": {"reward/speech": 0.8, "reward/combined": 0.8}}
    out_na = {"reward_score": 0.0, "reward_extra_info": {"reward/speech/applicable": False, "reward/combined": 0.0}}

    lifecycle: list[str] = []
    mgr = _make_legacy_reward_manager(lifecycle)
    batch = DataProto.from_dict(tensors={"responses": torch.zeros(2, 3, 4, 4, dtype=torch.uint8)})

    for outputs, expected_scores, expected_flags, use_async in [
        ([out_app, out_na], [pytest.approx(0.8), None], [True, False], False),
        ([out_na, out_app], [None, pytest.approx(0.8)], [False, True], False),
        ([out_na, out_app_omit], [None, pytest.approx(0.8)], [False, True], True),
    ]:
        monkeypatch.setattr(ray, "get", lambda _refs, out=outputs: [out])
        res = await mgr.async_compute_rm_score(batch) if use_async else mgr.compute_rm_score(batch)
        assert "reward/speech" in res.meta_info["reward_extra_keys"]
        assert res.non_tensor_batch["reward/speech"].tolist() == expected_scores
        assert res.non_tensor_batch["reward/speech/applicable"].tolist() == expected_flags

    monkeypatch.setattr(ray, "get", lambda _refs: (_ for _ in ()).throw(RuntimeError("worker crashed")))
    with pytest.raises(RuntimeError, match="worker crashed"):
        mgr.compute_rm_score(batch)
    assert lifecycle == ["wake", "sleep"] * 4


def test_sidecar_and_metrics_persist_valid_mask_and_handle_masked_stats():
    sidecar = tq_utils.DiffusionStepSidecar()
    meta = KVBatchMeta(
        partition_id="train",
        keys=["p0_0_0", "p0_1_0", "p1_0_0", "p1_1_0"],
        tags=[{"gen_batch_seq": 0, "prompt_index": idx // 2} for idx in range(4)],
    )
    rm_scores = torch.tensor([[0.0, 0.4], [0.0, 0.8], [1.0, 0.2], [0.6, 0.6]])
    valid_mask = torch.tensor([[False, True], [False, True], [True, True], [True, True]], dtype=torch.bool)
    data = DataProto.from_dict(
        tensors={"sample_level_scores": rm_scores, "sample_level_rewards": rm_scores, "reward_valid_mask": valid_mask},
        non_tensors={
            "uid": np.array(["p0", "p0", "p1", "p1"], dtype=object),
            "reward/anchor": np.array([None, None, 1.0, 0.6], dtype=object),
            "reward/anchor/applicable": np.array([False, False, True, True], dtype=bool),
            "reward/quality": np.array([0.4, 0.8, 0.2, 0.6], dtype=np.float32),
        },
        meta_info={"reward_extra_keys": ["reward/anchor", "reward/anchor/applicable", "reward/quality"]},
    )

    sidecar.record(meta, data, "direct_preference")
    snapshot = sidecar.build_metrics_dataproto(meta)
    assert snapshot is not None
    torch.testing.assert_close(snapshot.batch["reward_valid_mask"], valid_mask)
    assert "reward_valid_mask" in tq_utils.diffusion_persisted_tq_fields("direct_preference")
    assert "reward_valid_mask" in tq_utils.diffusion_metric_tq_fields("direct_preference")

    metrics = compute_data_metrics_diffusion(data)
    assert metrics["critic/rewards/mean"] == pytest.approx(0.6)
    assert metrics["critic/rewards/min"] == pytest.approx(0.4)
    assert metrics["critic/rewards/max"] == pytest.approx(0.8)
    assert metrics["critic/reward/anchor/mean"] == pytest.approx(0.8)
    assert metrics["critic/reward/anchor/applicable/mean"] == pytest.approx(0.5)
    assert metrics["critic/reward/quality/mean"] == pytest.approx(0.5)

    nan_metrics = compute_data_metrics_diffusion(
        DataProto.from_dict(
            tensors={
                "sample_level_rewards": torch.tensor([[float("nan"), float("nan")], [float("nan"), 0.8]]),
                "reward_valid_mask": torch.tensor([[False, False], [False, True]], dtype=torch.bool),
            },
            non_tensors={"uid": np.array(["p0", "p1"], dtype=object)},
        )
    )
    assert nan_metrics["critic/rewards/mean"] == pytest.approx(0.8)
    assert nan_metrics["critic/rewards/group_size"] == pytest.approx(1.0)

    empty_metrics = compute_data_metrics_diffusion(
        DataProto.from_dict(
            tensors={
                "sample_level_rewards": torch.tensor([[float("nan"), 1.0]]),
                "reward_valid_mask": torch.tensor([[False, False]], dtype=torch.bool),
            },
            non_tensors={"uid": np.array(["p0"], dtype=object)},
        )
    )
    assert empty_metrics["critic/rewards/mean"] == pytest.approx(0.0)
    assert "critic/rewards/group_size" not in empty_metrics

    extra = compute_reward_extra_metrics_diffusion(
        {
            "reward/a/applicable": np.array([True, False, True, False], dtype=bool),
            "reward/b/applicable": [np.bool_(True), None, np.bool_(False)],
        }
    )
    assert extra["critic/reward/a/applicable/mean"] == pytest.approx(0.5)
    assert extra["critic/reward/b/applicable/mean"] == pytest.approx(2.0 / 3.0)


@pytest.mark.parametrize("trainer_cls", [BaseRayDiffusionTrainer, PolicyGradientDiffusionTrainerV1])
def test_validation_alignment_pads_sparse_conditional_columns_both_orders(trainer_cls):
    accum: dict[str, list] = {"reward": [0.4, 0.8]}
    trainer_cls._extend_aligned_reward_extra_infos(
        accum,
        {
            "reward/quality": np.array([0.4, 0.8]),
            "reward/anchor/applicable": np.array([False, False], dtype=bool),
            "reward/anchor/reason": np.array(["no_ref", "no_ref"], dtype=object),
        },
        num_rows=2,
    )
    accum["reward"].extend([0.6, 0.7])
    trainer_cls._extend_aligned_reward_extra_infos(
        accum,
        {
            "reward/quality": np.array([0.6, 0.7]),
            "reward/anchor": np.array([0.9, 0.5]),
            "reward/anchor/applicable": np.array([True, True], dtype=bool),
        },
        num_rows=2,
    )
    assert all(len(col) == 4 for col in accum.values())
    assert accum["reward/anchor"] == [None, None, 0.9, 0.5]
    assert accum["reward/anchor/reason"] == ["no_ref", "no_ref", None, None]
    val_metrics = process_validation_metrics(["ds"] * 4, ["p0", "p0", "p1", "p1"], accum)
    assert val_metrics["ds"]["reward/anchor"]["mean@2"] == pytest.approx(0.7)
    assert val_metrics["ds"]["reward/anchor/applicable"]["mean@2"] == pytest.approx(0.5)

    na_batch = ([0.4, 0.8], {"reward/anchor/applicable": np.array([False, False], dtype=bool)})
    app_batch = ([0.6, 0.7], {"reward/anchor": np.array([0.9, 0.5])})
    for batches, expected_flags in [
        ([na_batch, app_batch], [False, False, True, True]),
        ([app_batch, na_batch], [True, True, False, False]),
    ]:
        ordered: dict[str, list] = {"reward": []}
        for scores, extra in batches:
            ordered["reward"].extend(scores)
            trainer_cls._extend_aligned_reward_extra_infos(ordered, extra, num_rows=2)
        assert ordered["reward/anchor/applicable"] == expected_flags
        metrics = process_validation_metrics(["ds"] * 4, ["p0", "p0", "p1", "p1"], ordered)
        assert metrics["ds"]["reward/anchor/applicable"]["mean@2"] == pytest.approx(0.5)


@pytest.mark.asyncio
async def test_sub_reward_named_applicable_and_errors_not_misclassified():
    data = DataProto.from_dict(tensors={"responses": torch.zeros(2, 3, 2, 2, dtype=torch.uint8)})
    manager = _make_named_reward_manager(
        ["applicable", "errors"],
        {
            "g": [
                {
                    "reward_score": 0.0,
                    "reward_extra_info": {"reward/applicable/applicable": False, "reward/errors/applicable": False},
                },
                {
                    "reward_score": 0.6,
                    "reward_extra_info": {
                        "reward/applicable": 0.2,
                        "reward/applicable/applicable": True,
                        "reward/errors": 0.4,
                        "reward/errors/applicable": True,
                    },
                },
            ]
        },
    )
    output = await manager._compute_named_model_scores(data)
    assert output.non_tensor_batch["reward/applicable"].tolist() == [None, pytest.approx(0.2)]
    assert output.non_tensor_batch["reward/errors"].tolist() == [None, pytest.approx(0.4)]

    train_metrics = compute_reward_extra_metrics_diffusion(
        {key: output.non_tensor_batch[key] for key in output.meta_info["reward_extra_keys"]}
    )
    assert train_metrics["critic/reward/applicable/mean"] == pytest.approx(0.2)
    assert train_metrics["critic/reward/applicable/applicable/mean"] == pytest.approx(0.5)
    assert train_metrics["critic/reward/errors/mean"] == pytest.approx(0.4)
    assert "critic/reward/errors/count" not in train_metrics

    for trainer_cls in (BaseRayDiffusionTrainer, PolicyGradientDiffusionTrainerV1):
        accum: dict[str, list] = {"reward": [0.0]}
        trainer_cls._extend_aligned_reward_extra_infos(
            accum, {"reward/applicable/applicable": np.array([False], dtype=bool)}, num_rows=1
        )
        accum["reward"].extend([0.2])
        trainer_cls._extend_aligned_reward_extra_infos(
            accum,
            {"reward/applicable": np.array([0.2]), "reward/applicable/applicable": np.array([True], dtype=bool)},
            num_rows=1,
        )
        assert accum["reward/applicable"] == [None, pytest.approx(0.2)]
        assert process_validation_metrics(["ds", "ds"], ["p0", "p1"], accum)["ds"]["reward/applicable"][
            "mean@1"
        ] == pytest.approx(0.2)


@pytest.mark.asyncio
async def test_sequence_diagnostic_omitted_on_inapplicable_sample_does_not_crash(monkeypatch):
    res0 = {"reward_score": 0.0, "reward_extra_info": {"reward/anchor/applicable": False, "reward/combined": 0.0}}
    res1 = {
        "reward_score": 0.9,
        "reward_extra_info": {
            "reward/anchor": 0.9,
            "reward/anchor/applicable": True,
            "reward/anchor/frame_scores": [0.8, 1.0],
            "reward/combined": 0.9,
        },
    }
    data = DataProto.from_dict(tensors={"responses": torch.zeros(2, 3, 4, 4, dtype=torch.uint8)})
    named_out = await _make_named_reward_manager(["anchor"], {"all": [res0, res1]})._compute_named_model_scores(data)
    assert named_out.non_tensor_batch["reward/anchor/frame_scores"].shape == (2,)
    assert named_out.non_tensor_batch["reward/anchor/frame_scores"].tolist() == [None, [0.8, 1.0]]

    monkeypatch.setattr(ray, "get", lambda _refs: [[res0, res1]])
    assert _make_legacy_reward_manager().compute_rm_score(data).non_tensor_batch[
        "reward/anchor/frame_scores"
    ].tolist() == [None, [0.8, 1.0]]

    diff_worker = _make_diff_worker()
    post_dp = diff_worker._postprocess(
        [_make_diff_output(r["reward_score"], r["reward_extra_info"]) for r in (res0, res1)]
    )
    assert post_dp.non_tensor_batch["reward/anchor/frame_scores"].tolist() == [None, [0.8, 1.0]]

    dp_w0 = diff_worker._postprocess([_make_diff_output(res1["reward_score"], res1["reward_extra_info"])] * 2)
    dp_w1 = diff_worker._postprocess([_make_diff_output(res0["reward_score"], res0["reward_extra_info"])] * 2)
    loop_mgr = object.__new__(DiffusionAgentLoopManager)
    loop_mgr.agent_loop_workers = [_make_fake_worker(dp_w0), _make_fake_worker(dp_w1)]
    concat_dp = await DiffusionAgentLoopManager.generate_sequences.__wrapped__(
        loop_mgr, DataProto.from_dict(tensors={"prompts": torch.zeros(4, 4, dtype=torch.long)})
    )
    assert concat_dp.non_tensor_batch["reward/anchor/frame_scores"].tolist() == [[0.8, 1.0], [0.8, 1.0], None, None]

    comp_worker = object.__new__(CompositeAgentLoopWorker)
    ar_dp = comp_worker._postprocess_ar(
        [_make_ar_output(r["reward_score"], r["reward_extra_info"]) for r in (res0, res1)]
    )
    assert ar_dp.non_tensor_batch["reward/anchor/frame_scores"].tolist() == [None, [0.8, 1.0]]


@pytest.mark.asyncio
async def test_multi_worker_agent_loop_managers_align_conditional_rewards():
    assert BaseRayDiffusionTrainer._builtin_agent_loop_manager(object()) is DiffusionAgentLoopManager
    assert CompositePolicyGradientRayTrainer._builtin_agent_loop_manager(object()) is CompositeAgentLoopManager

    diff_worker = _make_diff_worker()
    dp_w0 = diff_worker._postprocess(
        [
            _make_diff_output(0.4, {"reward/quality": 0.4, "reward/anchor/applicable": False, "reward/combined": 0.4}),
            _make_diff_output(0.8, {"reward/quality": 0.8, "reward/anchor/applicable": False, "reward/combined": 0.8}),
        ]
    )
    dp_w1 = diff_worker._postprocess(
        [
            _make_diff_output(
                1.4,
                {"reward/quality": 0.5, "reward/anchor": 0.9, "reward/anchor/applicable": True, "reward/combined": 1.4},
            ),
            _make_diff_output(
                1.1,
                {"reward/quality": 0.6, "reward/anchor": 0.5, "reward/anchor/applicable": True, "reward/combined": 1.1},
            ),
        ]
    )
    mgr = object.__new__(DiffusionAgentLoopManager)
    mgr.agent_loop_workers = [_make_fake_worker(dp_w0), _make_fake_worker(dp_w1)]
    merged = await DiffusionAgentLoopManager.generate_sequences.__wrapped__(
        mgr, DataProto.from_dict(tensors={"prompts": torch.zeros(4, 4, dtype=torch.long)})
    )
    assert merged.meta_info["reward_extra_keys"] == [
        "reward/anchor",
        "reward/anchor/applicable",
        "reward/combined",
        "reward/quality",
    ]
    assert merged.non_tensor_batch["reward/anchor"].tolist() == [None, None, pytest.approx(0.9), pytest.approx(0.5)]
    assert merged.non_tensor_batch["reward/anchor/applicable"].tolist() == [False, False, True, True]

    dp_b0 = diff_worker._postprocess([_make_diff_output(0.8, {"reward/anchor": 0.8, "reward/combined": 0.8})])
    dp_b1 = diff_worker._postprocess(
        [_make_diff_output(0.0, {"reward/anchor/applicable": False, "reward/combined": 0.0})]
    )
    comp_worker = object.__new__(CompositeAgentLoopWorker)
    ar_w0 = comp_worker._postprocess_ar([_make_ar_output(0.8, {"reward/ar": 0.8, "reward/anchor": 0.8})])
    ar_w1 = comp_worker._postprocess_ar([_make_ar_output(0.0, {"reward/ar": 0.0, "reward/anchor/applicable": False})])

    comp_mgr = object.__new__(CompositeAgentLoopManager)
    comp_mgr.agent_loop_workers = [_make_fake_worker((ar_w0, dp_b0)), _make_fake_worker((ar_w1, dp_b1))]
    ar_batch, diff_batch = await CompositeAgentLoopManager.generate_sequences.__wrapped__(
        comp_mgr, DataProto.from_dict(tensors={"prompts": torch.zeros(2, 4, dtype=torch.long)})
    )
    for out_batch in (ar_batch, diff_batch):
        assert out_batch.non_tensor_batch["reward/anchor"].tolist() == [pytest.approx(0.8), None]
        assert out_batch.non_tensor_batch["reward/anchor/applicable"].tolist() == [True, False]


@pytest.mark.parametrize("trainer_cls", [CompositePolicyGradientRayTrainer, PolicyGradientDiffusionTrainerV1Sync])
def test_composite_ar_conditional_rewards_extract_detach_and_unpack(trainer_cls):
    trainer = object.__new__(trainer_cls)
    combined_reward = DataProto.from_dict(
        tensors={"rm_scores": torch.tensor([[0.4], [0.5], [1.0], [1.2]])},
        non_tensors={
            "reward/combined": np.array([0.4, 0.5, 1.0, 1.2], dtype=np.float32),
            "reward/anchor": np.array([None, None, 0.6, 0.8], dtype=object),
            "reward/anchor/applicable": np.array([False, False, True, True], dtype=bool),
        },
        meta_info={"reward_extra_keys": ["reward/combined", "reward/anchor", "reward/anchor/applicable"]},
    )
    ar_out = DataProto.from_dict(tensors={"responses": torch.zeros(2, 4, dtype=torch.long)})
    trainer._extract_ar_reward_tensor(combined_reward, ar_out, avg_size=2)
    assert ar_out.non_tensor_batch["reward/anchor"].tolist() == [None, pytest.approx(0.7)]
    assert ar_out.non_tensor_batch["reward/anchor/applicable"].tolist() == [False, True]
    assert ar_out.meta_info["reward_extra_keys"].count("reward/combined") == 1

    ar_reward = DataProto.from_dict(
        tensors={"rm_scores": torch.tensor([[0.4], [0.5], [1.0], [1.2]])},
        non_tensors={
            "reward/combined": np.array([0.4, 0.5, 1.0, 1.2], dtype=np.float32),
            "reward/ar": np.array([None, None, 0.6, 0.8], dtype=object),
            "reward/ar/applicable": np.array([False, False, True, True], dtype=bool),
            "reward/ar_extra": np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32),
        },
        meta_info={"reward_extra_keys": ["reward/combined", "reward/ar", "reward/ar/applicable", "reward/ar_extra"]},
    )
    ar_cond = DataProto.from_dict(tensors={"responses": torch.zeros(2, 4, dtype=torch.long)})
    trainer._extract_ar_reward_tensor(ar_reward, ar_cond, avg_size=2)
    torch.testing.assert_close(ar_cond.batch["rm_scores"], torch.tensor([[0.0], [0.7]]))
    assert ar_cond.non_tensor_batch["reward/ar"].tolist() == [None, pytest.approx(0.7)]
    assert ar_cond.non_tensor_batch["reward/ar/applicable"].tolist() == [False, True]
    assert "reward/ar_extra" in ar_reward.non_tensor_batch and "reward/ar" not in ar_reward.non_tensor_batch


def test_composite_ar_unpack_and_streaming_detach_preserve_sibling_keys():
    ar_batch = DataProto.from_dict(
        tensors={"rm_scores": torch.tensor([[0.9], [0.0]])},
        non_tensors={
            "reward_extra_info": np.array(
                [
                    {"reward/combined": 0.9, "reward/anchor": 0.9},
                    {"reward/combined": 0.0, "reward/anchor/applicable": False},
                ],
                dtype=object,
            )
        },
    )
    PolicyGradientDiffusionTrainerV1._unpack_ar_reward_extra_info(ar_batch)
    _, ar_extra = extract_reward(ar_batch)
    accum: dict[str, list] = {"reward": [0.9, 0.0]}
    PolicyGradientDiffusionTrainerV1._extend_aligned_reward_extra_infos(accum, ar_extra, num_rows=2)
    assert accum["reward/anchor/applicable"] == [True, False]
    assert process_validation_metrics(["ds", "ds"], ["p0", "p1"], accum)["ds"]["reward/anchor/applicable"][
        "mean@1"
    ] == pytest.approx(0.5)

    cworker = object.__new__(CompositeAgentLoopWorker)
    cworker.reward_loop_worker_handles = [object()]
    ar_internal, diff_internals = _apply_ar_trace(
        cworker,
        [
            {"reward/combined": 0.4, "reward/ar/applicable": False, "reward/ar_extra": 0.2},
            {"reward/combined": 1.2, "reward/ar": 0.8, "reward/ar/applicable": True, "reward/ar_extra": 0.5},
        ],
    )
    assert ar_internal.ar_reward_score == pytest.approx(0.8)
    assert ar_internal.extra_fields["reward_extra_info"]["reward/ar"] == pytest.approx(0.8)
    assert ar_internal.extra_fields["reward_extra_info"]["reward/ar/applicable"] == pytest.approx(0.5)
    for item in diff_internals:
        assert "reward/ar" not in item.extra_fields["reward_extra_info"]
        assert "reward/ar/applicable" not in item.extra_fields["reward_extra_info"]
        assert "reward/ar_extra" in item.extra_fields["reward_extra_info"]


def test_composite_ar_error_rate_parity_across_all_four_paths():
    batch_reward = DataProto.from_dict(
        tensors={"rm_scores": torch.tensor([[0.0], [0.0], [1.0], [1.0], [1.0], [1.0], [1.0], [1.0]])},
        non_tensors={
            "reward/combined": np.array([0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32),
            "reward/ar": np.array([0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32),
            "reward/ar/errors": np.array([1, 1, None, None, None, None, None, None], dtype=object),
        },
        meta_info={"reward_extra_keys": ["reward/combined", "reward/ar", "reward/ar/errors"]},
    )
    assert compute_reward_extra_metrics_diffusion(
        {"reward/ar/errors": batch_reward.non_tensor_batch["reward/ar/errors"]}
    ) == {"critic/reward/ar/errors/count": 2, "critic/reward/ar/errors/mean": pytest.approx(0.25)}

    ar_coloc = DataProto.from_dict(tensors={"responses": torch.zeros(2, 4, dtype=torch.long)})
    extract_ar_reward_tensor(batch_reward, ar_coloc, avg_size=4)

    worker = object.__new__(CompositeAgentLoopWorker)
    worker.reward_loop_worker_handles = [object()]
    err_rollout = {"reward/combined": 0.0, "reward/ar": 0.0, "reward/ar/errors": 1}
    ok_rollout = {"reward/combined": 1.0, "reward/ar": 1.0}
    t0_int, _ = _apply_ar_trace(worker, [err_rollout, err_rollout, ok_rollout, ok_rollout])
    t1_int, _ = _apply_ar_trace(worker, [ok_rollout] * 4)

    t0_item = _make_ar_output(t0_int.ar_reward_score, t0_int.extra_fields["reward_extra_info"])
    t1_item = _make_ar_output(t1_int.ar_reward_score, t1_int.extra_fields["reward_extra_info"])

    ar_stream = worker._postprocess_ar([t0_item, t1_item])
    ar_aligned = DataProto.concat(
        align_reward_extra_chunks([worker._postprocess_ar([t0_item]), worker._postprocess_ar([t1_item])])
    )
    ar_tq = DataProto.from_dict(
        tensors={"rm_scores": torch.tensor([[0.5], [1.0]])},
        non_tensors={
            "reward_extra_info": np.array(
                [t0_int.extra_fields["reward_extra_info"], t1_int.extra_fields["reward_extra_info"]], dtype=object
            )
        },
    )
    PolicyGradientDiffusionTrainerV1._unpack_ar_reward_extra_info(ar_tq)

    for ar_batch in (ar_coloc, ar_stream, ar_aligned, ar_tq):
        _, extra = extract_reward(ar_batch)
        col = extra["reward/ar/errors"]
        assert col.tolist() == [pytest.approx(0.5), pytest.approx(0.0)]
        assert compute_reward_extra_metrics_diffusion({"reward/ar/errors": col}) == {
            "critic/reward/ar/errors/count": 1,
            "critic/reward/ar/errors/mean": pytest.approx(0.25),
        }
        accum: dict[str, list] = {"reward": [0.5, 1.0]}
        extend_aligned_reward_extra_infos(accum, extra, num_rows=2)
        val_metrics = process_validation_metrics(["ds", "ds"], ["p0", "p1"], accum)
        assert val_metrics["ds"]["reward/ar/errors"]["mean@1"] == pytest.approx(0.25)

    assert compute_reward_extra_metrics_diffusion({"reward/ar/errors": np.array([0.0, 0.0])}) == {
        "critic/reward/ar/errors/count": 0,
        "critic/reward/ar/errors/mean": pytest.approx(0.0),
    }

    opt_int, _ = _apply_ar_trace(
        worker,
        [
            {"reward/combined": 0.0, "reward/opt": 0.0, "reward/opt/errors": 1, "reward/errors": 0.8},
            *[{"reward/combined": 1.0, "reward/opt": 1.0}] * 3,
        ],
    )
    assert opt_int.extra_fields["reward_extra_info"]["reward/opt/errors"] == pytest.approx(0.25)
    assert opt_int.extra_fields["reward_extra_info"]["reward/errors"] == pytest.approx(0.8)

    for batches in (
        ({"reward/ar/errors": np.array([0.5]), "reward/opt/errors": np.array([1.0, 0.0])}, {}),
        ({}, {"reward/ar/errors": np.array([0.5]), "reward/opt/errors": np.array([1.0, 0.0])}),
    ):
        ar_accum: dict[str, list] = {"reward": []}
        diff_accum: dict[str, list] = {"reward": []}
        for batch_extra in batches:
            ar_accum["reward"].append(1.0)
            extend_aligned_reward_extra_infos(
                ar_accum,
                {k: v for k, v in batch_extra.items() if k == "reward/ar/errors"},
                num_rows=1,
            )
            diff_accum["reward"].extend([1.0, 1.0])
            extend_aligned_reward_extra_infos(
                diff_accum,
                {k: v for k, v in batch_extra.items() if k == "reward/opt/errors"},
                num_rows=2,
            )
        ar_val = process_validation_metrics(["ds", "ds"], ["p0", "p1"], ar_accum)
        diff_val = process_validation_metrics(["ds"] * 4, ["p0", "p1", "p2", "p3"], diff_accum)
        assert ar_val["ds"]["reward/ar/errors"]["mean@1"] == pytest.approx(0.25)
        assert diff_val["ds"]["reward/opt/errors"]["mean@1"] == pytest.approx(0.25)

    _, explicit_none_cols = build_reward_extra_batch(
        [
            {"reward/opt": 0.0, "reward/opt/errors": 1},
            {"reward/opt": 1.0, "reward/opt/errors": None},
        ]
    )
    assert explicit_none_cols["reward/opt/errors"].tolist() == [1.0, 0.0]
    none_accum: dict[str, list] = {"reward": [0.0, 1.0]}
    extend_aligned_reward_extra_infos(none_accum, {"reward/opt/errors": np.array([1, None], dtype=object)}, num_rows=2)
    none_val = process_validation_metrics(["ds", "ds"], ["p0", "p1"], none_accum)
    assert none_val["ds"]["reward/opt/errors"]["mean@1"] == pytest.approx(0.5)
