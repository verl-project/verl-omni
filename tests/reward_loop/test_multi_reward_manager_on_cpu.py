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
"""CPU tests for modality-neutral multi-reward aggregation."""

import inspect
import math
import os
import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from verl import DataProto

from verl_omni.protocol.rollout_media import ArtifactContractError, MediaArtifact, MediaSpec, artifact_fields
from verl_omni.reward_loop.reward_manager.media import _reward_extra_info
from verl_omni.reward_loop.reward_manager.multi import MultiRewardManager, MultiVisualRewardManager, _filter_kwargs
from verl_omni.reward_loop.reward_manager.visual import VisualRewardManager

# Path to this file — load_extern_object will import dummy functions from here.
DUMMY_REWARDS_PATH = "tests/reward_loop/test_multi_reward_manager_on_cpu.py"


# ---------------------------------------------------------------------------
# Dummy reward functions (loaded by MultiRewardManager via load_extern_object)
# ---------------------------------------------------------------------------


def reward_fixed_score(data_source, solution_image, ground_truth, extra_info):
    """Always returns 0.5."""
    return 0.5


def reward_dict_result(data_source, ground_truth):
    """Returns a dict with score and extra metadata."""
    return {"score": 1.0, "detail": "perfect"}


def reward_configured_score(score, as_dict):
    return {"score": score, "detail": "invalid"} if as_dict else score


def reward_raises(data_source, solution_image, ground_truth, extra_info):
    """Always raises to test error handling."""
    raise ValueError("intentional failure")


def reward_requires_audio(data_source, solution_image, ground_truth, extra_info):
    """Exercise a real artifact selection failure, not an optional network failure."""
    from verl_omni.utils.reward_score.clap import _get_audio

    _get_audio(extra_info)
    return {"score": 1.0}


async def reward_async(data_source, solution_image, ground_truth, extra_info):
    """Async reward that returns 0.8."""
    return 0.8


async def reward_asserts_uint8_contract(data_source, solution_image, ground_truth, extra_info):
    """Verify reward managers preserve the uint8 response contract."""
    assert solution_image.dtype == torch.uint8
    return int(solution_image[0, 0, 0])


async def reward_asserts_float_latent_contract(data_source, solution_image, ground_truth, extra_info):
    """Verify reward managers preserve floating-point latent responses."""
    assert solution_image.dtype == torch.float32
    assert solution_image.shape == (16, 2, 2)
    return float(solution_image[0, 0, 0])


async def reward_uses_named_engine_router(reward_router_address, model_name):
    assert reward_router_address == "engine-router"
    assert model_name == "ocr-model"
    return {"score": 0.6, "backend": "engine-function"}


async def reward_captures_model_tokenizer(reward_model_tokenizer):
    return {"score": 0.5, "tokens": reward_model_tokenizer.encode("one two", add_special_tokens=False)}


async def reward_captures_ocr_request(
    data_source,
    solution_image,
    ground_truth,
    extra_info,
    reward_router_address,
    model_name,
    sampling_params,
    reward_model_tokenizer=None,
):
    del data_source, solution_image, ground_truth, extra_info, reward_model_tokenizer
    return {
        "score": 0.5,
        "request": {
            "reward_router_address": reward_router_address,
            "model_name": model_name,
            "sampling_params": sampling_params,
        },
    }


async def reward_captures_sampling_params(**kwargs):
    return {"score": 0.5, "has_sampling_params": "sampling_params" in kwargs}


def build_ocr_user_prompt() -> str:
    """Return an OCR user prompt loaded through pkg://."""
    return "Prompt from the test-module builder."


async def reward_uses_legacy_router(reward_router_address, model_name, sampling_params):
    assert reward_router_address == "legacy-router"
    assert model_name == "legacy-model"
    assert sampling_params == {"max_tokens": 321, "seed": 17}
    return 0.65


async def reward_uses_tuned_legacy_router(reward_router_address, model_name, sampling_params):
    assert reward_router_address == "legacy-router"
    assert model_name == "legacy-model"
    assert sampling_params == {
        "max_tokens": 321,
        "top_k": 5,
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": 17,
    }
    return 0.65


async def reward_uses_native_model(reward_model, ground_truth, solution_image):
    output = await reward_model.infer(prompt=ground_truth, image=solution_image)
    return {"score": output["value"], "backend": "native-function"}


class _NativeModelExecutor:
    def reward_kwargs(self):
        return {"reward_model": self}

    async def infer(self, prompt, image):
        assert prompt == "hello"
        assert image.dtype == torch.uint8
        return {"value": 0.75}


class _EngineRouterClient:
    tokenizer = SimpleNamespace(encode=lambda text, add_special_tokens: text.split())

    def reward_kwargs(self):
        return {"reward_router_address": "engine-router", "model_name": "ocr-model"}


class _EngineRouterClientWithoutTokenizer(_EngineRouterClient):
    @property
    def tokenizer(self):
        raise AssertionError("the tokenizer loads only for a scorer that declares it")


class _EngineRouterClientWithBrokenTokenizer(_EngineRouterClient):
    @property
    def tokenizer(self):
        raise OSError("no tokenizer files")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_config(reward_functions: dict):
    """Build a minimal config with reward_functions populated."""
    with initialize_config_dir(config_dir=os.path.abspath("verl_omni/trainer/config"), version_base=None):
        config = compose(config_name="diffusion_trainer")

    config.reward.reward_functions = OmegaConf.create(reward_functions)
    config.reward.reward_model.enable = False
    return config


def _make_single_data(data_source: str = "test_source") -> DataProto:
    """Create a single-item DataProto for run_single."""
    return DataProto.from_dict(
        tensors={"responses": torch.randint(256, (1, 3, 64, 64), dtype=torch.uint8)},
        non_tensors={
            "data_source": [data_source],
            "reward_model": [{"ground_truth": "hello"}],
            "media_kind": ["image"],
            "extra_info": [{}],
        },
    )


def _build_manager(reward_functions: dict) -> MultiVisualRewardManager:
    config = _make_config(reward_functions)
    tokenizer = MagicMock()
    return MultiVisualRewardManager(config, tokenizer, compute_score=None)


def test_optional_reward_does_not_swallow_artifact_contract_errors():
    from verl_omni.protocol.rollout_media import ArtifactContractError

    manager = _build_manager(
        {"audio": {"path": DUMMY_REWARDS_PATH, "name": "reward_requires_audio", "required": False}}
    )
    with pytest.raises(ArtifactContractError, match="audio.*absent"):
        manager.loop.run_until_complete(manager.run_single(_make_single_data()))


def _build_visual_latent_manager() -> VisualRewardManager:
    config = _make_config({})
    OmegaConf.update(config, "actor_rollout_ref.rollout.pipeline.output_type", "latent", force_add=True)
    return VisualRewardManager(config, MagicMock(), reward_asserts_float_latent_contract)


def _build_latent_multi_manager() -> MultiVisualRewardManager:
    manager = _build_manager(
        {
            "latent": {
                "path": DUMMY_REWARDS_PATH,
                "name": "reward_asserts_float_latent_contract",
                "weight": 1.0,
            }
        }
    )
    OmegaConf.update(manager.config, "actor_rollout_ref.rollout.pipeline.output_type", "latent", force_add=True)
    return manager


def _build_visual_pixel_manager() -> VisualRewardManager:
    return VisualRewardManager(_make_config({}), MagicMock(), reward_asserts_uint8_contract)


def _build_pixel_multi_manager() -> MultiVisualRewardManager:
    return _build_manager(
        {
            "pixel": {
                "path": DUMMY_REWARDS_PATH,
                "name": "reward_asserts_uint8_contract",
                "weight": 1.0,
            }
        }
    )


# ---------------------------------------------------------------------------
# _filter_kwargs
# ---------------------------------------------------------------------------


class TestFilterKwargs:
    def test_filters_to_declared_params(self):
        import inspect

        def fn(a, b):
            pass

        sig = inspect.signature(fn)
        result = _filter_kwargs({"a": 1, "b": 2, "c": 3}, sig)
        assert result == {"a": 1, "b": 2}

    def test_passes_all_when_var_keyword(self):
        import inspect

        def fn(a, **kwargs):
            pass

        sig = inspect.signature(fn)
        result = _filter_kwargs({"a": 1, "b": 2, "c": 3}, sig)
        assert result == {"a": 1, "b": 2, "c": 3}


# ---------------------------------------------------------------------------
# MultiRewardManager.run_single
# ---------------------------------------------------------------------------


class TestVisualRewardManagerDefaults:
    def test_default_jpeg_reward_accepts_manager_call_contract(self):
        manager = VisualRewardManager(_make_config({}), MagicMock(), compute_score=None)
        data = _make_single_data(data_source="jpeg_compressibility")
        data.batch["responses"] = torch.zeros_like(data.batch["responses"])

        result = manager.loop.run_until_complete(manager.run_single(data))

        assert result["reward_score"] < 0
        assert result["reward_extra_info"]["acc"] == pytest.approx(result["reward_score"])


class TestMultiRewardManagerRunSingle:
    @pytest.mark.parametrize("deterministic", [False, True])
    @pytest.mark.parametrize("explicit_sampling", [None, {"max_tokens": 17, "seed": 9, "temperature": 0.2}])
    def test_fallback_ocr_preserves_upstream_sampling_and_explicit_overrides(
        self, monkeypatch, deterministic, explicit_sampling
    ):
        from verl_omni.utils.reward_score import genrm_ocr, vlm_as_a_judge

        requests = []

        async def chat_complete(router_address, chat_complete_request, session=None):
            assert router_address == "engine-router"
            requests.append(chat_complete_request)
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="hello"))])

        monkeypatch.setattr(vlm_as_a_judge, "_post_chat_completion", chat_complete)
        entry = {"path": "pkg://verl_omni.utils.reward_score.genrm_ocr", "name": "compute_score_ocr"}
        if explicit_sampling is not None:
            entry["sampling_params"] = explicit_sampling
        config = _make_config({"ocr": entry})
        config.reward.reward_model.enable = True
        config.reward.reward_model.model_path = "ocr-model"
        config.reward.reward_model.rollout.response_length = 2048
        config.reward.reward_model.rollout.full_determinism = deterministic
        config.reward.reward_model.rollout.seed = 42
        manager = MultiVisualRewardManager(
            config, MagicMock(), compute_score=None, reward_router_address="engine-router"
        )
        data = _make_single_data()

        expected_sampling = {"max_tokens": 2048}
        if deterministic:
            expected_sampling["seed"] = 42
        if explicit_sampling is not None:
            expected_sampling = explicit_sampling
        item = data[0]
        baseline_extra_info = _reward_extra_info(item)
        previous = manager.loop.run_until_complete(
            genrm_ocr.compute_score_ocr(
                data_source="test_source",
                solution_image=item.batch["responses"],
                ground_truth="hello",
                extra_info=baseline_extra_info,
                reward_router_address="engine-router",
                model_name="ocr-model",
                sampling_params=expected_sampling,
            )
        )
        current = manager.loop.run_until_complete(manager.run_single(data))

        assert len(requests) == 2
        assert requests[1] == requests[0]
        assert requests[0]["max_tokens"] == (2048 if explicit_sampling is None else 17)
        if explicit_sampling is not None:
            assert requests[0]["seed"] == 9
        elif deterministic:
            assert requests[0]["seed"] == 42
        else:
            assert "seed" not in requests[0]
        assert current["reward_score"] == previous["score"] == 1.0

    @pytest.mark.parametrize("deterministic", [False, True])
    @pytest.mark.parametrize("inherit", [False, True])
    def test_existing_named_ocr_preserves_scorer_defaults_unless_recipe_opts_in(
        self, monkeypatch, deterministic, inherit
    ):
        from verl_omni.utils.reward_score import genrm_ocr, vlm_as_a_judge

        requests = []

        async def chat_complete(router_address, chat_complete_request, session=None):
            requests.append(chat_complete_request)
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="test"))])

        monkeypatch.setattr(vlm_as_a_judge, "_post_chat_completion", chat_complete)
        entry = {"path": "pkg://verl_omni.utils.reward_score.genrm_ocr", "name": "compute_score_ocr"}
        if inherit:
            entry["use_rollout_sampling_params"] = True
        config = _make_config({"ocr": entry})
        config.reward.reward_model.rollout.response_length = 2048
        config.reward.reward_model.rollout.full_determinism = deterministic
        config.reward.reward_model.rollout.seed = 42
        config.reward.models = OmegaConf.create({"ocr": {"backend": "engine"}})
        manager = MultiVisualRewardManager(config, MagicMock(), compute_score=None)
        manager.set_reward_executors({"ocr": _EngineRouterClient()}, None)
        data = _make_single_data()

        # The original named path passed router/model only, leaving sampling to the scorer.
        item = data[0]
        manager.loop.run_until_complete(
            genrm_ocr.compute_score_ocr(
                data_source="test",
                solution_image=item.batch["responses"],
                ground_truth="test",
                extra_info=_reward_extra_info(item),
                reward_router_address="engine-router",
                model_name="ocr-model",
            )
        )
        manager.loop.run_until_complete(manager.run_single(data))
        previous, current = requests
        assert previous["max_tokens"] == 256
        if not inherit:
            assert current == previous
        else:
            assert current["max_tokens"] == 2048
            if deterministic:
                assert current["seed"] == 42
            else:
                assert "seed" not in current

    def test_genrm_ocr_user_prompt_is_per_reward_term(self, monkeypatch):
        from verl_omni.utils.reward_score import genrm_ocr, vlm_as_a_judge

        requests = []

        async def chat_complete(router_address, chat_complete_request, session=None):
            requests.append(chat_complete_request)
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="hello"))])

        monkeypatch.setattr(vlm_as_a_judge, "_post_chat_completion", chat_complete)
        scorer_path = "pkg://verl_omni.utils.reward_score.genrm_ocr"
        config = _make_config(
            {
                "ocr_default": {
                    "model": "ocr_engine",
                    "path": scorer_path,
                    "name": "compute_score_ocr",
                },
                "ocr_literal": {
                    "model": "ocr_engine",
                    "path": scorer_path,
                    "name": "compute_score_ocr",
                    "user_prompt": "Read the text in this image.",
                },
                "ocr_pkg": {
                    "model": "ocr_engine",
                    "path": scorer_path,
                    "name": "compute_score_ocr",
                    "user_prompt": "pkg://tests.reward_loop.test_multi_reward_manager_on_cpu.build_ocr_user_prompt",
                },
            }
        )
        config.reward.models = OmegaConf.create({"ocr_engine": {"backend": "engine"}})
        manager = MultiVisualRewardManager(config, MagicMock(), compute_score=None)
        manager.set_reward_executors({"ocr_engine": _EngineRouterClient()}, None)
        data = _make_single_data()
        item = data[0]

        manager.loop.run_until_complete(
            genrm_ocr.compute_score_ocr(
                data_source="test",
                solution_image=item.batch["responses"],
                ground_truth="hello",
                extra_info=_reward_extra_info(item),
                reward_router_address="engine-router",
                model_name="ocr-model",
            )
        )
        manager.loop.run_until_complete(manager.run_single(data))

        baseline, default, literal, package = requests
        assert default == baseline
        assert default["messages"][0] == {"role": "system", "content": "You are a helpful assistant."}
        assert default["messages"][1]["content"][1] == {"type": "text", "text": genrm_ocr.DEFAULT_GRM_PROMPT}
        assert literal["messages"][1]["content"][1]["text"] == "Read the text in this image."
        assert package["messages"][1]["content"][1]["text"] == "Prompt from the test-module builder."
        assert all(request["messages"][0] == default["messages"][0] for request in requests)

    def test_named_engine_preserves_explicit_scorer_sampling_params(self):
        explicit = {"max_tokens": 7, "temperature": 0.2}
        config = _make_config(
            {
                "ocr": {
                    "path": DUMMY_REWARDS_PATH,
                    "name": "reward_captures_ocr_request",
                    "sampling_params": explicit,
                    "use_rollout_sampling_params": True,
                }
            }
        )
        config.reward.models = OmegaConf.create(
            {"ocr": {"backend": "engine", "rollout": {"response_length": 321, "full_determinism": True}}}
        )
        manager = MultiVisualRewardManager(config, MagicMock(), compute_score=None)
        manager.set_reward_executors({"ocr": _EngineRouterClient()}, None)

        result = manager.loop.run_until_complete(manager.run_single(_make_single_data()))

        assert result["reward_extra_info"]["reward/ocr/request"]["sampling_params"] == explicit

    def test_named_engine_sampling_resolves_config_interpolations(self):
        config = _make_config(
            {
                "ocr": {
                    "path": DUMMY_REWARDS_PATH,
                    "name": "reward_captures_ocr_request",
                    "use_rollout_sampling_params": True,
                }
            }
        )
        config.reward.reward_model.rollout.response_length = "${data.max_response_length}"
        config.reward.models = OmegaConf.create(
            {"ocr": {"backend": "engine", "rollout": {"full_determinism": True, "seed": "${data.seed}"}}}
        )
        manager = MultiVisualRewardManager(config, MagicMock(), compute_score=None)
        manager.set_reward_executors({"ocr": _EngineRouterClient()}, None)

        result = manager.loop.run_until_complete(manager.run_single(_make_single_data()))

        assert result["reward_extra_info"]["reward/ocr/request"]["sampling_params"] == {
            "max_tokens": config.data.max_response_length,
            "seed": config.data.seed,
        }

    def test_named_engine_ocr_request_matches_legacy_sampling_contract(self):
        legacy_config = _make_config({})
        legacy_config.reward.reward_model.enable = True
        legacy_config.reward.reward_model.model_path = "ocr-model"
        legacy_config.reward.reward_model.rollout.response_length = 32
        legacy_config.reward.reward_model.rollout.full_determinism = True
        legacy_config.reward.reward_model.rollout.seed = 123
        legacy_manager = VisualRewardManager(
            legacy_config,
            MagicMock(),
            reward_captures_ocr_request,
            reward_router_address="engine-router",
        )

        named_config = _make_config(
            {
                "ocr": {
                    "model": "ocr_engine",
                    "use_rollout_sampling_params": True,
                    "path": DUMMY_REWARDS_PATH,
                    "name": "reward_captures_ocr_request",
                }
            }
        )
        named_config.reward.models = OmegaConf.create(
            {
                "ocr_engine": {
                    "backend": "engine",
                    "model_path": "ocr-model",
                    "rollout": {"response_length": 32, "full_determinism": True, "seed": 123},
                }
            }
        )
        named_config.reward.reward_model.rollout.response_length = 64
        named_config.reward.reward_model.rollout.full_determinism = True
        named_config.reward.reward_model.rollout.seed = 777
        named_manager = MultiVisualRewardManager(named_config, MagicMock(), compute_score=None)
        named_manager.set_reward_executors({"ocr_engine": _EngineRouterClient()}, None)

        legacy_result = legacy_manager.loop.run_until_complete(legacy_manager.run_single(_make_single_data()))
        named_result = named_manager.loop.run_until_complete(named_manager.run_single(_make_single_data()))

        assert named_result["reward_score"] == legacy_result["reward_score"]
        assert named_result["reward_extra_info"]["reward/ocr"] == legacy_result["reward_score"]
        assert named_result["reward_extra_info"]["reward/ocr/request"] == legacy_result["reward_extra_info"]["request"]

    def test_named_native_scorer_does_not_receive_engine_sampling_params(self):
        config = _make_config(
            {
                "quality": {
                    "model": "quality_model",
                    "path": DUMMY_REWARDS_PATH,
                    "name": "reward_captures_sampling_params",
                }
            }
        )
        config.reward.models = OmegaConf.create({"quality_model": {"backend": "native"}})
        manager = MultiVisualRewardManager(config, MagicMock(), compute_score=None)
        manager.set_reward_executors(None, {"quality_model": MagicMock(reward_kwargs=MagicMock(return_value={}))})

        result = manager.loop.run_until_complete(manager.run_single(_make_single_data()))

        assert result["reward_extra_info"]["reward/quality/has_sampling_params"] is False

    @pytest.mark.parametrize("manager_factory", [_build_visual_latent_manager, _build_latent_multi_manager])
    def test_float_latent_response_is_forwarded_to_reward(self, manager_factory):
        manager = manager_factory()
        data = _make_single_data()
        data.batch["responses"] = torch.full((1, 16, 2, 2), 0.5)

        result = manager.loop.run_until_complete(manager.run_single(data))

        assert result["reward_score"] == pytest.approx(0.5)

    @pytest.mark.parametrize("manager_factory", [_build_visual_pixel_manager, _build_pixel_multi_manager])
    def test_float_pixel_response_is_rejected(self, manager_factory):
        manager = manager_factory()
        data = _make_single_data()
        data.batch["responses"] = data.batch["responses"].float()

        with pytest.raises(
            ValueError,
            match=r"Expected uint8 pixel responses for output_type='image', got torch\.float32\.",
        ):
            manager.loop.run_until_complete(manager.run_single(data))

    @pytest.mark.parametrize("manager_factory", [_build_visual_latent_manager, _build_latent_multi_manager])
    def test_uint8_latent_response_is_rejected(self, manager_factory):
        manager = manager_factory()
        data = _make_single_data()

        with pytest.raises(ValueError, match=r"Expected floating-point latent responses, got torch\.uint8\."):
            manager.loop.run_until_complete(manager.run_single(data))

    @pytest.mark.parametrize("manager_factory", [_build_visual_pixel_manager, _build_pixel_multi_manager])
    def test_validation_uses_validation_output_type(self, manager_factory):
        manager = manager_factory()
        OmegaConf.update(
            manager.config,
            "actor_rollout_ref.rollout.val_kwargs.pipeline.output_type",
            "latent",
            force_add=True,
        )
        manager.compute_score = reward_asserts_float_latent_contract
        manager.is_async_reward_score = True
        if isinstance(manager, MultiRewardManager):
            manager._sub_rewards[0]["fn"] = reward_asserts_float_latent_contract
            manager._sub_rewards[0]["is_async"] = True

        data = _make_single_data()
        data.batch["responses"] = torch.full((1, 16, 2, 2), 0.5)
        data.meta_info["validate"] = True

        result = manager.loop.run_until_complete(manager.run_single(data))

        assert result["reward_score"] == pytest.approx(0.5)

    def test_weighted_aggregation(self):
        """Two reward functions with different weights produce correct combined score."""
        reward_fns = {
            "fixed": {"path": DUMMY_REWARDS_PATH, "name": "reward_fixed_score", "weight": 2.0},
            "dict_result": {"path": DUMMY_REWARDS_PATH, "name": "reward_dict_result", "weight": 1.0},
        }
        manager = _build_manager(reward_fns)
        data = _make_single_data()

        result = manager.loop.run_until_complete(manager.run_single(data))

        # combined = 2.0 * 0.5 + 1.0 * 1.0 = 2.0
        assert result["reward_score"] == pytest.approx(2.0)
        assert result["reward_extra_info"]["reward/fixed"] == pytest.approx(0.5)
        assert result["reward_extra_info"]["reward/dict_result"] == pytest.approx(1.0)
        assert result["reward_extra_info"]["reward/dict_result/detail"] == "perfect"
        assert "reward/dict_result/score" not in result["reward_extra_info"]
        assert result["reward_extra_info"]["reward/combined"] == pytest.approx(2.0)

    def test_required_exception_fails_fast(self):
        """A failing required sub-reward aborts reward computation."""
        reward_fns = {
            "good": {"path": DUMMY_REWARDS_PATH, "name": "reward_fixed_score", "weight": 1.0},
            "bad": {
                "path": DUMMY_REWARDS_PATH,
                "name": "reward_raises",
                "weight": 1.0,
                "required": True,
            },
        }
        manager = _build_manager(reward_fns)
        data = _make_single_data()

        with pytest.raises(RuntimeError, match="Required sub-reward 'bad' failed: intentional failure"):
            manager.loop.run_until_complete(manager.run_single(data))

    def test_optional_exception_contributes_zero(self):
        """A failing optional sub-reward records the error and contributes zero."""
        reward_fns = {
            "good": {"path": DUMMY_REWARDS_PATH, "name": "reward_fixed_score", "weight": 2.0},
            "bad": {"path": DUMMY_REWARDS_PATH, "name": "reward_raises", "weight": 3.0},
        }
        manager = _build_manager(reward_fns)

        result = manager.loop.run_until_complete(manager.run_single(_make_single_data()))

        assert result["reward_score"] == pytest.approx(1.0)
        assert result["reward_extra_info"]["reward/bad"] == pytest.approx(0.0)
        assert result["reward_extra_info"]["reward/bad/errors"] == 1

    @pytest.mark.parametrize(
        ("score", "as_dict", "required"),
        [(float("nan"), True, False), (float("inf"), False, True), (-float("inf"), False, False)],
        ids=["optional-dict-nan", "required-scalar-inf", "optional-scalar-negative-inf"],
    )
    def test_nonfinite_score_uses_term_failure_policy(self, score, as_dict, required):
        manager = _build_manager(
            {
                "good": {"path": DUMMY_REWARDS_PATH, "name": "reward_fixed_score", "weight": 2.0},
                "bad": {
                    "path": DUMMY_REWARDS_PATH,
                    "name": "reward_configured_score",
                    "score": score,
                    "as_dict": as_dict,
                    "weight": 3.0,
                    "required": required,
                },
            }
        )
        data = _make_single_data()
        if required:
            with pytest.raises(RuntimeError, match="Required sub-reward 'bad' failed: Reward score must be finite"):
                manager.loop.run_until_complete(manager.run_single(data))
            return

        assert manager.loop.run_until_complete(manager.run_single(data)) == {
            "reward_score": 1.0,
            "reward_extra_info": {
                "reward/good": 0.5,
                "reward/bad": 0.0,
                "reward/bad/errors": 1,
                "reward/combined": 1.0,
            },
        }

    def test_async_reward_function(self):
        """Async reward functions are awaited correctly."""
        reward_fns = {
            "async_fn": {"path": DUMMY_REWARDS_PATH, "name": "reward_async", "weight": 1.0},
        }
        manager = _build_manager(reward_fns)
        data = _make_single_data()

        result = manager.loop.run_until_complete(manager.run_single(data))

        assert result["reward_score"] == pytest.approx(0.8)

    def test_mixes_rule_engine_and_native_models(self):
        manager = _build_manager(
            {
                "rule": {"path": DUMMY_REWARDS_PATH, "name": "reward_fixed_score", "weight": 1.0},
                "engine": {
                    "model": "ocr_engine",
                    "path": DUMMY_REWARDS_PATH,
                    "name": "reward_uses_named_engine_router",
                    "weight": 2.0,
                },
                "native": {
                    "model": "native_pickscore",
                    "path": DUMMY_REWARDS_PATH,
                    "name": "reward_uses_native_model",
                    "weight": 1.0,
                },
            }
        )
        manager.set_reward_executors(
            {"ocr_engine": _EngineRouterClient()}, {"native_pickscore": _NativeModelExecutor()}
        )

        result = manager.loop.run_until_complete(manager.run_single(_make_single_data()))

        assert result["reward_score"] == pytest.approx(2.45)
        assert result["reward_extra_info"]["reward/rule"] == pytest.approx(0.5)
        assert result["reward_extra_info"]["reward/engine"] == pytest.approx(0.6)
        assert result["reward_extra_info"]["reward/native"] == pytest.approx(0.75)
        assert result["reward_extra_info"]["reward/engine/backend"] == "engine-function"
        assert result["reward_extra_info"]["reward/native/backend"] == "native-function"

    def test_native_reward_function_receives_only_inference_handle(self):
        manager = _build_manager(
            {
                "native": {
                    "model": "native_model",
                    "path": DUMMY_REWARDS_PATH,
                    "name": "reward_uses_native_model",
                }
            }
        )
        manager.set_reward_executors(None, {"native_model": _NativeModelExecutor()})

        result = manager.loop.run_until_complete(manager.run_single(_make_single_data()))

        assert result["reward_score"] == pytest.approx(0.75)
        assert result["reward_extra_info"]["reward/native/backend"] == "native-function"

    def test_engine_reward_function_uses_its_named_router(self):
        manager = _build_manager(
            {
                "ocr": {
                    "model": "ocr_engine",
                    "path": DUMMY_REWARDS_PATH,
                    "name": "reward_uses_named_engine_router",
                    "weight": 1.0,
                },
            }
        )
        manager.set_reward_executors({"ocr_engine": _EngineRouterClient()}, None)

        result = manager.loop.run_until_complete(manager.run_single(_make_single_data()))

        assert result["reward_score"] == pytest.approx(0.6)
        assert result["reward_extra_info"]["reward/ocr/backend"] == "engine-function"

    def test_engine_reward_function_receives_the_model_tokenizer_it_declares(self):
        manager = _build_manager(
            {
                "ocr": {
                    "model": "ocr_engine",
                    "path": DUMMY_REWARDS_PATH,
                    "name": "reward_captures_model_tokenizer",
                    "weight": 1.0,
                },
            }
        )
        manager.set_reward_executors({"ocr_engine": _EngineRouterClient()}, None)

        result = manager.loop.run_until_complete(manager.run_single(_make_single_data()))

        assert result["reward_extra_info"]["reward/ocr/tokens"] == ["one", "two"]

    def test_optional_engine_reward_survives_a_tokenizer_that_fails_to_load(self):
        manager = _build_manager(
            {
                "ocr": {
                    "model": "ocr_engine",
                    "path": DUMMY_REWARDS_PATH,
                    "name": "reward_captures_model_tokenizer",
                    "weight": 1.0,
                    "required": False,
                },
            }
        )
        manager.set_reward_executors({"ocr_engine": _EngineRouterClientWithBrokenTokenizer()}, None)

        result = manager.loop.run_until_complete(manager.run_single(_make_single_data()))

        assert result["reward_score"] == 0.0
        assert result["reward_extra_info"]["reward/ocr/errors"] == 1

    def test_required_engine_reward_fails_on_a_tokenizer_that_fails_to_load(self):
        manager = _build_manager(
            {
                "ocr": {
                    "model": "ocr_engine",
                    "path": DUMMY_REWARDS_PATH,
                    "name": "reward_captures_model_tokenizer",
                    "weight": 1.0,
                    "required": True,
                },
            }
        )
        manager.set_reward_executors({"ocr_engine": _EngineRouterClientWithBrokenTokenizer()}, None)

        with pytest.raises(RuntimeError, match="Required sub-reward 'ocr' failed: no tokenizer files"):
            manager.loop.run_until_complete(manager.run_single(_make_single_data()))

    def test_engine_reward_function_without_a_tokenizer_argument_does_not_load_one(self):
        manager = _build_manager(
            {
                "ocr": {
                    "model": "ocr_engine",
                    "path": DUMMY_REWARDS_PATH,
                    "name": "reward_uses_named_engine_router",
                    "weight": 1.0,
                },
            }
        )
        manager.set_reward_executors({"ocr_engine": _EngineRouterClientWithoutTokenizer()}, None)

        result = manager.loop.run_until_complete(manager.run_single(_make_single_data()))

        assert result["reward_score"] == pytest.approx(0.6)

    def test_jpeg_reward_via_file_path(self):
        """JPEG reward loaded via file path must not fail on relative imports."""
        reward_fns = {
            "jpeg": {
                "path": "verl_omni/utils/reward_score/jpeg_compressibility.py",
                "name": "compute_score",
                "weight": 1.0,
            },
        }
        manager = _build_manager(reward_fns)
        data = DataProto.from_dict(
            tensors={"responses": torch.randint(256, (1, 3, 64, 64), dtype=torch.uint8)},
            non_tensors={
                "data_source": ["jpeg_compressibility"],
                "reward_model": [{"ground_truth": "hello"}],
                "media_kind": ["image"],
                "extra_info": [{}],
            },
        )

        result = manager.loop.run_until_complete(manager.run_single(data))

        assert result["reward_score"] != pytest.approx(0.0)
        assert "reward/jpeg" in result["reward_extra_info"]

    def test_uint8_response_is_forwarded_to_custom_reward(self):
        reward_fns = {
            "contract": {"path": DUMMY_REWARDS_PATH, "name": "reward_asserts_uint8_contract", "weight": 1.0},
        }
        manager = _build_manager(reward_fns)
        data = _make_single_data()
        data.batch["responses"] = torch.full_like(data.batch["responses"], 128, dtype=torch.uint8)

        result = manager.loop.run_until_complete(manager.run_single(data))

        assert result["reward_score"] == pytest.approx(128)

    def test_legacy_visual_router_preserves_sampling_params(self):
        config = _make_config(
            {"legacy": {"path": DUMMY_REWARDS_PATH, "name": "reward_uses_legacy_router", "weight": 1.0}}
        )
        config.reward.reward_model.model_path = "legacy-model"
        config.reward.reward_model.rollout.response_length = 321
        config.reward.reward_model.rollout.full_determinism = True
        config.reward.reward_model.rollout.seed = 17
        manager = MultiVisualRewardManager(
            config,
            MagicMock(),
            compute_score=None,
            reward_router_address="legacy-router",
            reward_model_tokenizer=MagicMock(),
        )

        result = manager.loop.run_until_complete(manager.run_single(_make_single_data()))

        assert result["reward_score"] == pytest.approx(0.65)

    def test_legacy_visual_router_forwards_tuned_rollout_sampling(self):
        config = _make_config(
            {"legacy": {"path": DUMMY_REWARDS_PATH, "name": "reward_uses_tuned_legacy_router", "weight": 1.0}}
        )
        config.reward.reward_model.model_path = "legacy-model"
        config.reward.reward_model.rollout.response_length = 321
        config.reward.reward_model.rollout.temperature = 0.0
        config.reward.reward_model.rollout.top_p = 1.0
        config.reward.reward_model.rollout.top_k = 5
        config.reward.reward_model.rollout.full_determinism = True
        config.reward.reward_model.rollout.seed = 17
        manager = MultiVisualRewardManager(
            config,
            MagicMock(),
            compute_score=None,
            reward_router_address="legacy-router",
            reward_model_tokenizer=MagicMock(),
        )

        result = manager.loop.run_until_complete(manager.run_single(_make_single_data()))

        assert result["reward_score"] == pytest.approx(0.65)

    def test_rollout_sampling_keeps_scorer_defaults_unless_tuned(self):
        from verl_omni.reward_loop.reward_manager.visual import _sampling_params_from_rollout

        defaults = OmegaConf.create(
            {
                "response_length": 32,
                "temperature": 1.0,
                "top_p": 1.0,
                "top_k": -1,
                "full_determinism": False,
            }
        )
        assert _sampling_params_from_rollout(defaults) == {"max_tokens": 32}

        tuned = OmegaConf.create(
            {
                "response_length": 32,
                "temperature": 0.0,
                "top_p": 1.0,
                "top_k": 5,
                "full_determinism": True,
                "seed": 7,
            }
        )
        assert _sampling_params_from_rollout(tuned) == {
            "max_tokens": 32,
            "top_k": 5,
            "temperature": 0.0,
            "top_p": 1.0,
            "seed": 7,
        }


class TestMultiRewardManagerInit:
    def test_shared_manager_is_an_input_agnostic_base(self):
        assert inspect.isabstract(MultiRewardManager)
        assert issubclass(MultiVisualRewardManager, MultiRewardManager)

    def test_empty_reward_functions_raises(self):
        with pytest.raises(ValueError, match="non-empty"):
            _build_manager({})

    def test_nonfinite_weight_is_rejected(self):
        with pytest.raises(ValueError, match="Reward function 'bad' weight must be finite"):
            _build_manager({"bad": {"path": DUMMY_REWARDS_PATH, "name": "reward_fixed_score", "weight": float("nan")}})

    def test_loads_sub_rewards(self):
        reward_fns = {
            "a": {"path": DUMMY_REWARDS_PATH, "name": "reward_fixed_score", "weight": 0.5},
        }
        manager = _build_manager(reward_fns)
        assert len(manager._sub_rewards) == 1
        assert manager._sub_rewards[0]["key"] == "a"
        assert manager._sub_rewards[0]["weight"] == 0.5
        assert manager._sub_rewards[0]["required"] is False

    @pytest.mark.parametrize(
        ("configured", "expected"),
        [(True, True), (False, False), ("true", True), ("false", False)],
    )
    def test_parses_required(self, configured, expected):
        manager = _build_manager(
            {
                "a": {
                    "path": DUMMY_REWARDS_PATH,
                    "name": "reward_fixed_score",
                    "required": configured,
                }
            }
        )

        assert manager._sub_rewards[0]["required"] is expected

    @pytest.mark.parametrize("configured", ["yes", 1, None])
    def test_rejects_invalid_required(self, configured):
        with pytest.raises((TypeError, ValueError), match="required"):
            _build_manager(
                {
                    "a": {
                        "path": DUMMY_REWARDS_PATH,
                        "name": "reward_fixed_score",
                        "required": configured,
                    }
                }
            )


@pytest.mark.asyncio
@pytest.mark.parametrize("weight, required", [(0.5, True), (1.0, False)])
async def test_component_rewards_require_unit_weight_and_required_terms(weight, required):
    config = _make_config(
        {"quality": {"path": DUMMY_REWARDS_PATH, "name": "reward_fixed_score", "weight": weight, "required": required}}
    )
    config.reward.aggregation = "preserve_components"
    with pytest.raises(ValueError, match="required=true and weight=1.0"):
        MultiVisualRewardManager(config, MagicMock(), compute_score=None)


async def reward_explicit_batch(batch, **kwargs):
    assert len(batch) == 1
    assert batch[0].non_tensor_batch["reward_model"]["ground_truth"] == "hello"
    return {"score": float(batch.batch["audio"].mean())}


async def reward_kwargs_without_batch(**kwargs):
    assert "batch" not in kwargs
    return {"score": 0.25}


@pytest.mark.asyncio
async def test_batch_injection_is_signature_gated():
    manager = _build_manager(
        {
            "explicit": {"path": DUMMY_REWARDS_PATH, "name": "reward_explicit_batch", "required": True},
            "legacy": {"path": DUMMY_REWARDS_PATH, "name": "reward_kwargs_without_batch", "required": True},
        }
    )
    data = _make_single_data()
    data.batch["audio"] = torch.full((1, 1, 8), 0.5)
    result = await manager.run_single(data)
    assert result["reward_score"] == pytest.approx(0.75)
    assert result["reward_extra_info"]["reward/explicit"] == pytest.approx(0.5)
    assert result["reward_extra_info"]["reward/legacy"] == pytest.approx(0.25)


def _native_av_manager(scorer, *, fps=24.0, include_fps=True, bind_model=True):
    from unittest.mock import AsyncMock

    entry = {
        "path": f"pkg://verl_omni.utils.reward_score.{scorer}",
        "name": "compute_score",
        "required": False,
        "audio_layout": "CT",
    }
    if include_fps:
        entry["fps"] = fps
    if bind_model:
        entry["model"] = "av_model"
    config = _make_config({"av": entry})
    config.reward.models = OmegaConf.create({"av_model": {"backend": "native"}} if bind_model else {})
    manager = MultiVisualRewardManager(config, MagicMock(), compute_score=None)
    logits = torch.zeros((2, 1, 21) if scorer == "desync" else (1, 3))
    if scorer == "desync":
        logits[:, :, 10] = 1
    model = SimpleNamespace(infer=AsyncMock(return_value=logits))
    manager.set_reward_executors(None, {"av_model": SimpleNamespace(reward_kwargs=lambda: {"reward_model": model})})
    data = DataProto.from_dict(
        tensors={
            "responses": torch.zeros(1, 4, 3, 4, 4, dtype=torch.uint8),
            "audio": torch.ones(1, 1, 480),
            "audio_sample_rate": torch.tensor([24000]),
        },
        non_tensors={"data_source": ["test"], "reward_model": [{"ground_truth": "a video"}], "extra_info": [{}]},
    )
    return manager, model, data


@pytest.mark.asyncio
@pytest.mark.parametrize("scorer", ["desync", "videoalign"])
@pytest.mark.parametrize("fps", [24, 23.976, "23.976"])
async def test_av_fps_config_reaches_real_manager_without_rollout_fps(scorer, fps):
    manager, model, data = _native_av_manager(scorer, fps=fps)
    assert "fps" not in data.batch and "fps" not in data.non_tensor_batch
    result = await manager.run_single(data)
    assert model.infer.await_count == 1
    assert "reward/av/errors" not in result["reward_extra_info"]
    assert isinstance(result["reward_score"], float)


@pytest.mark.asyncio
@pytest.mark.parametrize("scorer", ["desync", "videoalign"])
async def test_missing_fps_config_is_fatal_even_for_optional_av_reward(scorer):
    manager, model, data = _native_av_manager(scorer, include_fps=False)
    with pytest.raises(ValueError, match="Invalid arguments.*fps"):
        await manager.run_single(data)
    model.infer.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("scorer", ["desync", "videoalign"])
@pytest.mark.parametrize(
    "fps", [None, 0, -1, float("nan"), float("inf"), -float("inf"), "invalid", True, False, [], {}, ["auto"]]
)
async def test_invalid_fps_config_is_fatal_even_for_optional_av_reward(scorer, fps):
    manager, model, data = _native_av_manager(scorer, fps=fps)
    with pytest.raises(ValueError, match="Invalid arguments.*av.*fps.*finite and positive"):
        await manager.run_single(data)
    model.infer.assert_not_awaited()


def _make_video_artifact_dataproto(frames: torch.Tensor, *, preview_fps: float, latent_primary: bool = False):
    video_artifact = MediaArtifact(MediaSpec("video", "decoded", "TCHW", fps=preview_fps), frames)
    audio_artifact = MediaArtifact(MediaSpec("audio", "decoded", "CT", sample_rate=16000), torch.ones(1, 1600))
    if latent_primary:
        latent = torch.zeros(4, 2, 2, 2, dtype=torch.float32)
        artifacts = {
            "video_latent": MediaArtifact(MediaSpec("video", "latent", "CTHW"), latent),
            "video": video_artifact,
            "audio": audio_artifact,
        }
        primary = "video_latent"
        response = latent
    else:
        artifacts = {"video": video_artifact, "audio": audio_artifact}
        primary = "video"
        response = frames
    fields = artifact_fields(artifacts, primary, "video")
    return DataProto.from_dict(
        tensors={
            "responses": response.unsqueeze(0),
            **{key: value.unsqueeze(0) for key, value in fields.items() if isinstance(value, torch.Tensor)},
        },
        non_tensors={
            "data_source": ["test"],
            "reward_model": [{"ground_truth": "a video"}],
            "extra_info": [{}],
            **{key: [value] for key, value in fields.items() if not isinstance(value, torch.Tensor)},
        },
    )


def _make_legacy_media_dataproto(
    response: torch.Tensor,
    extra_info: dict[str, object],
    *,
    media_kind: str = "video",
    with_audio: bool = False,
):
    non_tensors: dict[str, np.ndarray] = {
        "data_source": np.array(["av_ds"], dtype=object),
        "reward_model": np.array([{"ground_truth": "prompt"}], dtype=object),
        "media_kind": np.array([media_kind], dtype=object),
        "extra_info": np.array([extra_info], dtype=object),
    }
    if with_audio:
        audio_arr = np.empty(1, dtype=object)
        audio_arr[0] = torch.ones(1, 1600)
        non_tensors["audio"] = audio_arr
        non_tensors["audio_sample_rate"] = np.array([16000], dtype=object)
    return DataProto.from_dict(tensors={"responses": response.unsqueeze(0)}, non_tensors=non_tensors)


@pytest.mark.asyncio
@pytest.mark.parametrize("scorer", ["desync", "videoalign"])
@pytest.mark.parametrize(
    ("preview_fps", "expected_desync_frames", "expected_videoalign_frames"),
    [(12.5, 48, 24), (16.0, 37, 24), (24.0, 25, 24), (25.0, 24, 24), (48.0, 12, 12)],
)
@pytest.mark.parametrize("latent_primary", [False, True])
async def test_fps_auto_resolves_preview_artifact_fps_through_manager(
    scorer: str,
    preview_fps: float,
    expected_desync_frames: int,
    expected_videoalign_frames: int,
    latent_primary: bool,
):
    manager, model, _ = _native_av_manager(scorer, fps="auto")
    frames = torch.full((24, 3, 2, 2), 255, dtype=torch.uint8)
    data = _make_video_artifact_dataproto(frames, preview_fps=preview_fps, latent_primary=latent_primary)

    result = await manager.run_single(data)

    assert model.infer.await_count == 1
    assert math.isfinite(result["reward_score"])
    assert "reward/av/errors" not in result["reward_extra_info"]
    if scorer == "desync":
        prepared_video = model.infer.await_args.args[0]
        non_pad_frames = int((prepared_video[0, :, 0, 0, 0] > -1.0).sum().item())
        assert non_pad_frames == expected_desync_frames
    else:
        sampled_videos, prompts = model.infer.await_args.args
        assert prompts == ["a video"]
        assert sampled_videos[0].dtype == torch.uint8
        assert sampled_videos[0].shape == (expected_videoalign_frames, 3, 2, 2)


@pytest.mark.asyncio
@pytest.mark.parametrize("scorer", ["desync", "videoalign"])
@pytest.mark.parametrize("fallback_fps", [16.0, np.array(24.0, dtype=object)])
async def test_fps_auto_legacy_video_fallback_through_manager(scorer: str, fallback_fps: object):
    manager, model, _ = _native_av_manager(scorer, fps="auto")
    frames = torch.full((8, 3, 2, 2), 255, dtype=torch.uint8)
    data = _make_legacy_media_dataproto(frames, {"fps": fallback_fps}, media_kind="video", with_audio=True)

    result = await manager.run_single(data)

    assert math.isfinite(result["reward_score"])
    assert "reward/av/errors" not in result["reward_extra_info"]
    model.infer.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("scorer", ["desync", "videoalign"])
@pytest.mark.parametrize("media_kind", ["image", "audio"])
@pytest.mark.parametrize("fps", ["auto", 24.0])
@pytest.mark.parametrize("extra_base", [{}, {"media_artifacts": None}])
async def test_legacy_non_video_media_kind_raises_contract_error_even_when_optional(
    scorer: str,
    media_kind: str,
    fps: float | str,
    extra_base: dict[str, object],
):
    manager, model, _ = _native_av_manager(scorer, fps=fps)
    image = torch.zeros(3, 4, 4, dtype=torch.uint8)
    data = _make_legacy_media_dataproto(image, {**extra_base, "fps": 24.0}, media_kind=media_kind)

    with pytest.raises(ArtifactContractError, match="media_kind='video'"):
        await manager.run_single(data)
    model.infer.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("scorer", ["desync", "videoalign"])
async def test_conflicting_numeric_fps_raises_artifact_contract_error_even_when_optional(scorer: str):
    manager, model, _ = _native_av_manager(scorer, fps=16.0)
    data = _make_video_artifact_dataproto(torch.full((4, 3, 2, 2), 255, dtype=torch.uint8), preview_fps=24.0)

    with pytest.raises(ArtifactContractError, match="conflicts with preview FPS"):
        await manager.run_single(data)
    model.infer.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_fps", [True, b"auto", b"24.0", np.array("auto"), np.array(True, dtype=object)])
async def test_fps_auto_invalid_legacy_extra_info_fps_raises_contract_error_even_when_optional(bad_fps: object):
    manager, model, _ = _native_av_manager("videoalign", fps="auto")
    frames = torch.full((4, 3, 2, 2), 255, dtype=torch.uint8)
    data = _make_legacy_media_dataproto(frames, {"fps": bad_fps}, media_kind="video")

    with pytest.raises(ArtifactContractError, match="fps='auto'"):
        await manager.run_single(data)
    model.infer.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("scorer", ["desync", "videoalign"])
async def test_optional_av_inference_failure_still_contributes_zero(scorer):
    manager, model, data = _native_av_manager(scorer)
    model.infer.side_effect = RuntimeError("model inference failed")

    result = await manager.run_single(data)

    model.infer.assert_awaited_once()
    assert result["reward_score"] == 0.0
    assert result["reward_extra_info"]["reward/av/errors"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("scorer", ["desync", "videoalign", "audiobox"])
async def test_missing_native_model_binding_reports_configuration_error(scorer):
    manager, model, data = _native_av_manager(scorer, bind_model=False)
    with pytest.raises(ValueError, match="Invalid arguments.*reward_model"):
        await manager.run_single(data)
    model.infer.assert_not_awaited()


async def reward_missing_legacy_argument(custom_option):
    return float(custom_option)


async def reward_legacy_fps(fps):
    return float(fps)


@pytest.mark.asyncio
async def test_legacy_scorer_fps_argument_keeps_existing_semantics():
    manager = _build_manager({"legacy": {"path": DUMMY_REWARDS_PATH, "name": "reward_legacy_fps", "fps": -1}})
    result = await manager.run_single(_make_single_data())
    assert result["reward_score"] == -1.0
    assert "reward/legacy/errors" not in result["reward_extra_info"]


@pytest.mark.asyncio
async def test_legacy_optional_scorer_missing_argument_still_contributes_zero():
    manager = _build_manager({"legacy": {"path": DUMMY_REWARDS_PATH, "name": "reward_missing_legacy_argument"}})
    result = await manager.run_single(_make_single_data())
    assert result["reward_score"] == 0.0
    assert result["reward_extra_info"]["reward/legacy/errors"] == 1


_REPO_ROOT = Path(__file__).resolve().parents[2]
_CLAP_RECIPES = [
    path for path in sorted((_REPO_ROOT / "examples").rglob("*.sh")) if "reward_score/clap.py" in path.read_text()
]


@pytest.mark.asyncio
@pytest.mark.parametrize("recipe", _CLAP_RECIPES, ids=lambda path: str(path.relative_to(_REPO_ROOT)))
async def test_existing_clap_recipe_config_accepts_stereo_without_layout(recipe, monkeypatch):
    pattern = r"reward\.(?:reward_functions\.clap\.|scorers\.clap\.(?:kwargs\.)?)(\w+)=([^'\"\s]+)"
    entry = dict(re.findall(pattern, recipe.read_text()))
    assert "audio_layout" not in entry
    entry["path"] = entry["path"].replace("$repo_root", str(_REPO_ROOT))
    entry["device"] = "cpu"
    manager = _build_manager({"clap": entry})
    scorer_globals = manager._sub_rewards[0]["fn"].__globals__
    captured_audio = []

    def processor(*, audio, sampling_rate, **kwargs):
        assert sampling_rate == 48000
        captured_audio.extend(audio)
        return {"features": torch.ones(len(audio), 2)}

    def model(*, features):
        return SimpleNamespace(audio_embeds=features, text_embeds=features)

    monkeypatch.setitem(scorer_globals, "_load_clap", lambda *args: (model, processor))
    source_rate = 24000 if "ltx2" in str(recipe) else 32000
    data = _make_single_data()
    data.batch["audio"] = torch.ones(1, 2, 480)
    data.batch["audio_sample_rate"] = torch.tensor([source_rate])
    try:
        result = await manager.run_single(data)
        assert result["reward_score"] == pytest.approx(1.0)
        assert "reward/clap/errors" not in result["reward_extra_info"]
        assert len(captured_audio) == 1
        assert captured_audio[0].shape == (480 * 48000 // source_rate,)
        assert result["reward_extra_info"]["reward/clap/source_sample_rate"] == source_rate
    finally:
        state = scorer_globals["_get_batching_state"]()
        if state.consumer_task is not None:
            state.queue.put_nowait((None, None, None, None, None))
            await state.consumer_task
