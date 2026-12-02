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

"""CPU contract tests for the executor-hosted BooGu preference mix."""

import asyncio
import inspect
import os
import subprocess
from contextlib import contextmanager
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from hydra import compose, initialize_config_dir
from verl import DataProto

from verl_omni.pipelines.rollout_media import ArtifactContractError
from verl_omni.reward_loop import reward_model_executor as executor_module
from verl_omni.reward_loop.reward_manager.multi import MultiVisualRewardManager
from verl_omni.reward_loop.reward_model import NativeManagedRewardModel
from verl_omni.reward_loop.reward_model_executor import NativeRewardExecutor, build_native_reward_executors
from verl_omni.utils.reward_score import preference_mix_reward as frozen
from verl_omni.utils.reward_score.scorers import PreferenceMixScorer
from verl_omni.utils.reward_score.scorers import preference_mix as port
from verl_omni.utils.reward_score.scorers.base import RewardScorer
from verl_omni.utils.reward_score.scorers.registry import get_scorer_cls
from verl_omni.workers.config.reward import RewardModelSpec, validate_reward_model_terms

_MODEL_REF = "pkg://verl_omni.utils.reward_score.scorers.preference_mix:PreferenceMixScorer"
_MODEL_KWARGS = {
    "hpsv2_pretrained_path": "fixture/hps-base",
    "hpsv2_checkpoint_path": "fixture/hps-checkpoint",
    "dtype": "float32",
    "pickscore_model_path": "fixture/pickscore",
    "pickscore_processor_path": "fixture/pickscore-processor",
    "clipscore_model_path": "fixture/clipscore",
    "max_batch_size": 2,
}


def _pixel(image) -> float:
    return float(image.convert("RGB").getpixel((0, 0))[0])


class _FakeHPS:
    calls = []

    def __init__(self, pretrained_path, checkpoint_path, device):
        self.pretrained_path = pretrained_path
        self.checkpoint_path = checkpoint_path
        self.device = torch.device(device)

    def infer(self, images, prompts):
        self.__class__.calls.append(list(prompts))
        if "forward-error" in prompts:
            raise RuntimeError("shared preference forward failed")
        return {
            "text_embeddings": torch.tensor([[2.0, 0.0]] * len(prompts)),
            "image_embeddings": torch.tensor([[3.0, _pixel(image)] for image in images]),
        }


class _FakePick:
    def __init__(self, *, device, dtype, model_path, processor_path):
        self.device = torch.device(device)
        self.dtype = dtype
        self.model_path = model_path
        self.processor_path = processor_path

    def infer(self, prompts, images):
        return {
            "text_embeddings": torch.tensor([[2.0, 0.0]] * len(prompts)),
            "image_embeddings": torch.tensor([[_pixel(image), 3.0] for image in images]),
            "logit_scale": torch.tensor(26.0),
        }


class _FakeCLIP:
    def __init__(self, *, device, dtype, model_path):
        self.device = torch.device(device)
        self.dtype = dtype
        self.model_path = model_path

    def infer(self, prompts, images):
        return {
            "text_embeddings": torch.tensor([[2.0, 0.0]] * len(prompts)),
            "image_embeddings": torch.tensor([[4.0, _pixel(image)] for image in images]),
        }


@pytest.fixture
def fake_encoders(monkeypatch):
    _FakeHPS.calls.clear()
    monkeypatch.setattr(frozen, "_HPSv2Scorer", _FakeHPS)
    monkeypatch.setattr(frozen, "_PickScoreInferencer", _FakePick)
    monkeypatch.setattr(frozen, "CLIPScoreInferencer", _FakeCLIP)
    return _FakeHPS.calls


def _image(pixel: int) -> torch.Tensor:
    return torch.full((3, 2, 2), pixel, dtype=torch.uint8)


def _request(prompt: str, pixel: int, **options) -> dict:
    return {
        "data_source": "pickapic_v1",
        "solution_image": _image(pixel),
        "ground_truth": prompt,
        "extra_info": {"media_kind": "image"},
        **options,
    }


def _executor(monkeypatch, **model_kwargs) -> NativeRewardExecutor:
    monkeypatch.setattr(executor_module, "get_device_name", lambda: "cpu")
    monkeypatch.setattr(executor_module, "get_device_id", lambda: 0)
    return NativeRewardExecutor(
        RewardModelSpec(
            name="preference_mix",
            backend="native",
            executor_config={"model": _MODEL_REF, "kwargs": {**_MODEL_KWARGS, **model_kwargs}},
        )
    )


async def _score(executor: NativeRewardExecutor, prompt: str, pixel: int, **options) -> dict:
    return await port.compute_score_preference_mix_batched(reward_model=executor, **_request(prompt, pixel, **options))


def test_constructor_is_config_only_and_keeps_legacy_options(monkeypatch):
    monkeypatch.setattr(frozen, "_HPSv2Scorer", lambda *args, **kwargs: pytest.fail("loaded in constructor"))
    scorer = port.PreferenceMixScorer(**_MODEL_KWARGS)

    assert issubclass(port.PreferenceMixScorer, RewardScorer)
    assert get_scorer_cls(_MODEL_REF) is port.PreferenceMixScorer
    assert get_scorer_cls("preference_mix") is PreferenceMixScorer is type(scorer)
    assert scorer.max_batch_size == 2
    assert scorer._encoders is None
    assert scorer._encoder_config["hpsv2_pretrained_path"] == "fixture/hps-base"
    assert scorer._encoder_config["dtype"] == "float32"

    old_parameters = inspect.signature(frozen.PreferenceMixNativeModel).parameters
    new_parameters = inspect.signature(port.PreferenceMixScorer).parameters
    assert list(new_parameters) == [name for name in old_parameters if name != "device"]
    for name in new_parameters:
        assert new_parameters[name].default == old_parameters[name].default

    old_score_parameters = inspect.signature(frozen.compute_score_preference_mix).parameters
    new_score_parameters = inspect.signature(port.compute_score_preference_mix_batched).parameters
    assert list(new_score_parameters) == list(old_score_parameters)
    for name in new_score_parameters:
        assert new_score_parameters[name].default == old_score_parameters[name].default


@pytest.mark.asyncio
async def test_real_executor_matches_legacy_formulas_on_nonunit_and_near_black_images(monkeypatch, fake_encoders):
    executor = _executor(monkeypatch)
    legacy = frozen.PreferenceMixNativeModel(**_MODEL_KWARGS, device="cpu")
    await executor.wake_up()
    try:
        assert executor._is_scorer
        assert executor._model._encoders.hpsv2.device.type == "cpu"
        assert executor._model._encoders.pickscore.model_path == "fixture/pickscore"
        assert executor._model._encoders.clipscore.model_path == "fixture/clipscore"
        first_result = None
        for pixel in (0, 1, 4):
            request = _request("a red cube", pixel, hpsv2_weight=1.0, pickscore_weight=2.0, clipscore_weight=3.0)
            actual = await port.compute_score_preference_mix_batched(reward_model=executor, **request)
            expected = await frozen.compute_score_preference_mix(reward_model=legacy, **request)
            assert actual.keys() == expected.keys()
            for key in expected:
                assert actual[key] == pytest.approx(expected[key], abs=1e-6)
            if pixel == 0:
                first_result = actual
        assert first_result == pytest.approx(
            {"score": 1.0 + 2.0 * 0.0 + 3.0 * 2.5, "hpsv2_raw": 1.0, "pickscore_raw": 0.0, "clipscore_raw": 2.5}
        )
    finally:
        await executor.close()
        await legacy.close()


@pytest.mark.asyncio
async def test_executor_enforces_configured_cap_and_preserves_request_order(monkeypatch, fake_encoders):
    executor = _executor(monkeypatch)
    await executor.wake_up()
    try:
        results = await asyncio.gather(*(_score(executor, f"prompt-{i}", i) for i in range(5)))
        assert len(results) == 5
        assert [len(call) for call in fake_encoders] == [2, 2, 1]
        assert fake_encoders == [["prompt-0", "prompt-1"], ["prompt-2", "prompt-3"], ["prompt-4"]]
        assert [result["hpsv2_raw"] for result in results] == pytest.approx(
            [3.0 / (9.0 + i**2) ** 0.5 for i in range(5)]
        )
        assert executor.get_runtime_stats()["batches"] == 3
    finally:
        await executor.close()


@pytest.mark.asyncio
async def test_invalid_artifact_and_option_fail_only_their_requests(monkeypatch, fake_encoders):
    executor = _executor(monkeypatch)
    await executor.wake_up()
    try:
        invalid_artifact = _request("bad-artifact", 1)
        invalid_artifact["extra_info"] = {}
        results = await asyncio.gather(
            _score(executor, "valid-first", 0),
            port.compute_score_preference_mix_batched(reward_model=executor, **invalid_artifact),
            _score(executor, "bad-option", 1, pickscore_divisor=0),
            _score(executor, "valid-last", 4),
            return_exceptions=True,
        )
        assert isinstance(results[1], ArtifactContractError)
        assert isinstance(results[2], ValueError)
        assert "non-zero" in str(results[2])
        assert results[0]["score"] == pytest.approx(3.5)
        assert results[3]["hpsv2_raw"] == pytest.approx(0.6)
        assert "bad-artifact" not in [prompt for call in fake_encoders for prompt in call]
        assert "bad-option" in [prompt for call in fake_encoders for prompt in call]
    finally:
        await executor.close()


@pytest.mark.asyncio
async def test_shared_forward_failure_fails_only_its_microbatch_and_recovers(monkeypatch, fake_encoders):
    executor = _executor(monkeypatch)
    await executor.wake_up()
    try:
        failed = await asyncio.gather(
            _score(executor, "forward-error", 1),
            _score(executor, "same-batch", 2),
            return_exceptions=True,
        )
        assert all(isinstance(result, RuntimeError) for result in failed)
        assert all("shared preference forward failed" in str(result) for result in failed)
        recovered = await _score(executor, "recovered", 0)
        assert recovered["score"] == pytest.approx(3.5)
    finally:
        await executor.close()


@pytest.mark.asyncio
async def test_executor_forward_enters_the_replica_device_context(monkeypatch, fake_encoders):
    executor = _executor(monkeypatch)
    monkeypatch.setattr(executor_module, "get_device_name", lambda: "cuda")
    monkeypatch.setattr(executor_module, "get_device_id", lambda: 2)
    monkeypatch.setattr(executor_module, "_empty_accelerator_cache", lambda: None)
    entered = []

    @contextmanager
    def select_device(device):
        entered.append(("enter", str(device)))
        try:
            yield
        finally:
            entered.append(("exit", str(device)))

    monkeypatch.setattr(port, "get_device_name", lambda: "cuda")
    monkeypatch.setattr(port, "get_torch_device", lambda: SimpleNamespace(device=select_device))
    await executor.wake_up()
    try:
        assert (await _score(executor, "a red cube", 0))["score"] == pytest.approx(3.5)
        assert entered == [("enter", "cuda:2"), ("exit", "cuda:2")]
    finally:
        await executor.close()


@pytest.mark.asyncio
async def test_close_keeps_all_encoders_until_the_cancelled_callers_forward_settles(monkeypatch, fake_encoders):
    executor = _executor(monkeypatch)
    await executor.wake_up()
    encoders = executor._model._encoders
    forward_entered, close_entered = asyncio.Event(), asyncio.Event()
    release_forward = Event()
    loop = asyncio.get_running_loop()
    infer = _FakeHPS.infer
    close = executor._microbatcher.close
    observed_encoders = []

    def blocked_forward(instance, images, prompts):
        loop.call_soon_threadsafe(forward_entered.set)
        if not release_forward.wait(timeout=15):
            raise TimeoutError("test forward was not released")
        observed_encoders.extend(hasattr(encoders, name) for name in ("hpsv2", "pickscore", "clipscore"))
        return infer(instance, images, prompts)

    async def observe_close():
        close_entered.set()
        await close()

    monkeypatch.setattr(_FakeHPS, "infer", blocked_forward)
    monkeypatch.setattr(executor._microbatcher, "close", observe_close)
    scoring = asyncio.create_task(_score(executor, "accepted", 0))
    closing = None
    try:
        await asyncio.wait_for(forward_entered.wait(), timeout=10)
        scoring.cancel()
        closing = asyncio.create_task(executor.close())
        await asyncio.wait_for(close_entered.wait(), timeout=10)
        assert not scoring.done()
        assert not closing.done()
        assert all(hasattr(encoders, name) for name in ("hpsv2", "pickscore", "clipscore"))
    finally:
        release_forward.set()
        if closing is None:
            closing = asyncio.create_task(executor.close())
        score_outcome, close_outcome = await asyncio.wait_for(
            asyncio.gather(scoring, closing, return_exceptions=True), timeout=15
        )
    assert isinstance(score_outcome, asyncio.CancelledError)
    assert close_outcome is None
    assert observed_encoders == [True, True, True]
    assert all(not hasattr(encoders, name) for name in ("hpsv2", "pickscore", "clipscore"))


@pytest.mark.asyncio
async def test_partial_load_failure_releases_already_loaded_encoders(monkeypatch, fake_encoders):
    executor = _executor(monkeypatch)
    released = []
    release_encoders = frozen._PreferenceMixEncoders._release_encoders

    def observe_release(encoders):
        assert hasattr(encoders, "hpsv2") and hasattr(encoders, "pickscore")
        assert not hasattr(encoders, "clipscore")
        release_encoders(encoders)
        released.append(encoders)

    def fail_clip(**kwargs):
        raise OSError("CLIPScore weights unavailable")

    monkeypatch.setattr(frozen, "CLIPScoreInferencer", fail_clip)
    monkeypatch.setattr(frozen._PreferenceMixEncoders, "_release_encoders", observe_release)
    with pytest.raises(OSError, match="CLIPScore weights unavailable"):
        await executor.wake_up()
    assert len(released) == 1
    assert not hasattr(released[0], "hpsv2") and not hasattr(released[0], "pickscore")
    await executor.close()


@pytest.mark.asyncio
async def test_boogu_launcher_uses_one_batched_reward_and_keeps_metric_keys(monkeypatch, fake_encoders, tmp_path):
    launcher = Path("examples/diffusionnft_trainer/boogu_image/run_boogu_image_pickapic_preference_lora_v1.sh")
    model_path = tmp_path / "boogu snapshot"
    model_path.mkdir()
    hps_base = tmp_path / "hps base.pt"
    hps_checkpoint = tmp_path / "hps checkpoint.pt"
    hps_base.touch()
    hps_checkpoint.touch()
    args_file = tmp_path / "args.txt"
    python = tmp_path / "python3"
    python.write_text(
        "#!/usr/bin/env bash\n"
        "if [[ $1 == - ]]; then cat >/dev/null; exit 0; fi\n"
        'printf "%s\\n" "$@" > "$CAPTURED_ARGS"\n'
    )
    python.chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "CAPTURED_ARGS": str(args_file),
        "WORKSPACE": str(tmp_path),
        "OUTPUT_DIR": str(tmp_path / "output"),
        "MODEL_NAME": str(model_path),
        "NUM_GPUS": "2",
        "HPSV2_PRETRAINED_PATH": str(hps_base),
        "CUSTOM_REWARD_MODEL_PATH": str(hps_checkpoint),
        "REWARD_BATCH_SIZE": "2",
        "HPSV2_WEIGHT": "1.0",
        "PICKSCORE_WEIGHT": "2.0",
        "CLIPSCORE_WEIGHT": "3.0",
        "PICKSCORE_DIVISOR": "26.0",
        "CLIPSCORE_SCALE": "2.5",
    }
    subprocess.run(["bash", str(launcher)], env=env, check=True, timeout=15, capture_output=True)
    overrides = [arg for arg in args_file.read_text().splitlines() if arg.lstrip("+").startswith("reward.")]
    with initialize_config_dir(config_dir=os.path.abspath("verl_omni/trainer/config"), version_base=None):
        config = compose(config_name="diffusion_trainer", overrides=overrides)
    validate_reward_model_terms(config)
    assert list(config.reward.models) == list(config.reward.reward_functions) == ["preference_mix"]
    assert config.reward.reward_functions.preference_mix.required is True
    manager = MultiVisualRewardManager(config, MagicMock(), compute_score=None)
    managed_model = NativeManagedRewardModel("preference_mix", config.reward.models.preference_mix)
    assert list(managed_model.placement.devices) == [0, 1]
    assert not managed_model.offload
    monkeypatch.setattr(executor_module, "get_device_name", lambda: "cpu")
    monkeypatch.setattr(executor_module, "get_device_id", lambda: 0)
    executor = build_native_reward_executors({"preference_mix": managed_model.executor_spec})["preference_mix"]
    manager.set_reward_executors(None, {"preference_mix": executor})
    await executor.wake_up()
    try:
        assert executor._model.max_batch_size == 2
        assert executor._model._encoders.hpsv2.pretrained_path == str(hps_base)
        data = DataProto.from_dict(
            tensors={"responses": _image(0).unsqueeze(0)},
            non_tensors={
                "data_source": ["pickapic_v1"],
                "reward_model": [{"ground_truth": "a red cube"}],
                "media_kind": ["image"],
                "extra_info": [{}],
            },
        )
        result = await manager.run_single(data)
        assert result["reward_score"] == pytest.approx(8.5)
        for key, expected in (
            ("hpsv2_raw", 1.0),
            ("pickscore_raw", 0.0),
            ("clipscore_raw", 2.5),
        ):
            assert result["reward_extra_info"][f"reward/preference_mix/{key}"] == pytest.approx(expected)
        assert result["reward_extra_info"]["reward/preference_mix"] == pytest.approx(8.5)
    finally:
        await executor.close()
