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
"""Exercise the Wan V1 launcher's named HPSv3 path with deterministic CPU logits."""

import asyncio
import os
import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from verl import DataProto

from verl_omni.reward_loop.reward_manager import MultiVisualRewardManager
from verl_omni.reward_loop.reward_model_executor import NativeRewardExecutor
from verl_omni.utils.reward_score import hpsv3_reward
from verl_omni.workers.config.reward import (
    RewardModelSpec,
    accelerator_workers_enabled,
    normalize_reward_config,
    parse_reward_model_config,
    reward_pool_is_separate,
    reward_role_required,
    streaming_reward_enabled,
    validate_reward_model_terms,
)

ROOT = Path(__file__).resolve().parents[2]
WAN_RECIPES = ROOT / "examples/dancegrpo_trainer/wan22"
NATIVE_LAUNCHER = WAN_RECIPES / "run_wan22_5b_t2v_hpsv3_native_v1.sh"
LEGACY_LAUNCHER = WAN_RECIPES / "run_wan22_5b_t2v_hpsv3_v1.sh"


def _launch_config(tmp_path, *overrides, launcher=NATIVE_LAUNCHER, request_limit=None, frame_limit=None, device=None):
    capture = tmp_path / "trainer-args"
    env = os.environ | {
        "CAPTURE_PATH": str(capture),
        "CUSTOM_REWARD_MODEL_PATH": str(tmp_path / "HPSv3 weights.safetensors"),
        "HPSV3_BASE_MODEL_PATH": str(tmp_path / "Qwen2-VL config"),
    }
    env.pop("HPSV3_REQUEST_BATCH_SIZE", None)
    env.pop("HPSV3_FRAME_BATCH_SIZE", None)
    env.pop("HPSV3_DEVICE_INDEX", None)
    if request_limit is not None:
        env["HPSV3_REQUEST_BATCH_SIZE"] = request_limit
    if frame_limit is not None:
        env["HPSV3_FRAME_BATCH_SIZE"] = frame_limit
    if device is not None:
        env["HPSV3_DEVICE_INDEX"] = device
    subprocess.run(
        [
            "bash",
            "-c",
            'python3() { printf "%s\\0" "$@" > "$CAPTURE_PATH"; }; export -f python3; bash "$@"',
            "bash",
            str(launcher),
            *overrides,
        ],
        cwd=tmp_path,
        env=env,
        check=True,
        capture_output=True,
    )
    args = capture.read_text().rstrip("\0").split("\0")
    assert args[:2] == ["-m", "verl_omni.trainer.main_diffusion_v1"]
    with initialize_config_dir(config_dir=str(ROOT / "verl_omni/trainer/config"), version_base=None):
        config = normalize_reward_config(compose(config_name="diffusion_trainer", overrides=args[2:]))
    validate_reward_model_terms(config)
    return config


def test_native_hydra_scoring_overrides_reach_named_scorer(tmp_path):
    config = _launch_config(
        tmp_path,
        "++reward.reward_functions.hpsv3.num_frames=2",
        "++reward.reward_functions.hpsv3.top_fraction=0.5",
        frame_limit="3",
    )
    model = parse_reward_model_config("hpsv3", config.reward.models.hpsv3)
    assert model.executor.kwargs["max_batch_size"] == 64
    assert model.executor.kwargs["max_frames_per_forward"] == 3
    assert config.reward.reward_functions.hpsv3.num_frames == 2
    assert config.reward.reward_functions.hpsv3.top_fraction == 0.5
    assert not config.reward.custom_reward_function.path
    assert not config.reward.custom_reward_function.reward_kwargs


@pytest.mark.parametrize(
    ("request_limit", "device", "expected_limit", "expected_device"),
    [(None, None, 64, 0), ("1", "0", 1, 0), ("7", "1", 7, 1), ("64", "1", 64, 1)],
)
def test_wan_request_limit_keeps_default_frame_limit(tmp_path, request_limit, device, expected_limit, expected_device):
    config = _launch_config(tmp_path, request_limit=request_limit, device=device)
    model = parse_reward_model_config("hpsv3", config.reward.models.hpsv3)
    assert model.executor.model == "pkg://verl_omni.utils.reward_score.scorers.hpsv3:HPSv3Scorer"
    assert model.executor.kwargs["max_batch_size"] == expected_limit
    assert model.executor.kwargs["max_frames_per_forward"] == 4
    assert model.placement.devices == [expected_device]


@pytest.mark.parametrize("request_limit", ["0", "65", "128", "1.5"])
def test_wan_rejects_invalid_request_limits_before_trainer_start(tmp_path, request_limit):
    with pytest.raises(subprocess.CalledProcessError) as error:
        _launch_config(tmp_path, request_limit=request_limit)
    assert error.value.returncode == 2
    assert b"HPSV3_REQUEST_BATCH_SIZE must be an integer from 1 to 64" in error.value.stderr
    assert not (tmp_path / "trainer-args").exists()


@pytest.mark.parametrize(
    ("legacy_override", "config_key", "value"),
    [
        (
            "+reward.custom_reward_function.reward_kwargs.device=cpu",
            "reward.custom_reward_function.reward_kwargs.device",
            "cpu",
        ),
        ("trainer.v1.worker_side_trajectory=True", "trainer.v1.worker_side_trajectory", True),
        (
            "trainer.v1.worker_side_trajectory=${trainer.val_before_train}",
            "trainer.v1.worker_side_trajectory",
            True,
        ),
        ("reward.reward_manager.name=VisualRewardManager", "reward.reward_manager.name", "VisualRewardManager"),
        ("reward.accelerator_workers.enabled=true", "reward.accelerator_workers.enabled", True),
        ("reward.accelerator_workers={enabled:true}", "reward.accelerator_workers.enabled", True),
        ("trainer.v1={worker_side_trajectory:true}", "trainer.v1.worker_side_trajectory", True),
        ("reward.reward_model.enable=true", "reward.reward_model.enable", True),
        ("reward.num_workers=2", "reward.num_workers", 2),
    ],
)
def test_wan_preserves_legacy_reward_overrides(tmp_path, legacy_override, config_key, value):
    config = _launch_config(
        tmp_path,
        legacy_override,
        "reward.custom_reward_function.reward_kwargs.max_batch_size=3",
        launcher=LEGACY_LAUNCHER,
    )
    custom = config.reward.custom_reward_function
    assert custom.path == "verl_omni/utils/reward_score/hpsv3_reward.py"
    assert custom.name == "compute_score_hpsv3"
    assert custom.reward_kwargs.max_batch_size == 3
    assert not config.reward.models and not config.reward.reward_functions
    assert streaming_reward_enabled(config) == (config_key != "reward.reward_model.enable")
    assert accelerator_workers_enabled(config) == (config_key == "reward.accelerator_workers.enabled")
    assert OmegaConf.select(config, config_key) == value


def _video(values):
    frames = [torch.full((3, 2, 2), value, dtype=torch.uint8) for value in values]
    return DataProto.from_dict(
        tensors={"responses": torch.stack(frames).unsqueeze(0)},
        non_tensors={
            "data_source": ["wan"],
            "reward_model": [{"ground_truth": "prompt"}],
            "media_kind": ["video"],
            "extra_info": [{"fps": 24}],
        },
    )


class _FakeInferencer:
    def __init__(self, calls, checkpoint_path, base_config, device, **kwargs):
        self.model = torch.nn.Identity()
        self.device = device
        self.calls = calls
        assert checkpoint_path.endswith("HPSv3 weights.safetensors")
        assert base_config.endswith("Qwen2-VL config")
        assert torch.device(device).type == "cpu"

    def reward(self, images, prompts):
        pixels = [image.getpixel((0, 0))[0] for image in images]
        self.calls.append(pixels)
        assert prompts == ["prompt"] * len(pixels)
        if 99 in pixels:
            raise RuntimeError("injected HPSv3 forward failure")
        return torch.tensor([[float(pixel), -float(pixel)] for pixel in pixels])


@pytest.mark.asyncio
async def test_wan_launcher_scores_through_cpu_executor(tmp_path, monkeypatch):
    config = _launch_config(
        tmp_path,
        "++reward.reward_functions.hpsv3.num_frames=2",
        "++reward.models.hpsv3.executor.kwargs.max_frames_per_forward=3",
        request_limit="2",
    )
    model = parse_reward_model_config("hpsv3", config.reward.models.hpsv3)
    assert model.model_path == str(tmp_path / "HPSv3 weights.safetensors")
    assert model.placement.devices == [0]
    assert model.executor.kwargs["max_batch_size"] == 2
    assert model.resolved_offload is True
    assert reward_role_required(config) and not reward_pool_is_separate(config)
    assert not streaming_reward_enabled(config)
    assert config.trainer.use_v1 and config.trainer.v1.trainer_mode == "sync"
    calls = []
    monkeypatch.setattr(hpsv3_reward, "_HPSv3Inferencer", lambda **kwargs: _FakeInferencer(calls, **kwargs))

    def reject_legacy_queue():
        raise AssertionError("the migrated recipe entered the private HPSv3 queue")

    monkeypatch.setattr(hpsv3_reward, "_get_batching_state", reject_legacy_queue)
    executor = NativeRewardExecutor(
        RewardModelSpec(
            name="hpsv3",
            backend=model.backend,
            model_path=model.model_path,
            executor_config={"model": model.executor.model, "kwargs": model.executor.kwargs},
            device_type="cpu",
        )
    )
    manager = MultiVisualRewardManager(config, MagicMock(), compute_score=None)
    manager.set_reward_executors({}, {"hpsv3": executor})
    await executor.wake_up()
    try:
        samples = [_video([2, 50, 8]), _video([6, 50, 10])]
        results = await asyncio.gather(*(manager.run_single(sample) for sample in samples))
        assert [result["reward_score"] for result in results] == pytest.approx([0.5, 0.8])
        assert [result["reward_extra_info"]["reward/hpsv3/hpsv3_raw"] for result in results] == [5.0, 8.0]
        assert calls == [[2, 8, 6], [10]]

        await executor.sleep()
        await executor.wake_up()
        calls.clear()
        broken = await asyncio.gather(
            manager.run_single(_video([2, 8])),
            manager.run_single(_video([99, 10])),
            manager.run_single(_video([20, 22])),
            return_exceptions=True,
        )
        assert all(isinstance(error, RuntimeError) and "injected" in str(error) for error in broken[:2])
        assert broken[2]["reward_score"] == pytest.approx(2.1)
        assert calls == [[2, 8, 99], [10], [20, 22]]
    finally:
        await executor.close()
