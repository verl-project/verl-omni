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
"""The DanceOPD recipe: one route per optimizer step, one late state per image."""

import os
import subprocess
from collections import Counter
from itertools import chain, islice, pairwise, repeat
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from torchdata.stateful_dataloader import StatefulDataLoader

from verl_omni.pipelines.request_batch import sample_per_sample_sde_windows
from verl_omni.utils.dataset.rl_dataset import create_rl_sampler
from verl_omni.utils.misc.config import validate_config

ROOT = Path(__file__).parents[3]


@pytest.fixture
def recipe(tmp_path, monkeypatch):
    """The settings that the script hands to the trainer."""
    monkeypatch.chdir(ROOT)
    stub = tmp_path / "python3"
    stub.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "${@:3}"\n')
    stub.chmod(0o755)
    teachers = dict.fromkeys(["OCR_TEACHER_PATH", "AES_TEACHER_PATH", "GENEVAL_TEACHER_PATH"], "/ckpt/teacher")
    overrides = subprocess.check_output(
        ["bash", ROOT / "examples/danceopd_trainer/sd35/run_sd35_medium_danceopd.sh"],
        env={**os.environ, **teachers, "PATH": f"{tmp_path}:{os.environ['PATH']}"},
        text=True,
    )
    with initialize_config_dir(config_dir=str(ROOT / "verl_omni/trainer/config"), version_base=None):
        return compose("diffusion_trainer", overrides=overrides.splitlines())


def test_recipe_settings(recipe):
    validate_config(recipe)
    actor, rollout = recipe.actor_rollout_ref.actor, recipe.actor_rollout_ref.rollout
    sampler = create_rl_sampler(recipe.data, SimpleNamespace(dataframe={"data_source": ["ocr"]}))
    windows = sample_per_sample_sde_windows(
        sde_window_size=rollout.algo.sde_window_size,
        sde_window_range=rollout.algo.sde_window_range,
        num_timesteps=10,
        batch_size=64,
        generator=[torch.Generator().manual_seed(seed) for seed in range(64)],
        device="cpu",
    )

    assert actor.diffusion_loss.loss_mode == "distill_fm_mse"
    # Every image draws one of steps 5 to 8.
    assert rollout.pipeline.num_inference_steps == 10
    assert rollout.algo.sde_window_seed is None
    assert not recipe.trainer.determinism.enable
    assert set(windows) == {(5, 6), (6, 7), (7, 8), (8, 9)}
    # One batch of the sampler is one optimizer step.
    assert type(sampler).__name__ == "RouteSampler"
    assert recipe.trainer.v1.trainer_mode == "sync"
    assert not recipe.trainer.v1.sampler.drop_incomplete_groups
    assert actor.ppo_mini_batch_size == recipe.data.train_batch_size
    assert actor.ppo_epochs == 1


def _sampler(rows: dict[str, int], batch_size: int, seed: int | None = None, **kwargs):
    routes = [route for route, count in rows.items() for _ in range(count)]
    config = OmegaConf.create(
        {
            "train_batch_size": batch_size,
            "seed": seed,
            "sampler": {
                "class_path": str(ROOT / "examples/danceopd_trainer/sd35/route_sampler.py"),
                "class_name": "RouteSampler",
                "sampler_kwargs": kwargs,
            },
        }
    )
    return routes, create_rl_sampler(config, SimpleNamespace(dataframe={"data_source": routes}))


def test_single_route():
    """Every batch draws one route anew; without weights, all routes are equally likely."""
    routes, sampler = _sampler({"ocr": 10, "pickscore": 70, "geneval": 42}, batch_size=6)
    drawn = [routes[row] for row in islice(sampler, 18000)]
    batches = [drawn[start : start + 6] for start in range(0, 18000, 6)]
    neighbors = Counter(pairwise(batch[0] for batch in batches))

    assert all(len(set(batch)) == 1 for batch in batches)
    assert [count / neighbors.total() for count in neighbors.values()] == pytest.approx([1 / 9] * 9, abs=0.03)


def test_route_weights():
    routes, sampler = _sampler({"a": 10, "b": 30, "c": 10}, batch_size=1, weights={"a": 3, "b": 1, "c": 0})
    drawn = Counter(routes[row] for row in islice(sampler, 5000))

    assert set(drawn) == {"a", "b"}
    assert drawn["a"] / drawn.total() == pytest.approx(0.75, abs=0.03)


def test_order_seed():
    first, second = ([*islice(_sampler({"a": 50}, 5, seed)[1], 50)] for seed in (1, 2))
    assert first != second


def test_unknown_route():
    with pytest.raises(KeyError, match="orc"):
        _sampler({"ocr": 10}, batch_size=5, weights={"orc": 1})


@pytest.mark.parametrize("weights", [{}, {"a": 0}, {"a": 2, "b": -1}, {"a": float("inf")}])
def test_bad_weights(weights):
    with pytest.raises(ValueError, match="Route weights"):
        _sampler({"a": 10, "b": 10}, batch_size=5, weights=weights)


def test_row_reuse():
    """A route shows all its rows before it repeats one."""
    _, sampler = _sampler({"a": 8, "b": 32}, batch_size=4, weights={"a": 1})
    rows = list(islice(sampler, 40))

    assert all(sorted(rows[start : start + 8]) == list(range(8)) for start in range(0, 40, 8))
    assert rows[:8] != rows[8:16]


@pytest.mark.parametrize("step", [3, 5, 7, 12])
def test_resumed_order(step):
    """A resumed loader continues the interrupted order, also after the first epoch of five batches."""

    def _loader():
        _, sampler = _sampler({"a": 12, "b": 8}, batch_size=4)
        return StatefulDataLoader(range(20), sampler=sampler, batch_size=4, collate_fn=list)

    loader, resumed = _loader(), _loader()
    batches = chain.from_iterable(repeat(loader))
    list(islice(batches, step))
    resumed.load_state_dict(loader.state_dict())

    assert len(loader) == 5
    assert list(islice(chain.from_iterable(repeat(resumed)), 10)) == list(islice(batches, 10))
