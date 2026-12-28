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
"""Exercise the pinned V1 validator with in-memory queue rows and generated speech."""

import json
import sys
import wave
from concurrent.futures import ThreadPoolExecutor
from itertools import cycle
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import transfer_queue as tq
from hydra import compose, initialize_config_module
from omegaconf import OmegaConf
from verl.trainer.ppo.v1.trainer_base import PPOTrainer
from verl.utils.logger.tracking import ValidationGenerationsLogger
from verl.utils.tensor.tensordict_utils import list_of_dict_to_tensordict

from verl_omni.trainer.omni.ray_omni_trainer import OmniPPOTrainerSync


@pytest.mark.parametrize("name", ["omni_trainer", "omni_megatron_trainer"])
def test_audio_logging_defaults_off(name):
    with initialize_config_module(config_module="verl_omni.trainer.config", version_base=None):
        assert compose(config_name=name).trainer.v1.log_val_audio is False


@pytest.fixture
def validation(monkeypatch, tmp_path):
    trainer = object.__new__(OmniPPOTrainerSync)
    trainer.config = OmegaConf.create(
        {
            "trainer": {
                "v1": {"log_val_audio": True},
                "logger": ["console"],
                "log_val_generations": 3,
                "validation_data_dir": str(tmp_path),
            },
            "data": {},
            "actor_rollout_ref": {"rollout": {"val_kwargs": {"n": 1}}},
        }
    )
    trainer.global_steps = 7
    trainer.validation_generations_logger = Mock()
    trainer.tokenizer = Mock(pad_token_id=0, decode=lambda ids, **kwargs: f"token {ids.max()}")
    trainer.agent_loop_manager = Mock()
    trainer.reward_loop_manager = Mock()
    trainer._val_metrics_update = Mock(return_value={})

    # Final outputs arrive in a different order from the UID-sorted JSONL.
    batches = [["b_0_0", "c_0_0", "b_0_1"], ["a_0_0", "a_1_0"]]
    trainer.val_dataloader = [{"raw_prompt": ["b", "c"]}, {"raw_prompt": ["a"], "__rollout_n__": [2]}]
    replies = cycle((SimpleNamespace(keys=keys, partition_id="val"), {}, 0) for keys in batches)
    trainer.sample_calls = []

    def sample(self, **kwargs):
        trainer.sample_calls.append(kwargs)
        return next(replies)

    monkeypatch.setattr(PPOTrainer, "_sample_replay", sample)
    rows = {}
    for i, key in enumerate(batches[0] + batches[1]):
        rows[key] = {
            "uid": key.split("_")[0],
            "prompts": torch.arange(i + 1) + 10,
            "responses": torch.arange(i + 1),
            "num_turns": 1,
            "rm_scores": torch.tensor([i / 4]),
            "raw_prompt": [{"role": "user", "content": f"prompt {i}"}],
            "extra_fields": {
                "audio": torch.tensor([i / 8, -0.5]),
                "audio_sample_rate": 16000 + i,
                "reward_extra_info": {"audio_path": f"scorer/{i}.wav"},
            },
        }
    reads = []

    def get(keys, partition_id, select_fields):
        assert partition_id == "val"
        if "raw_prompt" in select_fields:
            reads.append(keys)
        return list_of_dict_to_tensordict([{k: v for k, v in rows[key].items() if k in select_fields} for key in keys])

    monkeypatch.setattr(tq, "kv_batch_get", get)
    monkeypatch.setattr(tq, "kv_batch_put", Mock())
    monkeypatch.setattr(tq, "kv_clear", Mock())
    with ThreadPoolExecutor(max_workers=1) as executor:
        trainer._dump_executor = executor
        trainer._dump_futures = []
        yield trainer, rows, reads
    assert trainer._validation_audio is None


def _validate_and_read(trainer, tmp_path):
    trainer._validate()
    for future in trainer._dump_futures:
        future.result()
    return [json.loads(line) for line in (tmp_path / "7.jsonl").read_text().splitlines()]


@pytest.mark.parametrize(
    "option,value", [("v1.log_val_audio", False), ("log_val_generations", 0), ("validation_data_dir", None)]
)
def test_skips_audio_reads_when_unused(validation, option, value):
    trainer, _, reads = validation
    OmegaConf.update(trainer.config.trainer, option, value)
    trainer._validate()
    assert not reads


def test_string_flag_cannot_enable_audio_logging(validation):
    trainer, _, _ = validation
    trainer.config.trainer.v1.log_val_audio = "false"
    with pytest.raises(ValueError, match="log_val_audio must be a boolean"):
        trainer._validate()


def test_final_audio_follows_scores_across_batches_and_sorted_dump(validation, tmp_path, monkeypatch):
    trainer, rows, reads = validation
    trainer.config.trainer.logger = ["mlflow", "swanlab"]
    trainer.validation_generations_logger = ValidationGenerationsLogger()
    artifact = []
    mlflow = Mock(log_artifact=lambda path: artifact.extend(json.loads(path.read_text())))
    swanlab = Mock()
    monkeypatch.setitem(sys.modules, "mlflow", mlflow)
    monkeypatch.setitem(sys.modules, "swanlab", swanlab)
    records = _validate_and_read(trainer, tmp_path)
    assert reads == [["c_0_0", "b_0_1"], ["a_0_0"]]
    assert [r["uid"] for r in records] == sorted(rows)
    retained = {r["uid"]: r for r in records if r["validation_audio_path"] is not None}
    expected = ["c_0_0", "b_0_1", "a_0_0"]
    assert retained.keys() == set(expected)
    assert len(artifact) == len(expected)
    assert swanlab.Audio.call_count == len(expected)
    for i, key in enumerate(expected, 1):
        row = retained[key]
        assert row["audio_path"] == f"scorer/{i}.wav"
        assert (row["input"], row["output"], row["score"]) == (f"prompt {i}", f"token {i}", i / 4)
        assert artifact[i - 1] == {k: row[k] for k in ("input", "output", "score")}
        path = str(tmp_path / row["validation_audio_path"])
        with wave.open(path, "rb") as wav:
            assert wav.getframerate() == 16000 + i


def test_failed_retry_keeps_previous_manifest_and_wav(validation, tmp_path):
    trainer, rows, _ = validation
    manifest = tmp_path / "7.jsonl"
    first = _validate_and_read(trainer, tmp_path)
    original = manifest.read_bytes()
    path = tmp_path / first[0]["validation_audio_path"]
    previous = path.read_bytes()
    rows["a_0_0"]["extra_fields"]["audio"] = torch.ones(3)
    # A later row fails after the writer has serialized the first one.
    rows["a_1_0"]["extra_fields"]["reward_extra_info"]["bad"] = object()
    with pytest.raises(TypeError, match="not JSON serializable"):
        _validate_and_read(trainer, tmp_path)
    assert manifest.read_bytes() == original
    assert path.read_bytes() == previous


def test_tracker_only_keeps_text_and_audio_aligned(validation, monkeypatch):
    trainer, rows, reads = validation
    trainer.config.trainer.validation_data_dir = None
    trainer.config.trainer.logger = "wandb"
    rows["c_0_0"]["extra_fields"] = {}
    wandb = Mock(Audio=lambda audio, sample_rate: (audio[0, 0], sample_rate))
    monkeypatch.setitem(sys.modules, "wandb", wandb)
    trainer._validate()
    assert reads == [["c_0_0", "b_0_1"], ["a_0_0"]]
    logged = [
        ("token 11", "token 1", 0.25),
        ("prompt 2", "val/audios/sample_2", 0.5),
        ("prompt 3", "val/audios/sample_3", 0.75),
    ]
    trainer.validation_generations_logger.log.assert_called_once_with(["wandb"], logged, 7)
    assert wandb.log.call_args.args[0] == {"val/audios/sample_2": (0.25, 16002), "val/audios/sample_3": (0.375, 16003)}


def test_wandb_and_vemlp_keep_separate_histories(validation, monkeypatch):
    from wandb import Table

    trainer, _, _ = validation
    trainer.config.trainer.logger = ["wandb", "vemlp_wandb"]
    trainer.config.trainer.log_val_generations = 1
    trainer.config.trainer.validation_data_dir = None
    trainer.validation_generations_logger = ValidationGenerationsLogger()
    wandb, vemlp = Mock(Table=Table), Mock(Table=Table)
    monkeypatch.setitem(sys.modules, "wandb", wandb)
    monkeypatch.setitem(sys.modules, "volcengine_ml_platform", SimpleNamespace(wandb=vemlp))

    for step in (1, 2):
        trainer.global_steps = step
        trainer._validate()
        for sdk, output in ((wandb, "val/audios/sample_1"), (vemlp, "token 1")):
            table = sdk.log.call_args.args[0]["val/generations"]
            assert table.data == [[i, "prompt 1", output, 0.25] for i in range(1, step + 1)]


@pytest.mark.parametrize(
    "fields, error",
    [
        ({"audio_sample_rate": None}, "audio_sample_rate"),
        ({"audio_sample_rate": 0}, "sample_rate"),
        ({"audio": torch.tensor([float("nan")])}, "Non-finite"),
        ({"reward_extra_info": {"validation_audio_path": "old.wav"}}, "validation_audio_path"),
    ],
)
def test_invalid_audio_metadata_fails_before_export(validation, tmp_path, fields, error):
    trainer, rows, _ = validation
    rows["b_0_1"]["extra_fields"].update(fields)
    with pytest.raises(ValueError, match=error):
        trainer._validate()
    assert tq.kv_clear.call_count == len(trainer.sample_calls)
    tq.kv_clear.assert_any_call(keys=["b_0_0", "c_0_0", "b_0_1"], partition_id="val")
    assert not list(tmp_path.iterdir())
