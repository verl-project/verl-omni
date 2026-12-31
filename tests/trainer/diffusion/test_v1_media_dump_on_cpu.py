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
"""CPU tests for best-effort media dumping in the diffusion V1 trainer."""

import json
import logging
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from transfer_queue import KVBatchMeta
from verl import DataProto

import verl_omni.trainer.diffusion.ray_diffusion_trainer as ray_diffusion_trainer
import verl_omni.trainer.diffusion.v1.tq_utils as tq_utils
import verl_omni.trainer.diffusion.v1.trainer_base as trainer_base_module
from verl_omni.trainer.diffusion.v1.trainer_base import PolicyGradientDiffusionTrainerV1


class _ConcreteTrainer(PolicyGradientDiffusionTrainerV1):
    def on_step_end(self):
        return None

    def on_sample_end(self):
        return None


class _FakeData:
    def __init__(self, batch, non_tensor_batch):
        self.batch = batch
        self.non_tensor_batch = non_tensor_batch

    def __len__(self):
        return len(self.batch["responses"])


def _trainer(global_steps: int = 1) -> _ConcreteTrainer:
    trainer = object.__new__(_ConcreteTrainer)
    trainer.global_steps = global_steps
    trainer._init_dump_executor()
    return trainer


def _rollout_batch_meta() -> KVBatchMeta:
    return KVBatchMeta(
        keys=["row_0_0", "row_1_0"],
        tags=[{"gen_batch_seq": 0, "prompt_index": 0}, {"gen_batch_seq": 0, "prompt_index": 1}],
        partition_id="train",
    )


def test_v1_video_dump_reuses_shared_export_and_honors_max_samples(monkeypatch, tmp_path):
    exported = []

    def fake_export(output, output_path, **kwargs):
        exported.append((output.clone(), output_path, kwargs))
        Path(output_path).write_bytes(b"video")

    monkeypatch.setattr(ray_diffusion_trainer, "export_video", fake_export)
    trainer = _trainer(global_steps=7)
    outputs = torch.randint(256, (2, 4, 3, 8, 8), dtype=torch.uint8)

    trainer._dump_generations(
        inputs=["first", "second"],
        outputs=outputs,
        gts=[None, None],
        scores=[1.0, 2.0],
        reward_extra_infos_dict={},
        dump_path=str(tmp_path),
        max_samples=1,
        fps=12,
        media_kind="video",
    )
    trainer._shutdown_dump_executor()

    assert len(exported) == 1
    torch.testing.assert_close(exported[0][0], outputs[0])
    assert exported[0][1].endswith("7/0.mp4")
    assert exported[0][2]["fps"] == 12
    rows = [json.loads(line) for line in (tmp_path / "7.jsonl").read_text().splitlines()]
    assert rows == [{"input": "first", "output": str(tmp_path / "7/0.mp4"), "gts": None, "score": 1.0, "step": 7}]


def test_v1_background_dump_failure_is_logged_and_does_not_raise(monkeypatch, caplog, tmp_path):
    trainer = _trainer(global_steps=3)

    def fail(*args, **kwargs):
        raise OSError("simulated background I/O failure")

    monkeypatch.setattr(trainer_base_module, "dump_generations", fail)
    with caplog.at_level(logging.WARNING):
        trainer._dump_generations(
            inputs=["prompt"],
            outputs=torch.zeros(1, 3, 8, 8, dtype=torch.uint8),
            gts=[None],
            scores=[0.0],
            reward_extra_infos_dict={},
            dump_path=str(tmp_path),
            media_kind="image",
        )
        trainer._shutdown_dump_executor()

    assert "Ignoring background media dump failure at step 3" in caplog.text


def test_v1_background_export_uses_submission_step_snapshot(tmp_path):
    queued = []
    trainer = object.__new__(_ConcreteTrainer)
    trainer.global_steps = 7
    trainer._dump_futures = []
    trainer._dump_executor = SimpleNamespace(submit=lambda *args: queued.append(args) or Future())
    trainer._dump_generations(
        ["prompt"], torch.zeros(1, 3, 8, 8, dtype=torch.uint8), [None], [1.0], {}, str(tmp_path), media_kind="image"
    )
    trainer.global_steps = 8
    fn, *args = queued[0]
    assert fn is ray_diffusion_trainer.dump_generations
    fn(*args)
    assert (tmp_path / "7" / "0.jpg").exists()
    assert not (tmp_path / "8").exists()
    assert json.loads((tmp_path / "7.jsonl").read_text())["step"] == 7


def test_v1_background_export_owns_cpu_media_snapshot(tmp_path):
    queued = []
    trainer = object.__new__(_ConcreteTrainer)
    trainer.global_steps = 7
    trainer._dump_futures = []
    trainer._dump_executor = SimpleNamespace(submit=lambda *args: queued.append(args) or Future())
    outputs = torch.full((1, 3, 8, 8), 7, dtype=torch.uint8)
    audio = torch.full((1, 8), 0.25)

    trainer._dump_generations(["prompt"], outputs, [None], [1.0], {}, str(tmp_path), audios=[audio], media_kind="image")

    _, _, _, dumped_outputs, *rest = queued[0]
    dumped_audios = rest[6]
    assert dumped_outputs.device.type == "cpu"
    assert dumped_outputs.data_ptr() != outputs.data_ptr()
    assert dumped_audios[0].device.type == "cpu"
    assert dumped_audios[0].data_ptr() != audio.data_ptr()
    outputs.zero_()
    audio.zero_()
    assert torch.all(dumped_outputs == 7)
    assert torch.all(dumped_audios[0] == 0.25)


@pytest.mark.parametrize("transport", ["top", "tool"])
@pytest.mark.parametrize("kinds", [["image", "video"], [None, "video"], [None, None]])
def test_v1_rollout_validates_all_declared_kinds(monkeypatch, transport, kinds):
    captured = {}
    non_tensors = {"reward_model": [{}, {}]}
    if transport == "top":
        non_tensors["media_kind"] = kinds
    else:
        non_tensors["tool_extra_fields"] = [{"media_kind": kind} for kind in kinds]
    data = DataProto.from_dict(
        tensors={
            "prompts": torch.ones(2, 1, dtype=torch.long),
            "responses": torch.zeros(2, 4, 3, 8, 8, dtype=torch.uint8),
            "sample_level_scores": torch.zeros(2, 1),
        },
        non_tensors=non_tensors,
    )
    trainer = SimpleNamespace(
        config=OmegaConf.create({"trainer": {}}),
        tokenizer=SimpleNamespace(pad_token_id=0, batch_decode=lambda *args, **kwargs: ["first", "second"]),
        _dump_generations=lambda **kwargs: captured.update(kwargs),
    )
    monkeypatch.setattr(trainer_base_module, "diffusion_tq_batch_to_dataproto", lambda *args, **kwargs: data)
    monkeypatch.setattr(trainer_base_module, "diffusion_dump_tq_fields", lambda batch_meta: [])
    if kinds == ["image", "video"]:
        with pytest.raises(ValueError, match="Conflicting media kinds"):
            _ConcreteTrainer._log_rollout_data(trainer, _rollout_batch_meta(), {}, "/tmp/unused")
        assert captured == {}
    else:
        _ConcreteTrainer._log_rollout_data(trainer, _rollout_batch_meta(), {}, "/tmp/unused")
        assert captured["media_kind"] == kinds[-1]


def test_v1_rollout_dump_prefers_current_batch_audio_over_tool_envelope(monkeypatch):
    captured = {}
    audio = torch.stack((torch.full((1, 4), 2.0), torch.full((1, 4), 1.0)))
    data = DataProto.from_dict(
        tensors={
            "prompts": torch.ones(2, 1, dtype=torch.long),
            "responses": torch.zeros(2, 4, 3, 8, 8, dtype=torch.uint8),
            "sample_level_scores": torch.zeros(2, 1),
            "audio": audio,
        },
        non_tensors={
            "reward_model": [{}, {}],
            "audio_sample_rate": np.array([48_000, 48_000], dtype=object),
            "media_kind": np.array(["video", "video"], dtype=object),
            "tool_extra_fields": [{"media_kind": "video"}, {"media_kind": "video"}],
        },
    )
    trainer = SimpleNamespace(
        config=OmegaConf.create({"trainer": {}}),
        tokenizer=SimpleNamespace(pad_token_id=0, batch_decode=lambda *args, **kwargs: ["first", "second"]),
        _dump_generations=lambda **kwargs: captured.update(kwargs),
    )
    monkeypatch.setattr(trainer_base_module, "diffusion_tq_batch_to_dataproto", lambda *args, **kwargs: data)
    monkeypatch.setattr(trainer_base_module, "diffusion_dump_tq_fields", lambda batch_meta: [])

    _ConcreteTrainer._log_rollout_data(trainer, _rollout_batch_meta(), {}, "/tmp/unused")

    torch.testing.assert_close(captured["audios"][0], audio[0])
    torch.testing.assert_close(captured["audios"][1], audio[1])
    assert captured["audio_sample_rates"] == [48_000, 48_000]


@pytest.mark.parametrize(
    ("key", "tool_value"),
    [
        ("audio", torch.zeros(1, 4)),
        ("audio_sample_rate", 16_000),
    ],
)
def test_v1_rollout_dump_rejects_conflicting_tool_media(monkeypatch, key, tool_value):
    audio = torch.stack((torch.full((1, 4), 2.0), torch.full((1, 4), 1.0)))
    data = DataProto.from_dict(
        tensors={
            "prompts": torch.ones(2, 1, dtype=torch.long),
            "responses": torch.zeros(2, 4, 3, 8, 8, dtype=torch.uint8),
            "sample_level_scores": torch.zeros(2, 1),
            "audio": audio,
        },
        non_tensors={
            "reward_model": [{}, {}],
            "audio_sample_rate": np.array([48_000, 48_000], dtype=object),
            "media_kind": np.array(["video", "video"], dtype=object),
            "tool_extra_fields": [{key: tool_value}, {key: tool_value}],
        },
    )
    trainer = SimpleNamespace(
        config=OmegaConf.create({"trainer": {}}),
        tokenizer=SimpleNamespace(pad_token_id=0, batch_decode=lambda *args, **kwargs: ["first", "second"]),
        _dump_generations=lambda **kwargs: None,
    )
    monkeypatch.setattr(trainer_base_module, "diffusion_tq_batch_to_dataproto", lambda *args, **kwargs: data)
    monkeypatch.setattr(trainer_base_module, "diffusion_dump_tq_fields", lambda batch_meta: [])

    with pytest.raises(ValueError, match=rf"Conflicting rollout media field {key!r}"):
        _ConcreteTrainer._log_rollout_data(trainer, _rollout_batch_meta(), {}, "/tmp/unused")


@pytest.mark.parametrize("failure", ["media", "table"])
def test_validation_logger_failures_are_best_effort(monkeypatch, tmp_path, caplog, failure):
    import wandb

    import verl_omni.utils.logger.tracking as tracking

    caplog.set_level(logging.WARNING, logger=tracking.logger.name)
    trainer = SimpleNamespace(global_steps=7)
    trainer.config = OmegaConf.create({"trainer": {"logger": ["wandb"], "log_val_generations": 1}})
    video_dir = tmp_path / "temporary-video"
    video_dir.mkdir()
    table_calls = []

    def fail(*args, **kwargs):
        raise OSError("simulated logger failure")

    monkeypatch.setattr(
        tracking,
        "wrap_val_samples_for_wandb",
        lambda *args, **kwargs: ([("prompt", "video", 1.0)], str(video_dir), {"val/videos/1": "video"}),
    )
    monkeypatch.setattr(wandb, "run", object())
    monkeypatch.setattr(wandb, "log", fail if failure == "media" else lambda *args, **kwargs: None)
    trainer.validation_generations_logger = SimpleNamespace(
        log=fail if failure == "table" else lambda *args: table_calls.append(args)
    )

    _ConcreteTrainer._maybe_log_val_generations(
        trainer, ["prompt"], torch.zeros(1, 4, 3, 8, 8, dtype=torch.uint8), [1.0], media_kinds=["video"]
    )
    assert "step 7" in caplog.text and "simulated logger failure" in caplog.text
    assert not video_dir.exists()
    if failure == "media":
        assert len(table_calls) == 1


def test_empty_validation_outputs_skip_logging_validation():
    trainer = SimpleNamespace(
        global_steps=1,
        config=OmegaConf.create({"trainer": {"logger": ["wandb"], "log_val_generations": 1}}),
    )

    _ConcreteTrainer._maybe_log_val_generations(trainer, [], torch.empty(0), [])


def test_invalid_modality_is_not_hidden_by_logging():
    trainer = SimpleNamespace(
        global_steps=1,
        config=OmegaConf.create({"trainer": {"logger": ["wandb"], "log_val_generations": 1}}),
    )
    with pytest.raises(ValueError, match="Unsupported media kind"):
        _ConcreteTrainer._maybe_log_val_generations(
            trainer, ["prompt"], torch.zeros(1, 3, 8, 8, dtype=torch.uint8), [1.0], media_kinds=["depth"]
        )


def test_v1_invalid_modality_fails_before_background_submission(tmp_path):
    trainer = _trainer()
    try:
        with pytest.raises(ValueError, match="Unsupported media kind"):
            trainer._dump_generations(
                inputs=["prompt"],
                outputs=torch.zeros(1, 3, 8, 8, dtype=torch.uint8),
                gts=[None],
                scores=[1.0],
                reward_extra_infos_dict={},
                dump_path=str(tmp_path),
                media_kind="depth",
            )
        assert trainer._dump_futures == []
    finally:
        trainer._shutdown_dump_executor()


def test_v1_declared_image_rank_mismatch_fails_before_background_submission(tmp_path):
    trainer = _trainer()
    try:
        with pytest.raises(ValueError, match="media_kind='image'.*rank 5"):
            trainer._dump_generations(
                inputs=["prompt"],
                outputs=torch.zeros(1, 3, 2, 8, 8, dtype=torch.uint8),
                gts=[None],
                scores=[1.0],
                reward_extra_infos_dict={},
                dump_path=str(tmp_path),
                media_kind="image",
            )
        assert trainer._dump_futures == []
    finally:
        trainer._shutdown_dump_executor()


@pytest.mark.parametrize("outputs", [torch.zeros(1, 3, 8, 8), [torch.zeros(3, 8, 8)]])
def test_v1_invalid_dtype_fails_before_background_submission(tmp_path, outputs):
    trainer = _trainer()
    try:
        with pytest.raises(ValueError, match="uint8"):
            trainer._dump_generations(["prompt"], outputs, [None], [0.0], {}, str(tmp_path), media_kind="image")
        assert trainer._dump_futures == []
    finally:
        trainer._shutdown_dump_executor()


@pytest.mark.parametrize("media_kinds", [["video", "video"], ["video", "image"], ["video", "depth"]])
def test_v1_rollout_dump_sorts_and_forwards_media_metadata(monkeypatch, media_kinds):
    trainer = object.__new__(_ConcreteTrainer)
    trainer.config = OmegaConf.create({"trainer": {"rollout_data_max_samples": 1, "video_fps": 12}})
    trainer.tokenizer = SimpleNamespace(
        pad_token_id=0,
        batch_decode=lambda prompts, skip_special_tokens: ["first" if p.item() == 1 else "second" for p in prompts],
    )
    captured = {}
    trainer._dump_generations = lambda **kwargs: captured.update(kwargs)

    audio = torch.stack((torch.full((1, 4), 2.0), torch.full((1, 4), 1.0)))
    responses = torch.stack(
        (
            torch.full((2, 3, 4, 4), 2, dtype=torch.uint8),
            torch.full((2, 3, 4, 4), 1, dtype=torch.uint8),
        )
    )
    rows = {
        "second_0_0": {
            "prompts": torch.tensor([2]),
            "responses": responses[0],
            "sample_level_scores": torch.tensor([2.0]),
            "audio": audio[0],
            "media_kind": media_kinds[0],
            "audio_sample_rate": 48_000,
        },
        "first_0_0": {
            "prompts": torch.tensor([1]),
            "responses": responses[1],
            "sample_level_scores": torch.tensor([1.0]),
            "audio": audio[1],
            "media_kind": media_kinds[1],
            "audio_sample_rate": 48_000,
        },
    }

    def fake_kv_batch_get(*, keys, partition_id, select_fields=None):
        assert partition_id == "train"
        return {
            "prompts": torch.stack([rows[k]["prompts"] for k in keys]),
            "responses": torch.stack([rows[k]["responses"] for k in keys]),
            "sample_level_scores": torch.stack([rows[k]["sample_level_scores"] for k in keys]),
            "audio": torch.stack([rows[k]["audio"] for k in keys]),
            "media_kind": [rows[k]["media_kind"] for k in keys],
            "audio_sample_rate": [rows[k]["audio_sample_rate"] for k in keys],
        }

    monkeypatch.setattr(tq_utils.tq, "kv_batch_get", fake_kv_batch_get)
    monkeypatch.setattr(trainer_base_module, "diffusion_dump_tq_fields", lambda batch_meta: [])

    batch_meta = KVBatchMeta(
        keys=["second_0_0", "first_0_0"],
        tags=[{"gen_batch_seq": 0, "prompt_index": 1}, {"gen_batch_seq": 0, "prompt_index": 0}],
        partition_id="train",
    )
    if media_kinds != ["video", "video"]:
        with pytest.raises(ValueError, match="media kind"):
            trainer._log_rollout_data(batch_meta, {}, "/tmp/unused")
        assert captured == {}
        return
    trainer._log_rollout_data(batch_meta, {}, "/tmp/unused")

    assert captured["inputs"] == ["first", "second"]
    assert captured["scores"] == [1.0, 2.0]
    assert captured["reward_extra_infos_dict"]["uid"] == ["first_0_0", "second_0_0"]
    torch.testing.assert_close(captured["outputs"][0], responses[1])
    torch.testing.assert_close(captured["audios"][0], audio[1])
    assert captured["audio_sample_rates"] == [48_000, 48_000]
    assert captured["media_kind"] == "video"
    assert captured["max_samples"] == 1
    assert captured["fps"] == 12


def test_v1_rollout_dump_uses_tool_media_when_batch_has_no_generated_media(monkeypatch):
    trainer = object.__new__(_ConcreteTrainer)
    trainer.config = OmegaConf.create({"trainer": {"rollout_data_max_samples": 1, "video_fps": 12}})
    trainer.tokenizer = SimpleNamespace(pad_token_id=0, batch_decode=lambda prompts, skip_special_tokens: ["prompt"])
    captured = {}
    trainer._dump_generations = lambda **kwargs: captured.update(kwargs)
    audio = torch.full((1, 4), 0.5)
    data = _FakeData(
        batch={
            "prompts": torch.tensor([[1]]),
            "responses": torch.zeros(1, 2, 3, 4, 4, dtype=torch.uint8),
            "sample_level_scores": torch.tensor([[1.0]]),
        },
        non_tensor_batch={
            "tool_extra_fields": [{"audio": audio, "audio_sample_rate": 48_000, "media_kind": "video"}],
        },
    )
    monkeypatch.setattr(trainer_base_module, "diffusion_tq_batch_to_dataproto", lambda *args, **kwargs: data)
    monkeypatch.setattr(trainer_base_module, "diffusion_dump_tq_fields", lambda batch_meta: [])

    trainer._log_rollout_data(SimpleNamespace(keys=["sample_0_0"], partition_id="train"), {}, "/tmp/unused")

    torch.testing.assert_close(captured["audios"][0], audio)
    assert captured["audio_sample_rates"] == [48_000]
    assert captured["media_kind"] == "video"
