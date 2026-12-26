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
"""Named tensors and declarations survive both diffusion batching transports."""

from types import SimpleNamespace

import pytest
import torch
from transfer_queue import KVBatchMeta

from verl_omni.agent_loop.diffusion_agent_loop import DiffusionAgentLoopWorker
from verl_omni.agent_loop.diffusion_agent_loop_tq import DiffusionAgentLoopWorkerTQ
from verl_omni.pipelines.rollout_media import MediaArtifact, MediaSpec, artifact_fields, previews_from_batch
from verl_omni.reward_loop.reward_manager.visual import _reward_extra_info
from verl_omni.trainer.diffusion.v1 import tq_utils
from verl_omni.utils.reward_score.clap import _get_audio
from verl_omni.utils.reward_score.imagebind import _to_tchw


def _internal():
    artifacts = {
        "video_preview": MediaArtifact(
            MediaSpec("video", "decoded", "TCHW", fps=12), torch.zeros(3, 3, 2, 2, dtype=torch.uint8)
        ),
        "video_latent": MediaArtifact(
            MediaSpec("video", "latent", "CTHW"), torch.ones(16, 2, 2, 2, dtype=torch.float16)
        ),
        "audio": MediaArtifact(MediaSpec("audio", "decoded", "CT", sample_rate=24000), torch.ones(2, 16)),
    }
    fields = artifact_fields(artifacts, "video_latent", "video_preview")
    padded = {key: value.unsqueeze(0) if isinstance(value, torch.Tensor) else value for key, value in fields.items()}
    return SimpleNamespace(
        prompt_ids=torch.tensor([[1, 2]]),
        response_diffusion_output=artifacts["video_latent"].data.unsqueeze(0),
        response_logprobs=None,
        reward_score=1.0,
        num_turns=1,
        metrics=SimpleNamespace(model_dump=lambda: {}),
        extra_fields=padded,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("transport", "batch_size"),
    [("ordinary", 1), ("ordinary", 2), ("tq", 1), ("tq", 2), ("tq_alias", 2), ("tq_copy", 1)],
)
async def test_named_media_survives_to_preview_and_reward_consumers(monkeypatch, transport, batch_size):
    internals = [_internal() for _ in range(batch_size)]
    if transport == "ordinary":
        worker = object.__new__(DiffusionAgentLoopWorker)
        data = worker._postprocess(internals)
    else:
        worker = object.__new__(DiffusionAgentLoopWorkerTQ.__ray_metadata__.modified_class)
        worker._deduplicate_tq_audio = transport != "tq"
        for item in internals:
            named = item.extra_fields["media_artifact__audio"]
            item.extra_fields["audio"] = named.clone() if transport == "tq_copy" else named.view_as(named)
            item.extra_fields["audio_sample_rate"] = 24000
        stored = {}

        async def put(*, keys, fields, tags, partition_id):
            stored.update(keys=keys, fields=fields, tags=tags, partition_id=partition_id)

        monkeypatch.setattr(tq_utils.tq, "async_kv_batch_put", put)
        await worker._write_trajectories_to_tq(
            list(enumerate(internals)),
            uid="sample",
            trajectory={"step": 1},
            validate=False,
            index=0,
            gen_batch_seq=0,
        )
        assert ("audio" in stored["fields"].keys()) == (transport != "tq_alias")
        monkeypatch.setattr(tq_utils.tq, "kv_batch_get", lambda **kwargs: stored["fields"])
        meta = KVBatchMeta(keys=stored["keys"], tags=stored["tags"], partition_id=stored["partition_id"])
        data = tq_utils.diffusion_tq_batch_to_dataproto(meta)
        if transport == "tq_alias":
            assert data.batch["audio"].is_set_to(data.batch["media_artifact__audio"])
            assert all("audio" in item.extra_fields for item in internals)

    assert data.batch["media_artifact__video_latent"].dtype == torch.float16
    assert data.batch["media_artifact__video_latent"].shape == (batch_size, 16, 2, 2, 2)
    previews = previews_from_batch(data)
    assert len(previews) == batch_size and previews[0].data.dtype == torch.uint8
    assert previews[0].spec.fps == 12
    extra = _reward_extra_info(data[0])
    assert set(extra["media_artifacts"]) == {"video_preview", "video_latent", "audio"}
    audio, sample_rate = _get_audio(extra)
    assert sample_rate == 24000 and audio.shape == (16,)
    assert _to_tchw(extra["media_artifacts"]["video_preview"]).shape == (3, 3, 2, 2)
    assert data.batch["responses"].dtype == torch.float16  # preview selection never rewrites training responses


@pytest.mark.asyncio
async def test_tq_rows_carry_the_dataset_reward_inputs_to_prompt_key_scorers(monkeypatch):
    """Reward functions with ``prompt_key`` read ``reward_inputs.text`` of the dataset row, also on the V1 trainer."""
    worker = object.__new__(DiffusionAgentLoopWorkerTQ.__ray_metadata__.modified_class)
    stored = {}

    async def put(*, keys, fields, tags, partition_id):
        stored.update(keys=keys, fields=fields, tags=tags, partition_id=partition_id)

    monkeypatch.setattr(tq_utils.tq, "async_kv_batch_put", put)
    reward_inputs = {"text": {"video": "a dog runs", "audio": "barking"}}
    await worker._write_trajectories_to_tq(
        list(enumerate([_internal(), _internal()])),
        uid="sample",
        trajectory={"step": 1},
        validate=False,
        index=0,
        gen_batch_seq=0,
        reward_model={"ground_truth": "a dog runs and barks"},
        reward_inputs=reward_inputs,
    )
    monkeypatch.setattr(tq_utils.tq, "kv_batch_get", lambda **kwargs: stored["fields"])
    data = tq_utils.diffusion_tq_batch_to_dataproto(
        KVBatchMeta(keys=stored["keys"], tags=stored["tags"], partition_id=stored["partition_id"])
    )

    for row in (data[0], data[1]):
        assert row.non_tensor_batch["reward_inputs"]["text"] == reward_inputs["text"]
        assert row.non_tensor_batch["reward_model"]["ground_truth"] == "a dog runs and barks"


def test_named_scorers_reject_missing_stream_instead_of_legacy_fallback():
    with pytest.raises(ValueError, match="absent"):
        _get_audio({"media_artifacts": {}, "audio": torch.ones(16), "audio_sample_rate": 32000})
    with pytest.raises(ValueError, match="decoded video"):
        _to_tchw(MediaArtifact(MediaSpec("video", "latent", "CTHW"), torch.zeros(16, 3, 2, 2)))
