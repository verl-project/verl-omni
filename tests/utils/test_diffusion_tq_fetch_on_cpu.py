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

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from hydra import compose, initialize_config_dir
from tensordict import NonTensorStack, TensorDict
from transfer_queue import KVBatchMeta
from verl.protocol import BatchData
from verl.utils.misc.config import omega_conf_to_dataclass
from verl.utils.tensor import tensordict_utils as tu

import verl_omni
from verl_omni.trainer.diffusion.rollout_correction import compute_rollout_corr_metrics_from_batch
from verl_omni.trainer.diffusion.v1 import tq_utils, trainer_base
from verl_omni.workers.config.diffusion.model import (
    DIFFUSION_TQ_CACHE_SCOPE,
    DIFFUSION_TQ_KEYS,
    DiffusionTrajectoryFieldsConfig,
)
from verl_omni.workers.diffusion_tq import DiffusionTrajectoryMaterializer, materialize_diffusion_trajectory
from verl_omni.workers.engine_workers import ActorRolloutRefWorker
from verl_omni.workers.utils.padding import embeds_padding_2_no_padding

FIELDS = DiffusionTrajectoryFieldsConfig(
    required=["all_latents", "prompt_embeds", "pooled_prompt_embeds"],
    optional=["prompt_embeds_mask", "negative_prompt_embeds"],
)


@pytest.fixture
def storage(monkeypatch):
    payload = TensorDict(
        {
            "prompts": torch.zeros(2, 4, dtype=torch.long),
            "uid": NonTensorStack("a", "b"),
            "rm_scores": torch.tensor([[1.0], [3.0]]),
            "responses": torch.zeros(2, 3, 8, 8, dtype=torch.uint8),
            "media_artifact__image_preview": torch.zeros(2, 3, 8, 8, dtype=torch.uint8),
            "extra_fields": NonTensorStack(
                *({"reward_extra_info": {"brightness": float(index)}} for index in range(2))
            ),
            "all_latents": torch.arange(96, dtype=torch.float32).reshape(2, 3, 1, 4, 4),
            "all_timesteps": torch.tensor([[900.0, 500.0], [900.0, 500.0]]),
            "prompt_embeds": torch.arange(64, dtype=torch.float32).reshape(2, 4, 8),
            "prompt_embeds_mask": torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]]),
            "pooled_prompt_embeds": torch.ones(2, 4),
            "rollout_log_probs": torch.zeros(2, 2),
        },
        batch_size=[2],
    )
    state = SimpleNamespace(payload=payload, reads=[], missing_keys=set(), last_read=None)

    def get(*, keys, partition_id, select_fields):
        assert partition_id == "train"
        state.reads.append((list(keys), select_fields))
        indices = [0 if key.startswith("a_") else 1 for key in keys if key not in state.missing_keys]
        selected = state.payload
        if select_fields is not None:
            selected = selected.select(*(field for field in select_fields if field in selected.keys()))
        nested = [key for key, value in selected.items() if isinstance(value, torch.Tensor) and value.is_nested]
        result = selected.exclude(*nested)[indices]
        for field in nested:
            rows = selected[field].unbind()
            result[field] = torch.nested.as_nested_tensor([rows[index] for index in indices], layout=torch.jagged)
        state.last_read = result
        return result

    monkeypatch.setattr(tq_utils.tq, "kv_batch_get", get)
    return state


def read_training_batch(projected=True, cache_bytes=0):
    trainer = SimpleNamespace(
        config=SimpleNamespace(algorithm=SimpleNamespace(adv_estimator="flow_grpo")),
        worker_side_trajectory=projected,
        trajectory_cache_max_bytes=cache_bytes,
        tokenizer=SimpleNamespace(pad_token_id=0),
    )
    meta = KVBatchMeta(
        keys=["b_0_0", "a_0_0"],
        tags=[{"gen_batch_seq": 0, "prompt_index": 1}, {"gen_batch_seq": 0, "prompt_index": 0}],
        partition_id="train",
    )
    return trainer_base.PolicyGradientDiffusionTrainerV1._read_training_batch(trainer, meta)


def compose_trainer(overrides):
    with initialize_config_dir(config_dir=str(Path(verl_omni.__file__).parent / "trainer/config"), version_base=None):
        return compose(config_name="diffusion_trainer", overrides=overrides)


def test_projection_carries_only_row_keys_and_preserves_driver_diagnostics(storage):
    projected = read_training_batch()
    fields = storage.reads[0][1]
    assert set(fields) == {"prompts", "uid", "rm_scores", "all_timesteps", "extra_fields", "rollout_log_probs"}
    assert projected.meta_info == {}
    assert projected.non_tensor_batch[DIFFUSION_TQ_KEYS].tolist() == ["a_0_0", "b_0_0"]
    assert [info["brightness"] for info in projected.non_tensor_batch["reward_extra_info"]] == [0.0, 1.0]
    full = read_training_batch(projected=False)
    assert DIFFUSION_TQ_KEYS not in full.non_tensor_batch
    for data in (projected, full):
        data.batch["old_log_probs"] = torch.tensor([[0.1, -0.1], [0.2, -0.2]])
    before = compute_rollout_corr_metrics_from_batch(full, bypass_mode=False)
    after = compute_rollout_corr_metrics_from_batch(projected, bypass_mode=False)
    assert any("/ts_" in key for key in before)
    assert after == before


def test_configured_worker_fields_and_training_artifact_follow_reordered_rows(storage):
    config = compose_trainer(
        [
            "actor_rollout_ref.model.trajectory_fields.required=[denoise_states,media_artifact__source_latent]",
            "actor_rollout_ref.model.trajectory_fields.optional=[unused_field,advantages]",
        ]
    )
    fields = omega_conf_to_dataclass(config.actor_rollout_ref.model.trajectory_fields)
    assert isinstance(fields, DiffusionTrajectoryFieldsConfig)
    states = storage.payload["all_latents"]
    storage.payload["denoise_states"] = states
    storage.payload["media_artifact__source_latent"] = states[:, 0]
    storage.payload["advantages"] = torch.zeros(2, 2)
    data = read_training_batch().select_idxs([1, 0, 1]).to_tensordict()
    data["advantages"] = torch.ones(3, 2)

    result = materialize_diffusion_trajectory(data, fields)
    assert storage.reads[1] == (["b_0_0", "a_0_0"], fields.required + fields.optional)
    assert len(storage.reads) == 2
    assert DIFFUSION_TQ_KEYS not in result
    assert "media_artifact__image_preview" not in result
    assert "unused_field" not in result
    torch.testing.assert_close(result["denoise_states"], states[[1, 0, 1]])
    torch.testing.assert_close(result["media_artifact__source_latent"], states[[1, 0, 1], 0])
    torch.testing.assert_close(result["advantages"], data["advantages"])


@pytest.mark.parametrize("stage,field", [("driver", "rm_scores"), ("worker", "all_latents")])
def test_missing_required_fields_fail_without_full_read(storage, stage, field):
    storage.payload = storage.payload.exclude(field)
    with pytest.raises(ValueError, match=rf"(?i)missing required .*fields.*{field}"):
        data = read_training_batch()
        if stage == "worker":
            materialize_diffusion_trajectory(data.to_tensordict(), FIELDS)
    assert len(storage.reads) == (1 if stage == "driver" else 2)
    assert all(selected is not None for _, selected in storage.reads)


def test_worker_reports_row_dropped_by_tq(storage):
    data = read_training_batch().to_tensordict()
    storage.missing_keys.add("b_0_0")
    with pytest.raises(ValueError, match="row count mismatch: expected 2, got 1"):
        materialize_diffusion_trajectory(data, FIELDS)


def test_data_parallel_dispatch_keeps_keys_aligned(storage):
    data = read_training_batch().to_tensordict()
    for index, chunk in enumerate(BatchData(data).chunk(chunks=2)):
        result = materialize_diffusion_trajectory(chunk, FIELDS)
        torch.testing.assert_close(result["all_latents"], storage.payload["all_latents"][index : index + 1])


def test_worker_reuses_fetched_latents_for_unique_rows(storage):
    data = read_training_batch().select_idxs([1, 0]).to_tensordict()
    result = materialize_diffusion_trajectory(data, FIELDS)
    torch.testing.assert_close(result["all_latents"], storage.payload["all_latents"][[1, 0]])
    assert result["all_latents"].data_ptr() == storage.last_read["all_latents"].data_ptr()


@pytest.mark.parametrize("method", ["infer_actor_batch", "infer_ref_batch", "update_actor"])
@pytest.mark.parametrize("projected", [True, False])
def test_worker_entrypoints_keep_tensor_dict_rpc_contract(storage, method, projected):
    data = read_training_batch(projected=projected).to_tensordict()
    expected = TensorDict({"log_probs": torch.ones(2, 2)}, batch_size=[2])

    def compute(data):
        torch.testing.assert_close(data["all_latents"], storage.payload["all_latents"])
        assert DIFFUSION_TQ_KEYS not in data
        assert tu.get_non_tensor_data(data, "enable_routing_replay", None) == (method != "infer_ref_batch")
        return expected

    engine = SimpleNamespace(infer_batch=compute, train_mini_batch=compute)
    worker = SimpleNamespace(
        actor=engine,
        ref=engine,
        _trajectory_materializer=DiffusionTrajectoryMaterializer(FIELDS),
        enable_routing_replay=True,
        config=SimpleNamespace(actor={}),
    )
    result = getattr(ActorRolloutRefWorker, method)(worker, data)
    torch.testing.assert_close(result["log_probs"], expected["log_probs"])
    assert len(storage.reads) == (2 if projected else 1)


@pytest.mark.parametrize("has_materializer", [False, True])
def test_shared_actor_update_accepts_batches_without_diffusion_keys(storage, has_materializer):
    batch = TensorDict({"input_ids": torch.ones(2, 3, dtype=torch.long)}, batch_size=[2])
    materialized = batch.clone()
    materialized["deferred_input"] = torch.zeros(2, 3)

    @contextmanager
    def materialize(data, *, action):
        assert data is batch
        assert action == "update"
        yield materialized

    def compute(data):
        assert data is (materialized if has_materializer else batch)
        return data

    worker = SimpleNamespace(
        actor=SimpleNamespace(train_mini_batch=compute),
        _trajectory_materializer=SimpleNamespace(materialize=materialize) if has_materializer else None,
        enable_routing_replay=False,
        config=SimpleNamespace(actor={}),
    )
    result = ActorRolloutRefWorker.update_actor(worker, batch)
    torch.testing.assert_close(result["input_ids"], batch["input_ids"])
    assert ("deferred_input" in result.keys()) == has_materializer
    assert not storage.reads


@pytest.fixture
def ragged_storage(storage):
    storage.payload["prompt_embeds"] = torch.nested.as_nested_tensor(
        [torch.arange(24).reshape(3, 8).float(), torch.arange(16).reshape(2, 8).float()], layout=torch.jagged
    )
    storage.payload["prompt_embeds_mask"] = torch.nested.as_nested_tensor(
        [torch.ones(3, dtype=torch.long), torch.ones(2, dtype=torch.long)], layout=torch.jagged
    )
    return storage


def _actor_worker(compute):
    def run(data):
        return compute(data)

    engine = SimpleNamespace(infer_batch=run, train_mini_batch=run)
    return SimpleNamespace(
        actor=engine,
        ref=engine,
        _trajectory_materializer=DiffusionTrajectoryMaterializer(FIELDS),
        enable_routing_replay=False,
        config=SimpleNamespace(actor={}),
    )


def test_same_shard_reuses_trajectory_through_colocated_reference_and_update(ragged_storage):
    data = read_training_batch(cache_bytes=4096).select_idxs([1, 0, 1])
    shard = BatchData(data.to_tensordict()).chunk(chunks=1)[0]
    consumed = []

    def compute(batch):
        assert DIFFUSION_TQ_CACHE_SCOPE not in batch.keys()
        assert DIFFUSION_TQ_KEYS not in batch.keys()
        consumed.append(batch)

    worker = _actor_worker(compute)
    ActorRolloutRefWorker.infer_actor_batch(worker, shard.clone(False))
    ActorRolloutRefWorker.infer_ref_batch(worker, shard.clone(False))
    update = shard.clone(False)
    update["advantages"] = torch.full((3, 2), 2.0)
    ActorRolloutRefWorker.update_actor(worker, update)
    assert len(ragged_storage.reads) == 2
    for batch in consumed:
        torch.testing.assert_close(batch["all_latents"], ragged_storage.payload["all_latents"][[1, 0, 1]])
        for actual, expected in zip(
            batch["prompt_embeds"].unbind(),
            (ragged_storage.payload["prompt_embeds"][i] for i in [1, 0, 1]),
            strict=True,
        ):
            torch.testing.assert_close(actual, expected)
    assert "advantages" not in consumed[0]
    torch.testing.assert_close(consumed[2]["advantages"], update["advantages"])

    ActorRolloutRefWorker.update_actor(worker, update)
    assert len(ragged_storage.reads) == 3


def test_lora_reference_in_actor_reuses_trajectory_through_update(storage):
    shard = read_training_batch(cache_bytes=4096).to_tensordict()
    worker_reads = len(storage.reads)
    adapter_disabled = []

    def compute(batch):
        torch.testing.assert_close(batch["all_latents"], storage.payload["all_latents"])
        adapter_disabled.append(tu.get_non_tensor_data(batch, "no_lora_adapter", False))

    worker = _actor_worker(compute)
    ActorRolloutRefWorker.infer_actor_batch(worker, shard.clone(False))
    assert len(storage.reads) == worker_reads + 1

    reference = shard.clone(False)
    tu.assign_non_tensor(reference, no_lora_adapter=True)
    ActorRolloutRefWorker.infer_actor_batch(worker, reference)
    assert len(storage.reads) == worker_reads + 1

    ActorRolloutRefWorker.update_actor(worker, shard.clone(False))
    assert len(storage.reads) == worker_reads + 1
    assert adapter_disabled == [False, True, False]

    ActorRolloutRefWorker.update_actor(worker, shard.clone(False))
    assert len(storage.reads) == worker_reads + 2


def test_different_reference_shard_does_not_displace_actor_trajectory(storage):
    data = read_training_batch(cache_bytes=4096)
    worker = _actor_worker(lambda batch: batch.select("all_latents"))
    actor_shard = data.select_idxs([0]).to_tensordict()
    ref_shard = data.select_idxs([1]).to_tensordict()
    ActorRolloutRefWorker.infer_actor_batch(worker, actor_shard)
    ref = ActorRolloutRefWorker.infer_ref_batch(worker, ref_shard)
    update = ActorRolloutRefWorker.update_actor(worker, actor_shard)
    assert len(storage.reads) == 3
    torch.testing.assert_close(ref["all_latents"], storage.payload["all_latents"][1:])
    torch.testing.assert_close(update["all_latents"], storage.payload["all_latents"][:1])


@pytest.mark.parametrize("change", ["order", "duplicates", "scope", "shadowed", "mutation", "over_budget"])
def test_actor_cache_refetches_incompatible_or_oversize_trajectory(storage, change):
    data = read_training_batch(cache_bytes=1 if change == "over_budget" else 4096)

    def infer(batch):
        if change == "mutation":
            batch["all_latents"].add_(100)

    worker = _actor_worker(infer)
    worker.actor.train_mini_batch = lambda data: data.select("all_latents")
    ActorRolloutRefWorker.infer_actor_batch(worker, data.to_tensordict())
    expected = storage.payload["all_latents"]
    if change == "order":
        data = data.select_idxs([1, 0])
        expected = expected[[1, 0]]
    elif change == "duplicates":
        data = data.select_idxs([0, 0])
        expected = expected[[0, 0]]
    elif change == "scope":
        storage.payload["all_latents"] = expected + 123
        expected = storage.payload["all_latents"]
        data = read_training_batch(cache_bytes=4096)
    elif change == "shadowed":
        expected = expected + 123
        data.batch["all_latents"] = expected
    worker_reads = len(storage.reads)
    result = ActorRolloutRefWorker.update_actor(worker, data.to_tensordict())
    assert len(storage.reads) == worker_reads + 1
    torch.testing.assert_close(result["all_latents"], expected)


@pytest.mark.parametrize("failure", ["infer_actor_batch", "update_actor"])
def test_actor_cache_is_discarded_on_worker_failure(storage, failure):
    batch = read_training_batch(cache_bytes=4096).to_tensordict()
    worker = _actor_worker(lambda data: None)

    def fail(*args, **kwargs):
        raise RuntimeError("model failed")

    if failure == "infer_actor_batch":
        worker.actor.infer_batch = fail
    else:
        ActorRolloutRefWorker.infer_actor_batch(worker, batch)
        worker.actor.train_mini_batch = fail
    with pytest.raises(RuntimeError, match="model failed"):
        getattr(ActorRolloutRefWorker, failure)(worker, batch)
    assert len(storage.reads) == 2
    worker.actor.train_mini_batch = lambda data: None
    ActorRolloutRefWorker.update_actor(worker, batch)
    assert len(storage.reads) == 3


@pytest.mark.parametrize(
    ("mask", "order"),
    [
        pytest.param(None, [1, 0, 1], id="nested"),
        pytest.param([[1, 1, 0], [1, 1, 0]], [1, 0, 1], id="dense-subset"),
        pytest.param([[1, 1, 0], [1, 1, 0]], [1], id="short-shard"),
    ],
)
def test_ragged_embeds_match_full_read(ragged_storage, mask, order):
    if mask is not None:
        ragged_storage.payload["prompt_embeds_mask"] = torch.tensor(mask, dtype=torch.long)
    full = read_training_batch(projected=False).select_idxs(order)
    projected = read_training_batch().select_idxs(order)
    expected = embeds_padding_2_no_padding(full.to_tensordict())
    actual = materialize_diffusion_trajectory(projected.to_tensordict(), FIELDS)
    for key in ("prompt_embeds", "prompt_embeds_mask"):
        for expected_row, actual_row in zip(expected[key].unbind(), actual[key].unbind(), strict=True):
            torch.testing.assert_close(expected_row, actual_row, rtol=0, atol=0)


@pytest.mark.parametrize("mask", [None, [[1, 1, 1, 1], [1, 1, 1, 1]], [[1, 1, 1], [1, 0, 1]]])
def test_invalid_mask_on_ragged_embeds_fails_closed(ragged_storage, mask):
    if mask is None:
        ragged_storage.payload = ragged_storage.payload.exclude("prompt_embeds_mask")
    else:
        ragged_storage.payload["prompt_embeds_mask"] = torch.tensor(mask, dtype=torch.long)
    with pytest.raises(ValueError, match="requires 'prompt_embeds_mask'|incompatible 'prompt_embeds_mask'"):
        materialize_diffusion_trajectory(read_training_batch().to_tensordict(), FIELDS)


@pytest.mark.parametrize(
    "optional", [["all_latents"], ["all_timesteps"], [DIFFUSION_TQ_KEYS], [DIFFUSION_TQ_CACHE_SCOPE], [""]]
)
def test_invalid_field_groups_rejected_during_config_construction(optional):
    with pytest.raises(ValueError, match="distinct non-empty names|driver-owned"):
        DiffusionTrajectoryFieldsConfig(required=["all_latents"], optional=optional)


@pytest.mark.parametrize(
    "overrides, message",
    [
        (["trainer.v1.worker_side_trajectory=bad"], "must be a boolean"),
        (["trainer.v1.trajectory_cache_max_bytes=-1"], "must be a non-negative integer"),
        (["trainer.v1.trajectory_cache_max_bytes=true"], "must be a non-negative integer"),
        (["trainer.v1.trajectory_cache_max_bytes=1"], "requires worker_side_trajectory=true"),
        (["trainer.v1.worker_side_trajectory=true", "trainer.v1.trainer_mode=separate_async"], "trainer_mode=sync"),
        (["trainer.v1.worker_side_trajectory=true", "reward.reward_model.enable=true"], "rollout-side rewards"),
        (["trainer.v1.worker_side_trajectory=true", "distillation.enabled=true"], "no teacher"),
        (["trainer.v1.worker_side_trajectory=true"], "trajectory_fields.required"),
        (
            [
                "trainer.v1.worker_side_trajectory=true",
                "algorithm.trainer_type=direct_preference",
                "actor_rollout_ref.actor.diffusion_loss.loss_mode=dpo",
            ],
            "direct-preference",
        ),
    ],
)
def test_unsupported_enabled_modes_fail_at_trainer_construction(overrides, message):
    from verl_omni.trainer.diffusion.v1.trainer_sync import PolicyGradientDiffusionTrainerV1Sync

    with pytest.raises(ValueError, match=message):
        PolicyGradientDiffusionTrainerV1Sync(compose_trainer(overrides))


def test_indexed_trajectory_reads_restore_pairs_and_preserve_condition(storage):
    endpoints = torch.arange(2 * 3 * 2 * 4, dtype=torch.float32).reshape(2, 3, 2, 4)
    storage.payload.pop("all_latents")
    storage.payload["trajectory_endpoints"] = endpoints
    storage.payload["trajectory_endpoint_indices"] = torch.tensor([[[0, 1], [1, 2]]] * 2)
    storage.payload["trajectory_step_ids"] = torch.tensor([[3, 4], [6, 7]])
    storage.payload["condition_image_latents"] = torch.arange(8, dtype=torch.float32).reshape(2, 1, 4)

    full = read_training_batch(projected=False).to_tensordict()
    deferred = read_training_batch().select_idxs([1, 0, 1]).to_tensordict()
    fields = DiffusionTrajectoryFieldsConfig(
        required=["all_latents", "all_next_latents", "condition_image_latents", "trajectory_step_ids"],
    )
    materialized = materialize_diffusion_trajectory(deferred, fields)

    expected = {
        "all_latents": endpoints[:, :-1],
        "all_next_latents": endpoints[:, 1:],
        "condition_image_latents": storage.payload["condition_image_latents"],
    }
    for name, value in expected.items():
        torch.testing.assert_close(full[name], value, rtol=0, atol=0)
        torch.testing.assert_close(materialized[name], value[[1, 0, 1]], rtol=0, atol=0)
    assert "trajectory_step_ids" not in full
    torch.testing.assert_close(materialized["trajectory_step_ids"], storage.payload["trajectory_step_ids"][[1, 0, 1]])
    assert "trajectory_endpoints" not in full and "trajectory_endpoints" not in materialized
    assert "trajectory_endpoint_indices" not in full and "trajectory_endpoint_indices" not in materialized
