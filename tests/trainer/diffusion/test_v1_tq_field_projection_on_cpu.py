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

import logging
from types import MethodType, SimpleNamespace

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from transfer_queue import KVBatchMeta
from verl import DataProto

from verl_omni.pipelines.rollout_media import ARTIFACT_PREFIX, previews_from_batch
from verl_omni.trainer.diffusion.diffusion_trainer_utils import MEDIA_ARTIFACT_FIELD_PREFIX
from verl_omni.trainer.diffusion.v1 import tq_utils
from verl_omni.trainer.diffusion.v1 import trainer_base as trainer_base_module


def _stub_tq_stored_fields(monkeypatch, field_names):
    """Stub the metadata-only schema lookup used to discover artifact fields."""
    calls = []

    def kv_retrieve_meta(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(field_names=sorted(field_names))

    monkeypatch.setattr(tq_utils.tq, "get_client", lambda: SimpleNamespace(kv_retrieve_meta=kv_retrieve_meta))
    return calls


def test_tq_conversion_forwards_field_projection_and_unpacks_extra_fields(monkeypatch):
    captured = {}

    def get_fields(**kwargs):
        captured.update(kwargs)
        return {
            "sample_level_rewards": torch.ones(2, 3),
            "uid": ["first", "second"],
            "extra_fields": [
                {"reward_extra_info": {"ocr": 0.25}},
                {"reward_extra_info": {"ocr": 0.75}},
            ],
        }

    monkeypatch.setattr(tq_utils.tq, "kv_batch_get", get_fields)
    selected = ["sample_level_rewards", "uid", "extra_fields"]

    data = tq_utils.diffusion_tq_batch_to_dataproto(
        KVBatchMeta(
            keys=["first_0_0", "second_0_0"],
            tags=[{"gen_batch_seq": 0, "prompt_index": 0}, {"gen_batch_seq": 0, "prompt_index": 1}],
            partition_id="train",
        ),
        select_fields=selected,
    )

    assert captured == {
        "keys": ["first_0_0", "second_0_0"],
        "partition_id": "train",
        "select_fields": selected,
    }
    assert set(data.batch.keys()) == {"sample_level_rewards"}
    assert data.non_tensor_batch["uid"].tolist() == ["first", "second"]
    assert data.non_tensor_batch["reward_extra_info"].tolist() == [{"ocr": 0.25}, {"ocr": 0.75}]


def test_tq_conversion_promotes_magi2_training_fields(monkeypatch):
    fields = {
        "video_latents_clean": torch.randn(2, 3, 2, 4, 4),
        "audio_latents_clean": torch.randn(2, 5, 4),
        "train_timesteps": torch.tensor([900.0, 500.0]),
        "prompt_embeds": torch.randn(2, 6, 8),
        "prompt_embeds_mask": torch.ones(2, 6, dtype=torch.long),
        "ref_image_feat": torch.randn(2, 3, 8),
        "ref_image_feat_len": torch.tensor([3, 3]),
        "ref_image_special_token_embedding": torch.randn(2, 8),
    }
    extras = [
        {
            **{name: value[index] for name, value in fields.items()},
            "reward_extra_info": {"sample": index},
        }
        for index in range(2)
    ]

    monkeypatch.setattr(
        tq_utils.tq,
        "kv_batch_get",
        lambda **kwargs: {"extra_fields": extras},
    )

    data = tq_utils.diffusion_tq_batch_to_dataproto(
        SimpleNamespace(
            keys=["first_0_0", "second_0_0"],
            partition_id="train",
            tags=[{"gen_batch_seq": 0, "prompt_index": 0}, {"gen_batch_seq": 0, "prompt_index": 1}],
        ),
        select_fields=["extra_fields"],
    )

    for name, expected in fields.items():
        assert torch.equal(data.batch[name], expected)

    assert data.non_tensor_batch["reward_extra_info"].tolist() == [
        {"sample": 0},
        {"sample": 1},
    ]


def test_tq_conversion_rejects_incomplete_magi2_training_fields(monkeypatch):
    extras = [
        {
            "video_latents_clean": torch.randn(3, 2, 4, 4),
        },
        {},
    ]

    monkeypatch.setattr(
        tq_utils.tq,
        "kv_batch_get",
        lambda **kwargs: {"extra_fields": extras},
    )

    with pytest.raises(ValueError, match="video_latents_clean"):
        tq_utils.diffusion_tq_batch_to_dataproto(
            SimpleNamespace(
                keys=["first_0_0", "second_0_0"],
                partition_id="train",
                tags=[{"gen_batch_seq": 0, "prompt_index": 0}, {"gen_batch_seq": 0, "prompt_index": 1}],
            ),
            select_fields=["extra_fields"],
        )


def test_tq_conversion_rejects_partial_magi2_reference_fields(monkeypatch):
    required = {
        "video_latents_clean": torch.randn(3, 2, 4, 4),
        "audio_latents_clean": torch.randn(5, 4),
        "train_timesteps": torch.tensor([900.0, 500.0]),
        "prompt_embeds": torch.randn(6, 8),
        "prompt_embeds_mask": torch.ones(6, dtype=torch.long),
    }
    extras = [
        {
            **required,
            "ref_image_feat": torch.randn(3, 8),
        },
        dict(required),
    ]

    monkeypatch.setattr(
        tq_utils.tq,
        "kv_batch_get",
        lambda **kwargs: {"extra_fields": extras},
    )

    with pytest.raises(ValueError, match="reference-image fields"):
        tq_utils.diffusion_tq_batch_to_dataproto(
            SimpleNamespace(
                keys=["first_0_0", "second_0_0"],
                partition_id="train",
                tags=[{"gen_batch_seq": 0, "prompt_index": 0}, {"gen_batch_seq": 0, "prompt_index": 1}],
            ),
            select_fields=["extra_fields"],
        )


def test_tq_conversion_rejects_reference_fields_missing_from_first_row(monkeypatch):
    required = {
        "video_latents_clean": torch.randn(3, 2, 4, 4),
        "audio_latents_clean": torch.randn(5, 4),
        "train_timesteps": torch.tensor([900.0, 500.0]),
        "prompt_embeds": torch.randn(6, 8),
        "prompt_embeds_mask": torch.ones(6, dtype=torch.long),
    }
    reference = {
        "ref_image_feat": torch.randn(3, 8),
        "ref_image_feat_len": torch.tensor(3),
        "ref_image_special_token_embedding": torch.randn(8),
    }
    extras = [
        dict(required),
        {**required, **reference},
    ]

    monkeypatch.setattr(
        tq_utils.tq,
        "kv_batch_get",
        lambda **kwargs: {"extra_fields": extras},
    )

    with pytest.raises(ValueError, match="reference-image fields"):
        tq_utils.diffusion_tq_batch_to_dataproto(
            SimpleNamespace(
                keys=["first_0_0", "second_0_0"],
                partition_id="train",
                tags=[{"gen_batch_seq": 0, "prompt_index": 0}, {"gen_batch_seq": 0, "prompt_index": 1}],
            ),
            select_fields=["extra_fields"],
        )


def test_canonicalize_orders_rows_prompt_major_and_keeps_tag_alignment():
    meta = KVBatchMeta(
        partition_id="train",
        keys=[
            "aaa_2_0",
            "bbb_0_0",
            "aaa_0_0",
            "bbb_1_0",
            "aaa_1_0",
        ],
        tags=[
            {"gen_batch_seq": 7, "prompt_index": 0, "seq_len": 1},
            {"gen_batch_seq": 7, "prompt_index": 1, "seq_len": 2},
            {"gen_batch_seq": 7, "prompt_index": 0, "seq_len": 3},
            {"gen_batch_seq": 7, "prompt_index": 1, "seq_len": 5},
            {"gen_batch_seq": 7, "prompt_index": 0, "seq_len": 6},
        ],
        fields=["prompts", "responses"],
        extra_info={"source": "nightly"},
    )

    ordered = tq_utils.canonicalize_diffusion_tq_meta(meta)

    assert list(ordered.keys) == [
        "aaa_0_0",
        "aaa_1_0",
        "aaa_2_0",
        "bbb_0_0",
        "bbb_1_0",
    ]
    # Tags travel with their keys so later tag-indexed consumers stay aligned.
    assert [tag["seq_len"] for tag in ordered.tags] == [3, 6, 1, 2, 5]
    assert ordered.partition_id == "train"
    # fields/extra_info ride along on the reordered copy.
    assert ordered.fields == ["prompts", "responses"]
    assert ordered.extra_info == {"source": "nightly"}
    # The input meta is left untouched (callers may still hold it).
    assert meta.keys[0] == "aaa_2_0"


def test_canonicalize_breaks_prompt_index_ties_by_gen_batch_seq_not_uid():
    # Two generation batches selected into one sample: both number their first
    # prompt prompt_index=0, and uid order disagrees with dispatch order.
    # Sorting ties by uid (the pre-gen_batch_seq tie-break) would swap the
    # batches; dispatch order must win.
    meta = KVBatchMeta(
        partition_id="train",
        keys=[
            "aaa_0_0",
            "zzz_0_0",
            "mmm_0_0",
        ],
        tags=[
            {"gen_batch_seq": 1, "prompt_index": 0},
            {"gen_batch_seq": 0, "prompt_index": 0},
            {"gen_batch_seq": 1, "prompt_index": 1},
        ],
    )

    ordered = tq_utils.canonicalize_diffusion_tq_meta(meta)

    assert list(ordered.keys) == ["zzz_0_0", "aaa_0_0", "mmm_0_0"]


def test_tq_read_and_write_preserve_canonical_order_over_random_uid(monkeypatch):
    # Random uuid4 prompt UIDs can sort opposite to dataset prompt_index order.
    # Read, write-back, and worker-side key projection must all preserve
    # (gen_batch_seq, prompt_index, session, output) instead of re-sorting by uid.
    meta = KVBatchMeta(
        partition_id="train",
        keys=["aaa_1_0", "zzz_0_0", "aaa_0_0", "zzz_1_0"],
        tags=[
            {"gen_batch_seq": 0, "prompt_index": 1},
            {"gen_batch_seq": 0, "prompt_index": 0},
            {"gen_batch_seq": 0, "prompt_index": 1},
            {"gen_batch_seq": 0, "prompt_index": 0},
        ],
    )
    expected_keys = ["zzz_0_0", "zzz_1_0", "aaa_0_0", "aaa_1_0"]
    ordered = tq_utils.canonicalize_diffusion_tq_meta(meta)
    assert list(ordered.keys) == expected_keys

    get_calls = []
    put_calls = []

    def fake_get(**kwargs):
        get_calls.append(kwargs["keys"])
        n = len(kwargs["keys"])
        return {
            "prompts": torch.zeros(n, 2, dtype=torch.int64),
            "responses": torch.zeros(n, 2, dtype=torch.int64),
            "rm_scores": torch.zeros(n, 1, dtype=torch.float32),
            "all_timesteps": torch.zeros(n, 2, dtype=torch.int64),
            "uid": [k.split("_")[0] for k in kwargs["keys"]],
        }

    def fake_put(**kwargs):
        put_calls.append(kwargs["keys"])

    monkeypatch.setattr(tq_utils.tq, "kv_batch_get", fake_get)
    monkeypatch.setattr(tq_utils.tq, "kv_batch_put", fake_put)

    # Both canonicalized and uncanonicalized tagged metadata must resolve to the same canonical order.
    for candidate in (ordered, meta):
        get_calls.clear()
        put_calls.clear()
        data = tq_utils.diffusion_tq_batch_to_dataproto(candidate)
        assert get_calls == [expected_keys]
        assert data.non_tensor_batch["uid"].tolist() == ["zzz", "zzz", "aaa", "aaa"]

        data.batch["advantages"] = torch.arange(4, dtype=torch.float32)
        tq_utils.put_dataproto_fields_to_tq(candidate, data, ["advantages"])
        assert put_calls == [expected_keys]

    trainer = SimpleNamespace(
        tokenizer=SimpleNamespace(pad_token_id=0),
        worker_side_trajectory=True,
    )
    projected = trainer_base_module.PolicyGradientDiffusionTrainerV1._read_training_batch(trainer, ordered)
    assert projected.non_tensor_batch[trainer_base_module.DIFFUSION_TQ_KEYS].tolist() == expected_keys


@pytest.mark.parametrize(
    ("tags", "missing_key"),
    [
        ([{}, {}], "first_0_0"),
        ([{"gen_batch_seq": 0, "prompt_index": 0}, {"prompt_index": 1}], "second_0_0"),
        ([{"gen_batch_seq": 0, "prompt_index": 0}, {"gen_batch_seq": 0}], "second_0_0"),
    ],
)
def test_sort_diffusion_tq_meta_keys_raises_without_position_tags(tags, missing_key):
    meta = KVBatchMeta(partition_id="train", keys=["first_0_0", "second_0_0"], tags=tags)

    with pytest.raises(ValueError, match=missing_key):
        tq_utils.sort_diffusion_tq_meta_keys(meta)
    with pytest.raises(ValueError, match=missing_key):
        tq_utils.canonicalize_diffusion_tq_meta(meta)


def test_canonicalize_passthrough_for_singleton_batches():
    meta = SimpleNamespace(partition_id="val", keys=["only_0_0"], tags=[{"prompt_index": 0}])

    ordered = tq_utils.canonicalize_diffusion_tq_meta(meta)

    assert list(ordered.keys) == ["only_0_0"]


def test_fetch_one_gen_batch_stamps_monotonic_gen_batch_seq():
    trainer = SimpleNamespace(
        train_dataloader_it=iter(
            [
                {"raw_prompt": np.array(["p0", "p1"], dtype=object)},
                {"raw_prompt": np.array(["p2"], dtype=object)},
            ]
        ),
        _gen_batch_seq=0,
    )

    first = trainer_base_module.PolicyGradientDiffusionTrainerV1._fetch_one_gen_batch(trainer)
    second = trainer_base_module.PolicyGradientDiffusionTrainerV1._fetch_one_gen_batch(trainer)

    # index stays batch-local (v0 seed semantics); gen_batch_seq is unique per
    # generation batch so (gen_batch_seq, index) identifies every prompt.
    assert [int(v) for v in first["index"]] == [0, 1]
    assert [int(v) for v in first["gen_batch_seq"]] == [0, 0]
    assert [int(v) for v in second["index"]] == [0]
    assert [int(v) for v in second["gen_batch_seq"]] == [1]


@pytest.mark.parametrize("gen_batch_size", [1, 2])
def test_next_train_batch_rollout_seed_index_is_unique_within_a_step(gen_batch_size):
    cls = trainer_base_module.PolicyGradientDiffusionTrainerV1
    trainer = SimpleNamespace(
        config=OmegaConf.create({"data": {"train_batch_size": 2}, "actor_rollout_ref": {"rollout": {"seed": 7}}}),
        train_dataloader_it=iter(
            [{"raw_prompt": np.array([f"p{i}_{j}" for j in range(gen_batch_size)], dtype=object)} for i in range(5)]
        ),
        _gen_batch_seq=0,
        _effective_generation_batch_size=gen_batch_size,
        _rollout_seed_step=None,
        _rollout_seed_next_index=0,
        global_steps=3,
    )
    trainer._generation_batch_size = MethodType(cls._generation_batch_size, trainer)
    trainer._fetch_one_gen_batch = MethodType(cls._fetch_one_gen_batch, trainer)
    trainer._assign_rollout_seed = MethodType(cls._assign_rollout_seed, trainer)

    first = cls._next_train_batch(trainer)
    refill = cls._next_train_batch(trainer, gen_batch_size)
    trainer.global_steps = 4
    next_step = cls._next_train_batch(trainer)

    # ``index`` restarts per generation batch; the seed position must not repeat
    # within a step (multi-batch fetches and same-step refills) and restarts with
    # the next step's seed base. With one batch per step it equals ``index``.
    assert [int(v) for v in first["rollout_seed_index"]] == [0, 1]
    assert [int(v) for v in refill["rollout_seed_index"]] == list(range(2, 2 + gen_batch_size))
    assert [int(v) for v in next_step["rollout_seed_index"]] == [0, 1]
    if gen_batch_size == 2:
        assert [int(v) for v in first["index"]] == [0, 1]


def test_next_train_batch_without_rollout_seed_stays_unseeded():
    cls = trainer_base_module.PolicyGradientDiffusionTrainerV1
    trainer = SimpleNamespace(
        config=OmegaConf.create({"data": {"train_batch_size": 2}, "actor_rollout_ref": {"rollout": {"seed": None}}}),
        train_dataloader_it=iter([{"raw_prompt": np.array(["p0", "p1"], dtype=object)}]),
        _gen_batch_seq=0,
        _effective_generation_batch_size=2,
        global_steps=3,
    )
    trainer._generation_batch_size = MethodType(cls._generation_batch_size, trainer)
    trainer._fetch_one_gen_batch = MethodType(cls._fetch_one_gen_batch, trainer)
    trainer._assign_rollout_seed = MethodType(cls._assign_rollout_seed, trainer)

    batch = cls._next_train_batch(trainer)

    assert "rollout_seed" not in batch.keys()
    assert "rollout_seed_index" not in batch.keys()


@pytest.mark.parametrize("algorithm", ["policy_gradient", "direct_preference"])
def test_metric_projection_is_subset_of_persisted_and_rollout_fields(algorithm):
    rollout_fields = {"uid", "extra_fields"}
    available_fields = set(tq_utils.diffusion_persisted_tq_fields(algorithm)) | rollout_fields

    assert set(tq_utils.diffusion_metric_tq_fields(algorithm)).issubset(available_fields)


@pytest.mark.parametrize(
    ("columns", "error"),
    [
        ({}, "missing non_tensor_batch column 'reward/clap/errors'"),
        ({"reward/clap/errors": [None]}, "column 'reward/clap/errors': expected 2 rows, got 1"),
    ],
)
def test_put_reward_extra_info_names_invalid_column(columns, error):
    key = "reward/clap/errors"
    meta = KVBatchMeta(
        keys=["a_0_0", "b_0_0"],
        tags=[{"gen_batch_seq": 0, "prompt_index": 0}, {"gen_batch_seq": 0, "prompt_index": 1}],
        partition_id="train",
    )
    data = DataProto.from_dict(tensors={"rm_scores": torch.tensor([0.0, 1.0])}, meta_info={"reward_extra_keys": [key]})
    for name, values in columns.items():
        data.non_tensor_batch[name] = np.array(values, dtype=object)

    with pytest.raises(ValueError, match=error):
        tq_utils.put_dataproto_fields_to_tq(meta, data, ["reward_extra_info"])


def test_rollout_dump_fetches_only_dump_fields(monkeypatch):
    """The dump re-read must project fields instead of re-pulling latents/embeds.

    The stub honors the projection, so the colocated-reward case is exercised
    for real: TransferQueue carries the persisted ``sample_level_scores`` and
    no ``rm_scores``, and the dump must record those scores, not zeros.
    """
    tensors = {
        "prompts": torch.zeros(2, 4, dtype=torch.int64),
        "responses": torch.zeros(2, 3, 8, 8, dtype=torch.uint8),
        "sample_level_scores": torch.tensor([[3.0], [7.0]]),
    }
    non_tensors = {
        "reward_model": np.array([{"ground_truth": "gt"}, {"ground_truth": "gt"}], dtype=object),
    }
    captured = {}

    def get_data(batch_meta, pad_token_id, select_fields):
        captured.update(select_fields=select_fields, pad_token_id=pad_token_id)
        order = tq_utils.sort_diffusion_tq_meta_keys(batch_meta)
        # Mimic diffusion_tq_batch_to_dataproto: canonical row order + field selection.
        return DataProto.from_dict(
            tensors={name: value[order] for name, value in tensors.items() if name in select_fields},
            non_tensors={name: value[order] for name, value in non_tensors.items() if name in select_fields},
        )

    monkeypatch.setattr(trainer_base_module, "diffusion_tq_batch_to_dataproto", get_data)
    schema_calls = _stub_tq_stored_fields(
        monkeypatch, [*tensors, *non_tensors, "all_latents", "prompt_embeds", "old_log_probs"]
    )
    dumps = []
    trainer = SimpleNamespace(
        tokenizer=SimpleNamespace(pad_token_id=7, batch_decode=lambda ids, **kwargs: ["p", "p"]),
        config=SimpleNamespace(trainer={}),
        _dump_generations=lambda **kwargs: dumps.append(kwargs),
    )
    batch_meta = KVBatchMeta(
        keys=["prompt_1_0", "prompt_0_0"],
        tags=[
            {"gen_batch_seq": 0, "prompt_index": 0, "is_padding": False, "response_shape": (3, 8, 8)},
            {"gen_batch_seq": 0, "prompt_index": 0, "is_padding": False, "response_shape": (3, 8, 8)},
        ],
        partition_id="train",
    )

    trainer_base_module.PolicyGradientDiffusionTrainerV1._log_rollout_data(trainer, batch_meta, {}, "/tmp/dump")

    assert schema_calls == [{"keys": ["prompt_1_0", "prompt_0_0"], "partition_id": "train", "create": False}]
    assert set(captured["select_fields"]) == set(tq_utils.DIFFUSION_DUMP_TQ_FIELDS)
    assert "sample_level_scores" in captured["select_fields"]
    assert captured["pad_token_id"] == 7
    # Trainer-only compute payloads stay out of the dump read.
    assert "all_latents" not in captured["select_fields"]
    assert "prompt_embeds" not in captured["select_fields"]
    assert "old_log_probs" not in captured["select_fields"]
    assert len(dumps) == 1
    # Rows are sorted canonically (prompt_0_0 first); the persisted
    # sample_level_scores are dumped, not the [0.0, 0.0] no-scores fallback.
    assert dumps[0]["scores"] == [7.0, 3.0]
    assert dumps[0]["reward_extra_infos_dict"]["uid"] == ["prompt_0_0", "prompt_1_0"]


@pytest.mark.parametrize("policy_gradient", [True, False])
def test_metrics_fetches_only_metric_fields_and_preserves_outputs(monkeypatch, caplog, policy_gradient):
    tensors = {
        "sample_level_rewards": torch.tensor([[1.0, 1.0], [3.0, 3.0]]),
        "sample_level_scores": torch.tensor([[1.0], [3.0]]),
    }
    if policy_gradient:
        tensors.update(
            {
                "advantages": torch.tensor([[1.0, -1.0], [2.0, -2.0]]),
                "returns": torch.tensor([[0.5, -0.5], [1.5, -1.5]]),
            }
        )
    reward_extra_info = np.empty(2, dtype=object)
    reward_extra_info[:] = [{"ocr": 0.25}, {"ocr": 0.75}]
    data = DataProto.from_dict(
        tensors=tensors,
        non_tensors={
            "uid": np.array(["prompt", "prompt"], dtype=object),
            "reward_extra_info": reward_extra_info,
        },
    )
    captured = {}

    def get_data(batch_meta, pad_token_id, select_fields):
        captured.update(batch_meta=batch_meta, pad_token_id=pad_token_id, select_fields=select_fields)
        return data

    monkeypatch.setattr(trainer_base_module, "diffusion_tq_batch_to_dataproto", get_data)
    trainer = SimpleNamespace(
        tokenizer=SimpleNamespace(pad_token_id=7),
        _get_n_gpus_for_throughput=lambda: 2,
        _is_direct_preference=not policy_gradient,
        _nonfinite_grad_streak=0,
    )
    batch_meta = SimpleNamespace(
        keys=["prompt_0_0", "prompt_1_0"],
        tags=[
            {
                "response_shape": (np.int64(3), np.int64(256), np.int64(384)),
                "is_padding": False,
                "min_global_steps": 1,
                "max_global_steps": 1,
            },
            {"response_shape": (3, 384, 256), "is_padding": False, "min_global_steps": 1, "max_global_steps": 1},
        ],
        partition_id="train",
    )
    metrics = {"actor/grad_norm": 2.0}

    with caplog.at_level(logging.INFO, logger=trainer_base_module.logger.name):
        trainer_base_module.PolicyGradientDiffusionTrainerV1._compute_metrics(
            trainer,
            batch_meta,
            metrics,
            {"step": 2.0, "gen": 1.0},
            global_steps=2,
            epoch=0,
        )

    selected = set(captured["select_fields"])
    expected_fields = {
        "sample_level_rewards",
        "sample_level_scores",
        "uid",
        "extra_fields",
        "reward_extra_info",
    }
    if policy_gradient:
        expected_fields.update({"advantages", "returns"})
    assert selected == expected_fields
    assert captured["pad_token_id"] == 7
    assert metrics["critic/rewards/mean"] == pytest.approx(2.0)
    assert metrics["critic/rewards/group_size"] == pytest.approx(2.0)
    assert metrics["critic/ocr/mean"] == pytest.approx(0.5)
    assert metrics["perf/total_num_images"] == 2
    assert metrics["perf/throughput"] == pytest.approx(0.5)
    assert metrics["training/tq_response_shape_unavailable"] == 0.0
    assert "variance_proxy/proxy2_total_power" not in metrics
    assert "2 trajectories, 2 real images, responses shape=(2, 3, 384, 384)" in caplog.text


@pytest.mark.parametrize(
    "response_shapes",
    [
        pytest.param([None], id="missing"),
        pytest.param(["3x256x256"], id="scalar"),
        pytest.param([(3, True, 256)], id="bool-dimension"),
        pytest.param([(3, -1, 256)], id="negative-dimension"),
        pytest.param([(3, 0, 256)], id="zero-dimension"),
        pytest.param([(3, 256, 256), (3, 256)], id="mixed-rank"),
    ],
)
def test_metrics_keeps_training_when_response_shape_telemetry_is_unavailable(monkeypatch, caplog, response_shapes):
    batch_size = len(response_shapes)
    data = DataProto.from_dict(
        tensors={
            "sample_level_rewards": torch.ones(batch_size, 1),
            "sample_level_scores": torch.ones(batch_size, 1),
        }
    )
    captured = {}

    def get_data(batch_meta, pad_token_id, select_fields):
        captured["select_fields"] = select_fields
        return data

    monkeypatch.setattr(trainer_base_module, "diffusion_tq_batch_to_dataproto", get_data)
    trainer = SimpleNamespace(
        tokenizer=SimpleNamespace(pad_token_id=0),
        _get_n_gpus_for_throughput=lambda: 1,
        _is_direct_preference=True,
        _nonfinite_grad_streak=0,
    )
    tags = []
    for response_shape in response_shapes:
        tag = {"is_padding": False, "min_global_steps": 0, "max_global_steps": 0}
        if response_shape is not None:
            tag["response_shape"] = response_shape
        tags.append(tag)
    batch_meta = SimpleNamespace(
        keys=[f"sample_{index}_0" for index in range(batch_size)],
        tags=tags,
        partition_id="train",
    )
    metrics = {}

    with caplog.at_level(logging.INFO, logger=trainer_base_module.logger.name):
        trainer_base_module.PolicyGradientDiffusionTrainerV1._compute_metrics(
            trainer,
            batch_meta,
            metrics,
            {"step": 1.0},
            global_steps=1,
            epoch=0,
        )

    assert metrics["training/tq_response_shape_unavailable"] == 1.0
    assert metrics["perf/total_num_images"] == batch_size
    assert "responses" not in captured["select_fields"]
    assert "response_shape telemetry is unavailable" in caplog.text
    assert f"{batch_size} trajectories, unknown real images, responses shape=None" in caplog.text


def test_metrics_ignores_padding_without_response_shape(monkeypatch, caplog):
    data = DataProto.from_dict(
        tensors={
            "sample_level_rewards": torch.ones(2, 1),
            "sample_level_scores": torch.ones(2, 1),
        }
    )

    monkeypatch.setattr(trainer_base_module, "diffusion_tq_batch_to_dataproto", lambda *args, **kwargs: data)
    trainer = SimpleNamespace(
        tokenizer=SimpleNamespace(pad_token_id=0),
        _get_n_gpus_for_throughput=lambda: 1,
        _is_direct_preference=True,
        _nonfinite_grad_streak=0,
    )
    batch_meta = SimpleNamespace(
        keys=["sample_0_0", "padding_0_0"],
        tags=[
            {
                "response_shape": (3, 256, 256),
                "is_padding": False,
                "min_global_steps": 0,
                "max_global_steps": 0,
            },
            {"is_padding": True, "min_global_steps": 0, "max_global_steps": 0},
        ],
        partition_id="train",
    )
    metrics = {}

    with caplog.at_level(logging.INFO, logger=trainer_base_module.logger.name):
        trainer_base_module.PolicyGradientDiffusionTrainerV1._compute_metrics(
            trainer,
            batch_meta,
            metrics,
            {"step": 1.0},
            global_steps=1,
            epoch=0,
        )

    assert metrics["training/tq_response_shape_unavailable"] == 0.0
    assert "response_shape telemetry is unavailable" not in caplog.text
    assert "2 trajectories, 1 real images, responses shape=(1, 3, 256, 256)" in caplog.text


@pytest.mark.parametrize("preview_name", ["video_preview", "custom_preview"])
def test_rollout_dump_projection_restores_media_artifacts(monkeypatch, preview_name):
    """Declared media artifacts must survive the dump's field projection.

    Regression test: the projection restored the extra_fields declarations
    but dropped the media_artifact__* tensors, so previews_from_batch raised
    "declared artifacts missing" and failed the training step's rollout dump
    (MiniMax-H3 T2VA e2e). Artifact names are adapter-defined, so a custom
    name must be carried as well as the in-tree ones.
    """
    specs = {
        preview_name: {
            "modality": "video",
            "representation": "decoded",
            "layout": "THWC",
            "sample_rate": None,
            "fps": 24.0,
        },
        "audio": {
            "modality": "audio",
            "representation": "decoded",
            "layout": "CT",
            "sample_rate": 32000,
            "fps": None,
        },
        "video_latent": {
            "modality": "video",
            "representation": "latent",
            "layout": "CTHW",
            "sample_rate": None,
            "fps": None,
        },
        "audio_latent": {
            "modality": "audio",
            "representation": "latent",
            "layout": "CLT",
            "sample_rate": None,
            "fps": None,
        },
    }
    envelope = {
        "media_artifact_specs": specs,
        "primary_artifact": "video_latent",
        "preview_artifact": preview_name,
        "media_artifact_context": "pipeline=MiniMaxH3Pipeline/flow_grpo, request_id=test",
        "min_global_steps": 1,
        "max_global_steps": 1,
    }
    stored = {
        "prompts": torch.zeros(2, 4, dtype=torch.int64),
        "responses": torch.zeros(2, 3, 8, 8, dtype=torch.uint8),
        "uid": ["first", "second"],
        "extra_fields": [dict(envelope), dict(envelope)],
        "all_latents": torch.zeros(2, 3, 2, 4, 8, 8, dtype=torch.float32),
        f"media_artifact__{preview_name}": torch.zeros(2, 4, 8, 8, 3, dtype=torch.uint8),
        "media_artifact__audio": torch.zeros(2, 1, 16000, dtype=torch.float32),
        "media_artifact__video_latent": torch.zeros(2, 2, 4, 8, 8, dtype=torch.float32),
        "media_artifact__audio_latent": torch.zeros(2, 1, 400, 24, dtype=torch.float32),
    }

    def get_fields(select_fields=None, **kwargs):
        # Mimic kv_batch_get's field selection: keep only requested fields,
        # silently skipping absent ones (TransferQueue's documented contract).
        if select_fields is None:
            return stored
        return {name: value for name, value in stored.items() if name in select_fields}

    monkeypatch.setattr(tq_utils.tq, "kv_batch_get", get_fields)
    _stub_tq_stored_fields(monkeypatch, stored)
    batch_meta = KVBatchMeta(
        keys=["first_0_0", "second_0_0"],
        tags=[{"gen_batch_seq": 0, "prompt_index": 0}, {"gen_batch_seq": 0, "prompt_index": 1}],
        partition_id="train",
    )

    select_fields = tq_utils.diffusion_dump_tq_fields(batch_meta)
    assert f"media_artifact__{preview_name}" in select_fields
    assert "all_latents" not in select_fields

    data = tq_utils.diffusion_tq_batch_to_dataproto(batch_meta, select_fields=select_fields)

    previews = previews_from_batch(data)
    assert previews is not None
    assert len(previews) == 2
    for preview in previews:
        assert preview.spec.modality == "video"
        assert preview.spec.representation == "decoded"
        # THWC is normalized to the canonical TCHW preview layout.
        assert preview.spec.layout == "TCHW"
        assert preview.data.shape == (4, 3, 8, 8)


def test_dump_artifact_prefix_matches_rollout_media():
    assert MEDIA_ARTIFACT_FIELD_PREFIX == ARTIFACT_PREFIX
    assert tq_utils.MEDIA_ARTIFACT_FIELD_PREFIX is MEDIA_ARTIFACT_FIELD_PREFIX
