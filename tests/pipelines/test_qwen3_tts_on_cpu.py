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
"""Dependency-light Qwen3-TTS actor and rollout contract tests."""

import importlib.util
import sys
from itertools import accumulate
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from tensordict import TensorDict


def _load(name: str, relative_path: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[2] / relative_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _jagged(rows: list[list[int]]) -> torch.Tensor:
    """Pack per-sample token rows the way verl's collator does."""
    lengths = [len(row) for row in rows]
    return torch.nested.nested_tensor_from_jagged(
        values=torch.tensor([token for row in rows for token in row], dtype=torch.long),
        offsets=torch.tensor([0, *accumulate(lengths)]),
    )


forward = _load("qwen3_tts_forward_test", "verl_omni/pipelines/qwen3_tts/talker_forward.py")
rollout = _load("qwen3_tts_rollout_test", "verl_omni/pipelines/qwen3_tts/rollout_utils.py")

TOKENS = forward.TalkerTokens(900, 901, 902, 4196, 4197, 4198, 4203, 4204, 4205)
VOCAB = 4300


def _fake_model():
    class CodePredictor:
        @staticmethod
        def get_input_embeddings():
            return [torch.nn.Embedding(2048, 4)]

    return SimpleNamespace(
        talker=SimpleNamespace(code_predictor=CodePredictor()),
        config=SimpleNamespace(
            tts_pad_token_id=TOKENS.tts_pad,
            tts_bos_token_id=TOKENS.tts_bos,
            tts_eos_token_id=TOKENS.tts_eos,
            talker_config=SimpleNamespace(
                codec_pad_id=TOKENS.codec_pad,
                codec_bos_id=TOKENS.codec_bos,
                codec_eos_token_id=TOKENS.codec_eos,
                codec_nothink_id=TOKENS.codec_nothink,
                codec_think_bos_id=TOKENS.codec_think_bos,
                codec_think_eos_id=TOKENS.codec_think_eos,
            ),
        ),
    )


def _teacher_forcing_inputs(responses: list[list[int]], texts: list[list[int]]):
    codes = [torch.zeros(len(response), 16, dtype=torch.long) for response in responses]
    for code, response in zip(codes, responses, strict=True):
        code[:, 0] = torch.tensor(response)
    return [torch.tensor(text) for text in texts], codes


def test_talker_batch_matches_auto_language_teacher_forcing_layout():
    text_ids = torch.tensor([1, 2, 3, 4, 5, 6])
    codes = torch.arange(3 * 16, dtype=torch.long).reshape(3, 16) % 128
    codes[:, 0] = torch.tensor([10, 11, 12])

    batch = forward.build_talker_batch([text_ids], [codes], TOKENS, sub_codebook_vocab=2048)

    speaker_slot = 6
    codec_start = 8 + text_ids.numel() - 1
    assert batch.input_ids[0, 3:speaker_slot, 1].tolist() == [4203, 4204, 4205]
    assert not batch.codec_embedding_mask[0, speaker_slot]
    assert batch.input_ids[0, speaker_slot + 1, 1] == TOKENS.codec_pad
    torch.testing.assert_close(batch.codec_ids[0, codec_start : codec_start + 3], codes)
    assert batch.logit_start == [codec_start - 1]
    assert batch.codec_lens == [3]


def test_codec0_mask_matches_rollout_vocabulary():
    masked = forward.mask_codec0_logits(torch.zeros((1, 2, 4300)), 2048, TOKENS.codec_eos)

    assert (masked[..., 0] < -1e3).all()
    assert torch.isfinite(masked[..., 1:2048]).all()
    assert (masked[..., 2048 : TOKENS.codec_eos] < -1e3).all()
    assert torch.isfinite(masked[..., TOKENS.codec_eos]).all()
    assert (masked[..., TOKENS.codec_eos + 1 :] < -1e3).all()


def test_only_validated_auto_language_layout_is_accepted():
    assert forward.require_auto_language("auto") == "Auto"
    with pytest.raises(ValueError, match="supports only tts_language=Auto"):
        forward.require_auto_language("Chinese")
    with pytest.raises(ValueError, match="supports only tts_language=Auto"):
        forward.require_auto_language(None)


def test_actor_logits_align_to_effective_codec0_response(monkeypatch):
    responses = [[10, 11, 12], [20, 21]]
    texts, codes = _teacher_forcing_inputs(responses, [[1, 2, 3, 4, 5, 6], [3, 4, 5, 6, 7, 8]])
    # Row k of the fake talker is a unique fingerprint, so the aligned rows pin the packed row indexing.
    monkeypatch.setattr(
        forward,
        "codec0_logits",
        lambda _talker, batch, _speaker: torch.arange(1, VOCAB + 1, dtype=torch.float32).reshape(1, 1, -1)
        + 10_000 * torch.arange(sum(batch.seq_lens) - len(batch.seq_lens)).reshape(1, -1, 1),
    )
    # Each sample is one prompt token followed by its codec-0 response; the last row is static padding.
    input_ids = torch.tensor([[0, 10, 11, 12, 0, 20, 21, 0]])

    logits = forward.tts_actor_logits(
        _fake_model(),
        input_ids,
        texts,
        codes,
        torch.tensor([0, 4, 7]),
        torch.tensor([1, 1]),
        torch.tensor([3, 2]),
        torch.zeros((2, 4)),
    )

    assert logits.shape == (1, 8, VOCAB)
    assert torch.nonzero(logits.abs().sum(dim=-1)[0], as_tuple=False).reshape(-1).tolist() == [0, 1, 2, 4, 5]
    # logit_start is 12 for both six-token texts; the second sample's decoder rows start at 8 + 6 + 3 - 1 = 16.
    assert logits[0, 0, 0] == -1e4
    assert logits[0, 0, 1] == 2 + 12 * 10_000
    assert logits[0, 0, 2047] == 2048 + 12 * 10_000
    assert logits[0, 0, 2048] == -1e4
    assert logits[0, 2, TOKENS.codec_eos] == TOKENS.codec_eos + 1 + 14 * 10_000
    assert logits[0, 5, 1] == 2 + 29 * 10_000


def test_actor_logits_reject_misaligned_codec_trajectory():
    texts, codes = _teacher_forcing_inputs([[10, 11, 12]], [[1, 2, 3, 4, 5, 6]])
    input_ids = torch.tensor([[0, 10, 99, 12]])

    with pytest.raises(RuntimeError, match="not aligned with actor labels: sample=0, frame=1"):
        forward.tts_actor_logits(
            _fake_model(),
            input_ids,
            texts,
            codes,
            torch.tensor([0, 4]),
            torch.tensor([1]),
            torch.tensor([3]),
            torch.zeros((1, 4)),
        )


def test_codec0_logits_pack_samples_with_restarting_positions_and_no_mask():
    class RecordingTalker:
        def __init__(self):
            self.model = SimpleNamespace(
                text_embedding=torch.nn.Embedding(1000, 8), codec_embedding=torch.nn.Embedding(VOCAB, 8)
            )
            self.text_projection = torch.nn.Identity()
            self.code_predictor = SimpleNamespace(
                get_input_embeddings=lambda: [torch.nn.Embedding(32, 8) for _ in range(forward.NUM_CODEBOOKS - 1)]
            )
            self.calls = []

        def __call__(self, **kwargs):
            self.calls.append(kwargs)
            return SimpleNamespace(logits=torch.zeros(kwargs["inputs_embeds"].shape[:2] + (64,)))

    talker = RecordingTalker()
    texts, codes = _teacher_forcing_inputs([[10, 11, 12], [20, 21]], [[1, 2, 3, 4, 5, 6], [3, 4, 5, 6, 7, 8]])
    batch = forward.build_talker_batch(texts, codes, TOKENS, sub_codebook_vocab=2048)

    logits = forward.codec0_logits(talker, batch, torch.zeros((2, 8)))

    assert batch.seq_lens == [17, 16]
    assert logits.shape == (1, 31, 64)
    (call,) = talker.calls
    assert call["attention_mask"] is None
    assert call["use_cache"] is False
    assert call["inputs_embeds"].shape == (1, 31, 8)
    assert call["position_ids"].shape == (1, 31)
    assert call["position_ids"][0].tolist() == [*range(16), *range(15)]


@pytest.mark.parametrize(("num_devices", "expected_micro_batches"), [(2, 1), (8, 2)])
def test_smoke_sizes_pack_at_least_two_samples_per_micro_batch(num_devices, expected_micro_batches):
    pytest.importorskip("verl")
    from verl.utils.tensor import tensordict_utils as tu
    from verl.workers.engine.utils import prepare_micro_batches

    # The smoke wrappers' arithmetic: 4 prompts x rollout.n=2 per step, one mini-batch per step per DP rank
    # (fsdp_size = num_devices, so dp_size = 1), 2048 tokens per micro-batch, 1 prompt + 360 response tokens.
    mini_batch_size = -(-4 // num_devices) * num_devices
    trajectories_per_step = mini_batch_size * 2
    sample = [0] * (1 + 360)

    for _ in range(trajectories_per_step // mini_batch_size):
        mini_batch = TensorDict({"input_ids": _jagged([sample] * mini_batch_size)}, batch_size=[mini_batch_size])
        tu.assign_non_tensor(mini_batch, max_token_len_per_gpu=2048)
        micro_batches, _ = prepare_micro_batches(mini_batch)
        assert len(micro_batches) == expected_micro_batches
        assert all(len(micro_batch) >= 2 for micro_batch in micro_batches)


@pytest.mark.parametrize("response_length", [2, 14, 15, 16, 17, 32])
def test_codec_alignment_recovers_exact_prefix_without_final_residual_row(response_length):
    token_ids = list(range(100, 100 + response_length - 1)) + [2150]
    generated = torch.arange((response_length - 1) * 16, dtype=torch.long).reshape(response_length - 1, 16) + 1
    generated[:, 0] = torch.tensor(token_ids[:-1])
    raw = torch.cat((torch.zeros(12, 16, dtype=torch.long), generated))

    aligned = rollout.align_audio_codes(raw, token_ids)

    assert aligned[:, 0].tolist() == token_ids
    torch.testing.assert_close(aligned[:-1, 1:], generated[:, 1:])
    assert not aligned[-1, 1:].any()


def test_codec_alignment_preserves_final_row_and_rejects_heuristic_match():
    token_ids = [101, 102, 103, 2150]
    generated = torch.arange(4 * 16, dtype=torch.long).reshape(4, 16) + 1
    generated[:, 0] = torch.tensor(token_ids)
    aligned = rollout.align_audio_codes(torch.cat((torch.zeros(12, 16, dtype=torch.long), generated)), token_ids)
    torch.testing.assert_close(aligned, generated)

    malformed = torch.zeros(15, 16, dtype=torch.long)
    malformed[12:, 0] = torch.tensor([101, 999, 103])
    with pytest.raises(RuntimeError, match="Could not exactly align"):
        rollout.align_audio_codes(malformed, token_ids)


def test_codec_alignment_rejects_ambiguous_exact_matches():
    raw = torch.zeros(2, 16, dtype=torch.long)
    raw[:, 0] = 101

    with pytest.raises(RuntimeError, match="Ambiguous Qwen3-TTS codec alignment"):
        rollout.align_audio_codes(raw, [101, 2150])


def test_talker_batch_and_logit_mask_reject_contract_mismatches():
    with pytest.raises(ValueError, match="matching non-empty"):
        forward.build_talker_batch([], [], TOKENS, sub_codebook_vocab=2048)
    with pytest.raises(ValueError, match="codebook_vocab"):
        forward.mask_codec0_logits(torch.zeros((1, 2, 100)), 101, TOKENS.codec_eos)
