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
"""CPU behavior tests for the MiniCPM-o talker training pipeline.

The teacher-forced math and the adapter/rollout contracts import the full
verl_omni stack (the forward lives in talker_training_adapter since the
merge) and are skipped when it is not installed.
"""

from __future__ import annotations

import importlib.util
import unittest
from itertools import accumulate
from pathlib import Path
from types import SimpleNamespace

import torch

REPO = Path(__file__).parent.parent.parent
REPLAY_KEY = "minicpm_talker_replay"


_STACK_MISSING = importlib.util.find_spec("verl") is None or importlib.util.find_spec("vllm_omni") is None


def _load_stack_module(name: str):
    """Import a verl_omni module, skipping the test when the stack is absent."""
    if _STACK_MISSING:
        raise unittest.SkipTest("requires the verl_omni dependency stack")
    return importlib.import_module(name)


class _StubTTS(torch.nn.Module):
    """A minimal ``model.tts`` with the modules the forward math touches.

    ``backbone`` replaces the identity decoder; tests pass a real
    ``LlamaModel`` or a call recorder.
    """

    def __init__(
        self,
        hidden_size: int = 32,
        llm_hidden: int = 16,
        num_audio_tokens: int = 100,
        normalize_projected_hidden: bool = True,
        backbone=None,
    ):
        super().__init__()
        torch.manual_seed(0)
        self.emb_text = torch.nn.Embedding(50, hidden_size)
        self.projector_semantic = torch.nn.Linear(llm_hidden, hidden_size)
        self.emb_code = [torch.nn.Embedding(num_audio_tokens, hidden_size)]
        self.head_code = [torch.nn.Linear(hidden_size, num_audio_tokens)]
        self.config = SimpleNamespace(normalize_projected_hidden=normalize_projected_hidden)
        self.model = self if backbone is None else backbone

    def forward(self, **kwargs):
        return SimpleNamespace(last_hidden_state=kwargs["inputs_embeds"])


def _stub_model(normalize_projected_hidden: bool = True, backbone=None):
    tts = _StubTTS(normalize_projected_hidden=normalize_projected_hidden, backbone=backbone)
    return SimpleNamespace(
        tts=tts,
        config=SimpleNamespace(
            tts_config=SimpleNamespace(
                text_eos_token_id=11,
                audio_bos_token_id=12,
                num_vq=1,
                num_audio_tokens=100,
                hidden_size=32,
                normalize_projected_hidden=normalize_projected_hidden,
            )
        ),
    )


def _two_layer_llama() -> torch.nn.Module:
    """The talker backbone of the remote code: a stock ``LlamaModel`` on the eager path."""
    from transformers import LlamaConfig, LlamaModel

    return LlamaModel(
        LlamaConfig(
            vocab_size=50,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=64,
            attn_implementation="eager",
        )
    )


class _RecordingBackbone:
    def __init__(self):
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(last_hidden_state=kwargs["inputs_embeds"])


class _ForwardCase(unittest.TestCase):
    """Base for the teacher-forced math tests: loads the merged adapter."""

    forward = None

    @classmethod
    def setUpClass(cls):
        cls.forward = _load_stack_module("verl_omni.pipelines.minicpm.talker_training_adapter")

    @property
    def mod(self):
        return self.__class__.forward


class TestTalkerTokens(_ForwardCase):
    """TalkerTokens.from_config extracts the scalar constants."""

    def test_from_config(self):
        tokens = self.mod.TalkerTokens.from_config(_stub_model().config)
        self.assertEqual(tokens.text_eos_token_id, 11)
        self.assertEqual(tokens.audio_bos_token_id, 12)
        self.assertEqual(tokens.num_vq, 1)
        self.assertEqual(tokens.num_audio_tokens, 100)
        self.assertTrue(tokens.normalize_projected_hidden)


class TestConditioning(_ForwardCase):
    """The hidden_text_merge conditioning follows the official math."""

    def test_sum_without_normalization(self):
        model = _stub_model(normalize_projected_hidden=False)
        text = torch.randint(0, 50, (1, 4))
        hidden = torch.randn(1, 4, 16)
        got = self.mod.build_conditioning(model, text, hidden)
        expected = model.tts.emb_text(text) + model.tts.projector_semantic(hidden)
        self.assertTrue(torch.allclose(got, expected))

    def test_normalized_when_configured(self):
        model = _stub_model(normalize_projected_hidden=True)
        text = torch.randint(0, 50, (1, 4))
        hidden = torch.randn(1, 4, 16)
        got = self.mod.build_conditioning(model, text, hidden)
        projected = torch.nn.functional.normalize(model.tts.projector_semantic(hidden), p=2, dim=-1)
        self.assertTrue(torch.allclose(got, model.tts.emb_text(text) + projected))


class TestBuildTalkerBatch(_ForwardCase):
    """Each sample's teacher-forced prefix is [conditioning, text_eos, audio_bos, codec[:-1]], packed."""

    def _build(self, codec_len: int = 5, span: int = 4):
        model = _stub_model()
        tokens = self.mod.TalkerTokens.from_config(model.config)
        text = torch.randint(0, 50, (span,))
        hidden = torch.randn(span, 16)
        codes = torch.randint(0, 100, (codec_len,))
        batch = self.mod.build_talker_batch(model, [text], [hidden], [codes], tokens)
        return model, tokens, text, hidden, codes, batch

    def test_prefix_length(self):
        model, tokens, text, hidden, codes, batch = self._build(codec_len=5, span=4)
        self.assertEqual(batch.input_embeds.shape, (1, 4 + 2 + 4, model.tts.emb_text.embedding_dim))
        self.assertEqual(batch.position_ids.tolist(), [list(range(10))])
        # audio_bos, row cond_len + 1, predicts codec_0.
        self.assertEqual(batch.logit_starts, [5])

    def test_prefix_content(self):
        model, tokens, text, hidden, codes, batch = self._build(codec_len=5, span=4)
        conditioning = self.mod.build_conditioning(model, text.unsqueeze(0), hidden.unsqueeze(0))[0]
        text_eos = model.tts.emb_text(torch.tensor([tokens.text_eos_token_id]))
        audio_bos = model.tts.emb_text(torch.tensor([tokens.audio_bos_token_id]))
        codec_embeds = model.tts.emb_code[0](codes)
        expected = torch.cat([conditioning, text_eos, audio_bos, codec_embeds[:-1]], dim=0)
        self.assertTrue(torch.equal(batch.input_embeds[0], expected))

    def test_mismatched_batches_rejected(self):
        model = _stub_model()
        tokens = self.mod.TalkerTokens.from_config(model.config)
        with self.assertRaises(ValueError):
            self.mod.build_talker_batch(model, [torch.ones(3)], [], [torch.ones(2)], tokens)

    def test_multi_codebook_rejected(self):
        model = _stub_model()
        model.config.tts_config.num_vq = 2
        tokens = self.mod.TalkerTokens.from_config(model.config)
        with self.assertRaises(NotImplementedError):
            self.mod.build_talker_batch(model, [torch.ones(3)], [torch.randn(3, 16)], [torch.ones(2)], tokens)

    def test_out_of_vocab_codec_rejected(self):
        model = _stub_model()
        tokens = self.mod.TalkerTokens.from_config(model.config)
        with self.assertRaises(ValueError):
            self.mod.build_talker_batch(model, [torch.ones(3)], [torch.randn(3, 16)], [torch.tensor([999])], tokens)

    def test_empty_codec_rejected(self):
        model = _stub_model()
        tokens = self.mod.TalkerTokens.from_config(model.config)
        with self.assertRaises(ValueError):
            self.mod.build_talker_batch(
                model, [torch.ones(3)], [torch.randn(3, 16)], [torch.tensor([], dtype=torch.long)], tokens
            )

    def test_rows_packed_with_restarting_positions(self):
        model = _stub_model()
        tokens = self.mod.TalkerTokens.from_config(model.config)
        texts = [torch.randint(0, 50, (4,)), torch.randint(0, 50, (2,))]
        hiddens = [torch.randn(4, 16), torch.randn(2, 16)]
        codes = [torch.randint(0, 100, (5,)), torch.randint(0, 100, (3,))]
        batch = self.mod.build_talker_batch(model, texts, hiddens, codes, tokens)
        # Row lengths are span + text_eos + audio_bos + codec_len - 1.
        self.assertEqual(batch.input_embeds.shape, (1, 10 + 6, model.tts.emb_text.embedding_dim))
        self.assertEqual(batch.position_ids.tolist(), [[*range(10), *range(6)]])
        self.assertEqual(batch.logit_starts, [5, 10 + 3])
        single = [
            self.mod.build_talker_batch(model, [text], [hidden], [code], tokens).input_embeds[0]
            for text, hidden, code in zip(texts, hiddens, codes, strict=True)
        ]
        self.assertTrue(torch.equal(batch.input_embeds[0, :10], single[0]))
        self.assertTrue(torch.equal(batch.input_embeds[0, 10:], single[1]))


class TestTalkerLogits(_ForwardCase):
    """talker_logits routes the backbone output through head_code[0]."""

    def test_shape_and_source(self):
        model = _stub_model()
        tokens = self.mod.TalkerTokens.from_config(model.config)
        batch = self.mod.build_talker_batch(
            model,
            [torch.randint(0, 50, (4,))],
            [torch.randn(4, 16)],
            [torch.randint(0, 100, (5,))],
            tokens,
        )
        logits = self.mod.talker_logits(model, batch)
        self.assertEqual(logits.shape, (1, batch.input_embeds.shape[1], tokens.num_audio_tokens))
        # The stub backbone returns inputs_embeds, so head_code[0] applied to
        # the first row must match.
        self.assertTrue(torch.allclose(logits[0, 0], model.tts.head_code[0](batch.input_embeds[0, 0]), atol=1e-5))

    def test_decoder_sees_no_mask_and_restarting_positions(self):
        backbone = _RecordingBackbone()
        model = _stub_model(backbone=backbone)
        tokens = self.mod.TalkerTokens.from_config(model.config)
        texts = [torch.randint(0, 50, (4,)), torch.randint(0, 50, (2,))]
        hiddens = [torch.randn(4, 16), torch.randn(2, 16)]
        codes = [torch.randint(0, 100, (5,)), torch.randint(0, 100, (3,))]
        batch = self.mod.build_talker_batch(model, texts, hiddens, codes, tokens)

        self.mod.talker_logits(model, batch)

        (call,) = backbone.calls
        self.assertIsNone(call["attention_mask"])
        self.assertFalse(call["use_cache"])
        self.assertEqual(call["inputs_embeds"].shape, (1, 16, 32))
        self.assertEqual(call["position_ids"].tolist(), [[*range(10), *range(6)]])


def _packed_policy_ids(samples) -> torch.Tensor:
    """``(1, N)`` policy tokens: per sample one dummy prompt token then its codec frames; one static pad row last."""
    return torch.tensor([[token for _, _, codes in samples for token in (0, *codes.tolist())] + [0]])


def _packed_actor_call(mod, model, samples):
    """Actor logits for ``(text, hidden, codes)`` samples packed by ``_packed_policy_ids``."""
    lengths = [1 + codes.numel() for _, _, codes in samples]
    return mod.minicpm_talker_actor_logits(
        model,
        _packed_policy_ids(samples),
        [text for text, _, _ in samples],
        [hidden for _, hidden, _ in samples],
        [codes for _, _, codes in samples],
        torch.tensor(list(accumulate(lengths, initial=0))),
        torch.ones(len(samples), dtype=torch.long),
        torch.tensor([codes.numel() for _, _, codes in samples]),
    )


class TestActorLogitsAlignment(_ForwardCase):
    """minicpm_talker_actor_logits scatters codec distributions onto the packed responses."""

    def _run(self, codec_len: int = 5, span: int = 4):
        model = _stub_model()
        text = torch.randint(0, 50, (span,))
        hidden = torch.randn(span, 16)
        codes = torch.randint(0, 100, (codec_len,))
        aligned = _packed_actor_call(self.mod, model, [(text, hidden, codes)])
        return model, text, hidden, codes, aligned

    def test_response_region_filled(self):
        model, text, hidden, codes, aligned = self._run(codec_len=5)
        # The engine scores row k against token k + 1: the dummy prompt row carries codec_0's
        # predictor, the last codec frame's row and the static pad row stay zero.
        self.assertEqual(aligned.shape, (1, 7, 100))
        self.assertTrue(torch.all(torch.count_nonzero(aligned[0, :5], dim=-1) > 0))
        self.assertFalse(torch.count_nonzero(aligned[0, 5:]))

    def test_alignment_follows_the_engine_next_token_shift(self):
        # The engine scores row k against token k + 1 (verl rolls the labels by one), so
        # codec_j's predictor — sequence position cond_len + 1 + j — sits at response_start - 1 + j.
        model, text, hidden, codes, aligned = self._run(span=4, codec_len=5)
        tokens = self.mod.TalkerTokens.from_config(model.config)
        cond_len = 4  # conditioning length equals the text span
        logits = self.mod.talker_logits(
            model,
            self.mod.build_talker_batch(model, [text], [hidden], [codes], tokens),
        )
        self.assertTrue(torch.equal(aligned[0, 0], logits[0, cond_len + 1]))
        self.assertTrue(torch.equal(aligned[0, 4], logits[0, cond_len + 5]))
        self.assertFalse(torch.count_nonzero(aligned[0, 5]))

    def test_engine_response_log_probs_read_each_codec_predictor(self):
        from verl.utils.tensor.padding import response_from_nested
        from verl.utils.tensor.torch_functional import logprobs_from_logits

        model = _stub_model()
        generator = torch.Generator().manual_seed(3)
        samples = [
            (
                torch.randint(0, 50, (span,), generator=generator),
                torch.randn(span, 16, generator=generator),
                torch.randint(0, 100, (frames,), generator=generator),
            )
            for span, frames in ((4, 5), (2, 3))
        ]
        aligned = _packed_actor_call(self.mod, model, samples)
        tokens = self.mod.TalkerTokens.from_config(model.config)
        batch = self.mod.build_talker_batch(
            model,
            [text for text, _, _ in samples],
            [hidden for _, hidden, _ in samples],
            [codes for _, _, codes in samples],
            tokens,
        )
        decoder_logits = self.mod.talker_logits(model, batch)

        # The engine's own path: roll the labels, score every row, slice each response with its shift.
        log_probs = logprobs_from_logits(logits=aligned, labels=torch.roll(_packed_policy_ids(samples), -1, dims=1))
        sequence_offsets = torch.tensor(list(accumulate((1 + codes.numel() for _, _, codes in samples), initial=0)))
        response_offsets = torch.tensor(list(accumulate((codes.numel() for _, _, codes in samples), initial=0)))
        scored = response_from_nested(
            torch.nested.nested_tensor_from_jagged(log_probs.squeeze(0), sequence_offsets),
            torch.nested.nested_tensor_from_jagged(torch.ones(int(response_offsets[-1])), response_offsets),
        )

        for index, (_, _, codes) in enumerate(samples):
            rows = decoder_logits[0, batch.logit_starts[index] : batch.logit_starts[index] + codes.numel()]
            expected = torch.log_softmax(rows, dim=-1)[torch.arange(codes.numel()), codes]
            torch.testing.assert_close(scored.unbind()[index], expected)

    def test_mismatched_codec_rejected(self):
        model = _stub_model()
        text = torch.randint(0, 50, (4,))
        hidden = torch.randn(4, 16)
        codes = torch.randint(0, 100, (5,))
        packed = [0, *codes.tolist()]
        packed[2] = (packed[2] + 1) % 100  # frame 1 differs from the replay
        with self.assertRaisesRegex(RuntimeError, "not aligned with actor labels: sample=0"):
            self.mod.minicpm_talker_actor_logits(
                model,
                torch.tensor([packed]),
                [text],
                [hidden],
                [codes],
                torch.tensor([0, 6]),
                torch.tensor([1]),
                torch.tensor([5]),
            )

    def test_packed_samples_match_per_sample_forwards(self):
        model = _stub_model(backbone=_two_layer_llama())
        generator = torch.Generator().manual_seed(1)
        samples = [
            (
                torch.randint(0, 50, (span,), generator=generator),
                torch.randn(span, 16, generator=generator),
                torch.randint(0, 100, (frames,), generator=generator),
            )
            for span, frames in ((4, 5), (2, 3), (3, 1))
        ]
        for count in (1, 3):
            with self.subTest(num_samples=count):
                batch = samples[:count]
                packed = _packed_actor_call(self.mod, model, batch)
                offsets = list(accumulate((1 + codes.numel() for _, _, codes in batch), initial=0))
                for index, (_, _, codes) in enumerate(batch):
                    single = _packed_actor_call(self.mod, model, [batch[index]])
                    window = 1 + codes.numel()
                    torch.testing.assert_close(packed[0, offsets[index] : offsets[index] + window], single[0, :window])
                self.assertEqual(packed.shape, (1, offsets[-1] + 1, 100))
                self.assertFalse(torch.count_nonzero(packed[0, offsets[-1]]))


def _jagged(rows: list[list[int]]) -> torch.Tensor:
    """Pack per-sample token rows the way verl's collator does."""
    lengths = [len(row) for row in rows]
    return torch.nested.nested_tensor_from_jagged(
        values=torch.tensor([token for row in rows for token in row], dtype=torch.long),
        offsets=torch.tensor([0, *accumulate(lengths)]),
    )


def _packed_micro_batch(responses: list[list[int]], payloads: list[dict]):
    from tensordict import TensorDict
    from tensordict.tensorclass import NonTensorStack

    prompts = [[0]] * len(responses)
    return TensorDict(
        {
            "input_ids": _jagged([prompt + response for prompt, response in zip(prompts, responses, strict=True)]),
            "prompts": _jagged(prompts),
            "responses": _jagged(responses),
            "extra_fields": NonTensorStack(*[{REPLAY_KEY: payload} for payload in payloads]),
        },
        batch_size=[len(responses)],
    )


def _engine_model_inputs(micro_batch, *, static_pad: int = 0) -> dict:
    """The engine's packed ``model_inputs``: one row, no mask, positions restarting per sample."""
    input_ids = micro_batch["input_ids"]
    offsets = input_ids.offsets().tolist()
    positions = torch.cat([torch.arange(end - start) for start, end in zip(offsets[:-1], offsets[1:], strict=True)])
    values = input_ids.values()
    if static_pad:
        values = torch.nn.functional.pad(values, (0, static_pad))
        positions = torch.nn.functional.pad(positions, (0, static_pad))
    return {"input_ids": values.unsqueeze(0), "attention_mask": None, "position_ids": positions.unsqueeze(0)}


def _replay_payload(text_ids: list[int], response_start: int, audio_codes: list[int]) -> dict:
    return {"text_ids": text_ids, "response_start": response_start, "audio_codes": audio_codes}


@unittest.skipUnless(
    importlib.util.find_spec("verl") is not None and importlib.util.find_spec("vllm_omni") is not None,
    "requires the verl_omni dependency stack",
)
class TestTalkerAdapterContract(unittest.TestCase):
    """Adapter-level contracts against the imported package modules."""

    @classmethod
    def setUpClass(cls):
        cls.adapter = importlib.import_module("verl_omni.pipelines.minicpm.talker_training_adapter")
        cls.forward = importlib.import_module("verl_omni.pipelines.minicpm.talker_training_adapter")
        cls.key = cls.forward.MINICPM_TALKER_REPLAY_KEY
        cls.model_config = SimpleNamespace(hf_config=_stub_model().config)

    def test_replay_key_constant(self):
        self.assertEqual(self.forward.MINICPM_TALKER_REPLAY_KEY, REPLAY_KEY)

    def test_strip_modules_keeps_tts(self):
        self.assertEqual(self.adapter.MiniCPMTalkerAdapter.get_strip_modules(None), [])

    def test_fsdp_ignores_thinker_not_tts(self):
        ignored = self.adapter.MiniCPMTalkerAdapter.get_fsdp_ignored_module_names(None)
        self.assertEqual(set(ignored), {"llm", "vpm", "apm", "resampler"})

    def test_loader_requires_trust_remote_code(self):
        with self.assertRaises(ValueError):
            self.adapter.MiniCPMOWithTTS.from_pretrained("unused-path")

    def test_prepare_model_inputs_passes_packed_replay_fields(self):
        responses = [[10, 11, 12], [20, 21]]
        payloads = [
            _replay_payload([1, 2, 6, 7], 2, responses[0]),
            _replay_payload([3, 4, 5], 1, responses[1]),
        ]
        micro_batch = _packed_micro_batch(responses, payloads)

        prepared = self.adapter.MiniCPMTalkerAdapter.prepare_model_inputs(
            _engine_model_inputs(micro_batch, static_pad=1), micro_batch, self.model_config
        )

        self.assertEqual(prepared["tts_policy_ids"].tolist(), [[0, 10, 11, 12, 0, 20, 21, 0]])
        self.assertEqual(prepared["tts_sample_offsets"].tolist(), [0, 4, 7])
        self.assertEqual(prepared["tts_prompt_lens"].tolist(), [1, 1])
        self.assertEqual(prepared["tts_response_lens"].tolist(), [3, 2])
        self.assertEqual([codes.tolist() for codes in prepared["tts_audio_codes"]], responses)
        # The frozen thinker keeps its padded per-sample text batch.
        self.assertEqual(prepared["data"]["input_ids"].tolist(), [[1, 2, 6, 7], [3, 4, 5, 0]])
        self.assertEqual(prepared["data"]["position_ids"].tolist(), [[0, 1, 2, 3], [0, 1, 2, 3]])
        self.assertEqual(prepared["attention_mask"].tolist(), [[1, 1, 1, 1], [1, 1, 1, 0]])
        self.assertEqual(prepared["tts_text_lens"].tolist(), [4, 3])
        self.assertEqual(prepared["tts_response_starts"].tolist(), [2, 1])
        self.assertEqual(prepared["tts_response_ends"].tolist(), [4, 3])

    def test_prepare_model_inputs_rejects_padded_actor_inputs(self):
        from tensordict import TensorDict
        from tensordict.tensorclass import NonTensorStack

        micro_batch = TensorDict(
            {
                "input_ids": torch.zeros(2, 4, dtype=torch.long),
                "prompts": torch.zeros(2, 1, dtype=torch.long),
                "responses": torch.ones(2, 3, dtype=torch.long),
                "extra_fields": NonTensorStack(*[{self.key: {}}] * 2),
            },
            batch_size=[2],
        )
        with self.assertRaisesRegex(RuntimeError, "must be packed"):
            self.adapter.MiniCPMTalkerAdapter.prepare_model_inputs(
                {"input_ids": torch.zeros(2, 4, dtype=torch.long)}, micro_batch, self.model_config
            )

    def test_prepare_model_inputs_requires_replay_payload(self):
        from tensordict.tensorclass import NonTensorStack

        response = [10, 11]
        payload = _replay_payload([1, 2, 3], 1, response)
        cases = {
            "absent": (None, "require the 'minicpm_talker_replay' replay payload"),
            "no key": (NonTensorStack(*[{}]), "require the 'minicpm_talker_replay' replay payload"),
            "incomplete": (
                NonTensorStack(*[{self.key: {"text_ids": [1, 2]}}]),
                "must contain text_ids, response_start and audio_codes",
            ),
        }
        for name, (extra_fields, message) in cases.items():
            with self.subTest(case=name):
                micro_batch = _packed_micro_batch([response], [payload])
                if extra_fields is None:
                    del micro_batch["extra_fields"]
                else:
                    micro_batch["extra_fields"] = extra_fields
                with self.assertRaisesRegex(RuntimeError, message):
                    self.adapter.MiniCPMTalkerAdapter.prepare_model_inputs(
                        _engine_model_inputs(micro_batch), micro_batch, self.model_config
                    )

    def test_prepare_model_inputs_rejects_inconsistent_packed_batches(self):
        responses = [[10, 11, 12], [20, 21]]
        payloads = [_replay_payload([1, 2, 3], 1, responses[0]), _replay_payload([3, 4, 5], 1, responses[1])]
        cases = {
            "do not match the packed prompt and response lengths": _jagged([[0, 10, 11], [0, 20, 21]]),
            "codec counts do not match the actor response lengths": None,
        }
        for message, input_ids in cases.items():
            with self.subTest(message=message):
                micro_batch = _packed_micro_batch(responses, payloads)
                if input_ids is not None:
                    micro_batch["input_ids"] = input_ids
                else:
                    micro_batch["extra_fields"][0][self.key]["audio_codes"] = [10, 11]
                with self.assertRaisesRegex(RuntimeError, message):
                    self.adapter.MiniCPMTalkerAdapter.prepare_model_inputs(
                        _engine_model_inputs(micro_batch), micro_batch, self.model_config
                    )

    def test_forward_chains_thinker_spans_to_packed_talker_logits(self):
        responses = [[10, 11, 12], [20, 21]]
        texts = [[1, 2, 6, 7], [3, 4, 5]]
        spans = [(2, 4), (1, 3)]
        payloads = [
            _replay_payload(text, start, response)
            for text, (start, _), response in zip(texts, spans, responses, strict=True)
        ]
        micro_batch = _packed_micro_batch(responses, payloads)
        prepared = self.adapter.MiniCPMTalkerAdapter.prepare_model_inputs(
            _engine_model_inputs(micro_batch, static_pad=1), micro_batch, self.model_config
        )
        model = _stub_model()
        model.config.tts_config.tts_proj_layer = -1
        seen = {}

        def thinker_forward(module, data=None, output_hidden_states=False, **kwargs):
            seen["output_hidden_states"] = output_hidden_states
            seen["input_ids"] = data["input_ids"]
            hidden = torch.nn.functional.one_hot(data["input_ids"], 50).float()[:, :, :16]
            return SimpleNamespace(hidden_states=(hidden,))

        model._talker_original_forward = thinker_forward
        logits = self.forward._minicpm_talker_forward(model, **prepared).logits

        self.assertTrue(seen["output_hidden_states"])
        self.assertEqual(seen["input_ids"].tolist(), [texts[0], [*texts[1], 0]])
        self.assertEqual(logits.shape, (1, 8, 100))
        self.assertFalse(torch.count_nonzero(logits[0, 7]))
        # The response rows equal a direct talker call on the thinker-span text and states.
        span_rows = []
        for text, (start, end), response in zip(texts, spans, responses, strict=True):
            span = torch.tensor(text[start:end])
            span_rows.append((span, torch.nn.functional.one_hot(span, 50).float()[:, :16], torch.tensor(response)))
        direct = _packed_actor_call(self.forward, model, span_rows)
        torch.testing.assert_close(logits, direct)


@unittest.skipUnless(
    importlib.util.find_spec("verl") is not None and importlib.util.find_spec("vllm_omni") is not None,
    "requires the verl_omni dependency stack",
)
class TestAsyncChunkValidation(unittest.TestCase):
    """async_chunk is validated per pipeline mode."""

    @classmethod
    def setUpClass(cls):
        cls.rollout = importlib.import_module("verl_omni.pipelines.minicpm.omni_rollout_adapter")

    def test_thinker_talker_rejects_explicit_true(self):
        with self.assertRaises(ValueError):
            self.rollout.MiniCPMORolloutAdapter.validate_async_chunk("thinker_talker", True)

    def test_thinker_talker_explicit_false_ok(self):
        self.assertFalse(self.rollout.MiniCPMORolloutAdapter.validate_async_chunk("thinker_talker", False))

    def test_thinker_talker_absent_defaults_false(self):
        self.assertFalse(self.rollout.MiniCPMORolloutAdapter.validate_async_chunk("thinker_talker", None))

    def test_thinker_only_absent_defaults_true(self):
        self.assertTrue(self.rollout.MiniCPMORolloutAdapter.validate_async_chunk("thinker_only", None))

    def test_unknown_mode_rejected(self):
        with self.assertRaises(ValueError):
            self.rollout.MiniCPMORolloutAdapter.validate_async_chunk("full", None)


if __name__ == "__main__":
    unittest.main()
