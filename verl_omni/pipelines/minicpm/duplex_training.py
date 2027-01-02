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
"""The duplex training side of the MiniCPM-o Thinker adapter.

Two mixin members composed into ``MiniCPMThinkerAdapter``: the explicit-bounds
media merge a duplex batch takes in ``prepare_model_inputs`` (the engine's
duplex layout uses bare audio placeholders without ``<|audio_start|>``
markers, so the bounds arrive with the replay), and the ``adapt_model_outputs``
hook that replaces verl's per-token log-softmax with the engine's two-stage
joint at every masked response position, so the training measure equals the
recorded one. Both run on verl's packed (``use_remove_padding=true``) layout.
A non-duplex batch touches neither.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch.distributed.tensor import DTensor
from torch.utils.checkpoint import checkpoint

from verl_omni.pipelines.minicpm.duplex_policy_measure import resolve_forbidden_token_ids, two_stage_logprobs
from verl_omni.utils.duplex.replay_payload import replay_payloads_from_batch

# Response rows per chunk of the two-stage measure: each chunk holds four (rows, V) fp32 copies at peak.
_DUPLEX_LOGPROB_CHUNK_ROWS = 512


class MiniCPMODuplexTrainingMixin:
    """Duplex hooks for the MiniCPM-o Thinker training adapter; every member is a class- or static-method.

    Mix it in ahead of ``OmniModelBase`` so ``adapt_model_outputs`` overrides
    the base's identity.
    """

    @classmethod
    def adapt_model_outputs(
        cls,
        model_output: dict[str, Any],
        output: Any,
        output_args: dict[str, Any],
        micro_batch,
        model_config,
    ) -> dict[str, Any]:
        """Score a duplex batch's masked response tokens under the engine's two-stage joint.

        Runs after verl's own ``prepare_model_outputs`` on every actor forward
        (``old_log_probs``, the update forward's ``log_probs``, ``ref_log_prob``):
        each masked-in response position's full-vocabulary log-probability gives
        way to ``two_stage_logprobs`` on the same predicting logit row, so the
        training measure equals the engine's recorded one. Only mask-1 positions
        are scored; mask-0 positions keep verl's value and ``entropy`` stays as
        verl computed it. A non-duplex batch comes back unchanged.

        Args:
            model_output: verl's prepared output; ``log_probs`` is nested
                ``(bsz,)`` with one entry per ``prompt + response`` position
                of each sample.
            output: The module's raw output; ``.logits`` is
                ``(1, total_nnz, V)`` over the packed row.
            output_args: verl's packed-branch arguments:
                ``input_ids_rmpad_rolled`` and ``temperature_rmpad``
                ``(total_nnz,)``, ``pad_size``.
            micro_batch: The micro-batch: nested ``input_ids`` and
                ``response_mask``, plus the ``duplex_replay`` payloads.
            model_config: The ``OmniModelConfig`` carrying the processor.

        Returns:
            ``model_output`` with ``log_probs`` replaced at masked response
            positions, re-nested to verl's layout.

        Raises:
            NotImplementedError: Under Ulysses sequence parallelism or the
                fused log-prob kernels, which do not materialize the whole
                packed sequence's full logits on one rank.
            RuntimeError: When ``model_config`` carries no processor/tokenizer.
            ValueError: When the tokenizer carries no ``bad_token_ids``.
            RecordSetError: When the tokenizer cannot resolve the forbidden set.
        """
        from verl.utils.tensor import tensordict_utils as tu

        if replay_payloads_from_batch(micro_batch) is None:
            return model_output
        if tu.get_non_tensor_data(data=micro_batch, key="use_fused_kernels", default=False):
            raise NotImplementedError(
                "MiniCPM-o duplex log-probabilities need the whole packed sequence's full logits on one rank "
                "(ulysses_sequence_parallel_size=1, actor.use_fused_kernels=false); a fused forward reached "
                "adapt_model_outputs."
            )
        logits_rmpad = output.logits
        if logits_rmpad.dim() == 3:
            logits_rmpad = logits_rmpad.squeeze(0)  # (total_nnz, V)
        if isinstance(logits_rmpad, DTensor):
            logits_rmpad = logits_rmpad.full_tensor()
        input_ids = micro_batch["input_ids"]
        total_nnz, pad_size = int(input_ids.values().numel()), int(output_args.get("pad_size", 0) or 0)
        if logits_rmpad.shape[0] - pad_size != total_nnz:
            raise NotImplementedError(
                "MiniCPM-o duplex log-probabilities need the whole packed sequence's full logits on one rank "
                "(ulysses_sequence_parallel_size=1); a sequence-parallel forward reached adapt_model_outputs."
            )
        logits_rmpad = logits_rmpad[:total_nnz]
        chunk_eos_id, forbidden_index = cls._resolve_duplex_forbidden_ids(model_config, logits_rmpad.device)
        cu_seqlens = input_ids.offsets().to(logits_rmpad.device)
        response_lengths = micro_batch["response_mask"].offsets().diff().to(logits_rmpad.device)
        # Response position r of sample i is the token at packed row off_i + seq_len_i − resp_len_i + r; verl's
        # log_probs[j] scores input_ids_rmpad_rolled[j] from logit row j, so the predicting logit is one row earlier.
        # in_response's row-major order matches response_mask.values(), so apply filters both lists alike; mask-0
        # rows (audio placeholders, framing tokens) are dropped before any vocabulary-wide gather or scoring.
        response_starts = cu_seqlens[1:] - response_lengths
        in_response = torch.arange(int(response_lengths.max()), device=logits_rmpad.device) < response_lengths[:, None]
        samples, response_index = in_response.nonzero(as_tuple=True)
        apply = (micro_batch["response_mask"].values() != 0).to(logits_rmpad.device)
        packed_rows = (response_starts[samples] + response_index - 1)[apply]
        if packed_rows.numel() == 0:
            log_probs = model_output["log_probs"]
            if log_probs.values().dtype == torch.float32:
                return model_output
            # Keep every duplex micro-batch's log_probs fp32: verl's postprocess merges micro-batches
            # with as_nested_tensor, which refuses mixed dtypes (this bf16 batch vs its scored siblings).
            return {
                **model_output,
                "log_probs": torch.nested.nested_tensor_from_jagged(log_probs.values().float(), cu_seqlens),
            }
        action_ids = output_args["input_ids_rmpad_rolled"][packed_rows]
        temperature = torch.as_tensor(output_args["temperature_rmpad"], device=logits_rmpad.device)[packed_rows]
        response_logits = logits_rmpad[packed_rows]
        joint = torch.cat(
            [
                checkpoint(
                    _two_stage_chunk,
                    response_logits[start : start + _DUPLEX_LOGPROB_CHUNK_ROWS],
                    action_ids[start : start + _DUPLEX_LOGPROB_CHUNK_ROWS],
                    chunk_eos_id=chunk_eos_id,
                    forbidden_index=forbidden_index,
                    temperature=temperature[start : start + _DUPLEX_LOGPROB_CHUNK_ROWS],
                    use_reentrant=False,
                )
                for start in range(0, packed_rows.shape[0], _DUPLEX_LOGPROB_CHUNK_ROWS)
            ]
        )
        verl_log_probs = model_output["log_probs"].values().to(joint.dtype)
        return {
            **model_output,
            "log_probs": torch.nested.nested_tensor_from_jagged(
                verl_log_probs.index_copy(0, packed_rows, joint),
                cu_seqlens,
            ),
        }

    @staticmethod
    def _resolve_duplex_forbidden_ids(model_config, device) -> tuple[int, torch.Tensor]:
        """``(chunk_eos_id, forbidden_index)`` for ``two_stage_logprobs``, from the run's tokenizer."""
        tokenizer = getattr(getattr(model_config, "processor", None), "tokenizer", None)
        if tokenizer is None:
            raise RuntimeError(
                "MiniCPM-o duplex log-probabilities need model_config.processor.tokenizer to resolve "
                "the engine's forbidden set; the model config did not load a processor."
            )
        if getattr(tokenizer, "bad_token_ids", None) is None:
            raise ValueError(
                "the checkpoint tokenizer carries no bad_token_ids; the engine's forbidden set "
                "(tts_pad + bad_token_ids + chunk_eos) cannot be resolved"
            )
        forbidden_ids = resolve_forbidden_token_ids(tokenizer)
        return forbidden_ids[-1], torch.tensor(forbidden_ids, dtype=torch.long, device=device)

    @staticmethod
    def _apply_duplex_media(data: dict[str, Any], replays: list[dict[str, Any]]) -> None:
        """Merge per-sample duplex media (features + explicit bounds) into ``data``.

        Per-sample bounds are full-row (prompt + response) coordinates; a packed
        batch (rmpad flattening) shifts every sample after the first by its
        predecessor's row length, so bounds are re-based on the packed offsets
        derived from the position-id resets before ``_merge_packed_media`` folds
        the per-sample containers. Degenerate rows (zero-unit payloads from the
        failure-tolerance path) contribute empty containers.

        ``audio_clip_kinds`` is the duplex-only marker the audio patch routes on:
        one entry per stacked clip in row order — ``"reference"`` for the
        offline-encoded reference block a replay carries (``ref_audio``),
        ``"unit"`` for the streaming-encoded unit clips in feed order.

        Args:
            data: The remote forward's ``data`` dict (after the split).
            replays: The per-sample replay payload mappings, in batch order.

        Raises:
            ValueError: When the payloads do not number as the id rows, a
                packed batch has ambiguous boundaries, or a payload carries
                mel features without bounds or the reverse.
        """
        from verl_omni.pipelines.minicpm.thinker_training_adapter import (
            _batch_size_from_input_ids,
            _is_packed_batch,
            _require_span_count,
        )

        packed = _is_packed_batch(data)
        row_count = _batch_size_from_input_ids(data["input_ids"])
        batch_size = len(replays)
        if (packed and row_count != 1) or (not packed and batch_size != row_count):
            raise ValueError(
                f"duplex batch carries {batch_size} replay payloads over {row_count} id rows "
                f"({'packed' if packed else 'padded'} layout); the replay column and the ids disagree"
            )
        packed_offsets = [0] * batch_size
        if packed:
            position_ids = data["position_ids"].reshape(-1)
            reset_positions = (position_ids == 0).nonzero(as_tuple=True)[0].tolist()
            if len(reset_positions) != batch_size or reset_positions[0] != 0:
                raise ValueError(
                    "duplex packed batch has ambiguous sample boundaries: "
                    f"{len(reset_positions)} position-id resets for {batch_size} replay payloads"
                )
            packed_offsets = reset_positions
        audio_features: list[list] = []
        audio_feature_lens: list[list] = []
        audio_bounds: list[list] = []
        audio_clip_kinds: list[str] = []
        for sample, payload in enumerate(replays):
            mels = payload.get("unit_mels")
            mel_lens = payload.get("unit_mel_lens")
            bounds = payload.get("audio_bounds")
            if mels is None or mel_lens is None:
                if not bounds:
                    # A degenerate (zero-unit) payload contributes empty containers.
                    audio_features.append([])
                    audio_feature_lens.append([])
                    audio_bounds.append([])
                    continue
                raise ValueError(
                    "a duplex replay payload is missing its mel features but carries "
                    "audio bounds; the rollout adapter must attach them before training"
                )
            if not bounds:
                raise ValueError(
                    "a duplex replay payload carries mel features but no audio bounds; the spans and the clips disagree"
                )
            offset = packed_offsets[sample]
            shifted = [[int(start) + offset, int(end) + offset] for start, end in bounds]
            device = data["input_ids"].device
            audio_features.append(
                [torch.as_tensor(np.asarray(mel), dtype=torch.float32, device=device) for mel in mels]
            )
            audio_feature_lens.append(
                [torch.tensor([int(value)], dtype=torch.long, device=device) for value in mel_lens]
            )
            audio_bounds.append(shifted)
            kinds = ["unit"] * len(mels)
            if payload.get("ref_audio") is not None and kinds:
                kinds[0] = "reference"
            audio_clip_kinds.extend(kinds)
        _require_span_count(
            [span for spans in audio_bounds for span in spans],
            sum(len(sample) for sample in audio_feature_lens),
            "audio",
        )
        data["audio_features"] = audio_features
        data["audio_feature_lens"] = audio_feature_lens
        data["audio_bounds"] = audio_bounds
        data["audio_clip_kinds"] = audio_clip_kinds
        data.setdefault("pixel_values", [[] for _ in range(batch_size)])
        data.setdefault("tgt_sizes", [[] for _ in range(batch_size)])
        data.setdefault("image_bound", [[] for _ in range(batch_size)])


def _two_stage_chunk(logits, token_ids, *, chunk_eos_id, forbidden_index, temperature):
    """One row-chunk of the two-stage joint on fp32 logits; the caller checkpoints it."""
    return two_stage_logprobs(
        logits.float(), token_ids, chunk_eos_id=chunk_eos_id, forbidden_index=forbidden_index, temperature=temperature
    )
