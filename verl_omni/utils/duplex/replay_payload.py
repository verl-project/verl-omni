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
"""The duplex replay payload: the wire form of one episode's unit-window replay.

The rollout adapter builds a :class:`DuplexReplay` from an assembled trajectory
and hands it to training through the agent loop's ``extra_fields`` under
:data:`DUPLEX_REPLAY_KEY`; the actor's forward and the rule rewards read the
raw mapping back (:func:`replay_payloads_from_batch`). Every unit layout
carries its explicit audio-clock interval and the payload its instructions
and framing, so a reader never derives a missing value from a model constant:
the adapter that built the replay owns those.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = [
    "DUPLEX_REPLAY_KEY",
    "DuplexRefAudio",
    "DuplexReplay",
    "DuplexUnitLayout",
    "replay_payloads_from_batch",
]

#: Namespaced ``extra_fields`` key carrying one episode's replay payload
#: through the agent loop into the actor micro-batch (qwen3_tts pattern).
DUPLEX_REPLAY_KEY = "duplex_replay"


@dataclass(frozen=True, slots=True)
class DuplexRefAudio:
    """The model-bundled reference clip a session's context embeds.

    ``num_audio_tokens`` is the clip's audio-embedding count — the number of
    placeholder positions the context reserves for it — computed through the
    adapter's audio geometry, never hard-coded. ``pcm`` is ``None`` once a
    payload dropped it (``include_pcm=False``).
    """

    pcm: np.ndarray | None
    sample_rate: int
    num_audio_tokens: int
    #: Provenance: the resolved asset path (or the builder's label).
    source: str = ""


@dataclass(frozen=True, slots=True)
class DuplexUnitLayout:
    """One unit's position map inside the replayed sequence."""

    unit_index: int
    origin: str
    #: Audio placeholder span as ``[start, end)`` over the full sequence row.
    audio_span: tuple[int, int]
    #: Response-relative position of the unit's decision token (the first
    #: action) inside ``response_ids`` (-1 for action-less units); audio spans
    #: stay in full-row coordinates.
    action_position: int
    num_audio_tokens: int
    speaking: bool
    #: Engine emission clock, seconds from the episode's first stamped unit;
    #: ``None`` when the engine stamped no emission time for this unit.
    time_s: float | None
    #: Audio-clock interval ``[start, end)`` reconstructed from the unit's embeddings.
    audio_start_s: float
    audio_end_s: float
    #: Response-relative positions and ids of the unit's non-``reemit`` action
    #: tokens in order.
    action_positions: tuple[int, ...]
    action_token_ids: tuple[int, ...]


@dataclass(slots=True)
class DuplexReplay:
    """The training-side replay of one duplex episode.

    ``prompt_ids`` is the session's context (system text, the embedded
    reference block when the session carried one); ``response_ids`` is the
    interleaved unit-window sequence after it. ``audio_bounds`` are
    ``[start, end)`` pairs over the concatenated row (prompt + response),
    covering the placeholder runs the audio tower outputs replace — the
    reference block first, then one per unit. ``unit_mels`` holds one mel clip
    per span in the same order.
    """

    session_id: str
    seed: int
    prompt_ids: list[int]
    response_ids: list[int]
    #: Validity mask over ``response_ids`` (1 = sampled action), one entry per
    #: response token.
    response_mask: list[int]
    #: Policy-gradient gate, a binary subset of ``response_mask`` (one entry per
    #: response token; 1 only where ``response_mask`` is 1). The window part, on
    #: pause and interruption episodes, keeps units whose audio interval overlaps
    #: the scored event (turn episodes keep every unit). ``pg_tokens="control"``
    #: additionally keeps only the adapter's decision tokens. The KL term rides
    #: the full ``response_mask``.
    pg_mask: list[int]
    audio_bounds: list[list[int]]
    unit_layouts: list[DuplexUnitLayout]
    #: Per-unit PCM in unit order (client chunks and engine-injected silence).
    unit_pcm: list[np.ndarray]
    #: Captured rollout logprobs aligned with ``response_ids`` (0.0 at
    #: non-action and masked positions — the capture itself rides ``logprobs``).
    response_logprobs: list[float]
    event: Mapping[str, Any]
    status: str
    model_extension: Mapping[str, Any]
    sampling_params: tuple[Mapping[str, Any], ...]
    #: The effective system text the session's context carried.
    instructions: str
    #: The session's audio framing: stream rate and the PCM samples of one unit.
    sample_rate_hz: int
    unit_samples: int
    #: Per-span mel features (the reference clip, then one per unit; re-derived
    #: through the processor) and their mel-frame counts; attached by the
    #: rollout adapter before the actor consumes the replay.
    unit_mels: list[Any] | None = None
    unit_mel_lens: list[int] | None = None
    #: The embedded reference block; ``None`` for a reference-less build.
    ref_audio: DuplexRefAudio | None = None

    def action_token_ids(self) -> list[int]:
        """Every unit's non-``reemit`` action tokens, in unit then token order."""
        return [token_id for layout in self.unit_layouts for token_id in layout.action_token_ids]

    def to_extra_fields(self, *, include_pcm: bool = True) -> dict[str, Any]:
        """The agent-loop ``extra_fields`` payload for this replay.

        Args:
            include_pcm: Keep the per-unit PCM stream and the reference clip's
                PCM (debugging / parity dumps); the actor micro-batch payload
                drops them — the mel features and bounds are what training
                consumes.

        Returns:
            The transport mapping :meth:`from_extra_fields` reads back. Lists
            and scalars are JSON-safe; ``unit_mels`` and, unless ``include_pcm``
            is false, ``unit_pcm`` and ``ref_audio["pcm"]`` hold NumPy arrays.
        """
        payload: dict[str, Any] = {
            "session_id": self.session_id,
            "seed": self.seed,
            "prompt_ids": list(self.prompt_ids),
            "response_ids": list(self.response_ids),
            "response_mask": list(self.response_mask),
            "pg_mask": list(self.pg_mask),
            "audio_bounds": [list(span) for span in self.audio_bounds],
            "unit_layouts": [
                {
                    "unit_index": layout.unit_index,
                    "origin": layout.origin,
                    "audio_span": list(layout.audio_span),
                    "action_position": layout.action_position,
                    "num_audio_tokens": layout.num_audio_tokens,
                    "speaking": layout.speaking,
                    "time_s": layout.time_s,
                    "audio_start_s": layout.audio_start_s,
                    "audio_end_s": layout.audio_end_s,
                    "action_positions": list(layout.action_positions),
                    "action_token_ids": list(layout.action_token_ids),
                }
                for layout in self.unit_layouts
            ],
            "response_logprobs": list(self.response_logprobs),
            "event": dict(self.event),
            "status": self.status,
            "model": dict(self.model_extension),
            "sampling_params": [dict(params) for params in self.sampling_params],
            "instructions": self.instructions,
            "sample_rate_hz": int(self.sample_rate_hz),
            "unit_samples": int(self.unit_samples),
            "ref_audio": None,
        }
        if include_pcm:
            payload["unit_pcm"] = [np.asarray(chunk, dtype=np.float32) for chunk in self.unit_pcm]
        if self.unit_mels is not None:
            payload["unit_mels"] = list(self.unit_mels)
            payload["unit_mel_lens"] = list(self.unit_mel_lens) if self.unit_mel_lens is not None else None
        if self.ref_audio is not None:
            ref: dict[str, Any] = {
                "sample_rate": int(self.ref_audio.sample_rate),
                "num_audio_tokens": int(self.ref_audio.num_audio_tokens),
                "source": self.ref_audio.source,
            }
            if include_pcm and self.ref_audio.pcm is not None:
                ref["pcm"] = np.asarray(self.ref_audio.pcm, dtype=np.float32)
            payload["ref_audio"] = ref
        return payload

    @classmethod
    def from_extra_fields(cls, payload: Mapping[str, Any]) -> DuplexReplay:
        """Read back a :meth:`to_extra_fields` mapping.

        Args:
            payload: The mapping stored under :data:`DUPLEX_REPLAY_KEY`.

        Returns:
            The replay. ``unit_pcm`` is empty when the payload dropped it;
            ``unit_mels``, ``unit_mel_lens`` and ``ref_audio`` stay ``None``
            when absent.

        Raises:
            ValueError: When the payload lacks ``instructions``,
                ``sample_rate_hz`` or ``unit_samples``, when ``instructions`` is
                not a string, when a unit layout lacks its audio interval, when
                ``ref_audio`` is neither a mapping nor null, or when
                ``response_mask`` / ``pg_mask`` / ``response_logprobs`` do not
                align with ``response_ids`` or the masks are not binary with
                ``pg_mask`` inside ``response_mask``. No reader-side default
                exists: the adapter that built the replay owns those values.
        """
        ref = payload.get("ref_audio")
        if ref is not None and not isinstance(ref, Mapping):
            raise ValueError(f"duplex replay payload ref_audio must be a mapping or null, got {type(ref).__name__}")
        response_ids = list(payload["response_ids"])
        response_mask = list(payload["response_mask"])
        pg_mask = list(payload["pg_mask"])
        response_logprobs = list(payload["response_logprobs"])
        _require_mask_contract(response_ids, response_mask, pg_mask, response_logprobs)
        return cls(
            session_id=payload["session_id"],
            seed=int(payload["seed"]),
            prompt_ids=list(payload["prompt_ids"]),
            response_ids=response_ids,
            response_mask=response_mask,
            pg_mask=pg_mask,
            audio_bounds=[list(span) for span in payload["audio_bounds"]],
            unit_layouts=[
                DuplexUnitLayout(
                    unit_index=int(layout["unit_index"]),
                    origin=str(layout["origin"]),
                    audio_span=(int(layout["audio_span"][0]), int(layout["audio_span"][1])),
                    action_position=int(layout["action_position"]),
                    num_audio_tokens=int(layout["num_audio_tokens"]),
                    speaking=bool(layout["speaking"]),
                    time_s=None if layout["time_s"] is None else float(layout["time_s"]),
                    audio_start_s=float(_required_key(layout, "audio_start_s", "duplex unit layout")),
                    audio_end_s=float(_required_key(layout, "audio_end_s", "duplex unit layout")),
                    action_positions=tuple(int(position) for position in layout["action_positions"]),
                    action_token_ids=tuple(int(token_id) for token_id in layout["action_token_ids"]),
                )
                for layout in payload["unit_layouts"]
            ],
            unit_pcm=[np.asarray(chunk, dtype=np.float32) for chunk in payload.get("unit_pcm") or []],
            unit_mels=list(payload["unit_mels"]) if payload.get("unit_mels") is not None else None,
            unit_mel_lens=(
                [int(value) for value in payload["unit_mel_lens"]] if payload.get("unit_mel_lens") is not None else None
            ),
            response_logprobs=[float(value) for value in response_logprobs],
            event=dict(payload["event"]),
            status=str(payload["status"]),
            model_extension=dict(payload["model"]),
            sampling_params=tuple(dict(params) for params in payload["sampling_params"]),
            instructions=_required_str(payload, "instructions", "duplex replay payload"),
            sample_rate_hz=int(_required_key(payload, "sample_rate_hz", "duplex replay payload")),
            unit_samples=int(_required_key(payload, "unit_samples", "duplex replay payload")),
            ref_audio=(
                DuplexRefAudio(
                    pcm=np.asarray(ref["pcm"], dtype=np.float32) if ref.get("pcm") is not None else None,
                    sample_rate=int(_required_key(ref, "sample_rate", "duplex replay payload ref_audio")),
                    num_audio_tokens=int(_required_key(ref, "num_audio_tokens", "duplex replay payload ref_audio")),
                    source=str(ref.get("source", "")),
                )
                if isinstance(ref, Mapping)
                else None
            ),
        )


def _required_key(mapping: Mapping[str, Any], key: str, what: str) -> Any:
    if key not in mapping:
        raise ValueError(f"{what} is missing required key {key!r}")
    return mapping[key]


def _required_str(mapping: Mapping[str, Any], key: str, what: str) -> str:
    value = _required_key(mapping, key, what)
    if not isinstance(value, str):
        raise ValueError(f"{what} key {key!r} must be a string, got {type(value).__name__}")
    return value


def _require_mask_contract(
    response_ids: Sequence[int], response_mask: Sequence[Any], pg_mask: Sequence[Any], response_logprobs: Sequence[Any]
) -> None:
    """Fail unless the per-token columns align with ``response_ids`` and the masks are binary.

    ``pg_mask`` must sit inside ``response_mask``: a gated position is a valid response position.
    """
    length = len(response_ids)
    for name, column in (
        ("response_mask", response_mask),
        ("pg_mask", pg_mask),
        ("response_logprobs", response_logprobs),
    ):
        if len(column) != length:
            raise ValueError(f"duplex replay payload {name} has {len(column)} entries for {length} response tokens")
    for name, column in (("response_mask", response_mask), ("pg_mask", pg_mask)):
        if any(value not in (0, 1) for value in column):
            raise ValueError(f"duplex replay payload {name} must be binary over the response tokens")
    if any(gate and not valid for gate, valid in zip(pg_mask, response_mask, strict=True)):
        raise ValueError("duplex replay payload pg_mask must be a subset of response_mask")


def _unwrap_non_tensor(value: Any) -> Any:
    """``NonTensorData.data`` when wrapped; otherwise the value itself."""
    from tensordict import NonTensorData

    if isinstance(value, NonTensorData):
        return value.data
    return value


def _as_entries(payloads: Any) -> list[Any]:
    """One list of unwrapped values, whether the column is a stack, a slice, or a mapping."""
    payloads = _unwrap_non_tensor(payloads)
    if isinstance(payloads, list | tuple) and not isinstance(payloads, dict):
        return [_unwrap_non_tensor(entry) for entry in payloads]
    if hasattr(payloads, "tolist") and not isinstance(payloads, dict):
        return [_unwrap_non_tensor(entry) for entry in payloads.tolist()]
    return [payloads]


def _lookup_column(micro_batch: Any, key: str) -> Any:
    """A micro-batch column, including one nested under ``non_tensor_batch``."""
    if isinstance(micro_batch, Mapping):
        if key in micro_batch:
            return micro_batch[key]
        nested = micro_batch.get("non_tensor_batch")
        if isinstance(nested, Mapping) and key in nested:
            return nested[key]
        return None
    keys = micro_batch.keys() if hasattr(micro_batch, "keys") else ()
    if key in keys:
        from verl.utils.tensordict_utils import get_non_tensor_data

        return get_non_tensor_data(micro_batch, key, None)
    nested = micro_batch.get("non_tensor_batch") if hasattr(micro_batch, "get") else None
    if isinstance(nested, Mapping) and key in nested:
        return nested[key]
    return None


def replay_payloads_from_batch(micro_batch: Any) -> list[dict[str, Any]] | None:
    """The actor micro-batch's duplex replay payloads, or ``None`` when not duplex.

    The replay is keyed :data:`DUPLEX_REPLAY_KEY`. verl sometimes spreads that
    key as its own column and sometimes keeps the agent loop's ``extra_fields``
    mapping as one column, with the replay inside each sample.

    Args:
        micro_batch: The actor forward's micro-batch: a mapping, a
            ``TensorDict``, or ``None``.

    Returns:
        The raw :meth:`DuplexReplay.to_extra_fields` mappings, one per sample
        in batch order.

    Raises:
        ValueError: When the ``extra_fields`` column carries the replay on
            only some samples (the batch mixes duplex and non-duplex rows), or
            when an entry is not a non-empty mapping.
    """
    if micro_batch is None:
        return None
    column = _lookup_column(micro_batch, DUPLEX_REPLAY_KEY)
    if column is None:
        extra = _lookup_column(micro_batch, "extra_fields")
        if extra is None:
            return None
        entries = []
        saw_replay = False
        saw_other = False
        for item in _as_entries(extra):
            if isinstance(item, Mapping) and DUPLEX_REPLAY_KEY in item:
                saw_replay = True
                entries.append(_unwrap_non_tensor(item[DUPLEX_REPLAY_KEY]))
            else:
                saw_other = True
        if saw_replay and saw_other:
            raise ValueError(
                "duplex extra_fields column is missing duplex_replay on some samples; "
                "the batch mixes duplex and non-duplex rows"
            )
        if not saw_replay:
            return None
    else:
        entries = _as_entries(column)
    if not all(isinstance(entry, dict) and entry for entry in entries):
        raise ValueError(
            f"{DUPLEX_REPLAY_KEY!r} entries must be non-empty replay payload mappings; "
            "got " + ", ".join(type(entry).__name__ for entry in entries)
        )
    return entries
