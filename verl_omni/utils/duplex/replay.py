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
"""Unit-window replay: rebuild the exact sequence the duplex engine ran.

A duplex engine opens every audio session with a context the model owns (a
system text and, for some models, an embedded reference clip), then feeds one
unit window at a time: a unit's audio placeholders, the unit's sampled action
tokens, and the unit's close. The actor must see that sequence token-for-token,
so this module builds the engine layout directly from the adapter's
:class:`DuplexReplayLayout` and carries explicit ``audio_bounds`` instead of
marker-derived ones. The layout owns every model fact the collation consumes —
framing token ids, the context encoding, the audio geometry and the reference
clip — so the collation stays model-agnostic.

Engine-injected silent units (``origin=engine``) replay as digital silence of
the layout's unit length: they are part of the input sequence the policy acted
on. Mel features are the adapter's to derive (through its processor's audio
API) from the per-unit PCM stream recorded here.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from verl_omni.utils.duplex.records import ACTION_REEMIT, ORIGIN_ENGINE, RecordSetError
from verl_omni.utils.duplex.replay_payload import DuplexRefAudio, DuplexReplay, DuplexUnitLayout
from verl_omni.utils.duplex.trajectory import (
    AXIS_INTERRUPTION,
    AXIS_PAUSE,
    DuplexEpisodeEvent,
    DuplexTrajectory,
)

__all__ = ["ContextLayout", "DuplexReplayLayout", "build_replay"]


@dataclass(frozen=True, slots=True)
class ContextLayout:
    """The session context around the reference block, as the engine encodes it.

    ``prefix_ids`` + ``reference_ids`` + ``suffix_ids`` is the prompt the
    engine opened the session with; ``reference_ids`` is the placeholder run
    the reference clip's audio embeddings replace (empty for a reference-less
    context). ``instructions`` is the effective system text the prefix carries.
    """

    prefix_ids: list[int]
    reference_ids: list[int]
    suffix_ids: list[int]
    instructions: str


class DuplexReplayLayout(Protocol):
    """What :func:`build_replay` consumes of a duplex model's engine layout.

    A model implements it (its rollout adapter or a layout object it owns)
    with the framing token ids, the audio geometry and the session context
    encoding; the collation asks for nothing else. Members ``unit_samples``,
    ``sample_rate_hz`` and ``audio_embeddings_per_second`` are the session's
    audio clock and must agree with the adapter's declared framing.
    """

    #: The token that opens a unit window.
    unit_token_id: int
    #: The token that closes a unit window.
    unit_end_token_id: int
    #: The placeholder token one per audio embedding of a unit.
    audio_placeholder_token_id: int
    #: PCM samples in one engine unit.
    unit_samples: int
    #: The duplex stream's PCM sample rate.
    sample_rate_hz: int
    #: The model's audio embeddings per second of audio.
    audio_embeddings_per_second: float

    def context_layout(self, instructions: str | None, *, ref_audio_rows: int | None) -> ContextLayout:
        """Encode the session context.

        Args:
            instructions: The session's system-prompt text. The layout owns
                the default it substitutes for a falsy value, mirroring the
                engine.
            ref_audio_rows: Audio embeddings of the embedded reference clip,
                or ``None`` for a reference-less context.

        Returns:
            The context around the reference block, carrying the effective
                instruction text.
        """
        ...

    def decision_token_ids(self) -> frozenset[int]:
        """Ids of the tokens that choose the duplex action (``pg_tokens="control"``)."""
        ...

    def silence_token_ids(self) -> frozenset[int]:
        """Ids of the tokens whose decision keeps a unit silent; empty for a model without one."""
        ...

    def audio_tokens_for_samples(self, sample_count: int) -> int:
        """The audio-embedding count of a clip of ``sample_count`` PCM samples."""
        ...

    def resolve_default_ref_audio(self, model_path: str | None) -> DuplexRefAudio | None:
        """The model-bundled reference clip a session embeds, or ``None`` when it bundles none."""
        ...


def _check_audio_clock(
    sample_count: int,
    sample_rate: int,
    num_audio_tokens: int,
    *,
    audio_embeddings_per_second: float,
    session_id: str,
    unit_index: int,
) -> None:
    """Fail when the fed chunk's duration and its embedding count disagree by more than one embedding."""
    duration_s = sample_count / sample_rate
    embedding_s = num_audio_tokens / audio_embeddings_per_second
    tolerance_s = 1.0 / audio_embeddings_per_second
    if abs(duration_s - embedding_s) > tolerance_s:
        raise RecordSetError(
            f"duplex episode {session_id}: unit {unit_index} fed {sample_count} samples "
            f"({duration_s:.4f} s) but pools to {num_audio_tokens} embeddings ({embedding_s:.4f} s); "
            f"the two clocks may differ by at most one embedding ({tolerance_s:.4f} s)"
        )


def _validate_ref_audio(ref_audio: DuplexRefAudio, layout: DuplexReplayLayout, *, session_id: str) -> None:
    """Fail when the reference clip cannot be spliced into its context placeholders."""
    if ref_audio.pcm is None or ref_audio.pcm.ndim != 1 or ref_audio.pcm.size == 0:
        raise RecordSetError(f"duplex episode {session_id}: the embedded reference clip carries no mono PCM")
    if int(ref_audio.sample_rate) != layout.sample_rate_hz:
        raise RecordSetError(
            f"duplex episode {session_id}: the reference clip is at {ref_audio.sample_rate} Hz "
            f"but the stream runs at {layout.sample_rate_hz} Hz"
        )
    rows = layout.audio_tokens_for_samples(ref_audio.pcm.size)
    if rows != ref_audio.num_audio_tokens:
        raise RecordSetError(
            f"duplex episode {session_id}: the reference clip pools to {rows} audio embeddings for "
            f"{ref_audio.pcm.size} samples but declares {ref_audio.num_audio_tokens}; "
            "the context placeholders would not match the tower output"
        )


def build_replay(
    trajectory: DuplexTrajectory,
    layout: DuplexReplayLayout,
    *,
    instructions: str | None = None,
    ref_audio: DuplexRefAudio | None = None,
    model_path: str | None = None,
    pg_tokens: str = "control",
) -> DuplexReplay:
    """Rebuild the engine's unit-window sequence for one trajectory.

    Args:
        trajectory: The assembled episode.
        layout: The model's engine layout (framing tokens, context encoding,
            audio geometry, reference-clip resolution).
        instructions: The session's system-prompt text (must equal the value
            the rollout driver opened the session with); the layout substitutes
            its default on a falsy value, as the engine does, and the replay
            records the effective text.
        ref_audio: The reference block the engine embedded. ``None`` defers to
            ``model_path`` through the layout; when the layout bundles no
            default the replay carries no reference block.
        model_path: The checkpoint the engine resolved the bundled reference
            clip from.
        pg_tokens: ``control`` (default) puts policy-gradient credit only on
            the layout's decision tokens. ``all`` keeps every sampled action
            token inside the scored window. The KL term is unaffected either way.

    Returns:
        The replay with prompt/response ids, the validity mask over the
        response, the policy-gradient gate ``pg_mask``, explicit audio bounds,
        the per-unit PCM stream, and the layout's framing (``instructions``,
        ``sample_rate_hz``, ``unit_samples``).

    Raises:
        RecordSetError: On an unknown ``pg_tokens``, a reference clip that
            cannot be spliced into its context, or any layout disagreement
            between the trajectory's action stream and its unit windows.
    """
    modes = ("control", "all")
    if pg_tokens not in modes:
        raise RecordSetError(f"duplex pg_tokens must be one of {modes}, got {pg_tokens!r}")
    if ref_audio is None and model_path is not None:
        ref_audio = layout.resolve_default_ref_audio(model_path)
    if ref_audio is not None:
        _validate_ref_audio(ref_audio, layout, session_id=trajectory.session_id)
    context = layout.context_layout(
        instructions,
        ref_audio_rows=ref_audio.num_audio_tokens if ref_audio is not None else None,
    )
    if len(context.reference_ids) != (ref_audio.num_audio_tokens if ref_audio is not None else 0):
        raise RecordSetError(
            f"duplex episode {trajectory.session_id}: the session context reserves "
            f"{len(context.reference_ids)} reference placeholders but the clip pools to "
            f"{ref_audio.num_audio_tokens if ref_audio is not None else 0} audio embeddings"
        )
    prompt_ids = context.prefix_ids + context.reference_ids + context.suffix_ids
    prompt_length = len(prompt_ids)
    response_ids: list[int] = []
    response_mask: list[int] = []
    pg_mask: list[int] = []
    response_logprobs: list[float] = []
    audio_bounds: list[list[int]] = []
    event_start_s, event_end_s = _policy_gradient_event_window_s(trajectory.event)
    if context.reference_ids:
        # The reference block's placeholder run is the first span the tower splices into.
        audio_bounds.append([len(context.prefix_ids), len(context.prefix_ids) + len(context.reference_ids)])
    unit_layouts: list[DuplexUnitLayout] = []
    unit_pcm: list[np.ndarray] = []
    decision_ids = layout.decision_token_ids() if pg_tokens == "control" else None
    decisions = trajectory.unit_decisions(silence_token_ids=layout.silence_token_ids())
    client_chunks = iter(trajectory.client_audio_chunks)
    # The audio clock accumulates an integer embedding count and divides once:
    # summing per-unit float durations drifts (0.2 + 0.2 + 0.2 -> 0.6000000000000001)
    # and would push a unit that ends exactly at a window edge into it.
    audio_cursor_embeddings = 0
    # The flat stream interleaves re-emitted restatements; the unit windows
    # consume only the non-reemitted actions, in order.
    flat_actions = iter(
        [
            (token_id, mask, logprob)
            for token_id, mask, logprob, kind in zip(
                trajectory.token_ids,
                trajectory.action_mask,
                trajectory.logprobs,
                trajectory.action_kinds,
                strict=True,
            )
            if kind != ACTION_REEMIT
        ]
    )

    for decision in decisions:
        if decision.origin == ORIGIN_ENGINE:
            pcm = np.zeros(layout.unit_samples, dtype=np.float32)
        else:
            pcm = next(client_chunks)
        num_audio_tokens = layout.audio_tokens_for_samples(pcm.size)
        if num_audio_tokens <= 0:
            raise RecordSetError(
                f"duplex episode {trajectory.session_id}: unit {decision.unit_index} carries no audio embeddings"
            )
        _check_audio_clock(
            pcm.size,
            layout.sample_rate_hz,
            num_audio_tokens,
            audio_embeddings_per_second=layout.audio_embeddings_per_second,
            session_id=trajectory.session_id,
            unit_index=decision.unit_index,
        )
        audio_clock_s = audio_cursor_embeddings / layout.audio_embeddings_per_second
        audio_clock_end_s = (audio_cursor_embeddings + num_audio_tokens) / layout.audio_embeddings_per_second
        audio_cursor_embeddings += num_audio_tokens
        response_ids.append(layout.unit_token_id)
        audio_start = prompt_length + len(response_ids)
        response_ids.extend([layout.audio_placeholder_token_id] * num_audio_tokens)
        audio_bounds.append([audio_start, audio_start + num_audio_tokens])
        action_position = len(response_ids)
        outside_window = event_start_s is not None and (
            audio_clock_end_s <= event_start_s or (event_end_s is not None and audio_clock_s >= event_end_s)
        )
        # The unit opener and its audio placeholders are structural context, never loss positions.
        response_mask.extend([0] * (1 + num_audio_tokens))
        pg_mask.extend([0] * (1 + num_audio_tokens))
        response_logprobs.extend([0.0] * (1 + num_audio_tokens))
        # One unit block per record, holding all of its action tokens.
        for token_id in decision.action_token_ids:
            flat_token_id, action_mask_value, action_logprob = next(flat_actions)
            if flat_token_id != token_id:
                raise RecordSetError(
                    f"duplex episode {trajectory.session_id}: unit {decision.unit_index}'s action token "
                    f"{token_id} disagrees with the flat stream token {flat_token_id}"
                )
            response_ids.append(token_id)
            response_mask.append(action_mask_value)
            is_decision = decision_ids is None or token_id in decision_ids
            pg_mask.append(action_mask_value if is_decision and not outside_window else 0)
            response_logprobs.append(action_logprob if action_mask_value else 0.0)
        response_ids.append(layout.unit_end_token_id)
        response_mask.append(0)
        pg_mask.append(0)
        response_logprobs.append(0.0)
        unit_pcm.append(pcm)
        unit_layouts.append(
            DuplexUnitLayout(
                unit_index=decision.unit_index,
                origin=decision.origin,
                audio_span=(audio_start, audio_start + num_audio_tokens),
                action_position=action_position,
                num_audio_tokens=num_audio_tokens,
                speaking=decision.speaking,
                time_s=decision.time_s,
                audio_start_s=audio_clock_s,
                audio_end_s=audio_clock_end_s,
                action_positions=tuple(range(action_position, action_position + len(decision.action_token_ids))),
                action_token_ids=decision.action_token_ids,
            )
        )
    if any(True for _ in flat_actions):
        raise RecordSetError(
            f"duplex episode {trajectory.session_id}: the flat action stream carries more action tokens than "
            "the unit windows; the trajectory columns disagree"
        )
    sampling_params = tuple(params for record_set in trajectory.record_sets for params in record_set.sampling_params)
    model_extension = trajectory.record_sets[-1].model if trajectory.record_sets else {}
    return DuplexReplay(
        session_id=trajectory.session_id,
        seed=trajectory.seed,
        prompt_ids=prompt_ids,
        response_ids=response_ids,
        response_mask=response_mask,
        pg_mask=pg_mask,
        audio_bounds=audio_bounds,
        unit_layouts=unit_layouts,
        unit_pcm=unit_pcm,
        response_logprobs=response_logprobs,
        event={
            "axis": trajectory.event.axis,
            "pause_window_s": trajectory.event.pause_window_s,
            "user_turn_end_s": trajectory.event.user_turn_end_s,
            "interrupt_speech_onset_s": trajectory.event.interrupt_speech_onset_s,
            "interrupt_speech_end_s": trajectory.event.interrupt_speech_end_s,
            "provenance": dict(trajectory.event.provenance),
        },
        status=trajectory.status,
        model_extension=model_extension,
        sampling_params=sampling_params,
        instructions=context.instructions,
        sample_rate_hz=layout.sample_rate_hz,
        unit_samples=layout.unit_samples,
        ref_audio=ref_audio,
    )


def _policy_gradient_event_window_s(event: DuplexEpisodeEvent) -> tuple[float | None, float | None]:
    """The scored window ``(start, end)`` on the axes that gate action tokens, else ``(None, None)``.

    ``end`` is ``None`` when the axis scores everything after the start.
    """
    if event.axis == AXIS_PAUSE:
        return float(event.pause_window_s[0]), float(event.pause_window_s[1])
    if event.axis == AXIS_INTERRUPTION:
        return float(event.interrupt_speech_onset_s), None
    return None, None
