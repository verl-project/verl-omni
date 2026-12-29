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
"""CPU tests for the duplex agent loop: episode -> run spec -> trajectory -> AgentLoopOutput.

Everything below the Ray boundary is real (framing validation, run-spec
lifting, trajectory assembly, re-anchoring, the drop classifier); the rollout
server is a fake with the engine contract's shapes, and the replay build runs
through a neutral fixture adapter (8 kHz audio, one-second units, ten audio
embeddings per second) that maps the trajectory onto the policy sequence the
way a real adapter does.
"""

from __future__ import annotations

import dataclasses
import json
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from tests.utils.duplex._duplex_fixtures import listening_then_speaking_wires
from verl_omni.agent_loop.omni_duplex_agent_loop import OmniDuplexAgentLoop, dump_duplex_replay, duplex_run_spec
from verl_omni.pipelines.model_base import OmniRolloutPipelineBase
from verl_omni.utils.duplex.records import ACTION_REEMIT
from verl_omni.utils.duplex.replay_payload import DUPLEX_REPLAY_KEY, DuplexRefAudio, DuplexReplay, DuplexUnitLayout
from verl_omni.utils.duplex.trajectory import trajectory_audio_intervals
from verl_omni.workers.rollout.vllm_rollout.vllm_omni_duplex_strategy import DuplexEpisodeError

SAMPLE_RATE_HZ = 8000
UNIT_SAMPLES = 8000
_FIXTURE_LIST_TOKEN = 151664


@OmniRolloutPipelineBase.register("fixture_duplex")
class FixtureDuplexAdapter(OmniRolloutPipelineBase):
    """Declares a duplex audio geometry and builds a replay from the trajectory alone."""

    duplex_rollout_supported = True
    duplex_sample_rate_hz = SAMPLE_RATE_HZ
    duplex_unit_samples = UNIT_SAMPLES
    duplex_audio_embeddings_per_second = 10.0

    @classmethod
    def duplex_audio_tokens_for_samples(cls, sample_count: int) -> int:
        return sample_count // 800

    @classmethod
    def duplex_session_config(cls, model_path: str | None, instructions: str | None = None) -> dict[str, Any]:
        # The fixture plugin honours session instructions, so the adapter forwards them.
        return {"extra_body": {"fixture_option": model_path or "unset"}, "instructions": instructions or ""}

    @classmethod
    def build_duplex_replay(cls, trajectory, *, processor, instructions, model_path, pg_tokens) -> DuplexReplay:
        intervals = trajectory_audio_intervals(
            trajectory,
            unit_samples=cls.duplex_unit_samples,
            audio_tokens_for_samples=cls.duplex_audio_tokens_for_samples,
            audio_embeddings_per_second=cls.duplex_audio_embeddings_per_second,
        )
        decisions = trajectory.unit_decisions(silence_token_ids=frozenset())
        client_chunks = iter(trajectory.client_audio_chunks)
        layouts: list[DuplexUnitLayout] = []
        position = 0
        for record_set in trajectory.record_sets:
            for record in record_set.records():
                count = len(record.actions)
                if any(action.action_kind != ACTION_REEMIT for action in record.actions):
                    decision = decisions[len(layouts)]
                    start_s, end_s = intervals[len(layouts)]
                    samples = UNIT_SAMPLES if decision.origin == "engine" else next(client_chunks).size
                    layouts.append(
                        DuplexUnitLayout(
                            unit_index=record.unit_index,
                            origin=record.input_chunk.origin,
                            audio_span=(position, position + count),
                            action_position=position,
                            num_audio_tokens=cls.duplex_audio_tokens_for_samples(samples),
                            speaking=decision.speaking,
                            time_s=decision.time_s,
                            audio_start_s=start_s,
                            audio_end_s=end_s,
                            action_positions=tuple(range(position, position + count)),
                            action_token_ids=tuple(action.token_id for action in record.actions),
                        )
                    )
                position += count
        response_mask = list(trajectory.action_mask)
        if pg_tokens == "all":
            pg_mask = list(response_mask)
        else:
            gate = {layout.action_position for layout in layouts}
            pg_mask = [mask if index in gate else 0 for index, mask in enumerate(response_mask)]
        return DuplexReplay(
            session_id=trajectory.session_id,
            seed=trajectory.seed,
            prompt_ids=[1, 2, 3],
            response_ids=list(trajectory.token_ids),
            response_mask=response_mask,
            pg_mask=pg_mask,
            audio_bounds=[list(layout.audio_span) for layout in layouts],
            unit_layouts=layouts,
            unit_pcm=[np.zeros(1, dtype=np.float32) for _ in layouts],
            response_logprobs=[logprob or 0.0 for logprob in trajectory.logprobs],
            event=dataclasses.asdict(trajectory.event),
            status=trajectory.status,
            model_extension={"fixture": {}},
            sampling_params=(),
            instructions=instructions,
            sample_rate_hz=cls.duplex_sample_rate_hz,
            unit_samples=cls.duplex_unit_samples,
        )

    @classmethod
    def postprocess_agent_loop_output(cls, output, *, tokenizer, response_length: int):
        payload = output.extra_fields.get("duplex_replay_payload")
        if not isinstance(payload, DuplexReplay):
            raise TypeError(f"duplex replay payload must be a DuplexReplay, got {type(payload).__name__}.")
        if payload.response_ids:
            output.prompt_ids = list(payload.prompt_ids)
            output.response_ids = list(payload.response_ids)
            output.response_mask = list(payload.response_mask)
        else:
            # An empty response cannot hold the reward write: one masked token keeps the slot.
            output.prompt_ids = list(payload.prompt_ids) or [0]
            output.response_ids = [0]
            output.response_mask = [0]
            if not output.extra_fields.get("advantage_mask"):
                output.extra_fields["advantage_mask"] = [0]
        output.extra_fields[DUPLEX_REPLAY_KEY] = payload.to_extra_fields(include_pcm=False)
        del output.extra_fields["duplex_replay_payload"]
        return output


@pytest.fixture(autouse=True)
def fixture_registry(monkeypatch):
    monkeypatch.setattr(OmniRolloutPipelineBase, "_registry", {"fixture_duplex": FixtureDuplexAdapter})


class _Remote:
    """Ray actor-method stand-in: the loop calls ``method.remote(...)``."""

    def __init__(self, fn):
        self._fn = fn

    async def remote(self, *args, **kwargs):
        return await self._fn(*args, **kwargs)


class _FakeRolloutServer:
    def __init__(self, result: dict[str, Any], *, failures: int = 0, script: list[dict[str, Any]] | None = None):
        self._result = result
        self._failures = failures
        self._script = list(script) if script is not None else None
        self.episodes: list[dict[str, Any]] = []
        self.run_duplex_episode = _Remote(self._run_duplex_episode)

    async def _run_duplex_episode(self, run_spec):
        self.episodes.append(run_spec)
        if self._script is not None:
            return self._script.pop(0)
        if len(self.episodes) <= self._failures:
            raise DuplexEpisodeError("fake engine failure")
        return self._result


class _Router:
    def __init__(self, server: _FakeRolloutServer):
        self.acquired: list[str] = []
        self.released_count = 0
        self.acquire_server = _Remote(self._acquire)
        self.release_server = _Remote(self._release)
        self._server = server

    async def _acquire(self, request_id: str):
        self.acquired.append(request_id)
        return "server-0", self._server

    async def _release(self, server_id: str, request_id: str | None = None):
        self.released_count += 1


def _loop(
    server_result: dict[str, Any],
    *,
    response_length: int = 256,
    failures: int = 0,
    model_path: str | None = None,
    script: list[dict[str, Any]] | None = None,
    pg_tokens: str | None = None,
) -> tuple[OmniDuplexAgentLoop, _FakeRolloutServer]:
    server = _FakeRolloutServer(server_result, failures=failures, script=script)
    vllm_kwargs: dict[str, Any] = {"pipeline_name": "fixture_duplex"}
    if pg_tokens is not None:
        vllm_kwargs["duplex_pg_tokens"] = pg_tokens
    router = _Router(server)
    loop = OmniDuplexAgentLoop.__new__(OmniDuplexAgentLoop)
    # Bind only the attributes the duplex loop consumes: AgentLoopBase.__init__
    # builds a continuous-token builder that needs a real tokenizer.
    loop.config = SimpleNamespace(actor_rollout_ref=SimpleNamespace(model=SimpleNamespace(path=model_path)))
    loop.rollout_config = SimpleNamespace(engine_kwargs={"vllm_omni": vllm_kwargs}, response_length=response_length)
    loop.server_manager = SimpleNamespace(_load_balancer=router)
    loop.tokenizer = None
    loop.processor = object()
    loop.rollout_adapter = OmniDuplexAgentLoop._resolve_rollout_adapter(loop.rollout_config)
    return loop, server


def _server_result(session_id: str = "duplex-abc", *, engine_silence_units: int = 0) -> dict[str, Any]:
    return {
        "episode_id": "ep-1",
        "session_id": session_id,
        "status": "completed",
        "record_sets": listening_then_speaking_wires(session_id=session_id, engine_silence_units=engine_silence_units),
        "event": {"axis": "turn", "user_turn_end_s": 2.0},
        "client_chunks": [np.zeros(UNIT_SAMPLES, dtype=np.float32) for _ in range(4)],
        "speech_chunk_start_index": None,
        "speech_chunk_end_index": None,
    }


def _episode(axis: str = "turn") -> dict[str, Any]:
    event: dict[str, Any] = {"axis": axis}
    if axis == "turn":
        event["user_turn_end_s"] = 2.0
    else:
        event.update(interrupt_speech_onset_s=1.0, interrupt_speech_end_s=3.0)
    return {
        "episode_id": "ep-1",
        "axis": axis,
        "event": event,
        "chunks": [{"pcm": np.zeros(UNIT_SAMPLES, dtype=np.float32), "is_speech": True} for _ in range(4)],
        "instructions": None,
        "sample_rate_hz": SAMPLE_RATE_HZ,
        "unit_samples": UNIT_SAMPLES,
    }


def _short_capture() -> dict[str, Any]:
    result = _server_result()
    result["record_sets"] = listening_then_speaking_wires(listen_units=1, speak_units=0)
    return result


def test_run_spec_carries_the_adapter_s_framing_and_session_config():
    run_spec = duplex_run_spec(
        _episode("interruption"),
        seed=3,
        sampling_params={"temperature": 0.7},
        adapter=FixtureDuplexAdapter,
        model_path="/m",
        instructions="",
    )
    assert run_spec["sample_rate_hz"] == SAMPLE_RATE_HZ and run_spec["unit_samples"] == UNIT_SAMPLES
    assert run_spec["session_config"] == {"extra_body": {"fixture_option": "/m"}, "instructions": ""}
    assert run_spec["inject"] == {"delay_s": 0.6, "tail_silence_chunks": 2}
    assert run_spec["tail_horizon_s"] == 8.0 and run_spec["speak_wait_horizon_s"] == 30.0
    assert run_spec["temperature"] == 0.7 and run_spec["top_p"] is None and run_spec["top_k"] is None
    assert "instructions" not in run_spec


@pytest.mark.parametrize(
    ("tail_silence_s", "expected"),
    [
        pytest.param(None, 2, id="default-2s"),
        pytest.param(2.0, 2, id="two-seconds"),
        pytest.param(0.25, 0, id="sub-unit"),
        pytest.param(0.5, 1, id="half-unit-rounds-up"),
        pytest.param(-1.0, "tail_silence_s", id="negative"),
    ],
)
def test_tail_silence_is_seconds_rounded_to_units(tail_silence_s, expected):
    # Seconds round to whole feed units; a negative knob is rejected outright.
    episode = _episode("interruption")
    if tail_silence_s is not None:
        episode["tail_silence_s"] = tail_silence_s
    if isinstance(expected, str):  # the rejected value's error names the knob
        with pytest.raises(ValueError, match=expected):
            duplex_run_spec(
                episode, seed=1, sampling_params={}, adapter=FixtureDuplexAdapter, model_path=None, instructions=""
            )
    else:
        run_spec = duplex_run_spec(
            episode, seed=1, sampling_params={}, adapter=FixtureDuplexAdapter, model_path=None, instructions=""
        )
        assert run_spec["inject"]["tail_silence_chunks"] == expected


def test_run_spec_lifts_a_lead_in_and_a_clip():
    episode = _episode("interruption")
    episode["inject_clip_chunks"] = [{"pcm": np.ones(UNIT_SAMPLES, dtype=np.float32), "is_speech": True}]
    run_spec = duplex_run_spec(
        episode, seed=1, sampling_params={}, adapter=FixtureDuplexAdapter, model_path=None, instructions=""
    )
    assert run_spec["lead_in_chunks"] == episode["chunks"] and run_spec["chunks"] == episode["inject_clip_chunks"]


@pytest.mark.parametrize("field", ["sample_rate_hz", "unit_samples"])
def test_episode_framing_must_match_the_adapter(field):
    episode = _episode()
    del episode[field]
    with pytest.raises(ValueError, match=f"does not carry {field}"):
        duplex_run_spec(
            episode, seed=1, sampling_params={}, adapter=FixtureDuplexAdapter, model_path=None, instructions=""
        )
    episode[field] = getattr(FixtureDuplexAdapter, f"duplex_{field}") * 2
    with pytest.raises(ValueError, match=f"{field}=.*does not match"):
        duplex_run_spec(
            episode, seed=1, sampling_params={}, adapter=FixtureDuplexAdapter, model_path=None, instructions=""
        )


def test_run_spec_rejects_episodes_without_chunks_or_with_malformed_chunks():
    episode = _episode()
    episode["chunks"] = []
    with pytest.raises(ValueError, match="no audio chunks"):
        duplex_run_spec(
            episode, seed=1, sampling_params={}, adapter=FixtureDuplexAdapter, model_path=None, instructions=""
        )
    episode["chunks"] = [[0.0] * UNIT_SAMPLES]
    with pytest.raises(ValueError, match="must be"):
        duplex_run_spec(
            episode, seed=1, sampling_params={}, adapter=FixtureDuplexAdapter, model_path=None, instructions=""
        )


@pytest.mark.parametrize("event", [{}, {"axis": "bogus"}, {"axis": "pause"}])
def test_run_spec_rejects_an_invalid_event_annotation(event):
    # The event is validated where the run spec is built, so a bad row never opens a session.
    with pytest.raises(ValueError):
        duplex_run_spec(
            {**_episode(), "event": event},
            seed=1,
            sampling_params={},
            adapter=FixtureDuplexAdapter,
            model_path=None,
            instructions="",
        )


@pytest.mark.parametrize(
    ("row_axis", "event_axis"),
    [("turn", "interruption"), ("interruption", "turn")],
)
@pytest.mark.asyncio
async def test_run_spec_refuses_a_row_axis_that_disagrees_with_its_event(row_axis, event_axis):
    # The driver keys injection on the row's axis and the assembly and scoring on the
    # event's: a mismatch would inject and grade different episodes. Refused first.
    episode = {**_episode(event_axis), "axis": row_axis}
    with pytest.raises(ValueError, match=f"axis {row_axis!r} disagrees with its event annotation's axis"):
        duplex_run_spec(
            episode, seed=1, sampling_params={}, adapter=FixtureDuplexAdapter, model_path=None, instructions=""
        )
    loop, server = _loop(_server_result())
    with pytest.raises(ValueError, match="disagrees with its event annotation"):
        await loop.run({}, duplex_episode=episode, duplex_seed=1)
    assert server.episodes == [] and loop.server_manager._load_balancer.acquired == []  # no server acquired


@pytest.mark.parametrize(
    ("knob", "value"),
    [
        *[("tail_horizon_s", value) for value in (float("inf"), float("-inf"), float("nan"), -1.0)],
        ("speak_wait_horizon_s", float("inf")),
        ("speak_wait_horizon_s", -1.0),
        ("inject_delay_s", float("inf")),
        ("inject_delay_s", -0.5),
        ("tail_silence_s", float("inf")),
    ],
    ids=[
        "tail-inf",
        "tail-neg-inf",
        "tail-nan",
        "tail-negative",
        "wait-inf",
        "wait-negative",
        "delay-inf",
        "delay-negative",
        "silence-inf",
    ],
)
@pytest.mark.asyncio
async def test_run_spec_refuses_non_finite_or_negative_time_knobs_before_acquiring_a_server(knob, value):
    # An infinite tail or wait would hold the session and its open slot forever (the
    # admission timeout covers admission only); a negative one starves the wait.
    episode = {**_episode("interruption"), knob: value}
    with pytest.raises(ValueError, match=f"{knob} must be a finite number of seconds >= 0"):
        duplex_run_spec(
            episode, seed=1, sampling_params={}, adapter=FixtureDuplexAdapter, model_path=None, instructions=""
        )
    loop, server = _loop(_server_result())
    with pytest.raises(ValueError, match=knob):
        await loop.run({}, duplex_episode=episode, duplex_seed=1)
    assert server.episodes == [] and loop.server_manager._load_balancer.acquired == []


@pytest.mark.parametrize(
    "undeclared",
    [
        pytest.param({"duplex_sample_rate_hz": None}, id="sample-rate"),
        pytest.param({"duplex_unit_samples": None}, id="unit-samples"),
        pytest.param({"duplex_audio_embeddings_per_second": None}, id="embeddings-per-second"),
        pytest.param(
            {
                "duplex_audio_tokens_for_samples": classmethod(
                    OmniRolloutPipelineBase.duplex_audio_tokens_for_samples.__func__
                )
            },
            id="token-mapping",
        ),
    ],
)
def test_resolve_adapter_refuses_undeclared_framing(monkeypatch, undeclared):
    class Partial(FixtureDuplexAdapter):
        pass

    for name, value in undeclared.items():
        monkeypatch.setattr(Partial, name, value, raising=False)
    monkeypatch.setattr(OmniRolloutPipelineBase, "_registry", {"fixture_duplex": Partial})
    config = SimpleNamespace(engine_kwargs={"vllm_omni": {"pipeline_name": "fixture_duplex"}})
    with pytest.raises(ValueError, match="framing; undeclared"):
        OmniDuplexAgentLoop._resolve_rollout_adapter(config)


def test_resolve_adapter_refuses_non_duplex_pipelines(monkeypatch):
    class TextOnly(FixtureDuplexAdapter):
        duplex_rollout_supported = False

    monkeypatch.setattr(OmniRolloutPipelineBase, "_registry", {"fixture_duplex": TextOnly})
    config = SimpleNamespace(engine_kwargs={"vllm_omni": {"pipeline_name": "fixture_duplex"}})
    with pytest.raises(ValueError, match="duplex_rollout_supported=True"):
        OmniDuplexAgentLoop._resolve_rollout_adapter(config)
    with pytest.raises(ValueError, match="duplex_rollout_supported=True"):
        OmniDuplexAgentLoop._resolve_rollout_adapter(
            SimpleNamespace(engine_kwargs={"vllm_omni": {"pipeline_name": "missing"}})
        )
    with pytest.raises(ValueError, match="pipeline_name"):
        OmniDuplexAgentLoop._resolve_rollout_adapter(SimpleNamespace(engine_kwargs={}))


@pytest.mark.asyncio
async def test_run_maps_one_episode_onto_the_policy_sequence():
    loop, server = _loop(_server_result())
    output = await loop.run({"temperature": 0.7}, duplex_episode=_episode(), duplex_seed=11, global_steps=4)
    assert output.prompt_ids == [1, 2, 3]
    # Two listen units (two tokens each) and two spoken units (four tokens each).
    assert len(output.response_ids) == 2 * 2 + 2 * 4
    assert len(output.response_mask) == len(output.response_ids)
    assert sum(output.response_mask) == 8  # every sampled action token
    # Engine-captured logprobs stay inside the replay payload — the output
    # column stays unset so verl cannot mix them with old_log_probs.
    assert output.response_logprobs is None
    payload = output.extra_fields[DUPLEX_REPLAY_KEY]
    assert payload["response_logprobs"] and "unit_pcm" not in payload
    assert "duplex_replay_payload" not in output.extra_fields
    assert (payload["sample_rate_hz"], payload["unit_samples"], payload["instructions"]) == (
        SAMPLE_RATE_HZ,
        UNIT_SAMPLES,
        "",
    )
    # Off-policy staleness tags verl's _compute_metrics int-casts.
    assert output.extra_fields["min_global_steps"] == 4 and output.extra_fields["max_global_steps"] == 4
    assert output.extra_fields["reward_extra_info"] == {"duplex_episode_failed": 0.0, "duplex_pacing_corrupted": 0.0}
    # The trainer's advantage-gate columns. A turn episode is not window-gated,
    # and the default control gate keeps the decisions, not the content tokens.
    assert output.extra_fields["advantage_mask"] == payload["pg_mask"]
    assert sum(output.extra_fields["advantage_mask"]) == 4 < sum(output.response_mask)
    assert output.extra_fields["advantage_exclude"] is False
    (run_spec,) = server.episodes
    assert 0 <= run_spec["seed"] < 2**63  # uuid-mixed from the dataset seed (group diversity)
    assert len(run_spec["chunks"]) == 4 and run_spec["temperature"] == 0.7
    assert "instructions" not in run_spec
    assert loop.server_manager._load_balancer.released_count == 1  # the lease returned


@pytest.mark.asyncio
async def test_run_lifts_interruption_injection_into_the_run_spec():
    loop, server = _loop(_server_result())
    episode = _episode("interruption")
    episode["inject_delay_s"] = 0.4
    episode["tail_silence_s"] = 3.0
    await loop.run({}, duplex_episode=episode, duplex_seed=3)
    (run_spec,) = server.episodes
    assert run_spec["inject"] == {"delay_s": 0.4, "tail_silence_chunks": 3}
    assert run_spec["speak_wait_horizon_s"] == pytest.approx(30.0)


@pytest.mark.asyncio
async def test_run_passes_the_row_s_instructions_through():
    loop, server = _loop(_server_result())
    episode = {**_episode(), "instructions": "Be terse."}
    output = await loop.run({}, duplex_episode=episode, duplex_seed=1)
    assert output.extra_fields[DUPLEX_REPLAY_KEY]["instructions"] == "Be terse."
    # Parity: the session was opened with the same text the replay carries.
    assert server.episodes[0]["session_config"]["instructions"] == "Be terse."


@pytest.mark.asyncio
async def test_run_rejects_non_string_instructions_before_any_session():
    loop, server = _loop(_server_result())
    with pytest.raises(TypeError, match="instructions must be a string"):
        await loop.run({}, duplex_episode={**_episode(), "instructions": 7}, duplex_seed=1)
    assert server.episodes == []


@pytest.mark.asyncio
async def test_run_rejects_samples_without_the_episode_column():
    loop, _ = _loop(_server_result())
    with pytest.raises(TypeError, match="duplex_episode"):
        await loop.run({})


@pytest.mark.asyncio
async def test_misaligned_trajectory_fails_the_episode():
    result = _server_result()
    result["client_chunks"] = [np.zeros(UNIT_SAMPLES, dtype=np.float32) for _ in range(3)]  # one short
    loop, server = _loop(result)
    with pytest.raises(ValueError, match="client chunks"):
        await loop.run({}, duplex_episode=_episode(), duplex_seed=7)
    assert len(server.episodes) == 1  # a contract error is not re-driven


@pytest.mark.asyncio
async def test_overlong_episode_fails_loudly_not_with_attributeerror():
    loop, _ = _loop(_server_result(), response_length=5)
    with pytest.raises(ValueError, match="exceeding response_length=5"):
        await loop.run({}, duplex_episode=_episode(), duplex_seed=1, global_steps=2)


@pytest.mark.asyncio
async def test_partial_capture_is_re_driven_once():
    good = _server_result()
    loop, server = _loop(good, script=[_short_capture(), good])
    output = await loop.run({}, duplex_episode=_episode(), duplex_seed=11)
    assert output.response_ids
    assert len(server.episodes) == 2
    assert output.extra_fields["advantage_exclude"] is False
    assert loop.server_manager._load_balancer.released_count == 1


@pytest.mark.asyncio
async def test_partial_capture_twice_is_a_mask_zero_episode():
    short = _short_capture()
    loop, server = _loop(short, script=[short, short])
    output = await loop.run({}, duplex_episode=_episode(), duplex_seed=5)
    assert output.response_ids == [0] and output.response_mask == [0]
    assert output.extra_fields["advantage_exclude"] is True
    assert len(server.episodes) == 2


@pytest.mark.asyncio
async def test_uncaptured_speech_tail_is_re_driven_once():
    # The driver's closing anchor names the close-flush tail the capture omitted:
    # a short capture (the tolerated one), re-driven like any other instead of
    # surfacing as a permanent contract error.
    tail_omitted = _server_result()
    tail_omitted["event"] = {"axis": "interruption", "interrupt_speech_onset_s": 1.0, "interrupt_speech_end_s": 3.0}
    tail_omitted["client_chunks"] = [np.zeros(UNIT_SAMPLES, dtype=np.float32) for _ in range(5)]
    tail_omitted["speech_chunk_start_index"] = 3
    tail_omitted["speech_chunk_end_index"] = 5  # the fifth fed chunk; the records carry four client units
    captured = {**_server_result(), "event": dict(tail_omitted["event"])}
    captured["speech_chunk_start_index"] = 3
    captured["speech_chunk_end_index"] = 4
    loop, server = _loop(captured, script=[tail_omitted, captured])
    output = await loop.run({}, duplex_episode=_episode("interruption"), duplex_seed=11)
    assert output.response_ids and output.extra_fields["advantage_exclude"] is False
    assert len(server.episodes) == 2  # the original drive plus the retry
    assert loop.server_manager._load_balancer.released_count == 1


@pytest.mark.asyncio
async def test_all_pg_tokens_keeps_every_sampled_token_on_a_turn_episode():
    loop, _ = _loop(_server_result(), pg_tokens="all")
    output = await loop.run({}, duplex_episode=_episode(), duplex_seed=11)
    assert output.extra_fields["advantage_mask"] == output.response_mask


@pytest.mark.asyncio
async def test_episode_failure_is_re_driven_with_a_fresh_seed():
    loop, server = _loop(_server_result(), failures=1)
    output = await loop.run({}, duplex_episode=_episode(), duplex_seed=11)
    assert output.prompt_ids  # the retry succeeded and mapped normally
    first, second = server.episodes
    assert first["seed"] != second["seed"]  # the re-drive mixes a fresh uuid
    assert loop.server_manager._load_balancer.released_count == 1  # one lease, held across the retry


@pytest.mark.asyncio
async def test_double_failure_is_a_degenerate_mask_zero_episode():
    loop, server = _loop(_server_result(), failures=2)
    output = await loop.run({}, duplex_episode=_episode(), duplex_seed=5, global_steps=9)
    # One masked token so the reward tensor can be written. The score is the axis floor.
    assert output.response_ids == [0] and output.response_mask == [0]
    assert output.reward_score == -1.0 and output.response_logprobs is None
    payload = output.extra_fields[DUPLEX_REPLAY_KEY]
    assert payload["unit_layouts"] == [] and payload["audio_bounds"] == [] and payload["status"] == "failed"
    # The degenerate payload is a complete replay payload: a reader never defaults these.
    assert payload["instructions"] == "" and payload["sample_rate_hz"] == SAMPLE_RATE_HZ
    assert payload["unit_samples"] == UNIT_SAMPLES
    assert output.extra_fields["reward_extra_info"] == {"duplex_episode_failed": 1.0, "duplex_pacing_corrupted": 0.0}
    # Built after the drive timer closed: the degenerate output carries the timing too.
    assert output.metrics.generate_sequences >= 0.0
    assert output.extra_fields["min_global_steps"] == 9 and output.extra_fields["max_global_steps"] == 9
    # Dropped episodes leave their group's baseline under an all-zero gate.
    assert output.extra_fields["advantage_mask"] == [0] and output.extra_fields["advantage_exclude"] is True
    assert len(server.episodes) == 2  # the original drive plus the retry
    assert loop.server_manager._load_balancer.released_count == 1


@pytest.mark.asyncio
async def test_degenerate_output_aligns_the_advantage_mask_with_the_adapter_s_placeholder(monkeypatch):
    original = FixtureDuplexAdapter.postprocess_agent_loop_output.__func__

    def three_tokens_without_padding(cls, output, *, tokenizer, response_length):
        output = original(cls, output, tokenizer=tokenizer, response_length=response_length)
        output.response_ids = [0, 0, 0]
        output.response_mask = [0, 0, 0]
        output.extra_fields["advantage_mask"] = []
        return output

    monkeypatch.setattr(
        FixtureDuplexAdapter, "postprocess_agent_loop_output", classmethod(three_tokens_without_padding)
    )
    loop, _ = _loop(_server_result(), failures=2)
    output = await loop.run({}, duplex_episode=_episode(), duplex_seed=5)
    # The loop, not the adapter, owns the alignment: one zero weight per placeholder position.
    assert output.extra_fields["advantage_mask"] == [0, 0, 0]


@pytest.mark.asyncio
async def test_degenerate_output_round_trips_through_the_replay_reader():
    loop, _ = _loop(_server_result(), failures=2)
    output = await loop.run({}, duplex_episode={**_episode(), "instructions": "Be terse."}, duplex_seed=5)
    replay = DuplexReplay.from_extra_fields(output.extra_fields[DUPLEX_REPLAY_KEY])
    assert replay.instructions == "Be terse." and replay.status == "failed"


@pytest.mark.asyncio
async def test_actor_model_path_rides_into_the_session_config():
    loop, server = _loop(_server_result(), model_path="/snapshots/actor")
    await loop.run({}, duplex_episode=_episode(), duplex_seed=3)
    assert server.episodes[0]["session_config"]["extra_body"]["fixture_option"] == "/snapshots/actor"


def test_pg_tokens_rejects_an_unknown_mode():
    loop, _ = _loop(_server_result(), pg_tokens="tokens")
    with pytest.raises(ValueError, match="duplex_pg_tokens"):
        loop._pg_tokens()


@pytest.mark.asyncio
async def test_interruption_anchors_are_rewritten_onto_the_unit_clock():
    # speech_chunk_start_index=2 / end_index=3: the second fed chunk opened the
    # interrupting speech and the third closed it; both anchors must follow
    # those client units' audio, not the corpus-relative mining values.
    result = _server_result()
    # Corpus-relative placeholders, far from the audio clock the anchors move onto.
    result["event"] = {"axis": "interruption", "interrupt_speech_onset_s": 99.0, "interrupt_speech_end_s": 100.0}
    result["speech_chunk_start_index"] = 2
    result["speech_chunk_end_index"] = 3
    loop, _ = _loop(result)
    output = await loop.run({}, duplex_episode=_episode("interruption"), duplex_seed=3)
    event = output.extra_fields[DUPLEX_REPLAY_KEY]["event"]
    # Four one-second client units: the second starts at 1.0 s, the third ends at 3.0 s.
    assert event["interrupt_speech_onset_s"] == pytest.approx(1.0)
    assert event["interrupt_speech_end_s"] == pytest.approx(3.0)


@pytest.mark.asyncio
async def test_out_of_range_interruption_anchor_fails():
    result = _server_result()
    result["event"] = {"axis": "interruption", "interrupt_speech_onset_s": 1.0, "interrupt_speech_end_s": 3.0}
    result["speech_chunk_start_index"] = 1
    result["speech_chunk_end_index"] = 99
    loop, server = _loop(result)
    with pytest.raises(ValueError, match="fed chunks"):
        await loop.run({}, duplex_episode=_episode("interruption"), duplex_seed=3)
    assert len(server.episodes) == 1  # a contract error is not re-driven
    result["speech_chunk_start_index"] = 0
    result["speech_chunk_end_index"] = 1
    loop, _ = _loop(result)
    with pytest.raises(ValueError, match="fed chunks"):
        await loop.run({}, duplex_episode=_episode("interruption"), duplex_seed=3)


@pytest.mark.asyncio
async def test_engine_silence_inside_the_scored_window_drops_the_episode():
    # The runtime injected a silent unit whose audio starts at t=2.0, inside the
    # turn window [2.0, 5.0): its timing is the runtime's, so the episode
    # degrades to the mask-0 output flagged as pacing-corrupted.
    loop, _ = _loop(_server_result(engine_silence_units=1))
    output = await loop.run({}, duplex_episode=_episode(), duplex_seed=3, global_steps=9)
    assert output.response_ids == [0] and output.response_mask == [0] and output.reward_score == -1.0
    assert output.extra_fields["reward_extra_info"] == {"duplex_episode_failed": 1.0, "duplex_pacing_corrupted": 1.0}
    payload = output.extra_fields[DUPLEX_REPLAY_KEY]
    assert payload["unit_layouts"] == [] and payload["status"] == "failed"
    assert output.extra_fields["min_global_steps"] == 9
    assert output.extra_fields["advantage_mask"] == [0] and output.extra_fields["advantage_exclude"] is True


@pytest.mark.asyncio
async def test_engine_silence_outside_the_scored_window_keeps_the_episode():
    # The same injected unit at t=2.0 with the turn ending at 4.0 (window
    # [4.0, 7.0)) leaves the episode scoreable: it replays, flagged 0.
    result = _server_result(engine_silence_units=1)
    result["event"] = {"axis": "turn", "user_turn_end_s": 4.0}
    loop, _ = _loop(result)
    output = await loop.run({}, duplex_episode=_episode(), duplex_seed=3)
    assert output.response_ids and output.reward_score is None
    assert output.extra_fields["reward_extra_info"] == {"duplex_episode_failed": 0.0, "duplex_pacing_corrupted": 0.0}
    engine_layouts = [
        layout for layout in output.extra_fields[DUPLEX_REPLAY_KEY]["unit_layouts"] if layout["origin"] == "engine"
    ]
    assert [(layout["time_s"], layout["audio_start_s"]) for layout in engine_layouts] == [(pytest.approx(2.0), 2.0)]


@pytest.mark.asyncio
async def test_group_members_get_distinct_session_seeds():
    # rollout.n copies share one dataset row; their sessions must not share
    # the seed or the group collapses to identical rollouts.
    loop, server = _loop(_server_result())
    await loop.run({}, duplex_episode=_episode(), duplex_seed=42)
    await loop.run({}, duplex_episode=_episode(), duplex_seed=42)
    first, second = server.episodes
    assert first["seed"] != second["seed"]
    assert (first["seed"] - 42 + 2**63) % 2**63 < 2**63  # derived from the dataset seed


def test_capture_retry_classifier():
    from verl_omni.agent_loop.omni_duplex_agent_loop import _capture_retryable
    from verl_omni.utils.duplex.records import PartialCaptureError, RecordSetError

    assert _capture_retryable(PartialCaptureError("short")) is True
    assert _capture_retryable(DuplexEpisodeError("engine failure")) is True
    assert _capture_retryable(ConnectionError("transport")) is True
    assert _capture_retryable(RecordSetError("contract")) is False
    assert _capture_retryable(ValueError("anchor outside the fed chunks")) is False


class _InstructionsDroppingAdapter(FixtureDuplexAdapter):
    """An adapter whose plugin ignores session instructions: it forwards none."""

    @classmethod
    def duplex_session_config(cls, model_path: str | None, instructions: str | None = None) -> dict[str, Any]:
        return {"extra_body": {"fixture_option": model_path or "unset"}}


@pytest.mark.asyncio
async def test_run_refuses_instructions_the_adapter_does_not_pass_on(monkeypatch):
    # Replay would carry the row's text while the session ran the plugin default: not a
    # trainable episode, and the refusal comes before any session opens.
    monkeypatch.setattr(OmniRolloutPipelineBase, "_registry", {"fixture_duplex": _InstructionsDroppingAdapter})
    loop, server = _loop(_server_result())
    with pytest.raises(ValueError, match="does not pass them to the session"):
        await loop.run({}, duplex_episode={**_episode(), "instructions": "Be terse."}, duplex_seed=1)
    assert server.episodes == []
    # Without instructions on the row the same adapter drives normally.
    output = await loop.run({}, duplex_episode=_episode(), duplex_seed=1)
    assert output.extra_fields["reward_extra_info"] == {"duplex_episode_failed": 0.0, "duplex_pacing_corrupted": 0.0}


@pytest.mark.parametrize("pcm", [["not-a-number"], [[]], []], ids=["text", "2d", "empty"])
def test_run_spec_rejects_a_chunk_whose_pcm_is_not_a_non_empty_1d_array(pcm):
    episode = {**_episode(), "chunks": [{"pcm": pcm, "is_speech": True}]}
    with pytest.raises(ValueError, match="chunk pcm must be"):
        duplex_run_spec(
            episode, seed=1, sampling_params={}, adapter=FixtureDuplexAdapter, model_path=None, instructions=""
        )


def test_dump_strips_every_audio_array_from_the_dumped_payload(tmp_path, monkeypatch):
    monkeypatch.setenv("VERL_OMNI_DUPLEX_REPLAY_DUMP_DIR", str(tmp_path))
    replay = DuplexReplay(
        session_id="duplex-abc",
        seed=7,
        prompt_ids=[1],
        response_ids=[_FIXTURE_LIST_TOKEN],
        response_mask=[1],
        pg_mask=[0],
        audio_bounds=[[0, 1]],
        unit_layouts=[
            DuplexUnitLayout(
                unit_index=0,
                origin="client",
                audio_span=(0, 1),
                action_position=1,
                num_audio_tokens=1,
                speaking=False,
                time_s=0.0,
                audio_start_s=0.0,
                audio_end_s=1.0,
                action_positions=(1,),
                action_token_ids=(_FIXTURE_LIST_TOKEN,),
            )
        ],
        unit_pcm=[np.ones(4, dtype=np.float32)],
        unit_mels=[np.ones((1, 4, 8), dtype=np.float32)],
        unit_mel_lens=[4],
        response_logprobs=[-0.1],
        event={"axis": "turn", "user_turn_end_s": 2.0},
        status="completed",
        model_extension={},
        sampling_params=(),
        instructions="",
        sample_rate_hz=8000,
        unit_samples=8000,
        ref_audio=DuplexRefAudio(pcm=np.ones(4, dtype=np.float32), sample_rate=8000, num_audio_tokens=1, source="test"),
    )
    payload = replay.to_extra_fields()  # include_pcm defaults to True
    # Every audio array is present going in, so its absence below is the dump's doing.
    assert "unit_pcm" in payload and "pcm" in payload["ref_audio"]
    assert "unit_mels" in payload and "unit_mel_lens" in payload
    assert dump_duplex_replay({DUPLEX_REPLAY_KEY: payload}, episode_id="ep-1") is True
    line = json.loads((tmp_path / "duplex_replay.jsonl").read_text().splitlines()[-1])
    assert "unit_pcm" not in line and "unit_mels" not in line and "unit_mel_lens" not in line
    assert "pcm" not in line["ref_audio"] and line["ref_audio"]["sample_rate"] == 8000
