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
"""MiniCPM-o 4.5 duplex rollout bridge (``pipeline_mode="duplex"``).

Clones vLLM-Omni's native MiniCPM-o 4.5 stage 0 with its duplex runtime intact
and registers the clone for RL training under its own ``model_type`` — the
engine resolves a pipeline by that name, so the turn-based ``minicpmo_4_5``
registration stays untouched. Duplex rollout is session-driven: the rollout
server builds ``DuplexOmni`` and the duplex agent loop drives one real session
per episode; this adapter declares the model's framing to the loop and builds
each episode's training replay through
:class:`~verl_omni.pipelines.minicpm.duplex_layout.MiniCPMODuplexLayout`.
"""

from __future__ import annotations

import base64
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

from vllm_omni.config.pipeline_registry import register_pipeline
from vllm_omni.config.stage_config import PipelineConfig
from vllm_omni.model_executor.models.minicpmo_4_5.pipeline import MINICPMO_4_5_PIPELINE

from verl_omni.pipelines.minicpm.duplex_layout import MiniCPMODuplexLayout, resolve_duplex_layout
from verl_omni.pipelines.minicpm.omni_rollout_adapter import MiniCPMORolloutAdapter
from verl_omni.pipelines.model_base import OmniRolloutPipelineBase
from verl_omni.utils.duplex.replay import build_replay
from verl_omni.utils.duplex.replay_payload import DUPLEX_REPLAY_KEY, DuplexReplay

#: The recipe exports this to match ``rollout.agent.num_workers`` when the
#: standalone deploy writer runs without a rollout config in scope.
DUPLEX_MAX_SESSIONS_ENV = "VERL_OMNI_DUPLEX_MAX_SESSIONS"
DUPLEX_MAX_SESSIONS_DEFAULT = 16


@lru_cache(maxsize=8)
def _wav_data_url(path: str, mtime_ns: int, size: int) -> str:
    """Encode a local WAV asset as a data URL for ``open_session``'s ``ref_audio`` field."""
    del mtime_ns, size
    return f"data:audio/wav;base64,{base64.b64encode(Path(path).read_bytes()).decode('ascii')}"


__all__ = [
    "DUPLEX_MAX_SESSIONS_DEFAULT",
    "DUPLEX_MAX_SESSIONS_ENV",
    "MINICPMO_4_5_DUPLEX_PIPELINE",
    "MiniCPMODuplexRolloutAdapter",
]

MINICPMO_4_5_DUPLEX_PIPELINE = PipelineConfig(
    model_type="minicpmo_4_5_duplex",
    # Same routing contract and duplex plugin as the native 3-stage pipeline;
    # only the topology is cut to the duplex Thinker stage.
    model_arch=MINICPMO_4_5_PIPELINE.model_arch,
    duplex_plugin=MINICPMO_4_5_PIPELINE.duplex_plugin,
    hf_architectures=MINICPMO_4_5_PIPELINE.hf_architectures,
    hf_config_predicate=MINICPMO_4_5_PIPELINE.hf_config_predicate,
    stages=(MINICPMO_4_5_PIPELINE.stages[0],),
)


@OmniRolloutPipelineBase.register("minicpmo_4_5_duplex")
class MiniCPMODuplexRolloutAdapter(MiniCPMORolloutAdapter):
    """Rollout adapter for MiniCPM-o 4.5 streaming duplex sessions.

    Registered under ``model_type="minicpmo_4_5_duplex"`` (select with
    ``engine_kwargs.vllm_omni.pipeline_name=minicpmo_4_5_duplex`` and
    ``output_mode=duplex``). Stage topology is the native duplex Thinker
    stage; the parent keeps ``thinker_only`` / ``thinker_talker``.
    """

    #: Declares the session-driven duplex rollout path to the agent loop.
    duplex_rollout_supported = True
    duplex_sample_rate_hz = MiniCPMODuplexLayout.sample_rate_hz
    duplex_unit_samples = MiniCPMODuplexLayout.unit_samples
    duplex_audio_embeddings_per_second = MiniCPMODuplexLayout.audio_embeddings_per_second

    @classmethod
    def duplex_audio_tokens_for_samples(cls, sample_count: int) -> int:
        """Audio embeddings of a clip of ``sample_count`` PCM samples (the engine's pooling arithmetic)."""
        return MiniCPMODuplexLayout.audio_tokens_for_samples(sample_count)

    @classmethod
    def _check_mode(cls, pipeline_mode):
        if pipeline_mode != "duplex":
            raise ValueError(
                f"MiniCPMODuplexRolloutAdapter implements duplex only, got {pipeline_mode!r}. "
                "Text-output thinker training uses pipeline_name=minicpmo_4_5."
            )

    @classmethod
    def build_stage_configs(cls, pipeline_mode="duplex"):
        """Return the pipeline stages for *pipeline_mode*: the single duplex Thinker stage."""
        cls._check_mode(pipeline_mode)
        stages = list(MINICPMO_4_5_DUPLEX_PIPELINE.stages)
        assert len(stages) == 1, (
            f"Expected the single duplex Thinker stage, got {len(stages)}. "
            "The runtime clone of MINICPMO_4_5_PIPELINE.stages[0] is wrong."
        )
        return stages

    @classmethod
    def get_pipeline_id(cls, pipeline_mode: str = "duplex") -> str:
        """Return the runtime clone's ``model_type`` for *pipeline_mode*."""
        cls._check_mode(pipeline_mode)
        return MINICPMO_4_5_DUPLEX_PIPELINE.model_type

    @classmethod
    def ensure_pipeline_registered(cls, pipeline_mode: str = "duplex") -> None:
        """Register the runtime-cloned duplex pipeline in vLLM-Omni."""
        cls.build_stage_configs(pipeline_mode)
        register_pipeline(MINICPMO_4_5_DUPLEX_PIPELINE)

    @classmethod
    def get_stage_engine_extras(cls, stage_id: int, pipeline_mode="duplex", model_config=None) -> dict:
        """Return per-stage engine overrides: none — the duplex runtime owns the stage's model and scheduling."""
        cls._check_mode(pipeline_mode)
        if stage_id != 0:
            raise ValueError(f"MiniCPM-o duplex rollout has no stage {stage_id}.")
        return {}

    @classmethod
    def get_engine_hf_overrides(cls, pipeline_mode="duplex") -> dict:
        """Return HF config overrides: none — the duplex stage runs the checkpoint's config as is."""
        cls._check_mode(pipeline_mode)
        return {}

    # A training client feeds audio while one task reads events, so the
    # realtime defaults (512 events / 2 MiB) close a long spoken episode.
    _TRAINING_PENDING_OUTPUT_EVENTS = 8192
    _TRAINING_PENDING_OUTPUT_BYTES = 32 * 1024 * 1024

    @classmethod
    def deploy_config_overrides(cls, pipeline_mode: str = "duplex") -> dict:
        """Serve duplex on MRv2, with the training session cap and output budget.

        Capture publishes only on model runner v2. ``DUPLEX_MAX_SESSIONS_ENV``
        is the admission cap when no rollout config is in scope; the AR
        strategy overwrites ``duplex_session.max_sessions`` with the
        ``max_sessions_per_worker`` knob × ``rollout.agent.num_workers`` when
        the run config sets it, and leaves the pending-output budget alone.

        Args:
            pipeline_mode: The mode used to build the stages.

        Returns:
            Deploy-config key-value overrides.
        """
        cls._check_mode(pipeline_mode)
        raw = os.environ.get(DUPLEX_MAX_SESSIONS_ENV, str(DUPLEX_MAX_SESSIONS_DEFAULT))
        try:
            max_sessions = int(raw)
        except ValueError as exc:
            raise ValueError(f"{DUPLEX_MAX_SESSIONS_ENV} must be an integer, got {raw!r}") from exc
        if max_sessions < 1:
            raise ValueError(f"{DUPLEX_MAX_SESSIONS_ENV} must be >= 1, got {max_sessions}")
        return {
            "session_mode": "duplex",
            "model_runner": "v2",
            "duplex_session": {
                "max_sessions": max_sessions,
                "max_pending_output_events_per_session": cls._TRAINING_PENDING_OUTPUT_EVENTS,
                "max_pending_output_bytes_per_session": cls._TRAINING_PENDING_OUTPUT_BYTES,
            },
        }

    @classmethod
    def duplex_session_config(cls, model_path: str | None, instructions: str | None = None) -> dict[str, Any]:
        """Session config for the single-stage Thinker-only duplex deployment.

        The single-stage deployment supports text output only
        (``modalities=["text"]``), so vLLM-Omni skips auto-loading the bundled
        ``assets/HT_ref_audio.wav`` unless ``ref_audio`` is passed explicitly.
        Passing the same bundled clip as a WAV data URL keeps the engine's
        session context aligned with :meth:`build_duplex_replay`.
        ``extra_body.allow_speech_interruption`` keeps a sampled ``listen`` on
        user speech so barge-ins remain policy decisions.

        Args:
            model_path: The actor checkpoint path used to resolve the bundled
                ``assets/HT_ref_audio.wav``, or ``None`` for a reference-less
                context.
            instructions: The episode's system text, ``None`` or ``""`` for the
                model default.

        Returns:
            The adapter's ``open_session`` fields.
        """
        config: dict[str, Any] = {
            "modalities": ["text"],
            "extra_body": {"allow_speech_interruption": True},
            "instructions": instructions or "",
        }
        ref_path = MiniCPMODuplexLayout.resolve_default_ref_audio_path(model_path)
        if ref_path is not None:
            stat = ref_path.stat()
            config["ref_audio"] = _wav_data_url(str(ref_path), stat.st_mtime_ns, stat.st_size)
        return config

    @classmethod
    def build_duplex_replay(
        cls,
        trajectory,
        *,
        processor: Any,
        instructions: str,
        model_path: str | None,
        pg_tokens: str = "control",
    ) -> DuplexReplay:
        """Build one episode's replay and re-derive its per-unit mel features.

        Args:
            trajectory: The assembled :class:`~verl_omni.utils.duplex.trajectory.DuplexTrajectory`.
            processor: The checkpoint's processor (streaming audio API).
            instructions: The session's system prompt; the layout substitutes
                the engine's default on a falsy value.
            model_path: The actor checkpoint the engine resolved the bundled
                reference audio from; ``None`` builds a reference-less context.
            pg_tokens: ``control`` keeps policy-gradient credit on the duplex
                decision tokens; ``all`` keeps every sampled action token.

        Returns:
            The replay with ``unit_mels`` / ``unit_mel_lens`` attached.

        Raises:
            RecordSetError: On a layout disagreement, a checkpoint without the
                bundled reference clip, or mel clips that do not pool to their
                spans.
        """
        layout = resolve_duplex_layout(processor)
        replay = build_replay(trajectory, layout, instructions=instructions, model_path=model_path, pg_tokens=pg_tokens)
        replay.unit_mels, replay.unit_mel_lens = layout.extract_unit_mels(processor, replay)
        return replay

    @classmethod
    def postprocess_agent_loop_output(cls, output, *, tokenizer, response_length: int):
        """Map one duplex episode onto the policy sequence verl trains on.

        ``extra_fields`` must carry the built replay under
        ``"duplex_replay_payload"``; the prompt becomes the session's system
        context and the response the interleaved unit-window sequence, with
        the validity mask marking the sampled actions only.

        Args:
            output: The agent loop's output carrying the replay payload.
            tokenizer: Unused; the replay is already ids.
            response_length: Unused; the loop checks the mapped length.

        Returns:
            The output with the replay mapped onto the policy sequence and
            the payload stored under ``DUPLEX_REPLAY_KEY``.

        Raises:
            RuntimeError: When the output carries no replay payload.
            TypeError: When the payload is not a ``DuplexReplay``.
        """
        payload = output.extra_fields.get("duplex_replay_payload")
        if payload is None:
            raise RuntimeError(
                "MiniCPM-o duplex rollout did not return a replay payload; the duplex "
                "agent loop must assemble the trajectory and build the replay first."
            )
        if not isinstance(payload, DuplexReplay):
            raise TypeError(f"duplex replay payload must be a DuplexReplay, got {type(payload).__name__}.")
        if DUPLEX_REPLAY_KEY in output.extra_fields:
            raise RuntimeError(f"duplex rollout unexpectedly returned reserved field {DUPLEX_REPLAY_KEY!r}.")
        if payload.response_ids:
            output.prompt_ids = list(payload.prompt_ids)
            output.response_ids = list(payload.response_ids)
            output.response_mask = list(payload.response_mask)
        else:
            # An empty response cannot hold rm_scores[-1]. One masked token
            # keeps the reward write and stays out of the loss.
            output.prompt_ids = list(payload.prompt_ids) or [0]
            output.response_ids = [0]
            output.response_mask = [0]
            if not output.extra_fields.get("advantage_mask"):
                output.extra_fields["advantage_mask"] = [0]
        # ``response_logprobs`` stays unexported: verl pops it into the
        # ``rollout_log_probs`` column and engages rollout-correction /
        # debug metrics against the trainer-recomputed ``old_log_probs`` —
        # engine-captured and trainer-recomputed logprobs must never mix
        # (a 0.1–0.5-nat systematic offset). The captured logprobs ride the
        # replay payload for the parity gate only.
        output.extra_fields[DUPLEX_REPLAY_KEY] = payload.to_extra_fields(include_pcm=False)
        del output.extra_fields["duplex_replay_payload"]
        return output
