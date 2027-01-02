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
"""Reward-calibration entry gate for duplex GRPO.

Rolls the *unmodified* starting checkpoint over a mined event set (via the
same session driver the trainer uses), scores every episode with the rule
reward, and audits each axis's normalized mean against the mid-band gate: an
axis that floors or saturates the base model means the event construction or
the reward band is misaligned with the checkpoint's actual behavior and must
be fixed before training. Exits non-zero on a failed gate.

The rollout adapter behind ``--pipeline-name`` supplies the deploy config,
the session config and the replay layout, so this tool names no model.

Usage (GPU host with the capture-capable vLLM-Omni installed, from the
repository root)::

    python tools/duplex/calibration_audit.py \\
        --model /path/to/checkpoint --episodes /path/to/episodes.parquet \\
        --pipeline-name minicpmo_4_5_duplex --output calibration.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections import defaultdict
from pathlib import Path

from calibration import CALIBRATION_MAX_MEAN_RATIO, CALIBRATION_MIN_MEAN_RATIO, audit_calibration
from deploy_config import (
    add_sampling_arguments,
    build_duplex_gate_engine,
    resolve_duplex_adapter,
    sampling_params,
    stage_init_timeout_from_env,
    standalone_duplex_driver,
    write_deploy_config_for,
)

from verl_omni.utils.duplex.trajectory import AXIS_INTERRUPTION, AXIS_PAUSE, AXIS_TURN

#: The axes a calibration rollout must measure; a mined set that misses one of
#: these cannot gate the reward band for it.
_REQUIRED_AXES = (AXIS_PAUSE, AXIS_TURN, AXIS_INTERRUPTION)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="checkpoint directory")
    parser.add_argument("--episodes", required=True, help="mined duplex episode parquet")
    parser.add_argument(
        "--pipeline-name",
        required=True,
        help="the rollout adapter's registry key (engine_kwargs.vllm_omni.pipeline_name in a recipe)",
    )
    parser.add_argument("--output", default="duplex_calibration.json", help="audit report path")
    parser.add_argument("--num-episodes", type=int, default=48, help="episodes to roll per run")
    parser.add_argument(
        "--min-mean-ratio",
        type=float,
        default=CALIBRATION_MIN_MEAN_RATIO,
        help="floor on each axis's normalized mean reward",
    )
    parser.add_argument(
        "--max-mean-ratio",
        type=float,
        default=CALIBRATION_MAX_MEAN_RATIO,
        help="ceiling on each axis's normalized mean reward",
    )
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.6)
    parser.add_argument(
        "--stage-init-timeout",
        type=int,
        default=stage_init_timeout_from_env(),
        help="per-stage init timeout in seconds (env VERL_OMNI_DUPLEX_STAGE_INIT_TIMEOUT)",
    )
    parser.add_argument(
        "--deploy-config",
        default=None,
        help="path for the generated single-stage duplex deploy config "
        "(default: next to --output with a .deploy.yaml suffix)",
    )
    add_sampling_arguments(parser)
    args = parser.parse_args(argv)
    if args.num_episodes <= 0:
        parser.error(f"--num-episodes must be positive, got {args.num_episodes}")
    return args


def _duplex_deploy_config_path(args: argparse.Namespace) -> str:
    """Generate the single-stage duplex deploy config the engine client needs."""
    return write_deploy_config_for(
        output_path=args.output,
        deploy_config=args.deploy_config,
        pipeline_name=args.pipeline_name,
        model_config=None,
        tensor_parallel_size=args.tensor_parallel_size,
    )


def _build_engine(args: argparse.Namespace):
    """A ``DuplexOmni`` with the duplex KV window's cache settings."""
    return build_duplex_gate_engine(
        model=args.model,
        deploy_config=_duplex_deploy_config_path(args),
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        stage_init_timeout=args.stage_init_timeout,
    )


def roll_rewards(args: argparse.Namespace) -> dict[str, list[float]]:
    """Drive the base policy over the event set and collect per-axis rewards.

    Uses the same engine path as the rollout strategy: a ``DuplexOmni`` built
    from engine args with the single-stage duplex deploy config, sessions
    with capture on, the same chunk cadence. The DuplexStrategy driver is
    reused directly so calibration measures exactly what training would
    measure. Every episode rides one event loop: the engine's output router
    starts on the first session's loop and is never restarted across loops,
    so a per-episode ``asyncio.run`` would strand every episode after the
    first.

    Args:
        args: The script arguments.

    Returns:
        Raw rule-reward values per axis, over the first ``--num-episodes``
        episodes of the parquet.

    Raises:
        ValueError: When ``--pipeline-name`` resolves to no duplex rollout adapter.
    """
    from transformers import AutoProcessor

    from verl_omni.agent_loop.omni_duplex_agent_loop import duplex_run_spec
    from verl_omni.utils.duplex.episode_dataset import DuplexEpisodeDataset
    from verl_omni.utils.reward_score.duplex_turn_taking import compute_score_duplex_turn_taking

    adapter = resolve_duplex_adapter(args.pipeline_name)
    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)
    dataset = DuplexEpisodeDataset([args.episodes])
    engine = _build_engine(args)
    driver = standalone_duplex_driver(engine)
    rewards: dict[str, list[float]] = defaultdict(list)

    async def roll_all() -> None:
        for index in range(min(args.num_episodes, len(dataset))):
            sample = dataset[index]
            episode = sample["duplex_episode"]
            seed = int(sample["duplex_seed"]) + index
            run_spec = duplex_run_spec(
                episode,
                seed=seed,
                sampling_params=sampling_params(args),
                adapter=adapter,
                model_path=args.model,
                instructions=episode.get("instructions") or "",
            )
            result = await driver.run_duplex_episode(run_spec)
            score = compute_score_duplex_turn_taking(
                "calibration",
                "",
                "",
                extra_info=_replay_info(
                    result,
                    adapter=adapter,
                    processor=processor,
                    instructions=episode.get("instructions") or "",
                    model_path=args.model,
                    seed=seed,
                ),
            )
            rewards[episode["axis"]].append(float(score["score"]))

    try:
        # One event loop for the whole audit: the engine's output router binds
        # to the first session's loop and is not restarted across loops.
        asyncio.run(roll_all())
    finally:
        engine.shutdown()
    return dict(rewards)


def _replay_info(
    result: dict,
    *,
    adapter,
    processor,
    instructions: str,
    model_path: str,
    seed: int,
) -> dict:
    """Assemble the reward's ``extra_info`` from one episode result, as the agent loop does.

    Args:
        result: One ``run_duplex_episode`` result.
        adapter: The duplex rollout adapter (the replay geometry and builder).
        processor: The checkpoint's processor.
        instructions: The session's system text, as the row carried it.
        model_path: The actor checkpoint the engine resolved the reference
            audio from.
        seed: The per-session seed the driver opened the session with.

    Returns:
        The replay payload exactly as the training agent loop stamps it (the
        scorer reads the trip-wire tokens at each layout's action_position):
        the same interruption re-anchoring, so the yield reward measures the
        live injection the driver actually made.
    """
    from verl_omni.utils.duplex.replay_payload import DUPLEX_REPLAY_KEY
    from verl_omni.utils.duplex.trajectory import DuplexEpisodeEvent, DuplexTrajectory, reanchor_interruption

    trajectory = DuplexTrajectory.assemble(
        session_id=result["session_id"],
        seed=seed,
        event=DuplexEpisodeEvent.from_mapping(result.get("event") or {}),
        record_set_wires=result["record_sets"],
        client_audio_chunks=result.get("client_chunks") or [],
    )
    trajectory = reanchor_interruption(
        trajectory,
        speech_chunk_start_index=result.get("speech_chunk_start_index"),
        speech_chunk_end_index=result.get("speech_chunk_end_index"),
        seed=seed,
        unit_samples=adapter.duplex_unit_samples,
        audio_tokens_for_samples=adapter.duplex_audio_tokens_for_samples,
        audio_embeddings_per_second=adapter.duplex_audio_embeddings_per_second,
    )
    replay = adapter.build_duplex_replay(
        trajectory, processor=processor, instructions=instructions, model_path=model_path
    )
    return {DUPLEX_REPLAY_KEY: replay.to_extra_fields(include_pcm=False)}


def main(argv: list[str] | None = None) -> int:
    """CLI entry: roll, audit, write the report; exit 1 when the gate fails.

    The gate is per axis, so a rollout that measured no pause, turn or
    interruption episodes fails closed naming the unmeasured axes — the
    audit API itself stays subset-capable.
    """
    args = _parse_args(argv)
    rewards = roll_rewards(args)
    missing = [axis for axis in _REQUIRED_AXES if axis not in rewards]
    if missing:
        report: dict = {
            axis: {
                "num_samples": 0,
                "passed": False,
                "reason": "no measurement: none of the rolled episodes carried this axis",
            }
            for axis in missing
        }
        report["overall_pass"] = False
        Path(args.output).write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        print(json.dumps(report, indent=2, default=str))
        print(
            "calibration gate FAILED — no episodes measured the axis(es): " + ", ".join(missing),
            file=sys.stderr,
        )
        return 1
    report = audit_calibration(rewards, min_mean_ratio=args.min_mean_ratio, max_mean_ratio=args.max_mean_ratio)
    Path(args.output).write_text(json.dumps(dict(report), indent=2, default=str), encoding="utf-8")
    print(json.dumps(dict(report), indent=2, default=str))
    if not report.passed:
        print("calibration gate FAILED — fix the event construction or reward band before training", file=sys.stderr)
        return 1
    print("calibration gate passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
