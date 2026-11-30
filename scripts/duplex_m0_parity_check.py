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
"""M0 parity gate for duplex GRPO (RFC verl-omni #905): actor vs capture.

Runs a handful of fixed duplex episodes under a per-episode seed, replays
each captured trajectory through the trainer-side model forward with the
engine's exact unit layout, and compares every sampled action's captured
log-probability against the two-stage policy's pre-truncation joint
evaluated on the actor logits: ``log P(chunk_eos)`` on the raw softmax for
a boundary hit, ``log(1 - P) + log_softmax(mask(z) / T)[a]`` for a content
token, with the forbidden set ``tts_pad + bad_token_ids + chunk_eos``
masked out of stage 2. The engine captures the same joint, so the
comparison is direct — no truncation replay.

Exit criteria (RFC §4, M0): fixed segments replay deterministically, the
decision-token joint (``<|listen|>`` / ``<|speak|>`` / ``<|turn_eos|>`` /
``<|chunk_eos|>``) stays within ``--max-abs-nats`` and its mean within
``--mean-abs-nats`` — including a barge-in episode — and every forced class
maps to mask 0. The text-token max is reported and does not gate: on a
matched context it is a bf16 kernel-path residual. The replay is built with
the actor checkpoint so it embeds the same reference-audio block the engine
does. Each episode also reports ``audio_embedding_parity``, the
streaming-vs-offline audio embedding gap per unit, as a diagnostic that does
not gate.

Usage (GPU host with the capture-capable vLLM-Omni installed)::

    python scripts/duplex_m0_parity_check.py \
        --model /path/to/MiniCPM-o-4_5 --episodes /path/to/episodes.parquet \
        --max-abs-nats 0.05 --mean-abs-nats 0.01
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
from pathlib import Path

from verl_omni.utils.dataset.duplex.deploy_config import stage_init_timeout_from_env, write_deploy_config_for
from verl_omni.utils.dataset.duplex.policy_measure import resolve_forbidden_token_ids, two_stage_logprob
from verl_omni.utils.dataset.duplex.records import (
    ACTION_FORCED,
    ACTION_REEMIT,
    ACTION_SAMPLED,
    STATUS_TRUNCATED_INTERRUPTION,
    RecordSetError,
)
from verl_omni.utils.dataset.duplex.trajectory import AXIS_INTERRUPTION, AXIS_TURN

_MAX_ABS_NATS_DEFAULT = 0.05
_MEAN_ABS_NATS_DEFAULT = 0.01


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="MiniCPM-o 4.5 checkpoint directory")
    parser.add_argument("--episodes", required=True, help="mined duplex episode parquet")
    parser.add_argument("--num-episodes", type=int, default=8)
    parser.add_argument(
        "--max-episodes",
        type=int,
        default=64,
        help="dataset-index bound for the --require-barge-in search (pause episodes are skipped)",
    )
    parser.add_argument("--max-abs-nats", type=float, default=_MAX_ABS_NATS_DEFAULT)
    parser.add_argument("--mean-abs-nats", type=float, default=_MEAN_ABS_NATS_DEFAULT)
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
        help="path for the generated thinker-only duplex deploy config "
        "(default: next to --output with a .deploy.yaml suffix)",
    )
    parser.add_argument(
        "--require-barge-in",
        action="store_true",
        help="after --num-episodes, keep rolling turn and interruption episodes (up to --max-episodes) until a "
        "truncated_interruption episode was checked; fail if none was",
    )
    parser.add_argument("--output", default="duplex_m0_parity.json")
    return parser.parse_args(argv)


def _duplex_deploy_config_path(args: argparse.Namespace) -> str:
    """Generate the thinker-only duplex deploy config the engine client needs."""
    return write_deploy_config_for(
        output_path=args.output, deploy_config=args.deploy_config, tensor_parallel_size=args.tensor_parallel_size
    )


def _build_engine(args: argparse.Namespace):
    """A ``DuplexOmni`` with the duplex KV window's cache settings."""
    from verl_omni.utils.dataset.duplex.deploy_config import build_duplex_gate_engine

    return build_duplex_gate_engine(
        model=args.model,
        deploy_config=_duplex_deploy_config_path(args),
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        stage_init_timeout=args.stage_init_timeout,
    )


_BARGE_IN_AXES = (AXIS_TURN, AXIS_INTERRUPTION)


def _select_and_roll(dataset, roll_pair, *, num_episodes: int, max_episodes: int, require_barge_in: bool) -> list:
    """Roll the first ``num_episodes``; with ``require_barge_in`` keep going until one barges in.

    Past ``num_episodes`` only turn and interruption episodes are rolled, up to
    ``max_episodes`` in dataset order, and the search stops at the first episode
    whose first roll ended ``truncated_interruption``.

    Args:
        dataset: Indexable samples carrying ``sample["duplex_episode"]["axis"]``.
        roll_pair: ``(sample, index) -> (first_result, second_result)``.
        num_episodes: Episodes rolled unconditionally.
        max_episodes: Dataset index bound of the barge-in search.
        require_barge_in: Whether to search beyond ``num_episodes``.

    Returns:
        The ``(first, second)`` result pairs, in dataset order.
    """
    pairs: list = []
    for index in range(len(dataset)):
        if index >= num_episodes:
            saw_barge_in = any(first.get("status") == STATUS_TRUNCATED_INTERRUPTION for first, _ in pairs)
            if not require_barge_in or saw_barge_in or index >= max_episodes:
                break
        sample = dataset[index]
        if index >= num_episodes and sample["duplex_episode"]["axis"] not in _BARGE_IN_AXES:
            continue
        pairs.append(roll_pair(sample, index))
    return pairs


def _roll_episodes(args: argparse.Namespace) -> list[dict]:
    """Roll the episode set twice per episode (same seeds) and return the results."""
    from verl_omni.utils.dataset.duplex.duplex_rl_dataset import DuplexEpisodeDataset
    from verl_omni.workers.rollout.vllm_rollout.vllm_omni_duplex_strategy import DuplexStrategy

    engine = _build_engine(args)
    dataset = DuplexEpisodeDataset([args.episodes])
    driver = DuplexStrategy.__new__(DuplexStrategy)
    driver.server = type("S", (), {"engine": engine})()

    def roll_pair(sample: dict, index: int) -> tuple[dict, dict]:
        episode = sample["duplex_episode"]
        run_spec = {
            "episode_id": episode["episode_id"],
            "axis": episode["axis"],
            "seed": sample["duplex_seed"] + index,
            "chunks": episode["chunks"],
            "event": episode["event"],
            "commit": bool(episode.get("commit")),
            "tail_horizon_s": episode.get("tail_horizon_s", 8.0),
        }
        if episode["axis"] == AXIS_INTERRUPTION:
            run_spec["inject"] = {
                "delay_s": episode.get("inject_delay_s", 0.6),
                "tail_silence_chunks": episode.get("tail_silence_chunks", 2),
            }
        return asyncio.run(driver.run_duplex_episode(run_spec)), asyncio.run(driver.run_duplex_episode(run_spec))

    try:
        return _select_and_roll(
            dataset,
            roll_pair,
            num_episodes=args.num_episodes,
            max_episodes=args.max_episodes,
            require_barge_in=args.require_barge_in,
        )
    finally:
        engine.shutdown()


def _to_device(value, device):
    """Move tensors inside the prepared batch onto ``device``; lists of clips included."""
    import torch

    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {key: _to_device(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_device(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(_to_device(item, device) for item in value)
    return value


def _actor_model_data(replay, *, device) -> dict:
    """The actor model call for one replayed episode, on ``device``.

    The batch goes through the thinker adapter's duplex media branch (explicit
    bounds from the replay payload, so no marker scan or model config is
    involved), then onto the same device as the model.
    """
    import torch

    from verl_omni.pipelines.minicpm.thinker_training_adapter import MiniCPMThinkerAdapter
    from verl_omni.utils.dataset.duplex.replay import DUPLEX_REPLAY_KEY

    input_ids = torch.tensor([replay.prompt_ids + replay.response_ids], dtype=torch.long)
    position_ids = torch.arange(input_ids.shape[1])[None]
    prepared = MiniCPMThinkerAdapter.prepare_model_inputs(
        {"input_ids": input_ids, "position_ids": position_ids},
        micro_batch={DUPLEX_REPLAY_KEY: [replay.to_extra_fields(include_pcm=False)]},
        model_config=None,
    )
    return _to_device(prepared, device)


def _actor_logits(model, model_inputs: dict, replay):
    """One forward over the replayed sequence; returns per-action-token logits.

    Args:
        model: The trainer-side MiniCPM-o after ``MiniCPMThinkerAdapter.configure_model``.
        model_inputs: The episode's prepared call (``_actor_model_data``), built
            once per episode and shared with the embedding-parity diagnostic.
        replay: The replayed episode, for the action positions.

    Returns:
        ``[num_action_tokens, V]`` logits: every unit's action tokens in unit
        order, token order — each read at its predicting position, one before
        the token, offset by the prompt length because ``action_positions``
        are response-relative. Forced tokens ride along (mask 0);
        ``_parity_rows`` skips them.
    """
    import torch

    # The model carries the thinker adapter's wrapped forward, which splits the
    # kwargs itself; calling the remote signature directly would split them twice.
    with torch.no_grad():
        output = model(**model_inputs)
    logits = output.logits[0].float()
    prompt_length = len(replay.prompt_ids)
    positions = [prompt_length + position for layout in replay.unit_layouts for position in layout.action_positions]
    return logits[[position - 1 for position in positions]]


def _audio_embedding_parity(model, model_inputs: dict, *, has_reference: bool) -> dict:
    """Per streaming unit, ``max|emb_streaming − emb_offline|`` over the same mel clip.

    The patched ``get_audio_embedding`` streams the unit clips of a ``data``
    dict carrying ``audio_clip_kinds`` and encodes every clip offline once the
    key is dropped, so both readings come from the same clips. Unit 0 encodes
    without history on either side and should sit near bf16 noise; units ≥ 1
    carry the engine's cross-unit KV history the offline encoder lacks, so
    their gap is the encoder mismatch a residual log-probability delta traces
    to. Diagnostic only: the gate does not read it.

    Args:
        model: The trainer-side MiniCPM-o with the audio patches installed.
        model_inputs: ``_actor_model_data`` for the episode.
        has_reference: Whether clip 0 is the episode's offline reference block.

    Returns:
        ``unit0_max_abs``, ``units_ge1_max_abs`` (``None`` without such a unit)
        and ``per_unit`` — one value per streaming unit in feed order.
    """
    import torch

    from verl_omni.pipelines.minicpm.thinker_training_adapter import split_minicpm_forward_kwargs

    model_data, _ = split_minicpm_forward_kwargs(model_inputs)
    offline_data = {key: value for key, value in model_data.items() if key != "audio_clip_kinds"}
    with torch.no_grad():
        streaming = model.get_audio_embedding(model_data)[0]
        offline = model.get_audio_embedding(offline_data)[0]
    units = slice(1, None) if has_reference else slice(None)
    per_unit = [
        float((streamed.float() - encoded.float()).abs().max())
        for streamed, encoded in zip(streaming[units], offline[units], strict=True)
    ]
    return {
        "unit0_max_abs": per_unit[0] if per_unit else None,
        "units_ge1_max_abs": max(per_unit[1:]) if len(per_unit) > 1 else None,
        "per_unit": per_unit,
    }


def _parity_rows(
    logits,
    actions,
    *,
    chunk_eos_id: int,
    forbidden_index,
    decision_token_ids: frozenset[int],
) -> dict:
    """Compare actor logits against the captured pre-truncation joint logprobs.

    Args:
        logits: ``[num_actions, V]`` actor logits at the actions' predicting
            positions (``_actor_logits``), in action order.
        actions: Per action, ``(token_id, action_kind, temperature,
            captured_logprob)`` in action order; ``captured_logprob`` is
            ``None`` where no draw happened (forced rows; reemit rows are
            filtered out before this function).
        decision_token_ids: ``<|listen|>`` / ``<|speak|>`` / ``<|turn_eos|>`` /
            ``<|chunk_eos|>``. Only these rows gate. Other sampled rows are
            reported as ``text_max_abs_delta``.

    Returns:
        The episode's parity fields. ``max_abs_delta`` and ``mean_abs_delta``
        are over decision tokens. ``text_max_abs_delta`` is over the rest.

    Raises:
        RecordSetError: On a column misalignment, an unknown action kind, or a
            non-finite comparison value.
    """
    if logits.shape[0] != len(actions):
        raise RecordSetError(f"parity comparison got {logits.shape[0]} logit rows for {len(actions)} actions")
    rows: list[dict] = []
    decision_deltas: list[float] = []
    text_deltas: list[float] = []
    skipped = 0
    for index, (logits_row, (token_id, kind, temperature, captured)) in enumerate(zip(logits, actions, strict=True)):
        if kind in (ACTION_FORCED, ACTION_REEMIT):
            skipped += 1
            continue
        if kind != ACTION_SAMPLED:
            raise RecordSetError(f"unknown duplex action kind {kind!r} at action {index}")
        recomputed = two_stage_logprob(
            logits_row, token_id, chunk_eos_id=chunk_eos_id, forbidden_index=forbidden_index, temperature=temperature
        )
        if captured is None or not math.isfinite(recomputed) or not math.isfinite(captured):
            raise RecordSetError(
                f"duplex action {index} (token {token_id}) compares non-finite: "
                f"recomputed={recomputed!r}, captured={captured!r}"
            )
        delta = recomputed - captured
        bucket = decision_deltas if token_id in decision_token_ids else text_deltas
        bucket.append(abs(delta))
        rows.append(
            {
                "index": index,
                "token_id": token_id,
                "decision": token_id in decision_token_ids,
                "captured": captured,
                "recomputed": recomputed,
                "delta": delta,
            }
        )
    compared = decision_deltas + text_deltas
    return {
        "num_compared": len(compared),
        "num_decision": len(decision_deltas),
        "num_skipped_forced_or_reemit": skipped,
        "max_abs_delta": max(decision_deltas, default=0.0),
        "mean_abs_delta": sum(decision_deltas) / len(decision_deltas) if decision_deltas else 0.0,
        "text_max_abs_delta": max(text_deltas, default=0.0),
        "rows": rows,
    }


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    from verl_omni.pipelines.minicpm.duplex_rollout_adapter import MiniCPMODuplexRolloutAdapter
    from verl_omni.pipelines.minicpm.thinker_training_adapter import MiniCPMO, MiniCPMThinkerAdapter
    from verl_omni.utils.dataset.duplex.trajectory import DuplexEpisodeEvent, DuplexTrajectory

    pairs = _roll_episodes(args)
    report: dict = {"episodes": [], "max_abs_nats": args.max_abs_nats, "mean_abs_nats": args.mean_abs_nats}
    saw_barge_in = False
    barge_in_episode_id = None
    all_match = True

    # Trainer-side model: remote-code MiniCPM-o with the TTS stage stripped.
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(args.model, trust_remote_code=True)
    config.init_tts = False
    config.use_cache = False
    config.stream_input = False
    model = MiniCPMO.from_pretrained(args.model, config=config, trust_remote_code=True, torch_dtype="bfloat16")
    # The gate must forward the model the trainer runs: remote-code patches and the verl forward wrapper.
    model = MiniCPMThinkerAdapter.configure_model(model, None)
    model.eval().cuda()
    processor = model.processor if hasattr(model, "processor") else None
    from transformers import AutoProcessor

    processor = processor or AutoProcessor.from_pretrained(args.model, trust_remote_code=True)
    tokenizer = getattr(processor, "tokenizer", processor)
    # The engine composes the same set (MiniCPMO45DuplexPolicy.native_forbidden_token_ids);
    # chunk_eos is its last element by construction.
    forbidden_ids = resolve_forbidden_token_ids(tokenizer)
    chunk_eos_id = forbidden_ids[-1]
    from verl_omni.utils.dataset.duplex.replay import resolve_duplex_vocabulary

    decision_token_ids = resolve_duplex_vocabulary(tokenizer).decision_token_ids()
    import torch

    forbidden_index = torch.tensor(forbidden_ids, dtype=torch.long)

    for first, second in pairs:
        event_payload = first.get("event") or {}
        event = DuplexEpisodeEvent.from_mapping(event_payload)
        trajectory = DuplexTrajectory.assemble(
            session_id=first["session_id"],
            seed=0,
            event=event,
            record_set_wires=first["record_sets"],
            client_audio_chunks=first.get("client_chunks") or [],
        )
        replay = MiniCPMODuplexRolloutAdapter.build_duplex_replay(
            trajectory, processor=processor, instructions=None, model_path=args.model
        )
        episode_report: dict = {"episode_id": first["episode_id"], "status": first.get("status")}
        # Determinism: same seed, same input track -> identical action tokens.
        first_tokens = [wire["token_ids"] for wire in first["record_sets"]]
        second_tokens = [wire["token_ids"] for wire in second["record_sets"]]
        episode_report["deterministic"] = first_tokens == second_tokens
        if first["status"] == STATUS_TRUNCATED_INTERRUPTION and not saw_barge_in:
            saw_barge_in = True
            barge_in_episode_id = first["episode_id"]
        # Mask taxonomy: forced and re-emitted actions carry mask 0.
        kinds = trajectory.action_kinds
        mask = trajectory.action_mask
        episode_report["mask_taxonomy_ok"] = all(
            bit == (kind == "sampled") for kind, bit in zip(kinds, mask, strict=True)
        )
        # Parity: the captured pre-truncation joint vs the actor logits under
        # the same measure, on every sampled action token (unit order, token order).
        actions: list[tuple[int, str, float, float | None]] = []
        for record_set in trajectory.record_sets:
            for record in record_set.records():
                temperature = float(record.sampling.get("temperature", 0.7) or 0.0)
                for action in record.actions:
                    if action.action_kind != ACTION_REEMIT:
                        actions.append((action.token_id, action.action_kind, temperature, action.logprob))
        model_inputs = _actor_model_data(replay, device=next(model.parameters()).device)
        logits = _actor_logits(model, model_inputs, replay)
        parity = _parity_rows(
            logits,
            actions,
            chunk_eos_id=chunk_eos_id,
            forbidden_index=forbidden_index,
            decision_token_ids=decision_token_ids,
        )
        episode_report["parity"] = parity
        episode_report["audio_embedding_parity"] = _audio_embedding_parity(
            model, model_inputs, has_reference=replay.ref_audio is not None
        )
        # Decision tokens gate. A text-token residual is reported and does not.
        # Zero decision rows is no evidence, not a pass.
        gate = (
            parity["num_decision"] > 0
            and parity["max_abs_delta"] <= args.max_abs_nats
            and parity["mean_abs_delta"] <= args.mean_abs_nats
        )
        all_match = all_match and gate and episode_report["mask_taxonomy_ok"]
        report["episodes"].append(episode_report)

    report["saw_barge_in"] = saw_barge_in
    report["barge_in_episode_id"] = barge_in_episode_id
    report["overall_pass"] = bool(all_match and (saw_barge_in or not args.require_barge_in))
    Path(args.output).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not report["overall_pass"]:
        print("M0 parity gate FAILED", file=sys.stderr)
        return 1
    print("M0 parity gate passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
