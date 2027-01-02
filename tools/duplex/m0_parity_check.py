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
"""M0 parity gate for duplex GRPO: actor vs capture.

Runs a handful of fixed duplex episodes under a per-episode seed, replays
each captured trajectory through the trainer-side model forward with the
engine's exact unit layout, and compares every sampled action's captured
log-probability against the two-stage policy's pre-truncation joint
evaluated on the actor logits: ``log P(chunk_eos)`` on the raw softmax for
a boundary hit, ``log(1 - P) + log_softmax(mask(z) / T)[a]`` for a content
token, with the forbidden set ``tts_pad + bad_token_ids + chunk_eos``
masked out of stage 2. The engine captures the same joint, so the
comparison is direct — no truncation replay.

Exit criteria (M0): fixed segments replay deterministically, the stable
decision-token joint (``<|listen|>`` / ``<|speak|>`` / ``<|turn_eos|>``)
stays within ``--max-abs-nats`` and its mean within ``--mean-abs-nats`` —
including a barge-in episode — and every forced class maps to mask 0.
``<|chunk_eos|>`` is the raw stage-1 ``log p0``; a 0.1–0.3 logit of bf16
jitter moves it by more than 0.05 nats while the full-vocab KL stays under
0.01, so its max is reported and does not gate. The text-token max is
reported the same way. The replay is built with the actor checkpoint so it
embeds the same reference-audio block the engine does. Each episode also
reports ``audio_embedding_parity``, the streaming-vs-offline audio embedding
gap per unit, as a diagnostic that does not gate.

This is the MiniCPM-o 4.5 reference's gate: the trainer-side forward, the
two-stage measure and the audio-embedding diagnostic are that model's own
(``verl_omni.pipelines.minicpm``). The engine side — deploy config, session
driver, replay — resolves the rollout adapter through the registry by
``--pipeline-name``.

Usage (GPU host with the capture-capable vLLM-Omni installed, from the
repository root)::

    python tools/duplex/m0_parity_check.py \\
        --model /path/to/checkpoint --episodes /path/to/episodes.parquet \\
        --pipeline-name minicpmo_4_5_duplex \\
        --max-abs-nats 0.05 --mean-abs-nats 0.01
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import sys
from pathlib import Path

import torch
from deploy_config import (
    add_sampling_arguments,
    build_duplex_gate_engine,
    resolve_duplex_adapter,
    sampling_params,
    stage_init_timeout_from_env,
    standalone_duplex_driver,
    write_deploy_config_for,
)

from verl_omni.pipelines.minicpm.duplex_layout import resolve_duplex_layout
from verl_omni.pipelines.minicpm.duplex_policy_measure import resolve_forbidden_token_ids, two_stage_logprob
from verl_omni.pipelines.minicpm.thinker_training_adapter import (
    MiniCPMO,
    MiniCPMThinkerAdapter,
    split_minicpm_forward_kwargs,
)
from verl_omni.utils.duplex.records import (
    ACTION_FORCED,
    ACTION_REEMIT,
    ACTION_SAMPLED,
    STATUS_TRUNCATED_INTERRUPTION,
    RecordSetError,
)
from verl_omni.utils.duplex.replay_payload import DUPLEX_REPLAY_KEY
from verl_omni.utils.duplex.trajectory import AXIS_INTERRUPTION, AXIS_TURN

_MAX_ABS_NATS_DEFAULT = 0.05
_MEAN_ABS_NATS_DEFAULT = 0.01
_BARGE_IN_AXES = (AXIS_TURN, AXIS_INTERRUPTION)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="checkpoint directory")
    parser.add_argument("--episodes", required=True, help="mined duplex episode parquet")
    parser.add_argument(
        "--pipeline-name",
        required=True,
        help="the rollout adapter's registry key (engine_kwargs.vllm_omni.pipeline_name in a recipe)",
    )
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
        help="path for the generated single-stage duplex deploy config "
        "(default: next to --output with a .deploy.yaml suffix)",
    )
    parser.add_argument(
        "--require-barge-in",
        action="store_true",
        help="after --num-episodes, keep rolling turn and interruption episodes (up to --max-episodes) until a "
        "truncated_interruption episode was checked; fail if none was",
    )
    parser.add_argument("--output", default="duplex_m0_parity.json")
    parser.add_argument("--raw-logits-dir", default=None, help="engine raw-logit dump; enables the KL tier")
    parser.add_argument("--require-kl", action="store_true", help="fail when the raw-logit dump is absent")
    parser.add_argument("--max-kl-nats", type=float, default=0.01)
    parser.add_argument(
        "--episode-ids",
        default=None,
        help="comma-separated episode ids; rolls that set instead of the first --num-episodes",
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


def _ended_in_barge_in(result: dict) -> bool:
    """Whether any sealed scope of a rolled episode ended ``truncated_interruption``.

    The driver reports the final scope's status at the top level; after the interrupted
    response seals it still feeds the tail silence and waits out the horizon, so the final
    scope is usually ``truncated_close`` or ``completed`` and only an earlier scope carries
    the barge-in. Results without ``record_sets`` (unit stubs) are judged by their status.
    """
    scopes = result.get("record_sets")
    if not scopes:
        return result.get("status") == STATUS_TRUNCATED_INTERRUPTION
    return any(scope.get("status") == STATUS_TRUNCATED_INTERRUPTION for scope in scopes)


async def _select_and_roll(
    dataset,
    roll_pair,
    *,
    num_episodes: int,
    max_episodes: int,
    require_barge_in: bool,
    episode_ids: set[str] | None = None,
) -> list:
    """Roll the first ``num_episodes``; with ``require_barge_in`` keep going until one barges in.

    Past ``num_episodes`` only turn and interruption episodes are rolled, up to
    ``max_episodes`` in dataset order, and the search stops at the first episode
    whose first roll barged in (``truncated_interruption`` in any sealed scope).

    Args:
        dataset: Indexable samples carrying ``sample["duplex_episode"]["axis"]``.
        roll_pair: Awaitable ``(sample, index) -> (first_result, second_result)``.
        num_episodes: Episodes rolled unconditionally.
        max_episodes: Dataset index bound of the barge-in search.
        require_barge_in: Whether to search beyond ``num_episodes``.
        episode_ids: Roll exactly these episodes, wherever they sit in the dataset.

    Returns:
        The ``(first, second)`` result pairs, in dataset order.
    """
    pairs: list = []
    for index in range(len(dataset)):
        if episode_ids is None and index >= num_episodes:
            saw_barge_in = any(_ended_in_barge_in(first) for first, _ in pairs)
            if not require_barge_in or saw_barge_in or index >= max_episodes:
                break
        sample = dataset[index]
        episode_id = str(sample["duplex_episode"]["episode_id"])
        if episode_ids is not None:
            if episode_id not in episode_ids:
                continue
            pairs.append(await roll_pair(sample, index))
            if len(pairs) == len(episode_ids):
                break
            continue
        if index >= num_episodes and sample["duplex_episode"]["axis"] not in _BARGE_IN_AXES:
            continue
        pairs.append(await roll_pair(sample, index))
    return pairs


def _roll_episodes(args: argparse.Namespace) -> list[dict]:
    """Roll the episode set twice per episode (same seeds) and return the ``(first, second)`` pairs.

    Raises:
        ValueError: When ``--pipeline-name`` resolves to no duplex rollout adapter.
        SystemExit: When ``--episode-ids`` names an episode the parquet does not carry.
    """
    from verl_omni.agent_loop.omni_duplex_agent_loop import duplex_run_spec
    from verl_omni.utils.duplex.episode_dataset import DuplexEpisodeDataset

    adapter = resolve_duplex_adapter(args.pipeline_name)
    # The dataset validates the parquet before the engine starts, so a bad
    # dataset cannot leak a started engine past the cleanup scope below.
    dataset = DuplexEpisodeDataset([args.episodes])
    engine = _build_engine(args)
    driver = standalone_duplex_driver(engine)

    async def roll_pair(sample: dict, index: int) -> tuple[dict, dict]:
        episode = sample["duplex_episode"]
        run_spec = duplex_run_spec(
            episode,
            seed=int(sample["duplex_seed"]) + index,
            sampling_params=sampling_params(args),
            adapter=adapter,
            model_path=args.model,
            instructions=episode.get("instructions") or "",
        )
        first = await driver.run_duplex_episode(run_spec)
        second = await driver.run_duplex_episode(run_spec)
        # The replay must lay in the text the session ran with: what the adapter passed to the session.
        for result in (first, second):
            result["session_instructions"] = str(run_spec["session_config"].get("instructions") or "")
        return first, second

    episode_ids = None
    if args.episode_ids:
        episode_ids = {item.strip() for item in args.episode_ids.split(",") if item.strip()}
    try:
        # The dataset is built before the engine (see above) and every roll of
        # the run — both rolls of a pair and all pairs — shares one event loop:
        # the engine's output router binds to the first session's loop and is
        # not restarted across loops, so a per-episode ``asyncio.run`` would
        # strand every episode after the first.
        pairs = asyncio.run(
            _select_and_roll(
                dataset,
                roll_pair,
                num_episodes=args.num_episodes,
                max_episodes=args.max_episodes,
                require_barge_in=args.require_barge_in,
                episode_ids=episode_ids,
            )
        )
    finally:
        engine.shutdown()
    if episode_ids is not None:
        found = {str(first["episode_id"]) for first, _second in pairs}
        missing = sorted(episode_ids - found)
        if missing:
            raise SystemExit(f"episode ids not in the dataset: {', '.join(missing)}")
    return pairs


def _to_device(value, device):
    """Move tensors inside the prepared batch onto ``device``; lists of clips included."""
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


def kl_tier(raw_dir: str | None, *, require: bool) -> tuple[bool, str]:
    """The strict tier is opt-in. Without a dump the default tier says so and passes.

    ``--require-kl`` with no dump fails closed. A dump directory must contain
    ``index.jsonl``. The KL itself is untempered (temperature 1); a dump's
    recorded temperature is not applied.
    """
    if not raw_dir:
        if require:
            return False, "raw_logits_kl: missing (--require-kl needs --raw-logits-dir)"
        return True, "raw_logits_kl: skipped (pass --raw-logits-dir or --require-kl to enforce)"
    if not (Path(raw_dir) / "index.jsonl").is_file():
        return False, f"raw_logits_kl: no index.jsonl in {raw_dir}"
    return True, "raw_logits_kl: enabled"


def untempered_kl(engine_logits, actor_logits) -> float:
    """KL(engine ‖ actor) on raw logits. Temperature is not applied."""
    log_p = torch.log_softmax(engine_logits.float().view(-1), dim=-1)
    log_q = torch.log_softmax(actor_logits.float().view(-1), dim=-1)
    return float((log_p.exp() * (log_p - log_q)).sum())


def strict_row_kl(raw_dir: str, session_id: str, actor_logits, *, max_kl: float) -> tuple[bool, str]:
    """Compare one session's dumped rows with the actor logits, in unit order.

    A missing file, a vocab mismatch, or a count mismatch fails the episode
    and names the row. The recorded temperature is reported and not applied.
    """
    rows = []
    for line in (Path(raw_dir) / "index.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if str(record.get("session_id")) == session_id:
            rows.append(record)
    rows.sort(key=lambda record: (int(record["unit_index"]), int(record["seq"])))
    # The actor's rows are action positions. A terminator reemit is a second
    # payload for a token the replay does not score.
    rows = [record for record in rows if str(record.get("action_kind") or "") != "reemit"]
    if not rows:
        return False, f"raw_logits_kl: no rows for {session_id}"
    if len(rows) != int(actor_logits.shape[0]):
        return False, f"raw_logits_kl: {session_id} has {len(rows)} rows, actor has {int(actor_logits.shape[0])}"
    worst = 0.0
    worst_key = rows[0]["path"]
    reported_temperature = rows[0].get("temperature")
    for record, actor_row in zip(rows, actor_logits, strict=True):
        key = str(record["path"])
        path = Path(raw_dir) / key
        if not path.is_file():
            return False, f"raw_logits_kl: missing {key}"
        engine_row = torch.load(path, map_location="cpu")
        actor = actor_row.detach().float().cpu().view(-1)
        engine = engine_row.float().view(-1)
        if engine.shape != actor.shape:
            return False, f"raw_logits_kl: vocab mismatch {key}"
        value = untempered_kl(engine, actor)
        if not math.isfinite(value):
            return False, f"raw_logits_kl: {key} non-finite KL {value!r}"
        if value > worst:
            worst = value
            worst_key = key
    if worst > max_kl:
        return (
            False,
            (
                f"raw_logits_kl: {worst_key} {worst:.6g} > {max_kl} "
                f"(temperature {reported_temperature} reported, not applied)"
            ),
        )
    return True, f"raw_logits_kl: max {worst:.6g} (temperature {reported_temperature} reported, not applied)"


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
            ``<|chunk_eos|>``. Listen, speak, and turn-eos gate.
            ``<|chunk_eos|>`` (``chunk_eos_id``) is reported separately.

    Returns:
        The episode's parity fields. ``max_abs_delta`` and ``mean_abs_delta``
        are over listen / speak / turn-eos. ``chunk_eos_max_abs_delta`` and
        ``text_max_abs_delta`` are reported and do not gate.

    Raises:
        RecordSetError: On a column misalignment, an unknown action kind, or a
            non-finite comparison value.
    """
    if logits.shape[0] != len(actions):
        raise RecordSetError(f"parity comparison got {logits.shape[0]} logit rows for {len(actions)} actions")
    rows: list[dict] = []
    decision_deltas: list[float] = []
    chunk_eos_deltas: list[float] = []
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
        if token_id == chunk_eos_id:
            bucket = chunk_eos_deltas
        elif token_id in decision_token_ids:
            bucket = decision_deltas
        else:
            bucket = text_deltas
        bucket.append(abs(delta))
        rows.append(
            {
                "index": index,
                "token_id": token_id,
                "decision": token_id in decision_token_ids and token_id != chunk_eos_id,
                "captured": captured,
                "recomputed": recomputed,
                "delta": delta,
            }
        )
    compared = decision_deltas + chunk_eos_deltas + text_deltas
    return {
        "num_compared": len(compared),
        "num_decision": len(decision_deltas),
        "num_chunk_eos": len(chunk_eos_deltas),
        "num_skipped_forced_or_reemit": skipped,
        "max_abs_delta": max(decision_deltas, default=0.0),
        "mean_abs_delta": sum(decision_deltas) / len(decision_deltas) if decision_deltas else 0.0,
        "chunk_eos_max_abs_delta": max(chunk_eos_deltas, default=0.0),
        "text_max_abs_delta": max(text_deltas, default=0.0),
        "rows": rows,
    }


def _load_actor(model_path: str):
    """The trainer-side model the gate forwards, as the trainer builds it.

    Remote-code MiniCPM-o with the TTS stage stripped, the remote-code patches
    and the verl forward wrapper installed, in eval mode on CUDA.

    Args:
        model_path: The actor checkpoint directory.

    Returns:
        ``(model, processor, tokenizer, forbidden_ids)`` — the model, its
        processor and tokenizer, and the engine's forbidden set with
        ``chunk_eos`` last by construction.
    """
    from transformers import AutoConfig, AutoProcessor

    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    config.init_tts = False
    config.use_cache = False
    config.stream_input = False
    model = MiniCPMO.from_pretrained(model_path, config=config, trust_remote_code=True, torch_dtype="bfloat16")
    model = MiniCPMThinkerAdapter.configure_model(model, None)
    model.eval().cuda()
    processor = model.processor if hasattr(model, "processor") else None
    processor = processor or AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    tokenizer = getattr(processor, "tokenizer", processor)
    forbidden_ids = resolve_forbidden_token_ids(tokenizer)
    return model, processor, tokenizer, forbidden_ids


def main(argv: list[str] | None = None) -> int:
    """CLI entry: roll, replay, compare, write the report; exit 1 when the gate fails."""
    args = _parse_args(argv)
    if args.require_kl and not args.raw_logits_dir:
        kl_ok, kl_line = kl_tier(None, require=True)
        if not kl_ok:
            print(kl_line, file=sys.stderr)
            print("M0 parity gate FAILED", file=sys.stderr)
            return 1
    adapter = resolve_duplex_adapter(args.pipeline_name)
    from verl_omni.utils.duplex.trajectory import DuplexEpisodeEvent, DuplexTrajectory

    # The stage process reads this at import. A fresh directory is empty until
    # the rolls write index.jsonl, so the dump check runs after the rolls.
    if args.raw_logits_dir:
        os.environ["VLLM_OMNI_DUPLEX_RAW_LOGITS_DIR"] = args.raw_logits_dir
    pairs = _roll_episodes(args)
    if not pairs:
        print(
            "M0 parity gate FAILED — no episodes were evaluated; check --num-episodes and "
            "--episode-ids against the dataset",
            file=sys.stderr,
        )
        return 1
    kl_ok, kl_line = kl_tier(args.raw_logits_dir, require=args.require_kl)
    if not kl_ok:
        print(kl_line, file=sys.stderr)
        print("M0 parity gate FAILED", file=sys.stderr)
        return 1
    report: dict = {"episodes": [], "max_abs_nats": args.max_abs_nats, "mean_abs_nats": args.mean_abs_nats}
    saw_barge_in = False
    barge_in_episode_id = None
    all_match = True

    model, processor, tokenizer, forbidden_ids = _load_actor(args.model)
    chunk_eos_id = forbidden_ids[-1]
    decision_token_ids = resolve_duplex_layout(tokenizer).decision_token_ids()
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
        replay = adapter.build_duplex_replay(
            trajectory, processor=processor, instructions=first.get("session_instructions", ""), model_path=args.model
        )
        episode_report: dict = {"episode_id": first["episode_id"], "status": first.get("status")}
        # Determinism: same seed, same input track -> identical action tokens.
        first_tokens = [wire["token_ids"] for wire in first["record_sets"]]
        second_tokens = [wire["token_ids"] for wire in second["record_sets"]]
        episode_report["deterministic"] = first_tokens == second_tokens
        if trajectory.barge_in and not saw_barge_in:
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
        if args.raw_logits_dir:
            kl_pass, kl_detail = strict_row_kl(
                args.raw_logits_dir,
                str(first["session_id"]),
                logits,
                max_kl=args.max_kl_nats,
            )
            episode_report["raw_logits_kl"] = kl_detail
            gate = gate and kl_pass
        all_match = all_match and gate and episode_report["mask_taxonomy_ok"] and episode_report["deterministic"]
        report["episodes"].append(episode_report)

    report["saw_barge_in"] = saw_barge_in
    report["barge_in_episode_id"] = barge_in_episode_id
    report["overall_pass"] = bool(all_match and (saw_barge_in or not args.require_barge_in))
    report["raw_logits_kl"] = kl_line
    Path(args.output).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(kl_line)
    print(json.dumps(report, indent=2))
    if not report["overall_pass"]:
        print("M0 parity gate FAILED", file=sys.stderr)
        return 1
    print("M0 parity gate passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
