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

"""Ray worker/manager that runs the image-gen agent loop and records its dumps."""

from __future__ import annotations

import asyncio
import copy
import logging
import uuid
from contextvars import ContextVar
from pathlib import Path

import ray
from omegaconf import open_dict
from verl.experimental.agent_loop import AgentLoopManager
from verl.experimental.agent_loop.agent_loop import AgentLoopWorker
from verl.trainer.ppo.v1.agent_loop_tq import AgentLoopWorkerTQ
from verl.utils import hf_tokenizer

from verl_omni.tools.trajectory import (
    EpisodeState,
    episode_scope,
)
from verl_omni.utils.agentic.agentic_val_viz import resolve_agentic_val_viz_provider
from verl_omni.utils.agentic.artifacts import (
    bind_run_artifacts,
    build_trajectory_relpath,
    rollout_id_from_relpath,
)
from verl_omni.utils.agentic.config import bind_agentic_image_gen, merge_agentic_scorer_knobs
from verl_omni.utils.agentic.image_gen_rollout_dump import (
    discard_invalid_rollouts,
    dump_raw_rollouts,
    dump_rollout_artifacts,
)
from verl_omni.utils.agentic.image_gen_rollout_parse import (
    last_user_prompt,
    split_assistant_rollouts,
    split_rollout_turns,
)
from verl_omni.utils.misc.metrics_utils import AgenticRewardMetrics

# Register ``image_gen_tool_agent`` when this module is loaded.
from . import tool_agent_loop as image_gen_tool_agent_loop  # noqa: F401

logger = logging.getLogger(__name__)

__all__ = [
    "OmniAgentLoopWorker",
    "OmniAgentLoopWorkerTQ",
    "OmniAgentLoopManager",
    "split_assistant_rollouts",
    "split_rollout_turns",
]

# Per-call traced sample indices on the V1 TransferQueue path so concurrent
# ``generate_sequences`` calls never clobber each other's selection.
_AGENTIC_TRACED_SAMPLES: ContextVar[frozenset[int] | None] = ContextVar(
    "verl_omni_agentic_traced_samples", default=None
)


def _transfer_queue_enabled(config) -> bool:
    if config is None:
        return False
    try:
        return bool(config.transfer_queue.enable)
    except Exception:  # noqa: BLE001
        return False


def _unwrap_ray_actor(cls):
    meta = getattr(cls, "__ray_metadata__", None)
    inner = getattr(meta, "modified_class", None) if meta is not None else None
    if inner is None:
        raise TypeError(f"cannot unwrap Ray actor class: {cls!r}")
    return inner


def _unwrap_non_tensor(value):
    """Unwrap TensorDict ``NonTensorData`` / ``NonTensorStack`` wrappers when present."""
    try:
        from tensordict import NonTensorData
    except Exception:  # noqa: BLE001
        NonTensorData = None
    if NonTensorData is not None and isinstance(value, NonTensorData):
        return value.data
    if type(value).__name__ == "NonTensorData" and hasattr(value, "data"):
        return value.data
    return value


def _batch_is_validate(prompts) -> bool:
    meta = getattr(prompts, "meta_info", None)
    if isinstance(meta, dict):
        return bool(meta.get("validate", False))
    try:
        if "validate" in prompts:
            return bool(_unwrap_non_tensor(prompts["validate"]))
    except Exception:  # noqa: BLE001
        return False
    return False


def _batch_step(prompts):
    meta = getattr(prompts, "meta_info", None)
    if isinstance(meta, dict):
        return meta.get("global_steps")
    try:
        if "global_steps" in prompts:
            return _unwrap_non_tensor(prompts["global_steps"])
    except Exception:  # noqa: BLE001
        return None
    return None


def _stamp_reward_context(batch, config) -> None:
    """Copy the reward settings and image dir onto every sample's ``extra_info``.

    Reward scoring runs in separate Ray processes that never see the Hydra config, so
    the values it needs must travel with each sample. Two things are copied: the judge
    knobs (``SCORER_KNOB_KEYS``, so ``compute_score`` does not have to yaml-fill them)
    and the resolved ``rollout_images_root`` (so its ``call_reflect_vlm`` fallback can
    find the last generated PNG when the trajectory has no parseable ``judge_image``
    observation).

    Args:
        batch: ``DataProto`` (or test stub) with ``non_tensor_batch``. Used for
            inbound ``prompts`` (before worker dispatch) and concatenated
            ``output`` (streaming ``_postprocess`` drops input ``extra_info``).
        config: Composed Hydra config from the agent-loop manager.

    Returns:
        None. Mutates ``batch.non_tensor_batch["extra_info"]`` in place.
        Existing row keys win (same precedence as ``w_*``).
    """
    import numpy as np

    from verl_omni.utils.agentic.artifacts import resolve_rollout_images_root
    from verl_omni.utils.agentic.config import agentic_scorer_knobs_from_config

    knobs = agentic_scorer_knobs_from_config(config)
    # Same root the frozen tool writes under; reward fallback only accepts PNGs
    # confined to it. Harmless when the reward process cannot read the path.
    knobs["rollout_images_root"] = str(resolve_rollout_images_root())
    ntb = getattr(batch, "non_tensor_batch", None)
    if ntb is None:
        batch.non_tensor_batch = {}
        ntb = batch.non_tensor_batch
    extras = ntb.get("extra_info")
    if extras is None:
        n = 0
        for value in ntb.values():
            n = len(value)
            break
        if n == 0:
            tensors = getattr(batch, "batch", None) or {}
            for value in tensors.values():
                shape = getattr(value, "shape", None)
                if shape:
                    n = int(shape[0])
                    break
        extras = np.empty(n, dtype=object)
        extras[:] = [{} for _ in range(n)]
        ntb["extra_info"] = extras
    stamped = np.empty(len(extras), dtype=object)
    for index, info in enumerate(extras):
        row = dict(info) if isinstance(info, dict) else {}
        for key, value in knobs.items():
            row.setdefault(key, value)
        stamped[index] = row
    ntb["extra_info"] = stamped


class OmniAgentLoopMixin:
    """Bind Hydra knobs and episode state shared by DataProto and TQ workers."""

    _AGENTIC_TOOL_FORMAT = "hermes"
    _AGENTIC_FUNCTION_TOOLS = Path(__file__).resolve().parents[1] / "tools" / "image_gen.py"
    _AGENTIC_ROLLOUT_N_FROM_SESSION_ID = False

    def _agentic_rollout_n(self, trajectory, kwargs) -> int:
        if self._AGENTIC_ROLLOUT_N_FROM_SESSION_ID:
            session_id = kwargs.get("session_id")
            if session_id is not None:
                return int(session_id)
        return int(trajectory["rollout_n"])

    def _bind_agentic_rollout_config(self, config) -> None:
        # Bind agentic_image_gen before artifacts so readers never observe an unbound state.
        bind_agentic_image_gen(config)
        bind_run_artifacts(config)
        default_loop = None
        try:
            default_loop = config.actor_rollout_ref.rollout.agent.get("default_agent_loop")
        except Exception:  # noqa: BLE001
            default_loop = None
        if default_loop == "image_gen_tool_agent":
            tool_path = self._AGENTIC_FUNCTION_TOOLS
            if not tool_path.is_file():
                raise FileNotFoundError(
                    f"agentic function tools not found at {tool_path}. Expected verl_omni/tools/image_gen.py"
                )
            with open_dict(config.actor_rollout_ref.rollout.multi_turn):
                mt = config.actor_rollout_ref.rollout.multi_turn
                # Only fill unset keys so explicit Hydra overrides still win.
                if not mt.get("function_tool_path"):
                    mt.function_tool_path = str(tool_path)
                if not mt.get("format"):
                    mt.format = self._AGENTIC_TOOL_FORMAT

    async def _run_agent_loop(
        self,
        sampling_params,
        trajectory,
        *,
        agent_name,
        trace=True,
        **kwargs,
    ):
        relpath = build_trajectory_relpath(
            step=trajectory["step"],
            sample_index=trajectory["sample_index"],
            rollout_n=self._agentic_rollout_n(trajectory, kwargs),
            validate=bool(trajectory["validate"]),
        )
        if kwargs.get("data_source") == "agentic_val_viz":
            attempt = uuid.UUID(kwargs["extra_info"]["holdout_attempt"]).hex
            relpath = f"holdout/{attempt}/{relpath}"
        raw_prompt = kwargs.get("raw_prompt")
        user_prompt = last_user_prompt(raw_prompt) if raw_prompt is not None else ""
        kwargs["_agentic_step"] = trajectory["step"]
        kwargs["_agentic_validate"] = bool(trajectory["validate"])
        kwargs["_agentic_trajectory_relpath"] = relpath
        extra = kwargs.get("extra_info")
        kwargs["_agentic_task_type"] = (
            str(extra.get("task_type") or "").strip().lower() if isinstance(extra, dict) else ""
        )
        config = getattr(self, "config", None)
        if config is not None:
            from verl_omni.utils.agentic.artifacts import resolve_rollout_images_root

            merged_extra = merge_agentic_scorer_knobs(extra if isinstance(extra, dict) else {}, config)
            merged_extra.setdefault("rollout_images_root", str(resolve_rollout_images_root()))
            kwargs["extra_info"] = merged_extra
        with episode_scope(
            EpisodeState(episode_id=rollout_id_from_relpath(relpath), artifact_relpath=relpath, user_prompt=user_prompt)
        ):
            return await super()._run_agent_loop(
                sampling_params,
                trajectory,
                agent_name=agent_name,
                trace=trace,
                **kwargs,
            )


class OmniAgentLoopWorker(OmniAgentLoopMixin, AgentLoopWorker):
    """Rollout worker that binds the agentic settings and runs the image-gen loop."""

    def __init__(self, config, *args, **kwargs):
        self._bind_agentic_rollout_config(config)
        super().__init__(config, *args, **kwargs)


_AgentLoopWorkerTQImpl = _unwrap_ray_actor(AgentLoopWorkerTQ)


_MASK_DECISION: ContextVar = ContextVar("mask_decision", default=None)


class _RolloutBatch:
    """Coordinate masks across workers without transferring token or image payloads."""

    def __init__(self, sessions: int, step):
        self.remaining = sessions
        self.step = step
        self.has_tokens = False
        self.ready = asyncio.Event()
        self.counters = {}

    async def report(self, has_tokens, counters):
        self.remaining -= 1
        self.has_tokens |= has_tokens
        for key, values in counters.items():
            self.counters.setdefault(key, []).extend(values)
        if self.has_tokens or not self.remaining:
            self.ready.set()
        if not self.remaining:
            logger.info("agentic_metrics step=%s %s", self.step, AgenticRewardMetrics.aggregate(self.counters))
        await asyncio.wait_for(self.ready.wait(), timeout=3600)
        return self.has_tokens


_RolloutBatchActor = ray.remote(num_cpus=0)(_RolloutBatch)


class OmniAgentLoopWorkerTQImpl(OmniAgentLoopMixin, _AgentLoopWorkerTQImpl):
    """V1 TransferQueue worker: bind tools, queue outputs, trace, and dump artifacts."""

    _AGENTIC_ROLLOUT_N_FROM_SESSION_ID = True

    def __init__(self, config, *args, **kwargs):
        self._bind_agentic_rollout_config(config)
        super().__init__(config, *args, **kwargs)

    def _agentic_select_traced_samples(self, batch) -> frozenset[int] | None:
        """Select which sample indices this worker traces for the current batch.

        Returns ``None`` only when tracing is disabled or the batch has no ``index``
        column. When tracing is enabled and ``max_samples_per_step_per_worker`` is
        ``None`` or at least the unique sample count, returns *all* unique indices so
        ``_run_prompt`` flips the parent's hardcoded ``trace=False`` to ``True``.
        """
        from verl.utils.logger.rollout_trace import RolloutTraceConfig

        if RolloutTraceConfig.get_backend() is None:
            return None
        try:
            raw_index = _unwrap_non_tensor(batch["index"])
        except Exception:  # noqa: BLE001
            return None
        import numpy as np

        values = raw_index.tolist() if hasattr(raw_index, "tolist") else list(raw_index)
        if not values:
            return frozenset()
        unique_sample_indices = np.unique(values)
        max_samples_per_worker = RolloutTraceConfig.get_instance().max_samples_per_step_per_worker
        if max_samples_per_worker is None or max_samples_per_worker >= len(unique_sample_indices):
            return frozenset(int(value) for value in unique_sample_indices)
        if max_samples_per_worker <= 0:
            return frozenset()
        selected = np.random.choice(unique_sample_indices, int(max_samples_per_worker), replace=False)
        return frozenset(int(value) for value in selected)

    async def generate_sequences(self, batch, decision=None) -> None:
        """Bind the per-call traced-sample selection and dispatch to the V1 parent."""
        token = _AGENTIC_TRACED_SAMPLES.set(self._agentic_select_traced_samples(batch))
        decision_token = _MASK_DECISION.set(decision)
        try:
            await super().generate_sequences(batch)
        finally:
            _MASK_DECISION.reset(decision_token)
            _AGENTIC_TRACED_SAMPLES.reset(token)

    def _run_prompt(self, prompt, sampling_params, trajectory, trace=False):
        """Capture the ContextVar trace decision synchronously before task scheduling."""
        selected = _AGENTIC_TRACED_SAMPLES.get()
        if selected is not None:
            try:
                trace = int(trajectory["sample_index"]) in selected
            except (KeyError, TypeError, ValueError):
                trace = False
        return super()._run_prompt(prompt, sampling_params, trajectory=trajectory, trace=trace)

    async def _run_agent_loop(self, *args, **kwargs):
        decision = _MASK_DECISION.get()
        try:
            return await super()._run_agent_loop(*args, **kwargs)
        finally:
            # A failed session may never reach postprocessing.
            if decision is not None and _MASK_DECISION.get() is not None:
                decision.report.remote(False, {})

    async def _compute_score(self, outputs, kwargs):
        await super()._compute_score(outputs, kwargs)
        fields = outputs[-1].extra_fields
        extras = fields.get("reward_extra_info") or {}
        fields["reward_extra_info"] = extras
        for key in AgenticRewardMetrics.ROLLOUT_KEYS:
            if key in fields:
                extras[key] = float(fields[key])

    async def _agent_loop_postprocess(self, output, validate, **kwargs) -> None:
        """Put outputs into TransferQueue, then dump per-rollout monitoring files."""
        rows = output if isinstance(output, list) else [output]
        sampled_masks = {}
        if not validate:
            has_tokens = any(row.extra_fields.get("rollout_valid") != 0 and any(row.response_mask) for row in rows)
            decision = _MASK_DECISION.get()
            if decision is not None:
                counters = {
                    key: [row.extra_fields[key] for row in rows if key in row.extra_fields]
                    for key in AgenticRewardMetrics.ROLLOUT_KEYS
                }
                pending = decision.report.remote(has_tokens, counters)
                _MASK_DECISION.set(None)
                has_tokens = await pending
            for index, row in enumerate(rows):
                if has_tokens and row.extra_fields.get("rollout_valid") == 0:
                    sampled_masks[index] = row.response_mask
                    row.response_mask = [0] * len(row.response_mask)
        await super()._agent_loop_postprocess(output, validate, **kwargs)
        if validate:
            return
        try:
            relpath = kwargs.get("_agentic_trajectory_relpath")
            if not relpath:
                return
            step = kwargs.get("_agentic_step")
            if step is None:
                step = kwargs.get("global_steps")
            monitoring_rows = list(rows)
            for index, mask in sampled_masks.items():
                monitoring_rows[index] = copy.copy(rows[index])
                monitoring_rows[index].response_mask = mask
            dump_rollout_artifacts(
                tokenizer=self.tokenizer,
                step=step,
                relpath=str(relpath),
                sample_index=kwargs.get("index"),
                raw_prompt=kwargs.get("raw_prompt"),
                outputs=monitoring_rows,
            )
        except Exception as exc:  # noqa: BLE001 - monitoring never blocks training
            logger.warning("Failed to dump agentic rollout artifacts: %s", exc)


OmniAgentLoopWorkerTQ = ray.remote(OmniAgentLoopWorkerTQImpl)


class _ValVizDataProtoManager(AgentLoopManager):
    """Short-lived 1-worker DataProto manager used for holdout viz on the V1 TQ path."""

    def __init__(self, config, *args, **kwargs):
        self.agent_loop_workers_class = ray.remote(OmniAgentLoopWorker)
        super().__init__(config, *args, **kwargs)


class OmniAgentLoopManager(AgentLoopManager):
    """Reuse verl's rollout management, then dump outputs and drop invalid rollouts."""

    def __init__(self, *args, **kwargs):
        config = kwargs.get("config")
        if config is None and args:
            config = args[0]
        # Must set before AgentLoopManager.__init__ creates Ray workers.
        if _transfer_queue_enabled(config):
            self.agent_loop_workers_class = OmniAgentLoopWorkerTQ
        else:
            self.agent_loop_workers_class = ray.remote(OmniAgentLoopWorker)
        if config is not None:
            bind_agentic_image_gen(config)
            bind_run_artifacts(config)
        super().__init__(*args, **kwargs)
        model_path = self.model_config.get("tokenizer_path") or self.model_config.get("path")
        trust_remote_code = bool(self.model_config.get("trust_remote_code", False))
        self._monitor_tokenizer = hf_tokenizer(model_path, trust_remote_code=trust_remote_code)
        self._val_viz_provider = resolve_agentic_val_viz_provider(config)
        self._val_viz_logged_steps: set[int] = set()

    def _run_val_viz_with_dedicated_manager(self, batch):
        viz_config = copy.deepcopy(self.config)
        with open_dict(viz_config.actor_rollout_ref.rollout.agent):
            viz_config.actor_rollout_ref.rollout.agent.num_workers = 1
        viz_manager = _ValVizDataProtoManager.create(
            viz_config,
            self.llm_client,
            teacher_client=getattr(self, "teacher_client", None),
            reward_loop_worker_handles=getattr(self, "reward_loop_worker_handles", None),
        )
        try:
            return viz_manager.generate_sequences(batch)
        finally:
            for worker in getattr(viz_manager, "agent_loop_workers", ()):
                try:
                    ray.kill(worker, no_restart=True)
                except Exception as exc:  # noqa: BLE001
                    logger.debug("Ignoring error killing val_viz worker: %s", exc)

    def _maybe_run_val_viz(self, step, *, dedicated_manager: bool) -> None:
        """Run the configured holdout viz batch once per validation step."""
        if self._val_viz_provider is None:
            return
        try:
            step_i = int(step) if step is not None else -1
        except (TypeError, ValueError):
            step_i = -1
        if step_i in self._val_viz_logged_steps:
            return
        try:
            batch = self._val_viz_provider.build_batch(
                step,
                eos_token_id=getattr(self._monitor_tokenizer, "eos_token_id", None),
                pad_token_id=getattr(self._monitor_tokenizer, "pad_token_id", None),
            )
            _stamp_reward_context(batch, self.config)
            if dedicated_manager or len(batch) % len(self.agent_loop_workers):
                output = self._run_val_viz_with_dedicated_manager(batch)
            else:
                output = super().generate_sequences(batch)
            if output is None or not dump_raw_rollouts(
                tokenizer=self._monitor_tokenizer,
                output=output,
                step=step,
                validate=True,
                write_monitor=False,
            ):
                return
            self._val_viz_logged_steps.add(step_i)
            logger.info("Val holdout viz dumped for step=%s", step_i)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to generate/log val viz rollouts: %s", exc)

    def generate_sequences(self, prompts):
        """Run stock generate, dump, discard invalid rows, and emit rollout metrics.

        Args:
            prompts: ``DataProto`` batch or V1 ``TensorDict``.

        Returns:
            ``DataProto`` with invalid rollouts masked and metrics on
            ``meta_info["agentic_metrics"]`` and ``meta_info["timing"]``, or
            ``None`` on the V1 ``TensorDict`` path.
        """
        validate = _batch_is_validate(prompts)
        step = _batch_step(prompts)
        if validate:
            self._maybe_run_val_viz(step, dedicated_manager=not hasattr(prompts, "meta_info"))
        if not hasattr(prompts, "meta_info"):
            decision = None
            if not validate:
                default_n = self.config.actor_rollout_ref.rollout.n
                sessions = sum(int(_unwrap_non_tensor(row.get("__rollout_n__", default_n))) for row in prompts)
                decision = _RolloutBatchActor.options(max_concurrency=sessions + 1).remote(sessions, step)
            chunks = prompts.chunk(len(self.agent_loop_workers))
            ray.get(
                [
                    worker.generate_sequences.remote(chunk, decision)
                    for worker, chunk in zip(self.agent_loop_workers, chunks, strict=False)
                ]
            )
            return None
        # Stamp inbound rows first: default RayPPOTrainer enables agent_reward_loop
        # (no RM), so AgentLoopWorker._compute_score.remote runs during generate
        # on kwargs built from this extra_info. Post-hoc output stamp is too late.
        _stamp_reward_context(prompts, self.config)
        output = super().generate_sequences(prompts)
        # Streaming _postprocess does not copy input extra_info; stamp output too
        # so NaiveRewardManager / dumps still see composed knobs.
        _stamp_reward_context(output, self.config)
        if not validate:
            # Dump before discard: discard zeros response_mask and hides tool-less prose.
            dump_raw_rollouts(tokenizer=self._monitor_tokenizer, output=output, step=step)
            discard_invalid_rollouts(output)
        metrics = AgenticRewardMetrics.aggregate(output.non_tensor_batch)
        if metrics:
            meta = getattr(output, "meta_info", None)
            if not isinstance(meta, dict):
                output.meta_info = {}
                meta = output.meta_info
            # Keep a dedicated stash for L2 smoke / trainers that read agentic_metrics.
            existing = meta.get("agentic_metrics")
            if isinstance(existing, dict):
                existing.update(metrics)
            else:
                meta["agentic_metrics"] = dict(metrics)
            # Fold into timing so stock PPO's timing_raw.update(meta_info["timing"])
            # carries rollout counters into compute_timing_metrics for every backend.
            timing = meta.get("timing")
            if not isinstance(timing, dict):
                timing = {}
                meta["timing"] = timing
            timing.update(metrics)
            step_i = int(step) if step is not None else None
            logger.info("agentic_metrics step=%s %s", step_i, metrics)
        return output
