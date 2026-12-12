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
"""Per-stage skip classes for the diffusion RL pipeline.

verl's SkipManager protocol (``BaseSkip`` / ``SKIP_REGISTRY`` / ``annotate``)
is stage-agnostic but ships only rollout roles. This module registers the
pipeline stages verl-omni owns -- reward, old/ref log-prob, advantage, actor
update, weight sync -- plus a driver-side rollout replay for the v0 diffusion
trainer. Instances are created by :func:`verl_omni.utils.skip.init_skip_manager`
from the ``omni_skip`` config block; a decorated stage call whose global step is
listed in ``steps`` replays its output from
``{dump_dir}/{experiment}_{project}/{role}/{step}/{call_idx}/`` instead of
running the model forward. ``call_idx`` is the mini-batch ordinal within the
step (always 0 unless the v1 trainer splits the step, ``parameter_sync_step >
1``), mirroring upstream verl's ``rollout_tq`` cache layout.
"""

import json
import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Callable

import torch
from omegaconf import DictConfig, OmegaConf
from verl.protocol import DataProto
from verl.utils.skip import SkipManager
from verl.utils.skip.base_skip import BaseSkip, register_skip
from verl.utils.skip.rollout_skip import RolloutTqSkip

from verl_omni.utils.skip.config import StageAction

logger = logging.getLogger(__name__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))

__all__ = [
    "STAGE_SKIP_ROLES",
    "ActorUpdateSkip",
    "AdvantageSkip",
    "DiffusionRolloutSkip",
    "DiffusionRolloutTqSkip",
    "OldLogProbSkip",
    "RefLogProbSkip",
    "RewardSkip",
    "StageSkip",
    "log_skip_summary",
    "skip_stage_metrics",
]

STAGE_SKIP_ROLES = ("reward", "old_log_prob", "ref_log_prob", "advantage", "actor_update")

PAYLOAD_NAME = "stage_payload.pt"


class StageSkip(BaseSkip):
    """Replay one pipeline stage's cached output for configured steps.

    Cache-miss steps run the real stage and pickle its return value under the
    step directory; cache-hit steps return the pickled value without executing
    the stage. ``cache`` replays the exact step, ``repeat`` the closest dumped
    step, ``empty`` skips the stage without any cache (subclasses define the
    empty return). Skipped calls are counted on the instance for the end-of-run
    summary. A failed dump raises: a silently missing cache would turn a later
    replay into a real run.

    A step's cache holds one slot per stage call (``{step}/{call_idx}/``): the
    v1 separate-async trainer runs ``parameter_sync_step`` mini-batch calls per
    global step, and replaying mini-batch 0's output into mini-batch 1 would
    feed wrong samples to the update. ``repeat`` only considers a step whose
    slots are all dumped (complete cache).
    """

    support_actions = [StageAction.CACHE, StageAction.REPEAT]
    role = ""

    def __init__(self, local_config: DictConfig, global_config: DictConfig) -> None:
        if local_config.action not in self.support_actions:
            supported = [action.value for action in self.support_actions]
            raise ValueError(f"Unsupported action: {local_config.action}. Supported actions are: {supported}")
        self.action = StageAction(local_config.action)
        self.enable = local_config.enable
        self.dump_dir = local_config.dump_dir
        self.steps = local_config.steps
        self.exp_name = global_config.trainer.get("experiment_name", "default_experiment_name")
        self.project_name = global_config.trainer.get("project_name", "default_project_name")
        trainer_mode = OmegaConf.select(global_config, "trainer.v1.trainer_mode", default="sync")
        # The v0 trainer never splits a step, whatever trainer.v1 still says.
        self.calls_per_step = (
            int(OmegaConf.select(global_config, f"trainer.v1.{trainer_mode}.parameter_sync_step", default=1))
            if OmegaConf.select(global_config, "trainer.use_v1", default=False)
            else 1
        )
        self.skipped_calls = 0
        self.skipped_steps: set[int] = set()
        # The decorator reaches meet_precondition once per eligible (non-validation) call,
        # so this tracks mini-batch 0, 1, ... of a split step.
        self._call_step: int | None = None
        self._call_idx = 0

    def meet_precondition(self, step: int, func: Callable, *args, **kwargs) -> bool:
        if self.action == StageAction.EMPTY:
            return True
        self._advance_call_idx(step)
        if self.action == StageAction.CACHE:
            hit = self._payload_path(step, self._call_idx).is_file()
        else:
            hit = self._find_latest_step(step) != -1
        if not hit:
            logger.info(
                "No cached %s output for step %s (call %s) under %s; the stage will run and dump.",
                self.role,
                step,
                self._call_idx,
                self._role_dir(),
            )
        return hit

    def warp_function(self, step: int, func: Callable, *args, **kwargs) -> Any:
        self.skipped_calls += 1
        self.skipped_steps.add(step)
        if self.action == StageAction.EMPTY:
            logger.info("Skipping stage '%s' (empty action) at step %s", self.role, step)
            return self.empty_result(*args, **kwargs)

        load_step = step if self.action == StageAction.CACHE else self._find_latest_step(step)
        payload_path = self._payload_path(load_step, self._call_idx)
        logger.info("Replaying %s output at step %s from %s", self.role, step, payload_path)
        return torch.load(payload_path, map_location="cpu", weights_only=False)

    def prepare_data(self, step: int, result: Any, *args, **kwargs) -> None:
        payload_path = self._payload_path(step, self._call_idx)
        payload_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = payload_path.with_suffix(".tmp")
        torch.save(result, tmp_path)
        # Atomic swap so meet_precondition never sees a partial dump.
        os.replace(tmp_path, payload_path)
        logger.info("Dumped %s output at step %s to %s", self.role, step, payload_path)

    def empty_result(self, *args, **kwargs) -> Any:
        """Return the stand-in value used when the stage is skipped via the ``empty`` action."""
        raise NotImplementedError(f"Stage '{self.role}' does not support the empty action")

    def _advance_call_idx(self, step: int) -> None:
        """Advance the mini-batch ordinal: restart at 0 when the step changes."""
        if step != self._call_step:
            self._call_step = step
            self._call_idx = 0
        else:
            self._call_idx += 1

    def _role_dir(self) -> Path:
        return Path(self.dump_dir).expanduser().resolve() / f"{self.exp_name}_{self.project_name}" / self.role

    def _payload_path(self, step: int, call_idx: int) -> Path:
        return self._role_dir() / str(step) / str(call_idx) / PAYLOAD_NAME

    def _step_cache_complete(self, step: int) -> bool:
        return all(self._payload_path(step, i).is_file() for i in range(self.calls_per_step))

    def _find_latest_step(self, step: int) -> int:
        """Prefer the exact step, else the closest dumped step below, else above; -1 if none."""
        if self._step_cache_complete(step):
            return step
        role_dir = self._role_dir()
        names = [child.name for child in role_dir.iterdir()] if role_dir.is_dir() else []
        available = sorted(int(n) for n in names if n.isdigit() and self._step_cache_complete(int(n)))
        smaller = [s for s in available if s < step]
        if smaller:
            return smaller[-1]
        larger = [s for s in available if s > step]
        return larger[0] if larger else -1


@register_skip("reward")
class RewardSkip(StageSkip):
    """Cache/replay colocated reward-model scores (``omni_skip.reward``)."""

    role = "reward"


@register_skip("old_log_prob")
class OldLogProbSkip(StageSkip):
    """Cache/replay recomputed old log-probs (``omni_skip.old_log_prob``)."""

    role = "old_log_prob"


@register_skip("ref_log_prob")
class RefLogProbSkip(StageSkip):
    """Cache/replay reference-policy outputs: ref log-probs (policy gradient) or ref noise
    preds (direct preference), whichever the configured trainer computes (``omni_skip.ref_log_prob``)."""

    role = "ref_log_prob"


@register_skip("advantage")
class AdvantageSkip(StageSkip):
    """Cache/replay driver-computed advantages (``omni_skip.advantage``)."""

    role = "advantage"


@register_skip("actor_update")
class ActorUpdateSkip(StageSkip):
    """Skip the actor update (``omni_skip.actor_update``).

    ``empty`` no-ops the update and returns empty metrics so the metrics
    pipeline still runs; ``cache``/``repeat`` replay the metrics of an earlier
    real update. No checkpoint is written from a skipped update.
    """

    role = "actor_update"
    support_actions = [StageAction.CACHE, StageAction.REPEAT, StageAction.EMPTY]

    def empty_result(self, *args, **kwargs) -> DataProto:
        return DataProto.from_single_dict(data={}, meta_info={"metrics": {}})


@register_skip("rollout")
class DiffusionRolloutSkip(StageSkip):
    """Driver-side rollout replay for the v0 diffusion trainer.

    The diffusion agent loop echoes the prompt batch's ``non_tensor_batch``
    (uid, dataset metadata) into its output and the trainer unions output with
    the fresh batch, so a cached generation is re-stamped with the current
    call's non-tensor fields before it is returned.

    Raises:
        TypeError: If a cached result is not a DataProto.
        ValueError: If the cached and current batches have different row counts.
    """

    def __init__(self, local_config: DictConfig, global_config: DictConfig) -> None:
        super().__init__(local_config, global_config)
        size = OmegaConf.select(global_config, "data.gen_batch_size")
        if size is None:
            size = OmegaConf.select(global_config, "data.train_batch_size", default=0)
        n = OmegaConf.select(global_config, "actor_rollout_ref.rollout.n", default=0)
        prompt = OmegaConf.select(global_config, "data.max_prompt_length", default=0)
        response = OmegaConf.select(global_config, "data.max_response_length", default=0)
        self.role = f"GBS{size}_N{n}_in{prompt}_out{response}"
        trainer_type = OmegaConf.select(global_config, "algorithm.trainer_type", default="policy_gradient")
        self.composite = trainer_type == "policy_gradient" and bool(
            OmegaConf.select(global_config, "trainer.train_ar", default=False)
        )
        self.repeats = n
        if self.composite:
            m = OmegaConf.select(global_config, "actor_rollout_ref.rollout.m", default=1)
            self.role += f"_AR{m}"
        self.filename = "generations.pt" if self.composite else "gen_batch.dp"

    def _step_cache_complete(self, step: int) -> bool:
        directory = self._role_dir() / str(step)
        return (directory / self.filename).is_file() and (directory / "meta.json").is_file()

    def meet_precondition(self, step: int, func: Callable, *args, **kwargs) -> bool:
        if self.action == StageAction.CACHE:
            return self._step_cache_complete(step)
        return self._find_latest_step(step) != -1

    def prepare_data(self, step: int, result: DataProto | tuple[DataProto, DataProto], *args, **kwargs) -> None:
        directory = self._role_dir() / str(step)
        try:
            directory.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=directory) as tmp:
                staging = Path(tmp)
                if self.composite:
                    torch.save(result, staging / self.filename)
                else:
                    result.save_to_disk(staging / self.filename)
                (staging / "meta.json").write_text(json.dumps({"global_steps": step}))
                # When repairing an incomplete cache, publish its missing file last.
                names = (self.filename, "meta.json")
                if (directory / "meta.json").is_file():
                    names = ("meta.json", self.filename)
                for name in names:
                    (staging / name).replace(directory / name)
        except Exception as exc:
            logger.warning(
                "Could not cache V0 rollout at step %s in %s: %s: %s", step, directory, type(exc).__name__, exc
            )

    def warp_function(self, step: int, func: Callable, *args, **kwargs) -> DataProto | tuple[DataProto, DataProto]:
        load_step = step if self.action == StageAction.CACHE else self._find_latest_step(step)
        path = self._role_dir() / str(load_step) / self.filename
        gen_batch = kwargs["prompts"] if "prompts" in kwargs else args[1]
        if self.composite:
            ar_batch, diffusion_batch = torch.load(path, map_location="cpu", weights_only=False)
            return self._restamp(ar_batch, gen_batch), self._restamp(
                diffusion_batch, gen_batch.repeat(self.repeats, interleave=True)
            )
        return self._restamp(DataProto.load_from_disk(path), gen_batch)

    @staticmethod
    def _restamp(result: DataProto, gen_batch: DataProto) -> DataProto:
        if not isinstance(result, DataProto):
            raise TypeError(f"Diffusion rollout replay requires a DataProto cache, got {type(result).__name__}.")
        if len(result) != len(gen_batch):
            raise ValueError(
                f"Diffusion rollout replay has {len(result)} cached rows but {len(gen_batch)} prompt rows. "
                "Use a fresh dump directory after changing the batch size."
            )
        result.non_tensor_batch.update(gen_batch.non_tensor_batch)
        return result


@register_skip("rollout_tq")
class DiffusionRolloutTqSkip(RolloutTqSkip):
    """V1 rollout replay with a stable row order.

    Intentionally replaces verl's process-wide ``rollout_tq`` registration
    so its existing replay-buffer annotation dumps diffusion rows in order.
    Upstream assigns replayed session ids by dumped key order, and
    ``ReplayBuffer.sample`` returns keys in arbitrary storage order. Dumping in
    canonical order keeps every replayed row where the record pass had it, so
    stage caches stay paired with the samples that produced them.
    """

    def prepare_data(self, step: int, batch: Any, global_steps: int) -> None:
        from verl_omni.trainer.diffusion.v1.tq_utils import canonicalize_diffusion_tq_meta

        super().prepare_data(step, canonicalize_diffusion_tq_meta(batch), global_steps)


def skip_stage_metrics() -> dict[str, int]:
    """End-of-run counters: calls skipped and distinct steps skipped per enabled stage."""
    metrics: dict[str, int] = {}
    for role in STAGE_SKIP_ROLES:
        instance = SkipManager.skip_instances.get(role)
        if instance is not None:
            metrics[f"skip/{role}/calls"] = instance.skipped_calls
            metrics[f"skip/{role}/steps"] = len(instance.skipped_steps)
    return metrics


def log_skip_summary(tracking_logger: Any, step: int) -> None:
    """Log the end-of-run per-stage counters; a no-op when no stage role is enabled."""
    metrics = skip_stage_metrics()
    if metrics:
        tracking_logger.log(data=metrics, step=step)
        logger.info("Stage skip summary: %s", metrics)
