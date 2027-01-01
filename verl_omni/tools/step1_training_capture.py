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

"""Opt-in capture of one synchronous diffusion training step on a single actor rank.

The actor hands off its snapshots through a private file. The driver adds the
pre-reduction rewards and trainer metrics before publishing the run manifest.
"""

from __future__ import annotations

import hashlib
import json
import os
from contextvars import ContextVar
from functools import wraps
from numbers import Integral
from pathlib import Path
from uuid import uuid4

import torch
from torch.distributed.tensor import DTensor

STEP1_CAPTURE_DIR_ENV = "VERL_OMNI_STEP1_CAPTURE_DIR"
STEP1_ROW_KEY = "_step1_trajectory_key"
_CAPTURE_BATCH = "_step1_capture_batch"
_ACTIVE: ContextVar[_ActorCapture | None] = ContextVar("step1_actor", default=None)


def _snapshot(tensor: torch.Tensor) -> torch.Tensor:
    if isinstance(tensor, DTensor):
        local = tensor.to_local()
        if local.shape != tensor.shape:
            raise ValueError("Step-1 capture requires a complete local tensor")
        tensor = local
    return tensor.detach().to(device="cpu", copy=True, memory_format=torch.contiguous_format)


def _trainable_parameters(engine):
    named = {name: p for name, p in engine.module.named_parameters() if p.requires_grad}
    optimized = [id(p) for group in engine.optimizer.param_groups for p in group["params"] if p.requires_grad]
    if not named or len(optimized) != len(named) or set(optimized) != {id(p) for p in named.values()}:
        raise ValueError("Step-1 capture requires one optimizer covering each trainable parameter exactly once")
    return named


class _ActorCapture:
    def __init__(self, engine, num_timesteps):
        if torch.distributed.is_initialized() and torch.distributed.get_world_size() != 1:
            raise ValueError("Step-1 capture requires a single actor rank")
        self.engine = engine
        self.params = _trainable_parameters(engine)
        self.slots = list(range(num_timesteps))
        self.rows = {}
        self.updates = []
        self.microbatches = []

    def observe_forward(self, batch, slot):
        keys = list(batch[STEP1_ROW_KEY])
        if not self.microbatches or self.microbatches[-1]["rows"] != keys:
            self.microbatches.append({"rows": keys, "timesteps": []})
            for index, key in enumerate(keys):
                if key in self.rows:
                    raise ValueError(f"Repeated training row {key}")
                self.rows[key] = {
                    "trajectories": {
                        name: _snapshot(batch[name][index])
                        for name in ("all_latents", "all_timesteps", "rollout_log_probs", "old_log_probs")
                    },
                    "reductions": {
                        name: _snapshot(batch[name][index])
                        for name in ("sample_level_rewards", "advantages", "returns")
                    },
                }
        self.microbatches[-1]["timesteps"].append(slot)

    def observe_update(self, step):
        if not self.microbatches:
            raise ValueError("Optimizer update without captured training forwards")
        if any(sorted(batch["timesteps"]) != self.slots for batch in self.microbatches):
            raise ValueError("Expected every timestep slot once per training microbatch")
        if self.updates:
            first = self.updates[0]["gradients"]
            for name, param in self.params.items():
                if (param.grad is None) != (first[name] is None):
                    raise ValueError(f"Gradient presence changed for {name!r} at update {len(self.updates)}")
        gradients = {name: None if p.grad is None else _snapshot(p.grad) for name, p in self.params.items()}
        parameters = {}

        def after_step(optimizer, args, kwargs):
            if parameters:
                raise RuntimeError("Multiple optimizer steps for one gradient snapshot")
            parameters.update({name: _snapshot(p) for name, p in self.params.items()})

        # The optimizer's pre-hook would see clipped gradients. Nonfinite norms skip step entirely.
        with self.engine.optimizer.register_step_post_hook(after_step):
            result = step(self.engine)
        if not parameters:
            raise RuntimeError("Step-1 optimizer update was skipped")
        self.updates.append(
            {
                "microbatches": self.microbatches,
                "stepped": True,
                "gradients": gradients,
                "parameters": parameters,
            }
        )
        self.microbatches = []
        return result


def _install_actor(worker, engine, root):
    train = worker.train_mini_batch
    forward = engine.forward_step
    step = engine.optimizer_step

    @wraps(train)
    def train_with_capture(self, data):
        if _CAPTURE_BATCH not in data:
            return train(self, data)
        if not isinstance(self.engine, engine):
            raise ValueError("Step-1 capture requires the PPO Diffusers FSDP engine")
        if "rollout_is_weights" in data:
            raise ValueError("Step-1 capture does not cover rollout_is_weights")
        capture = _ActorCapture(self.engine, data["all_timesteps"].shape[1])
        token = _ACTIVE.set(capture)
        try:
            result = train(self, data)
        finally:
            _ACTIVE.reset(token)
        if capture.microbatches or not capture.updates:
            raise ValueError("Incomplete step-1 optimizer capture")
        with (root / "actor.pt").open("xb") as stream:
            torch.save({"rows": capture.rows, "updates": capture.updates}, stream)
        return result

    @wraps(forward)
    def forward_with_capture(self, micro_batch, loss_function, forward_only, step):
        capture = _ACTIVE.get()
        if capture is not None and self is capture.engine and not forward_only:
            capture.observe_forward(micro_batch, step)
        return forward(self, micro_batch, loss_function, forward_only, step)

    @wraps(step)
    def step_with_capture(self):
        capture = _ACTIVE.get()
        if capture is None or self is not capture.engine:
            return step(self)
        return capture.observe_update(step)

    worker.train_mini_batch = train_with_capture
    engine.forward_step = forward_with_capture
    engine.optimizer_step = step_with_capture


class _DriverCapture:
    def __init__(self, meta, data, order):
        self.keys = [str(meta.keys[i]) for i in order]
        if not self.keys or len(set(self.keys)) != len(self.keys):
            raise ValueError("Expected distinct training trajectory keys")
        observed = data.non_tensor_batch.get(STEP1_ROW_KEY)
        if observed is None or observed.tolist() != self.keys:
            raise ValueError("TQ row identities from rollout must match the requested training keys in order")
        self.prompts = {}
        self.rewards = {}
        versions = set()
        for i, (index, uid) in enumerate(zip(order, data.non_tensor_batch["uid"], strict=True)):
            tag = meta.tags[index]
            if tag.get("is_padding", False) or self.keys[i].rsplit("_", 2)[0] != uid:
                raise ValueError("Padded or misaligned training trajectory")
            for name in ("min_global_steps", "max_global_steps", "gen_batch_seq", "prompt_index"):
                value = tag[name]
                if not isinstance(value, Integral) or isinstance(value, bool) or value < 0:
                    raise ValueError(f"Invalid trajectory tag {name}")
            versions.update((tag["min_global_steps"], tag["max_global_steps"]))
            tokens = data.batch["prompts"][i].tolist()
            digest = hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest()
            prompt = {
                "position": [int(tag["gen_batch_seq"]), int(tag["prompt_index"])],
                "input_id": f"sha256:{digest}",
            }
            if self.prompts.setdefault(str(uid), prompt) != prompt:
                raise ValueError(f"Inconsistent prompt identity for {uid}")
        if len(versions) != 1:
            raise ValueError("Expected one rollout model version for the whole training batch")
        self.model_step = int(versions.pop())

    def publish(self, root, config_id, metrics):
        actor_file = root / "actor.pt"
        payload = torch.load(actor_file, map_location="cpu", weights_only=True)
        if payload["rows"].keys() != self.rewards.keys() or self.rewards.keys() != set(self.keys):
            raise ValueError("Rewards and actor inputs must cover the complete sampled batch")
        for key, reward in self.rewards.items():
            payload["rows"][key]["rewards"] = {"rm_scores": reward}
        payload["reductions"] = {
            name: torch.tensor(metrics[name], dtype=torch.float64)
            for name in ("critic/rewards/mean", "critic/rewards/min", "critic/rewards/max")
        }
        target = root / "tensors.pt"
        with target.open("xb") as stream:
            torch.save(payload, stream)
        with target.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        manifest = {
            "version": 1,
            "run_id": uuid4().hex,
            "config_id": config_id,
            "global_step": 1,
            "model_step": self.model_step,
            "actor_world_size": 1,
            "source_root": str(root),
            "payload": target.name,
            "payload_sha256": digest,
            "prompts": self.prompts,
        }
        actor_file.unlink()
        temporary = root / "run.json.tmp"
        temporary.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temporary.rename(root / "run.json")


def _validate_trainer(trainer):
    actor = trainer.config.actor_rollout_ref.actor
    algorithm = trainer.config.algorithm
    if trainer.trainer_mode != "sync" or trainer.parameter_sync_step != 1 or actor.ppo_epochs != 1:
        raise ValueError("Step-1 capture requires V1 sync with a single unpadded pass")
    if algorithm.get("trainer_type", "policy_gradient") != "policy_gradient":
        raise ValueError("Step-1 capture requires policy-gradient training")
    if actor.diffusion_loss.loss_mode != "flow_grpo" or algorithm.get("adv_estimator") != "flow_grpo":
        raise ValueError("Step-1 capture requires the flow_grpo loss and advantage estimator")
    if trainer.use_reference_policy or trainer.use_teacher_policy or actor.use_distill_loss:
        raise ValueError("Step-1 capture requires Flow-GRPO without KL or distillation")
    if trainer.actor_rollout_wg.world_size != 1:
        raise ValueError("Step-1 capture requires a single actor rank")
    if trainer.worker_side_trajectory or actor.enable_timestep_staging or trainer.reuse_proximal_anchor:
        raise ValueError("Disable worker-side trajectory, timestep staging and proximal anchor reuse for capture")
    for correction in (algorithm.get("rollout_correction"), actor.rollout_correction):
        if correction and any(correction.get(key) for key in ("bypass_mode", "rollout_is", "rollout_rs")):
            raise ValueError("Disable rollout correction (bypass, IS and RS) for step-1 capture")
    if trainer.skip_old_log_prob or not trainer.config.actor_rollout_ref.rollout.calculate_log_probs:
        raise ValueError("Step-1 capture needs rollout log-probs and normal actor recomputation")


def _install_driver(trainer, sort_keys, root, config_id):
    train = trainer._train_sampled_batch
    advantage = trainer._compute_advantage
    compute_metrics = trainer._compute_metrics

    @wraps(train)
    def train_with_capture(self, metrics, timing_raw, batch_meta, data=None, teacher_handle=None):
        if self.global_steps != 1:
            return train(self, metrics, timing_raw, batch_meta, data, teacher_handle)
        _validate_trainer(self)
        root.mkdir(mode=0o700, parents=True, exist_ok=False)
        if data is None:
            data = self._read_training_batch(batch_meta)
        if _CAPTURE_BATCH in data.meta_info or _CAPTURE_BATCH in data.non_tensor_batch or _CAPTURE_BATCH in data.batch:
            raise ValueError(f"Reserved capture key {_CAPTURE_BATCH} already present")
        capture = _DriverCapture(batch_meta, data, sort_keys(batch_meta))
        data.meta_info[_CAPTURE_BATCH] = True
        self._step1_capture = capture
        try:
            result = train(self, metrics, timing_raw, batch_meta, data, teacher_handle)
        finally:
            data.meta_info.pop(_CAPTURE_BATCH)
            del self._step1_capture
        self._step1_pending = capture
        return result

    @wraps(advantage)
    def advantage_with_capture(self, data):
        if self.global_steps == 1:
            if "_balance_is_pad" in data.non_tensor_batch:
                raise ValueError("Step-1 capture does not support padded training rows")
            self._step1_capture.rewards = dict(
                zip(data.non_tensor_batch[STEP1_ROW_KEY], _snapshot(data.batch["rm_scores"]), strict=True)
            )
        return advantage(self, data)

    @wraps(compute_metrics)
    def metrics_with_capture(self, batch_meta, metrics, timing_raw, global_steps, epoch):
        if global_steps == 1:
            capture = self._step1_pending
            del self._step1_pending
        result = compute_metrics(self, batch_meta, metrics, timing_raw, global_steps, epoch)
        if global_steps == 1:
            capture.publish(root, config_id, metrics)
        return result

    trainer._train_sampled_batch = train_with_capture
    trainer._compute_advantage = advantage_with_capture
    trainer._compute_metrics = metrics_with_capture


def install_step1_capture() -> None:
    """Install the step-1 observer in a fresh Ray job sharing a new capture directory."""
    directory = os.environ.get(STEP1_CAPTURE_DIR_ENV)
    if not directory:
        return
    root = Path(directory)
    config_id = os.environ.get("VERL_OMNI_STEP1_CONFIG_ID", "")
    if not root.is_absolute() or not config_id.strip():
        raise ValueError("Set an absolute VERL_OMNI_STEP1_CAPTURE_DIR and a nonempty VERL_OMNI_STEP1_CONFIG_ID")

    from verl_omni.trainer.diffusion.v1.tq_utils import sort_diffusion_tq_meta_keys
    from verl_omni.trainer.diffusion.v1.trainer_base import PolicyGradientDiffusionTrainerV1
    from verl_omni.workers.engine.fsdp.diffusers_impl import PPODiffusersFSDPEngine
    from verl_omni.workers.engine_workers import TrainingWorker

    trainer = PolicyGradientDiffusionTrainerV1
    if getattr(trainer._train_sampled_batch, "__step1_capture__", False):
        return
    _install_driver(trainer, sort_diffusion_tq_meta_keys, root, config_id)
    _install_actor(TrainingWorker, PPODiffusersFSDPEngine, root)
    trainer._train_sampled_batch.__step1_capture__ = True
