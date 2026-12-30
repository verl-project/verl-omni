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

"""Step-1 hook tests with CPU autograd, verl batch splitting and the offline comparator."""

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from verl import DataProto
from verl.utils.tensor import tensordict_utils as tu


@pytest.fixture
def capture(monkeypatch):
    repo = Path(__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(str(repo / "verl_omni/tools"))
    monkeypatch.syspath_prepend(str(repo / "tools/consistency_checking"))
    import step1_training_capture

    return step1_training_capture


def _fixture(path):
    scalar = {"dtype": "float64", "shape": []}
    pair = {"dtype": "float32", "shape": [2]}
    param = {"dtype": "float32", "shape": [1]}
    spec = {
        "version": 1,
        "config_id": "cpu",
        "model_step": 0,
        "prompts": [
            {"position": [0, i], "input_id": "sha256:" + hashlib.sha256(f"[{i},9]".encode()).hexdigest()}
            for i in range(2)
        ],
        "updates": [[{"rows": [[0, i, j, 0]], "timesteps": [0, 1]} for j in range(2)] for i in range(2)],
        "fields": {
            "rewards": {"rm_scores": param},
            "reductions": {
                "critic/rewards/mean": scalar,
                "critic/rewards/min": scalar,
                "critic/rewards/max": scalar,
                "advantages": {**pair, "scope": "row"},
                "returns": {**pair, "scope": "row"},
                "sample_level_rewards": {**pair, "scope": "row"},
            },
            "trajectories": {
                "all_timesteps": {"dtype": "int64", "shape": [2]},
                "all_latents": {"dtype": "bfloat16", "shape": [3]},
                "rollout_log_probs": pair,
                "old_log_probs": pair,
            },
            "gradients": {"weight": param, "unused": None},
            "parameters": {"weight": param, "unused": param},
        },
    }
    path.write_text(json.dumps(spec))
    return path


def _batch(prefix):
    uids = [f"{prefix}_{i}" for i in range(2) for _ in range(2)]
    keys = [f"{uid}_{i % 2}_0" for i, uid in enumerate(uids)]
    tags = [
        {"gen_batch_seq": 0, "prompt_index": i // 2, "min_global_steps": 0, "max_global_steps": 0} for i in range(4)
    ]
    meta = SimpleNamespace(keys=keys[::-1], tags=tags[::-1])
    data = DataProto.from_dict(
        tensors={
            "prompts": torch.tensor([[0, 9], [0, 9], [1, 9], [1, 9]]),
            "rm_scores": torch.arange(1, 5, dtype=torch.float32)[:, None],
            "all_timesteps": torch.tensor([[800, 400]]).expand(4, 2),
            "all_latents": torch.arange(1, 13, dtype=torch.bfloat16).view(4, 3),
            "rollout_log_probs": torch.ones(4, 2),
            "old_log_probs": torch.zeros(4, 2),
        },
        non_tensors={"uid": np.array(uids, dtype=object)},
    )
    return meta, data


@pytest.fixture
def run(capture, monkeypatch, tmp_path):
    def build(name, enabled=True):
        root = tmp_path / name
        meta, batch = _batch(name)
        if enabled:
            batch.non_tensor_batch[capture.STEP1_ROW_KEY] = np.array(meta.keys[::-1], dtype=object)

        class Engine:
            def __init__(self):
                self.module = torch.nn.Module()
                self.module.weight = torch.nn.Parameter(torch.ones(1))
                self.module.unused = torch.nn.Parameter(torch.zeros(1))
                self.module.frozen = torch.nn.Parameter(torch.zeros(1), requires_grad=False)
                self.optimizer = torch.optim.SGD(self.module.parameters(), lr=0.25)

            def forward_step(self, micro_batch, loss_function, forward_only, step):
                value = micro_batch["all_latents"][:, step].float() * micro_batch["advantages"][:, step]
                return (self.module.weight * value).sum()

            def optimizer_step(self):
                norm = torch.nn.utils.clip_grad_norm_(self.module.parameters(), 1.0)
                if torch.isfinite(norm):
                    self.optimizer.step()
                return norm

        class Worker:
            engine = Engine()
            order = None
            slots = (0, 1)

            def train_mini_batch(self, data):
                if self.order is not None:
                    data = tu.index_select_tensor_dict(data, torch.tensor(self.order))
                for mini in tu.make_iterator(data, mini_batch_size=2, epochs=1, seed=42):
                    self.engine.optimizer.zero_grad()
                    for micro in tu.chunk_tensordict(mini, 2):
                        for slot in self.slots:
                            self.engine.forward_step(
                                micro, loss_function=None, forward_only=False, step=slot
                            ).backward()
                    self.engine.optimizer_step()
                return "updated"

        class Trainer:
            trainer_mode = "sync"
            parameter_sync_step = 1
            global_steps = 1
            worker_side_trajectory = False
            reuse_proximal_anchor = False
            worker = Worker()
            actor_rollout_wg = SimpleNamespace(world_size=1)
            skip_old_log_prob = False
            use_reference_policy = False
            use_teacher_policy = False
            config = OmegaConf.load(
                Path(__file__).resolve().parents[2] / "verl_omni/trainer/config/_generated_diffusion_trainer.yaml"
            )
            config.actor_rollout_ref.rollout.calculate_log_probs = True

            def _read_training_batch(self, batch_meta):
                return batch

            def _compute_advantage(self, data):
                rewards = data.batch["rm_scores"].expand(-1, 2)
                data.batch["sample_level_rewards"] = rewards
                data.batch["advantages"] = rewards - 0.5
                data.batch["returns"] = rewards - 0.5
                return data

            def _update_actor(self, data):
                return self.worker.train_mini_batch(data.to_tensordict())

            def _compute_metrics(self, batch_meta, metrics, timing_raw, global_steps, epoch):
                for op in ("mean", "min", "max"):
                    metrics[f"critic/rewards/{op}"] = getattr(batch.batch["rm_scores"], op)().item()

            def _train_sampled_batch(self, metrics, timing_raw, batch_meta, data=None, teacher_handle=None):
                if data is None:
                    data = self._read_training_batch(batch_meta)
                return self._update_actor(self._compute_advantage(data))

            def execute(self):
                assert self._train_sampled_batch({}, {}, meta) == "updated"
                self._compute_metrics(meta, {}, {}, self.global_steps, 0)
                return self.worker.engine.module.weight.detach().clone()

        modules = {
            "trainer.diffusion.v1.trainer_base": {"PolicyGradientDiffusionTrainerV1": Trainer},
            "trainer.diffusion.v1.tq_utils": {
                "sort_diffusion_tq_meta_keys": lambda m: list(reversed(range(len(m.keys))))
            },
            "workers.engine.fsdp.diffusers_impl": {"PPODiffusersFSDPEngine": Engine},
            "workers.engine_workers": {"TrainingWorker": Worker},
        }
        for module, attrs in modules.items():
            monkeypatch.setitem(sys.modules, f"verl_omni.{module}", SimpleNamespace(**attrs))
        monkeypatch.delenv("VERL_OMNI_STEP1_CAPTURE_DIR", raising=False)
        if enabled:
            monkeypatch.setenv("VERL_OMNI_STEP1_CAPTURE_DIR", str(root))
            monkeypatch.setenv("VERL_OMNI_STEP1_CONFIG_ID", "cpu")
        capture.install_step1_capture()
        capture.install_step1_capture()
        return Trainer(), meta, batch, root

    return build


def test_capture_matches_fixture_and_preserves_training(run, tmp_path):
    from compare_step1_training import compare_step1

    fixture = _fixture(tmp_path / "fixture.json")
    baseline, _, _, disabled = run("disabled", enabled=False)
    expected = baseline.execute()
    assert not disabled.exists()
    roots = []
    for name in ("left", "right"):
        trainer, _, batch, root = run(name)
        state = torch.get_rng_state()
        original_columns = set(batch.non_tensor_batch)
        torch.testing.assert_close(trainer.execute(), expected, rtol=0, atol=0)
        torch.testing.assert_close(torch.get_rng_state(), state)
        assert set(batch.non_tensor_batch) == original_columns
        assert not batch.meta_info
        assert {p.name for p in root.iterdir()} == {"run.json", "tensors.pt"}
        roots.append(root)
    report = compare_step1(fixture, *roots)
    assert report["status"] == "exact", report
    assert {k: v["exact"] for k, v in report["coverage"].items()} == {
        "rewards": 4,
        "reductions": 15,
        "trajectories": 16,
        "gradients": 4,
        "parameters": 4,
    }
    payload = torch.load(roots[0] / "tensors.pt", weights_only=True)
    first, second = payload["updates"]
    # The first two trajectories contribute (1+2)*0.5 and (4+5)*1.5 before clipping to 1.
    torch.testing.assert_close(first["gradients"]["weight"], torch.tensor([15.0]))
    torch.testing.assert_close(first["parameters"]["weight"], torch.tensor([0.75]))
    torch.testing.assert_close(second["parameters"]["weight"], expected)
    assert first["gradients"]["unused"] is None
    trainer.global_steps = 2
    trainer.execute()
    assert compare_step1(fixture, *roots)["status"] == "exact"


def test_actual_microbatch_order_tracks_session_not_prompt(run, tmp_path):
    from compare_step1_training import compare_step1

    fixture = _fixture(tmp_path / "fixture.json")
    left, _, _, a = run("a")
    right, _, _, b = run("b")
    right.worker.order = [1, 0, 2, 3]
    left.execute()
    right.execute()
    report = compare_step1(fixture, a, b)
    assert report["status"] == "mismatch"
    assert report["order_matches_fixture"] == {"left": True, "right": False}
    assert not report["differences"]


@pytest.mark.parametrize("swap", [False, True], ids=["missing-writer-key", "swapped-sessions"])
def test_require_writer_identity_before_binding(run, capture, swap):
    trainer, _, data, root = run("identity")
    if swap:
        data.reorder(torch.tensor([1, 0, 2, 3]))
    else:
        del data.non_tensor_batch[capture.STEP1_ROW_KEY]
    with pytest.raises(ValueError, match="TQ row identities"):
        trainer.execute()
    assert trainer.worker.engine.module.weight.item() == 1.0
    assert not (root / "run.json").exists()


@pytest.mark.parametrize("active_update", [0, 1])
def test_reject_changing_gradient_presence(run, active_update):
    trainer, _, _, root = run("varying-gradient")
    engine = trainer.worker.engine
    forward = engine.forward_step

    def conditional_forward(micro_batch, loss_function, forward_only, step):
        loss = forward(micro_batch, loss_function, forward_only, step)
        prompt_index = micro_batch["prompts"][0, 0].item()
        return loss + engine.module.unused.sum() if prompt_index == active_update else loss

    engine.forward_step = conditional_forward
    completed_steps = []
    with engine.optimizer.register_step_post_hook(lambda *_: completed_steps.append(True)):
        with pytest.raises(ValueError, match="Gradient presence changed for 'unused' at update 1"):
            trainer.execute()
    assert len(completed_steps) == 1
    assert not (root / "run.json").exists()


def test_learning_rate_change_first_appears_in_updated_parameters(run, tmp_path):
    from compare_step1_training import compare_step1

    fixture = _fixture(tmp_path / "fixture.json")
    left, _, _, a = run("a")
    right, _, _, b = run("b")
    right.worker.engine.optimizer.param_groups[0]["lr"] = 0.125
    left.execute()
    right.execute()
    report = compare_step1(fixture, a, b)
    assert report["status"] == "mismatch"
    assert report["earliest_optimizer_divergence"] == {"update": 0, "kind": "parameters"}
    assert {d["kind"] for d in report["differences"]} == {"parameters"}


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("padding", "padded"),
        ("mixed_versions", "model version"),
        ("uid", "misaligned"),
        ("staging", "staging"),
        ("epochs", "single unpadded pass"),
        ("async", "V1 sync"),
        ("worker_rank", "single actor rank"),
        ("incomplete", "trainable parameter"),
        ("row", "complete sampled batch"),
        ("slot", "timestep slot"),
        ("duplicate", "Repeated training row"),
        ("bypass", "rollout correction"),
        ("driver_rank", "single actor rank"),
        ("log_probs", "rollout log-probs"),
        ("trainer_type", "policy-gradient"),
    ],
)
def test_reject_unsupported_or_incomplete_capture(run, case, message, monkeypatch):
    trainer, meta, data, root = run(case)
    if case == "padding":
        data.non_tensor_batch["_balance_is_pad"] = np.array([False, False, False, True])
    elif case == "mixed_versions":
        meta.tags[0]["max_global_steps"] = 1
    elif case == "uid":
        data.non_tensor_batch["uid"][0] = "bad"
    elif case == "staging":
        trainer.config.actor_rollout_ref.actor.enable_timestep_staging = True
    elif case == "epochs":
        trainer.config.actor_rollout_ref.actor.ppo_epochs = 2
    elif case == "async":
        trainer.trainer_mode = "separate_async"
    elif case == "worker_rank":
        monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
        monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 2)
    elif case == "incomplete":
        trainer.worker.engine.optimizer.param_groups[0]["params"].pop(0)
    elif case == "row":
        trainer.worker.order = [0, 1]
    elif case == "slot":
        trainer.worker.slots = (0, 0)
    elif case == "duplicate":
        trainer.worker.order = [0, 1, 0, 1]
    elif case == "bypass":
        trainer.config.algorithm["rollout_correction"]["bypass_mode"] = True
    elif case == "driver_rank":
        trainer.actor_rollout_wg.world_size = 2
    elif case == "log_probs":
        trainer.config.actor_rollout_ref.rollout.calculate_log_probs = False
    elif case == "trainer_type":
        trainer.config.algorithm["trainer_type"] = "direct_preference"
    else:
        raise AssertionError(case)
    with pytest.raises(ValueError, match=message):
        trainer.execute()
    assert not (root / "run.json").exists()


def test_skipped_optimizer_does_not_publish_or_leak_hooks(run, capture):
    trainer, _, data, root = run("skip")
    data.batch["all_latents"][0, 0] = torch.inf
    with pytest.raises(RuntimeError, match="skipped"):
        trainer.execute()
    assert not data.meta_info
    assert capture._ACTIVE.get() is None
    assert not (root / "run.json").exists()
    assert not trainer.worker.engine.optimizer._optimizer_step_post_hooks
    assert not hasattr(trainer, "_step1_capture")


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        ("actor_rollout_ref.actor.diffusion_loss.loss_mode", "flow_dppo", "flow_grpo loss"),
        ("algorithm.adv_estimator", "other", "advantage estimator"),
        ("use_reference_policy", True, "KL"),
        ("use_teacher_policy", True, "distillation"),
        ("actor_rollout_ref.actor.use_distill_loss", True, "distillation"),
        ("algorithm.rollout_correction.rollout_is", "token", "rollout correction"),
        ("algorithm.rollout_correction.rollout_rs", "seq_mean_k1", "rollout correction"),
        ("actor_rollout_ref.actor.rollout_correction.bypass_mode", True, "rollout correction"),
    ],
)
def test_reject_unobserved_loss_inputs(run, path, value, message, monkeypatch):
    trainer, _, _, root = run("unsupported-loss")
    if "." in path:
        OmegaConf.update(trainer.config, path, value)
    else:
        monkeypatch.setattr(trainer, path, value)
    with pytest.raises(ValueError, match=message):
        trainer.execute()
    assert not root.exists()


def test_reject_precomputed_rollout_weights(run):
    trainer, _, data, root = run("weighted")
    data.batch["rollout_is_weights"] = torch.ones(4, 2)
    with pytest.raises(ValueError, match="rollout_is_weights"):
        trainer.execute()
    assert trainer.worker.engine.module.weight.item() == 1.0
    assert not (root / "run.json").exists()


def test_refuse_overwriting_existing_run(run):
    trainer, _, _, root = run("existing")
    root.mkdir()
    (root / "run.json").write_text("original")
    with pytest.raises(FileExistsError):
        trainer.execute()
    assert (root / "run.json").read_text() == "original"


def test_prompt_fingerprint_and_step_metrics_come_from_training(run, tmp_path):
    from compare_step1_training import compare_step1

    fixture = _fixture(tmp_path / "fixture.json")
    trainer, _, batch, root = run("changed")
    batch.batch["prompts"][:2, 0] = 7
    batch.batch["rm_scores"][0] = 8
    trainer.execute()
    payload = torch.load(root / "tensors.pt", weights_only=True)
    assert payload["reductions"]["critic/rewards/mean"].item() == 4.25
    assert payload["rows"]["changed_0_0_0"]["rewards"]["rm_scores"].item() == 8
    trainer, _, _, reference = run("reference")
    trainer.execute()
    report = compare_step1(fixture, reference, root)
    assert report["status"] == "incomplete"
    assert "prompt UID" in report["issues"][0]["error"]
