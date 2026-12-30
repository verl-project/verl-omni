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
"""Independent policy snapshots and resume ordering, using tiny CPU parameters."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from omegaconf import OmegaConf

from tests.workers.crd_fsdp_checkpoint import Engine
from verl_omni.trainer.diffusion.diffusion_algos import get_diffusion_loss_fn
from verl_omni.trainer.diffusion.diffusion_trainer_utils import old_policy_decay
from verl_omni.trainer.diffusion.v1 import trainer_base as trainer_base_module
from verl_omni.trainer.diffusion.v1.trainer_sync import PolicyGradientDiffusionTrainerV1Sync


def make_trainer(engine):
    trainer = object.__new__(PolicyGradientDiffusionTrainerV1Sync)
    trainer.actor_rollout_wg = engine
    trainer._has_old_adapter = True
    trainer._loss_fn = get_diffusion_loss_fn("crd")
    trainer.config = OmegaConf.create(
        {
            "actor_rollout_ref": {
                "model": {"lora_rank": 2, "policy_state_adapters": ["default", "old", "moving_reference"]}
            },
            "algorithm": {
                "old_policy_decay": 0.5,
                "old_policy_decay_schedule": "copy",
                "old_policy_update_interval": 2,
                "reference_policy_decay": 0.75,
                "reference_policy_decay_schedule": "copy",
                "reference_policy_update_interval": 1,
            },
            "trainer": {"total_epochs": 1},
        }
    )
    return trainer


def test_ema_snapshots_are_independent_and_restore_trainability():
    engine = Engine()
    trainer = make_trainer(engine)
    trainer.global_steps = 1
    metrics = trainer._update_policy_adapters()
    assert metrics["old_policy/update_applied"] == 0
    assert metrics["reference_policy/update_applied"] == 1
    torch.testing.assert_close(engine.module.lora_A["old"], torch.tensor([0.0]))
    torch.testing.assert_close(engine.module.lora_A["moving_reference"], torch.tensor([2.5]))
    trainer.global_steps = 2
    trainer._update_policy_adapters()
    torch.testing.assert_close(engine.module.lora_A["old"], torch.tensor([2.0]))
    torch.testing.assert_close(engine.module.lora_A["moving_reference"], torch.tensor([2.875]))
    assert engine.module.active_adapter == "default"
    assert [k for k, v in engine.module.lora_A.items() if v.requires_grad] == ["default"]


def test_serialized_snapshots_resume_without_reinitialization(tmp_path, monkeypatch):
    engine = Engine()
    trainer = make_trainer(engine)
    trainer.global_steps = 2
    trainer._update_policy_adapters()
    saved = {k: v.clone() for k, v in engine.module.state_dict().items()}
    path = tmp_path / "model.pt"
    torch.save(saved, path)
    resumed = make_trainer(Engine())
    # Run the real setup/init order, stubbing only cluster and model startup.
    for method in (
        "_init_tokenizer",
        "_init_dump_executor",
        "_init_resource_pool_mgr",
        "_normalize_dynamic_bsz_config",
        "_init_colocated_workers",
        "_init_online_rollout_stack",
        "on_init_end",
    ):
        setattr(resumed, method, MagicMock())

    def init_dataloader():
        # No trainer.total_training_steps is configured, so the step budget awaits the data actor.
        resumed.val_dataset = []
        resumed.steps_per_epoch = resumed.total_training_steps = None

    resumed._init_dataloader = init_dataloader
    resumed.get_llm_client = lambda: None
    resumed.get_reward_handles = lambda: None
    monkeypatch.setattr(trainer_base_module.ray, "get", lambda value, **kwargs: value)
    dataset_info = {"steps_per_epoch": 1, "train_dataset_size": 2}
    actor = SimpleNamespace(
        get_train_dataloader_info=SimpleNamespace(remote=lambda: dataset_info),
        init_agent_loop_manager=SimpleNamespace(remote=lambda **kwargs: dataset_info),
    )
    resumed.resource_pool_manager = SimpleNamespace(create_resource_pool=lambda: None, resource_pool_dict={})
    resumed.checkpoint_manager = SimpleNamespace(sleep_replicas=lambda: None)
    resumed._load_checkpoint = lambda: resumed.actor_rollout_wg.module.load_state_dict(
        torch.load(path, weights_only=True)
    )
    resumed.init(streaming_dataloader=actor)
    assert resumed.total_training_steps == dataset_info["steps_per_epoch"]
    for key, value in saved.items():
        torch.testing.assert_close(resumed.actor_rollout_wg.module.state_dict()[key], value)
    assert not torch.equal(saved["lora_A.default"], saved["lora_A.old"])


@pytest.mark.parametrize("has_checkpoint", [True, False])
def test_v0_old_adapter_is_initialized_only_before_checkpoint_restoration(tmp_path, monkeypatch, has_checkpoint):
    """The v0 rollout receives the checkpointed old policy on resume and the current policy on a fresh run."""
    from verl_omni.trainer.diffusion.ray_diffusion_trainer import DirectPreferenceRayTrainer

    engine = Engine()
    if has_checkpoint:
        actor_dir = tmp_path / "global_step_2" / "actor"
        actor_dir.mkdir(parents=True)
        torch.save({**engine.module.state_dict(), "lora_A.old": torch.tensor([3.0])}, actor_dir / "model.pt")
        (tmp_path / "latest_checkpointed_iteration.txt").write_text("2")
    engine.load_checkpoint = lambda path, **_: engine.module.load_state_dict(
        torch.load(f"{path}/model.pt", weights_only=True)
    )
    synced_old = []
    trainer = object.__new__(DirectPreferenceRayTrainer)
    trainer.actor_rollout_wg = engine
    trainer._has_old_adapter = True
    trainer.checkpoint_manager = SimpleNamespace(
        update_weights=lambda step: synced_old.append(engine.module.lora_A["old"].item())
    )
    trainer.train_dataloader = [None]
    trainer.total_training_steps = 2
    trainer.config = OmegaConf.create(
        {
            "trainer": {
                "project_name": "test",
                "experiment_name": "test",
                "logger": [],
                "resume_mode": "auto",
                "default_local_dir": str(tmp_path),
                "default_hdfs_dir": None,
                "del_local_ckpt_after_load": False,
                "val_before_train": False,
                "total_epochs": 0,
            },
            "global_profiler": {"steps": None},
        }
    )
    monkeypatch.setattr("verl.utils.logger.tracking.Tracking", MagicMock())

    trainer.fit()

    assert synced_old == [3.0 if has_checkpoint else 4.0]


def test_fresh_snapshots_copy_current_weights():
    engine = Engine()
    make_trainer(engine)._initialize_policy_adapters()
    for name in ("old", "moving_reference"):
        torch.testing.assert_close(engine.module.lora_A[name], engine.module.lora_A["default"])
    trainer = make_trainer(MagicMock())
    trainer._loss_fn = SimpleNamespace(extra_ema_adapters=(("other_reference", "reference_policy"),))
    trainer._initialize_policy_adapters()
    assert [call.kwargs["target"] for call in trainer.actor_rollout_wg.copy_adapter.call_args_list] == [
        "other_reference",
        "old",
    ]
    trainer.global_steps = 1
    assert trainer._update_policy_adapters()["reference_policy/update_applied"] == 1
    trainer.actor_rollout_wg.ema_update_adapter.assert_called_once_with(
        source="default", target="other_reference", decay=0.75
    )


def test_independent_decay_schedules():
    assert old_policy_decay(0, "linear_from_0_25_to_0_5") == 0.25
    assert old_policy_decay(100, "linear_from_0_25_to_0_5") == 0.35
    assert old_policy_decay(100, "linear_to_0_5") == 0.1
    assert old_policy_decay(1000, "linear_from_0_25_to_0_5") == 0.5
