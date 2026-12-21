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

"""CPU tests for ``OmniPPOTrainerColocateAsync``: registration,
``_init_tokenizer`` wiring, and warmup depth coming from the data actor's
watermark rather than a trainer-side feed.
"""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from verl.trainer.ppo.utils import Role
from verl.trainer.ppo.v1 import StreamingDataloaderAsyncActor
from verl.trainer.ppo.v1.streaming_dataloader import (
    StreamingDataloaderAsync,
    create_streaming_dataloader_actor_cls,
)
from verl.trainer.ppo.v1.trainer_base import PPOTrainer, get_trainer_cls
from verl.trainer.ppo.v1.trainer_colocate_async import PPOTrainerColocateAsync
from verl.trainer.utils.skip import SkipManager

from verl_omni.trainer.omni.ray_omni_trainer_colocate_async import (
    OmniPPOTrainerColocateAsync,
)
from verl_omni.trainer.omni.trainer_base import OmniPPOTrainer
from verl_omni.utils.config import validate_config
from verl_omni.workers.config import OmniModelConfig
from verl_omni.workers.engine_workers import ActorRolloutRefWorker

_CONFIG_DIR = str((Path(__file__).parents[3] / "verl_omni" / "trainer" / "config").resolve())

_BASE_OVERRIDES = [
    "trainer.v1.trainer_mode=omni_colocate_async",
    "actor_rollout_ref.model.path=/dummy/model",
]


def _compose_config(extra_overrides=()):
    with initialize_config_dir(version_base=None, config_dir=_CONFIG_DIR):
        return compose(config_name="omni_trainer", overrides=[*_BASE_OVERRIDES, *extra_overrides])


class TestOmniColocateAsyncRegistration:
    def test_registered_under_omni_colocate_async(self):
        assert get_trainer_cls("omni_colocate_async") is OmniPPOTrainerColocateAsync

    def test_subclass_of_ppo_trainer_colocate_async(self):
        assert issubclass(OmniPPOTrainerColocateAsync, PPOTrainerColocateAsync)

    def test_unknown_mode_fails_fast(self):
        with pytest.raises(ValueError, match="Unknown trainer"):
            get_trainer_cls("omni_not_a_mode")


class TestOmniColocateAsyncInitTokenizer:
    def test_init_tokenizer_wires_omni_model_config(self):
        trainer = OmniPPOTrainerColocateAsync.__new__(OmniPPOTrainerColocateAsync)
        trainer.config = OmegaConf.create({"actor_rollout_ref": {"model": {"path": "/dummy"}}})

        fake_cfg = SimpleNamespace(tokenizer="fake_tok", processor="fake_proc")
        with patch(
            "verl_omni.trainer.omni.ray_omni_trainer_colocate_async.omega_conf_to_dataclass",
            return_value=fake_cfg,
        ) as to_dataclass:
            trainer._init_tokenizer()

        assert trainer.tokenizer == "fake_tok"
        assert trainer.processor == "fake_proc"
        # The conversion must target the omni model config, not verl's HF default.
        assert to_dataclass.call_args.args[1] is OmniModelConfig


class TestOmniColocateAsyncWarmup:
    """Warmup is the data actor's watermark refill; the omni trainer inherits ``on_train_begin`` unchanged.

    verl's ``StreamingDataloaderAsync`` reads the watermark from ``trainer.v1.<trainer_mode>``, i.e. the
    ``omni_colocate_async`` block, and falls back to its default when the block is absent.
    """

    @staticmethod
    def _config(watermark_batches: int):
        return OmegaConf.create(
            {
                "data": {"train_batch_size": 8},
                "algorithm": {},
                "actor_rollout_ref": {"rollout": {"n": 2}},
                "trainer": {
                    "v1": {
                        "trainer_mode": "omni_colocate_async",
                        "omni_colocate_async": {"watermark_batches": watermark_batches},
                        "sampler": {
                            "max_off_policy_threshold": 8,
                            "max_off_policy_strategy": "drop",
                            "poll_interval": 2.0,
                        },
                    }
                },
            }
        )

    @staticmethod
    def _actor(config, monkeypatch, *, replay=None):
        """Build verl's async data actor without a dataset; the test records what its refill dispatches."""
        actor = StreamingDataloaderAsync.__new__(StreamingDataloaderAsync)
        actor.config = config
        actor.trainer_mode = config.trainer.v1.trainer_mode
        actor.global_steps = 1
        actor._init_replay_state(
            max_off_policy_threshold=config.trainer.v1.sampler.max_off_policy_threshold,
            max_off_policy_strategy=config.trainer.v1.sampler.max_off_policy_strategy,
            sampler_kwargs={},
            poll_interval=config.trainer.v1.sampler.poll_interval,
        )
        actor._init_refill_policy()
        dispatched = []
        actor._refill_exact = lambda count: dispatched.append(count) or count
        if replay is not None:
            skip = SimpleNamespace(is_enabled=lambda: True, is_async_replay_step=lambda step: replay)
            monkeypatch.setattr(SkipManager, "skip_instances", {"rollout_tq": skip})
        return actor, dispatched

    def test_warmup_depth_is_the_actor_watermark_in_prompts(self, monkeypatch):
        actor, dispatched = self._actor(self._config(watermark_batches=3), monkeypatch)

        # 3 watermark batches of train_batch_size=8 at rollout.n=2 → one 24-prompt refill, nothing in flight.
        assert actor.watermark_sessions == 48
        assert actor._refill_to_watermark() == 24
        assert dispatched == [24]

    def test_former_warmup_batch_count_key_is_ignored(self, monkeypatch):
        config = self._config(watermark_batches=3)
        config.trainer.v1.omni_colocate_async = {"num_warmup_batches": 7}

        actor, dispatched = self._actor(config, monkeypatch)

        # The trainer-side warmup knob is gone with its feed; verl's default watermark (2 batches) applies.
        assert actor.watermark_sessions == 32
        assert actor._refill_to_watermark() == 16
        assert dispatched == [16]

    @pytest.mark.parametrize(("replay", "expected"), [(True, []), (False, [16])], ids=["replay", "capture"])
    def test_only_a_replay_mode_rollout_skip_suppresses_warmup(self, monkeypatch, replay, expected):
        actor, dispatched = self._actor(self._config(watermark_batches=2), monkeypatch, replay=replay)

        assert actor._refill_to_watermark() == (0 if replay else 16)
        assert dispatched == expected

    def test_omni_trainer_adds_no_warmup_feed(self):
        # The omni base only resets the watchdog there; the colocate subclass adds nothing.
        assert OmniPPOTrainerColocateAsync.on_train_begin is OmniPPOTrainer.on_train_begin
        assert not hasattr(OmniPPOTrainer, "_add_prompts_to_generate")
        assert OmniPPOTrainerColocateAsync.prepare_step is PPOTrainer.prepare_step


class TestOmniColocateAsyncConfig:
    def test_composed_config_resolves_end_to_end_with_only_generic_stubs(self):
        trainer = OmniPPOTrainerColocateAsync(_compose_config())

        assert trainer.config.trainer.v1.trainer_mode == "omni_colocate_async"
        assert trainer.config.trainer.v1.colocate_async.watermark_batches == 2
        assert "omni_colocate_async" not in trainer.config.trainer.v1
        rollout = trainer.config.actor_rollout_ref.rollout
        assert rollout.nnodes == 0
        assert rollout.checkpoint_engine.backend == "naive"
        validate_config(trainer.config)

    def test_composed_config_drives_verl_s_async_data_actor(self, monkeypatch):
        trainer = OmniPPOTrainerColocateAsync(_compose_config())
        config = trainer.config

        # No omni actor subclass: verl's async actor resolves the mode block, which the composed omni
        # config leaves absent, so its default watermark of two train batches applies.
        actor_cls = create_streaming_dataloader_actor_cls(config)
        assert actor_cls is StreamingDataloaderAsyncActor
        assert issubclass(actor_cls.__ray_metadata__.modified_class, StreamingDataloaderAsync)
        actor, dispatched = TestOmniColocateAsyncWarmup._actor(config, monkeypatch)
        assert actor.watermark_sessions == 2 * config.data.train_batch_size * config.actor_rollout_ref.rollout.n
        assert actor.max_outstanding_groups is None
        assert actor._refill_to_watermark() == 2 * config.data.train_batch_size
        assert dispatched == [2 * config.data.train_batch_size]

    @pytest.mark.parametrize(
        ("overrides", "message"),
        [
            (["actor_rollout_ref.rollout.nnodes=1"], "nnodes=0"),
            (["actor_rollout_ref.rollout.checkpoint_engine.backend=nccl"], "backend=naive"),
            (
                ["trainer.use_v1=false", "actor_rollout_ref.rollout.checkpoint_engine.backend=nccl"],
                "backend=naive",
            ),
        ],
    )
    def test_non_colocated_rollout_is_rejected(self, overrides, message):
        with pytest.raises(ValueError, match=message):
            validate_config(_compose_config(overrides))

    def test_setup_keeps_omni_port_ranges_and_actor_worker(self):
        assert OmniPPOTrainerColocateAsync._setup is OmniPPOTrainer._setup
        trainer = OmniPPOTrainerColocateAsync(_compose_config())
        trainer._init_resource_pool_mgr()

        mapped = [
            trainer.role_worker_mapping[role]
            for role in (Role.ActorRollout, Role.ActorRolloutRef)
            if role in trainer.role_worker_mapping
        ]
        assert mapped
        assert all(worker_cls.__ray_actor_class__ is ActorRolloutRefWorker for worker_cls in mapped)
