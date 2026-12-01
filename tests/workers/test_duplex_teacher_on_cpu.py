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
"""CPU contracts for the duplex OPD training-side teacher."""

import json

from omegaconf import OmegaConf

from verl_omni.workers.config import OmniModelConfig
from verl_omni.workers.engine_workers import (
    _duplex_agent_loop_selected,
    build_omni_teacher_training_config,
    resolve_teacher_infer_micro_batch_size,
)


def _model_dir(tmp_path, name):
    model_dir = tmp_path / name
    model_dir.mkdir()
    (model_dir / "config.json").write_text(json.dumps({"architectures": ["BertForMaskedLM"], "model_type": "bert"}))
    return model_dir


def _model_config(model_dir, **overrides):
    kwargs = {"path": str(model_dir), "load_tokenizer": False, "use_remove_padding": False}
    kwargs.update(overrides)
    return OmniModelConfig(**kwargs)


def _worker_config(**overrides):
    """The actor_rollout_ref config as the worker receives it (hydra-composed)."""
    from hydra import compose, initialize_config_module

    override_list = ["actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=2"]
    override_list.extend(overrides.pop("extra_overrides", []))
    with initialize_config_module(config_module="verl_omni.trainer.config", version_base=None):
        config = compose(config_name="omni_trainer", overrides=override_list)
    return config.actor_rollout_ref


def _scoring_config(**overrides):
    """A plain ref-shaped config for the micro-batch resolution contract."""
    base = {
        "actor": {"ppo_micro_batch_size_per_gpu": 3},
        "ref": {
            "log_prob_micro_batch_size_per_gpu": 2,
            "ppo_micro_batch_size_per_gpu": None,
        },
    }
    base.update(overrides)
    return OmegaConf.create(base)


def test_duplex_teacher_config_rederives_from_the_teacher_checkpoint(tmp_path):
    student_dir = _model_dir(tmp_path, "student-omni")
    teacher_dir = _model_dir(tmp_path, "teacher-omni")
    teacher_config = build_omni_teacher_training_config(
        config=_worker_config(),
        model_config=_model_config(student_dir, lora_rank=32, lora_adapter_path="/adapters"),
        teacher_model_config=OmegaConf.create({"model_path": str(teacher_dir)}),
    )

    # Everything checkpoint-owned resolves from the teacher directory: the
    # engine loads weights from ``local_path``.
    assert teacher_config.model_config.path == str(teacher_dir)
    assert teacher_config.model_config.local_path == str(teacher_dir)
    assert teacher_config.model_config.hf_config_path == str(teacher_dir)
    # The layout knobs carry over from the student.
    assert teacher_config.model_config.use_remove_padding is False
    assert teacher_config.model_config.model_stage == "thinker"
    # The teacher is frozen: no LoRA, no MTP, no adapters.
    assert teacher_config.model_config.lora_rank == 0
    assert teacher_config.model_config.lora == {}
    assert teacher_config.model_config.lora_adapter_path is None
    assert teacher_config.model_config.mtp.enable is False
    # The student's config is untouched (not even shared containers).
    student = _model_config(student_dir, lora_rank=32, lora_adapter_path="/adapters")
    assert student.lora_rank == 32
    assert student.local_path == str(student_dir)


def test_duplex_teacher_engine_shape_follows_ref_scoring_config(tmp_path):
    teacher_dir = _model_dir(tmp_path, "teacher-omni")
    teacher_config = build_omni_teacher_training_config(
        config=_worker_config(),
        model_config=_model_config(_model_dir(tmp_path, "student-omni")),
        teacher_model_config=OmegaConf.create({"model_path": str(teacher_dir)}),
    )
    assert teacher_config.engine_config.infer_micro_batch_size_per_gpu == 2
    assert teacher_config.engine_config.use_remove_padding is False
    assert teacher_config.engine_config.use_dynamic_bsz is False
    assert teacher_config.model_type == "omni_model"
    # The omni adapters declare FSDP2-ignored frozen towers, so the teacher
    # engine must run fsdp2 even when the ref block says fsdp — and the model
    # is fully frozen, satisfying the unsharded-tower contract without LoRA.
    assert teacher_config.engine_config.strategy == "fsdp2"
    assert teacher_config.model_config.frozen_model is True


def test_resolve_teacher_infer_micro_batch_size_prefers_ref_block():
    config = _scoring_config()
    assert resolve_teacher_infer_micro_batch_size(config) == 2
    config.ref.log_prob_micro_batch_size_per_gpu = None
    config.ref.ppo_micro_batch_size_per_gpu = 5
    assert resolve_teacher_infer_micro_batch_size(config) == 5
    config.ref.ppo_micro_batch_size_per_gpu = None
    assert resolve_teacher_infer_micro_batch_size(config) == 3


def test_duplex_agent_loop_gate_matches_only_the_duplex_loop():
    assert _duplex_agent_loop_selected(OmegaConf.create({"agent": {"default_agent_loop": "omni_duplex_agent"}}))
    assert _duplex_agent_loop_selected(OmegaConf.create({"agent": {"agent_loop": "omni_duplex_agent"}}))
    assert not _duplex_agent_loop_selected(OmegaConf.create({"agent": {"default_agent_loop": "tool_agent"}}))
    assert not _duplex_agent_loop_selected(OmegaConf.create({}))
    assert not _duplex_agent_loop_selected(None)
