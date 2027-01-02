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
"""Check the base identity before restoring an FSDP diffusion checkpoint."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from verl_omni.workers.engine.fsdp.diffusers_impl import DiffusersFSDPEngine


@pytest.mark.parametrize(
    ("stored", "active", "rejected"),
    [
        (None, {}, False),
        ({}, {"base_identity": "rev-a"}, False),
        ({"base_identity": "rev-a"}, {"base_identity": "rev-a"}, False),
        ({"base_identity": "rev-a"}, {"base_identity": "rev-b"}, True),
        ({"base_identity": "rev-a"}, {"base_identity": None}, True),
    ],
    ids=["unbound-model", "legacy-checkpoint", "same-base", "changed-base", "unpinned-base"],
)
def test_resume_validates_base_before_loading_state(tmp_path, stored, active, rejected) -> None:
    if stored is not None:
        config_dir = tmp_path / "huggingface"
        config_dir.mkdir()
        (config_dir / "config.json").write_text(json.dumps(stored))
    next_step = Mock(side_effect=RuntimeError("begin state restore"))
    engine = SimpleNamespace(
        module=SimpleNamespace(config=SimpleNamespace(**active)),
        _aux_optimizer_state_path=next_step,
    )
    if rejected:
        with pytest.raises(ValueError, match="different or unpinned base"):
            DiffusersFSDPEngine.load_checkpoint(engine, str(tmp_path))
        next_step.assert_not_called()
    else:
        with pytest.raises(RuntimeError, match="begin state restore"):
            DiffusersFSDPEngine.load_checkpoint(engine, str(tmp_path))
        next_step.assert_called_once()
