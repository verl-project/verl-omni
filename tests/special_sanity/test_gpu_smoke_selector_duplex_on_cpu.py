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
"""The duplex agent loop's smoke selection: the duplex loop also rides the omni e2e smoke."""

import importlib.util
import sys
from pathlib import Path


def _load_selector():
    path = Path(__file__).parents[1] / "gpu_smoke/select_gpu_smoke_groups.py"
    spec = importlib.util.spec_from_file_location("gpu_smoke_selector_duplex_under_test", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_duplex_agent_loop_changes_select_the_omni_e2e_smoke():
    """An agent-loop-only change maps to ci-core; the duplex loop's e2e smoke lives in ci-e2e-omni too."""
    selector = _load_selector()
    assert selector.select_group_names(["verl_omni/agent_loop/some_other_loop.py"]) == ["ci-core"]
    assert selector.select_group_names(["verl_omni/agent_loop/omni_duplex_agent_loop.py"]) == [
        "ci-core",
        "ci-e2e-omni",
    ]


def test_minicpm_model_changes_route_to_ci_core_and_the_omni_e2e_smoke():
    """The streaming-encoder check runs in run_gpu_smoke_core.sh; its model source also rides the omni e2e smoke."""
    selector = _load_selector()
    assert selector.select_group_names(["tests/models/test_minicpm_o_duplex_encoder.py"]) == ["ci-core"]
    assert selector.select_group_names(["verl_omni/models/transformers/minicpm_o.py"]) == ["ci-core", "ci-e2e-omni"]
