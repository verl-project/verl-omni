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
"""The SQUIM import contract, checked without the ``omni`` extra.

This file deliberately carries no module-level ``importorskip`` — the probe
must run in the torchaudio-less install it guards.
"""

import subprocess
import sys


def test_importing_the_scorer_does_not_require_torchaudio():
    """The omni extra stays optional: importing the scorer must not load it.

    The subprocess poisons ``sys.modules["torchaudio"]`` and then imports the
    module — exercising the real deferral contract (an eager import anywhere
    in the chain fails the probe) without needing a torchaudio-less install.
    """
    probe_code = "import sys\nsys.modules['torchaudio'] = None\nimport verl_omni.utils.reward_score.scorers.squim\n"
    probe = subprocess.run(
        [sys.executable, "-c", probe_code],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert probe.returncode == 0, probe.stderr
