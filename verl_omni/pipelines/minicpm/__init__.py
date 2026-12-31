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
"""MiniCPM omni pipeline adapters."""

from .duplex_layout import MiniCPMODuplexLayout
from .duplex_rollout_adapter import MiniCPMODuplexRolloutAdapter
from .omni_rollout_adapter import MiniCPMORolloutAdapter
from .reward_decode import MiniCPMNaiveRewardManager
from .talker_training_adapter import MiniCPMTalkerAdapter
from .thinker_training_adapter import MiniCPMThinkerAdapter

__all__ = [
    "MiniCPMODuplexLayout",
    "MiniCPMODuplexRolloutAdapter",
    "MiniCPMNaiveRewardManager",
    "MiniCPMORolloutAdapter",
    "MiniCPMTalkerAdapter",
    "MiniCPMThinkerAdapter",
]
