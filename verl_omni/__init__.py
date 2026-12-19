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
import logging
import os

logger = logging.getLogger(__name__)

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "version/version")) as f:
    __version__ = f.read().strip()


# Apply model patches and auto-register agent loops / pipelines / rollout / reward loop / engines
import verl_omni.agent_loop  # noqa: E402, F401
import verl_omni.models  # noqa: E402, F401
import verl_omni.pipelines  # noqa: E402, F401
import verl_omni.reward_loop  # noqa: E402, F401
import verl_omni.trainer  # noqa: E402, F401
import verl_omni.workers.checkpoint_engine  # noqa: E402, F401 -- omni_delta_sharded backend registration
import verl_omni.workers.engine  # noqa: E402, F401
import verl_omni.workers.rollout  # noqa: E402, F401

if os.environ.get("VERL_OMNI_TQ_TRACE_DIR"):
    from verl_omni.tools.tq_trace import install_tq_trace

    install_tq_trace()
