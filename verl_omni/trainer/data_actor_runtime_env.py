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
"""Ray runtime environment for the V1 data actor, which receives the tokenizer and processor pickled."""

import os
from typing import Any

from transformers.dynamic_module_utils import HF_MODULES_CACHE

__all__ = ["data_actor_runtime_env"]


def data_actor_runtime_env() -> dict[str, Any]:
    """Return the data actor's ``runtime_env``: this process's ``PYTHONPATH`` plus the HF dynamic-modules root.

    ``trust_remote_code=True`` loads tokenizer and processor classes from ``transformers_modules.*`` under
    ``HF_MODULES_CACHE``, which ``init_hf_modules()`` puts on ``sys.path`` of the loading process only. Ray
    unpickles constructor arguments before ``__init__`` and an actor-level ``PYTHONPATH`` replaces the job's,
    so the existing value is carried ahead of the root. The root holds only ``transformers_modules`` and is
    inert when nothing imports from it.
    """
    entries = [entry for entry in os.environ.get("PYTHONPATH", "").split(os.pathsep) if entry]
    if HF_MODULES_CACHE not in entries:
        entries.append(HF_MODULES_CACHE)
    return {"env_vars": {"PYTHONPATH": os.pathsep.join(entries)}}
