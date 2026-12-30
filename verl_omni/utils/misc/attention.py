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
"""VeOmni attention backend map and kernel availability shared by config and trainers."""

import importlib.util

VEOMNI_ATTENTION_BACKENDS = {
    "eager": "native",
    "veomni_eager": "native",
    "flash_attention_2": "flash_varlen_hub",
    "flash_attention_2_hub": "flash_varlen_hub",
    "flash_attention_3": "_flash_3_varlen_hub",
    "flash_attention_3_hub": "_flash_3_varlen_hub",
}


def actor_fa_available() -> bool:
    return importlib.util.find_spec("kernels") is not None
