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

"""Install the CPU build of the project's pinned vLLM release."""

import subprocess
import sys
import tomllib
from pathlib import Path

if __name__ == "__main__":
    with Path("pyproject.toml").open("rb") as project:
        dependencies = tomllib.load(project)["project"]["dependencies"]
    (version,) = [dep.removeprefix("vllm==") for dep in dependencies if dep.startswith("vllm==")]
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--extra-index-url",
            "https://download.pytorch.org/whl/cpu",
            "--find-links",
            f"https://wheels.vllm.ai/{version}/cpu/vllm/",
            f"vllm=={version}+cpu",
        ],
        check=True,
    )
