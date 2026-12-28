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
"""Extract the final image description from a standalone rewrite."""

import re


def extract_pe_prompt(text: str) -> str:
    """Use the last rewrite section, with inline headings as a fallback."""
    title = r"(?:Final[ \t]+)?Revised Prompt"
    heading = rf"(?:\*\*{title}(?::\*\*|\*\*:)|{title}:)"
    section = rf"(?:#{{1,6}}[ \t]+)?{heading}"
    matches = list(re.finditer(rf"(?m)^[ \t]*{section}", text))
    if not matches:
        # A literal marker immediately inside a quote belongs to the image description.
        matches = list(re.finditer(rf"(?<!\S){heading}", text))
    if not matches:
        return text.strip()
    prompt = text[matches[-1].end() :].strip()
    return re.sub(rf"^(?:{section}\s*)+", "", prompt)
