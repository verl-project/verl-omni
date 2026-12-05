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
"""Extract the image description shared by prompt enhancement and DualGRPO."""

import logging
import re

logger = logging.getLogger(__name__)


def extract_prompt(texts: list[str]) -> list[str]:
    """Keep the original DualGRPO extraction order and full-response fallback."""
    refined_prompts = []
    for text in texts:
        m = re.search(r"Revised Prompt:\n(.*)", text, re.DOTALL)
        if not m:
            m = re.search(r"Revised Prompt:(.*)", text, re.DOTALL)
        if m:
            refined_prompt = m.group(1).strip()
        else:
            logger.warning("Revised Prompt: regex missed; feeding full CoT into DiT.")
            refined_prompt = text.strip()
        refined_prompts.append(refined_prompt)
    return refined_prompts


def extract_pe_prompt(text: str) -> str:
    """Handle bold and consecutive headings only for the standalone rewriter."""
    title = r"(?:Final[ \t]+)?Revised Prompt"
    heading = rf"\*\*{title}(?::\*\*|\*\*:)|{title}:"
    # Consume whole line-start headings so inline text or bold colons cannot match as plain headings.
    matches = list(re.finditer(rf"(?m)^[ \t]*(?:{heading})", text))
    if not matches:
        return extract_prompt([text])[0]
    plain = [match for match in matches if not match[0].lstrip().startswith("**")]
    selected = next(
        (match for match in plain if text.startswith(("\n", "\r\n"), match.end())),
        (plain or matches)[0],
    )
    prompt = text[selected.end() :].strip()
    return re.sub(rf"^(?:(?:{heading})\s*)+", "", prompt)
