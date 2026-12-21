# Copyright 2025 Bytedance Ltd. and/or its affiliates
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

#!/usr/bin/env python3
"""Reject a pull request description that drops a template section or leaves the overview placeholder."""

import json
import os
import re
from typing import NamedTuple

OVERVIEW_HEADING = "### What does this PR do?"
OVERVIEW_TITLE = OVERVIEW_HEADING.removeprefix("### ")
SECTION_TITLE = re.compile(r"^ {0,3}###\s+(.+?)\s*#*\s*$")


def _title(line: str) -> str | None:
    match = SECTION_TITLE.match(line)
    return match.group(1) if match else None


# Custom exception types for clear error handling
class TemplateFileError(Exception):
    pass


class PRBodyLoadError(Exception):
    pass


class PRDescriptionError(Exception):
    pass


class Template(NamedTuple):
    """The template's section titles, and its text lines that a description replaces."""

    section_titles: list[str]
    text: frozenset[str]


# Path to the PR template file
template_file = os.path.join(os.getenv("GITHUB_WORKSPACE", "."), ".github", "PULL_REQUEST_TEMPLATE.md")


def load_template(path: str) -> Template:
    """Read the template's section titles and text; fail without the overview section."""
    try:
        with open(path, encoding="utf-8") as f:
            body = f.read()
    except OSError as e:
        raise TemplateFileError(f"Failed to read PR template at {path}: {e}") from e
    titles = [title for line in body.splitlines() if (title := _title(line))]
    if OVERVIEW_TITLE not in titles:
        raise TemplateFileError(f"PR template at {path} has no {OVERVIEW_HEADING!r} section.")
    text = {line.strip() for line in body.splitlines() if line.strip() and _title(line) is None}
    return Template(titles, frozenset(text))


def load_pr_body(event_path):
    try:
        with open(event_path, encoding="utf-8") as f:
            payload = json.load(f)
        return payload.get("pull_request", {}).get("body", "") or ""
    except Exception as e:
        raise PRBodyLoadError(f"Failed to read PR body from {event_path}: {e}") from e


def overview_content(body, template: Template):
    """Return the overview's non-blank lines that are not template text, or None when the section is absent.

    The overview runs to the next ``###`` heading; deeper subheadings stay part of it.
    """
    lines = body.splitlines()
    overview = OVERVIEW_TITLE.lower()
    start = next((i for i, line in enumerate(lines) if (_title(line) or "").lower() == overview), None)
    if start is None:
        return None
    content = []
    for line in lines[start + 1 :]:
        if _title(line) is not None:
            break
        text = line.strip()
        if text and text not in template.text:
            content.append(text)
    return content


def missing_sections(body, template: Template) -> list[str]:
    """Return the template's section titles the body lacks, compared without case."""
    titles = {title.lower() for line in body.splitlines() if (title := _title(line))}
    return [title for title in template.section_titles if title.lower() not in titles]


def check_pr_description(body, template: Template):
    """Fail on an empty body, a dropped template section, or an overview that holds only template text."""
    if not body.strip():
        raise PRDescriptionError("The PR description is empty. Fill in the '### What does this PR do?' section.")
    missing = missing_sections(body, template)
    if missing:
        raise PRDescriptionError(
            f"The description drops template sections: {', '.join(missing)}. Keep every section of the template; "
            "write 'N/A' where a section does not apply."
        )
    if not overview_content(body, template):
        raise PRDescriptionError(
            "The '### What does this PR do?' section holds only the template placeholder. Please replace "
            "the placeholder text with a concise description of what your PR does."
        )


def main():
    event_path = os.getenv("GITHUB_EVENT_PATH")
    if not event_path:
        raise OSError("GITHUB_EVENT_PATH is not set.")

    template = load_template(template_file)
    pr_body = load_pr_body(event_path)
    check_pr_description(pr_body, template)

    print("✅ The PR description keeps every template section and fills in the overview.")


if __name__ == "__main__":
    main()
