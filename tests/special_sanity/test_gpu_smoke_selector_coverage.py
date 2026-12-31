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

import importlib.util
import sys
from pathlib import Path


def _load_selector():
    path = Path(__file__).parents[1] / "gpu_smoke/select_gpu_smoke_groups.py"
    spec = importlib.util.spec_from_file_location("gpu_smoke_selector_coverage_under_test", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_every_verl_omni_file_is_classified_by_a_rule_or_bucket():
    selector = _load_selector()
    root = Path(__file__).resolve().parents[2]
    files = sorted(
        str(path.relative_to(root))
        for path in (root / "verl_omni").rglob("*")
        if path.is_file() and "__pycache__" not in path.parts
    )
    assert files

    by_bucket = {pattern: [] for pattern, _ in selector.BUCKET_RULES}
    unmatched = []
    for path in files:
        rule = selector.classify(path)
        if rule is None:
            unmatched.append(path)
        elif rule.startswith("bucket:"):
            by_bucket[rule.removeprefix("bucket:")].append(path)

    assert len(by_bucket) == len(selector.BUCKET_RULES), "duplicate bucket patterns collapse"
    assert not unmatched, f"paths with no explicit rule or bucket: {unmatched}"
    empty = [pattern for pattern, matches in by_bucket.items() if not matches]
    assert not empty, f"dead bucket patterns: {empty}; bucket matches: {by_bucket}"
