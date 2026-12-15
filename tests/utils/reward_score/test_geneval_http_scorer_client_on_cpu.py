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

"""CPU tests for the GenEval HTTP scorer client."""

import json

import pytest

from verl_omni.utils.reward_score.geneval_http_scorer_client import _parse_geneval_metadata

GOOD = {
    "tag": "counting",
    "include": [{"class": "surfboard", "count": 4}],
    "exclude": [{"class": "surfboard", "count": 5}],
    "prompt": "a photo of four surfboards",
}


def _changed(**fields):
    """GOOD as a JSON string with some fields replaced; None removes a field."""
    row = {**GOOD, **fields}
    return json.dumps({key: value for key, value in row.items() if value is not None})


def test_parse_metadata_round_trips_a_flow_grpo_row():
    assert _parse_geneval_metadata(json.dumps(GOOD)) == GOOD


@pytest.mark.parametrize(
    ("ground_truth", "reason"),
    [
        ("a photo of four surfboards", "not JSON"),
        (None, "not JSON"),
        (_changed(tag=None), "'tag'"),
        (_changed(prompt=None), "'prompt'"),
        (_changed(include=[]), "'include'"),
        (_changed(include=[{"class": "cat", "count": 0}]), "'count'"),  # the server divides by count
        (_changed(include=[{"class": "cat", "count": True}]), "'count'"),  # bool is a subclass of int
    ],
)
def test_parse_metadata_rejects_malformed_rows(ground_truth, reason):
    with pytest.raises(ValueError, match=reason):
        _parse_geneval_metadata(ground_truth)
