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
from pathlib import Path

from verl_omni.trainer.distillation.self_distillation import SELF_DISTILLATION_PROMPT_FIELD


def _load_module():
    path = Path(__file__).parents[2] / "examples/gspo_trainer/data_process/mmk12.py"
    spec = importlib.util.spec_from_file_location("mmk12_data_process", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


mmk12 = _load_module()


def test_mmk12_row_stamps_self_distillation_prompt_templates():
    row = mmk12.make_map_fn("train")(
        {
            "id": "q1",
            "question": "What is 1+1?\nA. 1\nB. 2",
            "answer": "B",
            "image": b"png",
            "subject": "math",
        },
        3,
    )

    prompts = row["extra_info"][SELF_DISTILLATION_PROMPT_FIELD]
    assert prompts == mmk12.SELF_DISTILLATION_PROMPTS
    assert "{context}" in prompts["reprompt_template"]
    assert prompts["demonstration_template"].format(text="right_b") == "Correct example solution:\nright_b"
    assert prompts["feedback_template"].format(text="check units") == "Verifier feedback:\ncheck units"
    assert prompts["reference_template"].format(text="42") == "Reference solution:\n42"
    assert row["prompt"][0]["role"] == "user"
    assert row["reward_model"]["ground_truth"] == "B"
