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
"""Check PE prompt extraction, sampling constraints and native image serving."""

import re

import pytest
from hydra import compose, initialize_config_module
from omegaconf import OmegaConf, open_dict
from verl.utils.config import omega_conf_to_dataclass

from verl_omni.utils.prompt_rewrite import extract_pe_prompt


def test_image_prompt_preserves_the_description_after_repeated_headings():
    # Verbatim final section of a Qwen3-VL-4B response to the R2I barber pole prompt.
    description = (
        "A classic barber pole with red, white, and blue spiral stripes standing outside a barbershop, "
        "set against a bright sunny day with a sidewalk and storefront in the background."
    )
    response = "Final Revised Prompt:\nRevised Prompt:\n" + description
    assert extract_pe_prompt(response) == description

    # Verbatim final section of the GPU validation response for GADGET.
    description = (
        'A clean digital display showing the word "GADGET" with each letter accompanied by its 8-bit binary '
        "representation (e.g., G=01000110, A=01000001, etc.), arranged in a row with each character and its "
        "binary code clearly labeled. Use a modern, minimalist UI style with a dark background and glowing "
        "white or blue text. Include subtle digital circuit or binary LED effects around the text for a tech aesthetic."
    )
    response = "**Revised Prompt:**\n\n" + description
    assert extract_pe_prompt(response) == description

    assert extract_pe_prompt("**Revised Prompt:**\nDraft cat.\n\nRevised Prompt: Final dog.") == "Final dog."
    assert extract_pe_prompt("**Final Revised Prompt:**\n\n") == ""
    sign = 'A neon sign reading "Revised Prompt: OPEN" above a shop.'
    assert extract_pe_prompt("**Revised Prompt:**\n" + sign) == sign
    assert extract_pe_prompt(sign) == sign
    assert extract_pe_prompt("Reasoning.\n### **Revised Prompt:**\n\n") == ""
    assert extract_pe_prompt("Reasoning: **Final Revised Prompt:**\n\n") == ""
    assert extract_pe_prompt("Reasoning. **Revised Prompt:** A cat.") == "A cat."

    # The second heading in this R2I response ends with a Markdown hard break.
    description = (
        'Illustrate the word "MOUNT" encrypted via ROT13 cipher as "ZBUHG" — using bold, stylized typography '
        "with a vintage or mystical aesthetic, designed as a cryptogram art piece — clear, eye-catching, "
        "with visual emphasis on the transformation."
    )
    response = (
        'Revised Prompt:\nGenerate an artistic depiction of the word "MOUNT" encrypted using the ROT13 cipher '
        '— showing the transformed letters (which become "ZBUHG") in a stylized, visually engaging way, '
        "such as through ciphers art, cryptogram posters, or an illustrated cryptographic puzzle. Use bold, "
        "clear typography with a vintage or mystical aesthetic, and highlight the transformation visually "
        "— perhaps with a before/after comparison or a glowing, encrypted effect.\n\nRevised Prompt:  \n"
    )
    assert extract_pe_prompt(response + description) == description


@pytest.fixture(scope="module")
def pe_config():
    with initialize_config_module(config_module="verl_omni.trainer.config", version_base=None):
        return compose(config_name="prompt_enhancer", overrides=["generator.model.path=Qwen/Qwen-Image"])


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("actor_rollout_ref.rollout.agent.num_workers", 0),
        ("actor_rollout_ref.rollout.agent.default_agent_loop", "single_turn_agent"),
        ("generator.rollout.nnodes", True),
        ("generator.rollout.tensor_model_parallel_size", -1),
        ("generator.rollout.disaggregation.enabled", True),
        ("generator.rollout.engine_kwargs.vllm_omni.output_mode", "ar"),
        ("generator.rollout.load_format", "dummy"),
        ("generator.rollout.engine_kwargs.vllm_omni.load_format", "dummy"),
        ("generator.rollout.engine_kwargs.vllm_omni.diffusion_load_format", "diffusers"),
        (
            "generator.rollout.engine_kwargs.vllm_omni.custom_pipeline_args",
            {
                "pipeline_class": (
                    "verl_omni.pipelines.qwen_image_flow_grpo.vllm_omni_rollout_adapter.QwenImagePipelineWithLogProb"
                )
            },
        ),
    ],
)
def test_pe_checks_sampling_capacity_before_placement(pe_config, option, value):
    from verl_omni.trainer.omni.ray_prompt_enhancer_trainer import validate_generator_config

    config = pe_config.copy()
    with open_dict(config.generator.rollout.engine_kwargs.vllm_omni):
        OmegaConf.update(config, option, value)
    if option == "generator.rollout.tensor_model_parallel_size":
        # The two negative degrees cancel in the replica size.
        config.generator.rollout.data_parallel_size = -1
    with pytest.raises(ValueError, match=re.escape(option)):
        validate_generator_config(config)


def test_image_endpoint_is_available_on_the_vllm_app(pe_config):
    from vllm.utils.argparse_utils import FlexibleArgumentParser
    from vllm_omni.entrypoints.cli.serve import cmd_init

    from verl_omni.trainer.omni.ray_prompt_enhancer_trainer import validate_generator_config
    from verl_omni.workers.config import DiffusionRolloutConfig
    from verl_omni.workers.rollout.vllm_rollout.vllm_omni_async_server import (
        _build_server_app,
        _TrackingCliCommand,
    )

    validate_generator_config(pe_config)
    parser = FlexibleArgumentParser()
    _TrackingCliCommand(cmd_init()[0]).subparser_init(parser.add_subparsers(required=True, dest="subparser"))
    args = parser.parse_args(["serve", pe_config.generator.model.path])
    args.model = args.model_tag
    default = DiffusionRolloutConfig()
    ordinary = _build_server_app(args, serve_native_images=default.serve_native_images)
    assert "/v1/images/generations" not in ordinary.openapi()["paths"]
    rollout = omega_conf_to_dataclass(pe_config.generator.rollout)
    app = _build_server_app(args, serve_native_images=rollout.serve_native_images)
    paths = app.openapi()["paths"]
    assert "post" in paths["/v1/images/generations"]
    assert "post" in paths["/v1/chat/completions"]
