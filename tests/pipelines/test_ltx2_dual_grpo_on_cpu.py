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
"""CPU tests for the LTX-2.3 DualGRPO adapters and launch contract."""

import asyncio
import logging
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
import torch
from vllm_omni.diffusion.data import DiffusionOutput

from verl_omni.agent_loop.diffusion_prompt import DiffusionPromptRequest
from verl_omni.agent_loop.single_turn_agent_loop import (
    CompositeSingleTurnAgentLoop,
    DiffusionSingleTurnAgentLoop,
    _prompt_keeping_original_media,
)
from verl_omni.pipelines.ltx2_dual_grpo.ar_training_adapter import LTX23DualGRPOAR
from verl_omni.pipelines.ltx2_dual_grpo.diffusers_training_adapter import LTX23DualGRPO
from verl_omni.pipelines.ltx2_dual_grpo.rollout_prompt import (
    prefix_optimizer_prompt,
    prepare_ltx2_dual_grpo_prompt,
)
from verl_omni.pipelines.ltx2_dual_grpo.vllm_omni_rollout_adapter import (
    LTX23PipelineWithDualLogProb,
    extract_revised_prompt,
)
from verl_omni.pipelines.ltx2_flow_grpo.diffusers_training_adapter import LTX23FlowGRPO
from verl_omni.pipelines.ltx2_flow_grpo.rollout_prompt import prepare_ltx2_prompt
from verl_omni.pipelines.model_base import DiffusionModelARBase, DiffusionModelBase, VllmOmniPipelineBase


def _config(*, task=None):
    pipeline = SimpleNamespace(task=task)
    return SimpleNamespace(architecture="LTX2Pipeline", algorithm="dual_grpo", external_lib=None, pipeline=pipeline)


def _module_with_gemma3_vision() -> torch.nn.Module:
    module = torch.nn.Module()
    module.model = torch.nn.Module()
    module.model.vision_tower = torch.nn.Linear(4, 4)
    module.model.multi_modal_projector = torch.nn.Linear(4, 4)
    module.model.language_model = torch.nn.Linear(4, 4)
    return module


def test_ltx2_dual_grpo_adapters_register_without_replacing_flow_grpo():
    cfg = _config()
    assert DiffusionModelBase.peek_class(cfg.architecture, cfg.algorithm) is LTX23DualGRPO
    assert DiffusionModelARBase.peek_class(cfg) is LTX23DualGRPOAR
    assert VllmOmniPipelineBase.get_class("LTX2Pipeline", "dual_grpo") is LTX23PipelineWithDualLogProb
    assert DiffusionModelBase.peek_class("LTX2Pipeline", "flow_grpo") is LTX23FlowGRPO
    assert LTX23DualGRPOAR.get_fsdp_ignored_module_names(cfg) == []


@pytest.mark.parametrize("task", [None, "t2av", "ti2va"])
def test_configure_ar_module_strips_gemma3_vision(task):
    module = _module_with_gemma3_vision()
    DiffusionModelARBase.maybe_configure_module(module, _config(task=task))
    assert not hasattr(module.model, "vision_tower")
    assert not hasattr(module.model, "multi_modal_projector")
    assert isinstance(module.model.language_model, torch.nn.Linear)


def test_configure_ar_module_warns_when_gemma3_vision_is_missing(caplog):
    module = torch.nn.Module()
    module.model = torch.nn.Module()
    module.model.language_model = torch.nn.Linear(4, 4)
    logger_name = "verl_omni.pipelines.ltx2_dual_grpo.ar_training_adapter"
    with caplog.at_level(logging.WARNING, logger=logger_name):
        DiffusionModelARBase.maybe_configure_module(module, _config(task="t2av"))
    assert "vision submodules not found" in caplog.text
    assert isinstance(module.model.language_model, torch.nn.Linear)


def test_unregistered_algorithms_leave_gemma3_vision_alone():
    cfg = SimpleNamespace(architecture="LTX2Pipeline", algorithm="flow_grpo", external_lib=None)
    assert DiffusionModelARBase.peek_class(cfg) is None
    module = _module_with_gemma3_vision()
    vision = module.model.vision_tower
    projector = module.model.multi_modal_projector
    DiffusionModelARBase.maybe_configure_module(module, cfg)
    assert module.model.vision_tower is vision
    assert module.model.multi_modal_projector is projector


def test_revised_prompt_falls_back_to_the_full_trace():
    assert extract_revised_prompt("reason\nRevised Prompt:\nA fox in snow.") == "A fox in snow."
    assert extract_revised_prompt("no marker") == "no marker"


def test_optimizer_prefix_is_raw_text_and_keeps_the_user_prompt():
    prefixed = prefix_optimizer_prompt([{"role": "user", "content": "A fox in snow."}])
    assert prefixed[0]["content"].endswith("A fox in snow.")
    assert "Revised Prompt:" in prefixed[0]["content"]


def test_dual_grpo_uses_the_shared_loop_and_prompt_hook():
    from verl.experimental.agent_loop.agent_loop import _agent_loop_registry

    hook = VllmOmniPipelineBase.get_class("LTX2Pipeline", "dual_grpo").prepare_diffusion_prompt
    assert hook is prepare_ltx2_dual_grpo_prompt
    assert hook is not prepare_ltx2_prompt
    assert VllmOmniPipelineBase.get_class("LTX2Pipeline", "flow_grpo").prepare_diffusion_prompt is prepare_ltx2_prompt
    assert "ltx2_composite_single_turn_agent" not in _agent_loop_registry
    assert "composite_single_turn_agent" in _agent_loop_registry


def _dual_prompt_request(loop, **overrides) -> DiffusionPromptRequest:
    def reject_multimodal_assert(_has_multi_modal: bool) -> None:
        raise AssertionError("LTX prompt preparation must not require a Continuous Token processor")

    values = {
        "sampling_params": {},
        "raw_prompt": [{"role": "user", "content": "A fox in snow."}],
        "raw_negative_prompt": None,
        "prompt_token_ids": [9, 9],
        "tokenizer": MagicMock(return_value={"input_ids": [1, 2, 3]}),
        "processor": None,
        "dataset_cls": None,
        "data_config": {},
        "rollout_config": SimpleNamespace(prompt_length=128),
        "loop": loop,
        "ensure_multimodal_supported": reject_multimodal_assert,
        "extract_multimodal": AsyncMock(return_value={}),
    }
    values.update(overrides)
    return DiffusionPromptRequest(**values)


def test_dual_grpo_hook_prefixes_ar_text_and_keeps_the_diffusion_image():
    calls = []
    image = object()

    class Tokenizer:
        def __call__(self, text, **kwargs):
            calls.append((text, kwargs))
            return {"input_ids": [1, 2, 3]}

    class Dataset:
        @classmethod
        async def process_multi_modal_info(cls, messages, image_patch_size, config):
            del cls, image_patch_size, config
            content = messages[0]["content"]
            if not isinstance(content, list):
                return None, None, None
            images = [item["image"] for item in content if item.get("type") == "image"]
            return images or None, None, None

    original = [
        {
            "role": "user",
            "content": [{"type": "image", "image": image}, {"type": "text", "text": "A fox in snow."}],
        }
    ]
    revised = [{"role": "user", "content": "A quiet fox."}]

    async def run():
        loop = asyncio.get_running_loop()
        dataset = Dataset
        ar = await prepare_ltx2_dual_grpo_prompt(
            _dual_prompt_request(
                loop,
                tokenizer=Tokenizer(),
                dataset_cls=dataset,
                sampling_params={"stage": "ar"},
                raw_prompt=original,
            )
        )
        merged = _prompt_keeping_original_media(original, revised)
        diffusion = await prepare_ltx2_dual_grpo_prompt(
            _dual_prompt_request(
                loop,
                tokenizer=Tokenizer(),
                dataset_cls=dataset,
                sampling_params={"stage": "diffusion"},
                raw_prompt=merged,
                prompt_token_ids=None,
            )
        )
        return ar, diffusion, merged

    ar, diffusion, merged = asyncio.run(run())
    assert ar.prompt_ids == [1, 2, 3]
    assert calls[0][0].startswith("You are a Prompt Optimizer")
    assert calls[0][0].endswith("A fox in snow.")
    assert calls[0][1]["add_special_tokens"] is True
    assert ar.images is None
    assert diffusion.prompt_ids == [1, 2, 3]
    assert calls[1][0] == "A quiet fox."
    assert diffusion.images == [image]
    assert merged[0]["content"][0]["image"] is image


def test_ar_stage_uses_the_prompt_hook_when_registered():
    seen = {}

    async def prepare(sampling_params, **kwargs):
        seen["stage"] = sampling_params["stage"]
        seen["raw_prompt"] = kwargs["raw_prompt"]
        return SimpleNamespace(prompt_ids=[4, 5])

    async def generate(**kwargs):
        seen["prompt_ids"] = kwargs["prompt_ids"]
        return SimpleNamespace(
            num_preempted=None,
            extra_fields={
                "ar_response_ids": [6],
                "ar_response_mask": [1],
                "refined_prompt": [{"role": "user", "content": "revised"}],
                "text_encoder_responses": ["trace"],
            },
        )

    async def run():
        agent = object.__new__(CompositeSingleTurnAgentLoop)
        agent._diffusion_prompt_preparer = object()
        agent._prepare_prompt = prepare
        agent._get_routing_request_id = lambda uid: "rid"
        agent.server_manager = SimpleNamespace(generate=generate)
        return await agent._run_ar({"stage": "ar"}, raw_prompt=[{"role": "user", "content": "A fox"}])

    output = asyncio.run(run())
    assert seen["prompt_ids"] == [4, 5]
    assert output.prompt_ids == [4, 5]
    assert output.refined_prompt == [{"role": "user", "content": "revised"}]


def test_ar_stage_keeps_continuous_token_prompts_without_a_hook():
    async def tokenize(raw_prompt):
        assert raw_prompt == [{"role": "user", "content": "A fox"}]
        return [1, 2]

    async def generate(**kwargs):
        assert kwargs["prompt_ids"] == [1, 2]
        return SimpleNamespace(
            num_preempted=0,
            extra_fields={
                "ar_response_ids": [3],
                "ar_response_mask": [1],
                "refined_prompt": [{"role": "user", "content": "revised"}],
                "text_encoder_responses": ["trace"],
            },
        )

    async def run():
        agent = object.__new__(CompositeSingleTurnAgentLoop)
        agent._diffusion_prompt_preparer = None
        agent.ct_build_initial_tokens = tokenize
        agent._get_routing_request_id = lambda uid: "rid"
        agent.server_manager = SimpleNamespace(generate=generate)
        return await agent._run_ar({}, raw_prompt=[{"role": "user", "content": "A fox"}])

    output = asyncio.run(run())
    assert output.prompt_ids == [1, 2]


def test_diffusion_stage_keeps_the_original_image_on_the_rewritten_prompt(monkeypatch):
    image = {"type": "image", "image": object()}
    original = [{"role": "user", "content": [image, {"type": "text", "text": "Animate."}]}]
    seen = {}

    async def run_ar(sampling_params, **kwargs):
        del sampling_params, kwargs
        return SimpleNamespace(refined_prompt=[{"role": "user", "content": "A fox walks."}])

    async def diffusion_run(self, sampling_params, **kwargs):
        del self, sampling_params
        seen["raw_prompt"] = kwargs["raw_prompt"]
        seen["prompt_token_ids"] = kwargs.get("prompt_token_ids", "missing")
        return "diffusion"

    monkeypatch.setattr(DiffusionSingleTurnAgentLoop, "run", diffusion_run)

    async def run():
        agent = object.__new__(CompositeSingleTurnAgentLoop)
        agent._diffusion_prompt_preparer = object()
        agent._run_ar = run_ar
        return await agent.run({}, raw_prompt=original, prompt_token_ids=[8], diffusion_n=1)

    ar_output, diffusion_outputs = asyncio.run(run())
    assert diffusion_outputs == ["diffusion"]
    assert ar_output.refined_prompt == [{"role": "user", "content": "A fox walks."}]
    assert seen["prompt_token_ids"] == "missing"
    assert seen["raw_prompt"][0]["content"][0] is image
    assert seen["raw_prompt"][0]["content"][1] == {"type": "text", "text": "A fox walks."}


def test_ar_stage_does_not_run_diffusion():
    pipeline = object.__new__(LTX23PipelineWithDualLogProb)
    pipeline._forward_ar = MagicMock(return_value="ar-output")
    request = SimpleNamespace(
        sampling_params=SimpleNamespace(extra_args={"stage": "ar"}),
    )
    req = SimpleNamespace(num_reqs=1, requests=[request])

    assert pipeline.forward(req) == "ar-output"
    pipeline._forward_ar.assert_called_once_with(request)


def test_ar_generation_returns_one_revised_prompt(monkeypatch):
    pipeline = object.__new__(LTX23PipelineWithDualLogProb)
    pipeline.device = torch.device("cpu")
    pipeline.tokenizer = MagicMock()
    pipeline.tokenizer.pad_token_id = 0
    pipeline.tokenizer.eos_token_id = 1
    pipeline.tokenizer.batch_decode.return_value = ["think\nRevised Prompt:\nA quiet fox."]
    pipeline.text_encoder = MagicMock()
    pipeline.text_encoder.generation_config = SimpleNamespace(eos_token_id=1)

    prompt = torch.tensor([[7, 8]])
    response = torch.tensor([[7, 8, 3, 4]])
    score = torch.zeros(1, 2, 6)
    score[0, 0, 3] = 2.0
    score[0, 1, 4] = 2.0
    pipeline.text_encoder.generate.return_value = SimpleNamespace(sequences=response, scores=[score[:, 0], score[:, 1]])
    monkeypatch.setattr(
        "verl_omni.pipelines.ltx2_dual_grpo.vllm_omni_rollout_adapter.get_response_mask",
        lambda **kwargs: torch.ones(1, 2, dtype=torch.long),
    )

    output = pipeline._forward_ar(
        SimpleNamespace(
            prompt={"prompt_ids": prompt, "prompt_mask": torch.ones_like(prompt)},
            sampling_params=SimpleNamespace(extra_args={"response_length": 2, "ar_logprobs": True}, seed=None),
        )
    )

    assert isinstance(output, DiffusionOutput)
    revised = output.output["metadata"]["rl"]["refined_prompt"]
    assert revised == [[{"role": "user", "content": "A quiet fox."}]]
    assert output.output["metadata"]["rl"]["ar_response_ids"] == [[3, 4]]


def _run_ltx2_launcher(tmp_path, script_name, *, env_updates=None):
    script = Path(__file__).resolve().parents[2] / "examples/dualgrpo_trainer/ltx2" / script_name
    args_path = tmp_path / "args.txt"
    python = tmp_path / "python3"
    python.write_text('#!/bin/sh\nprintf "%s\\n" "$@" > "$LTX_TEST_ARGS"\n')
    python.chmod(0o755)
    env = {
        **os.environ,
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "OUTPUT_DIR": str(tmp_path / "output"),
        "LTX_TEST_ARGS": str(args_path),
    }
    if env_updates:
        env.update(env_updates)
    subprocess.run(
        ["bash", str(script)],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    overrides = {}
    for arg in args_path.read_text().splitlines():
        if "=" not in arg:
            continue
        key, value = arg.split("=", 1)
        overrides[key.lstrip("+")] = value
    return overrides


@pytest.mark.parametrize(
    ("script_name", "task", "freeze"),
    [
        ("run_ltx2_3_t2av_lora.sh", None, "false"),
        ("run_ltx2_3_t2av_ar_lora_grpo.sh", None, "true"),
        ("run_ltx2_3_ti2va_ar_lora_grpo.sh", "ti2va", "true"),
    ],
)
def test_ltx2_dual_launcher_uses_flowgrpo_combined_reward(tmp_path, script_name, task, freeze):
    env_updates = {"LTX_TASK": task or "t2av"}
    if freeze is not None:
        env_updates["LTX_FREEZE_DIFFUSION"] = freeze
    overrides = _run_ltx2_launcher(tmp_path, script_name, env_updates=env_updates)
    assert overrides["trainer.use_v1"] == "false"
    assert overrides["algorithm.trainer_type"] == "composite_policy_gradient"
    assert overrides["actor_rollout_ref.model.algorithm"] == "dual_grpo"
    assert overrides["actor_rollout_ref.rollout.agent.default_agent_loop"] == "composite_single_turn_agent"
    assert overrides["reward.reward_functions.clap.name"] == "compute_score"
    assert overrides["reward.reward_functions.clap.weight"] == "1.0"
    assert overrides["reward.reward_functions.imagebind.name"] == "compute_score_native"
    assert overrides["reward.reward_functions.imagebind.weight"] == "1.0"
    assert overrides["reward.reward_functions.imagebind.model"] == "imagebind"
    assert overrides["reward.models.imagebind.backend"] == "native"
    assert "reward.reward_functions.ar.name" not in overrides
    assert "reward.scorers.ar.name" not in overrides
    assert "reward.models.unified_reward.backend" not in overrides
    if task is not None:
        assert overrides["actor_rollout_ref.rollout.pipeline.task"] == task
    else:
        assert "actor_rollout_ref.rollout.pipeline.task" not in overrides
    if freeze is not None:
        assert overrides["actor_rollout_ref.model.freeze_diffusion"] == freeze
    else:
        assert "actor_rollout_ref.model.freeze_diffusion" not in overrides


def test_ltx2_full_weight_ar_launcher_avoids_lora_checkpoint_dir(tmp_path):
    """Full-weight AR must not resume LoRA PEFT weights via an inherited OUTPUT_DIR."""
    lora_output = tmp_path / "outputs" / "ltx2_3_t2av_ar_lora_grpo"
    overrides = _run_ltx2_launcher(
        tmp_path,
        "run_ltx2_3_t2av_ar_grpo.sh",
        env_updates={
            "OUTPUT_DIR": str(lora_output),
            "EXP_NAME": "ltx2_3_t2av_ar_lora_grpo",
            "LTX_FREEZE_DIFFUSION": "true",
        },
    )
    assert overrides["actor_rollout_ref.model.lora_rank"] == "0"
    assert overrides["actor_rollout_ref.model.lora.merge"] == "False"
    assert overrides["trainer.experiment_name"] == "ltx2_3_t2av_ar_grpo"
    assert overrides["trainer.default_local_dir"].endswith("ltx2_3_t2av_ar_grpo/checkpoints")
    assert "ar_lora_grpo" not in overrides["trainer.default_local_dir"]
