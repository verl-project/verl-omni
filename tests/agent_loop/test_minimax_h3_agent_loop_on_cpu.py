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
"""CPU tests for MiniMax H3 token-id-native prompt preparation."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from verl_omni.agent_loop.diffusion_prompt import DiffusionPromptRequest, resolve_diffusion_architecture
from verl_omni.agent_loop.single_turn_agent_loop import DiffusionSingleTurnAgentLoop
from verl_omni.pipelines.minimax_h3_diffusion_nft.common import (
    MINIMAX_H3_TOKEN_ID_NATIVE_KEY,
    messages_to_text,
)
from verl_omni.pipelines.minimax_h3_diffusion_nft.rollout_prompt import (
    MiniMaxH3PromptMixin,
    prepare_minimax_h3_prompt,
    reference_media,
)
from verl_omni.pipelines.model_base import VllmOmniPipelineBase


def _request(loop, **overrides) -> DiffusionPromptRequest:
    values = {
        "sampling_params": {"temperature": 1.0},
        "raw_prompt": [{"role": "user", "content": "Raw H3 prompt"}],
        "raw_negative_prompt": None,
        "prompt_token_ids": None,
        "tokenizer": None,
        "processor": None,
        "dataset_cls": None,
        "data_config": {},
        "rollout_config": SimpleNamespace(prompt_length=128),
        "loop": loop,
        "ensure_multimodal_supported": lambda has_multi_modal: None,
        "extract_multimodal": AsyncMock(return_value={}),
    }
    values.update(overrides)
    return DiffusionPromptRequest(**values)


def test_messages_to_text_ignores_structured_media_items():
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": object()},
                {"type": "video", "video": object()},
                {"type": "text", "text": "A campfire under the stars."},
            ],
        }
    ]

    assert messages_to_text(messages) == "A campfire under the stars."


def test_h3_prompt_preserves_reference_media_paths():
    image = object()
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "video", "video": "/tmp/reference.mp4", "start_time_seconds": 1.5},
                {"type": "audio", "audio": "/tmp/reference.wav"},
                {"type": "text", "text": "Animate the references."},
            ],
        }
    ]

    assert reference_media(messages) == {
        "images": [image],
        "videos": [{"path": "/tmp/reference.mp4", "start_time_seconds": 1.5}],
        "audios": ["/tmp/reference.wav"],
    }


def test_h3_prompt_tokenizes_raw_text_without_special_tokens():
    calls = []

    class Tokenizer:
        def __call__(self, text, **kwargs):
            calls.append((text, kwargs))
            return {"input_ids": [11, 12, 13]}

    async def run():
        return await prepare_minimax_h3_prompt(
            _request(
                asyncio.get_running_loop(),
                tokenizer=Tokenizer(),
                raw_prompt=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": object()},
                            {"type": "text", "text": "Raw H3 prompt"},
                        ],
                    }
                ],
            )
        )

    prepared = asyncio.run(run())
    assert prepared.prompt_ids == [11, 12, 13]
    assert prepared.sampling_params[MINIMAX_H3_TOKEN_ID_NATIVE_KEY] is True
    assert calls == [
        (
            "Raw H3 prompt",
            {
                "padding": False,
                "truncation": True,
                "max_length": 128,
                "add_special_tokens": False,
            },
        )
    ]


def test_h3_prompt_rejects_empty_text():
    async def run():
        return await prepare_minimax_h3_prompt(
            _request(
                asyncio.get_running_loop(),
                raw_prompt=[{"role": "user", "content": ""}],
            )
        )

    with pytest.raises(ValueError, match="non-empty text prompt"):
        asyncio.run(run())


def test_hydra_instantiate_uses_resolved_architecture_strings_for_a_hub_id():
    from hydra.utils import instantiate

    class Tokenizer:
        def __call__(self, text, **kwargs):
            del text, kwargs
            return {"input_ids": [11, 12]}

        def apply_chat_template(self, *args, **kwargs):
            raise AssertionError("H3 prompt encoding must not apply a chat template")

    rollout = SimpleNamespace(
        prompt_length=32,
        enable_prompt_embed_cache=False,
        enable_prompt_embed_cache_routing_affinity=False,
    )
    trainer_config = SimpleNamespace(
        config=SimpleNamespace(
            actor_rollout_ref=SimpleNamespace(
                rollout=rollout,
                model=SimpleNamespace(architecture=None, algorithm=None, path="org/minimax-h3"),
            )
        )
    )
    server = SimpleNamespace(
        generate=AsyncMock(
            return_value=SimpleNamespace(
                artifacts={},
                diffusion_output=object(),
                log_probs=None,
                num_preempted=None,
                extra_fields={},
            )
        )
    )

    async def run():
        agent = instantiate(
            {"_target_": "verl_omni.agent_loop.single_turn_agent_loop.DiffusionSingleTurnAgentLoop"},
            trainer_config=trainer_config,
            server_manager=server,
            tokenizer=Tokenizer(),
            processor=None,
            dataset_cls=None,
            data_config=SimpleNamespace(config={}),
            model_architecture="MiniMaxH3Pipeline",
            model_algorithm="flow_grpo",
        )
        await agent.run({}, raw_prompt=[{"role": "user", "content": "Raw H3 prompt"}])

    asyncio.run(run())
    assert server.generate.await_args.kwargs["sampling_params"][MINIMAX_H3_TOKEN_ID_NATIVE_KEY] is True


def test_local_model_index_selects_the_h3_preparer(tmp_path):
    (tmp_path / "model_index.json").write_text('{"_class_name": "MiniMaxH3Pipeline"}')
    model = SimpleNamespace(architecture=None, algorithm="flow_grpo", path=str(tmp_path))

    assert resolve_diffusion_architecture(model) == "MiniMaxH3Pipeline"

    class Tokenizer:
        def __call__(self, text, **kwargs):
            del text, kwargs
            return {"input_ids": [11, 12]}

        def apply_chat_template(self, *args, **kwargs):
            raise AssertionError("H3 prompt encoding must not apply a chat template")

    rollout = SimpleNamespace(
        prompt_length=32,
        enable_prompt_embed_cache=False,
        enable_prompt_embed_cache_routing_affinity=False,
    )
    trainer_config = SimpleNamespace(
        config=SimpleNamespace(actor_rollout_ref=SimpleNamespace(rollout=rollout, model=model))
    )
    server = SimpleNamespace(
        generate=AsyncMock(
            return_value=SimpleNamespace(
                artifacts={},
                diffusion_output=object(),
                log_probs=None,
                num_preempted=None,
                extra_fields={},
            )
        )
    )

    async def run():
        agent = DiffusionSingleTurnAgentLoop(
            trainer_config,
            server_manager=server,
            tokenizer=Tokenizer(),
            processor=None,
            dataset_cls=None,
            data_config=SimpleNamespace(config={}),
        )
        await agent.run({}, raw_prompt=[{"role": "user", "content": "Raw H3 prompt"}])

    asyncio.run(run())
    assert server.generate.await_args.kwargs["sampling_params"][MINIMAX_H3_TOKEN_ID_NATIVE_KEY] is True


def test_shared_diffusion_loop_uses_h3_preparer_for_h3_architecture():
    class Tokenizer:
        def __init__(self):
            self.calls = []

        def __call__(self, text, **kwargs):
            self.calls.append((text, kwargs))
            return {"input_ids": [11, 12, 13]}

        def apply_chat_template(self, *args, **kwargs):
            raise AssertionError("H3 prompt encoding must not apply a chat template")

    tokenizer = Tokenizer()
    rollout = SimpleNamespace(
        prompt_length=128,
        enable_prompt_embed_cache=False,
        enable_prompt_embed_cache_routing_affinity=False,
    )
    trainer_config = SimpleNamespace(
        config=SimpleNamespace(
            actor_rollout_ref=SimpleNamespace(
                rollout=rollout,
                model=SimpleNamespace(architecture="MiniMaxH3Pipeline", algorithm="flow_grpo"),
            )
        )
    )
    generated = SimpleNamespace(
        artifacts={},
        diffusion_output=object(),
        log_probs=None,
        num_preempted=None,
        extra_fields={},
    )
    server = SimpleNamespace(generate=AsyncMock(return_value=generated))

    async def run():
        agent = DiffusionSingleTurnAgentLoop(
            trainer_config,
            server_manager=server,
            tokenizer=tokenizer,
            processor=None,
            dataset_cls=None,
            data_config=SimpleNamespace(config={}),
        )
        assert agent.continuous_token_builder is not None
        await agent.run({"temperature": 1.0}, raw_prompt=[{"role": "user", "content": "Raw H3 prompt"}])

    asyncio.run(run())
    assert tokenizer.calls[0][1]["add_special_tokens"] is False
    assert server.generate.await_args.kwargs["prompt_ids"] == [11, 12, 13]
    assert server.generate.await_args.kwargs["sampling_params"][MINIMAX_H3_TOKEN_ID_NATIVE_KEY] is True
    hook = MiniMaxH3PromptMixin.prepare_diffusion_prompt
    assert VllmOmniPipelineBase.get_class("MiniMaxH3Pipeline", "flow_grpo").prepare_diffusion_prompt is hook
    assert VllmOmniPipelineBase.get_class("MiniMaxH3Pipeline", "diffusion_nft").prepare_diffusion_prompt is hook
    assert VllmOmniPipelineBase.get_class("MiniMaxH3ImagePipeline", "flow_grpo").prepare_diffusion_prompt is hook
    assert VllmOmniPipelineBase.get_class("MiniMaxH3ImagePipeline", "diffusion_nft").prepare_diffusion_prompt is hook
