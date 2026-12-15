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
"""Exercise the shipped PE recipe and its image interfaces without model downloads."""

import base64
import re
import subprocess
from pathlib import Path

import pytest
from omegaconf import OmegaConf
from PIL import Image
from verl.experimental.agent_loop.agent_loop import _agent_loop_registry
from verl.trainer.ppo.reward import resolve_reward_manager_cls
from verl.trainer.ppo.utils import need_critic, need_reference_policy
from verl.trainer.ppo.v1 import PPOTrainerSync, get_trainer_cls
from verl.utils.config import omega_conf_to_dataclass, validate_config
from verl.utils.import_utils import load_class_from_fqn

from verl_omni.trainer.main_omni import validate_omni_config
from verl_omni.utils.prompt_rewrite import extract_pe_prompt, extract_prompt
from verl_omni.workers.config.reward import reward_role_required, validate_reward_model_terms

ROOT = Path(__file__).resolve().parents[3]


def test_image_prompt_preserves_the_description_after_repeated_headings():
    # Verbatim final section of a Qwen3-VL-4B response to the R2I barber pole prompt.
    description = (
        "A classic barber pole with red, white, and blue spiral stripes standing outside a barbershop, "
        "set against a bright sunny day with a sidewalk and storefront in the background."
    )
    response = "Final Revised Prompt:\nRevised Prompt:\n" + description
    assert extract_pe_prompt(response) == description
    assert extract_prompt([response]) == ["Revised Prompt:\n" + description]

    # Verbatim final section of the GPU validation response for GADGET.
    description = (
        'A clean digital display showing the word "GADGET" with each letter accompanied by its 8-bit binary '
        "representation (e.g., G=01000110, A=01000001, etc.), arranged in a row with each character and its "
        "binary code clearly labeled. Use a modern, minimalist UI style with a dark background and glowing "
        "white or blue text. Include subtle digital circuit or binary LED effects around the text for a tech aesthetic."
    )
    response = "**Revised Prompt:**\n\n" + description
    assert extract_pe_prompt(response) == description
    assert extract_prompt([response]) == ["**\n\n" + description]

    assert extract_pe_prompt("**Revised Prompt:**\nDraft cat.\n\nRevised Prompt: Final dog.") == "Final dog."
    assert extract_pe_prompt("**Final Revised Prompt:**\n\n") == ""
    sign = 'A neon sign reading "Revised Prompt: OPEN" above a shop.'
    assert extract_pe_prompt("**Revised Prompt:**\n" + sign) == sign


@pytest.fixture(scope="module")
def recipe():
    launcher = ROOT / "examples/grpo_trainer/prompt_enhancer/run_sd35.sh"
    output = subprocess.check_output(["bash", str(launcher), "--cfg", "job", "--resolve"], cwd=ROOT, text=True)
    return OmegaConf.create(output)


def test_recipe_selects_sync_grpo_and_independent_generator(recipe):
    validate_omni_config(recipe)
    validate_config(recipe, use_reference_policy=need_reference_policy(recipe), use_critic=need_critic(recipe))
    validate_reward_model_terms(recipe)
    runner = load_class_from_fqn(recipe.trainer.task_runner_class)
    agent = recipe.actor_rollout_ref.rollout.agent
    manager = load_class_from_fqn(agent.agent_loop_manager_class)
    loop = load_class_from_fqn(_agent_loop_registry[agent.default_agent_loop]["_target_"])

    from verl_omni.agent_loop.prompt_enhancer import PromptEnhancerAgentLoop, PromptEnhancerAgentLoopManager
    from verl_omni.trainer.prompt_enhancer import (
        PromptEnhancerTaskRunner,
        _generator_manager,
        validate_generator_config,
        validate_visual_rewards,
    )
    from verl_omni.workers.rollout.vllm_rollout.vllm_omni_async_server import vLLMOmniReplica

    validate_generator_config(recipe)
    validate_visual_rewards(recipe)
    assert runner is PromptEnhancerTaskRunner
    assert manager is PromptEnhancerAgentLoopManager
    assert loop is PromptEnhancerAgentLoop
    assert get_trainer_cls(recipe.trainer.v1.trainer_mode) is PPOTrainerSync
    assert recipe.algorithm.adv_estimator == "grpo"
    assert recipe.actor_rollout_ref.rollout.name == "vllm"
    assert recipe.reward.num_workers == 0 and reward_role_required(recipe)
    servers = _generator_manager(recipe.generator)
    assert servers.rollout_replica_class is vLLMOmniReplica
    assert servers.model_config.algorithm == "inference"
    rollout = omega_conf_to_dataclass(servers.rollout_config)
    assert rollout.serve_native_images
    assert not rollout.enable_sleep_mode


def test_image_endpoint_is_available_on_the_vllm_app(recipe):
    from vllm.utils.argparse_utils import FlexibleArgumentParser
    from vllm_omni.entrypoints.cli.serve import cmd_init

    from verl_omni.workers.config import DiffusionRolloutConfig
    from verl_omni.workers.rollout.vllm_rollout.vllm_omni_async_server import (
        _build_server_app,
        _TrackingCliCommand,
    )

    parser = FlexibleArgumentParser()
    _TrackingCliCommand(cmd_init()[0]).subparser_init(parser.add_subparsers(required=True, dest="subparser"))
    args = parser.parse_args(["serve", recipe.generator.model.path])
    args.model = args.model_tag
    default = DiffusionRolloutConfig()
    ordinary = _build_server_app(args, serve_native_images=default.serve_native_images)
    assert "/v1/images/generations" not in ordinary.openapi()["paths"]
    rollout = omega_conf_to_dataclass(recipe.generator.rollout)
    app = _build_server_app(args, serve_native_images=rollout.serve_native_images)
    paths = app.openapi()["paths"]
    assert "post" in paths["/v1/images/generations"]
    assert "post" in paths["/v1/chat/completions"]


@pytest.mark.asyncio
async def test_visual_reward_preserves_original_caption_and_pixels(recipe):
    from verl_omni.agent_loop.prompt_enhancer import _decode_image, _visual_request
    from verl_omni.utils.reward_score.scorers.pickscore import PickScoreScorer

    # Use an actual bundled image and its published caption as the independent reference.
    source, caption = re.search(
        r'<img src="(docs/assets/arch.png)" alt="([^"]+)"', (ROOT / "README.md").read_text(encoding="utf-8")
    ).groups()
    path = ROOT / source
    pixels = _decode_image(base64.b64encode(path.read_bytes()).decode("ascii"))
    request = _visual_request(pixels, {"data_source": source, "reward_model": {"ground_truth": caption}})
    manager = resolve_reward_manager_cls(recipe)(recipe, tokenizer=None, compute_score=None)
    inputs = await manager._build_reward_kwargs(request[0])
    prompt, _, image = PickScoreScorer()._prepare_request(inputs)
    assert prompt == caption
    with Image.open(path) as original:
        assert image.size == original.size
        assert image.tobytes() == original.convert("RGB").tobytes()


def test_startup_tracks_and_removes_unready_placement_groups(monkeypatch):
    from types import SimpleNamespace

    import verl.single_controller.ray.base as ray_base

    import verl_omni.trainer.prompt_enhancer as pe

    created = [SimpleNamespace(id="pg-ready"), SimpleNamespace(id="pg-pending")]
    it = iter(created)
    removed = []
    monkeypatch.setattr(ray_base, "placement_group", lambda *args, **kwargs: next(it))
    monkeypatch.setattr(pe, "remove_placement_group", removed.append)

    startup_groups = []
    generator_groups = []
    removed_ids = set()
    replica = SimpleNamespace(resource_pool=SimpleNamespace(pgs=[created[0]]), workers=[], servers=[])
    manager = SimpleNamespace(global_load_balancer=None, rollout_replicas=[replica])

    with pytest.raises(TimeoutError):
        with pe._managed_services() as services:
            services.callback(pe._remove_placement_groups, startup_groups, removed_ids)
            with pe._track_placement_groups(startup_groups):
                ray_base.placement_group()
                services.callback(pe._release_generator, manager, generator_groups, removed_ids)
                with pe._track_placement_groups(generator_groups):
                    ray_base.placement_group()
                    raise TimeoutError("startup expired before pg.ready() returned")

    assert len(removed) == 2
    assert {g.id for g in removed} == {"pg-ready", "pg-pending"}
