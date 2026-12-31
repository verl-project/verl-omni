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

import pytest
from select_pr_ci_plan import load_workflow_push_filters


def _load_selector():
    path = Path(__file__).parents[1] / "gpu_smoke/select_gpu_smoke_groups.py"
    spec = importlib.util.spec_from_file_location("gpu_smoke_selector_under_test", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_qwen3_tts_smoke_files_select_only_omni_e2e_group():
    selector = _load_selector()

    selected = selector.select_group_names(
        [
            ".github/qwen_tts_pin.txt",
            "tests/special_e2e/build_qwen3_tts_tiny_random.py",
            "tests/special_e2e/run_qwen3_tts_grpo_smoke.sh",
            "tests/special_e2e/create_dummy_qwen3_tts_grpo_data.py",
            "tests/special_e2e/qwen3_tts_dummy_reward.py",
        ]
    )

    assert selected == ["ci-e2e-omni"]


def test_minicpmo_smoke_files_select_only_omni_e2e_group():
    selector = _load_selector()

    selected = selector.select_group_names(
        [
            "tests/special_e2e/build_minicpmo_tiny_random.py",
            "tests/special_e2e/create_dummy_minicpmo_avqa_data.py",
            "tests/special_e2e/run_gspo_minicpmo_thinker_lora_v1_smoke.sh",
        ]
    )

    assert selected == ["ci-e2e-omni"]


def test_minicpm_pipeline_changes_select_omni_e2e_group():
    selector = _load_selector()

    for path in (
        "verl_omni/pipelines/minicpm/thinker_training_adapter.py",
        "verl_omni/pipelines/minicpm/omni_rollout_adapter.py",
        "verl_omni/pipelines/minicpm/media_inputs.py",
        "verl_omni/pipelines/minicpm/prompt_parity.py",
        "verl_omni/pipelines/minicpm/reward_decode.py",
    ):
        assert "ci-e2e-omni" in selector.select_group_names([path]), path


def test_shared_omni_veomni_engine_and_adapters_select_omni_smoke():
    selector = _load_selector()
    for path in (
        "verl_omni/workers/engine/veomni/omni_impl.py",
        "verl_omni/pipelines/model_base.py",
        "verl_omni/pipelines/qwen3_omni/thinker_training_adapter.py",
        "verl_omni/pipelines/qwen3_omni/veomni.py",
    ):
        assert "ci-e2e-omni" in selector.select_group_names([path]), path


def test_files_outside_the_push_filter_select_nothing():
    selector = _load_selector()

    for path in (
        "docs/contributing/x.md",
        ".agents/rules/x.md",
        "examples/flowgrpo_trainer/bagel/run.sh",
        "examples/grpo_trainer/qwen3_tts/run_qwen3_tts_grpo.sh",
        "tests/workers/test_omni_veomni_engine_on_cpu.py",
        "tests/pipelines/test_qwen3_omni_veomni_on_cpu.py",
        "tests/models/x_on_cpu.py",
        "tests/x_on_cpu.py",
    ):
        assert selector.select_group_names([path]) == [], path


def test_ignored_files_leave_the_other_files_selection_unchanged():
    selector = _load_selector()

    assert selector.select_group_names(["docs/x.md", "verl_omni/trainer/omni/x.py"]) == ["ci-e2e-omni"]
    assert selector.select_group_names(["tests/pipelines/x_on_cpu.py", "tests/workers/x_gpu.py"]) == ["ci-core"]


def test_relevant_file_matching_no_group_rule_still_selects_every_group():
    selector = _load_selector()

    assert selector.select_group_names(["tests/models/x_gpu.py"]) == selector.all_group_names()


def test_selector_reads_the_gpu_smoke_workflow_push_filter():
    selector = _load_selector()
    workflow = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "gpu_smoke.yml"

    gpu_push_paths = selector._gpu_push_paths()
    assert gpu_push_paths == load_workflow_push_filters(workflow)[1]
    assert "tests/model_merger/**" in gpu_push_paths


def test_empty_diff_selects_every_group_and_empty_plan_needs_no_runner():
    selector = _load_selector()

    assert selector.select_group_names([]) == selector.all_group_names()
    assert selector.build_plan([]) == {"groups": [], "group_count": 0, "total_gpus": 0, "runner_size": "none"}


def test_true_on_policy_files_select_the_groups_that_run_their_gpu_tests():
    selector = _load_selector()

    for path in (
        "verl_omni/models/transformers/qwen3_omni.py",
        "tests/models/test_qwen3_omni_vllm_fused_moe_experts_gpu.py",
    ):
        assert "ci-core" in selector.select_group_names([path]), path
    for path in (
        "verl_omni/models/transformers/qwen3_omni.py",
        "tests/special_e2e/run_qwen3_omni_true_on_policy_gate.sh",
    ):
        assert "ci-e2e-omni" in selector.select_group_names([path]), path


def test_core_gpu_stack_files_select_the_ci_core_group():
    selector = _load_selector()
    for path in (
        "tests/model_merger/test_boogu_image_merger.py",
        "tests/model_merger/test_boogu_image_lora_fusion.py",
        "tests/utils/test_boogu_image_flops_counter.py",
        "tests/workers/test_fsdp_lora_collection_gpu.py",
        "tests/pipelines/test_minimax_h3_meta_output.py",
    ):
        assert selector.select_group_names([path]) == ["ci-core"], path


def test_minimax_h3_rollout_adapters_select_core_and_diffusion():
    selector = _load_selector()
    for path in (
        "verl_omni/pipelines/minimax_h3_diffusion_nft/vllm_omni_rollout_adapter.py",
        "verl_omni/pipelines/minimax_h3_flow_grpo/vllm_omni_rollout_adapter.py",
    ):
        assert selector.select_group_names([path]) == ["ci-core", "ci-e2e-diffusion"], path


def test_omni_e2e_runner_forwards_trainer_args_to_every_run_test():
    # A run_test that drops the trainer args silently loses the configured
    # rendezvous port range, so every launched command must forward them.
    script = Path(__file__).parents[1] / "gpu_smoke/run_gpu_smoke_omni_e2e.sh"
    blocks = script.read_text().split("run_test ")[1:]
    assert blocks, "no run_test blocks found in the omni e2e runner"
    for block in blocks:
        commands = [line for line in block.splitlines() if not line.lstrip().startswith("#")]
        assert any('"${omni_trainer_args[@]}"' in line for line in commands), block.splitlines()[0]


def test_fsdp_engine_impls_select_their_e2e_smoke_groups():
    selector = _load_selector()
    assert selector.select_group_names(["verl_omni/workers/engine/fsdp/diffusers_impl.py"]) == [
        "ci-core",
        "ci-e2e-diffusion",
    ]
    assert selector.select_group_names(["verl_omni/workers/engine/fsdp/omni_impl.py"]) == [
        "ci-core",
        "ci-e2e-omni",
    ]
    assert selector.select_group_names(["verl_omni/workers/engine/lora_adapter_mixin.py"]) == [
        "ci-core",
        "ci-e2e-omni",
        "ci-e2e-diffusion",
    ]


def test_worker_surfaces_every_trainer_runs_select_full_suite():
    selector = _load_selector()
    for path in (
        "verl_omni/workers/engine_workers.py",
        "verl_omni/checkpoint_engine/omni.py",
        "verl_omni/workers/engine/fsdp/utils/fsdp_utils.py",
        "verl_omni/workers/rollout/replica.py",
        "verl_omni/workers/utils/losses.py",
    ):
        assert selector.select_group_names([path]) == selector.all_group_names(), path


def test_worker_family_configs_and_rpc_surfaces_select_their_e2e_smoke():
    selector = _load_selector()
    assert "ci-e2e-omni" in selector.select_group_names(["verl_omni/workers/config/omni/model.py"])
    assert "ci-e2e-omni" in selector.select_group_names(["verl_omni/workers/omni_engine_workers.py"])
    assert "ci-e2e-diffusion" in selector.select_group_names(["verl_omni/workers/config/diffusion/actor.py"])
    assert "ci-e2e-diffusion" in selector.select_group_names(["verl_omni/workers/detach_actor_worker.py"])


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("verl_omni/model_merger/x.py", ["ci-core"]),
        ("verl_omni/tools/agent_helper/x.py", ["ci-core"]),
        ("verl_omni/tools/trajectory/x.py", ["ci-core"]),
        ("verl_omni/tools/image_gen.py", ["ci-core"]),
        ("verl_omni/tools/tq_rollout_probe.py", ["ci-e2e-diffusion"]),
        ("verl_omni/tools/consistency_capture.py", ["ci-e2e-diffusion"]),
        ("verl_omni/tools/numa.py", ["ci-core", "ci-e2e-omni", "ci-e2e-diffusion"]),
        ("verl_omni/tools/__init__.py", ["ci-core", "ci-e2e-omni", "ci-e2e-diffusion"]),
        ("verl_omni/utils/mfu/x.py", ["ci-core", "ci-e2e-omni", "ci-e2e-diffusion"]),
        ("verl_omni/utils/agentic/x.py", ["ci-core", "ci-e2e-omni"]),
        ("verl_omni/models/transformers/qwen3_tts.py", ["ci-e2e-omni"]),
        ("verl_omni/utils/duplex/x.py", ["ci-e2e-omni"]),
        ("verl_omni/utils/reward_score/pickscore_reward.py", ["ci-e2e-diffusion"]),
        ("verl_omni/utils/reward_score/other_reward.py", ["ci-core", "ci-e2e-omni", "ci-e2e-diffusion"]),
        ("verl_omni/trainer/x.py", ["ci-core", "ci-e2e-omni", "ci-e2e-diffusion"]),
        ("verl_omni/trainer/config/x.yaml", ["ci-core", "ci-e2e-omni", "ci-e2e-diffusion"]),
        ("verl_omni/protocol/rollout_media.py", ["ci-core", "ci-e2e-omni", "ci-e2e-diffusion"]),
        ("verl_omni/version/x.py", []),
        ("verl_omni/pipelines/cosmos3/x.py", ["ci-e2e-diffusion"]),
    ],
)
def test_bucket_rules_classify_verl_omni_paths(path, expected):
    selector = _load_selector()

    assert selector.select_group_names([path]) == expected


def test_diffusion_e2e_support_files_select_diffusion_group():
    selector = _load_selector()
    for path in (
        "tests/pipelines/test_minimax_h3_meta_output_npu.py",
        "tests/pipelines/test_minimax_h3_image_native_npu.py",
        "tests/special_e2e/create_dummy_image_edit_data.py",
        "tests/special_e2e/build_boogu_image_tiny_random.py",
        "tests/special_e2e/build_minimax_h3_tiny_random.py",
        "tests/special_e2e/create_dummy_h3_data.py",
        "tests/special_e2e/minimax_h3_tiny_patch/sitecustomize.py",
    ):
        assert "ci-e2e-diffusion" in selector.select_group_names([path]), path
