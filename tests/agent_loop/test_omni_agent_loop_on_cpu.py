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
"""CPU tests for OmniAgentLoop wiring and the dump helpers it delegates to."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from verl.experimental.agent_loop import AgentLoopManager
from verl.experimental.agent_loop.agent_loop import AgentLoopWorker

import verl_omni  # noqa: F401
from verl_omni.agent_loop import omni_agent_loop
from verl_omni.agent_loop.omni_agent_loop import OmniAgentLoopManager, OmniAgentLoopWorker
from verl_omni.tools.trajectory import (
    get_active_trajectory_relpath,
    get_active_user_prompt,
    reset_active_trajectory_relpath,
    reset_active_user_prompt,
    set_active_trajectory_relpath,
    set_active_user_prompt,
)
from verl_omni.utils.agentic.image_gen_rollout_dump import discard_invalid_rollouts
from verl_omni.utils.agentic.image_gen_rollout_parse import (
    extract_generate_image_prompts,
    split_env_blob,
    split_rollout_turns,
    turn_kind,
)


def test_worker_stamps_rollout_kwargs_and_resets_context(monkeypatch):
    captured: dict = {"kwargs": None}

    async def _parent_run(self, sampling_params, trajectory, *, agent_name, trace=True, **kwargs):
        del sampling_params, trajectory, agent_name, trace
        captured["kwargs"] = dict(kwargs)
        captured["relpath_during_run"] = get_active_trajectory_relpath()
        captured["user_prompt_during_run"] = get_active_user_prompt()
        return "ok"

    monkeypatch.setattr(AgentLoopWorker, "_run_agent_loop", _parent_run)
    worker = OmniAgentLoopWorker.__new__(OmniAgentLoopWorker)
    assert OmniAgentLoopWorker._AGENTIC_FUNCTION_TOOLS.is_file()

    prior_path = set_active_trajectory_relpath("prior/path")
    prior_prompt = set_active_user_prompt("prior prompt")

    async def _run_then_read_context():
        result = await OmniAgentLoopWorker._run_agent_loop(
            worker,
            {},
            {"step": 7, "sample_index": 3, "rollout_n": 1, "validate": False},
            agent_name="image_gen_tool_agent",
            raw_prompt=[{"role": "user", "content": "draw a cafe poster"}],
        )
        return result, get_active_trajectory_relpath(), get_active_user_prompt()

    try:
        result, path_after, prompt_after = asyncio.run(_run_then_read_context())
    finally:
        reset_active_user_prompt(prior_prompt)
        reset_active_trajectory_relpath(prior_path)

    assert result == "ok"
    assert captured["kwargs"]["_agentic_step"] == 7
    assert captured["kwargs"]["_agentic_validate"] is False
    assert captured["kwargs"]["_agentic_trajectory_relpath"] == "step_000007/sample_3.01"
    assert captured["relpath_during_run"] == "step_000007/sample_3.01"
    assert captured["user_prompt_during_run"] == "draw a cafe poster"
    assert path_after == "prior/path"
    assert prompt_after == "prior prompt"


def test_manager_dumps_before_discarding_invalid_rollouts(monkeypatch):
    from omegaconf import OmegaConf

    order: list[str] = []
    monkeypatch.setattr(AgentLoopManager, "generate_sequences", lambda self, prompts: prompts.output)
    monkeypatch.setattr(omni_agent_loop, "dump_raw_rollouts", lambda **kwargs: order.append("dump") or kwargs)
    monkeypatch.setattr(omni_agent_loop, "discard_invalid_rollouts", lambda output: order.append("discard") or output)
    monkeypatch.setattr(omni_agent_loop, "AgenticRewardMetrics", SimpleNamespace(aggregate=lambda batch: {}))

    manager = OmniAgentLoopManager.__new__(OmniAgentLoopManager)
    manager._monitor_tokenizer = object()
    manager.config = OmegaConf.create({"agentic_image_gen": {"vllm_url": "http://cli", "good_enough_threshold": 0.55}})
    output = SimpleNamespace(non_tensor_batch={"extra_info": np.array([{"w_tool_call": 0.1}], dtype=object)})
    prompts = SimpleNamespace(
        meta_info={"global_steps": 4},
        non_tensor_batch={"extra_info": np.array([{"w_tool_call": 0.1}], dtype=object)},
        output=output,
    )
    assert OmniAgentLoopManager.generate_sequences(manager, prompts) is output
    assert order == ["dump", "discard"]
    extra = output.non_tensor_batch["extra_info"][0]
    assert extra["vllm_url"] == "http://cli"
    assert extra["good_enough_threshold"] == 0.55
    assert extra["w_tool_call"] == 0.1


def test_inbound_stamp_reaches_compute_score_kwargs(monkeypatch):
    """Pinned ``AgentLoopWorker._compute_score`` reads extra_info from inbound kwargs.

    Default RayPPOTrainer enables ``agent_reward_loop`` with no RM, so scoring
    runs during worker generate — not on the concatenated manager output.
    Streaming ``_postprocess`` does not copy ``input_non_tensor_batch``.
    """
    from omegaconf import OmegaConf

    captured: dict = {}

    def _parent_generate(self, prompts):
        del self
        # Same construction as pinned AgentLoopWorker.generate_sequences.
        kwargs = {k: v[0] for k, v in prompts.non_tensor_batch.items() if k != "__do_sample__"}
        captured["kwargs"] = kwargs
        captured["remote_extra"] = np.array([kwargs["extra_info"]])[0]
        # Simulate streaming postprocess: no copy of input extra_info.
        return SimpleNamespace(non_tensor_batch={"__num_turns__": np.array([1])}, meta_info={})

    monkeypatch.setattr(AgentLoopManager, "generate_sequences", _parent_generate)
    monkeypatch.setattr(omni_agent_loop, "dump_raw_rollouts", lambda **kwargs: None)
    monkeypatch.setattr(omni_agent_loop, "discard_invalid_rollouts", lambda output: output)
    monkeypatch.setattr(omni_agent_loop, "AgenticRewardMetrics", SimpleNamespace(aggregate=lambda batch: {}))

    manager = OmniAgentLoopManager.__new__(OmniAgentLoopManager)
    manager._monitor_tokenizer = object()
    manager.config = OmegaConf.create({"agentic_image_gen": {"vllm_url": "http://cli", "good_enough_threshold": 0.55}})
    prompts = SimpleNamespace(
        meta_info={"global_steps": 4},
        non_tensor_batch={"extra_info": np.array([{"w_tool_call": 0.1}], dtype=object)},
    )
    output = OmniAgentLoopManager.generate_sequences(manager, prompts)
    extra = captured["kwargs"]["extra_info"]
    assert extra["vllm_url"] == "http://cli"
    assert extra["good_enough_threshold"] == 0.55
    assert extra["w_tool_call"] == 0.1
    # Images root travels with the knobs so the reward VL fallback can fire.
    assert isinstance(extra["rollout_images_root"], str) and extra["rollout_images_root"]
    assert captured["remote_extra"]["vllm_url"] == "http://cli"
    assert captured["remote_extra"]["good_enough_threshold"] == 0.55
    assert captured["remote_extra"]["rollout_images_root"] == extra["rollout_images_root"]
    # Output stamp still fills knobs after streaming postprocess dropped extra_info.
    out_extra = output.non_tensor_batch["extra_info"][0]
    assert out_extra["vllm_url"] == "http://cli"
    assert out_extra["good_enough_threshold"] == 0.55
    assert out_extra["rollout_images_root"] == extra["rollout_images_root"]


def test_stamp_reward_context_does_not_override_row_values(monkeypatch):
    from omegaconf import OmegaConf

    from verl_omni.utils.agentic import artifacts

    monkeypatch.setattr(artifacts, "resolve_rollout_images_root", lambda: Path("/run/root/rollout_images"))
    output = SimpleNamespace(
        non_tensor_batch={
            "extra_info": np.array(
                [{"vllm_url": "http://row", "rollout_images_root": "/row/root", "w_done": 0.2}], dtype=object
            )
        }
    )
    omni_agent_loop._stamp_reward_context(
        output,
        OmegaConf.create({"agentic_image_gen": {"vllm_url": "http://cli", "good_enough_threshold": 0.55}}),
    )
    extra = output.non_tensor_batch["extra_info"][0]
    assert extra["vllm_url"] == "http://row"
    assert extra["good_enough_threshold"] == 0.55
    assert extra["w_done"] == 0.2
    # Driver fills the images root when the row has none; a row value wins.
    assert extra["rollout_images_root"] == "/row/root"

    fresh = SimpleNamespace(non_tensor_batch={"extra_info": np.array([{}], dtype=object)})
    omni_agent_loop._stamp_reward_context(
        fresh,
        OmegaConf.create({"agentic_image_gen": {"vllm_url": "http://cli", "good_enough_threshold": 0.55}}),
    )
    assert fresh.non_tensor_batch["extra_info"][0]["rollout_images_root"] == str(Path("/run/root/rollout_images"))


def test_qwen3_omni_continuous_token_builder_matches_chat_template():
    """The registered Qwen3-Omni builder must reproduce the ChatML template at turn boundaries.

    verl's agent-loop workers run this same verification in strict mode at init; an
    unregistered ``qwen3_omni_moe`` falls back to the generic VL builder, which drops
    the newline ChatML writes after every ``<|im_end|>`` and fails the check.
    """
    from verl.utils.tokenizer.continuous_token import QwenVLContinuousTokenBuilder
    from verl.utils.tokenizer.continuous_token_check import verify_continuous_token_builder
    from verl.utils.tokenizer.continuous_token_wiring import create_continuous_token_builder

    from tests.special_e2e.build_qwen3_omni_tiny_random import _build_tiny_chatml_tokenizer, _build_tiny_processor

    tokenizer = _build_tiny_chatml_tokenizer()
    builder = create_continuous_token_builder(
        tokenizer,
        hf_model_type="qwen3_omni_moe",
        processor=_build_tiny_processor(tokenizer),
    )
    assert isinstance(builder, QwenVLContinuousTokenBuilder)
    verify_continuous_token_builder(builder, mode="strict", hf_model_type="qwen3_omni_moe", generation_config=None)


def test_materialize_rollout_images_ignores_stub_no_image_txt(tmp_path):
    """A live failure stub must not be indexed as a generated rollout image."""
    from verl_omni.utils.agentic.image_gen_rollout_dump import materialize_rollout_images

    relpath = "step_000001/sample_0.00"
    target = tmp_path / "rollout_images" / relpath
    target.mkdir(parents=True)
    # Matches the tool's stub name/extension in ``image_gen._save_images``.
    (target / "STUB_NO_IMAGE_00_deadbeef.txt").write_text("No PNG produced.\n")

    images = materialize_rollout_images(
        decoded_response="",
        run_dir=tmp_path,
        relpath=relpath,
        user_prompt="draw a cafe poster",
    )
    assert images == []
    assert not (target / "meta.json").exists()


def test_turn_kind_stop_rewrite_and_continue():
    judge_no = "VL judge on the last generated image:\n  good_enough =NO\n  agentic_judge ok=1"
    judge_yes = judge_no.replace("good_enough =NO", "good_enough =YES")
    continue_cue = "Reflection: rewrite next. agentic_forced_reflection=1"
    stop_cue = "Reflection: Stop. agentic_stop_decision_required=1 agentic_forced_reflection=1"
    rewrite = '<tool_call>\n{"name": "generate_image", "arguments": {"prompt": "lion"}}\n</tool_call>'
    done = "Reflection: The image meets the original request. Done.<|im_end|>"
    assert turn_kind(done, judge_yes, stop_cue) == "agent_done_after_forced_reflection"
    assert (
        turn_kind(rewrite, judge_no, continue_cue) == "agent_rewrite_after_forced_reflection_then_call_generate_image"
    )
    assert turn_kind("", judge_yes, stop_cue) == "forced_reflection_stop_cue"
    assert turn_kind(done, judge_no, "") == "agent_reflection_done"


def test_extract_generate_image_prompts_hermes_and_qwen():
    hermes = '<tool_call>\n{"name": "generate_image", "arguments": {"prompt": "a cat"}}\n</tool_call>'
    qwen = "<tool_call>\n<function=generate_image>\n<parameter=prompt>\na dog\n</parameter>\n</function>\n</tool_call>"
    assert extract_generate_image_prompts(hermes) == ["a cat"]
    assert extract_generate_image_prompts(qwen) == ["a dog"]


def test_split_env_blob_and_rollout_turns():
    blob = (
        "<tool_response>\nagentic_tool ok=1 path=/tmp/x.png\n</tool_response>\n"
        "Reflection: rewrite next. agentic_forced_reflection=1"
    )
    prompt, response = split_env_blob(blob)
    assert "agentic_tool ok=1" in prompt
    assert response.startswith("Reflection:")

    class _Tok:
        pad_token_id = 0

        @staticmethod
        def decode(ids, skip_special_tokens=False):
            del skip_special_tokens
            return "".join(chr(64 + int(x)) for x in ids)

    turns = split_rollout_turns([1, 2, 3, 4], [1, 1, 0, 0], _Tok())
    assert [turn["decode"] for turn in turns] == ["AB", ""]
    assert turns[1]["turn_prompt"] == "CD"


def test_discard_invalid_rollouts_zeros_mask_but_restores_if_all_invalid():
    class _MaskRow:
        def __init__(self, vals):
            self.vals = list(vals)

        def zero_(self):
            self.vals = [0] * len(self.vals)

        def any(self):
            return any(self.vals)

        def copy_(self, other):
            self.vals = list(other.vals)

    class _Mask:
        def __init__(self, rows):
            self.rows = rows
            self.shape = (len(rows),)

        def __getitem__(self, i):
            return self.rows[i]

        def clone(self):
            return _Mask([_MaskRow(row.vals) for row in self.rows])

        def any(self):
            return any(row.any() for row in self.rows)

        def copy_(self, other):
            for dst, src in zip(self.rows, other.rows, strict=True):
                dst.copy_(src)

    mask = _Mask([_MaskRow([1, 1]), _MaskRow([1, 1])])
    discard_invalid_rollouts(
        SimpleNamespace(batch={"response_mask": mask}, non_tensor_batch={"rollout_valid": np.array([1, 0])})
    )
    assert mask.rows[0].vals == [1, 1]
    assert mask.rows[1].vals == [0, 0]

    all_invalid = _Mask([_MaskRow([1, 1]), _MaskRow([1, 0])])
    discard_invalid_rollouts(
        SimpleNamespace(batch={"response_mask": all_invalid}, non_tensor_batch={"rollout_valid": np.array([0, 0])})
    )
    assert all_invalid.rows[0].vals == [1, 1]
    assert all_invalid.rows[1].vals == [1, 0]


def test_val_viz_retries_failed_write_once_then_skips_completed_step(monkeypatch, tmp_path):
    from verl_omni.utils.agentic import image_gen_rollout_dump

    root = tmp_path / "run"
    root.touch()
    monkeypatch.setattr(image_gen_rollout_dump, "resolve_run_dir", lambda: root)
    output = SimpleNamespace(
        batch={"responses": np.array([[1]]), "response_mask": np.array([[1]])},
        non_tensor_batch={},
    )
    attempts = []

    def generate(batch):
        attempts.append(batch)
        return output

    manager = OmniAgentLoopManager.__new__(OmniAgentLoopManager)
    manager.config = {"agentic_image_gen": {}}
    manager._monitor_tokenizer = SimpleNamespace(decode=lambda *args, **kwargs: "done")
    manager._val_viz_provider = SimpleNamespace(build_batch=lambda *args, **kwargs: output)
    manager._val_viz_logged_steps = set()
    manager._run_val_viz_with_dedicated_manager = generate

    manager._maybe_run_val_viz(7, dedicated_manager=True)
    assert not manager._val_viz_logged_steps
    root.unlink()
    manager._maybe_run_val_viz(7, dedicated_manager=True)
    assert manager._val_viz_logged_steps == {7}
    assert list((root / "rollout_trajectories" / "step_000007").glob("*.json"))
    manager._maybe_run_val_viz(7, dedicated_manager=True)
    assert len(attempts) == 2


def test_val_viz_provider_reads_config_json_and_builds_1d_raw_prompt_array(tmp_path):
    """Val viz provider loads from config JSON and preserves 1D object array shape for raw_prompt."""
    import json

    from omegaconf import OmegaConf

    from verl_omni.utils.agentic.agentic_val_viz import resolve_agentic_val_viz_provider

    assert resolve_agentic_val_viz_provider(None) is None
    assert resolve_agentic_val_viz_provider(OmegaConf.create({"agentic_image_gen": {}})) is None

    cases_file = tmp_path / "holdout.json"
    cases_file.write_text(
        json.dumps(
            [
                {
                    "sample_index": 9001 + i,
                    "viz_id": f"case_{i}",
                    "task_type": "reflect" if i % 2 == 0 else "plan",
                    "user_request": f"Prompt {i}",
                }
                for i in range(4)
            ]
        ),
        encoding="utf-8",
    )
    provider = resolve_agentic_val_viz_provider(
        OmegaConf.create({"agentic_image_gen": {"val_viz_cases_path": str(cases_file)}})
    )
    assert provider is not None
    batch = provider.build_batch(step=3, eos_token_id=1, pad_token_id=0)
    raw_prompt = batch.non_tensor_batch["raw_prompt"]
    retry = provider.build_batch(step=3, eos_token_id=1, pad_token_id=0)
    attempts = {row["holdout_attempt"] for row in batch.non_tensor_batch["extra_info"]}
    assert len(attempts) == 1
    assert retry.non_tensor_batch["extra_info"][0]["holdout_attempt"] not in attempts
    assert raw_prompt.shape == (4,)
    assert all(isinstance(row, list) and len(row) == 2 for row in raw_prompt)


def test_build_trajectory_relpath_preserves_nonzero_rollout_n_on_validate():
    """Validation relpaths omit .00 for single rollouts but keep rollout_n when val_kwargs.n > 1."""
    from verl_omni.utils.agentic.artifacts import build_trajectory_relpath

    assert build_trajectory_relpath(step=5, sample_index=9001, rollout_n=0, validate=True) == "step_000005/sample_9001"
    assert (
        build_trajectory_relpath(step=5, sample_index=9001, rollout_n=1, validate=True) == "step_000005/sample_9001.01"
    )
    assert (
        build_trajectory_relpath(step=5, sample_index=9001, rollout_n=0, validate=False) == "step_000005/sample_9001.00"
    )


def test_tq_worker_select_traced_samples_and_non_tensor_unwrapping(monkeypatch):
    """TQ trace selection returns all indices when uncapped and unwraps NonTensorData."""
    from tensordict import NonTensorData
    from verl.utils.logger.rollout_trace import RolloutTraceConfig

    monkeypatch.setattr(RolloutTraceConfig, "get_backend", staticmethod(lambda: "mlflow"))
    monkeypatch.setattr(
        RolloutTraceConfig,
        "get_instance",
        staticmethod(lambda: SimpleNamespace(max_samples_per_step_per_worker=None)),
    )
    worker = object.__new__(omni_agent_loop.OmniAgentLoopWorkerTQImpl)
    selected = worker._agentic_select_traced_samples({"index": NonTensorData([10, 20, 10])})
    assert selected == frozenset({10, 20})

    td_like = {"validate": NonTensorData(False), "global_steps": NonTensorData(7)}
    assert omni_agent_loop._batch_is_validate(td_like) is False
    assert omni_agent_loop._batch_step(td_like) == 7
    assert omni_agent_loop._batch_is_validate({"validate": NonTensorData(True)}) is True


def test_tool_call_order_derives_from_extract_tool_calls():
    """tool_call_order reflects parsed calls in emission order, including repeats."""
    from verl_omni.utils.agentic.image_gen_rollout_parse import tool_call_order

    decode = (
        '<tool_call>{"name": "generate_image", "arguments": {"prompt": "first"}}</tool_call>\n'
        '<tool_call>{"name": "generate_image", "arguments": {"prompt": "second"}}</tool_call>\n'
        '<tool_call>{"name": "judge_image", "arguments": {"user_request": "same", "image_prompt": "last"}}</tool_call>'
    )
    assert tool_call_order(decode) == ["generate_image", "generate_image", "judge_image"]


def test_holdout_case_validation_and_unique_indices(tmp_path):
    import json

    import pytest

    from verl_omni.utils.agentic.agentic_val_viz import load_val_viz_cases

    path = tmp_path / "cases.json"
    case = dict(sample_index=7, task_type="plan", user_request="city", viz_id="a")
    for rows in (
        [case, dict(case, viz_id="b")],
        [dict(case, task_type="plna")],
        [dict(case, reference_subtasks="red")],
        [dict(case, expected_num_images=0)],
    ):
        path.write_text(json.dumps(rows))
        with pytest.raises(ValueError):
            load_val_viz_cases(path)


def test_live_rollout_identity_and_nested_tool_markup():
    import json

    from verl_omni.utils.agentic.image_gen_rollout_dump import _resolve_sample_relpath
    from verl_omni.utils.agentic.image_gen_rollout_parse import tool_call_order

    for suffix, expected in [("", 0), (".02", 2)]:
        path = f"sample_poster.03{suffix}"
        assert _resolve_sample_relpath(
            i=0, sample_index="poster.03", sample_key="poster.03", rollout_counts={}, live_relpaths=[path], step_i=1
        ) == (path, "poster.03", expected)
    for name, key, n in [("sample_7", "7", 0), ("sample_poster-a.03", "poster-a", 3)]:
        assert _resolve_sample_relpath(
            i=0, sample_index=7, sample_key="7", rollout_counts={"7": 2}, live_relpaths=[name], step_i=1
        ) == (name, key, n)
    value = json.dumps(
        {"name": "generate_image", "arguments": {"prompt": "<tool_call><function=judge_image></function></tool_call>"}}
    )
    assert tool_call_order(f"<tool_call>{value}</tool_call>") == ["generate_image"]


def test_atomic_metadata_keeps_private_permissions(tmp_path):
    from verl_omni.utils.agentic.locking import write_json_atomic

    path = tmp_path / "meta.json"
    path.touch(mode=0o600)
    write_json_atomic(path, {"prompt": "private"})
    assert path.stat().st_mode & 0o777 == 0o600


def test_tq_invalid_row_mask_precedes_publication(monkeypatch):
    seen = []

    async def publish(self, output, validate, **kwargs):
        seen.append([row.response_mask for row in output])
        output[1].reward_score = 0.25

    monkeypatch.setattr(omni_agent_loop._AgentLoopWorkerTQImpl, "_agent_loop_postprocess", publish)
    worker = omni_agent_loop.OmniAgentLoopWorkerTQImpl.__new__(omni_agent_loop.OmniAgentLoopWorkerTQImpl)
    dumped = []
    worker.tokenizer = None
    monkeypatch.setattr(omni_agent_loop, "dump_rollout_artifacts", lambda **kw: dumped.append(kw["outputs"]))
    for validate in [True, False]:
        rows = [SimpleNamespace(response_mask=[1, 0], extra_fields={"rollout_valid": v}) for v in (1, 0)]
        asyncio.run(worker._agent_loop_postprocess(rows, validate, _agentic_trajectory_relpath="sample_7.00"))
    assert len(dumped) == 1
    assert dumped[0][1].reward_score == 0.25
    assert [row.response_mask for row in dumped[0]] == [[1, 0], [1, 0]]
    assert seen == [[[1, 0], [1, 0]], [[1, 0], [0, 0]]]


def test_tq_mask_decision_spans_sessions():
    async def decisions(has_valid):
        batch = omni_agent_loop._RolloutBatch(2, step=1)
        first = asyncio.create_task(batch.report(False, {"rollout_valid": [0]}))
        second = await batch.report(has_valid, {"rollout_valid": [int(has_valid)]})
        return await first, second

    assert asyncio.run(decisions(False)) == (False, False)
    assert asyncio.run(decisions(True)) == (True, True)


def test_tq_all_invalid_keeps_sampled_masks(monkeypatch):
    seen = []

    async def publish(self, output, validate, **kwargs):
        seen.append(output.response_mask)

    monkeypatch.setattr(omni_agent_loop._AgentLoopWorkerTQImpl, "_agent_loop_postprocess", publish)
    worker = object.__new__(omni_agent_loop.OmniAgentLoopWorkerTQImpl)
    row = SimpleNamespace(response_mask=[1, 0], extra_fields={"rollout_valid": 0})
    asyncio.run(worker._agent_loop_postprocess(row, False))
    assert seen == [[1, 0]]
