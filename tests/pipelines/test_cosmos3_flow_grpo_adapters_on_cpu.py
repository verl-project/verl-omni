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
"""CPU contract tests for Cosmos3 FlowGRPO rollout and Diffusers training adapters."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
from omegaconf import OmegaConf
from PIL import Image
from tensordict import TensorDict

from verl_omni.agent_loop.diffusion_prompt import DiffusionPromptRequest
from verl_omni.pipelines.cosmos3_flow_grpo.capabilities import (
    COSMOS3_ARCHITECTURES,
    inspect_cosmos3_checkpoint,
)
from verl_omni.pipelines.cosmos3_flow_grpo.common import (
    COSMOS3_T2I_DEFAULT_GUIDANCE_INTERVAL,
    COSMOS3_TOKEN_ID_NATIVE_KEY,
    configure_cosmos3_scheduler,
    pad_token_ids_to_length,
)
from verl_omni.pipelines.cosmos3_flow_grpo.diffusers_training_adapter import (
    Cosmos3FlowGRPO,
    _module_compute_dtype,
)
from verl_omni.pipelines.cosmos3_flow_grpo.vllm_omni_rollout_adapter import (
    Cosmos3FlowGRPOPipeline,
    _select_sde_steps,
    install_cosmos3_rollout_preprocessor,
    prepare_cosmos3_prompt,
    wrap_cosmos3_preprocessor,
)
from verl_omni.pipelines.diffusion_rollout_output import wrap_rollout_postprocessor
from verl_omni.pipelines.model_base import DiffusionModelBase, VllmOmniPipelineBase
from verl_omni.pipelines.schedulers import FlowMatchSDEDiscreteScheduler


def _write_checkpoint_metadata(
    root: Path,
    *,
    pipeline_class: str = "Cosmos3OmniDiffusersPipeline",
    transformer_cfg: dict[str, Any] | None = None,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "model_index.json").write_text(json.dumps({"_class_name": pipeline_class}), encoding="utf-8")

    tf_dir = root / "transformer"
    tf_dir.mkdir(exist_ok=True)
    default_tf = {
        "num_hidden_layers": 36,
        "hidden_size": 4096,
        "hidden_act": "silu",
        "base_fps": 24,
        "action_gen": True,
        "sound_gen": True,
    }
    if transformer_cfg is not None:
        default_tf.update(transformer_cfg)
    (tf_dir / "config.json").write_text(json.dumps(default_tf), encoding="utf-8")

    sched_dir = root / "scheduler"
    sched_dir.mkdir(exist_ok=True)
    (sched_dir / "scheduler_config.json").write_text(
        json.dumps({"_class_name": "UniPCMultistepScheduler", "use_karras_sigmas": True, "sigma_max": 200.0}),
        encoding="utf-8",
    )

    tok_dir = root / "text_tokenizer"
    tok_dir.mkdir(exist_ok=True)
    (tok_dir / "tokenizer_config.json").write_text(json.dumps({}), encoding="utf-8")
    (tok_dir / "chat_template.jinja").write_text("{{ messages }}", encoding="utf-8")
    return root


class _FakeCosmos3Tokenizer:
    """Minimal deterministic tokenizer supporting Cosmos3 chat templates."""

    def __init__(self, *, chat_template: str | None = "jinja", name_or_path: str = "") -> None:
        self.chat_template = chat_template
        self.eos_token_id = 151645
        self.pad_token_id = 151643
        self.unk_token_id = 0
        self.name_or_path = name_or_path
        self._special = {"<|vision_start|>": 151652}

    def convert_tokens_to_ids(self, token: str) -> int:
        return self._special.get(token, self.unk_token_id)

    def get_vocab(self) -> dict[str, int]:
        return dict(self._special)

    def apply_chat_template(
        self,
        conversations: list[dict[str, str]],
        *,
        tokenize: bool = True,
        add_generation_prompt: bool = True,
    ) -> list[int]:
        del tokenize, add_generation_prompt
        tokens: list[int] = [10]
        for msg in conversations:
            tokens.append(11 if msg["role"] == "system" else 12)
            for word in msg["content"].split():
                tokens.append(100 + (sum(ord(ch) for ch in word) % 900))
        return tokens


class _FakeCosmos3Transformer(torch.nn.Module):
    """Unbatched B=1 Diffusers-style stub verifying per-sample isolation and inputs."""

    def __init__(self, *, base_fps: int = 24) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1, dtype=torch.float32))
        self.config = SimpleNamespace(
            latent_patch_size=2,
            enable_fps_modulation=True,
            unified_3d_mrope_reset_spatial_ids=True,
            unified_3d_mrope_temporal_modality_margin=15000,
            base_fps=base_fps,
            timestep_scale=0.001,
        )
        self.calls: list[dict[str, Any]] = []

    def forward(self, **kwargs: Any):
        self.calls.append(kwargs)
        vision_latent = kwargs["vision_tokens"][0]
        assert vision_latent.shape[0] == 1, "Diffusers Cosmos3OmniTransformer expects unbatched B=1 input."
        token_sum = float(kwargs["input_ids"].float().sum().item()) * 1e-4
        t_val = float(kwargs["vision_timesteps"][0].item()) * 1e-3
        # Produce deterministic velocity depending on latent, token IDs, and timestep;
        # zero out conditioned (non-noisy) frames matching Diffusers Cosmos3OmniTransformer.
        out = vision_latent * (0.25 + token_sum + t_val) * self.weight
        noisy_frames = set(kwargs["vision_noisy_frame_indexes"][0].tolist())
        masked = torch.zeros_like(out)
        for idx in noisy_frames:
            masked[:, :, idx : idx + 1] = out[:, :, idx : idx + 1]
        return ([masked], None, None)


def test_registry_registers_both_cosmos3_architectures():
    for arch in COSMOS3_ARCHITECTURES:
        assert DiffusionModelBase.get_class_by_name(arch, "flow_grpo") is Cosmos3FlowGRPO
        assert VllmOmniPipelineBase.get_class(arch, "flow_grpo") is Cosmos3FlowGRPOPipeline

    assert Cosmos3FlowGRPOPipeline.supports_request_batch is False
    specs = Cosmos3FlowGRPOPipeline.diffusion_io_spec.artifacts
    assert set(specs.keys()) == {"image_preview", "image_latent", "video_preview", "video_latent"}
    assert (specs["image_preview"].modality, specs["image_preview"].representation, specs["image_preview"].layout) == (
        "image",
        "decoded",
        "CHW",
    )
    assert (specs["video_preview"].modality, specs["video_preview"].representation, specs["video_preview"].layout) == (
        "video",
        "decoded",
        "TCHW",
    )
    assert specs["image_latent"].layout == "CTHW"
    assert specs["video_latent"].layout == "CTHW"


def test_prepare_processor_files_resolves_text_tokenizer(tmp_path: Path):
    ckpt = _write_checkpoint_metadata(tmp_path / "good")
    assert Cosmos3FlowGRPO.prepare_processor_files(str(ckpt)) == str(ckpt / "text_tokenizer")


def _make_prompt_request(
    tokenizer: Any,
    *,
    sampling_params: dict[str, Any],
    raw_prompt: list[dict[str, Any]],
    raw_negative_prompt: list[dict[str, Any]] | None = None,
    prompt_token_ids: list[int] | None = None,
    prompt_length: int = 32,
) -> DiffusionPromptRequest:
    return DiffusionPromptRequest(
        sampling_params=sampling_params,
        raw_prompt=raw_prompt,
        raw_negative_prompt=raw_negative_prompt,
        prompt_token_ids=prompt_token_ids,
        tokenizer=tokenizer,
        processor=None,
        dataset_cls=None,
        data_config=None,
        rollout_config=SimpleNamespace(prompt_length=prompt_length),
        loop=asyncio.get_running_loop(),
        ensure_multimodal_supported=lambda _: None,
        extract_multimodal=lambda _: None,
    )


def test_prepare_cosmos3_prompt_snaps_before_formatting_and_enforces_prompt_length(tmp_path: Path):
    ckpt = _write_checkpoint_metadata(
        tmp_path / "tiny_qwen3", transformer_cfg={"num_hidden_layers": 2, "hidden_size": 64}
    )
    tokenizer = _FakeCosmos3Tokenizer(name_or_path=str(ckpt / "text_tokenizer"))
    ref_img = Image.new("RGB", (64, 64), color=(255, 0, 0))
    i2v_prompt = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": ref_img},
                {"type": "text", "text": "A rolling ball"},
            ],
        }
    ]
    neg_prompt = [{"role": "user", "content": "blurry"}]

    async def _prepare(sampling_params: dict[str, Any], raw_negative_prompt=neg_prompt):
        return await prepare_cosmos3_prompt(
            _make_prompt_request(
                tokenizer,
                sampling_params=sampling_params,
                raw_prompt=i2v_prompt,
                raw_negative_prompt=raw_negative_prompt,
                prompt_length=32,
            )
        )

    prepared = asyncio.run(
        _prepare(
            {
                "task": "i2v",
                "height": 50,
                "width": 70,
                "num_frames": 6,
                "frame_rate": 24.0,
                "max_sequence_length": 32,
                "use_duration_template": True,
                "use_resolution_template": True,
            }
        )
    )
    assert prepared.sampling_params["height"] == 64
    assert prepared.sampling_params["width"] == 96
    assert prepared.sampling_params["num_frames"] == 9
    assert prepared.sampling_params[COSMOS3_TOKEN_ID_NATIVE_KEY] is True
    assert prepared.images is not None and len(prepared.images) == 1
    assert prepared.images[0].size == ref_img.size
    assert prepared.prompt_ids[-2:] == [tokenizer.eos_token_id, 151652]
    assert prepared.negative_prompt_ids is not None
    assert prepared.negative_prompt_ids[-2:] == [tokenizer.eos_token_id, 151652]

    prepared_defaults = asyncio.run(
        _prepare({"task": "i2v", "height": 50, "width": 70, "num_frames": 6, "frame_rate": 24.0})
    )
    assert prepared_defaults.prompt_ids == prepared.prompt_ids
    assert prepared_defaults.negative_prompt_ids == prepared.negative_prompt_ids

    async def _prepare_pretokenized():
        return await prepare_cosmos3_prompt(
            _make_prompt_request(
                tokenizer,
                sampling_params={"task": "i2v", "height": 50, "width": 70, "num_frames": 6, "frame_rate": 24.0},
                raw_prompt=i2v_prompt,
                raw_negative_prompt=neg_prompt,
                prompt_token_ids=[10, 12, 101, tokenizer.eos_token_id, 151652],
                prompt_length=32,
            )
        )

    prepared_pretokenized = asyncio.run(_prepare_pretokenized())
    assert prepared_pretokenized.sampling_params["height"] == 64
    assert prepared_pretokenized.sampling_params["width"] == 96
    assert prepared_pretokenized.sampling_params["num_frames"] == 9
    assert prepared_pretokenized.sampling_params["native_prompt_tokens"] is True
    assert prepared_pretokenized.sampling_params[COSMOS3_TOKEN_ID_NATIVE_KEY] is True

    with pytest.raises(ValueError, match="exceeds rollout.prompt_length"):
        asyncio.run(
            _prepare(
                {"task": "i2v", "height": 64, "width": 64, "num_frames": 9, "max_sequence_length": 64},
                raw_negative_prompt=None,
            )
        )


def test_sparse_sde_selection_and_i2v_frame0_exclusion_matches_manual_logprob():
    sparse = _select_sde_steps(8, sde_window_size=3, sde_window_range=[0, 7], sde_contiguous=False, seed=123)
    assert len(sparse) == 3
    assert sparse == sorted(set(sparse))

    full_sde = _select_sde_steps(
        8, sde_window_size=8, sde_window_range=None, sde_contiguous=True, seed=123, sde_type="sde"
    )
    assert full_sde == list(range(8))

    default_cps = _select_sde_steps(
        8, sde_window_size=3, sde_window_range=None, sde_contiguous=False, seed=123, sde_type="cps"
    )
    assert all(step < 7 for step in default_cps)
    with pytest.raises(ValueError, match="final CPS denoising step"):
        _select_sde_steps(8, sde_window_size=3, sde_window_range=[0, 8], sde_contiguous=False, seed=123, sde_type="cps")
    with pytest.raises(ValueError, match="final CPS denoising step"):
        _select_sde_steps(1, sde_window_size=1, sde_window_range=[0, 1], sde_contiguous=True, seed=123, sde_type="cps")

    # Build a minimal rollout pipeline instance without running heavy __init__.
    pipe = object.__new__(Cosmos3FlowGRPOPipeline)
    pipe.sde_scheduler = FlowMatchSDEDiscreteScheduler()
    _, timesteps = configure_cosmos3_scheduler(pipe.sde_scheduler, 6, 10.0, device="cpu")
    pipe.transformer = SimpleNamespace(
        cached_kv=None,
        cached_freqs_gen=None,
        reset_cache=lambda: None,
        reset_pp_step=lambda: None,
    )
    pipe._predict_noise_via_pp_driver = lambda **kw: kw["hidden_states"].float() * 0.2

    torch.manual_seed(0)
    ref_frame = torch.randn(1, 4, 1, 2, 2, dtype=torch.float32) * 3.0
    gen_noise = torch.randn(1, 4, 2, 2, 2, dtype=torch.float32)
    init_full = torch.cat([ref_frame, gen_noise], dim=2)
    cond_ids = torch.tensor([[10, 12, 101, 151645, 151652]], dtype=torch.long)
    cond_mask = torch.ones_like(cond_ids)

    selected = {1, 4}
    final_full = pipe.diffuse(
        latents=init_full.clone(),
        timesteps=timesteps,
        cond_ids=cond_ids,
        cond_mask=cond_mask,
        uncond_ids=cond_ids,
        uncond_mask=cond_mask,
        guidance_scale=1.0,
        shared_kwargs={},
        image_latent=ref_frame.clone(),
        guidance_interval=None,
        scheduler=pipe.sde_scheduler,
        generator=torch.Generator(device="cpu").manual_seed(11),
        noise_level=0.8,
        sde_type="cps",
        selected_steps=selected,
        record_logprobs=True,
    )
    # Frame 0 must remain bit-exact clean reference.
    assert torch.equal(final_full[:, :, 0:1], ref_frame)

    traj = pipe._flow_grpo_trajectory
    assert traj is not None
    assert traj["trajectory_latents"].shape == (1, 2, 4, 2, 2, 2)
    assert traj["all_next_latents"].shape == (1, 2, 4, 2, 2, 2)
    assert traj["trajectory_timesteps"].shape == (1, 2)
    assert torch.allclose(traj["trajectory_timesteps"][0], torch.stack([timesteps[1], timesteps[4]]))

    # Verify generated-only log-prob matches manual reduction on frames 1..T-1 (NOT diluted by frame 0).
    for idx in range(2):
        x_t = traj["trajectory_latents"][:, idx]
        x_next = traj["all_next_latents"][:, idx]
        t_cur = traj["trajectory_timesteps"][:, idx]
        _, expected_lp, _, _ = pipe.sde_scheduler.sample_previous_step(
            sample=x_t.float(),
            model_output=(x_t * 0.2).float(),
            timestep=t_cur,
            noise_level=0.8,
            prev_sample=x_next.float(),
            sde_type="cps",
            return_logprobs=True,
        )
        assert torch.allclose(traj["trajectory_log_probs"][:, idx], expected_lp, atol=1e-6)

    # Verify T2I retains frame 0 in stepping and log-prob reduction.
    t2i_init = torch.randn(1, 4, 1, 2, 2, dtype=torch.float32)
    t2i_final = pipe.diffuse(
        latents=t2i_init.clone(),
        timesteps=timesteps,
        cond_ids=cond_ids,
        cond_mask=cond_mask,
        uncond_ids=cond_ids,
        uncond_mask=cond_mask,
        guidance_scale=1.0,
        shared_kwargs={},
        image_latent=None,
        guidance_interval=COSMOS3_T2I_DEFAULT_GUIDANCE_INTERVAL,
        scheduler=pipe.sde_scheduler,
        generator=torch.Generator(device="cpu").manual_seed(17),
        noise_level=0.8,
        sde_type="sde",
        selected_steps={0, 2},
        record_logprobs=True,
    )
    assert not torch.equal(t2i_final, t2i_init)
    assert pipe._flow_grpo_trajectory is not None
    assert pipe._flow_grpo_trajectory["trajectory_latents"].shape == (1, 2, 4, 1, 2, 2)
    assert pipe._flow_grpo_trajectory["condition_image_latents"] is None


def test_preprocessor_and_postprocessor_wrapping():
    seen: dict[str, Any] = {}

    def _fake_upstream_pre(req):
        seen["image"] = (req.prompt.get("multi_modal_data") or {}).get("image")
        seen["guardrails"] = req.sampling_params.extra_args.get("guardrails")
        seen["hw"] = (req.sampling_params.height, req.sampling_params.width)
        return req

    wrapped_pre = wrap_cosmos3_preprocessor(_fake_upstream_pre)
    img = Image.new("RGB", (32, 32), color=(0, 255, 0))
    req = SimpleNamespace(
        prompt={"prompt_ids": [1, 2, 3], "multi_modal_data": {"image": [img]}},
        sampling_params=SimpleNamespace(height=50, width=70, num_frames=6, extra_args={"task": "i2v"}),
    )
    wrapped_pre(req)
    assert seen["image"] is img
    assert seen["guardrails"] is False
    assert seen["hw"] == (64, 96)
    assert "guardrails" not in req.sampling_params.extra_args

    # Explicit caller guardrails policy is preserved on pretokenized requests.
    explicit_req = SimpleNamespace(
        prompt={"prompt_ids": [1, 2, 3]},
        sampling_params=SimpleNamespace(height=64, width=64, num_frames=1, extra_args={"guardrails": True}),
    )
    wrapped_pre(explicit_req)
    assert seen["guardrails"] is True
    assert explicit_req.sampling_params.extra_args["guardrails"] is True

    # Preprocessor factory wraps only Cosmos3FlowGRPOPipeline, leaving native callers untouched.
    def _native_preprocessor(request):
        return request

    fake_module = SimpleNamespace(get_cosmos3_pre_process_func=lambda od_config: _native_preprocessor)
    install_cosmos3_rollout_preprocessor(fake_module)
    native_cfg = SimpleNamespace(custom_pipeline_args={"pipeline_class": "Cosmos3OmniDiffusersPipeline"})
    flow_cfg = SimpleNamespace(custom_pipeline_args={"pipeline_class": "Cosmos3FlowGRPOPipeline"}, model_config={})
    assert fake_module.get_cosmos3_pre_process_func(native_cfg) is _native_preprocessor
    assert fake_module.get_cosmos3_pre_process_func(flow_cfg) is not _native_preprocessor
    assert flow_cfg.model_config["guardrails"] is False

    bad_req = SimpleNamespace(
        prompt={"prompt_ids": [1, 2], "multi_modal_data": {"image": [img, img]}},
        sampling_params=SimpleNamespace(height=64, width=64, num_frames=9, extra_args={"task": "i2v"}),
    )
    with pytest.raises(ValueError, match="at most 1 reference image"):
        wrapped_pre(bad_req)

    # Postprocessor wrapper passes named media_artifacts envelopes (with runtime fps) untouched.
    def _rejecting_upstream_post(data, **kwargs):
        del data, kwargs
        raise AssertionError("Upstream postprocessor must not run on named media_artifacts envelopes.")

    wrapped_post = wrap_rollout_postprocessor(_rejecting_upstream_post)
    envelope = {
        "payload": {"video": {"video_preview": torch.zeros(5, 3, 64, 64, dtype=torch.uint8)}},
        "metadata": {
            "media_artifacts": {
                "primary": "video_preview",
                "preview": "video_preview",
                "audio": None,
                "specs": {
                    "video_preview": {"modality": "video", "representation": "decoded", "layout": "TCHW", "fps": 24.0}
                },
            }
        },
    }
    assert wrapped_post(envelope) is envelope


def test_load_weights_startup_vs_incremental_bucket(monkeypatch):
    class _StubTransformer(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gen_layers = torch.nn.ModuleList(
                [
                    torch.nn.ModuleDict(
                        {"cross_attention": torch.nn.ModuleDict({"to_q": torch.nn.Linear(4, 4, bias=False)})}
                    )
                ]
            )
            self.post_load_calls = 0
            self.validate_calls = 0
            self.reset_cache_calls = 0

        def post_load_weights(self) -> None:
            self.post_load_calls += 1

        def validate_loaded_weights(self, loaded: set[str]) -> None:
            del loaded
            self.validate_calls += 1

        def reset_cache(self) -> None:
            self.reset_cache_calls += 1

    pipe = object.__new__(Cosmos3FlowGRPOPipeline)
    torch.nn.Module.__init__(pipe)
    pipe.transformer = _StubTransformer()
    pipe._initial_weights_loaded = False

    startup_called = {"count": 0}

    def _fake_super_load(self, weights):
        startup_called["count"] += 1
        loaded = {name for name, _ in weights}
        self.transformer.post_load_weights()
        self.transformer.validate_loaded_weights(loaded)
        return loaded

    monkeypatch.setattr(Cosmos3FlowGRPOPipeline.__bases__[0], "load_weights", _fake_super_load)

    first = pipe.load_weights([("transformer.layers.0.self_attn.add_q_proj.weight", torch.ones(4, 4))])
    assert startup_called["count"] == 1
    assert pipe._initial_weights_loaded is True
    assert pipe.transformer.validate_calls == 1
    assert first

    # Second call is an incremental sync bucket: must remap without calling validate_loaded_weights.
    new_weight = torch.full((4, 4), 2.5)
    loaded_bucket = pipe.load_weights([("transformer.layers.0.self_attn.add_q_proj.weight", new_weight)])
    assert startup_called["count"] == 1
    assert pipe.transformer.validate_calls == 1
    assert pipe.transformer.post_load_calls == 2
    assert pipe.transformer.reset_cache_calls == 1
    assert "transformer.gen_layers.0.cross_attention.to_q.weight" in loaded_bucket
    assert torch.allclose(pipe.transformer.gen_layers[0]["cross_attention"]["to_q"].weight, new_weight)


@pytest.mark.parametrize(
    "bad_prefixes",
    [
        ["transformer_blocks."],
        "layers.",
        "transformer_blocks.",
        None,
        123,
    ],
)
def test_validate_lora_config_enforces_allowlist_and_fsdp_prefix(bad_prefixes):
    good_cfg = SimpleNamespace(
        lora_rank=8,
        target_modules=[
            "add_q_proj",
            "add_k_proj",
            "add_v_proj",
            "to_add_out",
            "mlp_moe_gen.gate_proj",
            "mlp_moe_gen.up_proj",
            "mlp_moe_gen.down_proj",
        ],
        fsdp_layer_prefixes=["layers."],
    )
    Cosmos3FlowGRPO.validate_lora_config(good_cfg)

    bad_prefix_cfg = SimpleNamespace(
        lora_rank=8,
        target_modules=["add_q_proj"],
        fsdp_layer_prefixes=bad_prefixes,
    )
    with pytest.raises(ValueError, match="fsdp_layer_prefixes"):
        Cosmos3FlowGRPO.validate_lora_config(bad_prefix_cfg)

    for str_target in ("add_q_proj", "mlp_moe_gen.gate_proj", "all-linear"):
        bad_str_cfg = SimpleNamespace(
            lora_rank=8,
            target_modules=str_target,
            fsdp_layer_prefixes=["layers."],
        )
        with pytest.raises(ValueError):
            Cosmos3FlowGRPO.validate_lora_config(bad_str_cfg)


def test_validate_engine_config_rejects_sp_gt_1():
    Cosmos3FlowGRPO.validate_engine_config(SimpleNamespace(ulysses_sequence_parallel_size=1))
    with pytest.raises(NotImplementedError, match="ulysses_sequence_parallel_size=1"):
        Cosmos3FlowGRPO.validate_engine_config(SimpleNamespace(ulysses_sequence_parallel_size=2))


def test_actor_replay_unbatched_b1_loop_and_i2v_parity():
    module = _FakeCosmos3Transformer(base_fps=16)
    scheduler = FlowMatchSDEDiscreteScheduler()
    _, timesteps = configure_cosmos3_scheduler(scheduler, 6, 10.0, device="cpu")

    model_config = SimpleNamespace(
        pipeline=SimpleNamespace(
            task="i2v",
            num_frames=9,
            frame_rate=24.0,
            num_inference_steps=6,
            guidance_scale=4.0,
            video_flow_shift=10.0,
        ),
        algo=SimpleNamespace(noise_level=0.8, sde_type="cps"),
    )

    torch.manual_seed(42)
    batch_size = 2
    x_gen = torch.randn(batch_size, 2, 4, 2, 2, 2, dtype=torch.float32)  # [B, steps=2, C, T_gen=2, H, W]
    x_next = torch.randn_like(x_gen)
    ref = torch.randn(batch_size, 4, 1, 2, 2, dtype=torch.float32)
    step_ts = torch.stack([timesteps[1], timesteps[3]]).unsqueeze(0).expand(batch_size, -1)

    c0, cm0 = pad_token_ids_to_length([10, 12, 111, 112, 151645, 151652], 12)
    c1, cm1 = pad_token_ids_to_length([10, 12, 222, 151645, 151652], 12)
    u0, um0 = pad_token_ids_to_length([10, 12, 151645, 151652], 12)
    u1, um1 = pad_token_ids_to_length([10, 12, 333, 151645, 151652], 12)

    micro_batch = TensorDict(
        {
            "all_latents": x_gen,
            "all_next_latents": x_next,
            "all_timesteps": step_ts,
            "condition_image_latents": ref,
            "cond_input_ids": torch.cat([c0, c1], dim=0),
            "cond_attention_mask": torch.cat([cm0, cm1], dim=0),
            "uncond_input_ids": torch.cat([u0, u1], dim=0),
            "uncond_attention_mask": torch.cat([um0, um1], dim=0),
        },
        batch_size=[batch_size],
    )

    m_in, neg_in = Cosmos3FlowGRPO.prepare_model_inputs(
        module, model_config, x_gen, step_ts, None, None, None, None, micro_batch, step=1
    )
    cond = Cosmos3FlowGRPO.prepare_condition(micro_batch, x_gen, step=1)
    m_in, neg_in = Cosmos3FlowGRPO.inject_condition(m_in, neg_in, cond)

    log_prob, prev_mean, std_dev_t, sqrt_dt = Cosmos3FlowGRPO.forward_and_sample_previous_step(
        module, scheduler, model_config, m_in, neg_in, micro_batch, step=1
    )
    # 2 samples * 2 CFG branches = 4 strictly unbatched B=1 calls.
    assert len(module.calls) == 4
    assert module.calls[0]["und_len"] == 6
    assert module.calls[2]["und_len"] == 5
    assert log_prob.shape == (batch_size,)
    assert prev_mean.shape == (batch_size, 4, 2, 2, 2)
    assert torch.isfinite(log_prob).all()
    assert torch.isfinite(sqrt_dt).all()

    # Check zero cross-sample leakage: running sample 1 alone yields bit-exact log_prob[1].
    solo_batch = micro_batch[1:2]
    m_solo, neg_solo = Cosmos3FlowGRPO.prepare_model_inputs(
        module,
        model_config,
        solo_batch["all_latents"],
        solo_batch["all_timesteps"],
        None,
        None,
        None,
        None,
        solo_batch,
        step=1,
    )
    m_solo, neg_solo = Cosmos3FlowGRPO.inject_condition(
        m_solo, neg_solo, Cosmos3FlowGRPO.prepare_condition(solo_batch, solo_batch["all_latents"], step=1)
    )
    solo_lp, solo_mean, _, _ = Cosmos3FlowGRPO.forward_and_sample_previous_step(
        module, scheduler, model_config, m_solo, neg_solo, solo_batch, step=1
    )
    assert torch.allclose(solo_lp[0], log_prob[1], atol=1e-6)
    assert torch.allclose(solo_mean[0], prev_mean[1], atol=1e-6)


def test_t2i_explicit_null_guidance_interval_agrees_between_rollout_and_actor(tmp_path: Path):
    ckpt = _write_checkpoint_metadata(tmp_path / "t2i_ckpt")
    caps = inspect_cosmos3_checkpoint(ckpt)
    tok = _FakeCosmos3Tokenizer(name_or_path=str(ckpt / "text_tokenizer"))

    pipe = object.__new__(Cosmos3FlowGRPOPipeline)
    pipe.device = torch.device("cpu")
    pipe.tokenizer = tok
    pipe._cosmos3_capabilities = caps
    pipe.sde_scheduler = FlowMatchSDEDiscreteScheduler()
    pipe._prepare_latents = lambda h, w, f, gen: torch.zeros(1, 4, 1, 2, 2, dtype=torch.float32)

    seen_intervals: list[tuple[float, float] | None] = []

    def _capture_diffuse(**kwargs):
        seen_intervals.append(kwargs["guidance_interval"])
        return kwargs["latents"]

    pipe.diffuse = _capture_diffuse

    for extra in (
        {"task": "t2i", "guidance_scale": 5.0, "video_flow_shift": 3.0, "output_type": "latent"},
        {
            "task": "t2i",
            "guidance_scale": 5.0,
            "video_flow_shift": 3.0,
            "guidance_interval": None,
            "output_type": "latent",
        },
    ):
        req = SimpleNamespace(
            prompts=[{"prompt": "A red cube", "negative_prompt": "blurry"}],
            request_id="req-1",
            sampling_params=SimpleNamespace(
                height=64,
                width=64,
                num_frames=1,
                num_inference_steps=4,
                generator=torch.Generator(device="cpu").manual_seed(3),
                seed=3,
                output_type="latent",
                extra_args=extra,
            ),
        )
        pipe.forward(req)

    assert seen_intervals == [COSMOS3_T2I_DEFAULT_GUIDANCE_INTERVAL, None]

    c0, cm0 = pad_token_ids_to_length([10, 12, 111, 151645, 151652], 8)
    u0, um0 = pad_token_ids_to_length([10, 12, 151645, 151652], 8)
    x_gen = torch.zeros(1, 2, 4, 1, 2, 2, dtype=torch.float32)
    step_ts = torch.tensor([[800.0, 200.0]], dtype=torch.float32)
    micro_batch = TensorDict(
        {
            "all_latents": x_gen,
            "all_next_latents": x_gen.clone(),
            "all_timesteps": step_ts,
            "cond_input_ids": c0,
            "cond_attention_mask": cm0,
            "uncond_input_ids": u0,
            "uncond_attention_mask": um0,
        },
        batch_size=[1],
    )

    unset_cfg = SimpleNamespace(pipeline=SimpleNamespace(task="t2i", num_frames=1, guidance_scale=5.0))
    m_unset, _ = Cosmos3FlowGRPO.prepare_model_inputs(
        None, unset_cfg, x_gen, step_ts, None, None, None, None, micro_batch, step=0
    )
    assert m_unset["guidance_interval"] == COSMOS3_T2I_DEFAULT_GUIDANCE_INTERVAL

    for explicit_null_pipeline in (
        SimpleNamespace(task="t2i", num_frames=1, guidance_scale=5.0, guidance_interval=None),
        {"task": "t2i", "num_frames": 1, "guidance_scale": 5.0, "guidance_interval": None},
        OmegaConf.create({"task": "t2i", "num_frames": 1, "guidance_scale": 5.0, "guidance_interval": None}),
    ):
        actor_cfg = SimpleNamespace(pipeline=explicit_null_pipeline)
        m_null, neg_null = Cosmos3FlowGRPO.prepare_model_inputs(
            None, actor_cfg, x_gen, step_ts, None, None, None, None, micro_batch, step=0
        )
        assert m_null["guidance_interval"] is None
        assert neg_null is not None and neg_null["guidance_interval"] is None


def test_direct_prompt_token_resolution_matches_prepare_cosmos3_prompt_defaults(tmp_path: Path):
    ckpt = _write_checkpoint_metadata(tmp_path / "defaults_ckpt")
    caps = inspect_cosmos3_checkpoint(ckpt)
    tokenizer = _FakeCosmos3Tokenizer(name_or_path=str(ckpt / "text_tokenizer"))
    ref_img = Image.new("RGB", (64, 64), color=(10, 20, 30))

    pipe = object.__new__(Cosmos3FlowGRPOPipeline)
    pipe.tokenizer = tokenizer
    pipe._cosmos3_capabilities = caps

    async def _prep(task: str, raw_prompt: list[dict[str, Any]], num_frames: int):
        return await prepare_cosmos3_prompt(
            _make_prompt_request(
                tokenizer,
                sampling_params={
                    "task": task,
                    "height": 64,
                    "width": 64,
                    "num_frames": num_frames,
                    "frame_rate": 24.0,
                    "max_sequence_length": 64,
                },
                raw_prompt=raw_prompt,
                raw_negative_prompt=[{"role": "user", "content": "blurry"}],
                prompt_length=64,
            )
        )

    prepared_t2i = asyncio.run(_prep("t2i", [{"role": "user", "content": "A sunlit teapot"}], 1))
    assert prepared_t2i.sampling_params["use_system_prompt"] is caps.default_use_system_prompt
    assert prepared_t2i.sampling_params["use_duration_template"] is False
    assert prepared_t2i.sampling_params["use_resolution_template"] is caps.default_use_resolution_template

    direct_t2i_cond, direct_t2i_uncond = pipe._resolve_prompt_token_lists(
        {"prompt": "A sunlit teapot", "negative_prompt": "blurry"},
        task="t2i",
        height=64,
        width=64,
        num_frames=1,
        frame_rate=24.0,
        max_sequence_length=64,
        sampling_params=SimpleNamespace(extra_args={}),
    )
    assert direct_t2i_cond == prepared_t2i.prompt_ids
    assert direct_t2i_uncond == prepared_t2i.negative_prompt_ids

    prepared_i2v = asyncio.run(
        _prep(
            "i2v",
            [{"role": "user", "content": [{"type": "image", "image": ref_img}, {"type": "text", "text": "A wave"}]}],
            9,
        )
    )
    assert prepared_i2v.sampling_params["use_system_prompt"] is caps.default_use_system_prompt
    assert prepared_i2v.sampling_params["use_duration_template"] is True
    assert prepared_i2v.sampling_params["use_resolution_template"] is caps.default_use_resolution_template

    direct_i2v_cond, direct_i2v_uncond = pipe._resolve_prompt_token_lists(
        {"prompt": "A wave", "negative_prompt": "blurry"},
        task="i2v",
        height=64,
        width=64,
        num_frames=9,
        frame_rate=24.0,
        max_sequence_length=64,
        sampling_params=SimpleNamespace(extra_args={}),
    )
    assert direct_i2v_cond == prepared_i2v.prompt_ids
    assert direct_i2v_uncond == prepared_i2v.negative_prompt_ids


def test_module_compute_dtype_unwraps_nested_peft_model():
    class _InnerTransformer(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.time_embedder = torch.nn.Linear(4, 4).to(torch.float32)
            self.proj_in = torch.nn.Linear(4, 4).to(torch.bfloat16)

    class _PeftOuter(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lora_a = torch.nn.Parameter(torch.ones(4, 4, dtype=torch.float32))
            self.base_model = SimpleNamespace(model=_InnerTransformer())

    assert _module_compute_dtype(_PeftOuter(), torch.float32) == torch.bfloat16


def test_forward_rejects_reference_audio_payload(tmp_path: Path):
    ckpt = _write_checkpoint_metadata(tmp_path / "audio_ckpt")
    pipe = object.__new__(Cosmos3FlowGRPOPipeline)
    pipe._cosmos3_capabilities = inspect_cosmos3_checkpoint(ckpt)
    audio_request = SimpleNamespace(
        prompts=[
            {
                "prompt": "A bird singing",
                "additional_information": {"preprocessed_audio": torch.zeros(1, 16)},
            }
        ],
        sampling_params=SimpleNamespace(num_frames=1, extra_args={"task": "t2i"}),
    )
    with pytest.raises(ValueError, match="reference video or audio"):
        pipe.forward(audio_request)

    raw_audio_request = SimpleNamespace(
        prompts=[
            {
                "prompt": "A bird singing",
                "multi_modal_data": {"audio": [b"pcm"]},
            }
        ],
        sampling_params=SimpleNamespace(num_frames=1, extra_args={"task": "t2i"}),
    )
    with pytest.raises(ValueError, match="reference video or audio"):
        pipe.forward(raw_audio_request)

    wrapped = wrap_cosmos3_preprocessor(lambda req: req)
    direct_audio_req = SimpleNamespace(
        prompt={"prompt": "A bird singing", "multi_modal_data": {"audio": [b"pcm"]}},
        sampling_params=SimpleNamespace(height=64, width=64, num_frames=1, extra_args={"task": "t2i"}),
    )
    with pytest.raises(ValueError, match="reference video or audio"):
        wrapped(direct_audio_req)


def test_predict_single_sample_requires_i2v_reference_latent():
    with pytest.raises(ValueError, match="condition_image_latents"):
        Cosmos3FlowGRPO._predict_single_sample(
            _FakeCosmos3Transformer(),
            SimpleNamespace(),
            sample_x_gen=torch.zeros(1, 4, 2, 2, 2),
            sample_reference=None,
            timestep=torch.tensor(500.0),
            cond_ids=torch.tensor([1, 2], dtype=torch.long),
            uncond_ids=None,
            is_i2v=True,
            fps=24.0,
            guidance_scale=1.0,
            guidance_interval=None,
            model_dtype=torch.float32,
        )


def test_cosmos3_flow_grpo_accepts_baseconfig_diffusion_pipeline_config():
    from verl_omni.workers.config.diffusion import DiffusionPipelineConfig

    c0, cm0 = pad_token_ids_to_length([10, 12, 111, 151645, 151652], 8)
    u0, um0 = pad_token_ids_to_length([10, 12, 151645, 151652], 8)
    x_gen = torch.zeros(1, 2, 4, 1, 2, 2, dtype=torch.float32)
    step_ts = torch.tensor([[800.0, 200.0]], dtype=torch.float32)
    micro_batch = TensorDict(
        {
            "all_latents": x_gen,
            "all_next_latents": x_gen.clone(),
            "all_timesteps": step_ts,
            "cond_input_ids": c0,
            "cond_attention_mask": cm0,
            "uncond_input_ids": u0,
            "uncond_attention_mask": um0,
        },
        batch_size=[1],
    )

    t2i_cfg = DiffusionPipelineConfig(
        task="t2i",
        height=64,
        width=64,
        num_frames=1,
        frame_rate=24.0,
        num_inference_steps=4,
        guidance_scale=5.0,
        video_flow_shift=3.0,
    )
    m_t2i, neg_t2i = Cosmos3FlowGRPO.prepare_model_inputs(
        None,
        SimpleNamespace(pipeline=t2i_cfg),
        x_gen,
        step_ts,
        None,
        None,
        None,
        None,
        micro_batch,
        step=0,
    )
    assert m_t2i["guidance_interval"] == COSMOS3_T2I_DEFAULT_GUIDANCE_INTERVAL
    assert neg_t2i is not None and neg_t2i["guidance_interval"] == COSMOS3_T2I_DEFAULT_GUIDANCE_INTERVAL

    i2v_cfg = DiffusionPipelineConfig(
        task="i2v",
        height=64,
        width=64,
        num_frames=9,
        frame_rate=24.0,
        num_inference_steps=4,
        guidance_scale=6.0,
        video_flow_shift=10.0,
    )
    m_i2v, neg_i2v = Cosmos3FlowGRPO.prepare_model_inputs(
        None,
        SimpleNamespace(pipeline=i2v_cfg),
        x_gen,
        step_ts,
        None,
        None,
        None,
        None,
        micro_batch,
        step=0,
    )
    assert m_i2v["guidance_interval"] is None
    assert neg_i2v is not None and neg_i2v["guidance_interval"] is None
