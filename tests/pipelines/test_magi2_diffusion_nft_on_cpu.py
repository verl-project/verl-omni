import importlib.util
import sys
import types
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

module_path = Path(__file__).resolve().parents[2] / "verl_omni" / "pipelines" / "magi2_diffusion_nft" / "common.py"
repo_root = Path(__file__).resolve().parents[2]
pipelines_path = repo_root / "verl_omni" / "pipelines"
magi2_path = pipelines_path / "magi2_diffusion_nft"
root_package = types.ModuleType("verl_omni")
root_package.__path__ = [str(repo_root / "verl_omni")]
root_package.__package__ = "verl_omni"
sys.modules.setdefault("verl_omni", root_package)
pipelines_package = types.ModuleType("verl_omni.pipelines")
pipelines_package.__path__ = [str(pipelines_path)]
sys.modules.setdefault("verl_omni.pipelines", pipelines_package)

magi2_package = types.ModuleType("verl_omni.pipelines.magi2_diffusion_nft")
magi2_package.__path__ = [str(magi2_path)]
sys.modules.setdefault("verl_omni.pipelines.magi2_diffusion_nft", magi2_package)
spec = importlib.util.spec_from_file_location("magi2_diffusion_nft_common", module_path)
common = importlib.util.module_from_spec(spec)
spec.loader.exec_module(common)
build_native_model_input = common.build_native_model_input

noise_latents = common.noise_latents
noise_video_audio = common.noise_video_audio
scheduler_sigma = common.scheduler_sigma
validate_scheduler_pair = common.validate_scheduler_pair
prepare_magi2_request_prompt = common.prepare_magi2_request_prompt


class FakeScheduler:
    def __init__(self, timesteps, sigmas):
        self.timesteps = torch.tensor(timesteps, dtype=torch.int64)
        self.sigmas = torch.tensor(sigmas, dtype=torch.float32)


def test_scheduler_sigma_uses_second_duplicate_timestep():
    scheduler = FakeScheduler([1000, 700, 700, 300], [1.0, 0.8, 0.7, 0.3, 0.0])

    result = scheduler_sigma(scheduler, torch.tensor([700]), torch.device("cpu"))

    assert torch.equal(result, torch.tensor([0.7]))


def test_scheduler_sigma_rejects_unknown_timestep():
    scheduler = FakeScheduler([1000, 500], [1.0, 0.5, 0.0])

    with pytest.raises(ValueError, match="not present"):
        scheduler_sigma(scheduler, torch.tensor([300]), torch.device("cpu"))


def test_scheduler_sigma_rejects_insufficient_sigmas():
    scheduler = FakeScheduler([1000, 700, 300], [1.0, 0.7])

    with pytest.raises(ValueError, match="every timestep index"):
        scheduler_sigma(scheduler, torch.tensor([300]), torch.device("cpu"))


def test_validate_scheduler_pair():
    video = FakeScheduler([1000, 500], [1.0, 0.5, 0.0])
    audio = FakeScheduler([1000, 500], [1.0, 0.5, 0.0])

    validate_scheduler_pair(video, audio)


def test_validate_scheduler_pair_rejects_different_sigmas():
    video = FakeScheduler([1000, 500], [1.0, 0.5, 0.0])
    audio = FakeScheduler([1000, 500], [1.0, 0.6, 0.0])

    with pytest.raises(ValueError, match="sigmas must match"):
        validate_scheduler_pair(video, audio)


def test_noise_latents():
    clean = torch.zeros(2, 3, 4)
    noise = torch.ones_like(clean)
    sigma = torch.tensor([0.25, 0.75])

    result = noise_latents(clean, noise, sigma)

    assert torch.allclose(result["xt"][0], torch.full((3, 4), 0.25))
    assert torch.allclose(result["xt"][1], torch.full((3, 4), 0.75))
    assert result["t_expanded"].shape == (2, 1, 1)
    assert torch.equal(result["x0"], clean)


def test_noise_video_audio_uses_independent_sigmas():
    video_clean = torch.zeros(2, 3, 4, 2, 2)
    audio_clean = torch.zeros(2, 5, 6)
    video_noise = torch.ones_like(video_clean)
    audio_noise = torch.ones_like(audio_clean)

    result = noise_video_audio(
        video_clean,
        audio_clean,
        video_noise,
        audio_noise,
        torch.tensor([0.2, 0.4]),
        torch.tensor([0.6, 0.8]),
    )

    assert torch.allclose(result["video"]["xt"][0], torch.full_like(video_clean[0], 0.2))
    assert torch.allclose(result["audio"]["xt"][0], torch.full_like(audio_clean[0], 0.6))


def test_noise_latents_rejects_shape_mismatch():
    with pytest.raises(ValueError, match="does not match"):
        noise_latents(torch.zeros(2, 3), torch.zeros(2, 4), torch.tensor([0.5, 0.5]))


def test_noise_latents_rejects_invalid_sigma():
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        noise_latents(torch.zeros(1, 3), torch.ones(1, 3), torch.tensor([1.5]))


def test_build_native_model_input_shapes_and_timesteps():
    video = torch.randn(2, 4, 3, 8, 8)
    audio = torch.randn(2, 12, 6)
    embeds = torch.randn(2, 5, 16)
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 0]])
    timesteps = torch.tensor([[800, 400], [600, 200]])

    micro_batch = {
        "prompt_embeds": embeds,
        "prompt_embeds_mask": mask,
        "train_timesteps": timesteps,
    }
    context = {"video": {"xt": video}, "audio": {"xt": audio}}

    result = build_native_model_input(SimpleNamespace, micro_batch, 1, context)

    assert result.x_t is video
    assert result.audio_x_t is audio
    assert result.txt_feat is embeds
    assert result.txt_feat_len == [3, 4]
    assert result.audio_feat_len == [12, 12]
    torch.testing.assert_close(result.t, torch.tensor([0.4, 0.2]))
    assert result.per_token_video_t.shape == (2, 1, 3, 8, 8)
    assert result.per_token_audio_t.shape == (2, 12, 1)
    torch.testing.assert_close(result.per_token_video_t[:, 0, 0, 0, 0], torch.tensor([0.4, 0.2]))
    torch.testing.assert_close(result.per_token_audio_t[:, 0, 0], torch.tensor([0.4, 0.2]))


def test_build_native_model_input_accepts_nested_prompt_embeddings():
    embeds = [torch.randn(3, 16), torch.randn(4, 16)]
    masks = [torch.ones(3), torch.ones(4)]
    micro_batch = {
        "prompt_embeds": torch.nested.as_nested_tensor(embeds, layout=torch.jagged),
        "prompt_embeds_mask": torch.nested.as_nested_tensor(masks, layout=torch.jagged),
        "train_timesteps": torch.tensor([[500], [500]]),
    }
    context = {
        "video": {"xt": torch.randn(2, 4, 3, 8, 8)},
        "audio": {"xt": torch.randn(2, 12, 6)},
    }

    result = build_native_model_input(SimpleNamespace, micro_batch, 0, context)

    assert result.txt_feat.shape == (2, 4, 16)
    assert result.txt_feat_len == [3, 4]
    torch.testing.assert_close(result.txt_feat[0, :3], embeds[0])
    torch.testing.assert_close(result.txt_feat[0, 3], torch.zeros(16))
    torch.testing.assert_close(result.txt_feat[1], embeds[1])


def test_build_native_model_input_rejects_mismatched_batch():
    micro_batch = {
        "prompt_embeds": torch.randn(2, 5, 16),
        "prompt_embeds_mask": torch.ones(2, 5),
        "train_timesteps": torch.tensor([[500], [500]]),
    }
    context = {
        "video": {"xt": torch.randn(2, 4, 3, 8, 8)},
        "audio": {"xt": torch.randn(1, 12, 6)},
    }

    with pytest.raises(ValueError, match="batch sizes must match"):
        build_native_model_input(SimpleNamespace, micro_batch, 0, context)


def test_build_native_model_input_rejects_empty_prompt():
    micro_batch = {
        "prompt_embeds": torch.randn(2, 5, 16),
        "prompt_embeds_mask": torch.tensor([[1, 1, 0, 0, 0], [0, 0, 0, 0, 0]]),
        "train_timesteps": torch.tensor([[500], [500]]),
    }
    context = {
        "video": {"xt": torch.randn(2, 4, 3, 8, 8)},
        "audio": {"xt": torch.randn(2, 12, 6)},
    }

    with pytest.raises(ValueError, match="at least one valid text token"):
        build_native_model_input(SimpleNamespace, micro_batch, 0, context)


def test_build_native_model_input_preserves_reference_image_fields():
    micro_batch = {
        "prompt_embeds": torch.randn(2, 5, 16),
        "prompt_embeds_mask": torch.ones(2, 5),
        "train_timesteps": torch.tensor([[500], [500]]),
        "ref_image_feat": torch.randn(2, 4, 8),
        "ref_image_feat_len": torch.tensor([[2, 2], [2, 2]]),
        "ref_image_special_token_embedding": torch.randn(2, 2, 8),
    }
    context = {
        "video": {"xt": torch.randn(2, 4, 3, 8, 8)},
        "audio": {"xt": torch.randn(2, 12, 6)},
    }

    result = build_native_model_input(SimpleNamespace, micro_batch, 0, context)

    assert result.ref_image_feat is micro_batch["ref_image_feat"]
    assert result.ref_image_feat_len is micro_batch["ref_image_feat_len"]
    assert result.ref_image_special_token_embedding is micro_batch["ref_image_special_token_embedding"]


def test_build_native_model_input_rejects_incomplete_reference_image_fields():
    micro_batch = {
        "prompt_embeds": torch.randn(2, 5, 16),
        "prompt_embeds_mask": torch.ones(2, 5),
        "train_timesteps": torch.tensor([[500], [500]]),
        "ref_image_feat": torch.randn(2, 4, 8),
    }
    context = {
        "video": {"xt": torch.randn(2, 4, 3, 8, 8)},
        "audio": {"xt": torch.randn(2, 12, 6)},
    }

    with pytest.raises(ValueError, match="must be provided together"):
        build_native_model_input(SimpleNamespace, micro_batch, 0, context)


def test_build_native_model_input_without_reference_image_fields():
    micro_batch = {
        "prompt_embeds": torch.randn(2, 5, 16),
        "prompt_embeds_mask": torch.ones(2, 5),
        "train_timesteps": torch.tensor([[500], [500]]),
    }
    context = {
        "video": {"xt": torch.randn(2, 4, 3, 8, 8)},
        "audio": {"xt": torch.randn(2, 12, 6)},
    }

    result = build_native_model_input(SimpleNamespace, micro_batch, 0, context)

    assert result.ref_image_feat is None
    assert result.ref_image_feat_len is None
    assert result.ref_image_special_token_embedding is None


def test_magi2_adapter_preserves_native_dtypes():
    from verl_omni.pipelines.magi2_diffusion_nft.diffusers_training_adapter import Magi2DiffusionNFTAdapter

    assert Magi2DiffusionNFTAdapter.preserve_module_dtype()
    assert Magi2DiffusionNFTAdapter.uses_native_model_inputs()
    assert Magi2DiffusionNFTAdapter.preserve_fsdp_parameter_dtypes()


def test_magi2_adapter_accepts_fsdp2():
    from verl_omni.pipelines.magi2_diffusion_nft.diffusers_training_adapter import Magi2DiffusionNFTAdapter

    Magi2DiffusionNFTAdapter.validate_engine_config(
        SimpleNamespace(
            strategy="fsdp2",
            ulysses_sequence_parallel_size=1,
            model_dtype="bfloat16",
        )
    )


@pytest.mark.parametrize("strategy", ["fsdp", "fsdp1", "ddp"])
def test_magi2_adapter_rejects_unsupported_strategy(strategy):
    from verl_omni.pipelines.magi2_diffusion_nft.diffusers_training_adapter import Magi2DiffusionNFTAdapter

    with pytest.raises(NotImplementedError, match="only FSDP2"):
        Magi2DiffusionNFTAdapter.validate_engine_config(
            SimpleNamespace(strategy=strategy, ulysses_sequence_parallel_size=1)
        )


@pytest.mark.parametrize("ulysses_size", [2, 4, 8])
def test_magi2_adapter_rejects_ulysses_parallelism(ulysses_size):
    from verl_omni.pipelines.magi2_diffusion_nft.diffusers_training_adapter import Magi2DiffusionNFTAdapter

    with pytest.raises(NotImplementedError, match="Ulysses"):
        Magi2DiffusionNFTAdapter.validate_engine_config(
            SimpleNamespace(strategy="fsdp2", ulysses_sequence_parallel_size=ulysses_size)
        )


def _magi2_lora_test_config(**overrides):
    from verl_omni.pipelines.magi2_diffusion_nft.diffusers_training_adapter import (
        MAGI2_LORA_TARGET_PARAMETERS,
    )

    values = {
        "lora_rank": 2,
        "lora_alpha": 2,
        "lora_init_weights": "gaussian",
        "lora_adapter_path": None,
        "policy_state_adapters": ("default", "old"),
        "target_modules": [],
        "target_parameters": list(MAGI2_LORA_TARGET_PARAMETERS),
        "lora": {"merge": False},
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_magi2_lora_config_accepts_parameter_targets():
    from verl_omni.pipelines.magi2_diffusion_nft.diffusers_training_adapter import Magi2DiffusionNFTAdapter

    Magi2DiffusionNFTAdapter.validate_lora_config(_magi2_lora_test_config())


def test_magi2_lora_config_preserves_fsdp_layer_prefix():
    from verl_omni.pipelines.magi2_diffusion_nft.diffusers_training_adapter import Magi2DiffusionNFTAdapter

    config = _magi2_lora_test_config(fsdp_layer_prefixes=["transformer_blocks."])
    Magi2DiffusionNFTAdapter.validate_lora_config(config)
    assert config.fsdp_layer_prefixes == ["transformer_blocks."]


@pytest.mark.parametrize(
    "overrides, error",
    [
        ({"policy_state_adapters": ("default",)}, "default and old"),
        ({"target_modules": "all-linear"}, "target_modules"),
        ({"target_parameters": []}, "target_parameters"),
        ({"lora_adapter_path": "adapter"}, "pretrained"),
        ({"lora": {"merge": True}}, "merged"),
    ],
)
def test_magi2_lora_config_rejects_unsupported_settings(overrides, error):
    from verl_omni.pipelines.magi2_diffusion_nft.diffusers_training_adapter import Magi2DiffusionNFTAdapter

    with pytest.raises((ValueError, NotImplementedError), match=error):
        Magi2DiffusionNFTAdapter.validate_lora_config(_magi2_lora_test_config(**overrides))


def test_magi2_lora_builder_creates_and_switches_adapters(monkeypatch):
    from torch import nn

    from verl_omni.pipelines.magi2_diffusion_nft.diffusers_training_adapter import (
        MAGI2_LORA_TARGET_PARAMETERS,
        Magi2DiffusionNFTAdapter,
    )

    class GroupedLinear(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(8, 4))

        def forward(self, value):
            return torch.nn.functional.linear(value, self.weight)

    class Magi2TransformerLayer(nn.Module):
        def __init__(self):
            super().__init__()
            for target in MAGI2_LORA_TARGET_PARAMETERS:
                name = target.removesuffix(".weight")
                setattr(self, name, GroupedLinear())

        def forward(self, value):
            return self.linear_g(value)

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(tie_word_embeddings=False)
            self.block = nn.Module()
            self.block.layers = nn.ModuleList([Magi2TransformerLayer()])

        def forward(self, value):
            return self.block.layers[0](value)

    model = Magi2DiffusionNFTAdapter.build_lora_module(Model(), _magi2_lora_test_config())
    lora_parameter_names = [name for name, _ in model.named_parameters() if ".lora_A." in name or ".lora_B." in name]
    assert lora_parameter_names
    assert all(name.endswith(".weight") for name in lora_parameter_names)
    import verl_omni.utils.fsdp_utils as fsdp_utils

    monkeypatch.setattr(fsdp_utils, "fsdp_version", lambda module: 2)

    monkeypatch.setattr(FSDP, "summon_full_params", lambda module, writeback=False: nullcontext())
    monkeypatch.setattr(fsdp_utils, "fsdp_version", lambda module: 2)

    with torch.no_grad():
        for name, param in model.named_parameters():
            if ".old." in name:
                param.fill_(3)

    default_export = fsdp_utils.collect_lora_params(
        model,
        layered_summon=True,
        base_sync_done=True,
        is_diffusers=True,
        adapter_name="default",
        layer_prefixes=["block.layers."],
    )
    old_export = fsdp_utils.collect_lora_params(
        model,
        layered_summon=True,
        base_sync_done=True,
        is_diffusers=True,
        adapter_name="old",
        layer_prefixes=["block.layers."],
    )

    assert default_export
    assert old_export
    assert set(default_export) == set(old_export)
    assert all(".default." not in name and ".old." not in name for name in old_export)
    assert any(not torch.equal(default_export[name], old_export[name]) for name in default_export)

    assert set(model.peft_config) == {"default", "old"}
    assert len([module for module in model.modules() if module.__class__.__name__ == "Magi2TransformerLayer"]) == 1
    from verl.utils.fsdp_utils import _select_fsdp2_wrap_targets

    wrap_targets = _select_fsdp2_wrap_targets(model, ["Magi2TransformerLayer"])
    assert len(wrap_targets) == 1
    assert wrap_targets[0].__class__.__name__ == "Magi2TransformerLayer"
    assert model.config.tie_word_embeddings is False

    model.set_adapter("default")
    default_params = [param for param in model.parameters() if param.requires_grad]
    assert default_params

    model.set_adapter("old")
    old_params = [param for param in model.parameters() if param.requires_grad]
    assert len(old_params) == len(default_params)

    model.disable_adapter_layers()
    output = model(torch.randn(2, 4))
    model.enable_adapter_layers()

    assert output.shape == (2, 8)


def test_magi2_prepare_training_inputs_uses_exact_sigmas_and_step_noise():
    from tensordict import TensorDict

    from verl_omni.pipelines.magi2_diffusion_nft.diffusers_training_adapter import Magi2DiffusionNFTAdapter

    class Scheduler(FakeScheduler):
        def __init__(self):
            super().__init__([900, 700, 700, 300], [0.9, 0.7, 0.6, 0.3, 0.0])
            self.config = SimpleNamespace(num_train_timesteps=1000)

    video_clean = torch.tensor([1.0, 2.0]).reshape(2, 1, 1, 1, 1)
    audio_clean = torch.tensor([3.0, 4.0]).reshape(2, 1, 1)
    video_noise = torch.tensor([10.0, 20.0, 30.0, 40.0]).reshape(2, 2, 1, 1, 1, 1)
    audio_noise = torch.tensor([50.0, 60.0, 70.0, 80.0]).reshape(2, 2, 1, 1)

    micro_batch = TensorDict(
        {
            "video_latents_clean": video_clean,
            "audio_latents_clean": audio_clean,
            "video_forward_noise": video_noise,
            "audio_forward_noise": audio_noise,
            "train_timesteps": torch.tensor([[900, 700], [900, 300]]),
        },
        batch_size=[2],
    )

    scheduler = Scheduler()
    _, timestep, context = Magi2DiffusionNFTAdapter.prepare_training_inputs(micro_batch, 1, (scheduler, Scheduler()))

    torch.testing.assert_close(timestep, torch.tensor([700, 300]))
    torch.testing.assert_close(context["video"]["t_expanded"].flatten(), torch.tensor([0.6, 0.3]))
    torch.testing.assert_close(context["audio"]["t_expanded"].flatten(), torch.tensor([0.6, 0.3]))
    torch.testing.assert_close(context["video"]["xt"].flatten(), torch.tensor([12.4, 13.4]))
    torch.testing.assert_close(context["audio"]["xt"].flatten(), torch.tensor([37.2, 26.8]))
    assert context["video"]["x0"] is video_clean
    assert context["audio"]["x0"] is audio_clean


def test_magi2_prepare_training_inputs_rejects_zero_sigma():
    from tensordict import TensorDict

    from verl_omni.pipelines.magi2_diffusion_nft.diffusers_training_adapter import Magi2DiffusionNFTAdapter

    class Scheduler(FakeScheduler):
        def __init__(self):
            super().__init__([900, 700], [0.9, 0.0, 0.0])
            self.config = SimpleNamespace(num_train_timesteps=1000)

    micro_batch = TensorDict(
        {
            "video_latents_clean": torch.ones(1, 1, 1, 1, 1),
            "audio_latents_clean": torch.ones(1, 1, 1),
            "train_timesteps": torch.tensor([[700]]),
        },
        batch_size=[1],
    )

    with pytest.raises(ValueError, match="sigmas must be positive"):
        Magi2DiffusionNFTAdapter.prepare_training_inputs(micro_batch, 0, (Scheduler(), Scheduler()))


def load_magi2_rollout_adapter(monkeypatch):
    import types
    from dataclasses import dataclass

    @dataclass
    class DiffusionOutput:
        output: dict
        trajectory_latents: object = None
        trajectory_log_probs: object = None
        trajectory_timesteps: object = None
        trajectory_decoded: object = None
        to_cpu: bool = True

    class SamplingParams:
        pass

    pipeline_module = types.ModuleType("vllm_omni.diffusion.models.magi2.pipeline_magi2")

    class Magi2Pipeline(torch.nn.Module):
        def __init__(self, *, od_config=None, **kwargs):
            super().__init__()
            self.sampler = SimpleNamespace(sample=lambda value: value)

        def forward(self, request):
            return self.native_output

    pipeline_module.MAGI2_AUDIO_SAMPLE_RATE = 24000
    pipeline_module.Magi2Pipeline = Magi2Pipeline

    modules = {
        "vllm_omni": types.ModuleType("vllm_omni"),
        "vllm_omni.diffusion": types.ModuleType("vllm_omni.diffusion"),
        "vllm_omni.diffusion.data": types.ModuleType("vllm_omni.diffusion.data"),
        "vllm_omni.diffusion.models": types.ModuleType("vllm_omni.diffusion.models"),
        "vllm_omni.diffusion.models.magi2": types.ModuleType("vllm_omni.diffusion.models.magi2"),
        "vllm_omni.diffusion.models.magi2.pipeline_magi2": pipeline_module,
        "vllm_omni.inputs": types.ModuleType("vllm_omni.inputs"),
        "vllm_omni.inputs.data": types.ModuleType("vllm_omni.inputs.data"),
    }
    modules["vllm_omni.diffusion.data"].DiffusionOutput = DiffusionOutput
    modules["vllm_omni.inputs.data"].OmniDiffusionSamplingParams = SamplingParams

    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)

    path = (
        Path(__file__).resolve().parents[2]
        / "verl_omni"
        / "pipelines"
        / "magi2_diffusion_nft"
        / "vllm_omni_rollout_adapter.py"
    )
    from verl_omni.pipelines.model_base import VllmOmniPipelineBase

    registry = VllmOmniPipelineBase._registry
    monkeypatch.delitem(registry, ("Magi2PreviewTransformer", "magi2_diffusion_nft"), raising=False)
    spec = importlib.util.spec_from_file_location("magi2_rollout_adapter_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Magi2DiffusionNFTRolloutAdapter, Magi2Pipeline, DiffusionOutput


def test_magi2_rollout_captures_training_data_and_media(monkeypatch):
    Adapter, Magi2Pipeline, DiffusionOutput = load_magi2_rollout_adapter(monkeypatch)

    model_base = sys.modules["verl_omni.pipelines.model_base"]
    monkeypatch.setattr(model_base, "apply_rollout_parallel_setup", lambda pipeline, od_config: None)

    pipeline = Adapter(od_config=SimpleNamespace())

    with torch.inference_mode():
        video_latent = torch.randn(1, 4, 3, 2, 2)
        audio_latent = torch.randn(1, 6, 8)

    prompt_embeds = torch.randn(1, 5, 16)
    ref_image_feat = torch.randn(1, 2, 8)
    ref_image_feat_len = torch.tensor([[2, 2]])
    ref_image_special_token_embedding = torch.randn(1, 1, 8)

    sampler_input = SimpleNamespace(
        video_t_list=torch.tensor([900, 500]),
        audio_t_list=torch.tensor([900, 500]),
        txt_feat=prompt_embeds,
        ref_image_feat=ref_image_feat,
        ref_image_feat_len=ref_image_feat_len,
        ref_image_special_token_embedding=ref_image_special_token_embedding,
    )

    video = torch.randint(0, 256, (3, 4, 4, 3), dtype=torch.uint8)
    audio = torch.randn(8, 2)

    pipeline._native_sample = lambda value: (video_latent, audio_latent)
    pipeline.native_sampler_input = sampler_input
    pipeline.native_output = DiffusionOutput(
        output={
            "payload": {"video": video, "audio": audio},
            "metadata": {"native": "preserved"},
        }
    )

    pipeline.skip_capture = False

    def native_forward(self, request):
        with torch.inference_mode():
            if not self.skip_capture:
                self.sampler.sample(self.native_sampler_input)
            return self.native_output

    monkeypatch.setattr(Magi2Pipeline, "forward", native_forward)

    sampling = SimpleNamespace(
        extra_args={"magi2_raw_prompt": "a test prompt"},
        output_type="video",
    )
    native_request = SimpleNamespace(
        sampling_params=sampling,
        prompt={"prompt_ids": [1, 2, 3]},
    )
    request = SimpleNamespace(
        request_id="magi2-cpu-test",
        sampling_params=sampling,
        num_reqs=1,
        requests=[native_request],
    )

    result = pipeline.forward(request)

    metadata = result.output["metadata"]
    rl = metadata["rl"]
    artifacts = result.output["payload"]["video"][0]

    torch.testing.assert_close(rl["video_latents_clean"], video_latent)
    torch.testing.assert_close(rl["audio_latents_clean"], audio_latent)
    assert not torch.is_inference(rl["video_latents_clean"])
    assert not torch.is_inference(rl["audio_latents_clean"])

    weight = torch.nn.Parameter(torch.ones(()))
    (rl["video_latents_clean"].sum() + rl["audio_latents_clean"].sum()).mul(weight).backward()
    assert weight.grad is not None
    torch.testing.assert_close(rl["train_timesteps"], torch.tensor([[900, 500]]))
    torch.testing.assert_close(metadata["prompt_embeddings"]["prompt_embeds"], prompt_embeds)

    assert torch.equal(metadata["prompt_embeddings"]["prompt_embeds_mask"], torch.ones(1, 5))
    assert rl["ref_image_feat"] is ref_image_feat
    assert rl["ref_image_feat_len"] is ref_image_feat_len
    assert rl["ref_image_special_token_embedding"] is ref_image_special_token_embedding

    assert set(artifacts) == {"video_preview", "audio", "video_latent", "audio_latent"}
    assert artifacts["video_preview"].dtype == torch.uint8
    assert artifacts["video_preview"].shape == (3, 3, 4, 4)
    torch.testing.assert_close(artifacts["video_preview"], video.permute(0, 3, 1, 2))
    assert artifacts["audio"].shape == (2, 8)
    torch.testing.assert_close(artifacts["video_latent"], video_latent[0])
    torch.testing.assert_close(artifacts["audio_latent"], audio_latent[0])
    assert metadata["native"] == "preserved"
    assert pipeline._nft_capture.get() is None

    pipeline.native_sampler_input = SimpleNamespace(
        video_t_list=torch.tensor([900, 500]),
        audio_t_list=torch.tensor([900, 400]),
        txt_feat=prompt_embeds,
    )
    sampling.extra_args["magi2_raw_prompt"] = "a test prompt"
    with pytest.raises(ValueError, match="timesteps must match"):
        pipeline.forward(request)

    assert pipeline._nft_capture.get() is None

    pipeline.skip_capture = True
    sampling.extra_args["magi2_raw_prompt"] = "a test prompt"
    warmup_output = pipeline.forward(request)

    assert warmup_output is pipeline.native_output
    assert pipeline._nft_capture.get() is None


def _write_magi2_test_checkpoint(root, shards, weight_map):
    import json

    from safetensors.torch import save_file

    preview_dir = root / "preview"
    preview_dir.mkdir(parents=True, exist_ok=True)

    for shard, tensors in shards.items():
        save_file(tensors, str(preview_dir / shard))

    (preview_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map}),
        encoding="utf-8",
    )


def test_magi2_checkpoint_tensors_iterate_multiple_shards(tmp_path):
    from verl_omni.pipelines.magi2_diffusion_nft.diffusers_training_adapter import (
        _iter_checkpoint_tensors,
    )

    first = torch.arange(6).reshape(2, 3)
    second = torch.tensor([4.0, 5.0])
    _write_magi2_test_checkpoint(
        tmp_path,
        {
            "shard-b.safetensors": {"second": second},
            "shard-a.safetensors": {"first": first},
        },
        {
            "first": "shard-a.safetensors",
            "second": "shard-b.safetensors",
        },
    )

    tensors = dict(_iter_checkpoint_tensors(tmp_path))

    assert list(tensors) == ["first", "second"]
    torch.testing.assert_close(tensors["first"], first)
    torch.testing.assert_close(tensors["second"], second)


def test_magi2_checkpoint_tensors_reject_missing_index(tmp_path):
    from verl_omni.pipelines.magi2_diffusion_nft.diffusers_training_adapter import (
        _iter_checkpoint_tensors,
    )

    with pytest.raises(FileNotFoundError, match="index not found"):
        list(_iter_checkpoint_tensors(tmp_path))


def test_magi2_checkpoint_tensors_reject_missing_shard(tmp_path):
    from verl_omni.pipelines.magi2_diffusion_nft.diffusers_training_adapter import (
        _iter_checkpoint_tensors,
    )

    preview_dir = tmp_path / "preview"
    preview_dir.mkdir()
    (preview_dir / "model.safetensors.index.json").write_text(
        '{"weight_map": {"weight": "missing.safetensors"}}',
        encoding="utf-8",
    )

    with pytest.raises(FileNotFoundError, match="shard not found"):
        list(_iter_checkpoint_tensors(tmp_path))


def test_magi2_checkpoint_tensors_reject_invalid_shard_path(tmp_path):
    from verl_omni.pipelines.magi2_diffusion_nft.diffusers_training_adapter import (
        _iter_checkpoint_tensors,
    )

    preview_dir = tmp_path / "preview"
    preview_dir.mkdir()
    (preview_dir / "model.safetensors.index.json").write_text(
        '{"weight_map": {"weight": "../outside.safetensors"}}',
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Invalid MAGI-2 checkpoint weight map"):
        list(_iter_checkpoint_tensors(tmp_path))


def test_magi2_checkpoint_tensors_reject_wrong_shard_mapping(tmp_path):
    from verl_omni.pipelines.magi2_diffusion_nft.diffusers_training_adapter import (
        _iter_checkpoint_tensors,
    )

    _write_magi2_test_checkpoint(
        tmp_path,
        {"actual.safetensors": {"unexpected": torch.ones(2)}},
        {"weight": "actual.safetensors"},
    )

    with pytest.raises(ValueError, match="invalid shard mapping"):
        list(_iter_checkpoint_tensors(tmp_path))


def test_magi2_checkpoint_tensors_reject_missing_indexed_tensor(tmp_path):
    from verl_omni.pipelines.magi2_diffusion_nft.diffusers_training_adapter import (
        _iter_checkpoint_tensors,
    )

    _write_magi2_test_checkpoint(
        tmp_path,
        {"weights.safetensors": {"present": torch.ones(2)}},
        {
            "present": "weights.safetensors",
            "missing": "weights.safetensors",
        },
    )

    with pytest.raises(ValueError, match="references missing tensors"):
        list(_iter_checkpoint_tensors(tmp_path))


@pytest.mark.parametrize("meta", [False, True])
def test_magi2_build_module_respects_meta_initialization(tmp_path, monkeypatch, meta):
    import sys
    from types import ModuleType

    from verl_omni.pipelines.magi2_diffusion_nft.diffusers_training_adapter import (
        Magi2DiffusionNFTAdapter,
    )

    if not meta:
        expected = torch.arange(4, dtype=torch.float32)
        _write_magi2_test_checkpoint(
            tmp_path,
            {"weights.safetensors": {"weight": expected}},
            {"weight": "weights.safetensors"},
        )

    package_names = (
        "vllm_omni",
        "vllm_omni.diffusion",
        "vllm_omni.diffusion.models",
        "vllm_omni.diffusion.models.magi2",
    )
    for name in package_names:
        package = ModuleType(name)
        package.__path__ = []
        monkeypatch.setitem(sys.modules, name, package)

    configuration = ModuleType("vllm_omni.diffusion.models.magi2.configuration_magi2")
    configuration.MAGI2_PREVIEW_CONFIG = object()
    monkeypatch.setitem(
        sys.modules,
        configuration.__name__,
        configuration,
    )

    modeling = ModuleType("vllm_omni.diffusion.models.magi2.modeling_magi2")

    class FakeMagi2PreviewTransformer(torch.nn.Module):
        def __init__(self, config):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.empty(1, device="meta" if meta else "cpu"))
            self.loaded_weights = []

        def load_weights(self, weights):
            self.loaded_weights = list(weights)

    modeling.Magi2PreviewTransformer = FakeMagi2PreviewTransformer
    monkeypatch.setitem(sys.modules, modeling.__name__, modeling)

    module = Magi2DiffusionNFTAdapter.build_module(
        SimpleNamespace(local_path=str(tmp_path)),
        torch.float32,
    )

    if meta:
        assert module.loaded_weights == []
        assert module.weight.is_meta
    else:
        assert len(module.loaded_weights) == 1
        name, tensor = module.loaded_weights[0]
        assert name == "weight"
        torch.testing.assert_close(tensor, expected)


def make_magi2_request(extra_args=None, prompt=None, num_reqs=1):
    sampling = SimpleNamespace(
        extra_args=extra_args or {},
        output_type="image",
    )
    native_request = SimpleNamespace(
        sampling_params=sampling,
        prompt=prompt or {"prompt_ids": [1, 2, 3]},
    )
    request = SimpleNamespace(num_reqs=num_reqs, requests=[native_request])
    return request, native_request, sampling


def test_prepare_magi2_request_prompt():
    original_extra_args = {
        "magi2_raw_prompt": "a cat",
        "native_prompt_tokens": True,
        "output_type": "latent",
    }
    request, native_request, sampling = make_magi2_request(original_extra_args)

    result_sampling, extra_args = prepare_magi2_request_prompt(request)

    assert result_sampling is sampling
    assert native_request.prompt == {
        "prompt": "a cat",
        "multi_modal_data": {},
    }
    assert extra_args == {"output_type": "latent"}
    assert sampling.extra_args == extra_args
    assert original_extra_args["native_prompt_tokens"] is True


def test_prepare_magi2_request_prompt_preserves_reference_image():
    image = object()
    request, native_request, _ = make_magi2_request(
        {"magi2_raw_prompt": "a cat"},
        {"prompt_ids": [1], "multi_modal_data": {"image": image}},
    )

    prepare_magi2_request_prompt(request)

    assert native_request.prompt == {
        "prompt": "a cat",
        "multi_modal_data": {"image": image},
    }


@pytest.mark.parametrize("raw_prompt", [None, "", "   "])
def test_prepare_magi2_request_prompt_rejects_empty_prompt(raw_prompt):
    request, _, _ = make_magi2_request({"magi2_raw_prompt": raw_prompt})

    with pytest.raises(ValueError, match="non-empty text prompt"):
        prepare_magi2_request_prompt(request)


def test_prepare_magi2_request_prompt_rejects_multiple_requests():
    request, _, _ = make_magi2_request(
        {"magi2_raw_prompt": "a cat"},
        num_reqs=2,
    )

    with pytest.raises(ValueError, match="exactly one request"):
        prepare_magi2_request_prompt(request)


def test_prepare_magi2_request_prompt_rejects_negative_prompt_ids():
    request, _, _ = make_magi2_request(
        {"magi2_raw_prompt": "a cat"},
        {"prompt_ids": [1], "negative_prompt_ids": [2]},
    )

    with pytest.raises(ValueError, match="native negative prompt"):
        prepare_magi2_request_prompt(request)


@pytest.mark.parametrize(
    "multimodal",
    [
        {"audio": object()},
        {"video": object()},
        {"image": [object(), object()]},
        ["invalid"],
    ],
)
def test_prepare_magi2_request_prompt_rejects_unsupported_media(multimodal):
    request, _, _ = make_magi2_request(
        {"magi2_raw_prompt": "a cat"},
        {"prompt_ids": [1], "multi_modal_data": multimodal},
    )

    with pytest.raises(ValueError):
        prepare_magi2_request_prompt(request)


def load_magi2_agent_loop(monkeypatch):
    import verl.experimental.agent_loop.agent_loop as agent_loop_module
    from tokenizers import Tokenizer, models, pre_tokenizers

    class FakeParent:
        def __init__(self, *args, tokenizer=None, **kwargs):
            self.tokenizer = tokenizer

    agent_loop_package = types.ModuleType("verl_omni.agent_loop")
    agent_loop_package.__path__ = [str(repo_root / "verl_omni" / "agent_loop")]
    parent_package = types.ModuleType("verl_omni.pipelines.ltx2_flow_grpo")
    parent_package.__path__ = [str(pipelines_path / "ltx2_flow_grpo")]
    parent_module = types.ModuleType("verl_omni.pipelines.ltx2_flow_grpo.agent_loop")
    parent_module.LTX2DiffusionSingleTurnAgentLoop = FakeParent
    utils_module = types.ModuleType("verl_omni.agent_loop.utils")
    utils_module.messages_to_text = lambda messages: ""

    monkeypatch.setitem(sys.modules, "verl_omni.agent_loop", agent_loop_package)
    monkeypatch.setitem(sys.modules, "verl_omni.agent_loop.utils", utils_module)
    monkeypatch.setitem(sys.modules, "verl_omni.pipelines.ltx2_flow_grpo", parent_package)
    monkeypatch.setitem(sys.modules, parent_module.__name__, parent_module)
    monkeypatch.setattr(agent_loop_module, "register", lambda name: lambda cls: cls)

    path = magi2_path / "agent_loop.py"
    spec = importlib.util.spec_from_file_location("magi2_agent_loop_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    tokenizer_backend = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    tokenizer_backend.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = types.SimpleNamespace(backend_tokenizer=tokenizer_backend)
    return module.Magi2DiffusionNFTAgentLoop, tokenizer


def test_magi2_agent_loop_applies_cjk_pre_tokenizer_only_once(monkeypatch):
    AgentLoop, tokenizer = load_magi2_agent_loop(monkeypatch)

    AgentLoop(tokenizer=tokenizer)
    first_pre_tokenizer = str(tokenizer.backend_tokenizer.pre_tokenizer)
    AgentLoop(tokenizer=tokenizer)

    assert str(tokenizer.backend_tokenizer.pre_tokenizer) == first_pre_tokenizer
