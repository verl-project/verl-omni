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
"""Native BAGEL generation export and compatibility with its training loader."""

import weakref
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
import torch
from safetensors.torch import load_file, save_file

from verl_omni.model_merger import ModelMergerConfig, merge_model, output_validation, utils, validate_artifact
from verl_omni.model_merger.models import bagel
from verl_omni.model_merger.utils import read_json, write_json
from verl_omni.pipelines.bagel_flow_grpo.bagel_model import BagelForTraining, BagelTrainingConfig
from verl_omni.pipelines.bagel_flow_grpo.bagel_sft_model import BagelSFTConfig


def native_weights(state):
    return {
        f"language_model.model.{key}"
        if key.startswith(("layers.", "embed_tokens.", "norm.", "norm_moe_gen."))
        else key: value
        for key, value in state.items()
    }


@pytest.fixture
def case(tmp_path):
    actor, base = tmp_path / "actor", tmp_path / "base"
    base.mkdir()
    llm = {
        "hidden_size": 16,
        "intermediate_size": 32,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "vocab_size": 37,
        "rope_theta": 1_000_000,
    }
    root = {
        "model_type": "bagel",
        "llm_config": llm,
        "max_latent_size": 8,
        "start_of_image_id": 35,
        "end_of_image_id": 36,
    }
    write_json(base / "config.json", root)
    write_json(base / "llm_config.json", llm)
    for name in ("vit_config", "tokenizer_config", "preprocessor_config", "tokenizer"):
        write_json(base / f"{name}.json", {"asset": name})
    model = BagelForTraining(BagelTrainingConfig.from_model_path(str(base)))
    # Distinct sentinels for components outside the generation actor.
    frozen = {
        "language_model.lm_head.weight": torch.full_like(model.embed_tokens.weight, 3.0),
        "vit_model.vision_model.embeddings.patch_embedding.weight": torch.arange(12.0).reshape(4, 3),
        "connector.fc1.bias": torch.ones(16),
        "vit_pos_embed.pos_embed": torch.zeros(4, 16),
    }
    save_file(native_weights(model.state_dict()) | frozen, base / "ema.safetensors")
    save_file({"encoder.conv_in.weight": torch.arange(4.0)}, base / "ae.safetensors")
    model.config.save_pretrained(str(actor / "huggingface"))
    write_json(actor / "fsdp_config.json", {"FSDP_version": 2, "world_size": 1})
    trained = {key: value + (i + 1) / 100 for i, (key, value) in enumerate(model.state_dict().items())}
    torch.save(trained, actor / "model_world_size_1_rank_0.pt")
    config = ModelMergerConfig(
        operation="merge",
        backend="fsdp",
        local_dir=str(actor),
        base_model=str(base),
        target_dir=str(tmp_path / "output"),
        max_shard_size=4096,
        trust_checkpoint=True,
    )
    return config, trained


@pytest.mark.parametrize("index_fields", [None, {}, {"metadata": None}, {"metadata": {"source": "test"}}])
def test_native_generation_export(case, index_fields):
    config, trained = case
    base = Path(config.base_model)
    original = load_file(base / "ema.safetensors")
    indexed = index_fields is not None
    if indexed:
        # Native releases may advertise a smaller grid than the learned position table.
        write_json(base / "config.json", read_json(base / "config.json") | {"max_latent_size": 4})
        config.dtype = "bfloat16"
        index = {**index_fields, "weight_map": {k: p.name for p in base.glob("*.safetensors") for k in load_file(p)}}
        write_json(base / "model.safetensors.index.json", index)
    out = merge_model(config).output_dir
    manifest = validate_artifact(out)
    assert manifest["artifact_type"] == "bagel_pipeline"
    assert {p.name for p in out.glob("*.safetensors")} == {"ema.safetensors", "ae.safetensors"}
    for path in base.iterdir():
        if path.name not in {"ema.safetensors", "model.safetensors.index.json"}:
            assert (out / path.name).read_bytes() == path.read_bytes()
    actual = load_file(out / "ema.safetensors")
    expected = {k: v.bfloat16() if indexed else v for k, v in trained.items()}
    assert actual.keys() == original.keys()
    for key, value in (original | native_weights(expected)).items():
        torch.testing.assert_close(actual[key], value, rtol=0, atol=0)
    if indexed:
        published = read_json(out / "model.safetensors.index.json")
        assert published["weight_map"] == index["weight_map"]
        if index.get("metadata"):
            assert published["metadata"]["source"] == "test"
        assert published["metadata"]["total_size"] == sum(
            t.nbytes for p in out.glob("*.safetensors") for t in load_file(p).values()
        )
    reloaded = BagelForTraining.from_pretrained(str(out), torch_dtype=torch.float32)
    torch.testing.assert_close(reloaded.state_dict(), {k: v.float() for k, v in expected.items()}, rtol=0, atol=0)

    reference = BagelForTraining(BagelTrainingConfig(**read_json(Path(config.local_dir) / "huggingface/config.json")))
    reference.load_state_dict(expected)
    inputs = (
        torch.ones(1, 4, reference.config.patch_latent_dim),
        torch.tensor([0.5]),
        torch.tensor([[1, 2]]),
        torch.arange(4),
    )
    with torch.no_grad():
        torch.testing.assert_close(reloaded.eval()(*inputs), reference.eval()(*inputs), rtol=0, atol=0)


def test_reexport_bagel_replaces_manifest(case, tmp_path):
    config, trained = case
    first = merge_model(config).output_dir
    previous = utils.sha256_file(first / utils.MANIFEST_NAME)

    trained["embed_tokens.weight"].add_(1)
    torch.save(trained, Path(config.local_dir) / "model_world_size_1_rank_0.pt")
    config.base_model = str(first)
    config.target_dir = str(tmp_path / "second")
    second = merge_model(config).output_dir

    manifest = validate_artifact(second)
    assert utils.MANIFEST_NAME not in manifest["files"]
    assert manifest["base_files"][utils.MANIFEST_NAME] == previous
    assert utils.sha256_file(first / utils.MANIFEST_NAME) == previous
    weights = load_file(second / "ema.safetensors")
    assert torch.equal(weights["language_model.model.embed_tokens.weight"], trained["embed_tokens.weight"])


@pytest.mark.parametrize("failure", [None, OSError, KeyboardInterrupt, SystemExit, RuntimeError])
def test_release_mapped_shards_before_cleanup(case, monkeypatch, failure):
    config, _ = case
    refs = []
    live = []

    def write(state, *args, **kwargs):
        # Like safetensors, keep independent references in the writer frame during I/O.
        buffers = list(state.values())
        refs.extend(weakref.ref(t) for t in buffers)
        if failure:
            raise (OSError if failure is RuntimeError else failure)("injected write failure")
        save_file(state, *args, **kwargs)

    def save(*args, **kwargs):
        try:
            write(*args, **kwargs)
        except OSError as error:
            if failure is RuntimeError:
                raise RuntimeError("wrapped write failure") from error
            raise

    class Scratch(TemporaryDirectory):
        def cleanup(self):
            live.append(sum(ref() is not None for ref in refs))
            super().cleanup()

    monkeypatch.setattr(bagel, "TemporaryDirectory", Scratch)
    monkeypatch.setattr(bagel, "save_file", save)
    if failure:
        with pytest.raises(failure, match="write failure"):
            merge_model(config)
    else:
        merge_model(config)
    assert refs and live == [0]


@pytest.mark.parametrize("final_check", [False, True])
def test_interrupt_while_verifying_mapped_weights(case, monkeypatch, final_check):
    config, _ = case
    refs = []

    load = torch.load
    inputs = []

    def track_input(*args, **kwargs):
        state = load(*args, **kwargs)
        inputs.extend(weakref.ref(t) for t in state.values())
        return state

    def interrupt(tensor):
        refs.append(weakref.ref(tensor))
        raise KeyboardInterrupt("interrupted shard verification")

    monkeypatch.setattr(torch, "load", track_input)
    monkeypatch.setattr(output_validation if final_check else utils, "tensor_spec", interrupt)
    with pytest.raises(KeyboardInterrupt, match="interrupted shard verification") as caught:
        merge_model(config)
    assert caught.value.__traceback__ is not None
    assert inputs and all(ref() is None for ref in inputs)
    assert refs and all(ref() is None for ref in refs)
    assert not Path(config.target_dir).exists()


@pytest.mark.parametrize("fault", ["dtype", "extra"])
def test_corrupt_native_output_is_not_published(case, monkeypatch, fault):
    config, _ = case

    def corrupt(state, *args, **kwargs):
        changed = state.copy()
        if fault == "dtype":
            changed["connector.fc1.bias"] = state["connector.fc1.bias"].half()
        else:
            changed["unexpected"] = torch.ones(1)
        save_file(changed, *args, **kwargs)

    monkeypatch.setattr(bagel, "save_file", corrupt)
    with pytest.raises(ValueError, match="Written artifact round-trip|Written tensor inventory"):
        merge_model(config)
    target = Path(config.target_dir)
    assert not target.exists()
    assert not list(target.parent.glob(f".{target.name}.merge*"))
    monkeypatch.setattr(bagel, "save_file", save_file)
    assert merge_model(config).output_dir == target


@pytest.mark.parametrize("key", ["rope_scaling", "rope_parameters"])
def test_bagel_checks_effective_rotary_config(case, key):
    config, _ = case
    path = Path(config.base_model) / "llm_config.json"
    llm = read_json(path)
    for override in ({"rope_type": "default", "rope_theta": 3000}, {"type": "linear", "factor": 2.0}):
        write_json(path, llm | {key: override})
        with pytest.raises(ValueError, match=key):
            merge_model(config)
        assert not Path(config.target_dir).exists()

    write_json(path, llm | {key: {"rope_type": "default", "rope_theta": llm["rope_theta"]}})
    assert merge_model(config).output_dir == Path(config.target_dir)


@pytest.mark.parametrize(
    "fault", ["missing_rope", "malformed_llm", "mismatched_tie", "activation", "metadata", "transformer", "lora"]
)
def test_reject_invalid_bagel_contract(case, fault):
    config, trained = case
    base, actor = Path(config.base_model), Path(config.local_dir)
    root = read_json(base / "config.json")
    if fault == "missing_rope":
        del root["llm_config"]["rope_theta"]
        write_json(base / "llm_config.json", root["llm_config"])
    elif fault == "malformed_llm":
        root["llm_config"] = "invalid"
    elif fault == "activation":
        write_json(base / "llm_config.json", root["llm_config"] | {"hidden_act": "gelu"})
    elif fault == "mismatched_tie":
        write_json(base / "llm_config.json", root["llm_config"] | {"tie_word_embeddings": True})
    elif fault == "metadata":
        mapping = {k: p.name for p in base.glob("*.safetensors") for k in load_file(p)}
        write_json(base / "model.safetensors.index.json", {"metadata": [], "weight_map": mapping})
    elif fault == "transformer":
        config.output_format = "transformer"
    elif fault == "lora":
        trained["layers.0.self_attn.q_proj.lora_A.weight"] = torch.ones(1, 16)
        torch.save(trained, actor / "model_world_size_1_rank_0.pt")
        write_json(actor / "lora_train_meta.json", {})
    write_json(base / "config.json", root)
    with pytest.raises(ValueError, match="BAGEL"):
        merge_model(config)
    assert not Path(config.target_dir).exists()


@pytest.mark.parametrize(
    "fault",
    ["missing", "both_missing", "fused", "integer", "sft", "rope", "head", "vision", "ae", "misplaced", "stale_index"],
)
def test_reject_incomplete_or_incompatible_generation_export(case, fault):
    config, trained = case
    base, actor = Path(config.base_model), Path(config.local_dir)
    ema = load_file(base / "ema.safetensors")
    key = "layers.0.self_attn.q_proj.weight"
    if fault in {"missing", "both_missing"}:
        del trained[key]
        if fault == "both_missing":
            del ema["language_model.model." + key]
    elif fault == "misplaced":
        # Stripping the language prefix recreates a valid actor key, but native inference ignores it.
        ema["language_model.model.llm2vae.bias"] = ema.pop("llm2vae.bias")
    elif fault == "stale_index":
        write_json(base / "diffusion_pytorch_model.safetensors.index.json", {"weight_map": {"k": "stale.safetensors"}})
    elif fault == "fused":
        trained[key.replace("q_proj", "qkv_proj")] = trained.pop(key)
    elif fault == "integer":
        trained[key] = trained[key].to(torch.int8)
    elif fault == "sft":
        BagelSFTConfig(**read_json(actor / "huggingface" / "config.json")).save_pretrained(str(actor / "huggingface"))
    elif fault == "rope":
        path = base / "llm_config.json"
        write_json(path, read_json(path) | {"rope_theta": 10000})
    elif fault == "head":
        del ema["language_model.lm_head.weight"]
    elif fault == "vision":
        ema = {k: v for k, v in ema.items() if not k.startswith("vit_model.")}
    elif fault == "ae":
        (base / "ae.safetensors").unlink()
    if fault in {"both_missing", "head", "vision", "misplaced"}:
        save_file(ema, base / "changed.safetensors")
        (base / "changed.safetensors").replace(base / "ema.safetensors")
    torch.save(trained, actor / "model_world_size_1_rank_0.pt")
    with pytest.raises(ValueError, match="BAGEL|BagelForTraining|Incomplete transformer state"):
        merge_model(config)
    assert not Path(config.target_dir).exists()


@pytest.mark.parametrize("mode", ["transformer", "mixed", "fuse"])
def test_native_bagel_requires_full_pipeline_weights(case, mode):
    config, trained = case
    if mode == "transformer":
        config.output_format = "transformer"
    else:
        actor = Path(config.local_dir)
        trained["layers.0.self_attn.q_proj.lora_A.weight"] = torch.ones(1, 16)
        torch.save(trained, actor / "model_world_size_1_rank_0.pt")
        write_json(actor / "lora_train_meta.json", {})
        config.fuse_lora = mode == "fuse"
    with pytest.raises(ValueError, match="Native BAGEL"):
        merge_model(config)
    assert not Path(config.target_dir).exists()


def test_reject_adapter_on_later_rank(case):
    config, trained = case
    actor = Path(config.local_dir)
    write_json(actor / "fsdp_config.json", {"FSDP_version": 2, "world_size": 2})
    (actor / "model_world_size_1_rank_0.pt").rename(actor / "model_world_size_2_rank_0.pt")
    prefix = "layers.0.self_attn.q_proj"
    out_features, in_features = trained[f"{prefix}.weight"].shape
    trained[f"{prefix}.lora_A.weight"] = torch.ones(1, in_features)
    trained[f"{prefix}.lora_B.weight"] = torch.ones(out_features, 1)
    torch.save(trained, actor / "model_world_size_2_rank_1.pt")
    with pytest.raises(ValueError, match=r"LoRA.*rank_1"):
        merge_model(config)
    assert not Path(config.target_dir).exists()


def test_bagel_meta_schema_does_not_materialize_positions(case):
    config, trained = case
    with torch.device("meta"):
        model = BagelForTraining(BagelTrainingConfig.from_model_path(config.base_model))
    assert model.latent_pos_embed.pos_embed.is_meta
    assert model.latent_pos_embed.pos_embed.shape == trained["latent_pos_embed.pos_embed"].shape
