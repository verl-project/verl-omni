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

"""Fixed single-rank SD3.5 Medium replay inputs and expected optimizer coverage."""

import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PROMPTS = (
    "A single red sailboat on a calm blue lake at sunrise, soft watercolor painting",
    "An orange tabby cat in a lush greenhouse surrounded by ferns and orchids, detailed photograph",
)
ROWS = [[0, prompt, session, 0] for prompt in range(len(PROMPTS)) for session in range(2)]
_SELF = ("to_q", "to_k", "to_v", "to_out.0")
_JOINT = (*_SELF, "add_q_proj", "add_k_proj", "add_v_proj", "to_add_out")


def overrides() -> list[str]:
    """Return the shared recipe, excluding model, data and per-process output paths."""
    template = (
        "{% for message in messages %}{% if message['role'] == 'user' %}{{ message['content'] }}{% endif %}{% endfor %}"
    )
    return [
        "data.train_batch_size=2",
        "data.val_max_samples=2",
        "data.max_prompt_length=512",
        "data.truncation=error",
        "data.shuffle=false",
        "data.dataloader_num_workers=0",
        "data.seed=42",
        "actor_rollout_ref.model.algorithm=flow_grpo",
        "actor_rollout_ref.model.trajectory_fields.required=[all_latents,prompt_embeds,pooled_prompt_embeds]",
        "actor_rollout_ref.model.trajectory_fields.optional=[prompt_embeds_mask,negative_prompt_embeds,"
        "negative_prompt_embeds_mask,negative_pooled_prompt_embeds,latents_clean]",
        f"actor_rollout_ref.model.custom_chat_template={json.dumps(template)}",
        "actor_rollout_ref.model.extra_tokenizers={clip: {path: tokenizer, max_length: 77}, "
        "t5: {path: tokenizer_3, max_length: 256}}",
        "actor_rollout_ref.model.attn_backend=native",
        "actor_rollout_ref.model.lora_rank=32",
        "actor_rollout_ref.model.lora_alpha=64",
        f"actor_rollout_ref.model.target_modules={json.dumps(_JOINT)}",
        "actor_rollout_ref.actor.diffusion_loss.clip_ratio=1e-5",
        "actor_rollout_ref.actor.optim.lr=1e-4",
        "actor_rollout_ref.actor.optim.weight_decay=0.0001",
        "actor_rollout_ref.actor.ppo_mini_batch_size=2",
        "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1",
        "actor_rollout_ref.actor.use_kl_loss=false",
        "actor_rollout_ref.actor.kl_loss_coef=0.0",
        "actor_rollout_ref.actor.fsdp_config.param_offload=true",
        "actor_rollout_ref.actor.fsdp_config.optimizer_offload=false",
        "actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16",
        "actor_rollout_ref.actor.strategy=fsdp2",
        "actor_rollout_ref.actor.use_no_sync_for_gradient_accumulation=true",
        "actor_rollout_ref.rollout.rollout_attn_backend=TORCH_SDPA",
        "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1",
        "actor_rollout_ref.rollout.tensor_model_parallel_size=1",
        "actor_rollout_ref.rollout.name=vllm_omni",
        "actor_rollout_ref.rollout.n=2",
        "actor_rollout_ref.rollout.seed=42",
        "actor_rollout_ref.rollout.agent.num_workers=1",
        "actor_rollout_ref.rollout.load_format=safetensors",
        "actor_rollout_ref.rollout.pipeline.height=384",
        "actor_rollout_ref.rollout.pipeline.width=384",
        "actor_rollout_ref.rollout.pipeline.num_inference_steps=10",
        "actor_rollout_ref.rollout.pipeline.guidance_scale=1.0",
        "actor_rollout_ref.rollout.pipeline.max_sequence_length=256",
        "actor_rollout_ref.rollout.max_prompt_embed_length=333",
        "actor_rollout_ref.rollout.algo.noise_level=0.8",
        "actor_rollout_ref.rollout.algo.sde_type=cps",
        "actor_rollout_ref.rollout.algo.sde_window_size=3",
        "actor_rollout_ref.rollout.algo.sde_window_range=[0,5]",
        "actor_rollout_ref.rollout.algo.sde_window_seed=42",
        "+actor_rollout_ref.rollout.engine_kwargs.vllm_omni.max_num_seqs=1",
        "actor_rollout_ref.rollout.max_num_seqs=1",
        "actor_rollout_ref.rollout.step_execution=false",
        "actor_rollout_ref.rollout.calculate_log_probs=true",
        "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1",
        "reward.num_workers=1",
        "reward.reward_model.enable=false",
        "reward.custom_reward_function.path=pkg://verl_omni.utils.reward_score",
        "reward.custom_reward_function.name=default_compute_score_image",
        "trainer.logger=[console]",
        "trainer.determinism.enable=true",
        "trainer.determinism.seed=42",
        "trainer.determinism.strict_actor=true",
        "trainer.val_before_train=false",
        "trainer.test_freq=-1",
        "trainer.resume_mode=disable",
        "trainer.nnodes=1",
        "trainer.n_gpus_per_node=1",
        "trainer.save_freq=-1",
        "trainer.total_epochs=1",
        "trainer.total_training_steps=1",
        "trainer.rollout_data_save_freq=1",
        "trainer.rollout_data_max_samples=null",
        "trainer.use_v1=true",
        "trainer.v1.trainer_mode=sync",
        "ray_kwargs.ray_init.num_cpus=14",
        "+ray_kwargs.ray_init.include_dashboard=false",
        "+ray_kwargs.ray_init.object_store_memory=4294967296",
        "+ray_kwargs.ray_init.address=local",
        "transfer_queue.backend.SimpleStorage.num_data_storage_units=1",
        "+ray_kwargs.ray_init.runtime_env.worker_process_setup_hook="
        "verl_omni.tools.step1_training_capture.install_step1_capture",
    ]


def _fields() -> dict:
    params = {}
    for block in range(24):
        # Medium adds self-attention in the first 13 blocks and drops the final context projection.
        for attention, modules in (("attn", _JOINT), ("attn2", _SELF if block < 13 else ())):
            for module in modules:
                if block == 23 and module == "to_add_out":
                    continue
                for side, shape in (("A", [32, 1536]), ("B", [1536, 32])):
                    key = f"transformer_blocks.{block}.{attention}.{module}.lora_{side}.default.weight"
                    params[key] = {"dtype": "bfloat16", "shape": shape}
    steps = {"dtype": "float32", "shape": [3]}
    reductions = {name: {**steps, "scope": "row"} for name in ("sample_level_rewards", "advantages", "returns")}
    reductions.update({f"critic/rewards/{stat}": {"dtype": "float64", "shape": []} for stat in ("mean", "min", "max")})
    return {
        "rewards": {"rm_scores": {"dtype": "float32", "shape": [1]}},
        "reductions": reductions,
        "trajectories": {
            "all_latents": {"dtype": "float32", "shape": [4, 16, 48, 48]},
            "all_timesteps": steps,
            "rollout_log_probs": steps,
            "old_log_probs": steps,
        },
        "gradients": params,
        "parameters": params,
    }


def _updates():
    return [[{"rows": [row], "timesteps": [0, 1, 2]} for row in ROWS]]


def check_fixture(artifacts: dict, training: dict) -> None:
    """Check current coverage independently of the archive's self-consistent config ID."""
    rows = [p["position"] + slot for p in artifacts["prompts"] for slot in p["slots"]]
    if artifacts["step"] != 1 or rows != ROWS or training["model_step"] != 0:
        raise ValueError("fixture does not cover the current step and sample slots")
    if training["fields"] != _fields() or training["updates"] != _updates():
        raise ValueError("fixture does not match the current tensor inventory and actor schedule")


def expected_config() -> dict:
    """Parse the launcher arguments with Hydra and pin critical inherited defaults."""
    from hydra.core.override_parser.overrides_parser import OverridesParser

    expected = {o.key_or_group: o.value() for o in OverridesParser.create().parse_overrides(overrides())}
    return {
        **expected,
        "trainer.device": "cuda",
        "trainer.reuse_proximal_anchor": False,
        "data.reward_fn_key": "data_source",
        "reward.reward_functions": {},
        "trainer.v1.worker_side_trajectory": False,
        "algorithm.trainer_type": "policy_gradient",
        "algorithm.adv_estimator": "flow_grpo",
        "actor_rollout_ref.actor.diffusion_loss.loss_mode": "flow_grpo",
        "actor_rollout_ref.actor.ppo_epochs": 1,
        "actor_rollout_ref.actor.shuffle": False,
        "actor_rollout_ref.actor.use_distill_loss": False,
        "actor_rollout_ref.actor.fsdp_config.seed": 42,
        "actor_rollout_ref.actor.fsdp_config.dtype": "bfloat16",
        "actor_rollout_ref.actor.fsdp_config.ulysses_sequence_parallel_size": 1,
        "actor_rollout_ref.rollout.dtype": "bfloat16",
    }


def _tree_digest(root: Path, paths: list[Path], cache: dict | None = None) -> str:
    def content(path):
        blob = path.resolve(strict=True)
        stat = blob.stat()
        key = (blob, stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        if cache is not None and key in cache:
            return cache[key]
        with blob.open("rb") as stream:
            value = hashlib.file_digest(stream, "sha256").digest()
        # A revision-shaped directory alone does not make local files immutable.
        if cache is not None and blob.parent == root.parent.parent / "blobs" and blob.name == value.hex():
            cache[key] = value
        return value

    digest = hashlib.sha256()
    ordered = sorted(paths)
    with ThreadPoolExecutor(max_workers=6) as pool:
        for path, value in zip(ordered, pool.map(content, ordered), strict=True):
            digest.update(path.relative_to(root).as_posix().encode() + b"\0" + value)
    return digest.hexdigest()


def _component_files(directory: Path, ancestors=()):
    target = directory.resolve(strict=True)
    if target in ancestors:
        raise ValueError(f"model symlink cycle at {directory}")
    for path in directory.iterdir():
        if path.name == ".cache":
            continue
        if path.is_symlink():
            path.resolve(strict=True)
        if path.is_dir():
            yield from _component_files(path, (*ancestors, target))
        elif path.suffix in {".safetensors", ".bin", ".json", ".model", ".jinja"} or path.name in {
            "merges.txt",
            "vocab.txt",
        }:
            if not path.is_file():
                raise ValueError(f"invalid model file: {path}")
            yield path


def _model_digest(model: Path, cache: dict | None = None) -> str:
    index = json.loads((model / "model_index.json").read_bytes())
    config = json.loads((model / "transformer/config.json").read_bytes())
    medium = {
        "num_layers": 24,
        "num_attention_heads": 24,
        "attention_head_dim": 64,
        "dual_attention_layers": list(range(13)),
        "qk_norm": "rms_norm",
    }
    if index.get("_class_name") != "StableDiffusion3Pipeline" or any(config.get(k) != v for k, v in medium.items()):
        raise ValueError("expected an SD3.5 Medium Diffusers checkpoint")
    files = [model / "model_index.json"]
    for component, spec in index.items():
        if isinstance(spec, list) and spec and spec[0] and not component.startswith("_"):
            if component != Path(component).name or component in {".", ".."}:
                raise ValueError("invalid model component")
            files.extend(_component_files(model / component))
    if not any(p.parent.name == "transformer" and p.suffix == ".safetensors" for p in files):
        raise ValueError("missing SD3.5 transformer weights")
    snapshot = model.parent.name == "snapshots" and re.fullmatch("[a-f0-9]{40}", model.name)
    return _tree_digest(model, files, cache if snapshot else None)


_PACKAGES = (
    "torch",
    "verl",
    "vllm",
    "vllm-omni",
    "ray",
    "peft",
    "diffusers",
    "transformers",
    "tensordict",
    "TransferQueue",
)


def runtime() -> dict:
    """Observe the local single-device environment and content identities before each launch."""
    import importlib.metadata

    import torch

    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise ValueError("expected one visible BF16-capable GPU")
    device = torch.cuda.get_device_properties(0)
    source = Path(__file__).resolve().parents[2]
    files = [p for p in (source / "verl_omni").rglob("*") if p.suffix in {".py", ".yaml"}]
    files.extend(Path(__file__).resolve().parent.glob("*.py"))
    versions = {name: importlib.metadata.version(name) for name in _PACKAGES}
    for name in ("verl", "vllm-omni"):
        direct = importlib.metadata.distribution(name).read_text("direct_url.json")
        revision = json.loads(direct or "{}").get("vcs_info", {}).get("commit_id")
        if revision:
            versions[name] += "@" + revision
    return {
        "gpu": device.name,
        "uuid": str(device.uuid),
        "visible_devices": torch.cuda.device_count(),
        "cuda": torch.version.cuda,
        "packages": versions,
        "source_sha256": _tree_digest(source, files),
    }


def check_runtime(observed: dict) -> None:
    """Reject partial or unsupported machine records before comparing the two environments."""
    if type(observed["visible_devices"]) is not int or observed["visible_devices"] != 1:
        raise ValueError("expected one visible GPU")
    values = [observed[k] for k in ("gpu", "uuid", "cuda")] + [observed["packages"][k] for k in _PACKAGES]
    if not all(isinstance(x, str) and x.strip() and x != "None" for x in values):
        raise ValueError("missing GPU or package identity")
    for key in ("model_sha256", "source_sha256"):
        if not re.fullmatch("[0-9a-f]{64}", observed[key]):
            raise ValueError(f"invalid {key}")


def fixtures(tokenizer) -> tuple[dict, dict]:
    """Derive both manifests from the planned tokens before launching either job."""
    prompts, identities = [], []
    for i, text in enumerate(PROMPTS):
        ids = tokenizer.encode(text, add_special_tokens=False)
        padded = ids + [tokenizer.pad_token_id] * (512 - len(ids))
        digest = hashlib.sha256(json.dumps(padded, separators=(",", ":")).encode()).hexdigest()
        decoded = tokenizer.decode(padded, skip_special_tokens=True)
        prompts.append({"position": [0, i], "input": decoded, "slots": [r[2:] for r in ROWS if r[1] == i]})
        identities.append({"position": [0, i], "input_id": f"sha256:{digest}"})
    artifacts = {"step": 1, "prompts": prompts}
    training = {
        "version": 1,
        "model_step": 0,
        "prompts": identities,
        "fields": _fields(),
        "updates": _updates(),
    }
    training["config_id"] = config_id(artifacts, training)
    return artifacts, training


def config_id(artifacts: dict, training: dict, *, legacy: bool = False) -> str:
    """Bind the expected coverage and recipe to the ID recorded by the actor job."""
    spec = {k: v for k, v in training.items() if k != "config_id"}
    plan = [overrides(), artifacts, spec]
    if not legacy:
        plan.extend([2, PROMPTS, "jpeg_compressibility"])
    return hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()


def input_rows() -> list[dict]:
    """The ordered V1 prompts and reward routing for the fixed JPEG recipe."""
    return [
        {
            "data_source": "jpeg_compressibility",
            "prompt": [{"role": "user", "content": text}],
            "ability": "jpeg",
            "reward_model": {"style": "rule", "ground_truth": ""},
            "extra_info": {"index": i, "split": "train", "raw_prompt": text, "media_kind": "image"},
        }
        for i, text in enumerate(PROMPTS)
    ]


def check_inputs(data: bytes) -> None:
    """Verify the ordered rows independently of both job digests."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pq.ParquetFile(pa.BufferReader(data)).read()
    if not table.equals(pa.Table.from_pylist(input_rows())):
        raise ValueError("input parquet does not match the fixed JPEG prompts and reward recipe")


def prepare(root: Path, model: Path) -> str:
    """Write the input parquet and independent manifests to a fresh replay directory."""
    for path in (
        "tools/consistency_checking/compare_rollout_artifacts.py",
        "verl_omni/tools/step1_training_capture.py",
    ):
        if not (Path(__file__).resolve().parents[2] / path).is_file():
            raise FileNotFoundError(f"missing replay dependency: {path}")

    import pyarrow as pa
    import pyarrow.parquet as pq
    from transformers import CLIPTokenizer

    tokenizer = CLIPTokenizer.from_pretrained(model / "tokenizer", local_files_only=True)
    artifacts, training = fixtures(tokenizer)
    pq.write_table(pa.Table.from_pylist(input_rows()), root / "train.parquet")
    for name, fixture in (("artifacts", artifacts), ("training", training)):
        (root / f"{name}.json").write_text(json.dumps(fixture, indent=2) + "\n", encoding="utf-8")
    return training["config_id"]
