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
"""Publish complete, audited Diffusers transformers with unchanged base components."""

import os
import shutil
from collections.abc import Callable, Iterator, Mapping
from contextlib import closing, contextmanager
from functools import partial
from pathlib import Path

import torch
from safetensors.torch import load_file

from verl_omni.workers.engine.fsdp.utils.fsdp_utils import export_fsdp_lora_adapter

from .architectures import NATIVE_TRANSFORMERS
from .base_model_merger import BaseModelMerger, ExportPlan, MergeResult
from .diffusers_contract import (
    check_pipeline,
    keeps_fp32,
    portable_config,
    resolve_architecture,
    transformer_schema,
    weight_files_with_index,
)
from .fsdp_checkpoint import local_tensor, model_rank_files, read_weight, reconstruct_tensor
from .lora import LORA_METADATA_NAME, LoRAPlan, fuse_lora, plan_lora_fusion
from .models import bagel, minimax_h3
from .output_validation import validate_artifact
from .utils import (
    MANIFEST_NAME,
    detect_lora_checkpoint,
    extract_base_state_dict,
    fingerprint,
    inventory,
    publication_directory,
    read_json,
    tensor_spec,
    tree_files,
    weight_files,
    write_json,
    write_weights,
)

# Architectures published in a native layout, keyed by pipeline class name.
_NativeExportPlanner = Callable[["FSDPModelMerger", Path, Path, Path, Mapping | None], ExportPlan]
_NATIVE_EXPORTS: dict[str, _NativeExportPlanner] = {
    "BagelPipeline": bagel.plan_native_export,
    "MiniMaxH3Pipeline": minimax_h3.plan_native_export,
}

_DIFFUSION_CONFIG_MARKERS = frozenset(
    {
        "latents_dim",
        "audio_latents_dim",
        "rope_inv_freq_len",
        "adaln_out_features",
        "final_adaln_out_features",
        "patch_size",
        "num_refiner_layers",
        "ffn_hidden_size",
        "condition_model_type",
    }
)


def _lora_task_type_from_actor_config(actor_config: Mapping) -> str | None:
    """Classify LoRA task type without misreading VeOmni native diffusion metadata."""
    if "_class_name" in actor_config or "_diffusers_version" in actor_config:
        return None
    model_type = actor_config.get("model_type")
    if isinstance(model_type, str) and model_type:
        try:
            from transformers.models.auto.configuration_auto import CONFIG_MAPPING

            if model_type in CONFIG_MAPPING:
                return "CAUSAL_LM"
        except ImportError:
            pass
    architectures = actor_config.get("architectures") or ()
    if isinstance(architectures, str):
        architectures = (architectures,)
    native_classes = frozenset(NATIVE_TRANSFORMERS.values())
    if model_type in native_classes or any(isinstance(name, str) and name in native_classes for name in architectures):
        return None
    if any(
        isinstance(name, str) and name.endswith(("ForCausalLM", "ForConditionalGeneration")) for name in architectures
    ):
        return "CAUSAL_LM"
    if any(key in actor_config for key in _DIFFUSION_CONFIG_MARKERS):
        return None
    if not isinstance(model_type, str) or not model_type:
        raise ValueError("Cannot determine LoRA task_type: actor config has no model_type or architectures")
    return "CAUSAL_LM"


def _strip_dit_prefix(state: Mapping[str, torch.Tensor]) -> Mapping[str, torch.Tensor]:
    """Map VeOmni's ``dit.`` wrapper prefix back onto the canonical transformer schema."""
    if state and all(key.startswith("dit.") for key in state):
        stripped = {key.removeprefix("dit."): value for key, value in state.items()}
        if len(stripped) == len(state):
            return stripped
    return state


class FSDPModelMerger(BaseModelMerger):
    """Recover FSDP checkpoints and publish Diffusers or native-layout artifacts."""

    # Manifest record of the most recent LoRA fusion, set while rank files are open.
    lora_fusion: dict | None = None

    @contextmanager
    def _rank_states(
        self,
        expected_shapes: Mapping[str, tuple[int, ...]],
        lora_metadata: Mapping | None = None,
        *,
        allow_lora: bool = True,
    ):
        states = []
        try:
            for path in model_rank_files(Path(self.config.local_dir)):
                # Pickle is explicitly trusted by ModelMergerConfig. Do not silently fall back
                # to eager loading if mmap or this installed torch's decoder is unsupported.
                state = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
                if not isinstance(state, Mapping) or not all(isinstance(key, str) for key in state):
                    raise ValueError("Expected a flat state dict in each model rank file")
                has_lora = lora_metadata is not None or any("lora_" in key for key in state)
                if has_lora and not allow_lora:
                    raise ValueError(f"Unexpected LoRA weights in {path.name}")
                if lora_metadata is not None:
                    normalized = {}
                    for key, value in state.items():
                        name = key.replace("_fsdp_wrapped_module.", "").removeprefix("base_model.model.")
                        if name in normalized:
                            raise ValueError(f"Ambiguous LoRA checkpoint tensor: {name}")
                        normalized[name] = value
                    state = normalized
                elif has_lora:
                    state = extract_base_state_dict(state)
                state = _strip_dit_prefix(state)
                if states and set(state) != set(states[0]):
                    raise ValueError("Model rank files disagree on tensor names")
                states.append(state)
            keys = set(states[0])
            plan = None
            if lora_metadata is not None:
                shapes = {key: tuple(value.shape) for key, value in states[0].items()}
                plan = plan_lora_fusion(shapes, expected_shapes, lora_metadata, self.config.adapter_name)
            elif any("lora_" in key or ".base_layer." in key for key in keys):
                raise ValueError(f"Adapter-bearing checkpoints require {LORA_METADATA_NAME}")
            elif keys != set(expected_shapes):
                raise ValueError(
                    f"Incomplete transformer state: missing={sorted(set(expected_shapes) - keys)[:8]}, "
                    f"unexpected={sorted(keys - set(expected_shapes))[:8]}"
                )
            self.lora_fusion = plan.record if plan is not None else None
            yield states, plan
        finally:
            states.clear()

    @staticmethod
    def _merged_tensor(states, key: str, shape: tuple[int, ...]) -> torch.Tensor:
        try:
            return reconstruct_tensor([state[key] for state in states], shape)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Cannot reconstruct {key}: {exc}") from exc

    def _schema_tensor(
        self,
        states,
        plan: LoRAPlan | None,
        key: str,
        shape: tuple[int, ...],
        base_mapping: Mapping[str, Path] | None,
    ) -> torch.Tensor:
        """Return one complete schema tensor, folding the selected LoRA update into its base weight."""
        if plan is None:
            return self._merged_tensor(states, key, shape)
        if plan.sources:
            value = self._merged_tensor(states, plan.sources[key], shape)
        else:
            # LoRA-only checkpoint: frozen base weights come from the validated base transformer.
            value = local_tensor(read_weight(base_mapping, key))
        if key not in plan.updates:
            return value
        lora_a, lora_b = (self._merged_tensor(states, name, plan.shapes[name]) for name in plan.updates[key])
        return fuse_lora(value, lora_a, lora_b, plan.scaling)

    @contextmanager
    def schema_tensors(
        self,
        expected_shapes: Mapping[str, tuple[int, ...]],
        lora_metadata: Mapping | None = None,
        base_mapping: Mapping[str, Path] | None = None,
        *,
        allow_lora: bool = True,
    ) -> Iterator[tuple[Callable[[str], torch.Tensor], LoRAPlan | None]]:
        """Yield ``(tensor_for, lora_plan)`` while the rank files stay mmapped."""
        with self._rank_states(expected_shapes, lora_metadata, allow_lora=allow_lora) as (states, plan):
            yield (lambda name: self._schema_tensor(states, plan, name, expected_shapes[name], base_mapping)), plan

    def iter_merged_weights(
        self,
        expected_shapes: Mapping[str, tuple[int, ...]],
        lora_metadata: Mapping | None = None,
        base_mapping: Mapping[str, Path] | None = None,
        *,
        allow_lora: bool = True,
    ) -> Iterator[tuple[str, torch.Tensor]]:
        """Mmap rank files and yield complete schema-checked weights without initializing distributed."""
        with self.schema_tensors(expected_shapes, lora_metadata, base_mapping, allow_lora=allow_lora) as (
            tensor_for,
            _,
        ):
            for key in sorted(expected_shapes):
                yield key, tensor_for(key)

    def _plan_diffusers_export(
        self,
        base: Path,
        model_root: Path,
        source_config_path: Path,
        architecture: str,
        component: str,
        pipeline_output: bool,
        lora_metadata: Mapping | None,
    ) -> ExportPlan:
        """Plan a standard Diffusers transformer or pipeline publication."""
        if pipeline_output:
            check_pipeline(base, architecture, component)
        source_shapes, keep_fp32 = transformer_schema(model_root, source_config_path, architecture)
        base_mapping = weight_files(model_root)
        return ExportPlan(
            artifact_type="diffusers_pipeline" if pipeline_output else "diffusers_transformer",
            weights_name=None,
            trained_weight_files=weight_files_with_index(model_root, base_mapping),
            fp32_keys=frozenset(key for key in source_shapes if keeps_fp32(key, keep_fp32)),
            weights=self.iter_merged_weights(source_shapes, lora_metadata, base_mapping),
        )

    def save_lora_adapter(self, target: Path) -> None:
        """Export the selected adapter using checkpoint LoRA metadata."""
        export_fsdp_lora_adapter(
            self.config.local_dir,
            target,
            self.config.base_model,
            adapter_name=self.config.adapter_name,
            strip_dit_prefix=True,
        )
        # verl defaults missing task types to CAUSAL_LM when saving checkpoint metadata. That is
        # only right for omni actors, whose saved HF config is a transformers config.
        adapter_config = read_json(target / "adapter_config.json")
        actor_config_path = Path(self.config.hf_model_config_path) / "config.json"
        if not actor_config_path.is_file():
            raise FileNotFoundError(actor_config_path)
        actor_config = read_json(actor_config_path)
        adapter_config["task_type"] = _lora_task_type_from_actor_config(actor_config)
        write_json(target / "adapter_config.json", adapter_config)
        weights = load_file(target / "adapter_model.safetensors")
        manifest = {
            "schema_version": 1,
            "artifact_type": "peft_adapter",
            "architecture": "peft",
            "backend": "fsdp",
            "trained_components": ["transformer"],
            "tensor_directory": ".",
            "adapter_name": self.config.adapter_name,
            "weight_layout": "peft",
            "task_type": adapter_config["task_type"],
            "files": inventory(target, tree_files(target)),
            "tensors": {key: tensor_spec(value) for key, value in weights.items()},
        }
        write_json(target / MANIFEST_NAME, manifest)
        validate_artifact(target)

    def _validated_test_artifact(self) -> dict:
        if not self.config.test_hf_dir:
            raise ValueError("test operation requires test_hf_dir")
        return validate_artifact(self.config.test_hf_dir)

    def _require_merge_inputs(self) -> None:
        if not self.config.local_dir or not self.config.base_model or not self.config.target_dir:
            raise ValueError("merge operation requires local_dir, base_model and target_dir")
        if not self.config.hf_model_config_path:
            raise ValueError("merge operation requires hf_model_config_path")

    def _checked_checkpoint(self) -> tuple[Path, list[Path], bool, bool]:
        source = Path(self.config.local_dir).resolve(strict=True)
        rank_paths = model_rank_files(source)
        has_lora, lora_only = detect_lora_checkpoint(rank_paths[0])
        if self.config.fuse_lora and not has_lora:
            raise ValueError("--fuse-lora requires a LoRA checkpoint")
        return source, rank_paths, has_lora, lora_only

    def _publish_lora_only(self) -> MergeResult:
        target = Path(self.config.target_dir).resolve()
        with publication_directory(target) as staging:
            self.save_lora_adapter(staging / "lora_adapter")
        self.upload_to_huggingface(target)
        return MergeResult(target / "lora_adapter", target / "lora_adapter" / MANIFEST_NAME)

    def _resolve_export_roots(self, source: Path) -> tuple[Path, Path, Path]:
        base = Path(self.config.base_model).resolve(strict=True)
        source_config_path = Path(self.config.hf_model_config_path).resolve(strict=True) / "config.json"
        if not source_config_path.is_file():
            raise FileNotFoundError(source_config_path)
        raw_target = Path(self.config.target_dir)
        if os.path.lexists(raw_target):
            raise FileExistsError(raw_target)
        target = raw_target.resolve()
        if not target.parent.is_dir():
            raise ValueError("Output parent directory must already exist")
        roots = (source, base, target)
        for i, left in enumerate(roots):
            for right in roots[i + 1 :]:
                if left.is_relative_to(right) or right.is_relative_to(left):
                    raise ValueError("Source, base and target directories must not overlap")
        config_root = source_config_path.parent
        if source_config_path.is_relative_to(base):
            raise ValueError("Actor hf_model_config_path must not come from the base model")
        if target.is_relative_to(config_root) or config_root.is_relative_to(target):
            raise ValueError("Actor config and target directories must not overlap")
        if (source / "merge_source.json").exists():
            raise ValueError("Save-time merge_source schemas are not supported by this initial exporter")
        return base, source_config_path, target

    def _resolve_publish_target(
        self, base: Path, has_lora: bool
    ) -> tuple[str, Path, dict | None, bool, Path, dict, str, _NativeExportPlanner | None]:
        index_path = base / "model_index.json"
        index = read_json(index_path) if index_path.is_file() else None
        pipeline_output = self.config.output_format == "pipeline"
        component = "transformer"
        model_root = base / component if index is not None else base
        if model_root.is_symlink():
            raise ValueError("Component directory symlinks are unsupported")
        config_path = model_root / "config.json"
        if pipeline_output and index is None:
            component_config = read_json(config_path) if config_path.is_file() else {}
        else:
            component_config = read_json(config_path)
        if index is None and component_config.get("model_type") == "bagel":
            if not pipeline_output or has_lora:
                raise ValueError("Native BAGEL publishing requires a full generation actor and pipeline output")
            component, architecture = "BagelForTraining", "BagelPipeline"
        else:
            if pipeline_output and index is None:
                raise ValueError("Pipeline export requires a complete base pipeline; use output_format=transformer")
            architecture = resolve_architecture(index, component_config)
        native_plan = _NATIVE_EXPORTS.get(architecture)
        if native_plan is not None and index is not None and not pipeline_output:
            raise ValueError(
                f"Standalone {architecture} export requires a canonical Diffusers transformer "
                "base, not a native pipeline"
            )
        return component, index_path, index, pipeline_output, model_root, component_config, architecture, native_plan

    def _collect_inventories(
        self,
        base: Path,
        model_root: Path,
        source: Path,
        source_files: list[Path],
        source_config_path: Path,
        index: dict | None,
        index_path: Path,
        pipeline_output: bool,
    ) -> tuple[list[Path], dict, dict, dict]:
        if pipeline_output:
            base_files = tree_files(base)
            if any(path.suffix == ".py" for path in base_files) and not self.config.trust_remote_code:
                raise ValueError(
                    "Pipeline contains Python assets; pass --trust-remote-code for this audited local base"
                )
        else:
            base_files = sorted(set(weight_files(model_root).values()) | {model_root / "config.json"})
            if index is not None:
                base_files.append(index_path)
        source_inventory = inventory(source, source_files)
        source_config_inventory = inventory(source_config_path.parent, [source_config_path])
        base_inventory = inventory(base, base_files)
        return base_files, source_inventory, source_config_inventory, base_inventory

    def _casting_weights(self, plan: ExportPlan) -> Callable[[], Iterator[tuple[str, torch.Tensor]]]:
        dtype = None if self.config.dtype == "preserve" else getattr(torch, self.config.dtype)

        def weights():
            with closing(plan.weights):
                for key, value in plan.weights:
                    if dtype is not None and value.is_floating_point():
                        effective_dtype = torch.float32 if key in plan.fp32_keys else dtype
                        value = value.to(effective_dtype)
                        if not torch.isfinite(value).all():
                            raise ValueError(f"Requested cast produced non-finite weights: {key}")
                    yield key, value

        return weights

    def _copy_base_assets(
        self,
        staging: Path,
        plan: ExportPlan,
        base: Path,
        base_files: list[Path],
        pipeline_output: bool,
        model_root: Path,
        base_inventory: dict,
    ) -> tuple[list[str], dict]:
        rewritten = []
        copy_files = base_files if pipeline_output else [model_root / "config.json"]
        copied = {}
        for path in copy_files:
            relative = path.relative_to(base) if pipeline_output else Path("config.json")
            if pipeline_output and path in plan.trained_weight_files:
                continue
            copied[relative.as_posix()] = base_inventory[path.relative_to(base).as_posix()]
            destination = staging / relative
            if destination.exists():
                raise ValueError(f"Output path collision: {relative}")
            destination.parent.mkdir(parents=True, exist_ok=True)
            if path.suffix == ".json" and ("config" in path.name or path.name == "model_index.json"):
                original = read_json(path)
                portable = portable_config(original)
                if portable != original:
                    write_json(destination, portable)
                    rewritten.append(relative.as_posix())
                    continue
            shutil.copyfile(path, destination)
        return rewritten, copied

    def _verify_copied_assets(self, staging: Path, copied: dict, rewritten: list[str]) -> dict:
        output_inventory = inventory(staging, tree_files(staging))
        for name, digest in copied.items():
            if name not in rewritten and output_inventory.get(name) != digest:
                raise ValueError(f"Copied base asset verification failed: {name}")
        return output_inventory

    def _verify_inputs_unchanged(
        self,
        *,
        source: Path,
        source_files: list[Path],
        source_inventory: dict,
        source_config_path: Path,
        source_config_inventory: dict,
        base: Path,
        base_inventory: dict,
        base_files: list[Path],
        pipeline_output: bool,
        model_root: Path,
        component_config: dict,
        index: dict | None,
        index_path: Path,
        rank_paths: list[Path],
    ) -> None:
        if (
            inventory(source, source_files) != source_inventory
            or inventory(source_config_path.parent, [source_config_path]) != source_config_inventory
            or inventory(base, tree_files(base) if pipeline_output else base_files) != base_inventory
            or read_json(model_root / "config.json") != component_config
            or (index is not None and read_json(index_path) != index)
        ):
            raise ValueError("Source/base inputs changed during export")
        if model_rank_files(source) != rank_paths:
            raise ValueError("Model rank inventory changed during export")

    def _write_manifest(
        self,
        *,
        staging: Path,
        plan: ExportPlan,
        architecture: str,
        component: str,
        tensor_directory: str,
        specs: dict,
        source_inventory: dict,
        source_config_inventory: dict,
        base_inventory: dict,
        rewritten: list[str],
        output_inventory: dict,
    ) -> None:
        import diffusers

        artifact_type = plan.artifact_type
        manifest = {
            "schema_version": 1,
            "artifact_type": artifact_type,
            "architecture": architecture,
            "backend": "fsdp",
            "trained_components": [component],
            "tensor_directory": tensor_directory,
            "dtype": self.config.dtype,
            "max_shard_size_bytes": self.config.max_shard_size,
            "source_fingerprint": fingerprint(
                source_inventory | {"huggingface/config.json": next(iter(source_config_inventory.values()))}
            ),
            "base_fingerprint": fingerprint(base_inventory),
            "source_files": source_inventory,
            "source_model_config": {
                "sha256": next(iter(source_config_inventory.values())),
                "logical_path": "huggingface/config.json",
            },
            "base_files": base_inventory,
            "files": output_inventory,
            "tensors": specs,
            "config_transform": {"id": "remove_location_metadata_v1", "files": rewritten},
            "producer": {"torch": torch.__version__, "diffusers": diffusers.__version__, "training": "unknown"},
            "verification": {
                "structure": "passed",
                "source_round_trip": "passed",
                "artifact_round_trip": "passed",
                "integrity": "passed",
                "runtime": "not_run",
            },
        }
        if self.lora_fusion is not None:
            manifest["lora_fusion"] = self.lora_fusion
        write_json(staging / MANIFEST_NAME, manifest)
        validate_artifact(staging)

    def merge_and_save(self) -> MergeResult | dict:
        if self.config.operation == "test":
            return self._validated_test_artifact()
        self._require_merge_inputs()
        source, rank_paths, has_lora, lora_only = self._checked_checkpoint()
        if lora_only and not self.config.fuse_lora:
            return self._publish_lora_only()
        base, source_config_path, target = self._resolve_export_roots(source)
        lora_metadata_path = source / LORA_METADATA_NAME
        lora_metadata = read_json(lora_metadata_path) if self.config.fuse_lora else None
        source_files = rank_paths + [source / "fsdp_config.json"]
        if has_lora:
            source_files.append(lora_metadata_path)
        component, index_path, index, pipeline_output, model_root, component_config, architecture, native_plan = (
            self._resolve_publish_target(base, has_lora)
        )
        base_files, source_inventory, source_config_inventory, base_inventory = self._collect_inventories(
            base, model_root, source, source_files, source_config_path, index, index_path, pipeline_output
        )
        plan = (
            native_plan(self, base, model_root, source_config_path, lora_metadata)
            if native_plan is not None and pipeline_output
            else self._plan_diffusers_export(
                base, model_root, source_config_path, architecture, component, pipeline_output, lora_metadata
            )
        )
        weights = self._casting_weights(plan)
        with publication_directory(target) as staging:
            tensor_directory = component if pipeline_output and index is not None else "."
            writer = plan.writer or partial(write_weights, weights_name=plan.weights_name)
            with closing(weights()) as tensors:
                specs = writer(staging / tensor_directory, tensors, self.config.max_shard_size)
            rewritten, copied = self._copy_base_assets(
                staging, plan, base, base_files, pipeline_output, model_root, base_inventory
            )
            if has_lora and not self.config.fuse_lora:
                self.save_lora_adapter(staging / "lora_adapter")
            output_inventory = self._verify_copied_assets(staging, copied, rewritten)
            self._verify_inputs_unchanged(
                source=source,
                source_files=source_files,
                source_inventory=source_inventory,
                source_config_path=source_config_path,
                source_config_inventory=source_config_inventory,
                base=base,
                base_inventory=base_inventory,
                base_files=base_files,
                pipeline_output=pipeline_output,
                model_root=model_root,
                component_config=component_config,
                index=index,
                index_path=index_path,
                rank_paths=rank_paths,
            )
            self._write_manifest(
                staging=staging,
                plan=plan,
                architecture=architecture,
                component=component,
                tensor_directory=tensor_directory,
                specs=specs,
                source_inventory=source_inventory,
                source_config_inventory=source_config_inventory,
                base_inventory=base_inventory,
                rewritten=rewritten,
                output_inventory=output_inventory,
            )
        result = MergeResult(target, target / MANIFEST_NAME)
        self.upload_to_huggingface(result.output_dir)
        return result
