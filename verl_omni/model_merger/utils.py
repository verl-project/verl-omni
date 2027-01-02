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
"""Internal file, safetensors and publication utilities (not plugin interfaces)."""

import ctypes
import hashlib
import json
import os
import shutil
import sys
import tempfile
import traceback
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path, PurePosixPath

import torch
from safetensors import safe_open
from safetensors.torch import save_file

MANIFEST_NAME = "merge_manifest.json"
WEIGHTS_NAME = "diffusion_pytorch_model.safetensors"
INDEX_NAME = WEIGHTS_NAME + ".index.json"


def detect_lora_checkpoint(rank_path: Path) -> tuple[bool, bool]:
    """Return (has_lora, lora_only) after checking that LoRA metadata is present when needed."""
    state = torch.load(rank_path, map_location="cpu", weights_only=False, mmap=True)
    has_lora = any("lora_" in key for key in state)
    lora_only = has_lora and all("lora_" in key for key in state)
    if has_lora != (rank_path.parent / "lora_train_meta.json").is_file():
        raise ValueError("LoRA weights and lora_train_meta.json must both be present")
    return has_lora, lora_only


def extract_base_state_dict(state: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Select base weights and remove FSDP/PEFT wrappers without changing tensors."""
    return {
        key.replace("_fsdp_wrapped_module.", "").removeprefix("base_model.model.").replace(".base_layer.", "."): value
        for key, value in state.items()
        if "lora_" not in key
    }


def read_json(path: Path) -> dict:
    """Read a JSON object, rejecting duplicate keys instead of silently overriding them."""

    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"Duplicate JSON key: {key}")
            result[key] = value
        return result

    with path.open(encoding="utf-8") as stream:
        value = json.load(stream, object_pairs_hook=pairs)
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object in {path.name}")
    return value


def write_json(path: Path, value: dict) -> None:
    """Write deterministic portable metadata."""
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def relative_path(value: str) -> Path:
    """Reject noncanonical, absolute or traversing artifact paths."""
    if not isinstance(value, str) or not value or "\\" in value:
        raise ValueError("Invalid artifact path")
    path = PurePosixPath(value)
    if path.is_absolute() or any(part in (".", "..") for part in path.parts) or path.as_posix() != value:
        raise ValueError(f"Unsafe artifact path: {value}")
    return Path(value)


def sha256_file(path: Path) -> str:
    """Hash file contents without materializing complete model files."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint(files: dict[str, str]) -> str:
    """Fingerprint a sorted relative-path/checksum inventory."""
    return hashlib.sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def inventory(root: Path, paths: Iterable[Path]) -> dict[str, str]:
    """Compute relative-path hashes for an explicitly selected set of input files."""
    return {path.relative_to(root).as_posix(): sha256_file(path) for path in sorted(paths)}


def tree_files(root: Path) -> list[Path]:
    """List local assets, ignoring Hub/Git administration and rejecting directory symlinks."""
    files = []
    for path in root.rglob("*"):
        if any(part in (".git", ".cache") for part in path.relative_to(root).parts):
            continue
        if path.is_symlink() and path.is_dir():
            raise ValueError("Directory symlinks are unsupported; resolve a local pipeline snapshot first")
        if path.is_file():
            files.append(path)
        elif not path.is_dir():
            raise ValueError(f"Not a regular asset: {path.name}")
    return sorted(files)


@contextmanager
def publication_directory(target: Path) -> Iterator[Path]:
    """Publish owned sibling staging atomically without replacing any existing target."""
    # rename() can replace an empty directory created by a non-cooperating writer.
    # RENAME_NOREPLACE / RENAME_EXCL also close that race; the lock serializes cooperating exporters.
    libc = ctypes.CDLL(None, use_errno=True)
    rename = getattr(libc, "renameat2", None)
    if rename is not None:
        rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
        rename.restype = ctypes.c_int

        def publish(staging: Path) -> int:
            assert rename is not None
            return rename(-100, os.fsencode(staging), -100, os.fsencode(target), 1)

    else:
        rename_excl = getattr(libc, "renamex_np", None)
        if rename_excl is None:
            raise RuntimeError("Atomic no-replace publishing requires Linux renameat2 or macOS renamex_np")
        rename_excl.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
        rename_excl.restype = ctypes.c_int

        def publish(staging: Path) -> int:
            assert rename_excl is not None
            return rename_excl(os.fsencode(staging), os.fsencode(target), 0x4)  # RENAME_EXCL

    lock = target.parent / f".{target.name}.merge.lock"
    with lock.open("x"):
        staging = None
        try:
            if os.path.lexists(target):
                raise FileExistsError(target)
            staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.merge-", dir=target.parent))
            yield staging
            if publish(staging) != 0:
                error = ctypes.get_errno()
                raise OSError(error, os.strerror(error), str(target))
        finally:
            try:
                if staging is not None and staging.exists():
                    shutil.rmtree(staging)
            finally:
                lock.unlink()


def tensor_spec(tensor: torch.Tensor) -> dict:
    """Describe a tensor without embedding its values in JSON."""
    return {"shape": list(tensor.shape), "dtype": str(tensor.dtype).removeprefix("torch.")}


@contextmanager
def release_mapped_tensors_on_error() -> Iterator[None]:
    """Release writer and verifier traceback locals before NFS removes mapped files."""
    caller_error = sys.exception()
    try:
        yield
    except BaseException as error:
        # A wrapper may retain the actual I/O failure. Stop at any enclosing caller's handler.
        pending = [error]
        seen = {id(caller_error)}
        while pending:
            current = pending.pop()
            if id(current) in seen:
                continue
            seen.add(id(current))
            traceback.clear_frames(current.__traceback__)
            pending.extend(exc for exc in (current.__cause__, current.__context__) if exc is not None)
            if isinstance(current, BaseExceptionGroup):
                pending.extend(current.exceptions)
        raise


def verify_and_release_weights(path: Path, state: dict[str, torch.Tensor]) -> dict[str, dict]:
    """Verify the file against a private tensor buffer, consuming it as each tensor is checked."""
    specs = {}
    try:
        with safe_open(path, framework="pt", device="cpu") as archive:
            if set(archive.keys()) != state.keys():
                raise ValueError("Written tensor inventory differs from the planned shard")
            for key in list(state):
                value = state.pop(key)
                actual = archive.get_tensor(key)
                specs[key] = tensor_spec(actual)
                if specs[key] != tensor_spec(value) or not torch.equal(actual, value):
                    raise ValueError(f"Written artifact round-trip failed for {key}")
    finally:
        # Even a traceback must not keep files mapped when NFS removes the staging directory.
        actual = value = None
        state.clear()
    return specs


def write_weights(
    root: Path,
    weights: Iterable[tuple[str, torch.Tensor]],
    budget: int,
    *,
    weights_name: str | None = None,
) -> dict[str, dict]:
    """Write bounded safetensors shards and verify every reopened tensor against its source."""
    weights_name = weights_name or WEIGHTS_NAME
    root.mkdir(exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError("Weight output directory must be empty")
    shards: list[tuple[Path, list[str]]] = []
    pending: dict[str, torch.Tensor] = {}
    specs: dict[str, dict] = {}
    pending_bytes = total_bytes = 0

    def flush():
        if not pending:
            return
        path = root / f"part-{len(shards) + 1:05d}.safetensors"
        save_file(pending, str(path), metadata={"format": "pt"})
        shards.append((path, list(pending)))
        specs.update(verify_and_release_weights(path, pending))

    for key, tensor in weights:
        if key in specs or key in pending:
            raise ValueError(f"Duplicate output tensor: {key}")
        size = tensor.numel() * tensor.element_size()
        if pending and pending_bytes + size > budget:
            flush()
            pending_bytes = 0
        pending[key] = tensor
        pending_bytes += size
        total_bytes += size
        if pending_bytes >= budget:
            flush()
            pending_bytes = 0
    flush()
    if not specs:
        raise ValueError("Cannot publish an empty transformer")
    weight_map = {}
    for number, (path, keys) in enumerate(shards, 1):
        stem = weights_name.removesuffix(".safetensors")
        name = weights_name if len(shards) == 1 else f"{stem}-{number:05d}-of-{len(shards):05d}.safetensors"
        path.rename(root / name)
        weight_map.update(dict.fromkeys(keys, name))
    if len(shards) > 1:
        write_json(
            root / f"{weights_name}.index.json",
            {"metadata": {"total_size": total_bytes}, "weight_map": weight_map},
        )
    return specs


def weight_files(root: Path, weights_name: str | None = None) -> dict[str, Path]:
    """Read and check an unambiguous safetensors index or single-file checkpoint."""
    weights_name = weights_name or WEIGHTS_NAME
    single, index = root / weights_name, root / (weights_name + ".index.json")
    files = set(root.glob("*.safetensors"))
    if single.is_file() and index.exists():
        raise ValueError("Both single-file weights and a shard index are present")
    if index.is_file():
        mapping = read_json(index).get("weight_map")
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError("Invalid safetensors weight_map")
        result = {}
        for key, value in mapping.items():
            path = relative_path(value)
            if len(path.parts) != 1 or path.suffix != ".safetensors":
                raise ValueError("Weight shards must be local safetensors files")
            result[key] = root / path
        if set(result.values()) != files:
            raise ValueError("Missing or unexpected safetensors shards")
    elif single.is_file() and files == {single}:
        with safe_open(single, framework="pt", device="cpu") as archive:
            result = dict.fromkeys(archive.keys(), single)
    else:
        raise ValueError("Expected standard Diffusers safetensors weights or shard index")
    observed = {}
    for path in sorted(set(result.values())):
        with safe_open(path, framework="pt", device="cpu") as archive:
            for key in archive.keys():
                if key in observed or result.get(key) != path:
                    raise ValueError("Duplicate, missing or incorrectly indexed tensor")
                observed[key] = path
    if observed != result:
        raise ValueError("Safetensors index does not match actual tensor keys")
    return result
