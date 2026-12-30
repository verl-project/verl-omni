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

"""Opt-in receipts for native tensors at the diffusion TransferQueue write boundary."""

import hashlib
import json
import logging
import os
from collections.abc import Awaitable, Callable
from itertools import count
from pathlib import Path
from typing import Any

import torch
from tensordict import TensorDict

from verl_omni.utils.diffusion_trajectory import restore_trajectory_endpoints

CAPTURE_DIR_ENV = "VERL_OMNI_TQ_ROLLOUT_CAPTURE_DIR"
TENSOR_FIELDS = ("all_latents", "all_timesteps", "rollout_log_probs")
_PUT_SEQUENCE = count()
logger = logging.getLogger(__name__)


def _tensor_receipt(value: torch.Tensor) -> dict[str, Any]:
    tensor = value.detach().cpu().contiguous()
    raw = tensor.reshape(-1).view(torch.uint8).numpy()
    return {
        "dtype": str(tensor.dtype),
        "shape": list(tensor.shape),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "finite": bool(tensor.numel()) and bool(torch.isfinite(tensor).all().item()),
    }


def snapshot_rollout_put(keys: list[str], fields: TensorDict, tags: list[dict[str, Any]]) -> dict[str, Any]:
    """Observe the replay tensors and submission order without modifying the stored layout."""
    fields = fields.clone(recurse=False)
    restore_trajectory_endpoints(fields, list(TENSOR_FIELDS))
    sequence = next(_PUT_SEQUENCE)
    rows = []
    for index, (key, tag) in enumerate(zip(keys, tags, strict=True)):
        _, session, output = key.rsplit("_", 2)
        rows.append(
            {
                "row": [tag["gen_batch_seq"], tag["prompt_index"], int(session), int(output)],
                "step": tag["global_steps"],
                "tensors": {name: _tensor_receipt(fields[name][index]) for name in TENSOR_FIELDS},
            }
        )
    return {"schema_version": 1, "put_index": sequence, "rows": rows}


def append_rollout_put(directory: str, receipt: dict[str, Any]) -> None:
    """Write a receipt only after the corresponding put call returns normally."""
    capture_dir = Path(directory)
    path = capture_dir / f"tq-rollout-{os.getpid()}.jsonl"
    receipt = {**receipt, "run_id": capture_dir.resolve().name}
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as stream:
        stream.write(json.dumps(receipt, allow_nan=False) + "\n")


async def put_with_rollout_probe(
    put_batch: Callable[..., Awaitable[Any]],
    *,
    directory: str,
    keys: list[str],
    fields: TensorDict,
    tags: list[dict[str, Any]],
    partition_id: str,
) -> None:
    """Record the submitted payload and order after put_batch returns normally.

    A normal return does not establish controller acknowledgement.
    Snapshot failures are logged and the put proceeds without appending a
    receipt. Receipt append failures are logged without changing the put result.
    """
    receipt = None
    try:
        receipt = snapshot_rollout_put(keys, fields, tags)
    except Exception:
        logger.exception("Failed to observe rollout put in %s", directory)

    await put_batch(keys=keys, fields=fields, tags=tags, partition_id=partition_id)
    if receipt is not None:
        try:
            append_rollout_put(directory, receipt)
        except Exception:
            logger.exception("Failed to record rollout put receipt in %s", directory)
