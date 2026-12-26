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
"""Shared prompt and conditioning inputs for diffusion engines."""

import torch
from tensordict import TensorDict


def unpad_nested_embeds(
    embeds: torch.Tensor, mask: torch.Tensor | None, key: str = "prompt_embeds"
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Restore dense rows, keeping an absent mask when no padding is needed."""
    lengths = embeds.offsets().diff()
    if mask is not None:
        if not isinstance(mask, torch.Tensor) or not mask.is_nested:
            raise ValueError(f"Nested {key} requires a nested {key}_mask.")
        if not torch.equal(lengths, mask.offsets().diff()):
            raise ValueError(f"Nested {key} and {key}_mask must have matching per-sample lengths.")

    batch_size = embeds.size(0)
    max_seq_len = lengths.max().item()
    embeds = torch.nested.to_padded_tensor(embeds, padding=0, output_size=(batch_size, max_seq_len, embeds.size(-1)))
    if mask is not None:
        mask = torch.nested.to_padded_tensor(mask, padding=0, output_size=(batch_size, max_seq_len))
    elif (lengths < max_seq_len).any():
        mask = torch.arange(max_seq_len, device=embeds.device) < lengths[:, None]
    return embeds, mask


def pad_embeds_for_sp(
    embeds: torch.Tensor, mask: torch.Tensor | None, sp_size: int
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Pad the sequence dimension to a multiple of sp_size and mask added tokens."""
    pad_len = -embeds.size(1) % sp_size
    if pad_len:
        if mask is None:
            mask = embeds.new_ones(embeds.shape[:2], dtype=torch.bool)
        embeds = torch.nn.functional.pad(embeds, (0, 0, 0, pad_len))
        mask = torch.nn.functional.pad(mask, (0, pad_len))
    return embeds, mask


def unpad_condition_rows(micro_batch: TensorDict) -> None:
    """Restore dense condition rows in place and check the declared row counts.

    Adapters slice rows with ``[:, :count]``, which the jagged dimension produced
    by ``embeds_padding_2_no_padding`` does not support.
    """
    restored = {}
    for key in ("condition_video_rows", "condition_audio_rows", "condition_image_rows"):
        values = micro_batch.get(key, None)
        if not isinstance(values, torch.Tensor):
            continue
        mask_key = f"{key}_mask"
        mask = micro_batch.get(mask_key, None)
        if values.is_nested:
            if mask is None:
                raise ValueError(f"Nested {key} requires a nested {mask_key}.")
            values, mask = unpad_nested_embeds(values, mask, key)
            restored[key] = values
            restored[mask_key] = mask
        elif isinstance(mask, torch.Tensor) and mask.is_nested:
            raise ValueError(f"Dense {key} requires a dense {mask_key}.")

        count_key = key.replace("_rows", "_row_count")
        counts = micro_batch.get(count_key, None)
        if isinstance(mask, torch.Tensor) and isinstance(counts, torch.Tensor):
            declared = counts.reshape(counts.shape[0], -1)[:, 0].to(mask.device)
            valid = mask.long().sum(dim=1)
            if not torch.equal(valid, declared):
                raise ValueError(
                    f"{mask_key} valid rows {valid.tolist()} do not match {count_key} {declared.tolist()}."
                )

    # A later modality may fail validation. Keep the original batch intact until all pass.
    for key, tensor in restored.items():
        micro_batch[key] = tensor


def get_prompt_embeds(
    micro_batch: TensorDict, key: str, sp_size: int
) -> tuple[torch.Tensor | list[torch.Tensor] | None, torch.Tensor | list[torch.Tensor] | None]:
    """Restore optional prompt tensors for sequence parallelism and pass packed lists through unchanged."""
    # Indexing unwraps packed lists stored as NonTensorData or NonTensorStack.
    mask_key = f"{key}_mask"
    embeds = micro_batch[key] if key in micro_batch else None
    mask = micro_batch[mask_key] if mask_key in micro_batch else None
    if isinstance(embeds, torch.Tensor):
        if embeds.is_nested:
            embeds, mask = unpad_nested_embeds(embeds, mask, key)
        elif isinstance(mask, torch.Tensor) and mask.is_nested:
            raise ValueError(f"Dense {key} requires a dense {mask_key}.")
        if sp_size > 1:
            embeds, mask = pad_embeds_for_sp(embeds, mask, sp_size)
    return embeds, mask
