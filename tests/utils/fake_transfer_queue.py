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
"""In-memory TransferQueue client for CPU tests that drive the real ``transfer_queue`` interface."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pytest
import transfer_queue
from tensordict import TensorDict
from transfer_queue.metadata import BatchMeta
from verl.utils.tensor.tensordict_utils import list_of_dict_to_tensordict


@dataclass
class _Row:
    index: int
    tag: dict[str, Any] = field(default_factory=dict)
    fields: dict[str, Any] = field(default_factory=dict)


class FakeTQClient:
    """Stand-in for ``transfer_queue.interface._TQ_CLIENT``.

    The ``transfer_queue`` interface functions (``kv_list``, ``async_kv_batch_put``,
    ``async_kv_clear`` and the rest) call these methods, so code under test runs its real
    TransferQueue calls. Tests inject faults by replacing a method on the instance.
    """

    def __init__(self) -> None:
        self.rows: dict[str, dict[str, _Row]] = {}
        self._keys_by_index: dict[int, tuple[str, str]] = {}
        self._next_index = 0

    def install(self, monkeypatch: pytest.MonkeyPatch) -> FakeTQClient:
        """Route every ``transfer_queue`` interface call in this test to this client."""
        monkeypatch.setattr(transfer_queue.interface, "_TQ_CLIENT", self)
        return self

    def seed_prompt(self, uid: str, *, partition_id: str = "train", status: str = "pending", step: int = 0) -> None:
        """Register a prompt row the way the trainer dispatches it."""
        self._register(partition_id, uid).tag = {"is_prompt": True, "status": status, "global_steps": step}

    def seed_row(
        self, key: str, tag: dict[str, Any], *, fields: dict[str, Any] | None = None, partition_id: str = "train"
    ) -> None:
        """Write a row directly, bypassing the interface, to stage committed or stray TransferQueue state."""
        row = self.rows.get(partition_id, {}).get(key) or self._register(partition_id, key)
        row.tag = deepcopy(tag)
        row.fields = dict(fields or {})

    def tags(self, partition_id: str = "train") -> dict[str, dict[str, Any]]:
        """Snapshot of every key's tag in ``partition_id``."""
        return {key: deepcopy(row.tag) for key, row in self.rows.get(partition_id, {}).items()}

    def fields(self, partition_id: str = "train") -> dict[str, dict[str, Any]]:
        """Snapshot of every key's stored fields in ``partition_id``."""
        return {key: dict(row.fields) for key, row in self.rows.get(partition_id, {}).items()}

    def _register(self, partition_id: str, key: str) -> _Row:
        row = _Row(index=self._next_index)
        self._next_index += 1
        self.rows.setdefault(partition_id, {})[key] = row
        self._keys_by_index[row.index] = (partition_id, key)
        return row

    def _meta(self, partition_id: str, keys: list[str]) -> BatchMeta:
        part = self.rows.get(partition_id, {})
        found = [part[key] for key in keys]
        names = sorted({name for row in found for name in row.fields})
        # A sample is ready only when it holds every field seen in this batch.
        ready = [int(bool(row.fields) and all(name in row.fields for name in names)) for row in found]
        return BatchMeta(
            global_indexes=[row.index for row in found],
            partition_ids=[partition_id] * len(found),
            field_schema={name: {} for name in names},
            production_status=np.array(ready, dtype=np.int8),
            custom_meta=[deepcopy(row.tag) for row in found],
        )

    def _rows_for(self, metadata: BatchMeta) -> list[_Row]:
        rows = []
        for index in metadata.global_indexes:
            partition_id, key = self._keys_by_index[index]
            rows.append(self.rows[partition_id][key])
        return rows

    async def async_kv_retrieve_meta(self, keys: list[str] | str, partition_id: str, create: bool = False) -> BatchMeta:
        """Missing keys are registered with ``create=True`` and dropped otherwise, in request order."""
        part = self.rows.get(partition_id, {})
        found = []
        for key in [keys] if isinstance(keys, str) else keys:
            if key not in part and create:
                self._register(partition_id, key)
                part = self.rows[partition_id]
            if key in part:
                found.append(key)
        return self._meta(partition_id, found)

    async def async_kv_retrieve_keys(self, global_indexes: list[int], partition_id: str) -> list[str]:
        """Map live global indexes back to keys."""
        keys = []
        for index in global_indexes:
            owner = self._keys_by_index.get(index)
            if owner is None or owner[0] != partition_id:
                raise RuntimeError("Some global_indexes have no corresponding keys!")
            keys.append(owner[1])
        return keys

    async def async_set_custom_meta(self, metadata: BatchMeta) -> None:
        """Replace each sample's tag, as the controller does; a write to a freed index raises."""
        for index, tag in zip(metadata.global_indexes, metadata.custom_meta, strict=True):
            if index not in self._keys_by_index:
                raise RuntimeError(f"custom_meta write to freed global index {index}")
            partition_id, key = self._keys_by_index[index]
            self.rows[partition_id][key].tag = deepcopy(tag)

    async def async_put(
        self, data: TensorDict, metadata: BatchMeta, partition_id: str | None = None, data_parser: Any = None
    ) -> BatchMeta:
        """Store each sample's fields and tag."""
        del partition_id, data_parser
        rows = self._rows_for(metadata)
        for position, (row, tag) in enumerate(zip(rows, metadata.custom_meta, strict=True)):
            sample = data[position]
            row.fields.update({name: sample[name] for name in data.keys()})
            row.tag = deepcopy(tag)
        partition_id, _key = self._keys_by_index[metadata.global_indexes[0]]
        return self._meta(partition_id, [self._keys_by_index[index][1] for index in metadata.global_indexes])

    async def async_clear_samples(self, metadata: BatchMeta) -> None:
        """Drop the samples and their keys."""
        for index in metadata.global_indexes:
            partition_id, key = self._keys_by_index.pop(index)
            del self.rows[partition_id][key]

    async def async_kv_list(self, partition_id: str | None = None) -> dict[str, dict[str, dict[str, Any]]]:
        """List tags for one partition or all of them."""
        partitions = [partition_id] if partition_id is not None else list(self.rows)
        return {pid: self.tags(pid) for pid in partitions if pid in self.rows}

    async def async_get_data(self, metadata: BatchMeta, data_parser: Any = None, parser_args: Any = None) -> TensorDict:
        """Return the selected fields of the requested samples as one batch."""
        del data_parser, parser_args
        names = metadata.field_names
        return list_of_dict_to_tensordict(
            [{name: row.fields[name] for name in names} for row in self._rows_for(metadata)]
        )

    def _run_coroutine(self, coro: Any) -> Any:
        # Sync interface calls finish without suspending here, so step the coroutine inline.
        try:
            coro.send(None)
        except StopIteration as done:
            return done.value
        coro.close()
        raise RuntimeError("FakeTQClient cannot run a sync TransferQueue call that suspends")
