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
"""Opt-in V1 queue boundary tracing for V1 producer and consumer processes."""

from __future__ import annotations

import inspect
import json
import logging
import os
import socket
import sys
import time
from collections.abc import Callable, Mapping
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from functools import wraps
from pathlib import Path
from threading import Lock
from uuid import uuid4

import numpy as np
import ray
import torch
import transfer_queue as tq
from tensordict import NonTensorData, NonTensorStack, TensorDictBase
from transfer_queue.utils.zmq_utils import ZMQMessage, frame_nbytes

logger = logging.getLogger(__name__)
_active_event: ContextVar[dict | None] = ContextVar("tq_trace_event", default=None)
_consumer: ContextVar[dict | None] = ContextVar("tq_trace_consumer", default=None)
_write_lock = Lock()
_ROW_TAGS = (
    "attempt_id",
    "gen_batch_seq",
    "prompt_index",
    "global_steps",
    "min_global_steps",
    "max_global_steps",
    "rollout_retries",
    "status",
)


def _payload_sizes(fields: TensorDictBase) -> dict:
    storage_bytes = {}
    columns = {}

    def visit(value, sizes):
        if isinstance(value, torch.Tensor):
            sizes["tensor_bytes"] += value.numel() * value.element_size()
            values = value.values() if value.is_nested else value
            if values.layout == torch.strided and values.device.type != "meta":
                storage = values.untyped_storage()
                storage_bytes[(str(values.device), storage.data_ptr())] = storage.nbytes()
        elif isinstance(value, NonTensorStack | NonTensorData):
            visit(value.tolist(), sizes)
        elif isinstance(value, np.ndarray) and not value.dtype.hasobject:
            sizes["array_bytes"] += value.nbytes
        elif isinstance(value, Mapping | TensorDictBase):
            for item in value.values():
                visit(item, sizes)
        elif isinstance(value, list | tuple | np.ndarray):
            for item in value.flat if isinstance(value, np.ndarray) else value:
                visit(item, sizes)
        elif isinstance(value, bytes | bytearray | memoryview):
            sizes["buffer_bytes"] += memoryview(value).nbytes

    for name, value in fields.items():
        sizes = {"tensor_bytes": 0, "array_bytes": 0, "buffer_bytes": 0}
        visit(value, sizes)
        if isinstance(value, torch.Tensor):
            sizes["dtype"] = str(value.dtype)
            if value.is_nested:
                sizes["packed_shape"] = list(value.values().shape)
            else:
                sizes["shape"] = list(value.shape)
        columns[name] = sizes
    by_device = {}
    for (device, _), size in storage_bytes.items():
        by_device[device] = by_device.get(device, 0) + size
    return {"fields": columns, "unique_tensor_storage_bytes": by_device}


def _record_message(messages, direction, message, frames, elapsed_ns):
    sizes = [frame_nbytes(frame) for frame in frames]
    messages.append(
        {
            "direction": direction,
            "type": message.request_type.value,
            "peer": message.receiver_id if direction == "encode" else message.sender_id,
            "request_id": message.request_id,
            "frame_bytes": sum(sizes) if None not in sizes else None,
            "codec_ns": elapsed_ns,
        }
    )


def _install_frame_trace():
    serialize = ZMQMessage.serialize
    deserialize = ZMQMessage.deserialize.__func__

    @wraps(serialize)
    def encode(message):
        event = _active_event.get()
        if event is None:
            return serialize(message)
        started = time.perf_counter_ns()
        frames = serialize(message)
        _record_message(event["messages"], "encode", message, frames, time.perf_counter_ns() - started)
        return frames

    @wraps(deserialize)
    def decode(cls, frames):
        event = _active_event.get()
        if event is None:
            return deserialize(cls, frames)
        started = time.perf_counter_ns()
        message = deserialize(cls, frames)
        _record_message(event["messages"], "decode", message, frames, time.perf_counter_ns() - started)
        return message

    ZMQMessage.serialize = encode
    ZMQMessage.deserialize = classmethod(decode)


def _caller():
    sites = []
    frame = sys._getframe(1)
    while frame is not None and len(sites) < 4:
        module = frame.f_globals.get("__name__", "")
        if module != __name__ and module.startswith(("verl.", "verl_omni.")):
            sites.append(f"{module}.{frame.f_code.co_qualname}")
        frame = frame.f_back
    return sites


@contextmanager
def _operation(path, name, args):
    meta = args.get("meta")
    keys = args.get("keys", args.get("key")) if meta is None else meta.keys
    selected = args.get("select_fields")
    if meta is not None and selected is None:
        selected = meta.fields
    if (metadata := args.get("metadata")) is not None:
        selected = list(metadata.field_names)
    event = {
        "schema_version": 1,
        "api": name,
        "caller": _caller(),
        "ray_task": ray.get_runtime_context().get_task_name() if ray.is_initialized() else None,
        "partition": args.get("partition_id") if meta is None else meta.partition_id,
        "keys": [keys] if isinstance(keys, str) else keys,
        "select_fields": selected,
        "start_unix_ns": time.time_ns(),
        "messages": [],
    }
    consumer = _consumer.get()
    if consumer is not None:
        event["consumer_id"] = consumer["id"]
    token = _active_event.set(event)
    start = time.perf_counter_ns()
    result = {}
    try:
        yield result
    except BaseException as error:
        event["error_type"] = type(error).__name__
        raise
    finally:
        end = time.perf_counter_ns()
        event["elapsed_ns"] = end - start
        _active_event.reset(token)
        try:
            fields = args.get("fields", args.get("data"))
            returned = result.get("value")
            if isinstance(returned, TensorDictBase):
                fields = returned
            if fields is not None:
                event.update(_payload_sizes(fields))
            tags = [args["tag"]] if args.get("tag") is not None else args.get("tags")
            if tags is not None:
                event["row_tags"] = [{k: tag[k] for k in _ROW_TAGS if k in tag} for tag in tags]
        except Exception:
            event["payload_measurement_failed"] = True
            logger.exception("Could not measure TransferQueue payload for %s", name)
        _write(path, event)
        if consumer is not None:
            consumer["queue_ns"] += event["elapsed_ns"]
            consumer["trace_finalize_ns"] += time.perf_counter_ns() - end


def _write(path: Path, event: dict) -> None:
    try:
        with _write_lock, path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, allow_nan=False) + "\n")
    except (OSError, TypeError, ValueError):
        logger.exception("Could not write TransferQueue trace to %s", path)


@contextmanager
def _consumer_read(path, name, keys):
    record = {
        "schema_version": 1,
        "consumer": name,
        "id": uuid4().hex,
        "input_keys": keys,
        "start_unix_ns": time.time_ns(),
        "queue_ns": 0,
        "trace_finalize_ns": 0,
    }
    token = _consumer.set(record)
    start = time.perf_counter_ns()
    try:
        yield
    except BaseException as error:
        record["error_type"] = type(error).__name__
        raise
    finally:
        record["elapsed_ns"] = time.perf_counter_ns() - start
        _consumer.reset(token)
        _write(path, record)


def trace_consumer(name: str, rows: tq.KVBatchMeta | list[str]):
    """Measure a consumer read when this process is collecting queue events."""
    path = getattr(tq.kv_batch_get, "_verl_omni_trace", None)
    if path is None:
        return nullcontext()
    keys = rows.keys if isinstance(rows, tq.KVBatchMeta) else rows
    return _consumer_read(path, name, keys)


def _trace_api(path: Path, original: Callable) -> Callable:
    signature = inspect.signature(original)
    name = original.__name__

    @wraps(original)
    def sync(*args, **kwargs):
        with _operation(path, name, signature.bind(*args, **kwargs).arguments) as observed:
            observed["value"] = original(*args, **kwargs)
            return observed["value"]

    @wraps(original)
    async def asynchronous(*args, **kwargs):
        arguments = signature.bind(*args, **kwargs).arguments
        # verl's understanding workers use the native metadata API directly. The KV
        # facade also calls it internally. Connect physical row indices to the outer
        # event when available, without a second metadata lookup or a second event.
        metadata = arguments.get("metadata")
        event = _active_event.get()
        if event is not None:
            if metadata is not None:
                _record_storage_rows(event, metadata)
            return await original(*args, **kwargs)
        with _operation(path, name, arguments) as observed:
            if metadata is not None:
                _record_storage_rows(_active_event.get(), metadata)
            observed["value"] = await original(*args, **kwargs)
            return observed["value"]

    return asynchronous if inspect.iscoroutinefunction(original) else sync


def _record_storage_rows(event: dict, metadata) -> None:
    event["storage_indexes"] = [int(index) for index in metadata.global_indexes]
    event["storage_partitions"] = list(metadata.partition_ids)
    event["storage_fields"] = list(metadata.field_names)


def install_tq_trace() -> None:
    """Record client-side queue traffic to one JSONL file per participating process."""
    directory = os.environ.get("VERL_OMNI_TQ_TRACE_DIR")
    if not directory or getattr(tq.kv_batch_get, "_verl_omni_trace", False):
        return
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{socket.gethostname()}-{os.getpid()}-{uuid4().hex}.jsonl"
    _install_frame_trace()
    for name in ("kv_put", "kv_batch_put", "kv_batch_get", "kv_batch_get_by_meta", "kv_clear"):
        for api in (name, f"async_{name}"):
            setattr(tq, api, _trace_api(path, getattr(tq, api)))
    for api in ("async_get_data", "async_put"):
        setattr(tq.TransferQueueClient, api, _trace_api(path, getattr(tq.TransferQueueClient, api)))
    tq.kv_batch_get._verl_omni_trace = path
