# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


import base64
import json
import logging
import math
import os
import socket
import struct
import sys
import uuid
from contextlib import contextmanager, suppress
from ctypes import memmove, string_at
from pathlib import Path
from threading import Lock, Thread
from typing import TypedDict

import torch
from verl.utils.device import get_device_name, get_torch_device, is_cuda_available

logger = logging.getLogger(__name__)

TRAJECTORY_RECEIVER = "_verl_trajectory_receiver"
PUBLISHED_TRAJECTORY = "_verl_published_trajectory"
_SOCKET_PREFIX = "\0verl-trajectory-"
_IPC_ALLOCATION_ALIGNMENT = 2 * 1024**2
_IPC_HANDLE_BYTES = 64
_MAX_DESCRIPTION_BYTES = 64 * 1024
_CLAIM_SECONDS = 30
_READ_SECONDS = 5
_RELEASE = b"\x01"
_DTYPES = {str(dtype): dtype for dtype in (torch.bfloat16, torch.float16, torch.float32)}
_PUBLISH_SLOT = Lock()


class TrajectoryReceiver(TypedDict):
    """Capability advertised by the rollout server to its diffusion worker."""

    endpoint: list[str | int]
    pid: int
    max_bytes: int


class _UnreleasedAllocation(RuntimeError):
    pass


def _local_endpoint(device: torch.device) -> list[str | int] | None:
    if sys.platform != "linux" or not is_cuda_available or torch.version.hip is not None:
        return None
    try:
        boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        network_ns = os.stat("/proc/self/ns/net").st_ino
        pid_ns = os.stat("/proc/self/ns/pid").st_ino
        gpu = get_torch_device().get_device_properties(device).uuid
    except (AttributeError, OSError, RuntimeError):
        return None
    return [boot, network_ns, pid_ns, str(gpu)] if boot and gpu else None


def trajectory_receiver(max_bytes: int) -> TrajectoryReceiver | None:
    """Advertise a bounded receiver in the rollout worker's namespace and on its physical GPU."""
    if max_bytes < _IPC_ALLOCATION_ALIGNMENT or not is_cuda_available or torch.version.hip is not None:
        return None
    endpoint = _local_endpoint(torch.device(get_device_name(), 0))
    if endpoint is None:
        return None
    try:
        from cuda.bindings.driver import CUdevice_attribute, cuDeviceGet, cuDeviceGetAttribute

        (device,) = _cuda_result(cuDeviceGet(0), "cuDeviceGet")
        (supported,) = _cuda_result(
            cuDeviceGetAttribute(CUdevice_attribute.CU_DEVICE_ATTRIBUTE_IPC_EVENT_SUPPORTED, device),
            "cuDeviceGetAttribute",
        )
    except (AttributeError, ImportError, OSError, RuntimeError):
        return None
    return {"endpoint": endpoint, "pid": os.getpid(), "max_bytes": max_bytes} if supported else None


def _cuda_result(result: tuple, operation: str) -> tuple:
    status, *values = result
    if int(status) != 0:
        raise RuntimeError(f"{operation} failed: {status!r}")
    return tuple(values)


@contextmanager
def _primary_context(device: torch.device):
    from cuda.bindings.driver import (
        cuCtxPopCurrent,
        cuCtxPushCurrent,
        cuDeviceGet,
        cuDevicePrimaryCtxRelease,
        cuDevicePrimaryCtxRetain,
    )

    (ordinal,) = _cuda_result(cuDeviceGet(device.index), "cuDeviceGet")
    (context,) = _cuda_result(cuDevicePrimaryCtxRetain(ordinal), "cuDevicePrimaryCtxRetain")
    try:
        _cuda_result(cuCtxPushCurrent(context), "cuCtxPushCurrent")
        try:
            yield
        finally:
            _cuda_result(cuCtxPopCurrent(), "cuCtxPopCurrent")
    finally:
        _cuda_result(cuDevicePrimaryCtxRelease(ordinal), "cuDevicePrimaryCtxRelease")


def _free_allocation(pointer: int, device: torch.device) -> None:
    from cuda.bindings.driver import cuMemFree

    with _primary_context(device):
        _cuda_result(cuMemFree(pointer), "cuMemFree")


def _stage_tensors(tensors: dict[str, torch.Tensor], size: int, device: torch.device) -> tuple[int, bytes]:
    from cuda.bindings.driver import cuIpcGetMemHandle, cuMemAlloc, cuMemcpyDtoDAsync, cuMemsetD8Async

    with get_torch_device().device(device):
        stream = torch.accelerator.current_stream(device)
        stream_pointer = stream.native_handle
        (address,) = _cuda_result(cuMemAlloc(size), "cuMemAlloc")
        pointer = int(address)
        try:
            offset = 0
            fields = {}
            for name, tensor in tensors.items():
                nbytes = tensor.numel() * tensor.element_size()
                _cuda_result(
                    cuMemcpyDtoDAsync(pointer + offset, tensor.data_ptr(), nbytes, stream_pointer),
                    "cuMemcpyDtoDAsync",
                )
                fields[name] = [list(tensor.shape), str(tensor.dtype), nbytes]
                offset += nbytes
            if offset < size:
                _cuda_result(cuMemsetD8Async(pointer + offset, 0, size - offset, stream_pointer), "cuMemsetD8Async")
            stream.synchronize()
            (handle,) = _cuda_result(cuIpcGetMemHandle(pointer), "cuIpcGetMemHandle")
            handle_bytes = string_at(handle.getPtr(), _IPC_HANDLE_BYTES)
            description = json.dumps({"handle": base64.b64encode(handle_bytes).decode(), "fields": fields})
            return pointer, description.encode() + b"\n"
        except BaseException:
            try:
                stream.synchronize()
                _free_allocation(pointer, device)
            except RuntimeError as exc:
                raise _UnreleasedAllocation("Unable to reclaim staged IPC allocation") from exc
            raise


def _check_peer(connection: socket.socket, expected_pid: int) -> None:
    credentials = connection.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i"))
    pid, uid, _ = struct.unpack("3i", credentials)
    if pid != expected_pid or uid != os.geteuid():
        raise PermissionError("GPU trajectory IPC peer has a different process or user identity")


def _release_allocation(pointer: int, device: torch.device) -> bool:
    try:
        _free_allocation(pointer, device)
    except RuntimeError:
        logger.exception("Failed to free an IPC trajectory allocation; disabling further publication")
        return False
    _PUBLISH_SLOT.release()
    return True


def _serve_publication(
    listener: socket.socket,
    pointer: int,
    device: torch.device,
    description: bytes,
    reader_pid: int,
) -> None:
    with listener:
        listener.settimeout(_CLAIM_SECONDS)
        try:
            connection, _ = listener.accept()
        except OSError:
            _release_allocation(pointer, device)
            return
    with connection:
        handle_sent = released = False
        try:
            _check_peer(connection, reader_pid)
            connection.settimeout(_READ_SECONDS)
            handle_sent = True
            connection.sendall(description)
            released = connection.recv(1) == _RELEASE
        except OSError:
            pass
        if handle_sent and not released:
            # A lost reader may still have work queued against this allocation.
            logger.warning("GPU trajectory reader did not release its mapping; retaining the allocation until exit")
        elif _release_allocation(pointer, device) and released:
            with suppress(OSError):
                connection.sendall(_RELEASE)


def publish_trajectory(fields: dict[str, torch.Tensor | None], receiver: object) -> dict[str, object] | None:
    """Stage immutable trajectory tensors on the calling stream for one synchronous IPC read."""
    if not isinstance(receiver, dict) or not fields:
        return None
    tensors = {name: tensor for name, tensor in fields.items() if tensor is not None}
    if len(tensors) != len(fields):
        return None
    device = next(iter(tensors.values())).device
    if device.type == "cpu" or any(
        type(tensor) is not torch.Tensor
        or tensor.device != device
        or tensor.layout != torch.strided
        or tensor.is_nested
        or tensor.is_neg()
        or tensor.numel() == 0
        or str(tensor.dtype) not in _DTYPES
        or not tensor.is_contiguous()
        for tensor in tensors.values()
    ):
        return None
    endpoint = _local_endpoint(device)
    reader_pid = receiver.get("pid")
    max_bytes = receiver.get("max_bytes")
    if (
        endpoint is None
        or endpoint != receiver.get("endpoint")
        or type(reader_pid) is not int
        or reader_pid <= 0
        or type(max_bytes) is not int
    ):
        return None
    payload_size = sum(tensor.numel() * tensor.element_size() for tensor in tensors.values())
    size = ((payload_size + _IPC_ALLOCATION_ALIGNMENT - 1) // _IPC_ALLOCATION_ALIGNMENT) * _IPC_ALLOCATION_ALIGNMENT
    if size > max_bytes or not _PUBLISH_SLOT.acquire(blocking=False):
        return None

    key = uuid.uuid4().hex
    listener = None
    pointer = None
    try:
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        listener.bind(_SOCKET_PREFIX + key)
        listener.listen(1)
        pointer, description = _stage_tensors(tensors, size, device)
        Thread(
            target=_serve_publication,
            args=(listener, pointer, device, description, reader_pid),
            daemon=True,
        ).start()
    except (AttributeError, ImportError, OSError, RuntimeError) as exc:
        if listener is not None:
            listener.close()
        if pointer is not None:
            _release_allocation(pointer, device)
        elif not isinstance(exc, _UnreleasedAllocation):
            _PUBLISH_SLOT.release()
        logger.warning("Unable to publish the GPU trajectory, using CPU rollout output", exc_info=True)
        return None
    return {"key": key, "pid": os.getpid()}


def _read_tensors(description: dict, device: torch.device, max_bytes: int) -> dict[str, torch.Tensor]:
    from cuda.bindings.driver import (
        CUipcMem_flags,
        CUipcMemHandle,
        cuIpcCloseMemHandle,
        cuIpcOpenMemHandle,
        cuMemcpyDtoH,
    )

    outputs = {}
    total = 0
    for name, (shape, dtype_name, nbytes) in description["fields"].items():
        dtype = _DTYPES[dtype_name]
        if (
            not isinstance(shape, list)
            or any(type(dimension) is not int or dimension <= 0 for dimension in shape)
            or type(nbytes) is not int
            or nbytes != math.prod(shape) * dtype.itemsize
            or total + nbytes > max_bytes
        ):
            raise ValueError("Invalid tensor in GPU trajectory publication")
        outputs[name] = torch.empty(shape, dtype=dtype, device="cpu")
        total += nbytes
    handle_bytes = base64.b64decode(description["handle"], validate=True)
    if len(handle_bytes) != _IPC_HANDLE_BYTES:
        raise ValueError("Invalid CUDA IPC trajectory handle size")
    handle = CUipcMemHandle()
    memmove(handle.getPtr(), handle_bytes, _IPC_HANDLE_BYTES)
    with _primary_context(device):
        (address,) = _cuda_result(
            cuIpcOpenMemHandle(handle, CUipcMem_flags.CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS), "cuIpcOpenMemHandle"
        )
        pointer = int(address)
        try:
            offset = 0
            for tensor in outputs.values():
                nbytes = tensor.numel() * tensor.element_size()
                _cuda_result(cuMemcpyDtoH(tensor.data_ptr(), pointer + offset, nbytes), "cuMemcpyDtoH")
                offset += nbytes
        finally:
            _cuda_result(cuIpcCloseMemHandle(pointer), "cuIpcCloseMemHandle")
    return outputs


def receive_trajectory(publication: object, receiver: TrajectoryReceiver) -> dict[str, torch.Tensor]:
    """Materialize owned host tensors and acknowledge after closing the CUDA mapping."""
    if not isinstance(publication, dict):
        raise ValueError("Invalid GPU trajectory publication")
    key = publication.get("key")
    pid = publication.get("pid")
    if not isinstance(key, str) or len(key) != 32 or type(pid) is not int or pid <= 0:
        raise ValueError("Invalid GPU trajectory publication")
    uuid.UUID(hex=key)

    device = torch.device(get_device_name(), 0)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.settimeout(_READ_SECONDS)
        try:
            connection.connect(_SOCKET_PREFIX + key)
            _check_peer(connection, pid)
            with connection.makefile("rb") as source:
                description = source.readline(_MAX_DESCRIPTION_BYTES)
            if not description.endswith(b"\n"):
                raise OSError("Incomplete GPU trajectory publication")
            fields = _read_tensors(json.loads(description), device, receiver["max_bytes"])
            connection.sendall(_RELEASE)
            if connection.recv(1) != _RELEASE:
                raise OSError("GPU trajectory producer did not confirm release")
        except OSError as exc:
            raise RuntimeError("GPU trajectory publication expired or the producer became unavailable") from exc
    return fields
