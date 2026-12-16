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
"""Controller RPC deadlines for synchronous TransferQueue callers."""

import math

import transfer_queue as tq
from transfer_queue.utils.zmq_utils import ZMQSocketPool

from verl_omni.utils.config import validate_timeout


def bound_controller_requests(timeout: float) -> None:
    """Configure the driver before dispatch, while its controller connections are idle.

    The pinned TransferQueue exposes timeouts on ZMQSocketPool but omits them
    when constructing the controller pool. Reuse its socket implementation and
    leave storage connections and the shared context defaults untouched.
    """
    validate_timeout(timeout, "TransferQueue controller timeout")
    client = tq.get_client()
    previous = client.controller_rpc_pool
    client.controller_rpc_pool = ZMQSocketPool(
        client.zmq_context, client.client_id, "request_handle_socket", timeout=math.ceil(timeout)
    )
    previous.close()
