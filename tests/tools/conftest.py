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
import pytest


@pytest.fixture
def tq_trace_dir(monkeypatch, tmp_path):
    """Scope the process-wide client instrumentation to the test that installs it."""
    import transfer_queue as tq
    from transfer_queue.utils.zmq_utils import ZMQMessage

    for name in ("kv_put", "kv_batch_put", "kv_batch_get", "kv_batch_get_by_meta", "kv_clear"):
        for api in (name, f"async_{name}"):
            monkeypatch.setattr(tq, api, getattr(tq, api))
    for api in ("async_put", "async_get_data"):
        monkeypatch.setattr(tq.TransferQueueClient, api, getattr(tq.TransferQueueClient, api))
    for name in ("serialize", "deserialize"):
        monkeypatch.setattr(ZMQMessage, name, vars(ZMQMessage)[name])
    directory = tmp_path / "trace"
    monkeypatch.setenv("VERL_OMNI_TQ_TRACE_DIR", str(directory))
    return directory
