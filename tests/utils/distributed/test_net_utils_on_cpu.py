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
"""CPU tests for the non-ephemeral MASTER_PORT picker."""

import random
import socket
from types import SimpleNamespace

import pytest

from verl_omni.utils.distributed import net_utils


def _bind(address: str, port: int) -> socket.socket:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind((address, port))
    return sock


def test_returns_bindable_port_below_ephemeral_range():
    port = net_utils.get_non_ephemeral_free_port("127.0.0.1")
    lo, _ = net_utils.ephemeral_port_range()
    assert 1024 <= port < lo
    holder = _bind("127.0.0.1", port)  # raises if the picker handed out a busy port
    holder.close()


def test_seeded_replicas_can_listen_on_selected_ports(monkeypatch):
    # Keep port choices repeatable while resetting Python's global RNG below.
    port_rng = random.Random(0)
    monkeypatch.setattr(net_utils.random, "SystemRandom", lambda: port_rng)
    global_rng_state = random.getstate()
    holders = []
    try:
        # Select every port before any worker starts listening.
        ports = []
        rng_unchanged = []
        for _ in range(4):
            random.seed(42)
            before = random.getstate()
            ports.append(net_utils.get_non_ephemeral_free_port("127.0.0.1"))
            rng_unchanged.append(random.getstate() == before)

        # Identical global RNG states must not force replicas to select the same port.
        assert len(set(ports)) == len(ports), ports
        # Port selection must not advance Python's global RNG state.
        assert all(rng_unchanged), rng_unchanged

        for port in ports:
            holder = _bind("127.0.0.1", port)
            holders.append(holder)
            holder.listen()
    finally:
        for holder in holders:
            holder.close()
        random.setstate(global_rng_state)


def test_skips_ports_already_bound(monkeypatch):
    monkeypatch.setattr(net_utils, "ephemeral_port_range", lambda: (1030, 60999))
    holders = [_bind("127.0.0.1", port) for port in range(1024, 1029)]
    try:
        assert net_utils.get_non_ephemeral_free_port("127.0.0.1") == 1029
    finally:
        for holder in holders:
            holder.close()


def test_raises_when_all_candidates_are_bound(monkeypatch):
    monkeypatch.setattr(net_utils, "ephemeral_port_range", lambda: (1027, 60999))
    holders = [_bind("127.0.0.1", port) for port in range(1024, 1027)]
    try:
        with pytest.raises(RuntimeError, match="No free non-ephemeral port"):
            net_utils.get_non_ephemeral_free_port("127.0.0.1")
    finally:
        for holder in holders:
            holder.close()


class _BusyBelowRayWindowSocket:
    """Stand-in socket whose bind fails below Ray's dashboard window and succeeds elsewhere."""

    def __init__(self, *args, **kwargs):
        self._port = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def setsockopt(self, *args):
        pass

    def bind(self, address):
        if address[1] < net_utils.RAY_DASHBOARD_PORT_RANGE.start:
            raise OSError(98, "address already in use")
        self._port = address[1]


@pytest.mark.parametrize("edge", [8265, 8316])
def test_skips_ray_dashboard_scan_window_edges(monkeypatch, edge):
    # The candidates end inside Ray's dashboard window and the scan starts at its last port.
    monkeypatch.setattr(net_utils, "ephemeral_port_range", lambda: (edge + 1, 60999))
    start_at_last_candidate = SimpleNamespace(randrange=lambda count: count - 1)
    monkeypatch.setattr(net_utils.random, "SystemRandom", lambda: start_at_last_candidate)
    assert net_utils.get_non_ephemeral_free_port("127.0.0.1") == 1024


def test_steps_over_the_whole_ray_dashboard_scan_window(monkeypatch):
    monkeypatch.setattr(net_utils, "ephemeral_port_range", lambda: (9000, 60999))
    monkeypatch.setattr(net_utils.socket, "socket", _BusyBelowRayWindowSocket)
    start_at_first_candidate = SimpleNamespace(randrange=lambda count: 0)
    monkeypatch.setattr(net_utils.random, "SystemRandom", lambda: start_at_first_candidate)
    assert net_utils.get_non_ephemeral_free_port("127.0.0.1") == net_utils.RAY_DASHBOARD_PORT_RANGE.stop


def test_raises_when_ephemeral_range_leaves_no_candidates(monkeypatch):
    monkeypatch.setattr(net_utils, "ephemeral_port_range", lambda: (1024, 60999))
    with pytest.raises(RuntimeError, match="no non-privileged candidate ports"):
        net_utils.get_non_ephemeral_free_port("127.0.0.1")
