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
"""The shared vLLM-Omni duplex pin probe.

Lives in the duplex data package — not the MiniCPM rollout adapter — so the
worker-side rollout strategy, the deploy-config writer, and the pipeline
adapter can all import it without crossing layer boundaries.
"""

from __future__ import annotations

from typing import Any

__all__ = ["REQUIRED_DUPLEX_UPSTREAM", "require_duplex_vllm_omni"]

#: The vLLM-Omni revision window this bridge consumes (vllm-omni#10627).
REQUIRED_DUPLEX_UPSTREAM = "vllm-project/vllm-omni#10627 (duplex action capture)"


def require_duplex_vllm_omni() -> Any:
    """Import the duplex capture surface, failing loudly at the pin.

    The verl-omni pin ships the duplex runtime (``DuplexOmni``) but predates
    the action-capture surface (``DuplexOmni.collect_action_records`` /
    ``vllm_omni.protocol.duplex.action_records``); a duplex rollout configured
    against the pin must fail with the requirement, not with an opaque error
    deep inside the engine. The probe checks the post-close surface the
    strategy drains (``_drain_terminal``).

    Returns:
        The ``DuplexOmni`` engine-client class.

    Raises:
        RuntimeError: When the installed vLLM-Omni lacks either half.
    """
    try:
        from vllm_omni.entrypoints.duplex_omni import DuplexOmni
    except ImportError as error:
        raise RuntimeError(
            f"duplex rollout requires a vLLM-Omni build with the duplex runtime "
            f"({REQUIRED_DUPLEX_UPSTREAM}); the installed revision does not provide "
            f"it ({error})."
        ) from error
    if not callable(getattr(DuplexOmni, "collect_action_records", None)):
        raise RuntimeError(
            "duplex rollout requires a vLLM-Omni build with the duplex action-capture "
            f"surface ({REQUIRED_DUPLEX_UPSTREAM}); the installed revision's duplex "
            "runtime has no collect_action_records. verl-omni's pinned revision stays "
            "turn-based — see the duplex GRPO recipe for the pin-override instructions."
        )
    return DuplexOmni
