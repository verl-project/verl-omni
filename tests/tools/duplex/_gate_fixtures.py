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
"""Shared helpers for the standalone duplex gate tools' CPU tests.

The loader imports a gate script by path with ``tools/duplex`` on
``sys.path``, so the script's sibling imports (``deploy_config``,
``calibration``) resolve the way they do when the script runs from the
repository root. The registry fixture adapter is a one-stage duplex rollout
adapter with its framing declared, registered under a test-only key.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

from verl_omni.pipelines.model_base import OmniRolloutPipelineBase

_TOOLS = Path(__file__).resolve().parents[3] / "tools" / "duplex"
FIXTURE_PIPELINE_NAME = "fixture_duplex"


def load_gate(monkeypatch, name: str):
    """Import ``tools/duplex/<name>.py`` as a module, with the tool directory on ``sys.path``."""
    monkeypatch.syspath_prepend(str(_TOOLS))
    spec = importlib.util.spec_from_file_location(f"{name}_under_test", _TOOLS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def register_fixture_adapter(monkeypatch) -> str:
    """Register the fixture adapter under its pipeline name and return the name."""
    monkeypatch.setitem(OmniRolloutPipelineBase._registry, FIXTURE_PIPELINE_NAME, FixtureDuplexAdapter)
    return FIXTURE_PIPELINE_NAME


def gate_arguments(pipeline_name: str, output_path) -> list[str]:
    """A minimal gate argument list naming ``pipeline_name``, writing the report to ``output_path``."""
    return [
        "--model",
        "unused",
        "--episodes",
        "unused",
        "--pipeline-name",
        pipeline_name,
        "--output",
        str(output_path),
    ]


def recorded_duplex_omni(monkeypatch) -> tuple[dict, list]:
    """Patch ``DuplexOmni`` to a recorder; return its constructor kwargs and the built engines.

    The ``engines`` list carries each instance the recorder constructed, so a
    test can assert the builder under test returned that same object.
    """
    import vllm_omni.entrypoints.duplex_omni as duplex_omni

    seen: dict = {}
    engines: list = []

    class Recorder:
        def __init__(self, **kwargs):
            seen.update(kwargs)
            engines.append(self)

    monkeypatch.setattr(duplex_omni, "DuplexOmni", Recorder)
    return seen, engines


class FixtureDuplexAdapter(OmniRolloutPipelineBase):
    """A duplex rollout adapter with one stage and a recorded ``model_config`` passthrough."""

    duplex_rollout_supported = True
    duplex_sample_rate_hz = 16000
    duplex_unit_samples = 16000
    duplex_audio_embeddings_per_second = 10.0
    sees: dict = {}

    @classmethod
    def duplex_audio_tokens_for_samples(cls, sample_count: int) -> int:
        return max(0, int(sample_count)) // 1600

    @classmethod
    def duplex_session_config(cls, model_path, instructions=None):
        # The fixture session forwards the row's instructions, as a real
        # adapter whose engine plugin honours session instructions does.
        return {"instructions": instructions} if instructions else {}

    @classmethod
    def build_stage_configs(cls, pipeline_mode="thinker_only"):
        return [SimpleNamespace(stage_id=0)]

    @classmethod
    def deploy_config_overrides(cls, pipeline_mode="thinker_only"):
        return {"session_mode": "duplex"} if pipeline_mode == "duplex" else {}

    @classmethod
    def get_stage_engine_extras(cls, stage_id, pipeline_mode="thinker_only", *, model_config):
        cls.sees["model_config"] = model_config
        return {"model_arch": "FixtureThinker"} if stage_id == 0 else {}
