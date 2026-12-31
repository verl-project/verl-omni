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
"""CPU tests for ``tools/duplex/deploy_config.py``.

The registry-driven deploy-config writer, the gate engine kwargs, the
sampling arguments and the standalone session driver the two gates share.
"""

import asyncio
from pathlib import Path

import pytest
import yaml

from tests.tools.duplex._gate_fixtures import (
    FIXTURE_PIPELINE_NAME,
    FixtureDuplexAdapter,
    load_gate,
    recorded_duplex_omni,
    register_fixture_adapter,
)
from verl_omni.pipelines.model_base import OmniRolloutPipelineBase


@pytest.fixture
def tool(monkeypatch):
    return load_gate(monkeypatch, "deploy_config")


@pytest.fixture
def registered(monkeypatch) -> str:
    return register_fixture_adapter(monkeypatch)


def test_write_resolves_the_adapter_by_pipeline_name_and_passes_the_model_config(tool, registered, tmp_path):
    model_config = object()
    path = tool.write_duplex_deploy_config(
        tmp_path / "nested" / "deploy.yaml", pipeline_name=registered, model_config=model_config
    )
    assert Path(path).exists()
    deploy = yaml.safe_load(Path(path).read_text())
    assert deploy["pipeline"] == registered
    assert deploy["session_mode"] == "duplex"
    assert deploy["async_chunk"] is False  # single-stage duplex has no next stage to stream into
    assert [stage["stage_id"] for stage in deploy["stages"]] == [0]
    assert deploy["stages"][0]["tensor_parallel_size"] == 1
    assert deploy["stages"][0]["engine_extras"] == {"model_arch": "FixtureThinker"}
    assert FixtureDuplexAdapter.sees["model_config"] is model_config
    # TP is per stage and overridable.
    again = tool.write_duplex_deploy_config(
        tmp_path / "tp2.yaml", pipeline_name=registered, model_config=model_config, tensor_parallel_size=2
    )
    assert yaml.safe_load(Path(again).read_text())["stages"][0]["tensor_parallel_size"] == 2


def test_unregistered_pipeline_name_is_refused(tool, monkeypatch, tmp_path):
    monkeypatch.delitem(OmniRolloutPipelineBase._registry, FIXTURE_PIPELINE_NAME, raising=False)
    target = tmp_path / "unused.yaml"
    unregistered = f"no rollout adapter is registered for pipeline_name='{FIXTURE_PIPELINE_NAME}'"
    with pytest.raises(ValueError, match=unregistered):
        tool.write_duplex_deploy_config(target, pipeline_name=FIXTURE_PIPELINE_NAME, model_config=None)
    assert not target.exists()


def test_adapter_without_duplex_rollout_is_refused(tool, registered, monkeypatch, tmp_path):
    class TurnOnlyAdapter(FixtureDuplexAdapter):
        duplex_rollout_supported = False

    monkeypatch.setitem(OmniRolloutPipelineBase._registry, "fixture_turn_only", TurnOnlyAdapter)
    with pytest.raises(
        ValueError, match="rollout adapter 'fixture_turn_only' does not declare duplex_rollout_supported"
    ):
        tool.write_duplex_deploy_config(tmp_path / "unused.yaml", pipeline_name="fixture_turn_only", model_config=None)
    assert tool.resolve_duplex_adapter(registered) is FixtureDuplexAdapter


def test_deploy_config_path_defaults_next_to_the_output(tool, registered, tmp_path):
    path = tool.write_deploy_config_for(
        output_path=tmp_path / "out.json", deploy_config=None, pipeline_name=registered, model_config=None
    )
    assert path == str(tmp_path / "out.deploy.yaml")
    deploy = yaml.safe_load(Path(path).read_text())
    assert deploy["session_mode"] == "duplex"
    assert deploy["async_chunk"] is False
    explicit = tmp_path / "elsewhere" / "deploy.yaml"
    assert tool.write_deploy_config_for(
        output_path=tmp_path / "out.json", deploy_config=explicit, pipeline_name=registered, model_config=None
    ) == str(explicit)


def test_stage_init_timeout_is_env_overridable(tool, monkeypatch):
    monkeypatch.delenv(tool.STAGE_INIT_TIMEOUT_ENV, raising=False)
    assert tool.stage_init_timeout_from_env() == tool.STAGE_INIT_TIMEOUT_DEFAULT == 1800
    monkeypatch.setenv(tool.STAGE_INIT_TIMEOUT_ENV, "900")
    assert tool.stage_init_timeout_from_env() == 900


def test_gate_engine_disables_prefix_caching_and_pins_the_kv_window(tool, monkeypatch):
    seen, engines = recorded_duplex_omni(monkeypatch)
    engine = tool.build_duplex_gate_engine(
        model="fixture-model",
        deploy_config="/tmp/deploy.yaml",
        tensor_parallel_size=1,
        gpu_memory_utilization=0.35,
        stage_init_timeout=1800,
    )
    assert engines == [engine]  # the builder returns the constructed engine
    assert seen == {
        "model": "fixture-model",
        "trust_remote_code": True,
        "tensor_parallel_size": 1,
        "gpu_memory_utilization": 0.35,
        "enforce_eager": True,
        "enable_prefix_caching": False,
        "max_model_len": 8192,
        "max_num_batched_tokens": 8192,
        "deploy_config": "/tmp/deploy.yaml",
        "stage_init_timeout": 1800,
        "init_timeout": 1800,
    }


def test_duplex_engine_kwargs_seed_init_timeout_from_the_stage_budget(tool):
    """The orchestrator timeout follows the stage budget and never drops below the engine's 600 s floor."""

    def kwargs(stage_init_timeout):
        return tool.duplex_engine_kwargs(
            model="m",
            deploy_config="d",
            tensor_parallel_size=1,
            gpu_memory_utilization=0.3,
            stage_init_timeout=stage_init_timeout,
        )

    assert kwargs(1800)["init_timeout"] == 1800
    assert kwargs(300)["init_timeout"] == 600


def test_sampling_arguments_feed_the_run_spec_contract(tool):
    parser = tool.argparse.ArgumentParser()
    tool.add_sampling_arguments(parser)
    defaults = tool.sampling_params(parser.parse_args([]))
    assert defaults == {"temperature": 0.7, "top_p": None, "top_k": None}  # unset keeps the plugin's defaults
    overridden = tool.sampling_params(parser.parse_args(["--temperature", "1.0", "--top-p", "0.8", "--top-k", "20"]))
    assert overridden == {"temperature": 1.0, "top_p": 0.8, "top_k": 20}


def test_standalone_driver_carries_what_run_duplex_episode_reads(tool, monkeypatch):
    """The stand-in server carries what ``run_duplex_episode`` reads: the engine client and ``engine_kwargs``.

    A missing one would fail before the engine is touched; here the engine's own refusal is what surfaces.
    """
    from verl_omni.agent_loop.omni_duplex_agent_loop import duplex_run_spec
    from verl_omni.workers.rollout.vllm.duplex_strategy import DuplexEpisodeError, DuplexStrategy

    class RefusingEngine:
        def open_session(self, config):
            raise RuntimeError("no engine on a CPU host")

    monkeypatch.delenv("VERL_OMNI_DUPLEX_MAX_OPEN_SESSIONS_PER_WORKER", raising=False)
    driver = tool.standalone_duplex_driver(RefusingEngine())
    assert isinstance(driver, DuplexStrategy)
    episode = {
        "episode_id": "ep-1",
        "axis": "turn",
        "event": {"axis": "turn", "user_turn_end_s": 1.0},
        "chunks": [{"pcm": [0.0] * 16000, "is_speech": False}],
        "sample_rate_hz": 16000,
        "unit_samples": 16000,
    }
    run_spec = duplex_run_spec(
        episode,
        seed=1,
        sampling_params={"temperature": 0.7},
        adapter=FixtureDuplexAdapter,
        model_path=None,
        instructions="",
    )
    with pytest.raises(DuplexEpisodeError, match="no engine on a CPU host"):
        asyncio.run(driver.run_duplex_episode(run_spec))
