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
"""Guard the MiniCPM-o GSPO smoke's tiny model, AVQA splits and collocated pool."""

from pathlib import Path

import pytest

from tests.trainer.launcher_utils import (
    ROOT,
    assert_minicpm_gspo_config,
    capture_launcher,
    compose_launcher,
    prepare_launchers,
)

launcher_root = pytest.fixture(scope="module")(prepare_launchers)

_SCRIPT = ROOT / "tests/special_e2e/run_gspo_minicpmo_thinker_lora_v1_smoke.sh"


@pytest.mark.parametrize("gpus", [2, 4])
def test_smoke_uses_collocated_minicpm_gspo(launcher_root, gpus):
    (invocation,) = capture_launcher(_SCRIPT, launcher_root, NUM_GPUS=str(gpus))
    config = compose_launcher(invocation)
    assert_minicpm_gspo_config(invocation, config)
    policy = config.actor_rollout_ref
    assert policy.actor.strategy == policy.ref.strategy == "fsdp2"
    assert policy.rollout.tensor_model_parallel_size == config.trainer.n_gpus_per_node == gpus
    assert config.data.train_batch_size % policy.actor.ppo_mini_batch_size == 0
    assert policy.rollout.n >= 2
    assert policy.rollout.prompt_length == config.data.max_prompt_length + 64
    assert config.data.max_response_length >= 64
    assert config.trainer.save_freq == -1
    assert config.trainer.resume_mode == "disable"
    assert config.trainer.val_before_train is False


@pytest.mark.parametrize("missing", ["train", "validation", None])
def test_smoke_rebuilds_if_either_avqa_split_is_missing(launcher_root, tmp_path, missing):
    """The trainer opens both splits at setup even when val_before_train is false."""
    data_dir = tmp_path / "avqa"
    data_dir.mkdir()
    for split in ("train", "validation"):
        if split != missing:
            (data_dir / f"{split}.parquet").touch()
    (invocation,) = capture_launcher(_SCRIPT, launcher_root, DATA_DIR=str(data_dir))
    # Python tools are absent from the capture repo. Check their paths against the real checkout.
    repo = (launcher_root / "repo").resolve()
    builders = {(repo / argv[0]).resolve().relative_to(repo): argv for argv in invocation.builders if argv}
    model_builder = Path("tests/special_e2e/build_minicpmo_tiny_random.py")
    data_builder = Path("tests/special_e2e/create_dummy_minicpmo_avqa_data.py")
    assert model_builder in builders
    assert (ROOT / model_builder).is_file()
    assert (data_builder in builders) == (missing is not None)
    if missing is not None:
        assert (ROOT / data_builder).is_file()
        args = builders[data_builder]
        assert args[args.index("--output-dir") + 1] == str(data_dir)
