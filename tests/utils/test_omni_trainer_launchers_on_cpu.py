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
"""Strict Hydra composition caught num_warmup_batches after verl switched to watermark_batches."""

import gc
from importlib.util import find_spec

import pytest
from omegaconf import OmegaConf

from tests.trainer import launcher_utils
from tests.trainer.launcher_utils import ROOT, capture_launcher, compose_launcher

_E2E = ROOT / "tests/special_e2e"
_SCRIPT_ENV = {
    # Without a device mask this recipe probes /dev/davinci* before invoking the trainer.
    ROOT / "examples/diffusionnft_trainer/minimax_h3_image/run_minimax_h3_image_ocr_lora_npu.sh": {
        "ASCEND_RT_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7"
    },
    ROOT / "examples/dancegrpo_trainer/flux1/run_flux1_dev_dancegrpo_fullparam.sh": {"MOCK_NPU": "1"},
}
_RL_KERNEL = ROOT / "examples/flowgrpo_trainer/minimax_h3/run_minimax_h3_t2va_lora_v1_rlkernel.sh"
_QWEN_AVQA = ROOT / "examples/gspo_trainer/qwen3_omni/run_qwen3_omni_thinker_gspo_avqa_v1.sh"
_AUTO_DEVICES = (
    ROOT / "examples/flowgrpo_trainer/ltx2/run_ltx2_3_t2av_lora_v1.sh",
    ROOT / "examples/diffusionopd_trainer/ltx2/run_ltx2_3_t2av_opd_npu.sh",
    ROOT / "examples/dancegrpo_trainer/wan22/run_wan22_5b_t2v_hpsv3_auto.sh",
    _QWEN_AVQA,
)
_NON_TRAINERS = {
    ROOT / "examples/agenticllmgrpo_trainer/agent_llm/run_image_gen_tool_server.sh",
    ROOT / "examples/agenticllmgrpo_trainer/agent_llm/run_judge_image_tool_server.sh",
    ROOT / "examples/dpo_trainer/qwen3_omni/eval_vlm_as_judge.sh",
    ROOT / "examples/flowgrpo_trainer/reward_overrides.sh",
    _E2E / "lib_npu_e2e.sh",
    _E2E / "run_minimax_h3_lora_sync_tp2.sh",
}
_SCRIPTS = sorted((set((ROOT / "examples").rglob("*.sh")) | set(_E2E.rglob("*.sh"))) - _NON_TRAINERS)


launcher_root = pytest.fixture(scope="module")(launcher_utils.prepare_launchers)


@pytest.fixture(scope="module")
def launcher_inputs(launcher_root):
    root = launcher_root
    for directory in (
        "FL2VA",
        "transformer",
        "Ref2VA",
        "transformer_ref",
        "text_tokenizer",
        "tiny-random-qwen3-tts-16-codebooks",
        "data",
        "image",
        "video",
        "audio",
    ):
        (root / directory).mkdir()
    for media in ("image", "video", "audio"):
        for split in ("train", "test"):
            (root / media / f"{split}.parquet").touch()
    for path in (
        "config.json",
        "model_index.json",
        "pdd_config.json",
        "pdd_fused_heads.safetensors",
        "tiny-random-qwen3-tts-16-codebooks/config.json",
        "data/train.parquet",
        "data/validation.parquet",
        "data/speaker.json",
        "train.parquet",
        "val.parquet",
    ):
        (root / path).touch()

    paths = """
        STUDENT_MODEL TEACHER_MODEL MODEL_NAME ACTOR_PATH DATA_DIR MODEL_PATH TEACHER_PATH PROMPT_DIR
        QWEN21_MODEL_PATH QWEN21_OUTPUT_DIR QWEN21_REWARD_MODEL_PATH AES_TEACHER_PATH GENEVAL_TEACHER_PATH
        OCR_TEACHER_PATH PPOCR_MODEL_DIR PICKSCORE_PATH PICKSCORE_MODEL_PATH CLIP_H14_PATH WORK_DIR
    """
    env = dict.fromkeys(paths.split(), str(root))
    files = """
        TRAIN_FILE TRAIN_FILES VAL_FILE VAL_FILES HPSV2_PRETRAINED_PATH CUSTOM_REWARD_MODEL_PATH
        QWEN21_TRAIN_DATA QWEN21_VAL_DATA SPK_EMBED_PATH
    """
    for key in files.split():
        (root / key).touch()
        env[key] = str(root / key)
    env["SCORER_URL"] = "http://localhost/score"

    # Each Hydra compose builds thousands of short-lived nodes. A larger
    # young generation avoids repeated full scans of the imported ML stack.
    thresholds = gc.get_threshold()
    if 0 < thresholds[0] < 10_000:
        gc.set_threshold(10_000, *thresholds[1:])
    try:
        yield root, env
    finally:
        gc.set_threshold(*thresholds)


def test_capture_keeps_training_after_a_config_dump(monkeypatch, tmp_path):
    """A stdin-only helper, a config dump and a delay must not hide the training argv."""
    monkeypatch.setattr(launcher_utils, "ROOT", tmp_path)
    script = tmp_path / "examples/run.sh"
    script.parent.mkdir()
    script.write_text(
        "python3 <<'PY'\npass\nPY\n"
        "python3 -m verl_omni.trainer.main_omni -c job\n"
        "sleep 1\n"
        "python3 -u -m verl_omni.trainer.main_omni trainer.nnodes=2\n"
    )
    dump, training = capture_launcher(script, tmp_path)
    assert dump.cli.cfg == "job"
    assert training.cli.cfg is None
    assert training.cli.overrides == ["trainer.nnodes=2"]


@pytest.mark.parametrize(
    ("script", "args", "settings", "expected"),
    [
        *[
            pytest.param(
                path,
                ("cuda",) if path.name == "run_minimax_h3_imagebind_smoke.sh" else (),
                _SCRIPT_ENV.get(path, {}),
                None,
                id=str(path.relative_to(ROOT)),
            )
            for path in _SCRIPTS
        ],
        *[pytest.param(path, (), {"MOCK_NPU": "1"}, None, id=f"{path.stem}-npu") for path in _AUTO_DEVICES],
        pytest.param(
            _E2E / "run_minimax_h3_imagebind_smoke.sh", ("npu",), {}, ("trainer.device", "npu"), id="imagebind-npu"
        ),
        pytest.param(
            _E2E / "run_flowgrpo_qwen_image_21_veomni.sh",
            (),
            {"DEVICE_NAME": "npu"},
            ("trainer.device", "npu"),
            id="qwen21-npu",
        ),
        pytest.param(
            _E2E / "run_diffusion_teacher_smoke.sh",
            (),
            {"SMOKE": "async", "NUM_GPUS": "4"},
            ("trainer.v1.trainer_mode", "separate_async"),
            id="teacher-async",
        ),
        pytest.param(
            _E2E / "run_flowgrpo_boogu_image.sh",
            (),
            {"MODE": "edit"},
            ("data.max_prompt_length", 512),
            id="boogu-grpo-edit",
        ),
        pytest.param(
            _E2E / "run_diffusionnft_boogu_image.sh",
            (),
            {"MODE": "edit"},
            ("data.max_prompt_length", 512),
            id="boogu-nft-edit",
        ),
        pytest.param(
            ROOT / "examples/flowgrpo_trainer/minimax_h3/run_minimax_h3_t2va_lora_v1_npu.sh",
            (),
            {"TRAIN_ENGINE": "veomni", "ACTOR_SP": "1"},
            ("model_engine", "veomni_diffusion"),
            id="h3-veomni",
        ),
    ],
)
def test_trainer_launcher_composes(script, args, settings, expected, launcher_inputs):
    root, env = launcher_inputs
    calls = capture_launcher(script, root, *args, **(env | settings))
    training = [call for call in calls if call.cli.cfg is None]
    assert training, "launcher only dumped its config"
    if script.name in {
        "run_crd_sd35_ocr_resume.sh",
        "run_flowgrpo_qwen_image_v1_determinism_npu.sh",
        "run_qwen3_omni_true_on_policy_gate.sh",
    }:
        assert len(training) == 2
    for call in calls:
        if script == _RL_KERNEL and find_spec("rl_engine") is None:
            assert "+rl_kernel=h3_t2va_lora" in call.cli.overrides
            missing = r"\bpath=rl_engine\.integrations\.verl_omni\.hydra_config is not available\b"
            with pytest.raises(UserWarning, match=missing):
                compose_launcher(call)
            continue
        # OmniNFT's pkg://verl_omni.trainer.config initializes verl_omni on first import in each worker.
        # This can take over 3 s. Keep the real search path to check that Hydra can find diffusion_trainer.
        config = compose_launcher(call)
        assert OmegaConf.is_struct(config)
        if script == _RL_KERNEL:
            assert config.model_engine == "rl_kernel_h3"
        if script in _AUTO_DEVICES:
            npu = settings.get("MOCK_NPU") == "1"
            if script == _QWEN_AVQA:
                # Qwen omits trainer.device but detects the eight simulated Ascend 950DT devices.
                assert config.trainer.n_gpus_per_node == (8 if npu else 16)
            else:
                assert config.trainer.device == ("npu" if npu else "gpu")
                assert config.trainer.n_gpus_per_node > 0
        # Hydra allows + and ++ to create keys. Diffusion still uses this key, omni has removed it.
        if call.argv[1] == "verl_omni.trainer.main_omni":
            for mode in ("colocate_async", "separate_async"):
                assert "num_warmup_batches" not in config.trainer.v1.get(mode, {})
        if expected is not None and call.cli.cfg is None:
            key, value = expected
            assert OmegaConf.select(config, key) == value
