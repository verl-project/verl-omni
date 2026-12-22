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
"""Ascend ports of the GPU visual-reward manager integration cases."""

import os
import platform
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

_CANN_BATCH_INVARIANT_FLOOR = (9, 2, 0)


def _cann_roots() -> list[Path]:
    """Return candidate CANN install roots, mirroring vllm-ascend's cmake lookup order."""
    roots: list[Path] = []
    for var in ("ASCEND_HOME_PATH", "ASCEND_OPP_PATH"):
        value = os.environ.get(var)
        if value:
            roots.append(Path(value))
    if os.environ.get("ASCEND_OPP_PATH"):
        roots.append(Path(os.environ["ASCEND_OPP_PATH"]).parent)
    return roots or [Path("/usr/local/Ascend/ascend-toolkit/latest")]


def _read_cann_version(path: Path) -> tuple[int, ...] | None:
    if not path.is_file():
        return None
    match = re.search(
        r"^version\s*=\s*(\d+(?:\.\d+)*)", path.read_text(errors="replace"), flags=re.MULTILINE | re.IGNORECASE
    )
    return _padded_version(match.group(1)) if match else None


def _padded_version(text: str) -> tuple[int, ...]:
    version = tuple(int(part) for part in text.split("."))
    return version + (0,) * max(0, len(_CANN_BATCH_INVARIANT_FLOOR) - len(version))


def _cann_version() -> tuple[int, ...] | None:
    """Return the installed CANN toolkit version, or None when no version source is found."""
    arch_dir = f"{platform.machine()}-linux"
    for root in _cann_roots():
        for name in ("version.info", "ascend_toolkit_install.info"):
            for path in (root / name, root / "latest" / name, root / arch_dir / name):
                version = _read_cann_version(path)
                if version is not None:
                    return version
    # Image layouts that name the install root after the toolkit version.
    for root in _cann_roots():
        match = re.search(r"cann-(\d+(?:\.\d+)+)", str(root))
        if match:
            return _padded_version(match.group(1))
    return None


def _below_cann_floor(version: tuple[int, ...] | None) -> bool:
    return version is not None and version < _CANN_BATCH_INVARIANT_FLOOR


_CANN_VERSION = _cann_version()
# vllm-ascend batch invariance calls set_deterministic_level(3), which CANN below the floor rejects.
requires_cann_92 = pytest.mark.skipif(
    _below_cann_floor(_CANN_VERSION),
    reason=(
        "vllm-ascend batch invariance needs CANN >= 9.2.0 for set_deterministic_level(3); found "
        f"{'unknown' if _CANN_VERSION is None else '.'.join(map(str, _CANN_VERSION))}"
    ),
)


@pytest.fixture(scope="module")
def npu_reward_inspection_cache(tmp_path_factory):
    """Start cold once per module; retain inspection results across server restarts."""
    return tmp_path_factory.mktemp("reward-registry")


@pytest.fixture
def npu_reward_checkpoint(monkeypatch, npu_reward_inspection_cache):
    """Prepare a reusable checkpoint and a module-owned model-inspection cache.

    NPU_REWARD_MODEL_PATH selects a test-owned checkpoint directory. The builder
    rejects unrelated or incomplete contents. The first server exercises cold
    inspection; monkeypatch restores the environment after each test.
    """
    try:
        requested = int(os.environ.get("NUM_NPUS", "8"))
    except ValueError:
        pytest.fail("NUM_NPUS must be an integer.")
    if requested < 2 or requested % 2:
        pytest.fail("NUM_NPUS must be even and at least two.")

    visible_devices = os.environ.get("ASCEND_RT_VISIBLE_DEVICES") or ",".join(str(i) for i in range(requested))
    env_vars = {
        "DEVICE_NAME": "npu",
        "ASCEND_RT_VISIBLE_DEVICES": visible_devices,
        "ASCEND_VISIBLE_DEVICES": os.environ.get("ASCEND_VISIBLE_DEVICES") or visible_devices,
        "RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES": os.environ.get(
            "RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES", "1"
        ),
        "HCCL_NPU_SOCKET_PORT_RANGE": os.environ.get("HCCL_NPU_SOCKET_PORT_RANGE") or "auto",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "VLLM_ASCEND_ENABLE_NZ": "0",
        "VLLM_CACHE_ROOT": str(npu_reward_inspection_cache),
    }
    for key, value in env_vars.items():
        monkeypatch.setenv(key, value)

    import torch
    import torch_npu  # noqa: F401

    if not torch.npu.is_available() or requested > torch.npu.device_count():
        pytest.fail("The standalone reward smoke requires at least NUM_NPUS visible Ascend NPUs.")

    from tests.reward_loop.build_qwen25_vl_reward_tiny_random import ensure_tiny_qwen25_vl_reward_checkpoint

    model_path = Path(
        os.environ.get("NPU_REWARD_MODEL_PATH", "~/.cache/verl-omni-npu-smoke/Qwen2.5-VL-Reward-NPU")
    ).expanduser()
    model_path = ensure_tiny_qwen25_vl_reward_checkpoint(model_path).resolve()
    print(f"Reward model-inspection cache: {env_vars['VLLM_CACHE_ROOT']}")
    return requested, model_path


def _tiny_reward_engine_kwargs():
    # One 512-token BF16 sequence needs 1 MiB at TP=1. A fixed budget leaves
    # block headroom without sampling free memory during concurrent CI startup.
    return {
        "kv_cache_memory_bytes": 64 * 1024**2,
        "limit_mm_per_prompt": {"image": 1, "video": 0},
        "mm_processor_kwargs": {"min_pixels": 56 * 56, "max_pixels": 112 * 112},
    }


@pytest.fixture
def standalone_rendezvous_dir():
    with TemporaryDirectory(prefix="verl-gloo-", dir="/tmp") as directory:
        yield directory


def test_standalone_reward_engine_npu(npu_reward_checkpoint, standalone_rendezvous_dir):
    """Start dedicated TP=2 reward replicas and score three synthetic images.

    Check every /v1/models endpoint, finite (3, 1) OCR scores in [0, 1], and one
    text response per image. Random weights exercise execution, not OCR quality.
    Servers stay resident; reward offload and sleep/wake are outside this case.
    """
    import ray
    import requests
    import torch
    from hydra import compose, initialize_config_dir
    from omegaconf import open_dict
    from verl.experimental.reward_loop import RewardLoopManager
    from verl.protocol import DataProto
    from verl.utils import hf_tokenizer
    from verl.workers.rollout.replica import RolloutMode

    requested, model_path = npu_reward_checkpoint
    if ray.is_initialized():
        pytest.fail("Run this test without an existing Ray connection.")

    repo_root = Path(__file__).resolve().parents[2]
    with initialize_config_dir(config_dir=str(repo_root / "verl_omni/trainer/config"), version_base="1.3"):
        config = compose(config_name="diffusion_trainer")
    config.trainer.device = "npu"
    config.trainer.n_gpus_per_node = requested
    config.actor_rollout_ref.model.path = str(model_path)
    config.actor_rollout_ref.model.tokenizer_path = str(model_path)
    config.reward.num_workers = 1
    config.reward.custom_reward_function.path = str(repo_root / "verl_omni/utils/reward_score/genrm_ocr.py")
    config.reward.custom_reward_function.name = "compute_score_ocr"
    reward = config.reward.reward_model
    reward.enable = True
    reward.enable_resource_pool = True
    reward.n_gpus_per_node = requested
    reward.nnodes = 1
    reward.model_path = str(model_path)
    rollout = reward.rollout
    rollout.name = "vllm"
    rollout.tensor_model_parallel_size = 2
    rollout.dtype = "bfloat16"
    rollout.load_format = "safetensors"
    rollout.gpu_memory_utilization = 0.25
    rollout.enforce_eager = True
    rollout.free_cache_engine = False
    rollout.skip_tokenizer_init = False
    rollout.max_model_len = 512
    rollout.max_num_batched_tokens = 512
    rollout.max_num_seqs = 1
    rollout.prompt_length = 256
    rollout.response_length = 8
    rollout.enable_prefix_caching = False
    with open_dict(rollout.engine_kwargs):
        rollout.engine_kwargs.vllm = _tiny_reward_engine_kwargs()

    env_vars = {
        key: os.environ[key]
        for key in (
            "ASCEND_RT_VISIBLE_DEVICES",
            "ASCEND_VISIBLE_DEVICES",
            "VLLM_CACHE_ROOT",
            "HCCL_NPU_SOCKET_PORT_RANGE",
        )
        if key in os.environ
    }
    env_vars.update(
        {
            "VERL_SMOKE_FILESTORE_DIR": standalone_rendezvous_dir,
            "PYTHONPATH": os.pathsep.join(filter(None, (str(repo_root), os.getenv("PYTHONPATH")))),
            "DEVICE_NAME": "npu",
            "RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES": os.environ.get(
                "RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES", "1"
            ),
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "VLLM_ASCEND_ENABLE_NZ": "0",
        }
    )
    ray.init(
        address="local",
        num_cpus=min(os.cpu_count() or 16, 32),
        include_dashboard=False,
        runtime_env={
            "env_vars": env_vars,
            "worker_process_setup_hook": "tests.smoke_rendezvous.configure_gloo_file_store",
        },
    )
    try:
        assert ray.cluster_resources().get("NPU", 0) >= requested
        manager = RewardLoopManager(config)
        engine = manager.reward_model_manager
        assert engine is not None and engine.resource_pool is None
        assert len(engine.rollout_replicas) == requested // 2
        for replica in engine.rollout_replicas:
            assert replica.is_reward_model and replica.rollout_mode == RolloutMode.STANDALONE
        with requests.Session() as session:
            session.trust_env = False
            for address in engine.server_addresses:
                response = session.get(f"http://{address}/v1/models", timeout=30)
                response.raise_for_status()
                assert str(model_path) in {entry["id"] for entry in response.json()["data"]}

        tokenizer = hf_tokenizer(str(model_path))
        prompt = torch.tensor(tokenizer.encode("Read the text in this image."), dtype=torch.long)
        batch_size = 3
        data = DataProto.from_dict(
            tensors={
                "input_ids": prompt.unsqueeze(0).repeat(batch_size, 1),
                "responses": (torch.arange(batch_size * 3 * 56 * 56) % 256)
                .to(torch.uint8)
                .reshape(batch_size, 3, 56, 56),
            },
            non_tensors={
                "data_source": ["ocr"] * batch_size,
                "reward_model": [{"ground_truth": "OCR"}] * batch_size,
                "media_kind": ["image"] * batch_size,
                "extra_info": [{} for _ in range(batch_size)],
            },
        )
        output = manager.compute_rm_score(data)
        scores = output.batch["rm_scores"]
        assert scores.shape == (batch_size, 1)
        assert torch.isfinite(scores).all() and ((scores >= 0) & (scores <= 1)).all()
        responses = output.non_tensor_batch["genrm_response"]
        assert len(responses) == batch_size and all(isinstance(text, str) for text in responses)
        print(f"Standalone reward replicas: {len(engine.rollout_replicas)}; scored images: {batch_size}")
        print(f"OCR scores: {scores.flatten().tolist()}; model responses: {responses.tolist()}")
    finally:
        ray.shutdown()


def _reward_runtime_env() -> dict[str, dict[str, str]]:
    """Forward the isolated fixture's environment to fresh reward workers."""
    names = (
        "DEVICE_NAME",
        "ASCEND_RT_VISIBLE_DEVICES",
        "ASCEND_VISIBLE_DEVICES",
        "RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES",
        "HCCL_NPU_SOCKET_PORT_RANGE",
        "HF_HUB_OFFLINE",
        "TRANSFORMERS_OFFLINE",
        "TOKENIZERS_PARALLELISM",
        "VLLM_ASCEND_ENABLE_NZ",
        "VLLM_CACHE_ROOT",
        "PYTHONPATH",
    )
    return {"env_vars": {name: os.environ[name] for name in names if name in os.environ}}


def _deterministic_reward_config(model_path: Path, *, num_replicas: int, seed: int):
    """Preserve GPU smoke topology: one TP=2 replica or two TP=1 replicas."""
    from hydra import compose, initialize_config_dir
    from omegaconf import open_dict

    repo_root = Path(__file__).resolve().parents[2]
    with initialize_config_dir(config_dir=str(repo_root / "verl_omni/trainer/config"), version_base="1.3"):
        config = compose(config_name="diffusion_trainer")
    config.trainer.device = "npu"
    config.trainer.n_gpus_per_node = 2
    config.actor_rollout_ref.model.path = str(model_path)
    config.actor_rollout_ref.model.tokenizer_path = str(model_path)
    config.reward.num_workers = 1
    config.reward.custom_reward_function.path = str(repo_root / "verl_omni/utils/reward_score/genrm_ocr.py")
    config.reward.custom_reward_function.name = "compute_score_ocr"
    reward = config.reward.reward_model
    reward.enable = True
    reward.enable_resource_pool = True
    reward.n_gpus_per_node = 2
    reward.nnodes = 1
    reward.model_path = str(model_path)
    rollout = reward.rollout
    rollout.name = "vllm"
    rollout.tensor_model_parallel_size = 2 if num_replicas == 1 else 1
    rollout.dtype = "bfloat16"
    rollout.load_format = "safetensors"
    rollout.gpu_memory_utilization = 0.25
    rollout.enforce_eager = True
    rollout.free_cache_engine = False
    rollout.skip_tokenizer_init = False
    rollout.max_model_len = 512
    rollout.max_num_batched_tokens = 512
    rollout.max_num_seqs = 1
    rollout.prompt_length = 256
    rollout.response_length = 8
    rollout.enable_prefix_caching = False
    rollout.full_determinism = True
    rollout.seed = seed
    with open_dict(rollout.engine_kwargs):
        rollout.engine_kwargs.vllm = _tiny_reward_engine_kwargs()
    return config


def _ocr_samples(model_path: Path):
    """Use fixed 56x56 inputs within the tiny Ascend model's context limit."""
    import torch
    from verl.protocol import DataProto
    from verl.utils import hf_tokenizer

    tokenizer = hf_tokenizer(str(model_path))
    prompt = torch.tensor(tokenizer.encode("Read the text in this image."), dtype=torch.long)
    generator = torch.Generator().manual_seed(42)
    return DataProto.from_dict(
        tensors={
            "input_ids": prompt.unsqueeze(0).repeat(3, 1),
            "responses": torch.randint(0, 256, (3, 3, 56, 56), dtype=torch.uint8, generator=generator),
        },
        non_tensors={
            "data_source": ["ocr"] * 3,
            "reward_model": [{"ground_truth": "OCR"}] * 3,
            "media_kind": ["image"] * 3,
            "extra_info": [{} for _ in range(3)],
        },
    )


def _run_reward_with_seed(model_path: Path, data, *, num_replicas: int):
    """Score once in a fresh Ray cluster with independent reward servers."""
    import ray
    from verl.experimental.reward_loop import RewardLoopManager
    from verl.workers.rollout.replica import RolloutMode

    if ray.is_initialized():
        pytest.fail("Run reward determinism without an existing Ray connection.")
    ray.init(
        address="local",
        num_cpus=min(os.cpu_count() or 16, 32),
        include_dashboard=False,
        runtime_env=_reward_runtime_env(),
    )
    try:
        assert ray.cluster_resources().get("NPU", 0) >= 2
        manager = RewardLoopManager(_deterministic_reward_config(model_path, num_replicas=num_replicas, seed=42))
        engine = manager.reward_model_manager
        assert engine is not None and engine.resource_pool is None
        assert len(engine.rollout_replicas) == num_replicas
        for replica in engine.rollout_replicas:
            assert replica.is_reward_model and replica.rollout_mode == RolloutMode.STANDALONE
        return manager.compute_rm_score(data)
    finally:
        ray.shutdown()


def _assert_reward_determinism(model_path: Path, *, num_replicas: int) -> None:
    """Keep bitwise score equality and exact response equality across restarts."""
    import torch

    data = _ocr_samples(model_path)
    first = _run_reward_with_seed(model_path, data, num_replicas=num_replicas)
    second = _run_reward_with_seed(model_path, data, num_replicas=num_replicas)
    assert len(first) == len(second) == len(data)
    for index, (left, right) in enumerate(zip(first, second, strict=True)):
        assert left.batch["rm_scores"].numel() > 0
        assert torch.isfinite(left.batch["rm_scores"]).all()
        assert torch.equal(left.batch["rm_scores"], right.batch["rm_scores"]), (
            f"[replicas={num_replicas}] same-seed rm_scores[{index}] differ: "
            f"{left.batch['rm_scores']} vs {right.batch['rm_scores']}"
        )
        assert left.non_tensor_batch["genrm_response"] == right.non_tensor_batch["genrm_response"], (
            f"[replicas={num_replicas}] same-seed genrm_response[{index}] differs: "
            f"{left.non_tensor_batch['genrm_response']} vs {right.non_tensor_batch['genrm_response']}"
        )


@requires_cann_92
def test_deterministic_reward_reproducibility_single_replica_npu(npu_reward_checkpoint):
    """Port GPU deterministic reward scoring with one independent TP=2 replica."""
    _, model_path = npu_reward_checkpoint
    _assert_reward_determinism(model_path, num_replicas=1)


@requires_cann_92
def test_deterministic_reward_reproducibility_multi_replica_npu(npu_reward_checkpoint):
    """Port GPU deterministic reward scoring with two independent TP=1 replicas."""
    _, model_path = npu_reward_checkpoint
    _assert_reward_determinism(model_path, num_replicas=2)


def test_rule_reward_npu(npu_reward_checkpoint):
    """Port JPEG rule scoring without starting a reward-model server."""
    import ray
    import torch
    from hydra import compose, initialize_config_dir
    from verl.experimental.reward_loop import RewardLoopManager
    from verl.utils import hf_tokenizer

    from tests.reward_loop.test_visual_reward_manager import create_data_samples

    requested, model_path = npu_reward_checkpoint
    if ray.is_initialized():
        pytest.fail("Run rule reward scoring without an existing Ray connection.")
    repo_root = Path(__file__).resolve().parents[2]
    with initialize_config_dir(config_dir=str(repo_root / "verl_omni/trainer/config"), version_base="1.3"):
        config = compose(config_name="diffusion_trainer")
    config.trainer.device = "npu"
    config.trainer.n_gpus_per_node = requested
    config.actor_rollout_ref.model.path = str(model_path)
    config.actor_rollout_ref.model.tokenizer_path = str(model_path)
    config.reward.num_workers = 1
    config.reward.reward_model.enable = False
    ray.init(
        address="local",
        num_cpus=min(os.cpu_count() or 16, 32),
        include_dashboard=False,
        runtime_env=_reward_runtime_env(),
    )
    try:
        manager = RewardLoopManager(config)
        tokenizer = hf_tokenizer(str(model_path))
        data = create_data_samples(tokenizer, data_source="jpeg_compressibility")
        output = manager.compute_rm_score(data)
        assert len(output) == len(data)
        for sample in output:
            scores = sample.batch["rm_scores"]
            assert scores.numel() > 0, "Rule reward must produce a score per sample."
            assert torch.isfinite(scores).all(), f"Nonfinite JPEG rule reward scores: {scores}"
    finally:
        ray.shutdown()
