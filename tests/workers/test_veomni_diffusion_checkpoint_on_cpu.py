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
"""CPU checks for VeOmni diffusion LoRA checkpoints, on VeOmni's own Qwen-Image transformer."""

import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from verl.trainer.config import CheckpointConfig

# The engine imports veomni, which the CPU CI does not install.
pytest.importorskip("veomni")
veomni_lora = pytest.importorskip("veomni.lora")

from veomni.models.diffusers.qwen_image.qwen_image_transformer.configuration_qwen_image_transformer import (  # noqa: E402
    QwenImageTransformer2DModelConfig,
)
from veomni.models.diffusers.qwen_image.qwen_image_transformer.modeling_qwen_image_transformer import (  # noqa: E402
    QwenImageTransformer2DModel,
)

from tests.workers.veomni_lora_helpers import make_veomni_engine  # noqa: E402
from verl_omni.model_merger import ModelMergerConfig, merge_model  # noqa: E402
from verl_omni.workers.engine.fsdp.utils.fsdp_utils import export_fsdp_lora_adapter  # noqa: E402


@pytest.fixture(autouse=True)
def single_rank_process_group(tmp_path):
    torch.distributed.init_process_group("gloo", init_method=(tmp_path / "gloo").as_uri(), rank=0, world_size=1)
    yield
    torch.distributed.destroy_process_group()


def _transformer():
    config = QwenImageTransformer2DModelConfig(
        in_channels=16,
        out_channels=4,
        num_layers=1,
        attention_head_dim=16,
        num_attention_heads=1,
        joint_attention_dim=16,
        axes_dims_rope=(4, 6, 6),
        attn_implementation="eager",
    )
    return QwenImageTransformer2DModel(config)


def _checkpoint_manager(module, *, save_lora_only):
    """Return the manager the engine builds for ``module``."""
    engine = make_veomni_engine(module)
    engine._build_model_optimizer = lambda: None
    engine._is_offload_optimizer = False
    engine.optimizer = engine.lr_scheduler = None
    engine.model_config = SimpleNamespace(get_processor=lambda: None, trust_remote_code=False)
    engine.checkpoint_config = CheckpointConfig(
        save_contents=["model"], load_contents=["model"], save_lora_only=save_lora_only
    )
    engine.initialize()
    return engine.checkpoint_manager


@pytest.mark.parametrize("save_lora_only", [True, False])
def test_lora_checkpoint_reloads_and_exports(tmp_path, save_lora_only):
    config = veomni_lora.VeOmniLoraConfig(r=4, lora_alpha=12, target_modules=["to_q", "to_out.0"])
    module = veomni_lora.VeOmniLoraModel(_transformer(), config)
    fully_shard(module, mesh=init_device_mesh("cpu", (1,)))
    lora = {name: param for name, param in module.named_parameters() if "lora_" in name}
    with torch.no_grad():
        for param in lora.values():
            param.normal_()
    trained = {name: param.full_tensor().clone() for name, param in lora.items()}
    manager = _checkpoint_manager(module, save_lora_only=save_lora_only)
    checkpoint = tmp_path / "actor"

    manager.save_checkpoint(str(checkpoint), global_step=1)

    saved = torch.load(checkpoint / "model_world_size_1_rank_0.pt", weights_only=False)
    assert set(saved) == set(lora if save_lora_only else module.state_dict())

    with torch.no_grad():
        for param in lora.values():
            param.zero_()
    manager.load_checkpoint(str(checkpoint), del_local_after_load=False)
    reloaded = {name: param.full_tensor() for name, param in lora.items()}
    torch.testing.assert_close(reloaded, trained, rtol=0, atol=0)

    if save_lora_only:
        merge_config = ModelMergerConfig(
            operation="merge",
            backend="fsdp",
            local_dir=str(checkpoint),
            base_model="base",
            target_dir=str(tmp_path / "merged"),
            trust_checkpoint=True,
        )
        adapter = merge_model(merge_config).output_dir
    else:
        adapter = tmp_path / "adapter"
        export_fsdp_lora_adapter(checkpoint, adapter)
    adapter_config = json.loads((adapter / "adapter_config.json").read_text())
    assert (adapter_config["r"], adapter_config["lora_alpha"], adapter_config["task_type"]) == (4, 12, None)
    expected = {name.replace(".default.", "."): value for name, value in trained.items()}
    torch.testing.assert_close(load_file(adapter / "adapter_model.safetensors"), expected, rtol=0, atol=0)


def test_checkpoint_without_lora_is_unchanged(tmp_path):
    module = _transformer()
    checkpoint = tmp_path / "actor"

    _checkpoint_manager(module, save_lora_only=True).save_checkpoint(str(checkpoint), global_step=1)

    assert set(torch.load(checkpoint / "model_world_size_1_rank_0.pt", weights_only=False)) == set(module.state_dict())
    assert not (checkpoint / "lora_train_meta.json").exists()
