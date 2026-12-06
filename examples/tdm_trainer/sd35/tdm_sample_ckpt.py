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
import os
import re

import torch
import torch.distributed.tensor  # noqa: F401  (DTensor unpickling)
from diffusers import SD3Transformer2DModel, StableDiffusion3Pipeline
from peft import LoraConfig, get_peft_model
from torch.distributed.tensor import DTensor

MODEL = os.environ.get("TDM_SAMPLE_MODEL", "stabilityai/stable-diffusion-3.5-medium")
CKPT = os.environ.get(
    "TDM_SAMPLE_CKPT",
    "checkpoints/tdm/global_step_500/actor/model_world_size_1_rank_0.pt",
)
OUT = os.environ.get("TDM_SAMPLE_OUT", "tdm_samples")
os.makedirs(OUT, exist_ok=True)

world_size = re.search(r"world_size_(\d+)", os.path.basename(CKPT))
if world_size is not None and int(world_size.group(1)) > 1:
    raise SystemExit("This sampler loads single-rank checkpoints; merge the FSDP shards first.")

targets = ["to_q", "to_k", "to_v", "to_out.0", "add_q_proj", "add_k_proj", "add_v_proj", "to_add_out"]
lora = LoraConfig(r=32, lora_alpha=64, target_modules=targets, init_lora_weights=True)
transformer = SD3Transformer2DModel.from_pretrained(MODEL, subfolder="transformer", torch_dtype=torch.bfloat16)
peft_model = get_peft_model(transformer, lora)
for name in ("fake", "ema"):
    peft_model.add_adapter(name, lora)

state = torch.load(CKPT, map_location="cpu", weights_only=True)

state = {
    key.removeprefix("_fsdp_wrapped_module.").removeprefix("base_model.model."): (
        value.to_local() if isinstance(value, DTensor) else value
    )
    for key, value in state.items()
}
missing, unexpected = peft_model.base_model.model.load_state_dict(state, strict=False)
if unexpected or any("lora_" in key for key in missing):
    raise SystemExit(
        f"Checkpoint does not match the TDM LoRA model: {len(missing)} missing, {len(unexpected)} unexpected."
    )
print("missing", len(missing), "unexpected", len(unexpected), flush=True)

pipe = StableDiffusion3Pipeline.from_pretrained(MODEL, transformer=peft_model, torch_dtype=torch.bfloat16).to("cuda")
prompts = [
    "a photo of a cat",
    "a ceramic teapot on a wooden table",
    "a snowy mountain at sunrise",
    "a futuristic city skyline",
]
gen = torch.Generator(device="cuda").manual_seed(0)
with torch.no_grad():
    with peft_model.disable_adapter():
        base_images = pipe(prompts, num_inference_steps=4, guidance_scale=1.0, generator=gen).images
    peft_model.set_adapter("default")
    gen = torch.Generator(device="cuda").manual_seed(0)
    trained_images = pipe(prompts, num_inference_steps=4, guidance_scale=1.0, generator=gen).images

for i, (b, t) in enumerate(zip(base_images, trained_images, strict=True)):
    b.save(os.path.join(OUT, f"base_{i}.png"))
    t.save(os.path.join(OUT, f"trained_{i}.png"))
print("SAMPLES SAVED", OUT, flush=True)
