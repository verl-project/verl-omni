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
import sys

import torch
from diffusers import StableDiffusion3Pipeline
from peft import LoraConfig, get_peft_model

from verl_omni.trainer.diffusion.diffusion_algos import TDMLoss
from verl_omni.trainer.diffusion.distillation.tdm import (
    effective_huber_c,
    flow_renoise,
    velocity_to_x0,
)

MODEL = os.environ.get("TDM_SMOKE_MODEL", "hf-internal-testing/tiny-sd3-pipe")
DEV = "cuda"
torch.manual_seed(0)

pipe = StableDiffusion3Pipeline.from_pretrained(MODEL, torch_dtype=torch.float32).to(DEV)
tr = pipe.transformer
targets = ["to_q", "to_k", "to_v", "to_out.0", "add_q_proj", "add_k_proj", "add_v_proj"]
lora = LoraConfig(r=8, lora_alpha=16, target_modules=targets, init_lora_weights=True)
tr = get_peft_model(tr, lora)
for name in ("fake", "ema"):
    tr.add_adapter(name, lora)


def adapter_params(name):
    tr.set_adapter(name)
    return [p for p in tr.parameters() if p.requires_grad]


opt_student = torch.optim.AdamW(adapter_params("default"), lr=1e-4)
opt_fake = torch.optim.AdamW(adapter_params("fake"), lr=1e-3)
tr.set_adapter("default")
n_student = sum(p.numel() for p in adapter_params("default"))
n_fake = sum(p.numel() for p in adapter_params("fake"))
print("params", n_student, n_fake, flush=True)

prompts = ["a photo of a cat", "a photo of a dog"]
with torch.no_grad():
    pe, npe, pooled, npooled = pipe.encode_prompt(
        prompts,
        prompts,
        prompts,
        negative_prompt=["", ""],
        negative_prompt_2=["", ""],
        negative_prompt_3=["", ""],
        do_classifier_free_guidance=True,
        num_images_per_prompt=1,
        max_sequence_length=64,
        device=DEV,
    )

B = 2
C = tr.config.in_channels
H = tr.config.sample_size
sigmas = torch.tensor([1.0, 0.75, 0.5, 0.25, 0.0], device=DEV)
timesteps = torch.tensor([999, 749, 499, 249, 0], device=DEV)

for step in range(5):
    x0 = torch.randn(B, C, H, H, device=DEV)
    noise0 = torch.randn_like(x0)
    states = torch.stack([(1 - s) * x0 + s * noise0 for s in sigmas], dim=1)  # [B,K+1,C,H,W]
    idx = torch.randint(1, len(sigmas) - 1, (B,), device=DEV)
    rows = torch.arange(B, device=DEV)
    xb = states[rows, idx]
    t_b = timesteps[idx]
    s_b = sigmas[idx]
    tau = 600
    s_tau = 0.6

    with torch.no_grad():
        tr.set_adapter("default")
        v = tr(hidden_states=xb, encoder_hidden_states=pe, pooled_projections=pooled, timestep=t_b, return_dict=False)[
            0
        ]
        v = v.chunk(2, dim=1)[0] if v.shape[1] != xb.shape[1] else v
        anchor = velocity_to_x0(xb, v, s_b)
    x_tau = flow_renoise(anchor, s_tau, torch.randn_like(anchor))

    tr.set_adapter("fake")
    v_fake = tr(
        hidden_states=x_tau,
        encoder_hidden_states=pe,
        pooled_projections=pooled,
        timestep=torch.full((B,), tau, device=DEV),
        return_dict=False,
    )[0]
    v_fake = v_fake.chunk(2, dim=1)[0] if v_fake.shape[1] != x_tau.shape[1] else v_fake
    fake_x0 = velocity_to_x0(x_tau, v_fake, s_tau)
    loss_fake, _ = TDMLoss.compute_loss(stage="fake_score", fake_x0=fake_x0, target_x0=anchor)
    loss_fake.backward()
    torch.nn.utils.clip_grad_norm_(adapter_params("fake"), 1.0)
    opt_fake.step()
    opt_fake.zero_grad(set_to_none=True)

    with torch.no_grad(), tr.disable_adapter():
        v_cond = tr(
            hidden_states=x_tau,
            encoder_hidden_states=pe,
            pooled_projections=pooled,
            timestep=torch.full((B,), tau, device=DEV),
            return_dict=False,
        )[0]
        v_cond = v_cond.chunk(2, dim=1)[0] if v_cond.shape[1] != x_tau.shape[1] else v_cond
        v_uncond = tr(
            hidden_states=x_tau,
            encoder_hidden_states=npe,
            pooled_projections=npooled,
            timestep=torch.full((B,), tau, device=DEV),
            return_dict=False,
        )[0]
        v_uncond = v_uncond.chunk(2, dim=1)[0] if v_uncond.shape[1] != x_tau.shape[1] else v_uncond
    v_teacher = v_uncond + 8.0 * (v_cond - v_uncond)
    teacher_x0 = velocity_to_x0(x_tau, v_teacher, s_tau)
    with torch.no_grad():
        tr.set_adapter("fake")
        v_fs = tr(
            hidden_states=x_tau,
            encoder_hidden_states=pe,
            pooled_projections=pooled,
            timestep=torch.full((B,), tau, device=DEV),
            return_dict=False,
        )[0]
        v_fs = v_fs.chunk(2, dim=1)[0] if v_fs.shape[1] != x_tau.shape[1] else v_fs
        fake_score_x0 = velocity_to_x0(x_tau, v_fs, s_tau)

    tr.set_adapter("default")
    v_student = tr(
        hidden_states=xb, encoder_hidden_states=pe, pooled_projections=pooled, timestep=t_b, return_dict=False
    )[0]
    v_student = v_student.chunk(2, dim=1)[0] if v_student.shape[1] != xb.shape[1] else v_student
    student_x0 = velocity_to_x0(xb, v_student, s_b)
    loss_student, metrics = TDMLoss.compute_loss(
        stage="student",
        student_x0=student_x0,
        teacher_x0=teacher_x0,
        fake_x0=fake_score_x0,
        sigma=torch.full((B,), s_tau, device=DEV),
        huber_c=float(effective_huber_c(C * H * H)),
        score_weight=1.0,
    )
    loss_student.backward()
    gn = torch.nn.utils.clip_grad_norm_(adapter_params("default"), 1.0)
    opt_student.step()
    opt_student.zero_grad(set_to_none=True)
    with torch.no_grad():
        tr.set_adapter("default")
        for src, dst in zip(adapter_params("default"), adapter_params("ema"), strict=True):
            dst.lerp_(src, 0.001)
    print(
        f"step {step} fake={float(loss_fake):.6f} student={float(loss_student):.6f} "
        f"grad={float(gn):.4f} displacement={float(metrics['tdm/displacement']):.4f}",
        flush=True,
    )
    if not (torch.isfinite(loss_fake) and torch.isfinite(loss_student)):
        print("NONFINITE", flush=True)
        sys.exit(1)

print("TDM GPU ALGO SMOKE PASS", flush=True)
