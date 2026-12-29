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

"""Compare live Editing Mini actor velocity to native rollout at identical inputs."""

import argparse
import gc
import json
from pathlib import Path

import torch
from peft import LoraConfig
from vllm_omni.diffusion.models.vidu_s3 import dense_backbone as native
from vllm_omni.diffusion.models.vidu_s3.utils import ViduS3EditingBackboneRequest
from vllm_omni.diffusion.models.vidu_s3.weights import ViduS3Checkpoint, validate_export

from verl_omni.pipelines.vidu_s3_diffusion_nft.editing_model import ViduS3EditingActor


def main() -> None:
    """Compare native and actor predictions around the first KV eviction on a local BF16 export."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists():
        parser.error("Choose a new report path")
    report = run_parity(args.root, args.device)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    print("PASS", args.report, flush=True)


def run_parity(root: Path, device: str) -> dict:
    """Check BF16 velocity, chunk-local cache reuse, final Euler reconstruction and gradient flow."""
    checkpoint = ViduS3Checkpoint.from_snapshot(root, "editing-mini", backbone_precision="bf16", validate=False)
    validate_export(checkpoint.backbone, "editing", "mini", precision=checkpoint.backbone_precision)
    config = json.loads((checkpoint.backbone / "config.json").read_text())
    model = native.ViduS3DenseBackbone(
        path=checkpoint.backbone, task="editing", device=device, gemm_backend=checkpoint.backbone_precision
    )
    n = model.sink_chunks + model.window_chunks + 2
    channels, h, w = config["video_channels"], 2, 2
    gen = torch.Generator().manual_seed(3)
    source = torch.randn(1, channels, n, h, w, generator=gen)
    refs = (torch.randn(1, channels, 1, h, w, generator=gen),)
    prompt = torch.randn(1, 4, config["text_dim"], generator=gen)
    mask = torch.tensor([[1, 1, 0, 1]], dtype=torch.bool)
    torch.manual_seed(17)
    records = []
    source_cache_hits = []
    initial_noise, clean_outputs = [], []
    original_denoise = model.editing_denoise

    def capture_denoise(video, *args, **kwargs):
        initial_noise.append(video.detach().cpu().T.reshape(1, channels, 1, h, w).contiguous())
        return original_denoise(video, *args, **kwargs)

    model.editing_denoise = capture_denoise
    orig = model.editing_step

    def capture(video, source_tokens, step, *a, **kw):
        source_cache_hits.append(kw.get("source_kv") is not None)
        output = orig(video, source_tokens, step, *a, **kw)

        def as_latent(x):
            return x.detach().cpu().T.reshape(1, channels, 1, h, w).contiguous()

        records.append((step, as_latent(video), as_latent(output[0])))
        return output

    model.editing_step = capture
    for i in range(n):
        req = ViduS3EditingBackboneRequest(source_latent=source, mode="decode")
        if i == 0:
            req = ViduS3EditingBackboneRequest(
                source_latent=source, prompt=prompt, prompt_mask=mask, reference_latents=refs, seed=11, mode="prefill"
            )
        result = model.infer(req)
        assert torch.isfinite(result).all()
        clean_outputs.append(result.detach().cpu())
    assert [r[0] for r in records] == [2, 1] * n
    assert source_cache_hits == [False, True] * n
    del result, model, capture, capture_denoise
    original_denoise = orig = None
    gc.collect()
    if device.startswith("npu"):
        torch.npu.empty_cache()
    actor = ViduS3EditingActor.from_pretrained(root, device=device)
    actor.add_adapter(LoraConfig(r=2, lora_alpha=2, target_modules=["x_qkv", "timestep_embed.linear1"]))
    prefix = torch.cat([records[2 * i + 1][1] for i in range(n)], dim=2)
    metrics = []
    for j in (0, 1):
        level = records[j::2]
        kwargs = dict(
            noisy_latent=torch.cat([record[1] for record in level], dim=2),
            timestep=torch.tensor(actor.timesteps[level[0][0]]),
            source_latents=source,
            reference_latents=refs,
            prompt=prompt,
            prompt_mask=mask,
            prefix_last_step_inputs=prefix[:, :, :-1],
        )
        with torch.no_grad():
            clip = actor(**kwargs).cpu()
        for i, (step, _, expected) in enumerate(level):
            predicted = clip[:, :, i : i + 1]
            delta = (predicted - expected).abs()
            rel_rmse = (delta.square().mean() / expected.square().mean().clamp_min(1e-12)).sqrt().item()
            metrics.append(dict(chunk=i, step=step, max_abs=delta.max().item(), relative_rmse=rel_rmse))
            if step == 1:
                # The sampler maintains a float32 accumulator and casts only the network input.
                t = actor.timesteps[step]
                x_t = initial_noise[i] + records[2 * i][2] * (t - actor.timesteps[2])
                torch.testing.assert_close(x_t - t * expected, clean_outputs[i], rtol=1e-5, atol=1e-5)
                error = (x_t - t * predicted - clean_outputs[i]).abs().max()
                metrics[-1]["x0_actor_max_abs"] = error.item()
            print(metrics[-1], flush=True)
            assert rel_rmse < 0.02 and torch.isfinite(predicted).all()
            if step == 1:
                torch.testing.assert_close(x_t - t * predicted, clean_outputs[i], rtol=1e-5, atol=1e-5)
    kwargs.update(
        noisy_latent=records[0][1],
        timestep=torch.tensor(actor.timesteps[2]),
        source_latents=source[:, :, :1],
        prefix_last_step_inputs=prefix[:, :, :0],
    )
    actor(**kwargs).square().mean().backward()
    grads = {
        k: p.grad.float().abs().max().item()
        for k, p in actor.named_parameters()
        if "lora_B" in k and p.grad is not None
    }
    assert any("timestep_embed" in k and v > 0 for k, v in grads.items())
    assert any("x_qkv" in k and v > 0 for k, v in grads.items())
    assert all(torch.isfinite(torch.tensor(v)) for v in grads.values())
    return dict(
        device=device,
        chunks=n,
        source_cache_hits=sum(source_cache_hits),
        velocity=metrics,
        lora_b_grad_max=grads,
    )


if __name__ == "__main__":
    main()
