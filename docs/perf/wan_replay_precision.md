# Wan replay storage precision

Last updated: 12/30/2026

Run a matched DanceGRPO replay to check how rounding stored latent endpoints affects the clipped objective. The benchmark uses the Wan training adapter, its shifted DanceGRPO scheduler, and the registered FlowGRPO loss. It samples the FP32 endpoint chain once per seed, then holds the current policy, old log-probabilities, timesteps and conditioning fixed across storage dtypes. The decoded endpoints return to FP32 for the scheduler and the DiT runs with BF16 weights.

## Run on CUDA

Create a `[batch, tokens, text_dim]` tensor from the matching Wan tokenizer and UMT5 text encoder. Zero the padding positions before saving it with `torch.save`. Use at least two prompts so the replay can exercise clipping with both advantage signs.

```python
import torch
from transformers import AutoTokenizer, UMT5EncoderModel

model_id = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
revision = "0fad780a534b6463e45facd96134c9f345acfa5b"
prompts = [
    "A small red sailboat drifts on calm water under a clear sky.",
    "A slow camera pan across golden grass and a stone wall.",
]
tokenizer = AutoTokenizer.from_pretrained(model_id, subfolder="tokenizer", revision=revision)
encoder = UMT5EncoderModel.from_pretrained(
    model_id, subfolder="text_encoder", revision=revision, dtype=torch.bfloat16
).eval().to("cuda")
inputs = tokenizer(prompts, padding=True, return_tensors="pt").to("cuda")
with torch.inference_mode():
    embeddings = encoder(**inputs).last_hidden_state
    torch.save((embeddings * inputs.attention_mask.unsqueeze(-1)).cpu(), "wan_prompt_embeds.pt")
```

```bash
for noise in 1.2 0.1; do
    python tools/wan_replay_precision/benchmark_wan_replay_precision.py \
        --model Wan-AI/Wan2.1-T2V-1.3B-Diffusers \
        --revision 0fad780a534b6463e45facd96134c9f345acfa5b \
        --prompt-embeds wan_prompt_embeds.pt \
        --latent-shape 3 32 48 --steps 12 --seeds 21 25 42 \
        --noise-level "$noise" --clip-ratio 0.0001 --output "wan-replay-${noise}.json"
done
```

## Interpret the report

- `latent_payload_bytes` counts the stored endpoints. The FP8 E4M3FN case includes one FP32 scale per sample and endpoint. The count excludes other fields and transport overhead.
- `changed_model_input_fraction` reports, per step, how often storage changes the BF16 latent input to the denoiser. Both endpoints still enter the FP32 scheduler after decoding.
- `sigmas` and `transition_std` are reported in step order. The latter is the effective standard deviation of the action under DanceGRPO. Compare rows at the same seed and step against the FP32 control. The 0.1 run uses deliberately smaller transition noise as a sensitivity check.
- `outside_clip_fraction` counts ratios outside the clip interval. `clipped_objective_changes` counts samples whose advantage-weighted loss takes a different clipping branch from the FP32 control.
- `projection_grad_relative_l2` compares gradients of the DiT output projection weight. A null value indicates a zero control gradient.

This experiment uses fixed signed advantages, T2V latent rollout, CFG disabled, and stochastic sampling at all evaluated steps. It studies on-policy numerical drift before an optimizer update. Training quality, TransferQueue round trips and full-step performance require separate measurements.
