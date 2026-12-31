# Native Qwen3-Omni Talker replay reference

This example provides a numerical reference for codec-0 rollout and replay.
It takes projected Talker conditioning tensors from a caller and stores the
entire sampled sequence of codec frames. Codec-0 and naturally sampled EOS are
policy actions. The other codebooks supply next-frame conditioning and waveform
decoding. A truncated sequence has no synthetic EOS target.

Use incremental replay to match the native sampler's prefill and one-frame
forwards. The replay keeps the actor graph differentiable. The caller supplies
the model, same conditioning, sampling support and captured frames. Fixed policy
comparison uses the same weights and separately seeded codec-0 and residual
generators. The example is a reference for the later Megatron and serving
integrations.

Run the CPU checks from the repository root. They exercise native sampling,
minimum codec-0 length, EOS versus truncation, cached MoE replay and gradients.

```bash
TORCH_COMPILE_DISABLE=1 TORCHINDUCTOR_DISABLE=1 python -m pytest -q \
  tests/pipelines/test_qwen3_omni_talker_reference_on_cpu.py
```
