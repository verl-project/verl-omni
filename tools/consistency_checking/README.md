# Diffusion consistency checking

Last updated: 12/24/2026

These tools compare saved training and rollout evidence. They separate numerical
log-probability differences from a declared scheduler-input contract violation;
module/operator localization uses the existing [#620 workflow](../../docs/perf/diffusion_consistency.md#escalate-to-module-level-localization).

| Entry | Purpose |
| --- | --- |
| `check_diffusion_consistency.py` | Validate pinned metadata and MSProbe dumps, then compare saved log probabilities on CPU. The existing `scripts/check_diffusion_consistency.py` command forwards here. |
| `replay_diffusion_trainer_capture.py` | Read shared trainer capture events and compare every saved driver row/timestep; diagnose recognized timestep/sigma contracts in saved engine probes. |
| `compare_tq_rollout.py` | Compare two independent V1 diffusion TransferQueue receipts for tensor equality and raw put submission order. |
| [Vidu S3 Editing Mini](#vidu-s3-editing-mini) | Compare BF16 velocities and the final Euler update across KV eviction, then check LoRA gradients. |
| [SD3.5 recipe](sd3/README.md) | Collect a fixed real rollout/actor first-forward pair, retain independent pins and replay it on CPU. |

For the normal V1 PPO/SDE trainer, enable the capture library through the existing
Ray `runtime_env.worker_process_setup_hook`; the [trainer capture guide](../../docs/perf/diffusion_consistency.md#capture-on-the-real-trainer-path)
lists the Hydra overrides and artifact contract. No nightly CI modification or
training-default change is required.

```bash
python3 tools/consistency_checking/replay_diffusion_trainer_capture.py \
  --root /absolute/capture-events \
  --output /absolute/fresh-report.json
```

Keep the report outside the capture root. An admitted report covers the saved
pairs/probes; it does not establish complete engine coverage, model-weight
identity or an automatic cross-backend module mapping. For fused/split modules,
retain paired MSProbe dumps and use the shared localization workflow rather than
adding a second model-specific mapping registry here.

### Compare independent V1 diffusion rollouts

For single-worker diagnostics, set `VERL_OMNI_TQ_ROLLOUT_CAPTURE_DIR` in the
Ray worker's environment. Use a fresh process and a different empty directory
with a unique basename for each run. Generate one seeded step with
`calculate_log_probs=true` and predefined generation-batch, prompt, session, and
output identities. After the TransferQueue put call returns normally, the worker
appends a JSONL receipt for the submitted payload and row sequence. It records
the native dtype, shape, and byte digest of the latent, timestep, and rollout
log-probability tensors. The receipt does not establish controller
acknowledgement and omits prompt text and tensor bytes. The flag is unset by
default.

```bash
python tools/consistency_checking/compare_tq_rollout.py \
    run-a/tq-rollout-123.jsonl run-b/tq-rollout-456.jsonl \
    --expected-rows expected-rows.json
```

Supply a JSON list of `[gen_batch_seq, prompt_index, session, output]` rows,
declared before running the fixture. The tool reports exact tensor equality by
identity and raw put submission order separately. Exit status 0 requires both
to agree and every tensor to be finite. The raw order check uses the worker's
submission sequence before trainer reordering or storage retrieval.

## Vidu S3 Editing Mini

Use a local Vidu S3 snapshot with the Editing Mini BF16 backbone and a matching
vLLM-Omni checkout with differentiable Editing modulation. The default package
pin predates this interface. Pick an unused report path.

```bash
python tools/consistency_checking/vidu_s3_editing_parity.py \
  --root /path/to/Vidu-S3 --device npu:0 --report /tmp/vidu-editing.json
```

The probe uses synthetic 2×2 latent grids and a masked prompt. It replays the
inputs to the last Euler step of earlier chunks, checks source KV reuse, and
compares both actor velocities for every chunk before and after the first eviction.
It does not run the VAE, score videos or update the model.
