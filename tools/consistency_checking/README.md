# Diffusion consistency checking

Last updated: 12/31/2026

These tools compare saved training and rollout evidence. They separate numerical
log-probability differences from a declared scheduler-input contract violation;
module/operator localization uses the existing [#620 workflow](../../docs/perf/diffusion_consistency.md#escalate-to-module-level-localization).

| Entry | Purpose |
| --- | --- |
| `check_diffusion_consistency.py` | Validate pinned metadata and MSProbe dumps, then compare saved log probabilities on CPU. |
| `replay_diffusion_trainer_capture.py` | Read shared trainer capture events and compare every saved driver row/timestep; diagnose recognized timestep/sigma contracts in saved engine probes. |
| `compare_rollout_artifacts.py` | Compare decoded JPEGs, normalized per-sample records and dump order against a single-step fixture. |
| `compare_tq_rollout.py` | Compare two independent V1 diffusion TransferQueue receipts for tensor equality and raw put submission order. |
| [Step-1 capture](#capture-step-1-training) | Record the first V1 sync actor updates and their inputs for CPU comparison. |
| `compare_step1_training.py` | Compare two saved step-1 training batches and their optimizer updates against an independent fixture on CPU. |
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

### Compare V1 rollout images and records

For one saved step, use separate, fresh `trainer.rollout_data_dir` directories
with `trainer.rollout_data_save_freq=1` and `trainer.rollout_data_max_samples=null`.
Wait for both dumps to finish. Run the offline check with Python and Pillow.

Define `fixture.json` from the planned inputs and sampling configuration,
independently of both dumps. For two prompts and two samples per prompt use
the following layout.

```json
{
  "step": 1,
  "prompts": [
    {"position": [0, 0], "input": "red boat", "slots": [[0, 0], [1, 0]]},
    {"position": [0, 1], "input": "orange cat", "slots": [[0, 0], [1, 0]]}
  ]
}
```

Set `input` to the exact text from decoding the planned prompt tokens with
`skip_special_tokens=True`. Tokenization can change case, spaces or punctuation.
Each decoded input must identify one `[gen_batch_seq, prompt_index]` position.
Each slot supplies the `[session, output]` suffix of the V1 `uid`. The prompt
and slot lists define the expected JSONL order.

```bash
python tools/consistency_checking/compare_rollout_artifacts.py \
    run-a/rollouts run-b/rollouts --fixture fixture.json
```

The tool reads `<step>.jsonl` and resolves each `output` under the supplied
root as `<step>/<index>.jpg`, so moved dumps work. Each row must reference a
distinct numbered JPEG. Unreferenced `.jpg` files in that step invalidate the
dump. A random UID prefix must identify exactly one prompt within a run.
Shared prefixes across runs indicate reused evidence.
The JSON report compares decoded RGB pixels and dimensions, ignoring JPEG
metadata. It compares all remaining fields (including `score` and `gts`) by
row without tolerance and checks each dump's order separately.

- `0 exact` requires full coverage, equal records and images, and fixture order.
- `1 mismatch` reports changed fields, dimensions or the first differing pixel
  per image in fixture order. Check `order_matches_fixture` for order-only drift.
- `3 incomplete` takes precedence for invalid evidence, including missing,
  duplicate or ambiguous rows, nonfinite values and unreadable images.
  Inspect `issues` before interpreting the counts of exact pairs.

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

### Capture step-1 training

Use the [step-1 observer](../../verl_omni/tools/step1_training_capture.py)
with a fresh V1 sync Flow-GRPO job, one PPO Diffusers FSDP actor rank, one
sampled batch per sync and one unpadded pass. Use the `flow_grpo` loss and advantage
estimator. Each trainable parameter must have a gradient at every optimizer
update or at none of them, as the offline fixture declares one gradient
specification per name. The batch may span multiple updates. For
example, two prompts with `rollout.n=2`, `ppo_mini_batch_size=2` and
`ppo_micro_batch_size_per_gpu=1` give one update over four microbatches.
Use the same fixed checkpoint, ordered data, effective config and placement for
both runs. Prepare the [independent fixture](#compare-step-1-training-diagnostics)
before either run.

Append these overrides to a compatible training command. Replace the config ID
with the fixture's ID and use a **new, nonexistent absolute directory** for
each run, accessible to both driver and actor.

```bash
actor_rollout_ref.rollout.calculate_log_probs=true \
+ray_kwargs.ray_init.runtime_env.worker_process_setup_hook=verl_omni.tools.step1_training_capture.install_step1_capture \
+ray_kwargs.ray_init.runtime_env.env_vars.VERL_OMNI_STEP1_CAPTURE_DIR=/absolute/run-a \
+ray_kwargs.ray_init.runtime_env.env_vars.VERL_OMNI_STEP1_CONFIG_ID=sd35-fixed-v1
```

Capture is off by default. Ray accepts one setup hook. If another hook is
already installed, call `install_step1_capture()` from it and keep both env vars.
Ray imports the dotted hook at worker startup. Follow the
[editable installation instructions](../../docs/start/install.md) in each
worker environment so it can import this checkout and its training and rollout
dependencies. Launching from the repository root alone can leave the worker
unable to import `verl_omni`. An import error naming `vllm_omni`
comes from rollout adapter registration during package initialization.
Use normal actor log-probability recomputation. Disable reference and teacher
policies, KL and distillation losses, rollout correction (bypass, importance
sampling and rejection sampling), proximal anchor reuse, worker-side trajectory
loading and timestep staging. Set determinism flags, seeds and precision in
the launcher. Compare two independent captures to evaluate reproducibility
on the chosen hardware.

Declare the following inventory in the fixture.

| Category | Observations |
| --- | --- |
| Rewards | Per-row `rm_scores` before advantage computation |
| Row reductions | `sample_level_rewards`, `advantages`, `returns` as received by the training forward |
| Step reductions | `critic/rewards/mean`, `critic/rewards/min`, `critic/rewards/max` as float64 scalars from trainer metrics |
| Trajectories | `all_latents`, `all_timesteps`, `rollout_log_probs`, `old_log_probs` from each actual actor microbatch |
| Gradients and parameters | All trainable names from `engine.module.named_parameters()`, checked against the optimizer, at every update |

For each prompt, compute `input_id` from its padded token IDs exactly as
stored in the TQ `prompts` row. The ordered dataset and other conditioning
inputs belong in the independently recorded config identity.

```python
import hashlib
import json

input_id = "sha256:" + hashlib.sha256(json.dumps(token_ids, separators=(",", ":")).encode()).hexdigest()
```

During step 1 the rollout writer puts the full trajectory key in each training
row. The driver checks these keys against the requested TQ order before
training, including sessions sharing a prompt. The actor carries the same keys
through microbatching and writes a temporary `actor.pt` after training.
The driver joins by full trajectory key and publishes `run.json` last, after
step metrics and `tensors.pt` are complete. A skipped optimizer step or incomplete capture
fails the diagnostic job. Discard partial directories. Use a small fixture
and private storage for these model and sample tensors. The actor keeps a CPU
copy of the trainable parameters and available gradients for each update.
Snapshot copies and file I/O affect timing. Check for nonzero gradients and
parameter movement when selecting inputs. See the
[CPU capture test](../../tests/tools/test_step1_training_capture_on_cpu.py)
for a complete example with two optimizer updates.

### Compare step-1 training diagnostics

Run the comparator on two fresh runs of the same fixed training configuration.
The CLI reads saved tensors on CPU and prints a JSON report. The TQ rollout
receipt comparator above remains the check for raw rollout submission order.

```bash
python tools/consistency_checking/compare_step1_training.py \
    --fixture fixture.json run-a/ run-b/ > report.json
```

**Fixture.** Write your own `fixture.json` before collecting either run. Set
`version` to 1, record the rollout model's `model_step`, and use `config_id`
to identify the fixed weights, ordered dataset, effective config, seed,
backend and topology. Build `prompts` from the planned inputs, `updates` from
the training schedule, and `fields` from the expected tensor inventory.
Enumerate the full trainable optimizer parameter set at model initialization.
This independent inventory lets the comparator detect an omission in both runs.
The `fixture` function in the [CPU test](../../tests/utils/test_step1_training_comparison_on_cpu.py)
writes a complete example with four rows and two optimizer updates.

- Each `prompts` entry pairs a stable `position` with an `input_id`, e.g.
  `{"position": [0, 1], "input_id": "toy/1"}` for the second prompt in the
  first generation batch.
- Each fixture update lists microbatches in execution order. A microbatch lists
  stable rows `[gen_batch_seq, prompt_index, session, output]` and the ordered
  timestep **slots** actually executed. The values at those slots live in
  `all_timesteps`. Version 1 covers one actor rank, one pass over unpadded
  rows and uniform T. Each row appears once and each microbatch visits every slot.
- Tensor specs declare native `dtype` (without `torch.`) and full `shape`.
  Rewards and trajectories are per row. Supply `rm_scores` before reduction,
  all T+1 latent endpoints, T timesteps and T rollout log-probs. Declare extra
  fields such as scorer components or `old_log_probs` when the fixture uses them.
- Reductions default to step scope, e.g. the measured scalar reward mean.
  Use `"scope": "row"` for row-indexed results such as advantages or returns.
  Record the observed outputs with their original dtype, including float64
  for Python binary64 metrics. Gradients (after accumulation, before clipping)
  and parameters (immediately after the successful optimizer step) use the same
  fully qualified names per update. Declare a gradient spec as JSON `null`
  when a named parameter is expected to have `grad is None` throughout.
  Version 1 uses one spec per name across all updates, so a gradient that
  switches between absent and present requires a different fixture format.
- Supported dtypes are float16, bfloat16, float32, float64, bool, uint8 and
  signed integers of widths 8 through 64. The checker accepts finite, dense
  tensors, including noncontiguous views and `nn.Parameter` values.
  Use `[]` for a scalar. Every dimension must be positive, so shapes such as
  `[0]` are invalid.

**Run format.** Each run directory contains a `run.json` and one PyTorch payload.
For example, a manifest for the CPU fixture can use the following fields
(substitute the digest of the actual payload bytes).

```json
{
  "version": 1, "run_id": "run-a", "config_id": "tiny-fp32-sgd-v1",
  "global_step": 1, "model_step": 0, "actor_world_size": 1,
  "source_root": "/original/run-a", "payload": "/original/run-a/tensors.pt",
  "payload_sha256": "<64 hex digits>",
  "prompts": {
    "local_uid_x": {"position": [0, 0], "input_id": "toy/0"},
    "local_uid_y": {"position": [0, 1], "input_id": "toy/1"}
  }
}
```

The checker compares each manifest's declared `input_id` with the fixture at
the same position. The producer is responsible for recording the dataset row
ID or fingerprint of the input it consumed. The checker maps each local prompt
UID to its fixture position and resolves
`<uid>_<session>_<output>` keys using that map. Payload paths may be relative
or absolute under the recorded source root. They resolve within the supplied
run directory after relocation. Only the verified tensor contents participate
in the comparison. A unique run ID and a shared config ID are producer
declarations; run provenance belongs with the fixture.

Write the payload with `torch.save` using the following structure. The map
below shows one row and one update; repeat them for the entire fixture. Values
named in upper case represent tensors or dictionaries of named tensors.

```python
{
    "rows": {
        "local_uid_x_0_0": {
            "rewards": {"rm_scores": SCORE},
            "trajectories": {"all_latents": LATENTS, "all_timesteps": STEPS,
                             "rollout_log_probs": LOG_PROBS},
            "reductions": {"advantages": ADVANTAGES},
        },
    },
    "reductions": {"reward/mean": STEP_MEAN},
    "updates": [{
        "microbatches": [{"rows": ["local_uid_x_0_0"], "timesteps": [0, 1]}],
        "stepped": True, "gradients": PRE_CLIP_GRADS, "parameters": POST_STEP_PARAMS,
    }],
}
```

**Interpreting the report.** Coverage counts named tensor observations
(including declared absent gradients) per category. Missing or unexpected
observations, invalid tensors and skipped updates identify the affected side.
Storage order of keyed tensors is immaterial. The report compares each side's
actual update, microbatch, row and timestep order against the fixture.

With complete evidence and matching schedules, `earliest_optimizer_divergence`
identifies the first optimizer boundary with any byte difference, including a
tolerance residual. Its zero-based update index and kind place pre-clip gradients
before post-step parameters in each update. Fields observed at the same boundary
are listed alphabetically. A null result means all observed optimizer tensors
matched. Incomplete evidence or a schedule mismatch leaves this field absent.

The remaining differences are sorted by category (reductions, rewards,
trajectories), then by row identity, then by field name. Step-level reductions
precede row-level reductions. These observations carry no capture timestamps
relative to the optimizer. List position therefore supplies no evidence of a cause or a
first difference across the entire training step.

| Status | CLI exit | Meaning |
| --- | --- | --- |
| `exact` | 0 | All required observations and execution order match; every tensor has identical native bytes in logical element order. |
| `mismatch` | 1 | An undeclared or out-of-tolerance numerical difference, or a different execution order. |
| `residual` | 2 | All discrepancies are within explicitly declared field tolerances. |
| `incomplete` | 3 | Invalid fixture, unreadable data, incompatible metadata, missing or extra evidence, or a nonfinite value. |

An optional field policy looks like
`"tolerance": {"atol": 1e-7, "rtol": 0, "reason": "documented reduction residual"}`.
Exact comparison always runs first and distinguishes signed zero. For each
differing float tensor the report gives the first flat index, both native
values and bytes, mismatch count and maximum absolute and relative errors.
A declared tolerance adds the count outside `atol + rtol * abs(left)`.
Relative error at a zero reference is zero for equal numerical values and
`"inf"` otherwise. A lower-priority residual remains visible if another field
fails. Only `exact` exits successfully.

The CLI loads the two small payloads into host memory. It compares the evidence
supplied by the producer. The `stepped` flag records a producer declaration.
The tiny SGD test verifies a nonzero update by comparing the weights before
and after each optimizer step. GPU replay remains unvalidated. Multi-rank
shards and repeated-row/padded schedules are outside this capture format.
