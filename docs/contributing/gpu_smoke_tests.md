# GPU Smoke Tests

Last updated: 12/31/2026.

GPU smoke tests validate GPU-only trainer, rollout, worker, reward, and
agent-loop paths with small workloads. They are intentionally lightweight: use
tiny checkpoints, dummy data, low step counts, and short timeouts.

For CPU-only tests, see [`cpu_unit_tests.yml`](../../.github/workflows/cpu_unit_tests.yml)
and the `_on_cpu.py` naming convention described in [Adding CI tests](../index.md#adding-ci-tests).

## Test Groups

The smoke suite is split by code-change coverage under `tests/gpu_smoke/`:

| Group script | CI label | Default GPUs | What it covers |
|---|---|---|---|
| [`run_gpu_smoke_core.sh`](../../tests/gpu_smoke/run_gpu_smoke_core.sh) | `ci-core` | 2 | Rollout, engines, agent loop, reward loop, Ulysses SP, Qwen3-Omni fused MoE experts, the Boogu-Image adapter tests (test 11: boogu-image ships only in the GPU image), and the MiniMax-H3 offload-placeholder regression (test 12) |
| [`run_gpu_smoke_omni_e2e.sh`](../../tests/gpu_smoke/run_gpu_smoke_omni_e2e.sh) | `ci-e2e-omni` | 2 | Omni trainer end-to-end paths (Qwen3-Omni GSPO/DPO, Qwen3-TTS GRPO, MiniCPM-o 4.5 thinker GSPO, MiniCPM-o 4.5 talker OPD recipe LoRA on the packed actor, Qwen3-Omni colocate-async, Qwen3-Omni on-policy distillation with a frozen `vllm_omni` teacher pool) |
| [`run_gpu_smoke_diffusion_e2e.sh`](../../tests/gpu_smoke/run_gpu_smoke_diffusion_e2e.sh) | `ci-e2e-diffusion` | 4 | Diffusion end-to-end training and checks: Qwen-Image and Qwen-Image-Edit FlowGRPO, online DPO, DiffusionNFT and DiffusionART on the v1 sync trainer; FlowGRPO v1 separate_async; SD3 FlowGRPO v1 colocate_async; Diffusion OPD v1 sync and separate_async; MiniMax-H3 T2VA FlowGRPO with managed ImageBind, and FL2VA and Ref2VA FlowGRPO with local stub rewards; Boogu-Image DiffusionNFT; Qwen-Image VeOmni LoRA FlowGRPO; and v0 Bagel PickScore LoRA FlowGRPO and the v0 separate layout |

[`run_gpu_smoke_tests.sh`](../../tests/gpu_smoke/run_gpu_smoke_tests.sh) runs all
groups **sequentially** for local use. 


In CI, `.github/workflows/gpu_smoke.yml`
runs all groups **in parallel** on one 8-GPU runner when the full suite is
requested.

Shared helpers live in [`lib_gpu_smoke.sh`](../../tests/gpu_smoke/lib_gpu_smoke.sh).

## Add A New Smoke Test

1. Add the smallest useful test or launch script.

   Use regular pytest tests for worker, rollout, reward, and agent-loop coverage.
   Put trainer end-to-end scripts under `tests/special_e2e/` and keep them close
   to existing scripts such as `run_flowgrpo_qwen_image.sh`,
   `run_diffusionnft_qwen_image.sh`, or `run_online_dpo_qwen_image.sh`.

2. Pick the right GPU smoke group.

   | Change type | Register in |
   |---|---|
   | Trainer config/algo, rollout, reward managers, worker engines, agent loops, LoRA sync | `run_gpu_smoke_core.sh` |
   | Omni trainer end-to-end paths | `run_gpu_smoke_omni_e2e.sh` |
   | Diffusion trainer end-to-end paths | `run_gpu_smoke_diffusion_e2e.sh` |

3. Register the test with `run_test`.

   Each group script sources `lib_gpu_smoke.sh`, calls `gpu_smoke_init`, then
   registers commands through `run_test`. Use the next numeric test id in that
   group and pass `CUDA_VISIBLE_DEVICES="${CUDA_DEVICE_LIST}"` to commands that
   need GPUs.

   ```bash
   run_test 3 "my trainer e2e" \
       env CUDA_VISIBLE_DEVICES="${CUDA_DEVICE_LIST}" NUM_GPUS="${NUM_GPUS}" \
       bash tests/special_e2e/run_my_trainer_smoke.sh
   ```

   For omni e2e tests that require exactly 2 GPUs (tensor parallel size is pinned
   in the smoke config), keep `NUM_GPUS=2` even when overriding device ids.

4. Keep the test self-contained.

   Generate any dummy data inside the script, use tiny-random model checkpoints
   where possible, avoid network-only assumptions, and assert that the command
   exits successfully. The shared smoke helper already sets
   `PYTHONUNBUFFERED=1`, `RAY_DEDUP_LOGS=0`, creates a log directory, and stops
   Ray between tests unless `GPU_SMOKE_SKIP_RAY_STOP=1` is set.

5. Extend the group-selection patterns if needed.

   `ready-for-ci` selects which smoke groups run from `GROUP_PATTERNS` /
   `FULL_SUITE_PATTERNS` in
   [`tests/gpu_smoke/select_gpu_smoke_groups.py`](../../tests/gpu_smoke/select_gpu_smoke_groups.py).
   If the new test — or its fixtures, checkpoint builders, or patch modules —
   lives outside the patterns of the group it belongs to, extend that group's
   tuple there. The `paths:` filter in `.github/workflows/gpu_smoke.yml` is
   the table of GPU-relevant paths: it decides whether the workflow triggers,
   and the selector drops every changed file outside it, so such a file
   selects nothing (current filters cover `verl_omni/**`, `tests/gpu_smoke/**`,
   `tests/agent_loop/**`, `tests/reward_loop/**`, `tests/workers/**`,
   `tests/special_e2e/**`, `tests/model_merger/**`, and `pyproject.toml`);
   editing workflow files is CI infrastructure and needs maintainer approval —
   the selector script is the contributor-owned knob.

   A selector pattern does not make the workflow *trigger*: a change touching
   only paths outside the workflow's own `paths:` filters (e.g. an `examples/`
   launcher) will not start GPU smoke at all, and the selector ignores such a
   file too, so a selector pattern for it has no effect. In that case ask a
   maintainer to extend the filters — that file is CI infrastructure.

### Swallowed rollout errors fail the test

A `run_test` command that exits `0` can still hide a broken rollout: the V1
agent loops log a session error (`Session failed for uid=...` or
`Error in _run_prompt ...`), tag the prompt group `failure`, and let the replay
buffer pad or refill it, so the trainer finishes normally. `run_test` therefore
scans each test log with
[`check_gpu_smoke_log.py`](../../tests/gpu_smoke/check_gpu_smoke_log.py) and
reports `FAIL ... exit=0 log_guard=1` when it finds such a line (`log_guard=2`
when the log cannot be read); the traceback follows the matched line in the log.
Aborted requests retried during weight sync do not raise and do not trip the
guard. To cover another swallow site, add its log signature to
`SWALLOWED_ERROR_PATTERNS` in that script.

## Run Locally

### Prerequisites

Install the GPU stack following [`docs/start/install.md`](../start/install.md).
Smoke tests need a working CUDA environment, Ray, and the pinned `verl` /
`vllm-omni` dependencies. From the repo root:

```bash
uv pip install vllm==0.35.0
uv pip install -e ".[gpu,dev,audio,omni,ocr,veomni]"
```

Run `ray stop --force` before starting if a previous Ray session is still active.

### Run all groups (sequential)

Requires at least 4 GPUs total because the diffusion group defaults to 4 GPUs.
Groups run one after another and reuse the same visible devices:

```bash
bash tests/gpu_smoke/run_gpu_smoke_tests.sh
```

### Run one group

Use this when you only changed code covered by a single group, or when you have
fewer GPUs available:

```bash
bash tests/gpu_smoke/run_gpu_smoke_core.sh
bash tests/gpu_smoke/run_gpu_smoke_omni_e2e.sh
bash tests/gpu_smoke/run_gpu_smoke_diffusion_e2e.sh
```

Each group script accepts `--help` for its options.

### Select GPUs and GPU count

Override the GPU count for any group. `--num-gpus` accepts any positive integer:

```bash
bash tests/gpu_smoke/run_gpu_smoke_core.sh --num-gpus 2
bash tests/gpu_smoke/run_gpu_smoke_diffusion_e2e.sh --num-gpus 4
```

Select local CUDA devices with environment variables:

```bash
CUDA_VISIBLE_DEVICES=0,2 NUM_GPUS=2 bash tests/gpu_smoke/run_gpu_smoke_omni_e2e.sh
```

Or pass device ids directly to a group script:

```bash
bash tests/gpu_smoke/run_gpu_smoke_diffusion_e2e.sh \
    --num-gpus 4 \
    --cuda-visible-devices 0,2,4,5
```

Keep `NUM_GPUS` aligned with the number of visible devices unless you are
intentionally testing a specific placement behavior.

### Mirror CI parallel layout (8 GPUs)

When you have 8 GPUs and want to reproduce the CI `ready-for-ci` layout, run
the three groups in parallel on disjoint device sets:

```bash
mkdir -p logs/gpu_smoke/parallel

GPU_SMOKE_SKIP_RAY_STOP=1 bash tests/gpu_smoke/run_gpu_smoke_core.sh \
    --num-gpus 2 --cuda-visible-devices 0,1 \
    > logs/gpu_smoke/parallel/ci-core.log 2>&1 &

GPU_SMOKE_SKIP_RAY_STOP=1 bash tests/gpu_smoke/run_gpu_smoke_omni_e2e.sh \
    --num-gpus 2 --cuda-visible-devices 2,3 \
    > logs/gpu_smoke/parallel/ci-e2e-omni.log 2>&1 &

GPU_SMOKE_SKIP_RAY_STOP=1 bash tests/gpu_smoke/run_gpu_smoke_diffusion_e2e.sh \
    --num-gpus 4 --cuda-visible-devices 4,5,6,7 \
    > logs/gpu_smoke/parallel/ci-e2e-diffusion.log 2>&1 &

wait
ray stop --force || true
```

Set `GPU_SMOKE_SKIP_RAY_STOP=1` so parallel groups do not stop each other's Ray
clusters mid-run. CI uses the same pattern in `.github/workflows/gpu_smoke.yml`.

### Logs

Logs are written under `logs/gpu_smoke/<group>/<timestamp>/`. Each test gets its
own log file and the group writes a `summary.log`. Check `summary.log` first when
a group fails locally.

## Run In CI

Pull-request GPU smoke runs are **label-driven**. 

### PR labels for GPU smoke

Apply one label to the pull request to trigger the matching GPU smoke job:

| Label | Runner | What runs |
|---|---|---|
| `ready-for-ci` | Up to 8 GPUs (L20x2/L20x4/L20x8) | Automatically selected groups based on the PR diff |
| `ci-core` | 2 GPUs (L20x2) | `run_gpu_smoke_core.sh` only |
| `ci-e2e-omni` | 2 GPUs (L20x2) | `run_gpu_smoke_omni_e2e.sh` only |
| `ci-e2e-diffusion` | 4 GPUs (L20x4) | `run_gpu_smoke_diffusion_e2e.sh` only |

Pick the **smallest label that covers your change** during development. Use
`ready-for-ci` before merge when you want CI to choose all required GPU smoke
groups for the PR.

### Automatic `ready-for-ci` selection

For pull requests, `ready-for-ci` reads the changed file list and selects the
smallest known group set that covers those paths. A changed file outside the
workflow's `paths:` filter selects nothing, and a diff made only of such files
selects no group: no runner is created and no GPU smoke job runs. The selector
also assigns non-overlapping `CUDA_VISIBLE_DEVICES` ranges so all selected
groups fit within 8 GPUs:

| Selected groups | Device assignment |
|---|---|
| `ci-core` | `0,1` |
| `ci-e2e-omni` | `0,1` |
| `ci-e2e-diffusion` | `0,1,2,3` |
| `ci-core` + `ci-e2e-omni` | `0,1` and `2,3` |
| all groups | `0,1`, `2,3`, and `4,5,6,7` |

The lane set stays 2 + 2 + 4 = 8 GPUs, which is `MAX_GPUS`.

The mapping is intentionally conservative; `tests/special_sanity/test_gpu_smoke_selector_coverage.py` asserts every
file under `verl_omni/**` resolves to an explicit rule or a bucket and that no bucket matches zero files. Explicit
rules win over the bucket rows below, which apply only to a `verl_omni/**` path no explicit rule matches — for
example `verl_omni/utils/reward_score/pickscore_reward.py` and `imagebind.py` select only `ci-e2e-diffusion`, and
`verl_omni/trainer/config/{data,optim,profiler}/**` select every group through the full-suite rule:

| Changed paths | Selected group |
|---|---|
| `verl_omni/workers/**`, `verl_omni/agent_loop/**`, `verl_omni/reward_loop/**`, `tests/model_merger/test_boogu_image_*.py`, matching GPU tests | `ci-core` |
| `verl_omni/pipelines/minimax_h3_diffusion_nft/**`, `verl_omni/pipelines/minimax_h3_flow_grpo/**` (the H3 offload-placeholder regression runs in core; `verl_omni/pipelines/**` still selects the diffusion lane too) | `ci-core` + `ci-e2e-diffusion` |
| `verl_omni/model_merger/**`, `verl_omni/tools/agent_helper/**`, `verl_omni/tools/trajectory/**`, `verl_omni/tools/image_gen.py` (Boogu merger tests and the agent-loop tools run in core) | `ci-core` |
| `verl_omni/utils/agentic/**` (agent-loop and omni trainer imports) | `ci-core` + `ci-e2e-omni` |
| `verl_omni/trainer/omni/**`, `verl_omni/trainer/config/omni/**`, `tests/special_e2e/*omni*`, `verl_omni/pipelines/qwen3_omni/**`, `verl_omni/pipelines/minicpm/**`, omni e2e scripts | `ci-e2e-omni` |
| `verl_omni/models/transformers/minicpm_o.py`, `verl_omni/models/transformers/qwen3_tts.py`, `verl_omni/utils/duplex/**` (omni launchers and duplex agent loop) | `ci-e2e-omni` |
| `verl_omni/trainer/diffusion/**`, `verl_omni/trainer/config/diffusion/**`, `verl_omni/pipelines/**` (qwen3_omni/minicpm changes also select `ci-e2e-omni`), `verl_omni/tools/tq_rollout_probe.py`, `verl_omni/tools/consistency_capture.py`, diffusion e2e scripts | `ci-e2e-diffusion` |
| `verl_omni/__init__.py`, `verl_omni/checkpoint_engine/__init__.py`, `verl_omni/experimental/**`, `verl_omni/models/__init__.py`, `verl_omni/protocol/**`, `verl_omni/trainer/*`, `verl_omni/trainer/config/**`, `verl_omni/trainer/distillation/**`, `verl_omni/trainer/utils/**`, `verl_omni/tools/__init__.py`, `verl_omni/tools/numa.py`, `verl_omni/utils/__init__.py`, `verl_omni/utils/dataset/**`, `verl_omni/utils/distributed/**`, `verl_omni/utils/logger/**`, `verl_omni/utils/mfu/**`, `verl_omni/utils/misc/**`, `verl_omni/utils/reward_score/**` (shared trainer core, trainer configs, the engine worker's unconditional `tools.numa` and `utils.mfu` imports, and the reward registry every lane imports; `experimental/**` is CPU-tested only) | all groups |
| shared CI/test helpers, package metadata, or unknown GPU-smoke paths | all groups |
| outside the smoke's push filter (docs, CPU tests, agent instructions, examples), `verl_omni/version/**` | none |

Pushes to `main` and `v0.*` still run all groups. If future group definitions
would require more than 8 GPUs in one `ready-for-ci` run, CI fails closed instead
of oversubscribing devices.

### Other CI workflows on PRs

On pull requests, `.github/workflows/pr-ci.yml` runs `pr-lint.yml` and (when
the diff matches `cpu_unit_tests.yml`'s `paths:` filter) a single
`cpu_unit_tests.yml` pass before starting `gpu_smoke.yml` and `npu_smoke.yml`.
Several standalone non-GPU workflows also run when a PR carries any label whose
name contains `ci`:

- `pre-commit.yml`
- `sanity.yml`
- `doc.yml`

`check-pr-format.yml` checks PR title and description automatically on every
open pull request without a label.

So adding `ci-core` runs lint, matching CPU unit tests, the core GPU smoke
group, and the standalone CPU checks.

### Label auto-removal

When new commits are pushed or a PR is reopened, `.github/workflows/drop-ci-labels.yml`
removes all labels whose names contain `ci`. Re-apply the label you need after
each push. The reason is in {doc}`ci_cd`.

### Debugging CI failures

The workflow uploads `logs/gpu_smoke/**` as an artifact. For the full suite,
parallel group logs are also under `logs/gpu_smoke/parallel/`.
