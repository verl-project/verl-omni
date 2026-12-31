# CI/CD Layers

Last updated: 12/31/2026.

VeRL-Omni uses layered CI/CD checks so fast CPU feedback and expensive GPU or convergence validation can evolve independently.

| Layer | Purpose | Trigger | Hardware | Blocking scope | Output |
| --- | --- | --- | --- | --- | --- |
| L1 CPU API tests | Validate CPU-only APIs, configs, data utilities, adapters, rewards, and unit behavior | Pull requests with a PR-CI label (`ready-for-ci`, `ci-core`, `ci-e2e-*`, or `ci-npu*`) via `pr-ci.yml`; pushes to `main` and `v0.*` | CPU | Required before merge | Pass/fail and coverage artifacts |
| L2 GPU smoke tests | Validate tiny-random GPU end-to-end training paths | Pull requests labeled `ready-for-ci`, `ci-core`, `ci-e2e-omni`, or `ci-e2e-diffusion` via `pr-ci.yml` (after `pr_lint` and `cpu_unit_tests`), and pushes to `main` and `v0.*`, when the change matches `gpu_smoke.yml`'s `paths:` filter | GPU | Required before merge for GPU-touching changes | Smoke logs and summaries |
| NPU smoke tests | Validate tiny-random NPU end-to-end training paths | Pull requests labeled `ready-for-ci`, `ci-npu`, `ci-npu-core`, or `ci-npu-e2e` via `pr-ci.yml` (after `pr_lint` and `cpu_unit_tests`), and pushes to `main` and `v0.*`, when the change matches `npu_smoke.yml`'s `paths:` filter | NPU | Required before merge for NPU-supported paths | Smoke logs and summaries |
| L3 nightly regression | Detect numerical drift and performance regressions | Scheduled, manual, or the `L3-nightly-ci` label on a pull request | Fixed GPU runners | Nightly regression signal | Metrics, baseline comparisons, and the dashboard |
| L4 convergence tests | Real-recipe precision: train-infer gap, finite grad, 100-step val reward floor | `workflow_dispatch` (8-GPU) or PR label `L4-npu-ci` (8-NPU) | Dynamic `L20x8` (GPU), static `linux-aarch64-a2b4-8` (NPU) | Release-readiness signal, not a PR merge gate | `report.json` (gates + recorded perf), `metrics.jsonl`, console logs |

L3 has one runnable scheduled workflow. It runs different algorithm cases on the v1 sync trainer.
L4 provides local/cluster scripts and a GitHub Actions workflow
(`.github/workflows/l4_convergence.yml`) for the SD3.5 OCR LoRA v1 recipe.

## Test CI Starts Only After a Maintainer Opts In

The test workflows (lint, CPU tests, GPU smoke and NPU smoke) do not run on a pull request by themselves. A maintainer applies `ready-for-ci` once per pull request, after reading the diff, and `.github/workflows/pr-ci.yml` orchestrates `pr_lint`, `cpu_unit_tests`, `gpu_smoke` and `npu_smoke` in a single run on that commit: `pr_lint` runs first, then a single `cpu_unit_tests` pass (when the diff matches `cpu_unit_tests.yml`'s `paths:` filter), and only when those pass do the matching GPU and NPU smoke jobs start in parallel. A green `ready-for-ci` run therefore means every check the PR's changed paths trigger ran green: a change confined to paths outside a workflow's `paths:` filter, such as an `examples/` recipe, skips that stage. For GPU smoke that filter is also the selector's table: when every changed file of a `ready-for-ci` diff falls outside it the plan resolves to `group-count` 0, so `setup_runner` creates no runner and `gpu_smoke` does not run. A narrower `ci-*` label from the table in `docs/index.md` runs a subset. Unreviewed pull-request code therefore never reaches the lint, CPU, GPU or NPU runners, and unlabelled pull requests trigger no `pull_request` approval prompts. `check_pr_format` (PR title and description) runs automatically on every open pull request on open, push, reopen or edit. It runs on `pull_request_target` from the base branch with a read-only token and executes no pull request code, so fork pull requests get the verdict without maintainer approval.

`.github/workflows/drop-ci-labels.yml` removes every label containing `ci` on each push or reopen, so a result always belongs to one commit, and cancels the pull request's runs of the previous head that are still queued or running. Without that cancel a label-triggered workflow, which a push does not re-trigger, keeps its stale run until it finishes or, if it was queued, starts it on the superseded commit after the opt-in was withdrawn. It also cancels active `pull_request` runs when a pull request closes or merges (leaving labels untouched and protecting runs shared with any still-open sibling pull request on the same fork branch), and when a maintainer manually removes a CI label it cancels active label-triggered workflows that no remaining label admits (rechecking live pull request state and labels right before cancellation so a re-added label is not cancelled). Because `pr-ci.yml` runs lint, CPU tests, GPU smoke and NPU smoke in one workflow run, removing one of two co-attached smoke labels before `setup_runner` or `resolve_groups` runs is handled by the live label recheck in `gpu_smoke.yml` and `npu_smoke.yml` (skipping revoked runner allocation without interrupting the remaining smoke). Once `setup_runner` or `resolve_groups` has resolved the smoke job (whether queued or running), `pr-ci.yml` stays active until all PR-CI labels are removed or a maintainer cancels the parent `pr_ci` run. A cancelled `gpu_smoke` or `l3_nightly` run runs its `cleanup` job only when a dynamic runner was actually provisioned, destroying that runner without spinning up a cleanup job for skipped runs. To prevent unlabeled pull requests (and pull requests whose CI labels were just cleared) from appearing all-green when only `check_pr_format` has run, `drop-ci-labels.yml` also maintains a `ci/label-gate` commit status on open pull request heads: it stays `pending` until a maintainer applies a PR-CI label (`ready-for-ci`, `ci-core`, `ci-e2e-omni`, `ci-e2e-diffusion`, `ci-npu`, `ci-npu-core`, `ci-npu-e2e`) or `ci-doc` (which runs standalone doc and lint checks without `pr-ci.yml` on docs-only pull requests), flips to `success` once one is present, and returns to `pending` on push, reopen, or removal of all admitting labels (`L3-nightly-ci` and `L4-npu-ci` alone leave `ci/label-gate` pending). `ci/label-gate` is informational rather than a hard merge blocker: a later push does not need a second run when it is a small trivial change, such as a wording fix from review, or a merge of `main` into the branch; any other change gets the label again. The maintainer who merges judges which case a push is.

## L1 CPU API Tests

L1 is the default merge gate for code that can be validated without GPU hardware. Tests must run on CPU, avoid Ray clusters, avoid real checkpoint downloads, and use mocks or tiny in-memory fixtures when model boundaries need to be exercised.

The L1 workflow is [`.github/workflows/cpu_unit_tests.yml`](../../.github/workflows/cpu_unit_tests.yml). It selects files ending in `_on_cpu.py` outside `tests/special_sanity/`, runs `pytest` with coverage enabled for `verl_omni`, uploads coverage artifacts — including a `--durations=50` slowest-tests report inside `pytest-coverage.txt` — and writes a short summary to the GitHub job summary. Tests run in parallel via `pytest-xdist` (one worker per runner core, test files distributed whole with `--dist loadfile`) under a 300-second per-test timeout. The parallel suite must stay Ray-free because Ray state is process-global. CI runs `tests/reward_loop/test_cpu_native_reward_ray_on_cpu.py`, `tests/special_distributed/test_v1_actor_dispatch_on_cpu.py` and `tests/trainer/diffusion/test_v1_checkpoint_recovery_ray_on_cpu.py` in one step with three `--dist loadfile` workers, so each file keeps its own fresh pytest process. The job ceiling is 45 minutes; the per-test timeout is the hang bound.

Tests whose subject is CI infrastructure itself form the CI-test tier and live under `tests/special_sanity/` even when named `*_on_cpu.py`; the sanity job runs them, not the unit job, and triggers on the assets that tier reads (`tests/gpu_smoke/**`, `tests/npu_smoke/**`, `tests/special_e2e/**`, `tests/convergence/**`, the qwen-tts pin) so a script-only change still runs its tests ([which tests belong there](testing_guide.md#ci-test-tier)). `python tests/special_sanity/check_test_budget.py --junitxml pytest-report.xml ray-report.xml` runs at the end of the unit job: it fails on any skipped test — skipped tests are not allowed in CI, and raising `MAX_SKIPPED_TESTS` back above zero is a deliberate one-line change in a checks-only PR — and when a test outside the tier imports `tests.gpu_smoke` or `tests.npu_smoke`. Test count is not capped: growth shows up as runtime, which `--durations` reports and the 45-minute ceiling bounds.

Add or update L1 tests when changing:

- Config dataclasses or Hydra config wiring.
- Dataset loading, collation, and data utility behavior that can run on CPU.
- Reward managers, rule rewards, and reward-score adapters that do not require model inference.
- Trainer math, loss registries, and utility functions.
- Pipeline adapter boundaries that can be covered with mocks instead of real model weights.

## L2 GPU Smoke Tests

L2 covers tiny-random end-to-end training paths that need GPU runtime, rollout engines, Ray, or backend-specific kernels. These checks should prove the trainer reaches the configured smoke-test steps without exceptions, OOMs, or Ray failures. They are not accuracy or convergence checks.

Use L2 for changes that affect GPU rollout, trainer entrypoints, backend integration, or full scripts under `tests/special_e2e/`.

## L3 Nightly Regression

L3 is intended for scheduled numerical and performance regression tracking. These tests should run fixed-seed, short training windows and compare key metrics against reviewed baselines, such as loss, reward, KL, log probability, gradient norm, throughput, step time, and memory peak.

The runnable L3 cases live under `tests/nightly/`. Shared debug hooks, metric
collection, dump comparison, and `run_l3_case.sh` live in that directory next
to the case folders. They run a
deterministic 20-step LoRA training window on local tiny-random weights, then compare:

- debug dumps from selected steps for precision regressions; and
- post-warmup timing, throughput, and memory metrics for performance regressions.

Supported cases:
| Case | Script | GPUs | Algorithm |
| --- | --- | --- | --- |
| `qwen_image_flowgrpo` | `tests/nightly/qwen_image_flowgrpo/run_qwen_image_flowgrpo.sh` | 1 | FlowGRPO, OCR reward |
| `qwen_image_diffusion_nft` | `tests/nightly/qwen_image_diffusion_nft/run_qwen_image_diffusion_nft.sh` | 1 | DiffusionNFT, OCR reward, old-adapter rollout |
| `qwen_image_online_dpo` | `tests/nightly/qwen_image_online_dpo/run_qwen_image_online_dpo.sh` | 1 | Online DPO, OCR reward |
| `qwen3_omni_thinker_gspo` | `tests/nightly/qwen3_omni_thinker_gspo/run_qwen3_omni_thinker_gspo.sh` | 1 | GSPO, GSM8K rule reward, v1 omni trainer |
| `minicpmo_4_5_thinker_gspo` | `tests/nightly/minicpmo_4_5_thinker_gspo/run_minicpmo_4_5_thinker_gspo.sh` | 1 | GSPO, AVQA choice reward, v1 omni trainer |


Run one case manually with:

```bash
bash tests/nightly/model_name_my_algo/run_model_name_my_algo.sh
```

The GitHub workflow is `.github/workflows/l3_nightly.yml`. The job runs all the cases in `ALL_L3_CASES` sequentially in strict nightly mode every day at 22:00 Asia/Shanghai and can also be triggered manually with `workflow_dispatch`. On a pull request, the label `L3-nightly-ci` runs the nightly cases on the pull request's head; like every label containing `ci`, it is removed on the next push.
For a new case, add the case name to `ALL_L3_CASES` and to the `case` input options.

Nightly jobs run with `BOOTSTRAP_MISSING_BASELINE=0` so missing or stale
baselines fail closed. Baseline creation is manual only: run the workflow with
`mode=baseline`. Baseline mode downloads the existing unified baseline when one
exists, sets `L3_REFRESH_BASELINE=1` so each successful case replaces only its
own subdirectory, and uploads the reviewed baseline as the
`l3-nightly-baseline` artifact. The `case` input selects `all` or one case.
A single-case baseline run refreshes that subdirectory and uploads the other
downloaded cases unchanged. Publish that artifact only from a green run: a
failed baseline job can refresh the cases that finished and leave later cases
unchanged.

Strict nightly mode downloads the latest non-expired baseline artifact for the
configured baseline branch, checks that every case it is about to run has
`payload.pt` and `metrics.json`, and fails before creating the GPU runner when
one is missing. It then runs the comparison and uploads current debug dumps,
metrics, reports, and logs as artifacts even when the regression fails.

Until the baseline policy, artifact retention, ownership, and fixed runner
capacity are stable, L3 should remain outside the fast pull-request loop and
should be treated as a regression signal rather than a required merge gate.


### L3 Dashboard

The dashboard is a static page of performance and precision trends for nightly cases (view the [dashboard Github Pages](https://verl-project.github.io/verl-omni/dashboard/pages)). 

[`build_dashboard.py`](https://github.com/verl-project/verl-omni/blob/dashboard/build_dashboard.py) on **dashboard** branch downloads the shared `l3-nightly-reports-*` and `l3-nightly-baseline` artifacts, reads each case's `metrics.json` and `dump_compare.json`, and merges those points with the previously published [`history.json`](https://verl-project.github.io/verl-omni/dashboard/pages/history.json). The history file is what keeps runs visible after the Actions artifacts expire. 

[`.github/workflows/publish_dispatch.yml`](../../.github/workflows/publish_dispatch.yml) triggers publish workflow on dashboard branch every day at 08:00 Asia/Shanghai and rebuilds the page on pushes to the `dashboard` branch and publishes it to [GitHub Pages](https://verl-project.github.io/verl-omni/dashboard/pages/).

#### Register a New Nightly Case
Register every new nightly case in that same change. The report upload already picks up `current/**/metrics.json` and `current/**/dump_compare.json`, but the page charts a run only when the case id is listed in `EXPERIMENTS`. The id is the parent directory of those two files. The runner sets it with `L3_TEST_CASE`, which selects:

```text
${OUTPUT_ROOT}/current/${L3_TEST_CASE}/metrics.json
${OUTPUT_ROOT}/current/${L3_TEST_CASE}/dump_compare.json
${OUTPUT_ROOT}/baseline/${L3_TEST_CASE}/metrics.json
```

After adding a new test case, add the case object to `EXPERIMENTS` in [`build_dashboard.py`](https://github.com/verl-project/verl-omni/blob/dashboard/build_dashboard.py). Keep `layer` as `l3-nightly` for a case on the current nightly workflow. `label` is the experiment button text. A new case follows the same three fields. For a case whose directory is `model_name_my_algo`, the new entry is:

```python
EXPERIMENTS = [
    {
        "id": "qwen_image_flowgrpo",
        "label": "Qwen-Image + FlowGRPO",
        "layer": "l3-nightly",
    },
    ...
    { # new entry
        "id": "model_name_my_algo",
        "label": "Model Name + My Algo",
        "layer": "l3-nightly",
    },
]
```

`id` must equal `L3_TEST_CASE` and the directory name under both `current/` and `baseline/`. The builder stores that directory name as `case` and keeps the row only when `case` equals `experiment["id"]`.

Two further edits are needed only in these cases:

- Add a `{ "id", "label" }` entry to `LAYERS` when the case belongs to a new CI layer, and set the experiment `layer` to that id. Another L3 case stays on the existing `l3-nightly` layer.
- Add a metric key to `PERF_CHART_KEYS` when the case should plot a timing series that is not already listed. Keys under `timing_per_image_ms/` are drawn in milliseconds. Every other listed key is drawn in seconds. `metrics.json` still has to expose that key as `summary_for_compare.<key>.mean`. Precision charts need no key list: each numeric `mean_abs_err` in `dump_compare.json` becomes one series.

Leave `history.json` and `publish.yml` unchanged for a new case. The next dashboard build writes `experiments.<id>.rows` and `experiments.<id>.baseline` from the report and baseline artifacts. The baseline line comes from `baseline/<id>/metrics.json` inside `l3-nightly-baseline`.

## L4 Convergence Tests

L4 validates production-like recipes with real weights and real datasets. It
is release-focused and is **not** a replacement for L1 or L2.

L4 does **not** compare against a stored baseline and does **not** fail on
throughput or step time. Those numbers are recorded for humans to inspect.

### Current runnable cases

#### SD3.5 OCR LoRA v1

`tests/convergence/sd35_medium_ocr_lora_v1/` wraps
`examples/flowgrpo_trainer/sd35/run_sd35_medium_ocr_lora_v1.sh` for a Route-A
sync LoRA OCR job on 6 of the 8 GPUs (4 actor+rollout, 2 reward): TP-sharded
rollout/reward, FSDP offload, `train_batch_size=16`, `rollout.n=16`, and the
same train-infer and grad gates. Validation runs every 20 steps and on the
last step.

```bash
bash tests/convergence/run_l4_convergence.sh sd35_medium_ocr_lora_v1
```

Defaults (the launcher exports `MODEL_PATH`, `REWARD_MODEL_PATH`, and
`OCR_RAW_DIR`; running the case script directly falls back to the values below):

- Policy: `stabilityai/stable-diffusion-3.5-medium` (`MODEL_PATH`)
- Reward: `Qwen/Qwen2.5-VL-3B-Instruct` (`REWARD_MODEL_PATH`)
- Data: `${OCR_DATA_DIR}/{train,test}.parquet` with `OCR_DATA_DIR=${OCR_RAW_DIR}/sd3`
- `OCR_RAW_DIR` defaults to `$WORKSPACE/data/ocr` (`WORKSPACE` defaults to
  `$HOME`); missing parquet is regenerated from `${OCR_RAW_DIR}/{train,test}.txt`
- Reward contract: `reward.reward_model.enable=False`,
  `MultiVisualRewardManager`, named engine `reward.models.ocr` (2 devices,
  TP=2 by default, `offload=False`), and required
  `reward.scorers.ocr` (`compute_score_ocr`, weight 1.0,
  `use_rollout_sampling_params=True`). The named rollout explicitly uses
  response length 256, temperature 0.0, top-p 1.0, and seed 42 with
  `full_determinism=True` (overridable by the OCR judge env variables).
- `VAL_REWARD_MIN` defaults to `0.8`.

Gate logic lives in `collect_report.py`.

### What is gated

| Gate | Metric | Fail when |
| --- | --- | --- |
| Training progress | logged actor steps | fewer than `MIN_TRAIN_STEPS`, or no post-warmup actor records |
| Train-infer consistency | `training/rollout_probs_diff_mean` if present, else `rollout_corr/logprob_abs_diff_mean` | missing, non-finite, or any post-warmup step **> 1e-4** |
| Grad | `actor/grad_norm` | missing from every post-warmup record, or NaN / Inf |
| Val reward at `MIN_TRAIN_STEPS` (default 100) | `val-core/*/reward/mean@*` | missing, recorded at another step, non-finite, or any source **< `VAL_REWARD_MIN`** (default **0.8**) |

`perf/time_per_step` and related `timing_s/*` keys are copied into
`report.json` under `"perf"` with no pass/fail.

`metrics.jsonl` is the raw per-step trainer dump. `collect_report.py` parses
it (falling back to the console log when it is empty) and writes `report.json`
with the gate results, the thresholds above, and the `"perf"` numbers.

### Run in CI

The workflow is `.github/workflows/l4_convergence.yml`. Trigger it in either
way:

- **Manual (GPU):** GitHub Actions → `l4_convergence` → **Run workflow** →
  choose `all` or `sd35_medium_ocr_lora_v1`; enable **run_npu** to also run on
  Ascend NPU.
- **Pull request (NPU):** apply the `L4-npu-ci` label. The workflow runs every
  case registered in `tests/convergence/run_l4_convergence.sh` on the static
  8-NPU runner (`linux-aarch64-a2b4-8`, image
  `swr.cn-north-4.myhuaweicloud.com/mindspeed/pr-verl-omni-a2:v010-vllm030-omni030`).
  The live PR head and label are checked before allocating NPUs;
  removing the label cancels its PR-triggered run. After checkout, CI
  installs verl from `.github/verl_pin.txt`, installs `TransferQueue==0.1.12`,
  and runs `tests/npu_smoke/sync_npu_stack.sh` to align the previous-generation
  image with current pins.

The launcher requires **8 visible accelerators**; the SD3.5 case uses 6. The GPU job runs on a dynamic `L20x8`
runner; the NPU job runs with `DEVICE=npu` and sources CANN from
`${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}`. When multiple
cases are selected, they run sequentially on the same machine.

After every run (pass or fail), the workflow uploads the available JSON/JSONL
and console logs under a fresh run/attempt-specific output directory in
`tests/convergence/outputs/l4_convergence/`:
`l4-convergence-outputs-<run_id>-<run_attempt>` includes JSON/JSONL and logs for GPU;
NPU uploads `l4-convergence-npu-outputs-<run_id>-<run_attempt>` and
`l4-convergence-npu-logs-<run_id>-<run_attempt>` separately.
A separate GitHub-hosted CPU job downloads the exact attempt's output artifact
and verifies the selected cases' 100-step reports and gates, even if the accelerator
runner returned success without a report. Missing or failed reports fail CI; diagnostic
uploads remain unconditional.

Keep L4 off the default pull-request merge path unless a maintainer explicitly
requests `L4-npu-ci`.

## Contributor Expectations

When submitting changes, pick the lowest layer that can catch the regression:

- Prefer L1 for pure Python behavior and CPU-testable APIs.
- Add L2 when the behavior only exists in GPU runtime paths.
- Reserve L3/L4 changes for benchmark, regression, dashboard, and release-readiness work.

For test placement and naming rules, see `[testing_guide.md](testing_guide.md)`.
