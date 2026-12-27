# NPU Smoke Tests

Last updated: 12/24/2026.

This guide explains how to add CI test cases for Huawei Ascend devices in verl-omni.

The workflow entry point is .github/workflows/npu_smoke.yml. The suite is split
into these runners:

- tests/npu_smoke/run_npu_smoke_core.sh runs rollout, worker, and engine checks.
- tests/npu_smoke/run_npu_smoke_e2e.sh runs end-to-end trainer checks.
- tests/npu_smoke/run_npu_smoke_tests.sh runs both groups sequentially for local use.
- tests/npu_smoke/run_npu_smoke_parallel.sh runs both groups concurrently on one eight-NPU host; `run_npu_smoke_tests.sh` execs it when `NPU_SMOKE_PARALLEL=1`.
- tests/npu_smoke/lib_npu_smoke.sh contains shared cleanup, logging, and summaries.

## Test Cases

| ID | Group | Name | Test entry point | NPUs (single-group run) |
|---|---|---|---|---:|
| 0 | core | vLLM-Omni rollout + sleep/wake-up | tests/workers/rollout/rollout_vllm/test_vllm_omni_generate_npu.py | 8 |
| 3 | core | Diffusers FSDP engine inference and training | tests/workers/test_diffusers_fsdp_engine_npu.py | 8 |
| 4 | core | Diffusion agent loop, request and step execution | tests/agent_loop/test_diffusion_agent_loop_npu.py::test_diffusion_single_turn_npu | 8 |
| 5 | core | Unseeded multi-worker rollout diversity | tests/agent_loop/test_diffusion_agent_loop_npu.py::test_rollout_without_seed_npu | 8 |
| 6 | core | Seeded multi-worker rollout reproducibility | tests/agent_loop/test_diffusion_agent_loop_npu.py::test_rollout_seed_reproducibility_npu | 8 |
| 7 | core | Standalone vLLM reward engine and OCR scoring | tests/reward_loop/test_reward_engine_npu.py::test_standalone_reward_engine_npu | 8 |
| 11 | core | Reward restart determinism and JPEG rule scoring | tests/reward_loop/test_reward_engine_npu.py::test_deterministic_reward_reproducibility_single_replica_npu; ::test_deterministic_reward_reproducibility_multi_replica_npu; ::test_rule_reward_npu | 8 |
| 12 | core | Request batching and step-execution output contracts | tests/workers/rollout/rollout_vllm/test_vllm_omni_generate_contracts_npu.py | 8 |
| 13 | core | FSDP/FSDP2 engine inference and training with SP=2 | tests/workers/test_diffusers_fsdp_engine_sp_npu.py | 8 |
| 14 | core | Ulysses SP=2/SP=4 forward and backward equivalence | tests/workers/test_diffusers_ulysses.py | 8 |
| 15 | core | FSDP2 trainable snapshot restore | tests/workers/test_trainable_snapshot_gpu.py | 8 |
| 16 | core | Qwen3-Omni Ascend grouped-MM experts | tests/pipelines/test_qwen3_omni_ascend_experts.py | 8 |
| 17 | core | Omni tool-agent image generation | tests/agent_loop/test_omni_agent_loop_worker_npu.py | 8 |
| 28 | core | FSDP2 LoRA adapter switch and EMA | tests/workers/test_diffusers_fsdp_lora_adapter.py | 8 |
| 30 | core | Image previews and H3 offload placeholders | tests/trainer/diffusion/test_artifact_preview_dump_npu.py; tests/pipelines/test_minimax_h3_meta_output_npu.py | 8 |
| 1 | e2e | Qwen-Image FlowGRPO trainer | tests/special_e2e/run_flowgrpo_qwen_image_npu.sh | 8 |
| 2 | e2e | Wan2.2 DanceGRPO trainer with Qwen2.5-VL reward | tests/special_e2e/run_dancegrpo_wan22_npu.sh | 8 |
| 18 | e2e | Qwen-Image FlowGRPO V1 sync | tests/special_e2e/run_flowgrpo_qwen_image_v1_npu.sh | 8 |
| 19 | e2e | Qwen-Image-Edit FlowGRPO V1 sync | tests/special_e2e/run_flowgrpo_qwen_image_edit_npu.sh | 8 |
| 20 | e2e | Qwen-Image online DPO V1 sync | tests/special_e2e/run_online_dpo_qwen_image_npu.sh | 8 |
| 21 | e2e | Qwen-Image DiffusionNFT V1 sync | tests/special_e2e/run_diffusionnft_qwen_image_npu.sh | 8 |
| 22 | e2e | Qwen-Image FlowGRPO V1 separate-async | tests/special_e2e/run_flowgrpo_qwen_image_v1_separate_async_npu.sh | 8 |
| 23 | e2e | MiniMax-H3 T2VA with managed ImageBind | tests/special_e2e/run_minimax_h3_imagebind_smoke.sh npu | 8 |
| 24 | e2e | Qwen3-Omni Thinker GSPO LoRA V1 | tests/special_e2e/run_gspo_qwen3_omni_thinker_lora_v1_npu_smoke.sh | 8 |
| 29 | e2e | Qwen3-TTS full-parameter GRPO | tests/special_e2e/run_qwen3_tts_grpo_npu.sh | 8 |

Test IDs stay stable across companion PRs, so gaps are intentional. Core
entries collect pytest cases; e2e entries run trainer workloads. These are
execution checks, not quality or convergence benchmarks.

Test 3 ports the `fsdp` case of `tests/workers/test_diffusers_fsdp_engine.py`
(GPU core ID 2). It reuses the GPU test's synthetic trajectories and engine
inference/training exercise, with `_native_npu` attention and sequence parallel
size 1. It requires at least two visible NPUs and a local tiny Qwen-Image model.
FSDP2 and sequence-parallel execution are not covered by this NPU case.
The test checks finite inference log probabilities, training loss, and gradient
norm; it does not establish GPU/NPU numerical parity or model convergence.

Run only the migrated case from the repository root after configuring the
[runtime environment](#runtime-environment):

```bash
DEVICE_NAME=npu NUM_NPUS=2 \
MODEL_PATH="${HOME}/.cache/modelscope/hub/models/tiny-random/Qwen-Image" \
python3 -m pytest -v -s tests/workers/test_diffusers_fsdp_engine_npu.py
```

The same case runs through `run_npu_smoke_core.sh` and the combined
`run_npu_smoke_tests.sh` entry point. Missing hardware or model files fail
explicitly rather than producing an all-skipped smoke success.

### Agent-loop execution and rollout seeds

Tests 4-6 reuse the GPU cases to check request/step execution, unseeded rollout
diversity, and seeded reproducibility. They use tiny Qwen-Image, rollout TP=2,
and two agent-loop workers. `NUM_NPUS` selects the allocation and must be even
and at least 2. Each test uses its full configured allocation.

The workflow prepares the local checkpoint. For a local run, prepare it first:

```bash
python3 tests/special_e2e/build_qwen_image_tiny_random.py \
    --output-dir "${HOME}/.cache/modelscope/hub/models/tiny-random/Qwen-Image"
```

After configuring the [runtime environment](#runtime-environment), run these
cases from the repository root:

```bash
export DEVICE_NAME=npu NUM_NPUS=8
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export ASCEND_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
export HCCL_NPU_SOCKET_PORT_RANGE=auto
python3 -m pytest -v -s tests/agent_loop/test_diffusion_agent_loop_npu.py
```

For a two-device local check, set both visibility variables to `0,1` and
`NUM_NPUS=2`. Missing hardware or model files fail the tests.

### Standalone reward engine

Test 7 checks standalone vLLM reward-server startup and OCR scoring with a tiny
random Qwen2.5-VL model generated offline. It starts `NUM_NPUS / 2` TP=2 reward
replicas without an actor rollout server. The first server uses a cold
inspection cache; later restarts in the same pytest module reuse that cache.

After configuring the [runtime environment](#runtime-environment), run:

```bash
NUM_NPUS=8 python3 -m pytest -v -s tests/reward_loop/test_reward_engine_npu.py
```

All nonzero exits, including native abort 134, fail the smoke group.

### Wan2.2 trainer with a reward model

With eight NPUs, test 2 runs one DanceGRPO training step with six actor NPUs
and a dedicated TP=2 Qwen2.5-VL reward engine on two NPUs. Prepare the
Qwen2.5-VL-3B-Instruct checkpoint before an offline run; set
`REWARD_MODEL_PATH` to its local directory
when needed. The test must complete training and exit 0.

### Qwen-Image V1 trainer variants

Entry 19 requires `qwen-vl-utils==0.0.14`; the e2e workflow installs it.
Entry 23 reuses the tiny H3 checkpoint at `$HOME/models/tiny-random/minimax-h3`
or builds it offline on CPU when missing. Set `H3_TINY_MODEL_DIR` to use a
different cache. If the cache is incomplete, the test builds in the run directory.
The H3 training step checks that the managed ImageBind scores distinguish
rollouts in a prompt group and produce a finite, nonzero actor gradient.
Grouped entries 18-23 choose their own fixtures. To reuse an existing
image-edit checkpoint, invoke its launcher directly:

```bash
MODEL_PATH=/path/to/Qwen-Image-Edit NUM_NPUS=8 \
  bash tests/special_e2e/run_flowgrpo_qwen_image_edit_npu.sh
```

Single-group runs retain the eight-NPU allocation. Full-CI shards use four
NPUs per group; launchers derive their batches from that allocation and retain
the training steps.

### Qwen3-TTS

Requires SoX, Qwen3-TTS at `.github/qwen_tts_pin.txt`, and the audio packages
in `tests/npu_smoke/requirements_tts_smoke.txt`. Only E2E and shard 1 prepare
these dependencies. Remove the workflow installation fallback once the CI
image includes and verifies SoX, the same SDK revision, and the audio pins.

After installing the prerequisites, cache the tiny source configs and
tokenizer files before an offline run:

```bash
bash tests/npu_smoke/prepare_tts_smoke.sh
```

Use `--check-only` to check SoX, imports, installed audio versions, and project
bounds without downloading the source. The workflow checks the SDK source
against the pinned archive separately.
The launcher runs two full-parameter updates with the existing duration reward.

## Add a New NPU Smoke Test

### 1. Add the smallest useful entry point

Use a pytest file under the relevant tests module for core integration coverage,
such as tests/workers, tests/agent_loop, or tests/reward_loop.
Use a shell script under tests/special_e2e for a trainer end-to-end path.

Keep tests small and reproducible:

- Use tiny-random checkpoints or weights cached on the CI runner.
- Use the smallest practical dataset, batch size, and training-step count.
- Do not require public model or dataset downloads at runtime.
- Preserve nonzero exit codes on failure.
- Do not reuse Ray processes left by another test.

### 2. Register the test in its group runner

Add core tests to run_npu_smoke_core.sh and trainer tests to
run_npu_smoke_e2e.sh. Assign an unused numeric ID and call run_test:

```bash
run_test 8 "my NPU smoke test" \
    env ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES}" \
        NUM_NPUS="${NUM_NPUS}" \
    python3 -m pytest -s tests/workers/test_my_npu_feature.py
```

Do not reuse an existing ID. Adding a test to an existing group needs no
workflow mapping change.

### 3. Configure devices

Group runners use eight NPUs by default and derive
ASCEND_RT_VISIBLE_DEVICES from --num-npus. Each command should receive both
ASCEND_RT_VISIBLE_DEVICES and NUM_NPUS. If a test requires a fixed number of
devices, validate it in the test entry point and fail with a clear message.

### 4. Update workflow groups and paths

The Resolve NPU CI groups step maps labels to groups as listed in
[CI Triggers](#ci-triggers). Multiple labels produce the union of their groups.
When both groups are selected, two eight-NPU jobs partition the test IDs into
even and odd shards. Each job runs its core cases on NPUs 0-3 and its e2e cases
on NPUs 4-7 concurrently; trainers within a shard remain sequential. A single
group label retains the eight-NPU group job. The setup_runner check succeeds
only when every selected job passes.

If the new test lives outside current path filters, add its path. Current
filters include verl_omni/**, tests/npu_smoke/**, tests/agent_loop/**,
tests/reward_loop/**, tests/workers/**, tests/trainer/**, tests/pipelines/**,
tests/special_e2e/**, pyproject.toml,
.github/workflows/npu_smoke.yml,
.github/vllm_omni_pin.txt, and .github/vllm_ascend_pin.txt.

### 5. Handle models and datasets

Prefer tiny checkpoints that can be generated and validated offline. Prepare
shared checkpoints in the workflow, model-specific core checkpoints in pytest
fixtures, and trainer checkpoints in their end-to-end launchers.
The Wan2.2 launcher prepares and validates its checkpoint
before training, so selecting only the core group does not prepare Wan2.2
weights.
Builders should reuse a valid cached checkpoint, rebuild missing or stale
components, and reload saved assets when file-presence checks are not
sufficient. Keep checkpoint paths overridable and do not overwrite shared
caches.

### 6. Validate locally

Run from the repository root in an environment with CANN, vLLM, vLLM-Ascend,
and vLLM-Omni installed.

Run all groups:

```bash
bash tests/npu_smoke/run_npu_smoke_tests.sh --num-npus 8
```

To run both groups concurrently in one dedicated eight-NPU CI container:

```bash
NPU_SMOKE_PARALLEL=1 bash tests/npu_smoke/run_npu_smoke_tests.sh --num-npus 8
```

Only this optional parallel command allocates NPUs `0,1,2,3` to core and
`4,5,6,7` to e2e. Sequential and single-group commands allocate eight NPUs per
group. Each launcher assigns actor, rollout and reward workers within its
allocation; parallel-mode replica counts and derived batch sizes may differ.
Use the eight-NPU commands for the original allocation coverage. E2e trainers
remain sequential within their group.

Unset shared `MODEL_PATH`, `TOKENIZER_PATH`, `DATA_DIR`, `TRAIN_FILES`,
`VAL_FILES` and `NPU_SMOKE_TEST_IDS` overrides before parallel execution. Use a
dedicated test environment because final cleanup stops its Ray/model processes.
Native aborts and log-writing failures remain failures. To reproduce the two
CI jobs on one host, run the following commands sequentially (both must pass):

```bash
NPU_SMOKE_PARALLEL=1 NPU_SMOKE_SHARD_INDEX=0 bash tests/npu_smoke/run_npu_smoke_tests.sh --num-npus 8
NPU_SMOKE_PARALLEL=1 NPU_SMOKE_SHARD_INDEX=1 bash tests/npu_smoke/run_npu_smoke_tests.sh --num-npus 8
```

Without a shard index, all entries run. With both CI groups selected, these
commands run on separate runners when both machines are available; otherwise
the queued job waits for a runner.

Run one group:

```bash
bash tests/npu_smoke/run_npu_smoke_core.sh --num-npus 8
bash tests/npu_smoke/run_npu_smoke_e2e.sh --num-npus 8
```

Select devices explicitly:

```bash
ASCEND_RT_VISIBLE_DEVICES=0,2,4,6 NUM_NPUS=4 \
    bash tests/npu_smoke/run_npu_smoke_core.sh
```

Before committing:

```bash
bash -n tests/npu_smoke/*.sh
pre-commit run --all-files
```

bash -n checks syntax only; it does not start Ray or allocate NPUs. Pre-commit
may reformat files, so review changes and rerun it until all hooks pass.

## CI Triggers

Pushes to main or v0.* run both groups directly via `.github/workflows/npu_smoke.yml`.
Pull requests targeting those branches run via `.github/workflows/pr-ci.yml`
(after `pr_lint` and matching `cpu_unit_tests`) once a supported label is applied:

| Label | Requested groups |
|---|---|
| ready-for-ci | core e2e |
| ci-npu | core e2e |
| ci-npu-core | core |
| ci-npu-e2e | e2e |

Labels are not mutually exclusive. Applying both ci-npu-core and ci-npu-e2e
runs both groups.

## Multi-Node NPU Smoke

`.github/workflows/npu_multinode_smoke.yml` runs the two V1 smokes on two
16-NPU worker nodes through the in-cluster RayJob submitter: Qwen3-Omni Thinker
GSPO and Qwen-Image FlowGRPO. It is standalone: `pr-ci.yml` does not gate or
call it.

| Trigger | Effect |
|---|---|
| Schedule (`0 18 * * *`, 02:00 Asia/Shanghai) and `workflow_dispatch` | Both smokes with `TOTAL_TRAIN_STEPS=2` |
| Pull request labeled `ci-npu-multinode` | Both smokes with `TOTAL_TRAIN_STEPS=1`, only when the diff matches the workflow's `paths:` filter |

The GitHub job runs on the zero-NPU submitter pool
`linux-aarch64-a3-800i-omni-0`, with cluster DNS (`--dns 10.247.3.10`), and this
A3 image:

```text
swr.cn-north-4.myhuaweicloud.com/mindspeed/pr-verl-omni-a3:v011-vllm033-omni033
```

It stages the checkout under the shared `/root/.cache/verl_ci/verl-omni`, submits
a RayJob with `WORKER_REPLICAS=2` through
`tests/npu_smoke/multinode/submit_and_wait_rayjob.sh`, and watches it to
completion. The RayJob head pod has no NPUs and runs the driver
`tests/special_e2e/run_npu_multinode_smoke.sh`; the two 16-NPU worker pods are sized by
`npu_multinode_patches.json` and placed on distinct hosts by the submitter's
RayJob template (required hostname anti-affinity).
Inside the head pod, `tests/npu_smoke/multinode/run_multinode_testing.sh` installs
the checkout on every pod, the launcher runs `preflight_npu_multinode.py` (two
worker nodes with 16 free NPUs each, shared-filesystem visibility, expected
worker env) and both smokes with `++trainer.nnodes=2` overrides, and
`actor_placement_probe.py` proves the actor workers landed on both nodes.
Logs land under `/root/.cache/verl_omni_ci/<run>-<attempt>/logs` on the shared
cache and are uploaded as the `npu-multinode-smoke-logs` artifact; a final step
deletes the run's RayJobs.

`tests/utils/test_npu_multinode_launcher_on_cpu.py` covers the launcher command
lines, the preflight selection, the placement probe and the
`NPU_E2E_SKIP_DEVICE_COUNT_CHECK` knob on CPU.

## Runtime Environment

Each job reserves eight NPUs on `linux-aarch64-a2b4-8`, a 120 minute timeout,
16 GiB shared memory, and this image:

```text
swr.cn-north-4.myhuaweicloud.com/mindspeed/pr-verl-omni-a2:v010-vllm030-omni030
```

The image carries the previous generation of the pinned stack (CANN, torch,
torch-npu, triton-ascend, editable vllm / vllm-ascend / vllm-omni / verl).
After checkout, `tests/npu_smoke/sync_npu_stack.sh` reinstalls the pinned
generation — `.github/*_pin.txt`, the `pyproject.toml` vllm pin, and
torch-npu/triton-ascend/fla-npu mirroring `docker/Dockerfile.npu` — on top of
it, so the jobs run the pinned stack even when the registry image for that
generation has not been rebuilt yet. The sync installs vllm-ascend pure-python
(`COMPILE_CUSTOM_KERNELS=0`) because the smoke suite runs tiny models through
the native op path and the full aclnn ops build would cost most of the job
timeout; the `vllm_ascend_C` module (rollout sleep/wake_up) and the
`add_rms_norm_bias` aclnn op (the reward-model engine) are still built
in-job.
Native builds default to at most eight parallel jobs per CMake invocation,
bounded by available CPUs and independent of model OpenMP settings.
Set `CMAKE_BUILD_PARALLEL_LEVEL` to override this build limit.

When the registry image at the current generation exists, the workflow pins
its tag directly and the sync step is dropped.

The workflow prints CANN details, npu-smi output, relevant Ascend variables,
and the synced vLLM component versions.

The FlowGRPO and DanceGRPO end-to-end launchers source CANN and ATB before
starting the workload:

```bash
source "${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}/set_env.sh"
source /usr/local/Ascend/nnal/atb/set_env.sh
```

Set `ASCEND_HOME_PATH` to the toolkit directory for a custom installation.
If it is unset or empty, the launchers use the `latest` symlink. The selected
CANN version must remain compatible with the image's PyTorch and torch-npu.

Both group runners source `lib_npu_smoke.sh`, which defaults `VLLM_PLUGINS`
to `ascend` and preloads jemalloc before starting the tests. If jemalloc is
not already in `LD_PRELOAD`, the library uses `JEMALLOC_PATH` or discovers a
readable library through `ldconfig`; a missing library fails the run. Set
`JEMALLOC_PATH` for a custom installation.

For direct pytest execution outside a group runner, export `VLLM_PLUGINS=ascend`
and preload the installed jemalloc library before launching Python.

The diagnostics and artifact-upload steps are defined directly in the workflow.
The NPU runner executes the job in a container, so repository-local composite
actions may otherwise be resolved against a different host workspace.

## Runtime Cleanup, Results, and Artifacts

Serial groups clean up Ray and stale model workers before each test and on
exit. Parallel shards clean up globally only before starting both groups and
after they finish; child groups skip global cleanup to avoid interrupting each
other. A crashed workload can therefore leave processes that affect later
tests in the same shard. Run the suite in its own container.

Per-test logs are stored under:

```text
logs/npu_smoke/<group>/<timestamp>/
```

Each test writes test_<id>.log and each group writes summary.log. The workflow
also writes group console logs under logs/npu_smoke/parallel/.

Each job uploads logs/npu_smoke/** even after failure, as
npu-smoke-logs-core/e2e for single-group runs or npu-smoke-logs-shard-0/1 for
full CI. A failed job does not cancel the other selected job.

Every nonzero test exit, including native abort 134 after a pytest or training
completion message, remains a failure. Keep the raw exit code and full log
when reporting a failed run.

A `run_test` command that exits `0` can still hide a broken rollout: the V1
agent loops log the session error (`Session failed for uid=...` or
`Error in _run_prompt ...`) and let the replay buffer pad or refill the prompt
group. `run_test` scans each test log with
[`check_gpu_smoke_log.py`](../../tests/gpu_smoke/check_gpu_smoke_log.py) and
reports `FAIL ... exit=0 log_guard=1` when it finds such a line. Parallel
shards write child output to files, so after a failed shard the parallel runner
prints each failed group's `summary.log` and the last 300 lines of every failed
test log into the job log; the artifact holds the full files.
