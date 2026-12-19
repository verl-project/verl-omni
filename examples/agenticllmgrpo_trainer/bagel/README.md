# BAGEL Co-RL (joint UND + GEN) training

Last updated: 12/19/2026

One BAGEL-7B-MoT actor learns Hermes tool-calling UND turns with token GRPO and
`generate_image` calls with GEN FlowGRPO. The entrypoint is
`python3 -m verl_omni.trainer.main_omni`; see the
[design RFC](https://github.com/verl-project/verl-omni/issues/453).
Each composite optimizer step waits for all sibling episodes. No weights are
published mid-episode.

## Setup and launch

Install the [training dependencies](../../../docs/start/install.md), download the
published `ByteDance-Seed/BAGEL-7B-MoT` checkpoint, and run from the repository root.
The default acceptance topology uses four GPUs: actor and GEN share the pool,
UND AR uses two-device slices, and the reward model spans the pool with TP=4.
UND must remain the published BAGEL checkpoint emitting Hermes `<tool_call>`;
do not substitute a Qwen actor. The independent Mode (2a) recipe is unchanged.

```bash
export BAGEL_MODEL_PATH="$HOME/models/ByteDance-Seed/BAGEL-7B-MoT"
export REWARD_MODEL=/path/to/UnifiedReward-2.0-qwen3vl-2b
export UNICOT_REFLECTION_DIR=/path/to/UniCoT-Self-Reflection-6K
export UNICOT_BREAKDOWN_DIR=/path/to/UniCoT-Breakdown-3K
bash examples/agenticllmgrpo_trainer/bagel/run_agentic_bagel_rpco_lora.sh
```

The launcher uses `PYTHON` (defaulting to `python3` on PATH) and respects explicit
`CUDA_HOME` when set. `DEBUG=1` enables shell tracing.

The launcher rebuilds UniCoT parquet by default. `REBUILD_UNICOT=0` reuses
existing `UNICOT_TRAIN` / `UNICOT_TEST`; missing files still trigger a build.
The default capped split uses 3,000 training rows, reflection mix 0.65, validation
ratio 0.05, and seed 42. `UNICOT_TRAIN_SIZE=full` removes the cap. Set reward weights before rebuilding with
`RPCO_W_REFLECT`, `RPCO_W_PLAN`, `RPCO_W_FORMAT`, `RPCO_W_TOOL` and `RPCO_W_RESULT`.
A seeded validation panel of 24 prompts per task excludes duplicate training
prompts; `VAL_PANEL_PER_TASK=0` instead uses the first `VAL_MAX_SAMPLES=32` rows.

## Defaults and overrides

Environment settings replace recipe defaults; final command-line Hydra overrides
win over both. The recipe requires four visible devices and uses a single
UnifiedReward model for image scoring and rubric feedback. The GEN deploy
file must match `ROLLOUT_TP`.

| Setting | Four-GPU default |
| --- | --- |
| `CUDA_VISIBLE_DEVICES` / `UND_N_GPUS` / `ROLLOUT_TP` / `REWARD_TP` | `0,1,2,3` / `2` / `2` / `4` |
| Reward | v2 with UnifiedReward and rubric feedback |
| `TRAIN_BSZ` / `N` / `S` | `4` prompts / `8` sibling episodes / `1` seed per call: 32 episodes per step |
| `PPO_MINI` / `PPO_MICRO` | `TRAIN_BSZ` / `1` |
| `GEN_STEPS` / `GEN_HW` / `NOISE_LEVEL` | `10` / `512` / `0.8` |
| `SDE_WINDOW_SIZE` / `SDE_WINDOW_RANGE` | `2` / `[0,2]` |
| `CFG_TEXT_SCALE` / `CFG_IMG_SCALE` | `4.0` / `1.5` |
| `LORA_RANK` / `LORA_ALPHA` | `8` / `16` |
| `MAX_PROMPT_LEN` / `MAX_UND_TURNS` / `MAX_GENERATE_PASSES` | `2048` / `8` / `3` |
| `ROLLOUT_TEMPERATURE` / `ROLLOUT_TOP_P` / `ROLLOUT_TOP_K` / `ROLLOUT_REPETITION_PENALTY` | `0.9` / `0.95` / `50` / `1.05` |
| `ROLLOUT_GPU_MEM_UTIL` / `UND_GPU_MEM_UTIL` / `REWARD_GPU_MEM_UTIL` | `0.25` / `0.40` / `0.15` |
| `ACTOR_LR` / `GEN_LR` | `3e-5` / `1e-4` |
| `LR_WARMUP_RATIO` / `LR_SCHEDULER` / `MIN_LR_RATIO` | `0.05` / `cosine` / `0.1` |
| `NORM_ADV_BY_STD` / `GEN_NORM_ADV_BY_STD` | `False` (the default `grpo_std_floor` still divides by group standard deviation floored at 0.05) / `True` (batch-wide GEN std) |
| `USE_KL_LOSS` / `KL_LOSS_COEF` / `KL_LOSS_TYPE` | `True` / `0.001` / `low_var_kl`; UND reference is LoRA-off base |
| `ROLLOUT_RS` / `ROLLOUT_RS_THRESHOLD` / `GEN_CLIP_RATIO` | `seq_mean_k1` / `20` / `0.02` |
| `SAVE_FREQ` / `RESUME_MODE` / `MAX_CKPT_KEEP` | `25` / `auto` / `2` |
| `TOTAL_STEPS` / `TEST_FREQ` / `VAL_GEN_STEPS` | `200` / `30` / `50` (deterministic ODE validation) |

`S=1,N<2` is rejected because GEN advantages would be zero. `J` and `K` denote
actual UND turns and generation calls within an episode. `ENABLE_PEC=1` enables both
conditioning reuse and routing affinity; `PEC_SIZE=max(32,S*N*AGENT_WORKERS)` with
8 agent workers. Every weight publish invalidates conditioning and LoRA caches.
`BAGEL_UND_AR_SERVING_READY=1` is an explicit serving-readiness assertion; validate
Hermes tool calls after serving changes. It is not a serving probe.

`RUN_DIR` defaults to `outputs/bagel_corl_$RUN_TS`. `DEFAULT_LOCAL_DIR` overrides
the otherwise shared `checkpoints/<project>/<experiment>` checkpoint directory.
`AGENTIC_VAL_VIZ=1` adds four fixed holdout renders without adding queue rows.

## Reward and acceptance checks

The composite reward retains reflect, plan, format, tool, result, image, protocol,
and done dimensions. The v2 objective uses trusted continuous GEN scores for
image credit. Inspect validation dimensions and `bagel_corl/reward_dim/*` alongside
`reward_valid` / `reward_no_image` means and counts; `critic/score/mean` is a noisy
rollout sample mean, not a learned critic or a convergence proof.

`BAGEL_CORL_DIVERGENCE_ABORT=1` arms the tripwire: excessive KL (>20), gradient norm
(>100), or nonfinite readings fail the step. Keep checkpointing enabled to bound
lost work. Preserve these defaults when comparing against a convergence baseline.

```bash
bash -n examples/agenticllmgrpo_trainer/bagel/run_agentic_bagel_rpco_lora.sh
python -m pytest tests/trainer/omni/test_bagel_corl_recipe_on_cpu.py -q
torchrun --standalone --nproc_per_node=2 tests/special_e2e/test_bagel_corl_joint_gradient_cuda.py
```

The CPU test checks captured launch arguments, quoting, caller precedence, and
failure propagation. The manual CUDA test exercises production composite engine
routing and gradients with tiny forward adapters; it does not prove real BAGEL
serving or convergence. Before replacing a working baseline, also run real UND/GEN
rollouts, a composite update, synchronized serving, checkpoint restore, and a
matched-seed short evaluation on the target GPU environment.

## Café poster at validation step 90

On October 28, the [original BAGEL run](https://github.com/verl-project/verl-omni/pull/743)
revisited the café poster from [demo 2 in #424](https://github.com/verl-project/verl-omni/pull/424).
This was a reward v2 reflection holdout (`sample_9001`, policy version 90).
The rewrite raised UnifiedReward by **0.022** and put the headline on one line.
Both posters missed “Daily” and misprinted the opening time.

The task called for a vertical poster with “ARTISAN ROAST” above a ceramic cup
on a rustic wooden table, warm amber light and the footer “Freshly Brewed Daily — Open at 7 AM”.

| Observation | Initial generation `#00` | Rewrite `#01` |
| --- | --- | --- |
| Poster | <img src="https://github.com/user-attachments/assets/184d4ad7-98d6-4afe-b720-cd73d29d1986" width="320" alt="First café poster with a two-line headline"> | <img src="https://github.com/user-attachments/assets/640dddea-9eb3-462b-9b92-05d13813d416" width="320" alt="Revised café poster with a single-line headline"> |
| Headline and detail | Two-line headline | One-line headline, sharper cup and steam |
| Footer | `FRESHLY BREWED / OPEN ↵7 AM` | `Freshly Brewed - Open at 7 A.,M` |
| UnifiedReward | 0.611 → NO | 0.633 → YES |
| Judge text | C=0.80, A=0.60 | C=0.80, A=0.60 |

The historical stop decision used a **0.62** UnifiedReward threshold. The judge’s
C/A scores stayed fixed, and its first assessment incorrectly accepted the footer.
The current launcher defaults to **0.56** and also requires rubric agreement.

### Five turns from generation to stop

```mermaid
flowchart TD
    T1["1 · Generate the first poster<br/>433-character prompt"] --> T2["2 · Judge image 00<br/>0.611 · NO"]
    T2 --> R["Forced reflection<br/>Append both suggested fixes"]
    R --> T3["3 · Generate the revision<br/>662-character prompt"]
    T3 --> T4["4 · Judge image 01<br/>0.633 · YES"]
    T4 --> S["Stop cue blocks further tool calls"]
    S --> T5["5 · Policy returns no tool call<br/>Missing terminal Done."]
```

1. The policy removed the brevity instruction from the request and called `generate_image`.
2. It passed the same prompt as both `user_request` and `image_prompt` to `judge_image`.
   The judge suggested sharpening the image and increasing resolution or improving denoising.
3. After a 541-character reflection cue, the policy appended both suggestions verbatim.
   It added 229 characters without deleting any text or correcting the footer.
4. The second judge call used the rewritten prompt for both fields. The judge flagged
   footer legibility and texture even though UnifiedReward crossed the stop threshold.
5. A 442-character stop cue required exactly `Done.` and blocked the last available
   generation call. The policy returned `<no工具调用>` (“no tool call”) in seven tokens.
   The episode closed with `kind=continue` and `autonomous_done=False`.

The image objective and UND reward were both **0.624**. Of 1,764 response tokens,
783 were policy samples (`mask=1`). Judge observations and harness cues were masked
out (`mask=0`). Check the rendered text and terminal action separately from the reward.

### November 3 training plots

<img src="https://github.com/user-attachments/assets/d40a00e9-e980-4078-b284-ed1ae614fa94" width="490" alt="Mean rollout score through step 60">
<img src="https://github.com/user-attachments/assets/f27223d1-ff07-4903-a510-f04a7544ab35" width="490" alt="Mean UniCoT reflection validation reward through step 60">

Mean UniCoT reflection validation reward rose from about 0.64 at step 0
to 0.77 at step 40 and stayed near that level at step 60. The training
score fluctuated across steps. These plots cover the first 60 steps and
do not show the step 90 poster evaluation.
