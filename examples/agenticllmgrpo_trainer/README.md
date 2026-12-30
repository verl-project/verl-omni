# Agentic LLM RPCO trainer

Last updated: 12/19/2026

This recipe runs RPCO stage-3 GRPO on the UniCoT Self-Reflection and Breakdown
datasets. The trainable agent LLM calls two frozen services:

1. `generate_image` produces a candidate image.
2. `judge_image` returns correctness, aesthetics, findings, and a
   `good_enough` decision.
3. The agent stops or rewrites the image prompt.

RPCO combines reflection, plan, format, tool, result, and improve rewards from
`verl_omni.utils.reward_score.agentic_multidim_reward`. Trajectories come from
`image_gen_tool_agent` + `OmniAgentLoopManager`, and parquet rows are built by
`build_unicot_agentic_rl`.

## Start the frozen tools

Use GPUs that are not assigned to the trainer:

```bash
CUDA_VISIBLE_DEVICES=0 \
  bash examples/agenticllmgrpo_trainer/agent_llm/run_image_gen_tool_server.sh
```

```bash
CUDA_VISIBLE_DEVICES=1 \
  bash examples/agenticllmgrpo_trainer/agent_llm/run_judge_image_tool_server.sh
```

Defaults listen on `127.0.0.1:8092` (image) and `127.0.0.1:8093` (judge).

## Run stage 3

The launcher rebuilds UniCoT parquet by default (`REBUILD_UNICOT=1`), then
starts GRPO via `verl.trainer.main_ppo` (Qwen3-VL is not an `OmniModelBase`
architecture; `agentic_image_gen` is injected with Hydra `+` overrides):

```bash
CUDA_VISIBLE_DEVICES=2,3 N_GPUS=2 TOTAL_STEPS=200 \
  bash examples/agenticllmgrpo_trainer/agent_llm/run_agentic_rpco.sh
```

By default the builder uses Hugging Face cache directories for:

- `Fr0zencr4nE/UniCoT-Self-Reflection-6K`
- `Fr0zencr4nE/UniCoT-Breakdown-3K`

Set `UNICOT_REFLECTION_DIR` and `UNICOT_BREAKDOWN_DIR` to the dataset cache roots
containing `snapshots/` and `refs/`. Rebuilt files default to the experiment’s
`data/` directory. Set `TRAIN_FILE` and `VAL_FILE` to reuse specific paths. The full parsed dataset is used unless
`UNICOT_TRAIN_SIZE` / `UNICOT_VAL_SIZE` is set for a smoke run (capped sizes
fail closed if the mix cannot be met).

Useful controls:

- `RPCO_INIT_CKPT`: initialize from a stage-1 agent checkpoint.
- `RPCO_W_REFLECT`, `RPCO_W_PLAN`, `RPCO_W_FORMAT`, `RPCO_W_TOOL`,
  `RPCO_W_RESULT`, `RPCO_W_IMPROVE`: per-dimension weights baked into parquet
  ground truth (`RPCO_W_TOOL_CALL` is accepted as an alias for `RPCO_W_TOOL`).
  `RPCO_W_PLAN` is active on plan rows only. `RPCO_W_IMPROVE` scores the
  judge-outcome lift across distinct generated images in a closed, unblocked
  rewrite chain starting from `good_enough=NO`; set `RPCO_W_IMPROVE=0` to score
  without it.
- `AGENTIC_VLLM_OMNI_URL` / `AGENTIC_VLLM_URL`: sidecar endpoints, forwarded
  to Hydra `agentic_image_gen.vllm_omni_url` / `vllm_url`.
- `AGENTIC_E2E_ROOT`: dump root for trajectory and image artifacts
  (`agentic_image_gen.e2e_root`).
- `VAL_VIZ_CASES_PATH`: optional JSON holdout fixture passed to
  `agentic_image_gen.val_viz_cases_path` (defaults to
  `examples/agenticllmgrpo_trainer/agent_llm/val_viz_holdout.json`; set empty
  to disable holdout visualization dumps).
- `TEST_FREQ` and `VAL_BEFORE_TRAIN`: periodic validation.
- `VAL_ROLLOUT_N`: greedy validation rollout count; defaults to 1.
- `REBUILD_UNICOT=0`: reuse train and validation files from the same build. The launcher verifies a private copy of both files. Rebuild once for files created before build IDs were added.
- `MLFLOW_TRACE_BACKEND`, `MLFLOW_TRACKING_URI`, `MLFLOW_TRACE_EXPERIMENT`,
  `TRACE_MAX_SAMPLES_PER_STEP_PER_WORKER`: optional MLflow rollout traces (requires
  `mlflow` installed in the environment; set `MLFLOW_TRACE_BACKEND=""` to disable
  tracing and omit `"mlflow"` from `trainer.logger`).

Reward wiring:

- `reward.reward_manager.name=naive` (text trajectory; not `VisualRewardManager`)
- `reward.custom_reward_function.path=pkg://verl_omni.utils.reward_score.agentic_multidim_reward`
- `reward.custom_reward_function.name=compute_score`

## Training results

The [original RPCO run](https://github.com/verl-project/verl-omni/pull/424) trained
`Qwen/Qwen3-VL-2B-Instruct` on two GPUs for 200 steps. Each step sampled eight
rollouts for each of eight prompts, giving 12,800 rollouts across 1,600 prompts.
The prompt and response limits were each 8,192 tokens, with up to 16 assistant turns.

The following means come from `hermes_actions/step_*.jsonl` under
`outputs/e2e/agentic_rpco_20260918_074400`.

| metric (mean per rollout)             | steps 1-20 | steps 21-100 | steps 101-200 |
| ------------------------------------- | ---------- | ------------ | ------------- |
| `score`                               | 0.436      | 0.453        | 0.485         |
| `num_prompt_rewrites`                 | 1.38       | 1.39         | 2.66          |
| `num_generate_image_prompts` (exec.)  | 2.36       | 2.39         | 3.66          |
| `num_generate_image_prompts_dropped`  | 0.0016     | 0.0008       | 0.0005        |
| `judge_delta`                         | 0.050      | 0.086        | 0.097         |
| `judge_parse_ok_rate`                 | 0.971      | 0.996        | 0.9998        |
| `rollout_valid`                       | 0.980      | 0.999        | 0.9998        |

The mean score rose from 0.436 to 0.485 as the policy made more rewrites.
Both `reward_done` and `protocol_ok` stayed at zero throughout the run.
The training mix was 87.8% reflect and 12.2% plan. The builder applies
`UNICOT_MIX_RATIO` only to splits capped with `UNICOT_TRAIN_SIZE` or `UNICOT_VAL_SIZE`.

## Validation holdouts

New runs store each attempt under `rollout_trajectories/holdout/<attempt>/step_*/` so retries cannot mix images and transcripts.

Validation ran before training and every ten steps. The holdout traces in
`rollout_trajectories/holdout/<attempt>/step_*/sample_90xx.json` record images and tool calls
without reward scores. The middle column counts passes that produced an image.

| sample | task    | step 0 img / tool calls | passes w/ >= 1 img (of 21) | step 200 img / tool calls |
| ------ | ------- | ----------------------- | -------------------------- | ------------------------- |
| 9001   | reflect | 3 / 6                   | 21 / 21                    | 3 / 7                     |
| 9002   | plan    | 1 / 3                   | 21 / 21                    | 1 / 15                    |
| 9003   | reflect | 3 / 7                   | 21 / 21                    | 3 / 7                     |
| 9004   | plan    | **0 / 0**               | 20 / 21                    | 3 / 10                    |

Sample 9004 exhausted its token budget before calling a tool at step 0.
It produced three images at every check from step 10 through step 200.

### Chinese festival poster

| Initial prompt | First addition | Second addition |
| --- | --- | --- |
| `Vertical royal-blue flat-design festival poster: gray 'Sofa Montain Slummerfest' + white 'Annual Napping Festival 2025', black calligraphic '沙发山打呼节', lounging illustrated tiger + red-heart bubble, cat-band list left, event/ticket details right, sponsor strip` | `text legible, layout well-structured, flat minimalist aesthetic` | `text clearly legible, content correctly placed` |
| <img src="https://github.com/user-attachments/assets/6d3154de-a98e-4c3f-a94f-32f0c568ed09" width="280" alt="Chinese festival poster, generation 1"> | <img src="https://github.com/user-attachments/assets/d21bb936-c59c-456f-ae2c-db9d111f98f9" width="280" alt="Chinese festival poster, generation 2"> | <img src="https://github.com/user-attachments/assets/07badeda-354f-411b-9f5f-c8d991538266" width="280" alt="Chinese festival poster, generation 3"> |

The policy added instructions about legibility and placement without forced
reflection. The judge's correctness score stayed at zero.

### Café poster

| Initial prompt | First addition | Second addition |
| --- | --- | --- |
| `A vertical cafe poster, headline 'ARTISAN ROAST', ceramic cup on wooden table, footer 'Freshly Brewed Daily — Open at 7 AM', cozy amber grading` | `warm amber headline, serif footer, centered cup` | `Watermark 'Artisan Roast'` |
| <img src="https://github.com/user-attachments/assets/b89396b5-0410-4dc5-99e7-881166d75d56" width="280" alt="Café poster, generation 1"> | <img src="https://github.com/user-attachments/assets/3a61b571-804b-4589-9ee3-6549ca8d629d" width="280" alt="Café poster, generation 2"> | <img src="https://github.com/user-attachments/assets/e60b5d68-1a4e-4dcf-bea7-fa0fd4ab251a" width="280" alt="Café poster, generation 3"> |

The harness prompted reflection on turns 3, 5 and 7. The second addition
introduced a watermark that contradicted the judge's feedback.

## CPU tests

Run from the repository root.

```bash
python -m pytest -q --asyncio-mode=auto \
  tests/agent_loop/test_omni_agent_loop_on_cpu.py \
  tests/agent_loop/test_tool_agent_loop_on_cpu.py \
  tests/tools/test_agentic_image_gen_hydra_env_on_cpu.py \
  tests/tools/test_agentic_tools_on_cpu.py \
  tests/utils/dataset/test_build_unicot_agentic_rl_on_cpu.py \
  tests/utils/reward_score/test_agentic_multidim_reward_on_cpu.py \
  tests/utils/misc/test_metrics_utils_on_cpu.py \
  tests/utils/test_plan_protocol_on_cpu.py \
  tests/utils/test_text_clip_on_cpu.py \
  tests/utils/agentic/test_artifacts_on_cpu.py \
  tests/utils/reward_score/test_agentic_reward_on_cpu.py
```

## Rollout tracing

When `MLFLOW_TRACE_BACKEND=mlflow` (the default; set `MLFLOW_TRACE_BACKEND=""` if
`mlflow` is not installed), the launcher configures
`actor_rollout_ref.rollout.trace.backend=mlflow` with `token2text=true`, includes
`"mlflow"` in `trainer.logger`, and initializes the sqlite store under
`outputs/e2e/mlflow/<experiment_name>.db` before rollout workers start.

```bash
# Four slashes after sqlite: (sqlite:/// + absolute path) keep the path absolute.
mlflow ui --backend-store-uri "sqlite:///$PWD/outputs/e2e/mlflow/<experiment_name>.db"
```

Open the experiment named by `MLFLOW_TRACE_EXPERIMENT` (default
`verl_omni_agentic`) and inspect its Traces tab. Filter traces by `tags.step`,
`tags.sample_index`, `tags.rollout_n`, and `tags.validate`.

## Scope note

RPCO dimensions are computed locally by `agentic_multidim_reward`; this recipe
does not require an external per-dimension reward HTTP service.
