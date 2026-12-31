# DualGRPO Trainer

Last updated: 12/31/2026

This example post-trains `Qwen-Image` with **DualGRPO** on reasoning-heavy text-to-image prompts from [R2I-Bench](https://github.com/jkkjjj/r2i-bench/tree/main/data/prompts). Rollout uses `vllm-omni`. The LLM text encoder and the diffusion transformer (DiT) are updated together from image-grounded rewards.

DualGRPO is the reinforcement-learning stage of [Think-Then-Generate: Reasoning-Aware Text-to-Image Diffusion with LLM Encoders](https://openreview.net/forum?id=RAULvuDNNP) ([arXiv:2601.10332](https://arxiv.org/abs/2601.10332)). In that paradigm, the LLM encoder reasons about a raw user prompt and rewrites it; embeddings of the rewritten prompt condition the DiT. The paper first activates this think-then-rewrite pattern with supervised fine-tuning. This directory runs the DualGRPO stage that follows. The data preprocessor inserts the think-then-rewrite system prompt used at rollout; it does not run that SFT stage.

For the shared FlowGRPO denoising loss used by the DiT update, see [Algorithms - Flow-GRPO](../../docs/algo/flowgrpo.md). For environment setup, see the [installation guide](../../docs/start/install.md). Async reward placement is described in [Async Reward](../../docs/algo/async_reward.md).

## Installation

Follow the [installation guide](../../docs/start/install.md) to set up the base environment, including `vllm-omni`.

The launch scripts target a single node. Joint full-weight training uses the async script (`run_qwen_image_async_reward.sh`), which splits devices into an actor/rollout pool and a dedicated UnifiedReward pool. Visible GPUs must cover both pools.

## How DualGRPO is wired

Qwen-Image is trained as a composite policy: Qwen2.5-VL writes a reasoning trace and a revised prompt, then MMDiT renders that prompt into images. Both stages receive a policy-gradient update when `algorithm.trainer_type=composite_policy_gradient`, `actor_rollout_ref.model.model_type=diffusion_composite_model`, and `actor_rollout_ref.model.train_ar=True` are set together. The composite engine starts on the AR text encoder, `infer_batch` moves it to the DiT, and the actor update then runs on the DiT. The trainer then:

1. Repeats each prompt `actor_rollout_ref.rollout.m` times and samples one reasoning trace per copy (`composite_single_turn_agent`).
2. For each rewritten prompt, samples `actor_rollout_ref.rollout.n` images with a FlowGRPO SDE window (`sde_type=sde`).
3. Scores every image. The sub-reward whose config key is `ar` is averaged across the `n` images of a trace and becomes the encoder outcome reward. The weighted sum of `reward.reward_functions.*.weight` becomes the DiT outcome reward.
4. Estimates group-relative advantages with `algorithm.adv_estimator=flow_grpo`, then updates the encoder on its `m` traces and the DiT on the `m × n` image trajectories with `actor_rollout_ref.actor.diffusion_loss.loss_mode=dual_grpo`.

In the paper, one prompt yields \(J\) reasoning traces and \(K\) images per trace. These scripts set \(J\) with `rollout.m` and \(K\) with `rollout.n`.

The DiT loss follows FlowGRPO. The encoder update is a GRPO-style token update on the reasoning trace, using the mean image reward of that trace.

## Prepare the dataset

Download the R2I-Bench prompt CSVs from:

- [https://github.com/jkkjjj/r2i-bench/tree/main/data/prompts](https://github.com/jkkjjj/r2i-bench/tree/main/data/prompts)

Place them so each file lives at:

```text
$WORKSPACE/data/r2i_bench/prompts/<category>/<category>_<subcategory>.csv
```

`WORKSPACE` defaults to `$HOME`. The converter reads the categories listed in [`data_process/r2i_bench.py`](https://github.com/verl-project/verl-omni/blob/main/examples/dualgrpo_trainer/data_process/r2i_bench.py): commonsense, compositional, concept mixing, logical, numerical, mathematical, and causal. A missing CSV is skipped.

Convert to parquet from the repository root:

```bash
python3 examples/dualgrpo_trainer/data_process/r2i_bench.py \
  --input_dir $WORKSPACE/data/r2i_bench/prompts/ \
  --output_dir $WORKSPACE/data/r2i_bench/qwen_image/
```

This writes:

- `$WORKSPACE/data/r2i_bench/qwen_image/train.parquet`
- `$WORKSPACE/data/r2i_bench/qwen_image/test.parquet`

Each subcategory is split 80/20 into train and test. The split is deterministic unless you pass `--shuffle`. Each row stores the raw prompt as the user message, prepends the DualGRPO prompt-optimizer system prompt (reason, then emit `Revised Prompt:`), and keeps the raw prompt as `reward_model.ground_truth` for scoring.

## Prepare the models

**Policy model (Qwen-Image).** The script uses the Hugging Face Hub ID `Qwen/Qwen-Image` directly — no manual download is required. Hugging Face will cache the weights automatically on first run. To use a local copy instead, edit the `model_name` variable in the script. The text encoder is Qwen2.5-VL. Training here is text-only, so the vision tower is removed before FSDP wrap.

Dual rewards are applied for the AR (LLM) and DiT stages:

- **DiT reward model (UnifiedReward 2.0).** The async joint recipe uses `CodeGoat24/UnifiedReward-2.0-qwen3vl-8b`. Edit `DIT_REWARD_MODEL_NAME` to use Hub IDs or other local paths.

  UnifiedReward scores Alignment, Coherence, and Style on a 1–5 scale. Axes outside that range are treated as a malformed reply. The DiT reward is the mean of the parsed axes, normalized to `[0, 1]`. The scripts set `reward.reward_functions.dit.on_malformed=zero`, so a reply that cannot be parsed contributes score `0` and still returns the same reward fields.

- **AR reward model (PickScore).** The PickScore reward calls `compute_score_pickscore`. The first call downloads:

  - `yuvalkirstain/PickScore_v1`
  - `laion/CLIP-ViT-H-14-laion2B-s32B-b79K`

  On joint DualGRPO its config weight is `0.0`, so PickScore stays out of the DiT combined score. The trainer still reads the raw score stored under `reward/ar`, averages it over the `n` images of each reasoning trace, and uses that mean as the AR reward. `run_qwen_image_ar_grpo.sh` instead sets `reward.reward_functions.ar.weight=1.0`. Keep the reward-function key named `ar`; the trainer looks up `reward/ar` by that name.

## Run training

Launch from the repository root.

**Full weight, async reward** (actor/rollout pool defaults to 4 GPUs, reward pool to 2):

```bash
bash examples/dualgrpo_trainer/qwen_image/run_qwen_image_async_reward.sh
```

Extra Hydra overrides can be appended on the command line. Example: `bash examples/dualgrpo_trainer/qwen_image/run_qwen_image_async_reward.sh trainer.total_training_steps=100`.

### LoRA

To try LoRA on the async full-weight script, append the adapter overrides. For example,

```bash
bash examples/dualgrpo_trainer/qwen_image/run_qwen_image_async_reward.sh \
  actor_rollout_ref.model.lora_rank=8 \
  actor_rollout_ref.model.lora_alpha=16 \
  actor_rollout_ref.model.exclude_modules=".*visual.*" \
  actor_rollout_ref.model.lora.merge=True \
  actor_rollout_ref.model.ar.optim.lr=2e-6
```

`actor_rollout_ref.model.lora.merge` must be `True`: the vLLM-Omni rollout engine cannot update AR LoRA weights, so the actor syncs merged full weights.

**V1 LoRA joint training** (TransferQueue sync trainer):

```bash
bash examples/dualgrpo_trainer/qwen_image/run_qwen_image_lora_v1.sh
```

That launcher uses `python3 -m verl_omni.trainer.main_diffusion_v1` with
`trainer.use_v1=true`, `trainer.v1.trainer_mode=sync`,
`trainer.v1.sampler.drop_incomplete_groups=True`, and
`actor_rollout_ref.rollout.agent.default_agent_loop=composite_single_turn_agent`.

### AR-only training baseline

To isolate how much DualGRPO gains from jointly updating the DiT, run an AR-only baseline that trains only the text-encoder rewriter. Rollout still samples `m` reasoning traces and `n` images per trace so the AR reward can be averaged from image scores, but the DiT stays frozen: no DiT old-log-prob recompute, no DiT policy-gradient update, and the composite training engine does not build a DiT actor.

```bash
bash examples/dualgrpo_trainer/qwen_image/run_qwen_image_ar_grpo.sh
```

That launcher trains full weights. LoRA on the same frozen-DiT baseline uses the same adapter overrides as above:

```bash
bash examples/dualgrpo_trainer/qwen_image/run_qwen_image_ar_grpo.sh \
  actor_rollout_ref.model.lora_rank=8 \
  actor_rollout_ref.model.lora_alpha=16 \
  actor_rollout_ref.model.exclude_modules=".*visual.*" \
  actor_rollout_ref.model.lora.merge=True
```

### LTX-2.3 text-to-audio-video AR-only recipe

This single-node recipe trains Gemma text-encoder LoRA with the synchronous V1 composite trainer.
The frozen DiT generates audio and video from each rewrite. CLAP and ImageBind scores are combined
and averaged over the two diffusion samples for each rewrite. The actor recomputes the AR PPO
anchor while retaining the rollout log probabilities as behavior evidence. The default training
sampling uses temperature 1, no top-k or top-p truncation, and repetition penalty 1. Validation
uses greedy rewriting, one diffusion sample per prompt, and up to eight validation prompts.

Follow the [LTX-2.3 instructions](../flowgrpo_trainer/ltx2/README.md) for the model and prompt
splits. Build a separate set of parquet files with the rewrite instruction. The reward still
uses the original description as its reference.

```bash
python3 examples/flowgrpo_trainer/ltx2/prepare_data.py \
  --input_dir /path/to/t2av-prompts --output_dir /path/to/t2av-rewrite-parquet --rewrite_prompts
```

Provide local CLAP and ImageBind weights. Both scores are required. The reward workers use
actor-pool bundles 0 and 1. The GPU count must divide the AR mini-batch of 16 and be at least two. Set the rollout tensor-parallel size to a divisor
of the GPU count. The model and reward checkpoints must fit in the available device memory.

```bash
MODEL_PATH=/path/to/LTX-2.3-Diffusers DATA_DIR=/path/to/t2av-rewrite-parquet \
CLAP_MODEL_PATH=/path/to/clap IMAGEBIND_MODEL_PATH=/path/to/imagebind_huge.pth \
bash examples/dualgrpo_trainer/ltx2/run_ltx2_3_t2av_ar_lora_v1.sh
```

Set `NUM_GPUS` and `ROLLOUT_TP` for the local topology. Set `OUTPUT_DIR` for checkpoints and
`TOTAL_TRAINING_STEPS` to change the step budget. The training sampler accepts
`AR_TEMPERATURE` (a positive decimal), `AR_TOP_K`, `AR_TOP_P`, `AR_REPETITION_PENALTY`, and
`AR_RESPONSE_LENGTH`.
Append `--cfg job --resolve` to inspect the effective config without starting training.

## Environment variables

| Variable | Default | Description |
| --- | --- | --- |
| `WORKSPACE` | `$HOME` | Root for parquet files and local model directories |
| `NUM_GPUS` | fallback for the actor pool | Fills `NUM_GPUS_ACTOR_ROLLOUT` when that variable is unset |
| `NUM_GPUS_ACTOR_ROLLOUT` | `NUM_GPUS`, else `4` | Actor and rollout GPUs |
| `NUM_GPUS_REWARD` | `2` | Dedicated UnifiedReward GPUs |
| `NUM_NODES` | `1` | Ray nodes |
| `MAX_NUM_SEQS` | `256` | vLLM-Omni `max_num_seqs` |

`data.train_files` and `data.val_files` are `$WORKSPACE/data/r2i_bench/qwen_image/{train,test}.parquet`.

`reward.reward_functions.ar.device` defaults to `cuda:4` on the async script, matching a 4-GPU actor pool followed by the reward pool. If you change the actor pool size, point that device at a GPU in the reward pool. The AR-only baseline shares actor GPUs, sets `reward.accelerator_workers.enabled=True` so PickScore workers reserve a colocated accelerator bundle, and uses worker-local `cuda:0`.

### Shared trainer settings

The async / AR-only scripts run `python3 -m verl_omni.trainer.main_diffusion`,
the legacy v0 trainer (**deprecated**, emits a `DeprecationWarning` at launch).
V1 joint LoRA uses `main_diffusion_v1` as above. Shared Hydra knobs include:

- `algorithm.adv_estimator=flow_grpo` both AR and DiT use a GRPO-style advantage estimator
- `actor_rollout_ref.model.model_type=diffusion_composite_model` two-stage AR + DiT rollout pipeline
- `actor_rollout_ref.model.algorithm=dual_grpo`
- `actor_rollout_ref.model.use_remove_padding=True` AR sp must apply
- `actor_rollout_ref.actor.strategy=fsdp2` with parameter and optimizer offload, `model_dtype=bfloat16`, and `use_dynamic_bsz=False`
- `actor_rollout_ref.actor.optim.lr=3e-5` for the DiT; AR uses `actor_rollout_ref.model.ar.optim.lr` (`5e-6` full weight, `2e-6` LoRA), with `weight_decay=0.0001`. Other AR optimizer fields fall back to the DiT optimizer config unless overridden under `actor_rollout_ref.model.ar.optim.*`
- `actor_rollout_ref.actor.diffusion_loss.loss_mode=dual_grpo` for DualGRPO loss compute
- `actor_rollout_ref.rollout.name=vllm_omni` set rollout engine
- `actor_rollout_ref.rollout.agent.default_agent_loop=composite_single_turn_agent` for two-stage rollout. V0 also sets `agent_loop_manager_class=...CompositeAgentLoopManager`. V1 keeps the default `DiffusionAgentLoopManagerTQ`, which constructs `CompositeAgentLoopWorkerTQ` from that default loop.
- `actor_rollout_ref.rollout.m=4` and `actor_rollout_ref.rollout.n=4` are number of AR traces and DiT samples per trace
- `actor_rollout_ref.rollout.pipeline.height=512` and `width=512`, `true_cfg_scale=1.0`
- `actor_rollout_ref.rollout.algo.sde_type=sde`, `noise_level=1.2`, `sde_window_size=2`, `sde_window_range=[0,5]`
- `reward.reward_manager.name=MultiVisualRewardManager` compute AR and DiT rewards
- `algorithm.trainer_type=composite_policy_gradient` selects the composite trainer
- `actor_rollout_ref.model.train_ar=True` train the AR text encoder

Training samples per step are `train_batch_size × rollout.m × rollout.n` images and `train_batch_size × rollout.m` reasoning traces. The shipped scripts use `train_batch_size=8` (128 images, 32 traces).

The composite actor supports only two weight modes. AR and DiT must both train full weights, or both train LoRA. See [LoRA](#lora) for the override knobs.

### Dual reward config

Similar to the paper's VLM-as-a-judge setup, PickScore measures semantic consistency for the AR stage. UnifiedReward scores Alignment, Coherence, and Style for the DiT stage. `MultiVisualRewardManager` computes both. The async joint recipe keeps `reward.reward_model.enable=True` and `enable_resource_pool=True` so the rollout agent loop can stream finished images to reward workers while later samples are still generating. See [Async Reward](../../docs/algo/async_reward.md).

```bash
REWARD_ENGINE=vllm
DIT_REWARD_MODEL_NAME=CodeGoat24/UnifiedReward-2.0-qwen3vl-8b

reward.reward_model.enable=True
reward.reward_model.enable_resource_pool=True
reward.reward_model.n_gpus_per_node=$NUM_GPUS_REWARD
reward.reward_model.nnodes=1
reward.reward_model.model_path=$DIT_REWARD_MODEL_NAME
reward.reward_model.rollout.name=$REWARD_ENGINE
reward.reward_model.rollout.tensor_model_parallel_size=$REWARD_TP
reward.reward_model.rollout.gpu_memory_utilization=0.6
reward.reward_model.rollout.max_model_len=8192
reward.reward_manager.name=MultiVisualRewardManager

# Bind AR and DiT scorers
"+reward.reward_functions.ar.path=pkg://verl_omni.utils.reward_score.pickscore_reward"
'+reward.reward_functions.ar.name=compute_score_pickscore'
'+reward.reward_functions.ar.weight=0.0' # must stay zero
"+reward.reward_functions.dit.path=pkg://verl_omni.utils.reward_score.vlm_as_a_judge"
'+reward.reward_functions.dit.name=compute_score_unified_reward'
'+reward.reward_functions.dit.weight=1.0' # combined score equals the DiT score
'+reward.reward_functions.dit.on_malformed=zero'
```

## Logging

The scripts log to console, and SwanLab by default:

```bash
trainer.logger='["console", "swanlab"]'
trainer.project_name=dual_grpo
trainer.experiment_name=qwen_image_dualgrpo
```

Validation images are written when `trainer.test_freq` is reached. `trainer.log_val_generations=8`.

See the [Metrics Documentation](../../docs/start/metrics.md) for diffusion training metrics. With `actor_rollout_ref.model.train_ar=True`, encoder metrics are logged alongside the DiT metrics.

## End-to-end smoke test

A minimal DualGRPO smoke lives at
[`tests/special_e2e/run_dual_grpo_qwen_image_async_reward.sh`](https://github.com/verl-project/verl-omni/blob/main/tests/special_e2e/run_dual_grpo_qwen_image_async_reward.sh).
It launches `main_diffusion_v1` in sync mode with `trainer.v1.sampler.drop_incomplete_groups=True`, and exercises dummy parquet → `composite_single_turn_agent` (AR rewrite + DiT images) → `MultiVisualRewardManager` with named `reward.models.ocr` on a dedicated reward pool → AR `reward/ar` aggregation → LoRA update. GPU CI runs it in the `ci-e2e-diffusion` group.

Requires tiny checkpoints at `~/models/tiny-random/Qwen-Image` and `~/models/tiny-random/qwen3-vl`. Defaults to 4 GPUs (3 actor/rollout + 1 reward). From the repository root:

```bash
bash tests/special_e2e/run_dual_grpo_qwen_image_async_reward.sh
```

Override layout or paths with `NUM_GPUS`, `NUM_GPUS_ACTOR`, `NUM_GPUS_REWARD`, `MODEL_PATH`, `REWARD_MODEL_PATH`, `DATA_DIR`, or `TOTAL_TRAIN_STEPS`.

## Variants

### Qwen-Image

| Variant | Script | Default GPUs | Notes |
| --- | --- | --- | --- |
| Full weight + async reward | `examples/dualgrpo_trainer/qwen_image/run_qwen_image_async_reward.sh` | 4 actor/rollout + 2 reward | Dedicated reward pool, reward TP=2 so one reward worker, UnifiedReward 8B, `gpu_memory_utilization=0.6`, PickScore on `cuda:4`, AR lr `5e-6`. |
| V1 LoRA joint | `examples/dualgrpo_trainer/qwen_image/run_qwen_image_lora_v1.sh` | `NUM_GPUS=4`, colocated | Sync V1 trainer, named UnifiedReward 2B engine, `lora.merge=True`, AR lr `2e-6`. |
| AR-only full weight | `examples/dualgrpo_trainer/qwen_image/run_qwen_image_ar_grpo.sh` | `NUM_GPUS=4`, shared | DiT frozen (`freeze_diffusion=True`). Accelerator reward workers + PickScore on worker-local `cuda:0` with weight `1.0`, AR lr `2e-6`. |
| LoRA (experimental) | async or AR-only script + overrides | same as base script | No dedicated v0 launcher. See [LoRA](#lora). `lora.merge=True`, AR lr `2e-6`. |
