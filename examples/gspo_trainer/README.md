# Qwen3-Omni Thinker GSPO Trainer
Last updated: 12/28/2026


This example shows how to post-train the **Qwen3-Omni-30B-A3B Thinker** with
**GSPO** on multimodal reasoning tasks, using FSDP for the actor and `vllm-omni` as
the async rollout backend. Four input recipes are supported: **text → text**
(`gsm8k`), **image → text** (`MMK12`),
**text + image + audio → text** (`AVQA-R1-6K`), and
**video frames + video audio + text → text** (`NExT-QA`).

Both **GPU** and **NPU** training platforms are supported:

- `examples/gspo_trainer/qwen3_omni/run_qwen3_omni_thinker_gspo_lora_v1.sh`
  — **GPU**, **LoRA (r=32)** on a single node with **4 × H800 80GB**.
- [`run_qwen3_omni_thinker_gspo_lora_avqa_v1.sh`](https://github.com/verl-project/verl-omni/blob/main/examples/gspo_trainer/qwen3_omni/run_qwen3_omni_thinker_gspo_lora_avqa_v1.sh)
  — **GPU**, **LoRA (r=32) V1** for text + image + audio AVQA training.
- [`run_qwen3_omni_thinker_gspo_avqa_v1.sh`](https://github.com/verl-project/verl-omni/blob/main/examples/gspo_trainer/qwen3_omni/run_qwen3_omni_thinker_gspo_avqa_v1.sh)
  — **NPU**, **full-parameter V1** for text + image + audio AVQA training.
- [`run_qwen3_omni_thinker_gspo_npu_nextqa_v1.sh`](https://github.com/verl-project/verl-omni/blob/main/examples/gspo_trainer/qwen3_omni/run_qwen3_omni_thinker_gspo_npu_nextqa_v1.sh)
  — **NPU**, **full-parameter V1** for video and soundtrack NExT-QA training.

For the base environment setup, see the [installation guide](../../docs/start/install.md).

For **Megatron full-parameter separate-async RL**, see the
[AudioMCQ and image+audio AVQA recipes](https://github.com/verl-project/verl-omni/blob/main/examples/gspo_trainer/qwen3_omni/README.md). The AudioMCQ
recipe includes an offline toy-model smoke; the AVQA recipe adds a strict
train/validation media split. Both are experimental and are not reproducible
from the current public pins; the FSDP recipes above remain the supported
default.

## Installation

Follow the [installation guide](../../docs/start/install.md) to set up the base
environment, then add the `[omni]` and `[fa2]` extras — the omni trainer's
actor defaults to flash attention 2:

```bash
uv pip install -e ".[omni,fa2]"
```

> **Tested with** `transformers==5.13.1`, `accelerate==1.14.0`, `peft==0.19.1`.

Verify:

```bash
python -c "import verl, verl_omni, vllm, vllm_omni; print('OK')"
```

The GPU V1 and AVQA NPU launchers use `verl_omni.trainer.main_omni` and set
`VERL_USE_EXTERNAL_MODULES=verl_omni`. Processor/model setup is handled by the
registered Qwen3-Omni V1 adapter, so these launchers do not load model
monkey-patches through `external_lib`.

The launchers colocate the FSDP actor and the `vllm-omni` rollout on the same
devices. `run_qwen3_omni_thinker_gspo_lora_v1.sh` targets a single node with
**4 × H800 80GB**; `run_qwen3_omni_thinker_gspo_avqa_v1.sh` targets a single
**Atlas 800T A3** node with **16 × Ascend 910C 64GB**. It dynamically generates
a thinker-only deploy config for each rollout replica from that replica's
visible devices, avoiding cross-replica device-rank collisions.

## Prepare the model

The GPU V1 scripts default `MODEL_PATH` to `$HOME/models/Qwen/Qwen3-Omni-30B-A3B-Instruct`
(~60 GB). The AVQA NPU script defaults to the HuggingFace Hub ID `Qwen/Qwen3-Omni-30B-A3B-Instruct`.
The NExT-QA script defaults to `/models/Qwen3-Omni-30B-A3B-Instruct` and requires
the original full checkpoint.
To use a different local copy or Hub ID, set `MODEL_PATH`:

```bash
export MODEL_PATH=/path/to/local/Qwen3-Omni-30B-A3B-Instruct
```

## Training with `gsm8k`

### Prepare the dataset

A parquet dataset of GSM8K math problems, defaulting to
`~/data/gsm8k/{train,test}.parquet`. Use verl's
[`gsm8k.py`](https://github.com/verl-project/verl/blob/main/examples/data_preprocess/gsm8k.py) converter:

```bash
python gsm8k.py --local_save_dir ~/data/gsm8k
ls ~/data/gsm8k/   # train.parquet  test.parquet
```

### Run training

Launch from the repository root — pick the flavor that matches your hardware:

```bash
# GPU, LoRA (r=32), 4 × H800 — V1 trainer (recommended)
bash examples/gspo_trainer/qwen3_omni/run_qwen3_omni_thinker_gspo_lora_v1.sh

# NPU, AVQA, Atlas 800T A3 (16 × Ascend 910C 64GB) — V1 trainer
bash examples/gspo_trainer/qwen3_omni/run_qwen3_omni_thinker_gspo_avqa_v1.sh
```

The V1 launchers use pure CLI overrides on `verl_omni.trainer.main_omni`
(no `--config-path/--config-name`, no recipe YAML). Config precedence,
lowest to highest:

```
verl omni_trainer defaults  →  CLI overrides (run script)  →  "$@" extra args
```

Any field can be overridden from the command line without editing the script:

```bash
MODEL_PATH=/local/Qwen3-Omni-30B-A3B-Instruct \
bash examples/gspo_trainer/qwen3_omni/run_qwen3_omni_thinker_gspo_lora_v1.sh \
    trainer.total_epochs=10 \
    actor_rollout_ref.actor.optim.lr=2e-6
```

### What is trained

Only the **Thinker** (`Qwen3OmniMoeThinkerForConditionalGeneration`):

- **GPU (LoRA)** — rank 32, alpha 64, on
  `target_modules="['q_proj','k_proj','v_proj','o_proj']"`
  (the V1 `Qwen3OmniThinkerAdapter.configure_model` handles Thinker-forward
  redirection and `_verl_strip_modules` via `get_strip_modules`,
  so `exclude_modules` only needs to cover the heads/encoders).
- **NPU (full-parameter)** — LoRA is disabled (`lora_rank=0`); all Thinker
  parameters are updated under FSDP.
- `exclude_modules` strips talker / code2wav / code_predictor / visual /
  audio_tower; `freeze_vision_tower=True` keeps the vision encoder cold.
- `configure_model` in the registered adapter
  (`verl_omni/pipelines/qwen3_omni/thinker_training_adapter.py`) redirects
  `module.forward` → `module.thinker.forward` and sets
  `_no_split_modules` after the default base-class stripping.

Reward comes from the `naive` reward manager (math accuracy on parsed answers).

Healthy signals (gsm8k, 4×H800, LoRA r=32):

- `training/rollout_actor_probs_pearson_corr` > 0.995 (actor ↔ rollout agree
  after weight sync) — the primary correctness signal.
- `rollout_corr/log_ppl_diff` ≈ 0.001 (near zero, confirms rollout↔actor
  log-prob consistency).
- `actor/loss` ≈ 1e-5, `actor/grad_norm` ∈ [1e-3, 1e-2], no OOM
  (`actor/perf/max_memory_allocated_gb` < 45).
- `val-core/openai/gsm8k/acc/mean@1` rising with steps.

## GSPO loss aggregation and group sampling

`actor_rollout_ref.actor.loss_agg_mode` interacts strongly with
`actor_rollout_ref.rollout.n` — the actor-config default
`loss_agg_mode=token-mean`, when combined with `rollout.n>1` and not
overridden, crashed the measured MiniCPM-o 4.5 talker run: response
lengths there follow a heavy-tailed speech-codec distribution, and the
length-weighted `agg_loss` lets the longest suppressed samples dominate
the gradient.

- **`rollout.n=1`** — each `uid` group holds a single sample, so GRPO
  advantages degenerate to the raw score (uncentered; the sign follows the
  reward — a positive-outcome reward gives every sample a positive
  advantage, a zero or negative one does not). Every positively-scored
  sequence is reinforced and per-token entropy climbs; on the measured arm
  the run still learns — validation reward 0.29 → 0.52, response length
  116 → 68.
- **`rollout.n>1` + `token-mean`** — advantages are correctly group-centered,
  but the loss is weighted by token count regardless of advantage sign. On
  the measured arm the longest *suppressed* samples dominated the gradient
  and training drifted away from the reward optimum — the length weighting
  amplifies whatever the longest samples carry, and there their negative
  advantages outweighed the shorter winners.
- **`rollout.n>1` + `seq-mean-token-mean`** — each sequence's loss is
  normalized by its own length (the aggregation the
  [GSPO paper](https://arxiv.org/abs/2507.18071) recommends, and which
  `compute_policy_loss_gspo` documents as differing from the default). The
  heavy tail stops dominating.

Measured on a MiniCPM-o 4.5 talker length-control run (8×H100, LoRA + GSPO
with KL-to-reference, 32 steps per arm):

| Config | Response length | Validation reward | Entropy |
|---|---|---|---|
| `n=1` | 116 → 68 (learns) | 0.29 → 0.52 | 4.1 → 6.7 climbing |
| `n=4`, `token-mean` | 124 → **282 (drifts)** | 0.29 → **0.03 (crashes)** | 4.2 → 2.8 collapsing |
| `n=4`, `seq-mean-token-mean` | 115 → 129 (stable) | **0.20 → 0.43 (rises)** | 3.9 → 4.9 flat |

These measurements establish the contrast over 32 steps on one workload;
neither aggregation mode can rescue a degenerate group of more than one
sample (samples sharing one reward have zero centered advantages either
way — a singleton with a positive reward keeps its raw-score advantage).

**Guidance:** when raising `rollout.n` on a heavy-tailed workload, set
`actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-mean` in the same
change. The two settings travel together.

## Training with `math_dapo`

Pure-text math data with the built-in `math_dapo` reward, `+1` correct / `-1`
wrong. No reward model and no critic. Select it with
`reward.reward_manager.name=dapo` — the name refers to the dataset reward, not to
the policy loss; the launcher below trains with **GSPO**.

The scorer is not `\boxed{}`-only. It reads the last 300 characters of the
response and tries, in order:

1. the last `Answer: <value>` line (case-insensitive); the value is normalized
   (LaTeX wrappers, spacing, thousand separators) and compared with the
   normalized ground truth;
2. only if no `Answer:` line is present, the last `\boxed{...}` within the last
   100 characters, compared with the ground truth as an exact string.

A response with neither form scores `-1`, so the prompt must elicit one of them.
The DAPO math prompts do: the training rows end with "The last line of your
response should be of the form Answer: $Answer", and the AIME validation rows
end with "output the final answer within \boxed{}".

### Prepare the dataset

Each parquet row needs `data_source="math_dapo"`, `reward_model.ground_truth`,
and a chat-style `prompt` column. Point the launcher at the converted files:

```bash
TRAIN_FILE=~/data/dapo_math/train.parquet \
VAL_FILE=~/data/dapo_math/val.parquet \
bash examples/gspo_trainer/qwen3_omni/run_qwen3_omni_thinker_gspo_lora_math_dapo_separate_async_npu_v1.sh
```

### Run training on Ascend NPU (separate-async)

16 NPUs split into a 12-die rollout pool and a 4-die FSDP2 trainer. Rollout uses
TP=2 (6 replicas) and generates one batch ahead of training;
`parameter_sync_step=4` syncs weights every four trainer steps.

```bash
TOTAL_TRAINING_STEPS=100 \
bash examples/gspo_trainer/qwen3_omni/run_qwen3_omni_thinker_gspo_lora_math_dapo_separate_async_npu_v1.sh
```

`TOTAL_TRAINING_STEPS` is read from the environment before Python starts, so the
assignment has to precede `bash`; anything after the script path is forwarded to
the trainer as a Hydra override. The launcher already defaults to 100, so the
assignment is optional.

The launcher enforces the V1 constraint
`train_batch_size == parameter_sync_step * ppo_mini_batch_size` (`64 == 4 * 16`)
and exposes `TRAINER_DIES`, `ROLLOUT_DIES`, `ROLLOUT_TP`, and `PARAM_SYNC_STEP`
for other topologies. Source the CANN `set_env.sh` on every Ray node before
launching; the script itself does not touch the CANN environment.

### Measured step time

Same model, data, batch shape (64 prompts × 16 responses), LoRA r=32,
`max_response_length=16384`, 100 steps on 16 Ascend 910C NPUs (CANN 9.1,
vllm-omni 0.28.0rc1). Step 1 is excluded from the averages (warm-up).

| topology | step (s) | gen (s) | old_log_prob (s) | update_actor (s) | update_weights (s) |
| --- | --- | --- | --- | --- | --- |
| async 12 rollout / 4 train | 2160 | 432 (residual wait) | 451 | 1243 | 30 |
| sync 16 shared | 2508 | 2002 (full generation) | 126 | 360 | 18 |

`timing_s/gen` is the training-side wait for the next batch in async mode (the
rollout pool keeps generating during the step), and the full generation time in
sync mode, where generation runs inline on the same 16 dies.

In the async layout the trainer pool is the bottleneck: `old_log_prob +
update_actor` is ~78% of the step, and the rollout pool stays busy enough that
the training-side wait (`timing_s/gen`) is ~430 s. In sync mode generation takes
~2000 s and the update ~500 s. Reported async `timing_s/gen` is the residual
wait, not full generation time.

Validation uses 30 AIME-2024 prompts with greedy decoding (`n=1`,
`do_sample=false`, `temperature=0`): one problem is 3.3 accuracy points and the
binomial standard error near p≈0.3 is ~8 points. Across ten evaluations both
layouts scored 5-14 of 30 (async mean 9.0, sync mean 8.4); the difference is well
inside that noise, while training reward rose from ~0.45 to ~0.68 on both.

Set `trainer.save_freq` to a positive value: `0` disables checkpointing entirely
in this trainer, including the final step.

## Training with `MMK12`

For visual math reasoning we ship an end-to-end pipeline on top of the
[MMK12](https://huggingface.co/datasets/FanqingM/MMK12) dataset (image
input + text output, K12 math). It reuses the same GSPO recipe as the
text-only path — only the data preprocessing and the reward scorer differ.
Use the dedicated V1 GPU/LoRA script:

### Prepare the dataset

Download the raw MMK12 parquet shards (from ModelScope or HuggingFace) into a
local directory — the loader expects filenames like `train-*.parquet` and
`test-*.parquet` — and convert them into the verl RL parquet layout with:

```bash
python examples/gspo_trainer/data_process/mmk12.py \
    --local_dataset_path /path/to/mmk12/ \
    --local_save_dir ~/data/mmk12
```

The converter emits one verl RL row per problem, with
`data_source="math_dapo"`, a system prompt that constrains the model to emit
`<answer>…\boxed{…}…</answer>`, and the image bytes carried inline in the
`images` column so the parquet stays self-contained. Input / kept / dropped
counts and answer-type tallies are printed at the end. See the module docstring
in [`examples/gspo_trainer/data_process/mmk12.py`](https://github.com/verl-project/verl-omni/blob/main/examples/gspo_trainer/data_process/mmk12.py) for the exact output schema.

### Run training

The MMK12 reward scorer grades responses with
[`math_verify`](https://github.com/huggingface/math_verify).

Then launch the MMK12 V1 training script:

```bash
TRAIN_FILE=$HOME/data/mmk12/train.parquet \
VAL_FILE=$HOME/data/mmk12/test.parquet \
bash examples/gspo_trainer/qwen3_omni/run_qwen3_omni_thinker_gspo_lora_mmk12_v1.sh
```

For Ascend NPU training, use the NPU variant:

~~~bash
TRAIN_FILE=$HOME/data/mmk12/train.parquet \
VAL_FILE=$HOME/data/mmk12/test.parquet \
bash examples/gspo_trainer/qwen3_omni/run_qwen3_omni_thinker_gspo_lora_mmk12_v1_npu.sh
~~~

Override the model, dataset, or MMK12 reward scorer path without editing the script:

~~~bash
MODEL_PATH=/path/to/Qwen3-Omni-30B-A3B-Instruct \
TRAIN_FILE=/path/to/train.parquet \
VAL_FILE=/path/to/test.parquet \
REWARD_FUNCTION_PATH=/path/to/custom_reward.py \
bash examples/gspo_trainer/qwen3_omni/run_qwen3_omni_thinker_gspo_lora_mmk12_v1_npu.sh
~~~

Compared with the GPU script, the NPU variant includes two important Ascend
settings:

- `++actor_rollout_ref.rollout.engine_kwargs.vllm_omni.additional_config.weight_nz_mode=0`
  disables the NZ format in vLLM Ascend.
- `actor_rollout_ref.rollout.cudagraph_capture_sizes` limits the graph shapes
  captured by the rollout engine. Capturing too many shapes can cause runtime
  errors, so keep this list sparse. The current script uses capture sizes
  `[1,2,4,16,64,128,512,1024,2048,3072,4096]`.
The script registers the custom reward scorer internally (no yaml edits
required). Override LR or other fields via "$@" extras:

```bash
TRAIN_FILE=$HOME/data/mmk12/train.parquet \
VAL_FILE=$HOME/data/mmk12/test.parquet \
bash examples/gspo_trainer/qwen3_omni/run_qwen3_omni_thinker_gspo_lora_mmk12_v1.sh \
    actor_rollout_ref.actor.optim.lr=3e-6
```

The scorer combines `math_verify` accuracy with a progressive format reward on
the `<answer>…\boxed{}…</answer>` template; see
[`verl_omni/utils/reward_score/mmk12_reward.py`](https://github.com/verl-project/verl-omni/blob/main/verl_omni/utils/reward_score/mmk12_reward.py)
for the full formula.

### MMK12 On-Policy Distillation (OPD)

OPD distills a teacher's distribution into the student during GSPO training.
The student is the noised Qwen3-Omni-30B-A3B-Instruct (25% weight noise) and
the teacher is the original (un-noised) model, served by `vllm_omni` in AR mode.

Validated on 2 × Ascend 910C machines — student rollout/actor on 16 GPUs of
node 1, teacher model on 16 GPUs of node 2:

```bash
# 1. On the master node (node 1): ray start --head
# 2. On the slave node (node 2): ray start --address='<head_ip>:<port>'
# 3. Run on the master node:
bash examples/gspo_trainer/qwen3_omni/run_qwen3_omni_thinker_gspo_lora_mmk12_v1_opd_npu.sh
```

The script sets `distillation.enabled=true` with a `vllm_omni` teacher
(`loss_mode=kl`, `use_policy_gradient=true`). Teacher and student must share
the same tokenizer (same model family).

### MMK12 Full-Vocabulary On-Policy Distillation (nitrobrew)

A variant of the OPD recipe replaces the sampled / top-k teacher signal with an
**exact KL over the full vocabulary**. The teacher serves its Thinker last-layer
hidden states instead of log-probs, and the actor reconstructs the teacher
logits as `h @ W.T` from the teacher's `lm_head` in vocabulary chunks of 1024
with a single online-softmax pass — peak extra memory is `O(N × 1024)` instead of
`O(N × 151936)`. The loss is supervised (`use_policy_gradient=false`), so the
whole-vocabulary signal is backpropagated directly instead of being folded into
the policy-gradient reward.

Same student (25% weight noise), same teacher (the un-noised model) and the same
2 × Ascend 910C topology as the OPD recipe above:

```bash
# 1. On the master node (node 1): ray start --head
# 2. On the slave node (node 2): ray start --address='<head_ip>:<port>'
# 3. Run on the master node:
bash examples/gspo_trainer/qwen3_omni/run_qwen3_omni_thinker_gspo_lora_mmk12_v1_nitrobrew_opd_npu.sh
```

`STUDENT_MODEL`, `TEACHER_MODEL`, `TRAIN_FILE`, `VAL_FILE` and
`REWARD_FUNCTION_PATH` are overridable the same way as in the other MMK12
scripts. Beyond the teacher block shared with the OPD recipe, the script sets:

- `distillation.distillation_loss.loss_mode=nitrobrew` with
  `use_policy_gradient=false`. `nitrobrew_reverse_kl` selects `KL(p_S ‖ p_T)`
  instead of the default forward `KL(p_T ‖ p_S)`.
- `+actor_rollout_ref.rollout.agent.agent_loop_manager_class=verl_omni.experimental.nitrobrew_opd_agent_loop.NitrobrewOPDAgentLoopManagerTQ`
  — the agent loop that asks the teacher for hidden states and lifts them onto
  the batch as a first-class tensor field.
- `+...rollout.engine_kwargs.vllm_omni.block_size=128`, and the teacher's
  `enable_chunked_prefill=false` and `enable_prefix_caching=false`: hidden
  states are only emitted for the tokens scheduled in the step that finishes
  prefill, and the engine raises on a chunked prefill or a prefix-cache hit.

See [`docs/algo/omni_opd.md`](../../docs/algo/omni_opd.md#full-vocabulary-opd-nitrobrew)
for the mechanism and the additional config keys.

## Training with `AVQA-R1-6K`

The AVQA recipe trains the Qwen3-Omni Thinker to answer a four-way question
from question text, one image, and one WAV clip. The output is text ending in a
single option tag such as `<answer>B</answer>`.

### Prepare the dataset

```bash
python examples/gspo_trainer/data_process/avqa.py \
    --input_dir /path/to/AVQA_R1 \
    --output_dir ~/data/avqa_r1_6k
```

This writes `train.parquet` and `validation.parquet`. The parquet stores
absolute image/audio paths, so the AVQA media directory must be mounted at the
same path on every Ray worker. The converter validates modalities, options,
labels, and media existence and prints kept/dropped counts for each split.

Image and audio paths are decoded by Qwen's `qwen_omni_utils.process_mm_info`
through
[`QwenOmniRLHFDataset`](../../verl_omni/utils/dataset/omni_rl_datasets.py). Install
the official media loader without changing the NPU engine stack with
`uv pip install -e ".[audio]"`. `ffmpeg` is only required when the dataset carries
compressed audio (mp3/m4a/aac/ogg) or http(s) audio URLs — those go through
`audioread`/ffmpeg. Plain local WAV files decode via `librosa`/`soundfile`
(libsndfile) and need no ffmpeg.

### Run GPU training

Launch the GPU LoRA script (4 × H800 80GB, LoRA r=32, same GSPO recipe as the
other GPU recipes). The audio-specific settings it adds on top of the base
recipe are:

1. `data.custom_cls` = `QwenOmniRLHFDataset` — the audio-aware dataset class
   that parses `<audio>` placeholders and loads the WAV files (the default
   dataset handles images only).
2. `+data.mm_processor_kwargs.sampling_rate=16000` — the Qwen3-Omni feature
   extractor rate, used when filtering overlong multimodal prompts.
3. Rollout memory-margin knobs for colocated audio workloads —
   `gpu_memory_utilization=0.7` (the base GPU recipe uses `0.8`),
   `rollout.prompt_length=4160`, `engine_kwargs.vllm_omni.max_num_seqs=256`,
   and `cudagraph_capture_sizes=[1,2,4,8,16,32,64,128,256]` — see *Sizing
   rollout memory in colocated sleep mode* in the [integrating
   guide](../../docs/contributing/integrating_an_omni_model.md).

```bash
bash examples/gspo_trainer/qwen3_omni/run_qwen3_omni_thinker_gspo_lora_avqa_v1.sh
```

The reward extracts the first `<answer>...</answer>` payload from the response
and returns a binary exact-match score against the tagged dataset label.

### Run NPU training

Use the dedicated V1 AVQA NPU launcher. It uses FSDP2 with CPU offload and a
16-NPU topology, rollout TP=2 with eight rollout workers by default
(`ROLLOUT_TP=4`, four workers, is the validated override), without changing the
existing generic NPU script.

```bash
TRAIN_FILE=$HOME/data/avqa_r1_6k/train.parquet \
VAL_FILE=$HOME/data/avqa_r1_6k/validation.parquet \
MODEL_PATH=/path/to/Qwen3-Omni-30B-A3B-Instruct \
bash examples/gspo_trainer/qwen3_omni/run_qwen3_omni_thinker_gspo_avqa_v1.sh
```

The launcher uses a 4096-token multimodal prompt budget, a 12288-token response
budget, and 128 prompts with 16 responses each per rollout. It trains for 10
epochs, caps dynamic actor and log-prob batches at 20480 tokens per NPU, and
computes entropy in 2048-token chunks to reduce peak NPU memory. It registers
the audio-aware dataset class by importable package path so multiprocessing
preserves its `RLHFDataset` base class, sets rollout NPU memory utilization to
`0.6`, uses deterministic validation, and wires
[`choice_reward.py`](../../verl_omni/utils/reward_score/choice_reward.py).

## Training with `NExT-QA`

This recipe uses the official NExT-QA train and validation annotations with
verl-omni's GSPO loss, Qwen3-Omni V1 trainer, `vllm-omni` rollout, and Ascend
NPU FSDP2 actor. Each sample contains one video and a five-way question. Both
sampled frames and the video's audio track are passed to Qwen3-Omni; the
expected completion ends in a single tag such as `<answer>C</answer>`.

### Prepare the dataset

Clone the official annotation repository. The upstream files live under
`dataset/nextqa/`, so copy the three files used by this recipe to the documented
`repo/` annotation root:

```bash
mkdir -p /datasets/NextQA
cd /datasets/NextQA
git clone https://github.com/doc-doc/NExT-QA.git repo
cp repo/dataset/nextqa/{train.csv,val.csv,map_vid_vidorID.json} repo/
```

Download [`NExTVideo.zip`](https://drive.google.com/file/d/1jTcRCrVHS66ckOUfWRb-rXdzJ52XAWQH/view?usp=share_link)
from the official NExT-QA repository link and place it directly in
`/datasets/NextQA`. Extract it from that directory:

```bash
cd /datasets/NextQA
unzip NExTVideo.zip
```

`NExTVideo.zip` already contains a top-level `NExTVideo/` directory. Do not use
`unzip NExTVideo.zip -d NExTVideo`; that produces the invalid directory
`NExTVideo/NExTVideo/`, which the converter deliberately rejects.

The resulting input must have this layout:

```text
NextQA/
├── repo/
│   ├── train.csv
│   ├── val.csv
│   └── map_vid_vidorID.json
├── NExTVideo.zip
└── NExTVideo/
    ├── 0001/
    ├── ...
    └── 0083/
        └── 5572343997.mp4
```

Run the converter from the verl-omni repository root:

```bash
python examples/gspo_trainer/data_process/nextqa.py \
    --input_dir /datasets/NextQA \
    --output_dir /datasets/NextQA
```

This writes `/datasets/NextQA/train.parquet` from official `train.csv`
and `/datasets/NextQA/validation.parquet` from official `val.csv`; it
does not randomly re-split records. The converter uses `map_vid_vidorID.json`
to resolve each CSV video ID, validates fields and media paths, and uses the
real `ffprobe` and `ffmpeg` binaries to retain only videos whose first audio
stream can decode at least one frame. Each probe has a 30-second timeout.
Install FFmpeg and ensure both binaries are available in `PATH` before
conversion. The printed JSON reports
input, kept, dropped-by-reason, answer, output, and unique-video audio statistics
for each split. `dropped` counts QA records; `audio` counts unique videos, so
multiple questions for one rejected video increase the former but not the
latter. Absolute media paths are stored in parquet and must be mounted
identically on every Ray worker.

The output files can also be referenced directly in a trainer data config:

```yaml
data:
  train_files: /datasets/NextQA/train.parquet
  val_files: /datasets/NextQA/validation.parquet
```

Video sampling uses 1 FPS, 32--128 visual tokens per frame (`25088--100352` pixels), and at most 32 frames. These values are embedded in each parquet video item for `qwen_omni_utils.process_mm_info`; override them at conversion time with `--fps`, `--min_pixels`, `--max_pixels`, or `--max_frames`.

Install the Qwen Omni media loader with:

```bash
uv pip install -e ".[audio]"
```

Install the system FFmpeg package on the conversion host and every Ray worker;
both `ffmpeg` and `ffprobe` must be available in `PATH`. For Ubuntu/Debian:

```bash
sudo apt-get update
sudo apt-get install -y ffmpeg
ffmpeg -version
ffprobe -version
```

Installing a Python FFmpeg wrapper alone does not provide these required
system commands. The converter invokes both commands, and training invokes
`ffmpeg` directly to decode each video's soundtrack.

TorchCodec is an optional video-frame decoder, independent of soundtrack
decoding. The launcher does not set `FORCE_QWENVL_VIDEO_READER`; the selected
backend depends on the installed Qwen utilities, available decoder packages,
and any inherited environment setting. Current Qwen video utilities prefer
TorchCodec when installed, then Decord, then torchvision. Check the startup
`qwen-vl-utils using ... to read video` message and any fallback warnings to
confirm the backend used by the training environment.

To use TorchCodec on Ascend, install a CPU build compatible with the existing
PyTorch version and platform, following the
[TorchCodec installation and compatibility guide](https://github.com/meta-pytorch/torchcodec#installing-torchcodec).
Keep the NPU PyTorch stack intact. Verify the decoder imports on every worker,
then select it before launching training:

```bash
python -c "from torchcodec.decoders import VideoDecoder; print('TorchCodec import OK')"
export FORCE_QWENVL_VIDEO_READER=torchcodec
export TORCHCODEC_NUM_THREADS=8
```

An import check does not validate decoding; confirm the selected backend can
read the actual dataset videos. TorchCodec does not replace the `ffmpeg` and
`ffprobe` command-line requirements above.

### Video and audio inputs

The launcher selects
[`NextQARLHFDataset`](../../verl_omni/utils/dataset/nextqa_rl_dataset.py).
For each parquet video item, it inserts a separate audio item and decodes the
soundtrack with FFmpeg to mono audio at 16 kHz. The actor and rollout receive
sampled video frames and the decoded waveform through the shared multimodal
payload. Video metadata preserves the sampled frame timing.

`data.mm_processor_kwargs.use_audio_in_video=false` selects separate video
and audio inputs; it does not disable soundtrack loading. Keep this setting
and `sampling_rate=16000` for this dataset class. Clips must contain a
decodable soundtrack. The launcher sets `OMP_NUM_THREADS=8` by default and
uses 128 prompt-filter workers; it does not select a video reader explicitly.

### Reward

The recipe uses the shared
[`choice_reward.py`](../../verl_omni/utils/reward_score/choice_reward.py)
multiple-choice scorer through the `naive` reward manager. It extracts the
first `<answer>...</answer>` payload, strips surrounding whitespace, and
returns `score` and `accuracy` of `1.0` for an exact match with the tagged
label, otherwise `0.0`. Every converted label is one of A--E. The prompt asks
for reasoning inside `<think>...</think>` and a final answer such as
`<answer>C</answer>`.

### Run NPU training

Follow the [NPU installation guide](../../docs/start/install_npu.md), source
CANN/ATB, and ensure FFmpeg and the media dependencies are available on every
Ray worker.

Launch with the original full model checkpoint:

```bash
MODEL_PATH=/models/Qwen3-Omni-30B-A3B-Instruct \
TRAIN_FILE=/datasets/NextQA/train.parquet \
VAL_FILE=/datasets/NextQA/validation.parquet \
OUTPUT_DIR=/checkpoints/qwen3_omni_nextqa \
bash examples/gspo_trainer/qwen3_omni/run_qwen3_omni_thinker_gspo_npu_nextqa_v1.sh
```

All Thinker parameters are trainable, including the vision tower; LoRA is
disabled. The actor uses BF16 FSDP2, gradient checkpointing, parameter and
optimizer offload, and a micro-batch size of 1 per NPU. The launcher sets
`actor_rollout_ref.actor.fsdp_config.use_no_sync_for_gradient_accumulation=false`
to reduce and shard gradients after each backward, lowering peak NPU HBM usage
at the cost of additional gradient communication. Gradient accumulation and
the optimizer-step boundary are preserved. This uses the upstream verl option;
no local gradient-synchronization override is needed.

The pinned verl defaults this option to `false` in its FSDP YAML, while its
`FSDPEngineConfig` dataclass defaults to `true`. The launcher sets it explicitly
so this recipe does not depend on how the configuration was constructed.
For a deferred-synchronization comparison, explicitly override it to `true`;
omitting the argument does not necessarily enable deferred synchronization.

| Setting | Default |
| --- | --- |
| Nodes and NPUs per node | 1 × 16 |
| Rollout tensor parallelism | 4 |
| Questions per batch × responses per question | 32 × 8 |
| Prompt / response token limits | 8192 / 1024 |
| Rollout memory fraction / maximum concurrent sequences | 0.65 / 4 |
| Graph capture sizes | `[1,2,4]` |
| Learning rate / warmup | `1e-6` / 5%, then constant |
| Training limit | 500 steps, with 10 epochs configured |
| Validation | Before training and every 10 steps |
| Validation sampling | 1 response, temperature 1.0, top-p 0.7 |
| Checkpoints | Every 20 steps; keep the latest 1; automatic resume |

Training uses the full converted train and validation splits, shuffles the
training data, and uses GSPO loss with GRPO advantages. Actor and reward KL
penalties are disabled. Training samples use temperature 1.0 and top-p 1.0.

Set `N_GPUS_PER_NODE`, `NNODES`, `ROLLOUT_TP`, `TRAIN_BATCH_SIZE`, `ROLLOUT_N`,
`TOTAL_TRAINING_STEPS`, `LEARNING_RATE`, `ROLLOUT_MEMORY_FRACTION`,
`ROLLOUT_MAX_NUM_SEQS`, `EXPERIMENT_NAME`, or `OUTPUT_DIR` to customize the run.
The default batch size is twice the total NPU count. It must be divisible by
the total NPU count, and `ROLLOUT_N` must be at least 2. Per-node NPU count must
be divisible by rollout TP. Graph capture sizes follow rollout concurrency
(1 through 8). Trailing Hydra overrides take precedence:

```bash
TOTAL_TRAINING_STEPS=200 \
bash examples/gspo_trainer/qwen3_omni/run_qwen3_omni_thinker_gspo_npu_nextqa_v1.sh \
    trainer.save_freq=20
```

For two nodes with 8 NPUs each, create the Ray cluster on both machines, then
run on the head node with `N_GPUS_PER_NODE=8 NNODES=2`. Model and media paths
must be accessible at the same locations on every node.

The default experiment name is `qwen3_omni_nextqa_fullparam`, with output under
`outputs/${EXPERIMENT_NAME}` in the repository. Checkpoints and validation
outputs go to `${OUTPUT_DIR}/checkpoints` and `${OUTPUT_DIR}/validation`.
Logging uses console and TensorBoard; the launcher also writes
`run_qwen3omni_npu_nextqa_full_ms_16.log` in the repository root.

## Training with MiniCPM-o 4.5 (AVQA)

Same AVQA-R1-6K data, same reward, and the same recipe as Qwen3-Omni above,
with four model-specific changes: the checkpoint path,
`trust_remote_code=True`, `pipeline_name="minicpmo_4_5"`, and
[`MiniCPMORLHFDataset`](../../verl_omni/utils/dataset/omni_rl_datasets.py),
which reads the image and audio blocks without a Qwen dependency.

```bash
bash examples/gspo_trainer/minicpm/run_minicpmo_4_5_thinker_gspo_lora_avqa_v1.sh
```

The recipe trains the thinker (`llm` = dense Qwen3-8B). The vision and audio
towers (`vpm`/`apm`) stay frozen and unsharded under FSDP2, and the rollout
serves a one-stage thinker-only pipeline (text output) with
`model_arch=MiniCPMO45OmniLLMForConditionalGeneration` for logprob support.
Keep `flash_attention_2`: sdpa breaks train/rollout consistency. See the
[integrating guide](../../docs/contributing/integrating_an_omni_model.md) for
the rollout memory-sizing knobs the script sets.

### Video QA

Prepare the data first — the launcher's default `TRAIN_FILE` / `VAL_FILE`
point at these outputs:

```bash
# synthetic digit clips (deterministic, for end-to-end smoke of the video path)
python examples/gspo_trainer/data_process/minicpm_video.py \
    --synthetic --output-dir ~/data/minicpm_video_qa
```

Then launch:

```bash
bash examples/gspo_trainer/minicpm/run_minicpmo_4_5_thinker_gspo_lora_video_v1.sh
```

The same thinker GSPO recipe with video-only prompts.
[`MiniCPMORLHFDataset`](../../verl_omni/utils/dataset/omni_rl_datasets.py)
decodes each `videos` block on the training nodes (PyAV) and samples
one frame per second up to the block's `max_frames` (default 32; the engine
caps any video at 64). Every sampled frame renders as one 448×448 single-slice
image span on both sides — the rollout expands vLLM-Omni's own video
placeholder and the actor recompute routes the frames through the remote
processor's images channel under the same `max_slice_nums=1,
use_image_id=False` budget, so the two token streams stay identical. Budget
`max_prompt_length` for roughly 64 tokens per sampled frame plus the image start/end
markers (one 448×448 single-slice span per frame through the resampler). A
request cannot mix real images with video frames yet — both expand to image
spans, and the engine-slot collapse cannot tell them apart; the loader raises
instead of guessing.

`minicpm_video.py` also converts real annotation JSONs
(`{"video", "question", "options", "answer"}` records) the same way
[`avqa_video.py`](https://github.com/verl-project/verl-omni/blob/main/examples/gspo_trainer/data_process/avqa_video.py) builds Qwen3 rows.

### Run disaggregated (separate-async)

```bash
bash examples/gspo_trainer/minicpm/run_minicpmo_4_5_thinker_gspo_lora_avqa_separate_async_v1.sh
```

The same recipe on the `omni_separate_async` trainer: the FSDP trainer and the
vLLM-Omni rollout run on **separate GPU pools** (single node, 4 × 80GB = 2
train + 2 rollout), generation runs one batch ahead of training through the
replay buffer, and weights sync to the standalone replicas every
`parameter_sync_step=8` inner steps (128 = 8 × 16, unchanged from both parent
recipes). Data, reward, LoRA targets, and the GSPO block are identical to the
colocated script; only the disaggregation lines differ:

| knob | colocated | separate-async | why |
| --- | --- | --- | --- |
| `trainer.v1.trainer_mode` | `omni_sync` | `omni_separate_async` | trainer selection |
| GPU split | 4 colocated | 2 train + 2 rollout (`rollout.nnodes=1`, `n_gpus_per_node=2`) | disaggregation |
| Rollout topology | TP=2, colocated | `tensor_model_parallel_size=1` → two standalone replicas | independent rollout capacity |
| `model.lora.merge` | `True` (merged full-weight IPC sync) | `True` — merged full weights via the NCCL engine | accuracy parity with the colocated reference (see the sync note below) |
| `rollout.checkpoint_engine.backend` | — (naive colocated sync) | `nccl` | required non-naive backend |
| `actor.fsdp_config.param_offload` / `optimizer_offload` | `true` — vacate shared GPUs for the rollout | `false` — dropped, not inherited | trainer GPUs are dedicated |
| `rollout.gpu_memory_utilization` | 0.7 | 0.7 | the hybrid-replica wake on the trainer GPUs must fit next to the resident actor |
| `trainer.v1.sampler.max_off_policy_threshold` | — (default 8) | pinned `8` | explicit staleness budget: drops groups spanning more than 8 outer weight versions (one-batch-ahead traffic spans 2) |

LoRA sync note: this recipe ships `lora.merge=True` — merged full weights over
the NCCL engine, the same semantics as the colocated recipe — so the first
separate-async run stays directly comparable with the colocated reference. The
performance flip, `lora.merge=False` (adapter deltas via `add_lora`, ~100 MB vs
~19 GB per sync), is config-only: the actor's `llm.*` adapter keys align with
the rollout class's `llm.`-prefixed backbone (pinned by
`tests/pipelines/test_minicpm_lora_sync_names_on_cpu.py`; see
[separate-async omni](../../docs/algo/separate_async_omni.md)).

If the two-replica shape misbehaves (generation stalls around weight syncs),
fall back to one TP=2 replica — the validated Qwen3-Omni topology — by
overriding `actor_rollout_ref.rollout.tensor_model_parallel_size=2`.

Reward placement rule under this trainer mode: any future GPU reward model
(judge models, RLAIF-V judges) must live on the standalone/dedicated pool or
its own — never the trainer pool (the standalone rollout never pauses to free
memory; colocated RMs are rejected at startup). This recipe's rule-based
`minicpm_naive` reward needs no placement.

## Performance

All GPU results measured on a single node of **4 × H800 80GB**, actor and
rollout colocated, LoRA r=32, GSPO. Curves are hosted in the shared
[`verl-omni/gspo_demo`](https://wandb.ai/verl-omni/gspo_demo) W&B project; the
runs were trained with the
[`release/v0.2.0`](https://github.com/verl-project/verl-omni/tree/release/v0.2.0)
branch.

| Script | Dataset | # Cards | Batch × `rollout.n` | lr | Steps | val acc@1 / reward@1 | rollout↔actor pearson | GPU memory |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [`gsm8k (wandb)`](https://wandb.ai/verl-omni/gspo_demo/runs/0tma6mas) | gsm8k | 4 | 128 × 16 = 2048 | 3e-6 | 578 | acc 0.971 | 0.998 | ~43 GB |
| [`MMK12 (wandb)`](https://wandb.ai/verl-omni/gspo_demo/runs/mls202j1) | MMK12 | 4 | 128 × 16 = 2048 | 3e-6 | 392 | reward 0.811 | 0.998 | ~59 GB |
| [`AVQA-R1-6K (wandb)`](https://wandb.ai/verl-omni/gspo_demo/runs/kzzrq9pr) | AVQA-R1-6K | 4 | 128 × 16 = 2048 | 3e-6 | 348 | reward 0.877 | 0.996 | ~46 GB |

**gsm8k** ([wandb](https://wandb.ai/verl-omni/gspo_demo/runs/0tma6mas), `naive`
reward, math accuracy): `critic/rewards/mean` rose from ~0.88 to ~0.97,
`val-core/openai/gsm8k/acc/mean@1` reached **0.971**.
`rollout_corr/log_ppl_diff` stayed near zero (~0.002).

**MMK12** ([wandb](https://wandb.ai/verl-omni/gspo_demo/runs/mls202j1), composite
reward, `math_verify` + format): `critic/rewards/mean` rose from ~0.71 to ~0.81,
`val-core/mmk12/reward/mean@1` reached **0.811** (last logged at
step 392). `rollout_corr/log_ppl_diff` stayed near zero (~0.002).

**AVQA-R1-6K** ([wandb](https://wandb.ai/verl-omni/gspo_demo/runs/kzzrq9pr),
binary `<answer>` exact-match reward): `critic/rewards/mean` rose from ~0.73 to
~0.94, `val-core/avqa_r1_6k/reward/mean@1` reached **0.877**.
`rollout_corr/log_ppl_diff` stayed near zero (~0.007).

## VeOmni full-parameter Thinker training

[`run_qwen3_omni_thinker_gspo_veomni.sh`](https://github.com/verl-project/verl-omni/blob/main/examples/gspo_trainer/qwen3_omni/run_qwen3_omni_thinker_gspo_veomni.sh)
uses VeOmni **0.1.14** (PyPI) with FSDP2 and expert parallelism for the
actor/reference, and vLLM-Omni for text rollout. Follow the
[installation guide](../../docs/start/install.md#optional-engine-backends) on
every node and prepare the MMK12 parquet files above. The Ray cluster must
already span the requested nodes.

```bash
MODEL_PATH=Qwen/Qwen3-Omni-30B-A3B-Instruct \
TRAIN_FILE=$HOME/data/mmk12/train.parquet \
VAL_FILE=$HOME/data/mmk12/test.parquet \
NUM_GPUS=8 NNODES=2 ACTOR_EP=8 \
bash examples/gspo_trainer/qwen3_omni/run_qwen3_omni_thinker_gspo_veomni.sh
```

The full text backbone is trainable; vision/audio encoders remain frozen.
This GPU recipe uses **text and images**, with packed inputs and Ulysses size 1.
The adapter also supports audio packing, video features, and Ascend NPU training
for the [NExT-QA VeOmni NPU recipe](https://github.com/verl-project/verl-omni/blob/main/examples/gspo_trainer/qwen3_omni/README.md#next-qa-with-veomni-on-ascend-npu),
where NPU setup, results, and validation limits are documented. Talker training,
LoRA and direct-preference training are not supported. Defaults use rollout TP=2
and actor EP=8; EP must divide the GPU world size and expert count.

The recipe uses LR `2e-6` with cosine decay to zero and no warmup. Validation
explicitly sets `temperature=0.0`. Hydra overrides go last, for example
`trainer.total_training_steps=2` or `--cfg job` to inspect the configuration.
This recipe does not claim numerical equivalence to PR #231 or the LoRA
curves above.

See the [VeOmni integration guide](../../docs/contributing/integrating_an_omni_model.md#veomni-backend-optional)
for backend configuration and adapter integration.

## Logging

The NExT-QA launcher uses console and TensorBoard logging. For launchers
configured to use W&B:

```bash
export WANDB_API_KEY=<your_wandb_api_key>
# trainer.project_name / experiment_name are already set in the script
```

## File map

```
examples/gspo_trainer/
├── qwen3_omni/
│   ├── run_qwen3_omni_thinker_gspo_lora_v1.sh       ← V1 launch script (GPU, LoRA r=32, text)
│   ├── run_qwen3_omni_thinker_gspo_lora_mmk12_v1.sh  ← V1 launch script (GPU, LoRA r=32, image)
│   ├── run_qwen3_omni_thinker_gspo_lora_avqa_v1.sh   ← V1 launch script (GPU, LoRA r=32, audio + image)
│   ├── run_qwen3_omni_thinker_gspo_lora_mmk12_v1_npu.sh        ← V1 launch script (NPU, MMK12)
│   ├── run_qwen3_omni_thinker_gspo_lora_mmk12_v1_opd_npu.sh    ← V1 OPD script (NPU, MMK12, top-k teacher)
│   ├── run_qwen3_omni_thinker_gspo_lora_mmk12_v1_nitrobrew_opd_npu.sh  ← V1 OPD script (NPU, MMK12, full-vocabulary)
│   ├── run_qwen3_omni_thinker_gspo_avqa_v1.sh    ← V1 launch script (NPU, AVQA)
│   ├── run_qwen3_omni_thinker_gspo_npu_nextqa_v1.sh  ← V1 launch script (NPU, NExT-QA)
│   ├── run_qwen3_omni_thinker_gspo_veomni.sh         ← V1 launch script (GPU, VeOmni, MMK12)
│   ├── run_qwen3_omni_thinker_gspo_veomni_npu_nextqa_v1.sh  ← V1 launch script (NPU, VeOmni, NExT-QA)
│   ├── run_qwen3_omni_thinker_gspo_lora_math_dapo_separate_async_npu_v1.sh  ← V1 launch script (NPU, separate-async, math_dapo)
│   ├── run_qwen3_omni_thinker_sdpo_lora_mmk12_v1.sh  ← V1 self-distillation script (GPU, LoRA, MMK12; SDPO_MODE=sdpo|opsd)
│   ├── run_qwen3_omni_thinker_gspo_lora_math_dapo_nitrobrew_opd_separate_async_npu.sh  ← V1 OPD script (NPU, separate-async, math_dapo, full-vocabulary Nitrobrew)
├── data_process/
│   ├── mmk12.py                                      ← MMK12 → verl RL parquet converter
│   ├── avqa.py                                       ← AVQA → verl RL parquet converter
│   └── nextqa.py                                     ← NExT-QA → verl RL parquet converter
├── minicpm/
│   ├── run_minicpmo_4_5_thinker_gspo_lora_avqa_v1.sh ← V1 launch script (MiniCPM-o 4.5, LoRA r=32, audio + image)
│   ├── run_minicpmo_4_5_thinker_gspo_lora_avqa_separate_async_v1.sh ← V1 launch script (same, disaggregated 2+2 GPUs)
│   └── run_minicpmo_4_5_thinker_gspo_lora_video_v1.sh ← V1 launch script (same, video QA)
└── README.md                                         ← (this file)
```

For the GPU Megatron Geo3K image-conditioned recipe, see the [Qwen3-Omni guide](https://github.com/verl-project/verl-omni/blob/main/examples/gspo_trainer/qwen3_omni/README.md#geo3k-image-conditioned-megatron-separate-async).

Two launchers the sections above do not cover:

- `run_qwen3_omni_thinker_sdpo_lora_mmk12_v1.sh` runs multimodal on-policy
  self-distillation with LoRA on MMK12 (`distillation.self_teacher.enabled=true`),
  reusing the student's own rollout servers instead of a teacher pool.
  `SDPO_MODE=sdpo` (default) distills from winning sibling rollouts plus verifier
  feedback, falling back to GSPO on all-fail groups; `SDPO_MODE=opsd` distills
  from the ground-truth reference solutions. Every Ray worker needs
  `math-verify` and `qwen-vl-utils`.
- `run_qwen3_omni_thinker_gspo_lora_math_dapo_nitrobrew_opd_separate_async_npu.sh`
  runs GSPO with the `dapo` reward manager on the `omni_separate_async` V1 trainer
  across 16 NPUs (4 trainer, 8 standalone rollout at TP=2, 4 teacher at TP=2),
  adding the full-vocabulary Nitrobrew KL on a teacher checkpoint to the task
  reward (`distillation.enabled=true`).
