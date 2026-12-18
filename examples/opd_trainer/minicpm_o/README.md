# MiniCPM-o 4.5 simplex thinker OPD

Last updated: 11/06/2026.

This recipe implements the first, thinker-stage part of [RFC #565](https://github.com/verl-project/verl-omni/issues/565), under [#345](https://github.com/verl-project/verl-omni/issues/345). The student generates a complete text response; a frozen teacher scores the same tokens and verl's on-policy distillation loss updates the student.

It is the [MiniCPM-o GSPO recipe](https://github.com/verl-project/verl-omni/blob/main/examples/gspo_trainer/README.md#training-with-minicpm-o-45-avqa) plus a `distillation.*` group, the same composition as the [Qwen3-Omni OPD recipe](../../../docs/algo/omni_opd.md). Data loading, prompt parity, and rollout are unchanged from GSPO; the wrapper additionally sets `use_remove_padding=false` — the packed layout has not been validated with OPD — and adds the teacher.

## Supported scope

- MiniCPM-o **4.5**, text output from the thinker stage.
- Text, images, and at most one audio clip per prompt.
- A separate frozen `vllm_omni` teacher pool from the same model family; teacher and student must share the tokenizer and special-token IDs; this is not checked automatically.

Video and multiple audio clips per prompt are not supported. The thinker stage above covers the text policy; the talker (codec-policy) stage below covers speech, and streaming duplex remains future work.

## Weights and dependencies

Use the repository's [installation instructions](../../../docs/start/install.md) and pinned vLLM-Omni revision, and review the checkpoint's remote code before enabling `trust_remote_code`. Use Python 3.12: FlashInfer's communication module fails during worker initialization on Python 3.11.

```bash
hf download openbmb/MiniCPM-o-4_5 \
  --revision 503e754207c94da6bb26850b4469f367c9ea3582 \
  --local-dir "$HOME/models/MiniCPM-o-4_5"
```

Use the original checkpoint as the frozen teacher. The student must be a different MiniCPM-o 4.5 checkpoint that shares the teacher's tokenizer and special-token IDs, for example a fine-tuned or otherwise perturbed copy; a student identical to the teacher gives a zero distillation signal. This recipe does not provide a tool for building one.

## Data

AVQA (image + audio → text) uses the GSPO recipe's data:

```bash
python examples/gspo_trainer/data_process/avqa.py \
  --input_dir <path_to_raw_AVQA_R1> \
  --output_dir ~/data/avqa_r1_6k
```

MMK12 (image + text → text) uses the canonical converter shared with Qwen3-Omni; the scorer needs `math-verify`:

```bash
pip install math-verify
python examples/gspo_trainer/data_process/mmk12.py \
  --local_dataset_path <path_to_raw_mmk12> \
  --local_save_dir ~/data/mmk12
```

GSM8K (text-only math) is the verification task: the first-step reward equals the base model's measured accuracy exactly, with headroom to the teacher — MMK12's 0.34 plateau leaves no readable climb. Scoring rides verl's built-in gsm8k reward — `data_source="openai/gsm8k"` with the model asked to end with `#### <number>` — the same wiring as the Qwen3-Omni GSM8K recipe. Prepare the data with verl's upstream converter, as the [gspo_trainer README](https://github.com/verl-project/verl-omni/blob/main/examples/gspo_trainer/README.md#training-with-gsm8k) documents (run from a verl checkout):

```bash
python examples/data_preprocess/gsm8k.py \
  --local_save_dir ~/data/gsm8k
```

## Training

Run from the repository root; the base GSPO recipe resolves its reward path relative to it.

```bash
STUDENT_MODEL="$HOME/models/MiniCPM-o-4_5-student" \
TEACHER_MODEL="$HOME/models/MiniCPM-o-4_5" \
bash examples/opd_trainer/minicpm_o/run_simplex_opd_lora.sh

DATASET=mmk12 \
STUDENT_MODEL="$HOME/models/MiniCPM-o-4_5-student" \
TEACHER_MODEL="$HOME/models/MiniCPM-o-4_5" \
bash examples/opd_trainer/minicpm_o/run_simplex_opd_lora.sh

DATASET=gsm8k \
STUDENT_MODEL="$HOME/models/MiniCPM-o-4_5-student" \
TEACHER_MODEL="$HOME/models/MiniCPM-o-4_5" \
bash examples/opd_trainer/minicpm_o/run_simplex_opd_lora.sh
```

The student uses the GSPO recipe's four GPUs and settings; the teacher adds `TEACHER_GPUS` (default 4) GPUs with `TEACHER_TP` (default 2) per replica on the same node. `DATASET` (`avqa` by default, `mmk12`, or `gsm8k`) selects the data and reward; `TRAIN_FILE` / `VAL_FILE` select other data, and extra CLI arguments override the defaults.

`DATASET=gsm8k` additionally overrides the base recipe's length windows and chunk budgets (512-token prompts, 1024-token responses, 640-token rollout prompts, matching teacher windows, 4096-token log-prob/update chunks). The OPD path runs unpacked (`use_remove_padding=false`), so those passes materialize dense `bsz x response_len x vocab` logits and softmaxes — with the AVQA-sized windows and 20480-token chunks a GSM8K batch builds 30+ GiB single tensors and OOMs. Sized for GSM8K's short chains of thought, every transient stays under ~7 GiB. Short-task datasets beyond GSM8K need the same sizing.

The default objective is task reward plus OPD, with `loss_mode=kl` and `use_policy_gradient=true`. For teacher-only OPD, add `distillation.distillation_loss.use_task_rewards=false`. Rewards decode through the GSPO recipe's `minicpm_naive` manager, which keeps MiniCPM's `<answer>` tags.

| Setting | Value |
| --- | --- |
| `distillation.teacher_models.teacher_model.inference.name` | `vllm_omni` |
| teacher `engine_kwargs.vllm_omni` | `output_mode=ar`, `pipeline_name=minicpmo_4_5`, `trust_remote_code=true` |
| teacher `prompt_length` / `response_length` | the student's, 4160 / 12288 (640 / 1024 under `DATASET=gsm8k`); `max_model_len` 16640 (2048) |
| `distillation.distillation_loss` | `loss_mode=kl`, `use_policy_gradient=true` |

Using an identical unperturbed checkpoint on both sides is a consistency smoke test, **not evidence of useful distillation**.

## Teacher scoring and verification

The teacher scores the student's prompt and response in one forward pass. The rollout adapter collapses only as many expanded media spans as the request carries media, so the response passes through verbatim even when the student samples a media marker. The AR strategy rejects a teacher result whose scored ids differ from the request or whose log probabilities are not finite.

The thinker adapter rebuilds the resampler's non-persistent positional cache after loading and keeps Qwen3 RoPE frequencies in FP32 through whole-model casts. Floating weight synchronization follows `actor.fsdp_config.mixed_precision.param_dtype` (BF16 by default). None of this establishes BF16 actor/rollout parity; validate the chosen precision with an identical-student/teacher control before interpreting a learning curve.

CPU contracts:

```bash
TORCH_COMPILE_DISABLE=1 TORCHINDUCTOR_DISABLE=1 python -m pytest -q --asyncio-mode=auto \
  tests/pipelines/test_minicpm_prompt_parity_on_cpu.py \
  tests/pipelines/test_minicpm_adapter_on_cpu.py \
  tests/trainer/omni/test_omni_distillation_on_cpu.py \
  tests/workers/rollout/rollout_vllm/test_omni_teacher_on_cpu.py \
  tests/utils/test_minicpm_rl_dataset_on_cpu.py \
  tests/utils/test_minicpmo_opd_launcher_on_cpu.py
```

GSM8K runs are text-only: the first batch is worth a glance to confirm requests carry no media streams and the teacher scores them normally.

## Talker-stage training (codec policy)

`run_talker_opd_lora.sh` trains the Talker (MiniCPMTTS) over speech codec
tokens while the thinker stays frozen. The rollout runs the two-stage pipeline
(`pipeline_mode="thinker_talker"`): the frozen thinker writes the text response
on-policy, the talker speaks it, and the batch's response tokens are the codec
frames themselves — the real prompt travels in the per-sample replay payload
(`minicpm_talker_replay`), the same contract as the Qwen3-TTS adapter.

The training forward chains two stages inside one call, mirroring
`MiniCPMO._generate_speech_non_streaming` exactly:

1. thinker forward under `torch.no_grad`, capturing the hidden states at
   `tts_config.tts_proj_layer`;
2. `hidden_text_merge` conditioning — `emb_text(text[span]) +
   projector_semantic(hidden[span])`, optionally L2-normalized — followed by
   the official prefix `[conditioning, text_eos, audio_bos, codec[:-1]]`;
3. per-codebook `head_code` logits, codec-aligned back onto the response
   positions so the standard logprob machinery needs no shifting.

The conditioning span is the text between the last `<|tts_bos|>` and the last
`<|tts_eos|>` marker (or the sequence end), the official chat semantics.

### Verification evidence

- GPU unit checks (real weights, H100): model load with TTS, thinker frozen / talker trainable, the conditioning math, the teacher-forced forward through `head_code`, gradient flow to `tts.*` only (7/7).
- Precision alignment: the rebuilt conditioning matches `_generate_speech_non_streaming`'s `inputs_embeds` bit-exactly.
- E2E smoke (8xH100): full rollout → replay → LoRA update loop under the reward's verification preset; a length-control learning curve is attached to the PR description.

### Notes and limits

- `use_remove_padding` must stay false: rmpad flattening invalidates the
  replay span coordinates.
- GSPO aggregation and group sampling interact strongly on talker rollouts:
  `rollout.n=1` degenerates GRPO advantages to the raw score, and
  `rollout.n>1` with the default `loss_agg_mode=token-mean` lets the longest
  suppressed samples dominate the gradient. Keep
  `loss_agg_mode=seq-mean-token-mean` when raising `rollout.n` (details in
  the GSPO trainer README).
- MiniCPM-o 4.5 ships a single-codebook talker (`num_vq=1`,
  `num_audio_tokens=6562`); the multi-codebook layout is rejected explicitly.
- The OPD teacher pool scores a request by prefilling its prompt-plus-response
  ids; MiniCPM-o's talker needs teacher-forced codec scoring in the vLLM-Omni
  engine (present for other model families, not yet for MiniCPM-o). The
  default recipe therefore ships with `distillation.enabled=false` and
  `actor_rollout_ref.actor.use_kl_loss=true` (KL to the frozen reference
  policy), scored by `talker_codec_reward.compute_score`.
### Acoustic-quality reward (SQUIM, decoded rollouts)

`run_talker_squim_lora.sh` swaps the length-shaped reward for the real
signal: the engine's frozen Code2Wav stage decodes every rollout —
`pipeline_mode="thinker_talker_audio"` runs the pipeline's third stage, the
talker keeps its codec-policy role, and weight sync still targets the talker
alone. The rollout publishes the decoded waveform (`audio` /
`audio_sample_rate`) next to a completion flag (`talker_ended_on_stop`),
both of which reach the scorer's `extra_info` through the agent-loop reward
worker (`reward.num_workers=1`).

`talker_squim_reward.compute_score` then scores the decoded speech with
[SQUIM](https://arxiv.org/abs/2304.10519) (STOI / PESQ / SI-SDR mapped into
`[0, 1]`, the same merged scorer as the audio-reward path) and multiplies a
truncated response by `truncation_penalty` (default 0.5): SQUIM measures
acoustic quality, not completeness — offline, 73 of 96 truncated talker
clips still scored above 0.8 — so the stop-token condition is what
separates complete from truncated speech. The scorer needs the `omni` extra
(torchaudio); the 28 MB SQUIM bundle downloads into the torch cache on
first use. The Code2Wav stage resolves its flow through the top-level
`cosyvoice2` package, which the pinned vLLM-Omni's `step-audio2` dependency
provides — do not co-install the older nested-`stepaudio2` layout over it.

