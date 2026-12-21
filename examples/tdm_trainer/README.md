# TDM Trainer

Last updated: 12/17/2026

This example runs TDM (Trajectory Distribution Matching) few-step diffusion
distillation on SD3.5-Medium with LoRA. TDM is reward-free and prompt-only:
the frozen base checkpoint is the teacher (all LoRA adapters disabled), while
the student (`default`) and fake-score (`fake`) adapters are trained with
independent optimizers. The student rollout is deterministic and produces the
`K`-step trajectory states consumed by the TDM actor update.

## Recipe

[`sd35/run_sd35_medium_ocr_tdm.sh`](https://github.com/verl-project/verl-omni/blob/main/examples/tdm_trainer/sd35/run_sd35_medium_ocr_tdm.sh) trains the
4-step student on the OCR prompt dataset by default. Pass a prompt-only
parquet via `TDM_TRAIN_PATH`/`TDM_TEST_PATH` for a general text-to-image run.
The recipe defaults match the 500-step SD3.5-Medium run
(`student_lr=2e-5`, `fake_score_lr=1e-4`, fake-score betas `[0.0, 0.95]`,
`weight_decay=0.01`, 512px); override `TOTAL_TRAINING_STEPS` for a short smoke
run.

The recipe selects `tdm.objective_variant=demo` (unscaled clean target,
elementwise Huber, teacher-gap normalization, and fake-score importance
weighting). The config default is `norm_huber`: norm-form Pseudo-Huber on the
same unscaled clean target, without the demo gap normalizer or importance
weighting.

## Requirements

- Install the repository dependencies from [`docs/start/install.md`](../../docs/start/install.md).
- Use an SD3.5-Medium-compatible checkpoint (`MODEL_PATH`, default
  `stabilityai/stable-diffusion-3.5-medium`).
- LoRA adapters `default`, `fake`, and `ema` are registered through
  `actor_rollout_ref.model.policy_state_adapters`.
- `data.train_batch_size` equals `actor_rollout_ref.actor.ppo_mini_batch_size`
  and `ppo_epochs=1`, so each global step performs one TDM actor update.

## Run

```bash
OCR_WORKSPACE=/path/to/workspace \
MODEL_PATH=/path/to/sd35-medium \
TOTAL_TRAINING_STEPS=10 \
bash examples/tdm_trainer/sd35/run_sd35_medium_ocr_tdm.sh
```

The trainer writes student and auxiliary optimizer/scheduler checkpoints under
`trainer.default_local_dir` (the auxiliary state uses the generic
`aux_optim_world_size_*_rank_*.pt` side-car). Merge or export LoRA checkpoints
with the existing model merger / LoRA export path.

Rollout and validation weight sync updates the student `default` adapter, not
the optional `ema` adapter; evaluate EMA checkpoints by explicitly selecting
or exporting the `ema` adapter.
