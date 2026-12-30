# Four- and eight-step MiniMax H3 distillation with PDMD

Last updated: 12/30/2026

**Experimental.** The V1 integration has only had a smoke test. An earlier
eight-step, rank-32 run completed two student updates and reported unexpected
vLLM-Omni worker exits during shutdown. It predates the paired critic sampling
below. Separate 1,500-update runs used a rank-128 `torchrun` harness with
unshifted schedules. Those runs had higher paired latent MSE than the
same-step baselines and no perceptual evaluation. Convergence and generation
quality for this V1 recipe remain unverified.

This prompt-only recipe trains MiniMax H3 to generate video and audio together
in four or eight denoiser evaluations. It uses the synchronous V1 trainer, a frozen base
teacher and two LoRA adapters. The `default` adapter generates trajectories.
The `fake` adapter estimates the score of those generated samples.

## Launch

Make both checkpoint layouts available on every Ray node. Set `MODEL_PATH` to
the native `MiniMax-H3/FL2VA` directory and `ACTOR_CONFIG_PATH` to the Diffusers
`MiniMax-H3/transformer` directory from the same model revision. Use the base
checkpoint. Only text-to-video-with-audio (T2VA) inputs are supported.

The official H3 VAEs load Python modules from the checkpoint. The command
below opts into that code for rollout only. Pin and inspect the checkpoint
before using the flag. The launcher itself leaves remote code disabled.
The current vLLM-Omni H3 pipeline decodes video and audio before output
postprocessing, even for `output_type=latent`. Training pays this cost on every
rollout although PDMD only consumes the latent trajectory.

Prepare `train.txt` and `test.txt` with one prompt per line. From the repository
root, run the following once on the head of a two-node Ray cluster with eight
GPUs per node. Use a shared path for the data and checkpoints.

```bash
export MODEL_PATH=/shared/MiniMax-H3/FL2VA
export ACTOR_CONFIG_PATH=/shared/MiniMax-H3/transformer
export DATA_DIR=/shared/h3-prompts

python3 examples/diffusionnft_trainer/minimax_h3/prepare_t2va_data.py \
    --input_dir /shared/raw-prompts --output_dir "$DATA_DIR"

NNODES=2 NUM_GPUS=8 INFER_STEPS=8 TOTAL_TRAINING_STEPS=16 \
    bash examples/pdmd_trainer/minimax_h3/run_minimax_h3_t2va_lora.sh \
    +actor_rollout_ref.rollout.engine_kwargs.vllm_omni.trust_remote_code=True \
    trainer.default_local_dir=/shared/checkpoints/h3-pdmd
```

Use `INFER_STEPS=4` for a four-step student or keep the default of eight.
The launcher sets the same number of steps for the actor, rollout and replay window.
Zero-noise CPS records every transition, including the final clean sample.
`TOTAL_TRAINING_STEPS` counts student optimizer updates. The defaults are a
short integration run with batch size 16, 124 frames at 288 × 384, rank-32 LoRA,
student LR 5e-5 and critic LR 1e-5. H3 requires an explicit aspect ratio
and 4–15 seconds at 24 fps. Use
`ASPECT_RATIO` (default `4:3`) with matching `HEIGHT` and `WIDTH`. Prefer
`NUM_FRAMES` of the form `17 * n + 5` to avoid rounding. The microbatch
is one sample per GPU. Keep the global batch divisible by the data-parallel size.

## Objective and monitoring

The actor samples one interval of the recorded trajectory and recomputes its
starting velocity with gradients. It queries the teacher and critic at a shared
fraction of that segment. For each modality, it removes the component of the
critic–teacher endpoint difference parallel to the student–critic residual
before normalizing by the original student–teacher distance.
See [PDMD, equation 4](https://arxiv.org/abs/2609.35768) and the
[reference implementation](https://github.com/ZeamoxWang/pdmd).

This recipe uses H3's shifted video and audio schedules (12 and 3) for both
training and inference. Five critic updates reuse the detached final samples
from one rollout batch. Each critic update draws fresh noise and samples an
interval uniformly from the same grid as the student. A single uniform
fraction within that interval determines both video and audio times. The
[reference four-step recipe](https://github.com/ZeamoxWang/pdmd/blob/main/training/configs/pdmd_4nfe_544p.json)
uses unshifted training schedules and fresh batches. Both modalities have
weight 0.8 here. A non-finite loss stops the update across replicas.

PDMD uses no reward model and produces no reward curve.
Monitor `pdmd/student_loss`, `pdmd/fake_score_loss` and `pdmd/fake_grad_norm`.
Check the per-modality clipping fractions, such as `pdmd/student_audio_clipped`,
to see how often a finite sample loss exceeds the cap. The student loss measures the projected update size.
Assess quality separately on held-out prompts with fixed initial noise.
