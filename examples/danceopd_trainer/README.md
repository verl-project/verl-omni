# DanceOPD Trainer

Last updated: 12/25/2026.

This example distills an OCR, a PickScore and a GenEval teacher into one
`SD3.5-Medium` LoRA student with [DanceOPD](../../docs/algo/danceopd.md): every
optimizer step trains one task, at one late state per image, on the velocity
error to that task's teacher.

It is the [multi-teacher DiffusionOPD recipe](https://github.com/verl-project/verl-omni/blob/main/examples/diffusionopd_trainer/README.md#multi-teacher-mixture)
with another sampler and loss. Prepare the environment, the three datasets and
the three merged teachers as described there.

## Run

From the repository root:

```bash
OCR_TEACHER_PATH=... AES_TEACHER_PATH=... GENEVAL_TEACHER_PATH=... \
  bash examples/danceopd_trainer/sd35/run_sd35_medium_danceopd.sh
```

The script takes Hydra overrides. For example, to draw OCR twice as often as
PickScore and to leave out GenEval:

```bash
"+data.sampler.sampler_kwargs.weights={flow_grpo/ocr: 2, flow_grpo/pickscore: 1}"
```
