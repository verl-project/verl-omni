# True On-Policy for the Qwen3-Omni Thinker

Last updated: 12/24/2026.

With `actor_rollout_ref.model.true_on_policy=true`, the log-probs the vLLM-Omni rollout reports for the Qwen3-Omni thinker are bitwise equal to the log-probs the FSDP actor recomputes for the same tokens with the same weights. PPO's old policy and the sampling policy are then the same distribution, with no numerical gap to correct for.

## What 0-diff means

For every training step, over the valid response tokens only:

- rollout and actor use the same weight version, the same token history and the same sampling distribution;
- the raw log-probs have the same dtype, are all finite, and differ in zero elements. No `exp`, no tolerance.

The check is repeated after a real optimizer update and weight sync. verl reports it as `training/rollout_logprobs_mismatch_count` (with `training/rollout_logprobs_diff_max` and `_mean`); verl's `training/rollout_probs_diff_*` compare probabilities after `exp` and hide 1-ULP differences.

## Enable

```bash
python3 -m verl_omni.trainer.main_omni \
    actor_rollout_ref.model.true_on_policy=True \
    actor_rollout_ref.actor.fsdp_config.batch_invariant=True \
    actor_rollout_ref.rollout.calculate_log_probs=True \
    actor_rollout_ref.rollout.temperature=1.0 \
    actor_rollout_ref.rollout.top_p=1.0 \
    actor_rollout_ref.rollout.top_k=-1 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.enable_prefix_caching=False \
    actor_rollout_ref.model.lora_rank=0 \
    +actor_rollout_ref.rollout.engine_kwargs.vllm_omni.output_mode=ar \
    +actor_rollout_ref.rollout.engine_kwargs.vllm_omni.pipeline_name=qwen3_omni_moe \
    [other config overrides...]
```

## Contract

The trainer refuses to start unless all of these hold, and lists every violation in one error:

| Setting | Required |
|---|---|
| `actor_rollout_ref.rollout.temperature` | `1.0` |
| `actor_rollout_ref.rollout.top_p` | `1.0` |
| `actor_rollout_ref.rollout.top_k` | `-1` |
| `actor_rollout_ref.rollout.tensor_model_parallel_size` | `1` |
| `actor_rollout_ref.rollout.calculate_log_probs` | `true` |
| `actor_rollout_ref.rollout.enable_prefix_caching` | `false` |
| `actor_rollout_ref.model.lora_rank` | `0` |
| `actor_rollout_ref.model.lora_adapter_path` | `null` |
| `actor_rollout_ref.model.use_remove_padding` | `true` |
| `actor_rollout_ref.actor.strategy` | `fsdp` or `fsdp2` |
| `actor_rollout_ref.actor.fsdp_config.batch_invariant` | `true` |
| `actor_rollout_ref.actor.fsdp_config.ulysses_sequence_parallel_size` | `1` |
| `trainer.v1.trainer_mode` | `omni_sync` |

`actor_rollout_ref.rollout.engine_kwargs.vllm_omni.pipeline_name` must be `qwen3_omni_moe`: its rollout adapter is what turns on `hf_numerics`. The rollout server refuses to start when the name is unset or not registered. Prefix caching is required off because every validated run had it off.

In `pipeline_mode=thinker_only`, the default, the adapter also loads verl-omni's own thinker class on the rollout. vLLM finds that class through the `vllm.general_plugins` entry point in verl-omni's package metadata, so verl-omni has to be installed (`pip install -e .`), and an editable install that predates the entry point has to be installed again. Without it, or with a `VLLM_PLUGINS` allowlist that leaves out `verl_omni_register_models`, the thinker stage fails to start with `Model architectures ['TrueOnPolicyQwen3OmniMoeThinker'] are not supported`.

`actor_rollout_ref.model.override_config.attn_implementation` may be left unset or set to `hub_fa3`, and `override_config.experts_implementation` unset or set to `vllm_fused_moe`; anything else is an error. CUDA graphs on the rollout (`enforce_eager=false`) are supported.

`actor_rollout_ref.actor.fsdp_config.batch_invariant=true` also exports `VLLM_BATCH_INVARIANT=1` to the rollout. Do not add `actor_rollout_ref.rollout.full_determinism=true` for this: it seeds every request identically, so the `n` samples of a prompt come out the same and group-relative advantages vanish.

`algorithm.rollout_correction.bypass_mode=true` is allowed. It skips the actor recompute and uses the rollout log-probs as the old policy, which is equivalent once they are bitwise equal. The mismatch metric needs the recompute, so validate a setup with `bypass_mode=false` first.

## How it works

Each source of difference is fixed on the side that owns it. The HF layers keep their own `forward`.

| Piece | Where | What |
|---|---|---|
| attention | verl-omni | `hub_fa3`: an attention function registered with Transformers' `AttentionInterface`. It derives `cu_seqlens` from the packed position ids and calls the FlashAttention-3 varlen kernel from the `kernels` hub (`kernels-community/vllm-flash-attn3`), which is the kernel vLLM runs on Hopper and brings its own backward. `OmniModelConfig` selects it automatically |
| MoE experts | verl-omni | `vllm_fused_moe`: an experts implementation registered with Transformers' `ExpertsInterface`. Its output is vLLM's `fused_experts` kernel, the one the rollout runs, which is batch-invariant under `VLLM_BATCH_INVARIANT=1`; the kernel has no backward, so the gradient is taken from Transformers' `grouped_mm` experts evaluated on the same inputs. `OmniModelConfig` selects it automatically |
| rope frequencies | verl-omni | the thinker's text rotary embedding is replaced with one that multiplies positions and fp32 inverse frequencies elementwise, as the rollout does. It keeps the frequencies in fp32 when `fsdp_config.model_dtype=bfloat16` casts the model, and avoids the fp32 matmul some Transformers releases use, which the batch-invariant kernels run at TF32 |
| RMSNorm, residual add, rope, MoE routing | vLLM-Omni | thinker-stage option `additional_config: {hf_numerics: true}`: HF operation order and rounding inside torch custom ops, so torch.compile cannot re-fuse them and they are still captured into CUDA graphs. The experts stay on `fused_experts`. verl-omni writes the option into the thinker stage of the generated deploy config |
| rollout projections, expert tiles | verl-omni | `TrueOnPolicyQwen3OmniMoeThinker`: a vLLM model class that subclasses vLLM-Omni's thinker, registered with vLLM and vLLM-Omni through a `vllm.general_plugins` entry point. The rollout adapter selects it as the thinker stage's `model_arch` in `thinker_only` mode. The attention projections and `lm_head` run on `F.linear`, the call the actor's `nn.Linear` makes, where vLLM's batch-invariant mode runs a Triton matmul. Batches of at most 256 tokens run `fused_experts` on 16-row tiles, where the mode pads every expert to 64 rows. Both sit in torch custom ops |
| batch-invariant actor ops, log-prob formula | verl | `actor_rollout_ref.actor.fsdp_config.batch_invariant`: installs vLLM's batch-invariant kernels in the actor and computes log-probs with the vLLM sampler formula (fp32 `log_softmax` + gather); verl-omni's entrypoint exports `VLLM_BATCH_INVARIANT=1` to the rollout under the same flag |
| gate metric | verl | `training/rollout_logprobs_mismatch_count` |

The embedding and synced weights need no change. The rollout's `F.linear` projections rely on two measured properties, on H20 with the thinker's weight shapes: cuBLAS gave a row the same bits at every batch size tried once batch-invariant mode has disabled split-K, and those bits equal the Triton matmul's. The expert tiles rely on a third: `fused_experts` gave the same bits for every tile size tried. None of the three is guaranteed by the kernels, so rerun the gate and the GPU tests below after a vLLM, Triton, CUDA or cuBLAS upgrade, and on other hardware.

## Scope

Supported: Qwen3-Omni thinker, text-only prompts, full-parameter training, rollout TP=1, FSDP/FSDP2 actor, the synchronous trainer, Hopper GPUs.

Not supported:

- LoRA: merged and unmerged weights differ by construction.
- Multimodal inputs and the vision/audio towers. The actor raises a `ValueError` on the first batch that carries image, video or audio features.
- TP or EP > 1 on the rollout; the vLLM-Omni option refuses them.
- Attention head sizes other than the checkpoint's 128. Only 128 is validated, and a tiny model with 32-dimensional heads had 1032 mismatching log-probs at the first step.
- The separate-async trainer (`omni_separate_async`): its rollout replicas can generate with weights the actor has already updated.
- Run-to-run reproducibility of training: only the rollout-vs-actor log-probs within a run are covered.

## Cost

The cost is on the rollout. vLLM's batch-invariant mode, which `fsdp_config.batch_invariant` turns on for the rollout as well, replaces the cuBLAS GEMMs with a Triton matmul and pads the rows of every expert to 64 in the fused MoE kernel, and the HF-order RMSNorm, rope and routing run as many small unfused kernels. In `thinker_only` mode verl-omni's thinker class runs the projections on cuBLAS again and batches of at most 256 tokens on smaller expert tiles; the other pipeline modes run vLLM-Omni's class.

The numbers below are from the 48-layer thinker on H20 with vLLM 0.33.0, rollout TP=1 and CUDA graphs. Rollout alone on one GPU, 512 tokens per request:

| Rollout, tok/s | 32 requests | 128 requests |
|---|---|---|
| mode off | 2132 | 5013 |
| true on-policy, vLLM-Omni's thinker class | 1024 | 3028 |
| true on-policy, verl-omni's thinker class | 1552 | 4041 |

Whole training step on two GPUs, full-parameter with frozen experts, 32 responses per step, `trainer.v1.sampler.poll_interval=0.05`, an actor budget of 8192 tokens per GPU (mode off does not fit next to the rollout at the recipe's 20480), mean of steps 2 to 7. Mode off is `true_on_policy=false` and `batch_invariant=false` with the actor kept on `hub_fa3`. The first and last rows are the mean of two runs, the middle row is one run:

| Step, s | 1,024-token responses | natural length, about 105 tokens |
|---|---|---|
| mode off | 35.3 | 10.1 |
| true on-policy, vLLM-Omni's thinker class | 45.9 | 13.7 |
| true on-policy, verl-omni's thinker class | 36.2 | 10.4 |

Generation is still slower than with the mode off, 17.4 s against 12.7 s at 1,024 tokens. The step comes out close because the old log-prob recompute and the update are faster with the mode on, 14.8 s against 18.1 s. Two runs of the same setting differed by up to 2.8 s at 1,024 tokens, so these runs do not separate mode off from verl-omni's class in that column.

The actor runs the experts twice per MoE layer when it needs gradients, once through `fused_experts` for the output and once through `grouped_mm` for the gradient.

`algorithm.rollout_correction.bypass_mode=true` takes the old log-prob recompute out of every step. Keep the mode off for runs that do not need bitwise equality.

## Verify

```bash
bash tests/special_e2e/run_qwen3_omni_true_on_policy_gate.sh
```

Runs a tiny random Qwen3-Omni thinker on 2 Hopper GPUs, with a bf16 actor as in the recipe. It checks `training/rollout_logprobs_mismatch_count == 0` at steps 1 and 2 with a nonzero `actor/grad_norm`, and `actor/old_logprobs_mismatch_count == 0` (the update forward reproduces the recomputed log-probs token for token) with a finite, nonzero `actor/grad_norm`; then reruns step 1 with `bypass_mode=true`, where the same count compares the update forward with the rollout log-probs used as the old policy.

CPU tests:

```bash
pytest tests/utils/test_config_on_cpu.py tests/models/test_qwen3_omni_hub_fa3_attention_on_cpu.py \
    tests/models/test_qwen3_omni_vllm_fused_moe_experts_on_cpu.py tests/models/test_qwen3_omni_exact_mrope_on_cpu.py \
    tests/models/test_qwen3_omni_true_on_policy_thinker_on_cpu.py \
    tests/pipelines/test_qwen3_omni_true_on_policy_contract_on_cpu.py tests/pipelines/test_qwen3_omni_thinker_adapter_on_cpu.py \
    tests/workers/config/test_omni_config_on_cpu.py tests/workers/rollout/rollout_vllm/test_vllm_omni_strategy_on_cpu.py
```

`test_qwen3_omni_true_on_policy_contract_on_cpu.py` holds the cross-repository contract on every CPU run: the vLLM-Omni RMSNorm, residual add, rope and MoE routing ops are compared bitwise with the Transformers modules of the actor, and the vLLM, vLLM-Omni and verl interfaces the mode calls are checked at the pinned versions. `test_qwen3_omni_true_on_policy_thinker_on_cpu.py` checks the linear methods and the MoE block of verl-omni's rollout thinker class against the vLLM and vLLM-Omni ones they replace, and that the installed package registers the class with both; the attribute paths of the full thinker are only exercised by the gate. Rerun the gate above after a pin bump that touches any of them; the CPU job cannot see kernel-level differences.

GPU tests of the experts implementation against vLLM's kernel and the `grouped_mm` backward, and, on Hopper GPUs, of the rollout's `F.linear` and expert tiles against the batch-invariant kernels they replace:

```bash
pytest tests/models/test_qwen3_omni_vllm_fused_moe_experts_gpu.py tests/models/test_qwen3_omni_true_on_policy_thinker_gpu.py
```
