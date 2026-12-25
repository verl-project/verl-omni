# Zero Train-Rollout Mismatch on MiniMax-H3 with RL-Kernel

Last updated: 12/24/2026.

[RL-Kernel](https://github.com/RL-Align/RL-Kernel) runs one sharded MiniMax-H3 implementation in both the actor and the vLLM-Omni rollout, so their log-probs are bitwise equal while the LoRA trains. It is an external package selected through config. When to use it, how it works and what it costs are in [its MiniMax H3 post](https://rl-align.github.io/RL-Kernel/blog/2026-12-23-rl-kernel-verl-omni-h3-zero-mismatch/).

Set up the [MiniMax-H3 FlowGRPO recipe](https://github.com/verl-project/verl-omni/blob/main/examples/flowgrpo_trainer/minimax_h3/README.md), install RL-Kernel in the same environment on the GPU type you train on (NVIDIA Hopper or Blackwell), and run the example:

```bash
git clone -b test-h3 https://github.com/RL-Align/RL-Kernel.git
uv pip install quack-kernels==0.6.5
(cd RL-Kernel && RL_KERNEL_H3_STRICT=1 RL_KERNEL_REQUIRE_EXT=1 python setup.py build_ext --inplace)
uv pip install --no-deps --no-build-isolation -e RL-Kernel
bash examples/flowgrpo_trainer/minimax_h3/run_minimax_h3_t2va_lora_v1_rlkernel.sh
```

The script takes the variables and settings of `run_minimax_h3_t2va_lora_v1.sh`, except `ACTOR_SP`. The actor runs TP4 x DP2 next to two TP4 rollout engines; [RL-Kernel's recipe](https://github.com/RL-Align/RL-Kernel/tree/test-h3/scripts/h3_verl_omni) covers other layouts.

`rollout_corr/logprob_abs_diff_max` must be 0 at every step. A gap at step 1 points to the kernels or the configuration, a later one to the LoRA sync. The check needs the default `algorithm.rollout_correction.bypass_mode=False`.

Limits: LoRA with the recipe's target modules, 8 GPUs, the synchronous colocated trainer; no offload, classifier-free guidance or reference policy. Checkpoints hold one LoRA shard per rank and resume on the same layout. They are not PEFT adapters.
