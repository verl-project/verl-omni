# DualGRPO

Last updated: 12/24/2026.

DualGRPO is the reinforcement-learning stage of
[Think-Then-Generate](https://arxiv.org/abs/2601.10332): an LLM text encoder
reasons about a raw user prompt and rewrites it, and embeddings of the rewritten
prompt condition the diffusion transformer (DiT). Per prompt the trainer samples
`rollout.m` reasoning traces and `rollout.n` images per trace; the `ar`
sub-reward, averaged over a trace's images, is the encoder outcome reward, and
the weighted sum of `reward.reward_functions.*.weight` is the DiT's.

Two launch modes share that rollout shape:

- **Joint DualGRPO.** The encoder and the DiT are updated together from
  image-grounded rewards (PickScore for the AR stage with weight `0.0` in the
  DiT combined score; UnifiedReward for the DiT). Launchers:
  `examples/dualgrpo_trainer/qwen_image/run_qwen_image_async_reward.sh` (v0)
  and `examples/dualgrpo_trainer/qwen_image/run_qwen_image_lora_v1.sh` (V1).
- **AR-only baseline.** `actor_rollout_ref.model.freeze_diffusion=True` keeps the
  DiT frozen; only the text-encoder rewriter is updated, and scoring is
  PickScore-only (`reward.reward_functions.ar.weight=1.0`) on colocated
  accelerator reward workers (`reward.accelerator_workers.enabled=True`).
  Launcher: `examples/dualgrpo_trainer/qwen_image/run_qwen_image_ar_grpo.sh`.

## Registration

- Loss: `register_diffusion_loss("dual_grpo")` → `DualGRPOLoss` (token PPO for
  the AR encoder, the [Flow-GRPO](flowgrpo.md) loss for the DiT) in
  [`diffusion_algos.py`](../../verl_omni/trainer/diffusion/diffusion_algos.py).
- Trainer: `algorithm.trainer_type=composite_policy_gradient` selects `CompositePolicyGradientRayTrainer` on v0
  and the sync V1 composite path on `main_diffusion_v1`;
  advantages come from `algorithm.adv_estimator=flow_grpo`.

## Configuration

- `algorithm.trainer_type=composite_policy_gradient`,
  `actor_rollout_ref.model.train_ar=True`,
  `actor_rollout_ref.rollout.agent.default_agent_loop=composite_single_turn_agent`,
  `actor_rollout_ref.rollout.m=4`, `actor_rollout_ref.rollout.n=4`,
  `actor_rollout_ref.actor.diffusion_loss.loss_mode=dual_grpo`.
- The {doc}`Qwen-Image R2I-Bench recipe <../examples/dualgrpo_trainer>` covers the
  data converter, UnifiedReward setup and launchers; the composite engine and AR
  adapter hooks: [Integrating a Diffusion Model](../contributing/integrating_a_diffusion_model.md#composite-ar-training-adapter).
