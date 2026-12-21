# DAPO

Last updated: 12/18/2026.

The Phase-1 DAPO recipe on the V1 omni trainer is vanilla token-level policy
loss with asymmetric clipping (clip-higher), GRPO advantages, and no KL penalty.
Dynamic sampling (`algorithm.filter_groups.enable`) and the overlong reward
buffer are kept out of this baseline so the token-level policy path can be
validated independently. The registered naive reward manager calls the task's
`choice_reward`; the reward manager name alone does not select the optimization
algorithm.

## Registration

- Loss: `actor_rollout_ref.actor.policy_loss.loss_mode=vanilla` with
  `clip_ratio_low=0.2`, `clip_ratio_high=0.28`, `clip_ratio_c=10.0`; no
  verl-omni loss is registered for it.
- Advantage: `algorithm.adv_estimator=grpo`.
- Reward: `reward.reward_manager.source=register`,
  `reward.reward_manager.name=naive`.

## Configuration

Besides the keys above, the recipe sets `algorithm.filter_groups.enable=false`
and `trainer.project_name=dapo`. Validation runs once before training and every
10 steps with greedy decoding over the full validation split.

The {doc}`Qwen3-Omni Thinker AVQA recipe <../examples/dapo_trainer>` covers the
AVQA-R1-6K converter, the audio extra, and the LoRA launcher; its Thinker LoRA
setup matches the {doc}`GSPO recipe <../examples/gspo_trainer>` baseline.
