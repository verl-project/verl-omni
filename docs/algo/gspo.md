# GSPO

Last updated: 12/18/2026.

GSPO ([paper](https://arxiv.org/abs/2507.18071)) is a policy-gradient objective
for autoregressive models that scores each sampled sequence with one
sequence-level importance ratio instead of a per-token one. In verl-omni it is
selected through the omni trainer's `actor_rollout_ref.actor.policy_loss.loss_mode=gspo`; advantages
stay GRPO's. The loss aggregation interacts strongly with `rollout.n`:
`seq-mean-token-mean` normalizes each sequence's loss by its own length, so a
heavy-tailed response-length distribution (speech codecs, long reasoning traces)
cannot let the longest samples dominate the gradient.

## Registration

- Loss: `actor_rollout_ref.actor.policy_loss.loss_mode=gspo` → verl's
  `compute_policy_loss_gspo`; no verl-omni loss is registered for it.
- Advantage: `algorithm.adv_estimator=grpo`.

## Configuration

- `actor_rollout_ref.actor.policy_loss.loss_mode=gspo`,
  `actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-mean`,
  `actor_rollout_ref.actor.use_kl_loss=false`, `algorithm.adv_estimator=grpo`.

The {doc}`Qwen3-Omni Thinker recipe <../examples/gspo_trainer>` covers the
text, image, audio and video data converters, the GPU and NPU launchers, the
Megatron separate-async recipes, and the measured `loss_agg_mode` comparison.
