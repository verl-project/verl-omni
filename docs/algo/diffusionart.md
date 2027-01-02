# DiffusionART

Last updated: 12/31/2026.

DiffusionART ([paper](https://arxiv.org/abs/2610.12572),
[code](https://github.com/vanzll/DiffusionART),
[project page](https://vanzll.github.io/diffusionart-project/)) is an online RL
method for rectified-flow models that combines the sample efficiency of
forward-process training (DiffusionNFT) with the reverse-process states of
Flow-GRPO, while avoiding the likelihood ratios of the latter and the
forward-reverse consistency force and EMA tuning of the former. Its name stands
for **Aggregation-first Reward Tilting**: every prompt's rewards are aggregated
into one reward-improving direction *before* any state is trained, and that
direction is then applied as a frozen target at every state the ODE rollout
visited.

The implementation in verl-omni was written from the paper's Section 4 and
Appendix C in this repository's conventions. Where the paper leaves details
open (the guidance damping, the $t = 1$ band and variance floor of the drift
proxy, the per-prompt update split, the Flash position RNG) it follows the
authors' code (Apache-2.0), cited in the docstrings; a golden test pins the
guidance and loss to that code.

## Algorithm

One training iteration (paper Algorithm 1):

**1. ODE rollout.** For each prompt $c$ the rollout policy $v_{\text{old}}$
samples $K$ trajectories deterministically. Every visited state $s_t$, the
clean endpoints $x_0^{(i)}$ and the rewards $R_i$ are kept.

**2. Aggregation-first guidance** (Eq. 5). Per prompt,

$$
\mathrm{Cov}(R, x_0 \mid c) = \frac{1}{K}\sum_{i=1}^{K}(R_i - \bar R_c)(x_0^{(i)} - \bar x_{0,c}),
\qquad
G(c) = \frac{\mathrm{Cov}}{\mathrm{RMS}(\mathrm{Cov})}.
$$

The covariance is the first-order change of the endpoint mean under an
exponential reward tilt of the rollout distribution (paper Lemma 2); RMS
normalisation removes the reward scale, so there is no guidance-strength
coefficient to tune. Prompts with constant rewards, a single sample, or an
exactly zero covariance get $G(c) = 0$ and contribute nothing (or, with
`algorithm.art_restore_zero_signal`, train toward $v_{\text{old}}$).

**3. Frozen target.** $v_{\text{tgt}}^{\text{ART}}(s_t) = v_{\text{old}}(s_t) + G(c)$
for every state of prompt $c$. In the paper's convention
$u_t = x_0 - \epsilon$; verl-omni's adapters predict $v = \epsilon - x_0$, so
the target implemented here is $v_{\text{old}}(s_t) - G(c)$.

**4. Two-update restoration** (Sec. 4.2). The rollout batch is split into two
disjoint halves, each holding $K/2$ trajectories of every prompt (the
reference's split since 2026-10-16; `algorithm.art_split_groups_across_updates`),
and one MSE step
$\mathcal{L}(s_t) = w(s_t) \cdot \mathrm{MSE}(v_\theta(s_t), v_{\text{tgt}}^{\text{ART}}(s_t))$
is taken on each. With $d(s_t) = v_\theta(s_t) - v_{\text{old}}(s_t)$ the
second step's descent direction is
$v_{\text{tgt}}^{\text{ART}} - v_\theta = -G(c) - d(s_t)$ in verl-omni's
$v = \epsilon - x_0$ convention ($G(c) - d(s_t)$ in the paper's
$u_t = x_0 - \epsilon$ convention): the same guidance plus a restoration toward
$v_{\text{old}}$ that grows with each state's drift, which replaces the EMA
schedule DiffusionNFT needs for stability.

**5. Trust-region mask** (Sec. 4.3). ODE transitions have no finite KL, so the
paper measures drift through Flow-GRPO's ODE-to-SDE reference transition
$q(\cdot \mid s_t) = \mathcal{N}(\mu(s_t, v), \sigma_{\text{ref}}^2(t) I)$ with
$\mu(s_t, v) = x_t + h[(1 + \nu^2/2)v - \tfrac{\nu^2}{2(1-t)}x_t]$ and
$\sigma_{\text{ref}}^2(t) = \nu^2 \tfrac{t}{1-t} h$ ($h = t - t_{\text{next}}$,
$\nu = 0.8$; at $t = 1$, $\mu = x_t + hv$ and $\sigma_{\text{ref}}^2 = \nu^2$):

$$
m(s_t) = \frac{\lVert\mu(s_t, v_\theta) - \mu(s_t, v_{\text{old}})\rVert_2^2}{2 D \sigma_{\text{ref}}^2(t)},
\qquad
w(s_t) = t \cdot \big[1 - \mathbb{1}\lbrace m(s_t) \ge \delta\rbrace \cdot \mathbb{1}\lbrace\langle d(s_t), G(c) - d(s_t)\rangle > 0\rbrace\big],
$$

with $\delta = 10^{-5}$. An item is masked only when its drift is large
*and* the update would move it further away from $v_{\text{old}}$; inward
corrections are always kept. The factor $t$ emphasises high-noise states.

**6. Pairwise variant** (Sec. 4.4, App. C.3). Each prompt's $K$ endpoints form
$K/2$ random disjoint pairs; winner/loser labels $(1, 0)$, or $(1/2, 1/2)$ for
ties, replace $R_i$ in the covariance. Tie rows get no guidance; when the
batch holds at least one decided pair they act as *restore anchors* and
train toward $v_{\text{old}}$ only.

Because $G(c)$ is a per-prompt covariance normalised to unit RMS, any per-prompt
*positive* affine rescaling of the rewards $R' = aR + b$ with $a > 0$ (group
centring, division by a batch or group standard deviation) leaves it unchanged,
so the update does not depend on verl-omni's advantage-normalisation knobs
($a < 0$ would flip the direction and $a = 0$ gives zero guidance). Only the
*relative* scale of reward components matters when several are summed: the
covariance follows the reward manager's raw weighted sum (no per-component
standardisation, as in DiffusionNFT), so set the reward weights to put the
components on comparable scales.

## How verl-omni Implements DiffusionART

DiffusionART reuses the online direct-preference stack (V1 trainer, LoRA `old`
adapter plumbing) and the NFT engine. Its training adapter hands the engine the
cached rollout states instead of re-noised endpoints.

| Layer | What it does | Code |
|---|---|---|
| Math | `guidance`, `pairwise_labels`, `reference_drift`, `loss_terms` (static helpers on pure tensors). | `DiffusionARTLoss` in `verl_omni/trainer/diffusion/diffusion_algos.py` |
| Rollout adapters | Deterministic rollouts with the `old` adapter that keep every visited fp32 state (`all_latents` with `T + 1` entries): Qwen-Image, and LTX-2.3 text-to-audio-video over the unified `[video \| audio]` tokens, with `video_seq_len` and the applied `cfg_scales`, and MiniMax-H3 text-to-audio-video over the packed `[video \| audio]` rows, with `video_seq_len` and both sigma schedules (`all_segment_timesteps`). | `verl_omni/pipelines/qwen_image_diffusion_art/`, `verl_omni/pipelines/ltx2_diffusion_art/`, `verl_omni/pipelines/minimax_h3_diffusion_art/` |
| Batch preparation | Computes `G(c)` per `uid` from the endpoints and rewards, draws the states to train from the first `T - 1` ODE positions (`algorithm.art_exclude_final_step`, as in the paper's recipes) times `algorithm.timestep_fraction`, or the Flash pair, writes `train_latents`, `train_timesteps`, `train_timesteps_next`, `art_guidance` (+ `art_anchor`), per modality for audio-video latents (+ `train_segment_timesteps`, `train_segment_timesteps_next` when the rollout published one schedule per modality); drops the raw trajectory; reorders rows so every update gets `n / updates` trajectories of every prompt. | `DiffusionARTLoss.prepare_actor_batch` |
| Actor loss | Trust-region-masked frozen-target MSE, `1/\|B\|` average with masked items in the denominator; for audio-video latents the mean of the video and the audio loss. | `DiffusionARTLoss.compute_loss` |
| Training adapter | `prepare_training_inputs` returns the cached state `train_latents[:, s]` at `train_timesteps[:, s]` with `{xt, t_expanded}` as the loss context; `prepare_loss_inputs` supplies `art_guidance`, `sigma_next` and `art_anchor`; `uses_reference_prediction = False`. The LTX-2.3 adapter also passes `video_seq_len` and applies the rollout's per-modality CFG. The MiniMax-H3 adapter passes `video_seq_len` and each modality's flow times (`art_segment_times`) and gives the audio rows their own timestep. | `QwenImageDiffusionART` in `verl_omni/pipelines/qwen_image_diffusion_art/diffusers_training_adapter.py`, `LTX23DiffusionART` in `verl_omni/pipelines/ltx2_diffusion_art/diffusers_training_adapter.py`, `MiniMaxH3DiffusionART` in `verl_omni/pipelines/minimax_h3_diffusion_art/diffusers_training_adapter.py` |
| FSDP engine | `diffusion_nft_model`: `old`-adapter and current velocities at the state the adapter returns; the adapter-disabled reference forward is skipped for adapters with `uses_reference_prediction = False`. | `NFTDiffusersFSDPEngine` in `verl_omni/workers/engine/fsdp/diffusers_impl.py` |
| Golden test | Guidance, loss, masks and gradient reproduce the authors' `art_scalar_covariance` / `art_loss` (vanzll/DiffusionART @ `8652c8a`) to fp32 round-off on a stored fixture. | `tests/trainer/diffusion/test_diffusionart_golden_on_cpu.py` |

The old-policy velocity $v_{\text{old}}(s_t)$ is recomputed by the actor's `old`
LoRA adapter at the cached state rather than cached from the vLLM-Omni rollout,
so it equals the rollout prediction up to the numerical difference between the
two execution backends *provided the training forward applies the same CFG as
the rollout*; the trainer rejects configs whose `model.pipeline` and
`rollout.pipeline` guidance scales differ (LTX-2.3 takes its per-modality
scales from the rollout instead, see *Audio-video latents* below). The
trainer also requires `model.algorithm=diffusion_art`,
`model.model_type=diffusion_nft_model`, the hard-copied `old`
adapter (`old_policy_decay_schedule=copy`, update interval 1), `ppo_epochs=1`,
`rollout.n >= 2` (even for the pairwise variant, and divisible by the number of
updates with `art_split_groups_across_updates`, which also needs
`actor.shuffle=false`), an ODE rollout (`rollout.algo.noise_level=0.0`, no
`calculate_log_probs`, no SDE window), no KL term and no
`algorithm.paired_preference`. It runs on the V1 trainer only
(`trainer.use_v1=true`, `verl_omni.trainer.main_diffusion_v1`), with
`trainer.v1.sampler.drop_incomplete_groups=true` and without
`trainer_mode=separate_async`. A config therefore cannot silently stop being
DiffusionART. The two updates per rollout are realised by
`actor_rollout_ref.actor.ppo_mini_batch_size = data.train_batch_size / 2`;
other splits log a warning (the paper's one-update ablation uses a single
mini batch). The `old` adapter is refreshed with
`algorithm.old_policy_decay_schedule=copy` after every step, matching the
paper's on-policy, EMA-free setting.

### Audio-video latents (LTX-2.3)

LTX-2.3 denoises video and audio as one token sequence `[video | audio]`; the
rollout adapter publishes the split position as `video_seq_len`. Steps 2 to 5
of the algorithm are then applied to each modality
$m \in \lbrace\text{video}, \text{audio}\rbrace$ separately:

$$
G_m(c) = \frac{\mathrm{Cov}(R_m, x_{0,m} \mid c)}{\mathrm{RMS}(\mathrm{Cov}(R_m, x_{0,m} \mid c))},
\qquad
R_m = \sum_k w_{k,m} A_k .
$$

$A_k$ is the score of reward function $k$, centred per prompt and scaled as
`algorithm.norm_adv_by_std_in_grpo` / `algorithm.global_std` ask (OmniNFT's
component normalisation), and $w_{k,m}$ is
`reward.reward_functions.<k>.routing_weights.<m>`. Each modality has its own
unit-RMS guidance, its own drift score and mask over its own tokens (the flow
time $t$ is shared) and its own restore anchors, and the loss is the mean of
the video and the audio loss. A prompt whose video rewards are constant
therefore still trains its audio tokens.

The scores are the `reward/<name>` values that
`reward.aggregation=weighted_sum` attaches to the batch
(`preserve_components` is reserved for OmniNFT); the summed scalar reward is
only logged. Every reward function must declare `routing_weights` and each
modality must receive at least one reward. This is checked at start-up when
any function declares `routing_weights`, and at the first batch otherwise.

The training forward reproduces classifier-free guidance only. The rollout
adapter publishes the per-modality CFG scales it applied (`cfg_scales`) with
every trajectory, and the training forward applies exactly those in
clean-sample space, so `actor_rollout_ref.model.pipeline` needs no LTX
guidance field. As in the sampler, the negative pass swaps the text context
only of a modality whose scale is not 1. Set the two scales with
`video_cfg_scale` and `audio_cfg_scale` and leave `guidance_scale` unset: the
sampler applies an explicit `guidance_scale` to both modalities, so the rollout
adapter rejects one that differs from either. STG, modality and rescale
guidance are off in a DiffusionART rollout unless the request sets them (the
LTX-2.3 sampler's own defaults are STG 1, modality 3, rescale 0.7). A rollout
that did use them still samples,
which is what `rollout.val_kwargs.pipeline` is for, but carries no
`cfg_scales`, so training on it stops with an explicit error instead of a
wrong $v_{\text{old}}$. Only text-to-audio-video is supported; the rollout
adapter rejects first-frame conditioning.

Every metric below is emitted once per modality as `actor/video/<name>` and
`actor/audio/<name>`, together with `actor/<modality>/policy_loss`;
`actor/policy_loss` is the mean of the two.

### Per-modality flow times (MiniMax-H3)

MiniMax-H3 also denoises one packed `[video | audio]` sequence and is trained
per modality exactly as above (routed rewards, unit-RMS guidance, mask and
anchors per modality, mean of the two losses). Unlike LTX-2.3 it denoises the
two modalities on different sigma grids: the same base schedule is shifted by
`12` for video and by `3` for audio, so at one ODE position the video tokens
and the audio tokens sit at different flow times.

The rollout adapter runs the official Euler sampler unchanged, records the
`T + 1` states it visits and publishes both schedules as
`all_segment_timesteps` (`T x 2`) next to `video_seq_len`; `all_timesteps` is
the video schedule. Batch preparation gathers the two schedules at the trained
positions. The training forward then gives the audio rows the audio timestep of
the cached state, and the loss uses each modality's own flow time and next flow
time in the weight $w(s_t)$, the drift score, the mask and the
`t_high / t_mid / t_low` buckets. The video schedule alone selects the trained
positions (`art_exclude_final_step`, `timestep_fraction`, the Flash pair).
Without `all_segment_timesteps` nothing changes for single-latent models and
LTX-2.3.

The H3 sampler applies no classifier-free guidance, so the training forward is
a single pass and needs no guidance field. A rollout request records every
state when `rollout.algo.sde_window_size` is unset, which the trainer requires
for training, and none when it is `0`. The recipe sets
`rollout.val_kwargs.algo.sde_window_size=0` because validation samples 40 steps
at a higher resolution and is never trained on; training on such a rollout
stops with an explicit error. Only text-to-audio-video with the Euler sampler
and one denoising pass per request is supported; first/last-frame and reference
conditioning, other samplers and latent refine are rejected when a trajectory
is recorded.

### Differences from the reference implementation

- The reference caches $v_{\text{old}}(s_t)$ during rollout; here it is
  recomputed with the `old` adapter on the training side (see above).
- When no row of a rollout has guidance (every group has constant rewards) the
  reference skips the update; here the optimizer still steps, so AdamW momentum
  and weight decay (and any restore anchors) still move the adapter.
- The guidance damping of near-zero reward-endpoint correlations follows the
  reference's covariance step; the reference's loss then re-normalises the
  direction to unit RMS, so the two differ only for groups whose reward-scaled
  covariance has RMS below `1e-5`.
- Only the paper's configuration is implemented: the $t$-weighted velocity loss
  (the reference's `velocity_linear_sigma`) with the reference-SDE drift mask
  (Eq. 7). The reference's other loss spaces, its raw-MSE mask metric and its
  mask on/off switch are not exposed.
- Adapter pairs are registered for Qwen-Image and for LTX-2.3 and MiniMax-H3
  text-to-audio-video. The per-modality guidance and reward routing for
  audio-video latents build on OmniNFT's `routing_weights` in this repository,
  and the per-modality flow times of MiniMax-H3 follow its sampler's two sigma
  schedules; neither was compared with the reference's audio-video code.
- The paper selects a per-trajectory random subset of ODE positions; here
  `algorithm.timestep_fraction < 1` subsamples the visited states per row with
  DiffusionNFT's permutation helper, reseeded every rollout with
  `data_loader_seed + global_steps` so each rollout batch trains a fresh subset
  (DiffusionNFT itself reseeds with the fixed `data_loader_seed`, which repeats
  the same subset each step). `art_exclude_final_step` (default `true`) drops the
  last position as the paper's recipes do. With `timestep_fraction = 1.0` (all
  recipes here) every kept position is trained and the seed is irrelevant.

## Configuration

DiffusionART trains LoRA adapters only (`actor_rollout_ref.model.lora_rank > 0`).

```bash
actor_rollout_ref.model.algorithm=diffusion_art
actor_rollout_ref.model.model_type=diffusion_nft_model
actor_rollout_ref.actor.diffusion_loss.loss_mode=diffusion_art
algorithm.trainer_type=direct_preference
algorithm.sample_source=online
algorithm.old_policy_decay_schedule=copy
actor_rollout_ref.model.policy_state_adapters='["default","old"]'
actor_rollout_ref.rollout.rollout_adapter=old
actor_rollout_ref.rollout.calculate_log_probs=False
actor_rollout_ref.rollout.algo.noise_level=0.0
actor_rollout_ref.actor.use_kl_loss=False
trainer.use_v1=True                              # V1 trainer (main_diffusion_v1) only
trainer.v1.sampler.drop_incomplete_groups=True
```

### Core Parameters

- `actor_rollout_ref.actor.diffusion_loss.art_guidance_gain`: multiplier on the
  unit-RMS guidance. Default `1.0` (paper).
- `actor_rollout_ref.actor.diffusion_loss.art_mask_threshold`: $\delta$. Default
  `1e-5`.
- `actor_rollout_ref.actor.diffusion_loss.art_reference_noise_level`: $\nu$.
  Default `0.8`.
- `algorithm.art_pairwise_reward`: DiffusionART-Pairwise labels instead of
  scalar rewards.
- `algorithm.art_exclude_final_step`: drop the last ODE position from the
  trainable pool. Default `true`.
- `algorithm.timestep_fraction`: fraction of visited states trained per rollout.
- `algorithm.art_split_groups_across_updates`: give every optimizer update
  $K/\text{updates}$ trajectories of every prompt instead of all $K$ of half the
  prompts. Default `true`, as in the reference since 2026-10-16. Needs
  `rollout.n` divisible by the number of updates and
  `actor_rollout_ref.actor.shuffle=false`; the guidance still uses the full group.
- `algorithm.art_restore_zero_signal`: in scalar mode, rows of constant-reward
  (zero-guidance) prompts train toward $v_{\text{old}}$ instead of contributing
  zero. Default `false`; the LTX-2.3 recipe sets `true`. The
  reference enables it in its HunyuanVideo and Wan paper recipes; its image
  recipes reject it and its MiniMax-H3 backend has no restoration anchors.
- `algorithm.art_timestep_selection`: `configured` (default; the pool above times
  `timestep_fraction`) or `high_noise` (DiffusionART-Flash, below).

### DiffusionART-Flash

`algorithm.art_timestep_selection=high_noise` trains only two of the first four
ODE positions of each rollout, in chronological order, instead of every kept
position. One pair is drawn per rollout from `data_loader_seed` and
`global_steps` with the reference's private RNG
(`diffusionart/high_noise/v1:<seed>:<attempt>`), so every row, rank and update
uses the same pair and a resumed run redraws the same pairs. verl-omni's
counter is the rollout's weight version (`global_steps` stamped by the rollout
strategy, or `min_global_steps` from the V1 agent loop), so the sequence of pairs is not
index-aligned with the reference's one-based attempt counter.
Generation is unchanged: the full schedule is still rolled out and each chosen
position keeps its own next sigma in the mask and the weight. The reference
reports comparable quality to all-position training at a fraction of the update
cost; that claim has not been reproduced in verl-omni. Requires
`timestep_fraction = 1.0` and at least four eligible positions.

### Metrics to watch

| Metric | Meaning | Healthy pattern |
|---|---|---|
| `actor/policy_loss` | Masked `1/\|B\|` average of $w(s_t) \cdot \mathrm{MSE}$. | On the first update of a rollout (zero drift) each kept item contributes $t \cdot \text{gain}^2$ and masked or inactive items contribute 0; lower on the second. A sustained rise means $v_\theta$ is drifting away from the frozen targets. |
| `actor/unmasked_loss` | Same MSE before masking, over active items. | Tracks `policy_loss`; a widening gap means the mask is removing many items. |
| `actor/active_frac` | Fraction of items whose prompt has non-zero guidance. | Near 1. A drop means many prompts have constant rewards (saturated or broken reward). |
| `actor/mask_frac` | Fraction of active items zeroed by the trust region. | Near 0 on the first update, small on the second. Values approaching 1 mean the policy moved too far in one rollout: lower the learning rate before touching `art_mask_threshold`. |
| `actor/outward_frac` | Fraction of active items whose displacement points along the descent direction. | Moderate; it is the mask's trigger condition before the drift threshold is applied. |
| `actor/anchor_frac` | Rows restored toward $v_{\text{old}}$: pairwise ties, or constant-reward groups with `art_restore_zero_signal`. | Pairwise: falls as the policy separates pairs. Scalar: near 0 (the inactive-group fraction). |
| `actor/old_deviate` | $\mathrm{mean}(d^2)$, the squared drift from $v_{\text{old}}$. | Zero on the first update (up to backend numerics), small and stable on the second. |
| `actor/movement_score` | Mean $m(s_t)$, the reference-SDE KL proxy compared with `art_mask_threshold`. | Well below $10^{-5}$ on the first update. |
| `actor/guidance_rms` | RMS of the guidance over items. | 1 when every prompt is active (`active_frac` otherwise). |
| `actor/movement_score_{t_high,t_mid,t_low}`, `actor/mask_frac_{t_high,t_mid,t_low}`, `actor/n_items_{t_high,t_mid,t_low}` | Drift proxy and mask rate for active states with $t \ge 2/3$, $1/3 \le t < 2/3$, $t < 1/3$, with the number of items averaged; always emitted (0 for an empty bucket) because the dp aggregation needs identical key sets across micro batches and ranks. | Shows where along the trajectory the trust region bites; weight by `n_items_*` when averaging across steps. |

Per-component reward means are logged by the trainer as
`critic/reward/<name>/mean`.

## Reference Examples

[`examples/diffusionart_trainer/qwen_image/run_qwen_image_ocr_lora.sh`](https://github.com/verl-project/verl-omni/blob/main/examples/diffusionart_trainer/qwen_image/run_qwen_image_ocr_lora.sh)
post-trains `Qwen/Qwen-Image` with LoRA on the OCR task using
`Qwen/Qwen3-VL-8B-Instruct` as the reward model, with the same data, reward and
LoRA settings as the DiffusionNFT Qwen-Image recipe. See the
[example README](https://github.com/verl-project/verl-omni/blob/main/examples/diffusionart_trainer/README.md).

[`examples/diffusionart_trainer/ltx2/run_ltx2_3_t2av_lora.sh`](https://github.com/verl-project/verl-omni/blob/main/examples/diffusionart_trainer/ltx2/run_ltx2_3_t2av_lora.sh)
post-trains LTX-2.3 text-to-audio-video with LoRA on the OmniNFT LTX-2.3
recipe's data, five rewards, routing weights, LoRA and sampler settings,
changing only what the algorithm requires.

[`examples/diffusionart_trainer/minimax_h3/run_minimax_h3_t2va_lora.sh`](https://github.com/verl-project/verl-omni/blob/main/examples/diffusionart_trainer/minimax_h3/run_minimax_h3_t2va_lora.sh)
post-trains MiniMax-H3 text-to-audio-video with LoRA on the DiffusionNFT
MiniMax-H3 recipe's data, LoRA and sampler settings, with the five rewards and
routing weights of the LTX-2.3 recipe instead of CLAP and ImageBind: an earlier
implementation drove the CLAP + ImageBind score up with near-black, static
video (numbers in the
[example README](https://github.com/verl-project/verl-omni/blob/main/examples/diffusionart_trainer/README.md#why-not-clap-and-imagebind)).

## Validation status

CPU math tests plus golden equivalence to the authors' code
(`tests/trainer/diffusion/test_diffusionart_*_on_cpu.py`; fixture generated from
vanzll/DiffusionART @ `8652c8a`). The reference's `src/visual_rl/algorithms/`
code was unchanged from that commit through `b51e6ec` (2026-10-30), the last
reference commit compared; later reference commits have not been compared. The
GPU smoke entry (tiny Qwen-Image, 4 steps, on the NFT engine) passed in this
repository's GPU smoke CI on 2026-12-16 on the current vLLM-Omni pin.

The LTX-2.3 adapters, the per-modality loss and the recipe are covered by CPU
tests (`tests/pipelines/test_ltx2_diffusion_art_*_on_cpu.py`, including a
test that composes and validates the launcher's exact arguments) and by runs
on one 8×H200 node. Two short runs on 2026-12-18 (two training steps at 8
prompts × 8 samples, and validation before training plus one training step of
the recipe as shipped: 2048 s for the step, about 40 GB per GPU during the
actor update, 62 GB peak during the rollout) show that the path works and what
a step costs.

One run of the recipe's 150 steps (2026-12-22 to 2026-12-29; 30 steps, then
continued from the step-30 checkpoint) was scored on 96 prompts drawn at random
from the training-file rows that the recipe does not read in its 150 steps:

![Rewards of the LTX-2.3 DiffusionART recipe on 96 unseen prompts over its 150 steps](https://github.com/user-attachments/assets/6a18c0dd-51b1-4a85-8e2c-4300bdb8f315)

The combined reward goes from 10.33 for the base model to 13.55 at step 30 and
14.79 at step 150. The mean per-prompt change from the base model is +3.22 at
step 30 (95% bootstrap interval +2.81 to +3.63) and +4.46 at step 150 (+3.84 to
+5.07); step 150 against step 30 is +1.24 (+0.74 to +1.76). At step 150, 88 of
the 96 prompts are above the base model (93 at step 30). Each panel starts at
zero on its own scale; a bar is the 95% interval of the change from step 0.

The validation that the recipe itself runs uses 16 prompts:

![Validation rewards of the LTX-2.3 DiffusionART recipe over its 150 steps](https://github.com/user-attachments/assets/50ba1b94-32ad-4c7d-ac52-c28cde849c4e)

It goes from 9.26 to 12.90 at step 30 and 13.97 at step 150 (highest 14.34 at
step 140). From step 60 on it stays between 13.45 and 14.34: 16 prompts are too
few to show the slow rise that the 96 prompts show.

Limits of this evidence: one run, one sample per prompt, and 150 steps (the
recipe's default, about a quarter of one pass over the training file). Most of
the gain is on the video rewards (on the 96 prompts HPSv3 7.21 → 10.91,
VideoAlign 1.29 → 1.75). Of the audio rewards, DeSync (0.76 → 0.97) and
AudioBox (0.355 → 0.415) rise, mostly after step 30; CLAP stays close to the
base model (0.71 → 0.74). The 96 prompts are unseen rows of the same caption
file, not a different distribution.

There is no GPU smoke entry for LTX-2.3 because the
repository has no tiny-random LTX-2.3 checkpoint builder. LTX-2.3 comparison
runs made in October 2026 used an earlier implementation and predate the
per-prompt update split, the zero-signal restoration, the neutral STG default
and the move to the NFT engine, so they do not validate this code.

The MiniMax-H3 adapters, the per-modality flow times and the recipe are covered
by CPU tests (`tests/pipelines/test_minimax_h3_diffusion_art_*_on_cpu.py`,
including the NFT engine path on a toy transformer, tests that bind the
arguments of the recorded sampling pass to the installed vLLM-Omni signatures
and compare them with those of the official pass, and a test that composes and
validates the launcher's exact arguments), by a
GPU smoke entry on the tiny-random checkpoint
(`tests/special_e2e/run_diffusionart_minimax_h3.sh`, passed on 4 and on 8 H200
GPUs on 2026-12-18) and by two short runs with the real checkpoint on one
8×H200 node on 2026-12-18: two training steps at 8 prompts × 8 samples, and
validation before training plus one training step of the recipe as shipped
(512 clips: 2717 s for the step, about 62 GB per GPU during the actor update,
76 GB peak during the rollout). These runs show that the path works and what a
step costs; they are too short to show that rewards improve, and they predate
the vLLM-Omni and verl pin upgrades of late December 2026 (not repeated on the
new pins). The recipe's learning rate is the DiffusionNFT recipe's and is not
tuned for DiffusionART.
MiniMax-H3 runs made in October 2026 used an earlier
implementation (one scalar reward for both modalities, the legacy trainer) and
do not validate this code.

No convergence claim is made here.
