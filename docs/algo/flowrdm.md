# FlowRDM

Last updated: 01/01/2027

FlowRDM (*Flow Model Post-Training as Representation Distribution Matching*,
[paper](https://arxiv.org/abs/2612.16508),
[code](https://github.com/vita-epfl/FlowRDM)) is an online post-training
method for flow-matching models with black-box, non-differentiable rewards.
Instead of weighting samples independently or shifting an entire prompt group
along one mean covariance vector ([DiffusionART](diffusionart.md)), FlowRDM
matches each prompt's sampled group to its reward-reweighted empirical target
distribution in a fixed representation space via the maximum mean discrepancy
(MMD) witness gradient. Samples within a group interact locally through the
kernel, allowing multiple high-reward modes to guide nearby samples without
reward gradients, sampler likelihood ratios, EMA decay schedules, or a
reference-KL penalty.

## Algorithm

One training round (paper Section 3 and Algorithm 1):

**1. Group rollout.** For each prompt $c$, the rollout policy $v_{\text{old}}$
draws $K$ trajectories (`actor_rollout_ref.rollout.n`) with stochastic
exploration (`actor_rollout_ref.rollout.algo.noise_level = 0.7` on
SD3.5-Medium), keeping the visited states $s_t = (x_t, t)$, clean endpoints
$x_0^{(k)}$, and scalar rewards $r_k = r(x_0^{(k)}, c)$.

**2. Centered reward weights** (Sec. 3.3, App. C). Prompts whose $K$ rewards are
all equal carry zero distributional tilt and are marked inactive ($g_i = 0$).
For active prompts, rewards are centered by the group mean $\bar r_c$ and
normalized by the group mean absolute deviation
$s_c = \frac{1}{K}\sum_{k=1}^{K} |r_k - \bar r_c|$:

$$
\alpha_k = \frac{r_k - \bar r_c}{(K - 1)\, s_c},
\qquad
\sum_{k=1}^{K} \alpha_k = 0.
$$

**3. Representation and MMD witness gradient** (Secs. 3.3–3.4). Each clean
endpoint is embedded into one or more fixed feature entries
$f_k^{(m)} = \phi_m(x_0^{(k)})$. Within each group, descending the squared MMD
between the empirical group and its reward-tilted target moves sample $i$ along
the witness gradient:

$$
d_i^{(m)} = \sum_{k=1}^{K} \alpha_k \, \nabla_1 \kappa\!\left(f_i^{(m)}, f_k^{(m)}\right).
$$

- **Gaussian kernel (`flowrdm_kernel=gaussian`)**:
  $\kappa(u, v) = \exp\!\left(-\lVert u - v \rVert_2^2 / (2\sigma_m^2)\right)$,
  so $\nabla_1 \kappa(f_i, f_k) = \kappa(f_i, f_k)\,(f_k - f_i)/\sigma_m^2$.
  Unless overridden by `flowrdm_fixed_bandwidths`, each entry's bandwidth
  $\sigma_m$ is set from the first actor mini-batch with an active prompt
  group across all data-parallel ranks. It equals
  `flowrdm_bandwidth_multiplier` times the median pairwise within-group
  Euclidean feature distance in that mini-batch. Later mini-batches, including
  those from the same rollout, reuse the estimate. Resuming with optimizer
  state restores the bandwidths. If the checkpoint lacks an estimate,
  estimation waits for the next active mini-batch.
- **Linear kernel (`flowrdm_kernel=linear`)**:
  $\kappa(u, v) = \langle u, v \rangle$, giving the shared group direction
  $d_i^{(m)} = \sum_{k=1}^{K} \alpha_k f_k^{(m)}$. Combined with the identity
  representation (`flowrdm_representation_mode=latent`), every sample in a
  group receives the reward-endpoint covariance direction of DiffusionART
  (paper Proposition 1).

**4. Vector-Jacobian pull-back and group RMS normalization** (Sec. 3.4, Eq. 5).
Feature-space directions are pulled back to clean-latent space through the
differentiable representation map:

$$
g_i = J_\phi\!\left(x_0^{(i)}\right)^{\!\top} d_i.
$$

The frozen DiT forward and backward run in the actor's
`fsdp_config.mixed_precision.param_dtype` (`bf16` by default). Features, the
objective and $g_i$ are fp32.

On SD3.5-Medium (`flowrdm_representation_mode=dit_text_latent`), $\phi$ mirrors
the reference SD3.5 recipe: three LayerNorm-normalized CLIP text-stream hidden
states (first 77 prompt tokens) of the frozen base MMDiT (LoRA adapters
disabled) at transformer blocks `6`, `8`, and `12` evaluated on $x_0$ re-noised
with batch-shared deterministic Gaussian noise to flow noise levels `0.65`,
`0.50`, and `0.80` (`text_b6_s65`, `text_b8_s50`, `text_b12_s80`), plus the
flattened clean latent (`latent`). FlowRDM sums the DiT pull-backs across noise
levels in chunks (`flowrdm_pull_back_chunk`). It normalizes the summed text
direction and the latent direction separately to unit group RMS, combines
them with weights $3$ and $1$, respectively, and rescales the result to unit
RMS across the $K$ samples of each active group.

**5. Two-update trust-region velocity regression** (Sec. 3.5, Eq. 7). At each
visited trajectory state $s_t$ of sample $i$, the actor regresses its current
velocity prediction $v_\theta(s_t)$ toward the frozen per-sample target
$v_{\text{old}}(s_t) - \eta \, g_i$ (in verl-omni's $v = \epsilon - x_0$
convention, with step size $\eta =$ `flowrdm_step_size`), weighted by flow time
$t$ and gated by DiffusionART's reference-SDE outward-drift trust-region mask
$w(s_t)$:

$$
\mathcal{L}(s_t) = t \cdot w(s_t) \cdot \mathrm{MSE}\!\left(v_\theta(s_t),\, v_{\text{old}}(s_t) - \eta \, g_i\right).
$$

Splitting each rollout batch into two disjoint mini-batches
(`ppo_mini_batch_size = data.train_batch_size / 2`) applies the second-step
restoration toward $v_{\text{old}}$ on states that drifted during the first
optimizer step, after which `default` is hard-copied into `old`
(`algorithm.old_policy_decay_schedule=copy`).

## How verl-omni Implements FlowRDM

FlowRDM plugs into the online direct-preference V1 trainer and
`NFTDiffusersFSDPEngine` without adding a trainer or engine class.

| Layer | Responsibility | Code |
|---|---|---|
| Config | Validated `flowrdm_*` fields on `DiffusionLossConfig`. | `verl_omni/workers/config/diffusion/actor.py` |
| Loss & math | Centered MAD weights, median-heuristic bandwidth estimation/freezing, Gaussian and linear MMD witness gradients, group RMS normalization, update-window ordering, and trust-region-masked velocity MSE. | `FlowRDMLoss` in `verl_omni/trainer/diffusion/diffusion_algos.py` |
| Rollout adapter | Stochastic full-trajectory SD3.5 rollout (`all_latents` with $T + 1$ fp32 states and `all_timesteps`) under the `old` LoRA adapter without log-prob computation. | `StableDiffusion3FlowRDMPipeline` in `verl_omni/pipelines/sd3_flow_rdm/vllm_omni_rollout_adapter.py` |
| Training adapter | Frozen base SD3 MMDiT CLIP text-stream extraction (blocks 6, 8, 12 at noise levels 0.65, 0.50, 0.80), chunked VJP pull-back (`flowrdm_feature_chunk`, `flowrdm_pull_back_chunk`), cross-rank group gathering, and cached-state velocity preparation. | `StableDiffusion3FlowRDM` in `verl_omni/pipelines/sd3_flow_rdm/diffusers_training_adapter.py` |
| FSDP engine hook | Delegates `NFTDiffusersFSDPEngine.forward_backward_batch` to `DiffusionModelBase.forward_backward_batch` before falling back to `_run_forward_backward_batch` when an adapter returns `None`. | `NFTDiffusersFSDPEngine` in `verl_omni/workers/engine/fsdp/diffusers_impl.py` |

When `flowrdm_representation_mode=latent`, per-sample directions depend only on
clean endpoints and rewards and require no DiT feature forward. When
`flowrdm_representation_mode=dit_text_latent`, the frozen base DiT resides on
the FSDP2 actor workers, so `StableDiffusion3FlowRDM.forward_backward_batch`
disables LoRA adapters to compute chunked features and VJP pull-backs on the
device, all-gathers group features across data-parallel ranks when needed,
freezes Gaussian bandwidths on the first active mini-batch, populates per-sample guidance, and
then runs the standard `NFTDiffusersFSDPEngine` micro-batch/timestep loop.

`FlowRDMLoss.validate_trainer_config` enforces the invariants required for the
update to stay faithful at startup:

- `trainer.use_v1=True` (`verl_omni.trainer.main_diffusion_v1`),
  `trainer.v1.trainer_mode=sync`, and
  `trainer.v1.sampler.drop_incomplete_groups=True`.
- `actor_rollout_ref.model.algorithm=flow_rdm`,
  `actor_rollout_ref.model.model_type=diffusion_nft_model`,
  `actor_rollout_ref.model.lora_rank > 0`,
  `actor_rollout_ref.model.lora.merge=False`,
  `policy_state_adapters` containing `"old"`, and
  `actor_rollout_ref.rollout.rollout_adapter=old`.
- `actor_rollout_ref.actor.strategy=fsdp2`. The config default `fsdp` is rejected:
  FSDP1's backward hooks do not support the feature VJP.
- `algorithm.timestep_fraction=1.0`,
  `algorithm.old_policy_decay_schedule=copy`, `old_policy_update_interval=1`,
  `actor_rollout_ref.actor.ppo_epochs=1`, `actor.shuffle=False`,
  `actor.use_kl_loss=False`, and `algorithm.paired_preference=False`.
- `actor_rollout_ref.rollout.n >= 2`, `data.train_batch_size` divisible by
  `actor_rollout_ref.actor.ppo_mini_batch_size` (each update window keeps
  whole prompt groups), `rollout.calculate_log_probs=False`, and
  `rollout.algo.sde_window_size=null` / `sde_window_range=null`.
- Matching `model.pipeline` and `rollout.pipeline` guidance scales so
  $v_{\text{old}}$ recomputed on the actor matches the rollout policy.
- `(ppo_mini_batch_size * rollout.n) % dp_size == 0` and
  `((ppo_mini_batch_size * rollout.n) // dp_size) % ppo_micro_batch_size_per_gpu == 0`.
- The default `dit_text_latent` mode also requires
  `actor_rollout_ref.actor.fsdp_config.ulysses_sequence_parallel_size=1`.
  The `latent` mode skips text extraction and has no such restriction.

## Configuration

These overrides use the batch layout of the SD3.5 LoRA recipe with two actor GPUs.
The launch script also sets model, data and reward paths.

```bash
trainer.n_gpus_per_node=2
data.train_batch_size=8
actor_rollout_ref.actor.ppo_mini_batch_size=4
actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4
actor_rollout_ref.actor.strategy=fsdp2
actor_rollout_ref.actor.fsdp_config.ulysses_sequence_parallel_size=1
actor_rollout_ref.rollout.n=16
actor_rollout_ref.rollout.pipeline.guidance_scale=1.0
actor_rollout_ref.model.lora_rank=32
actor_rollout_ref.model.algorithm=flow_rdm
actor_rollout_ref.model.model_type=diffusion_nft_model
actor_rollout_ref.actor.diffusion_loss.loss_mode=flow_rdm
actor_rollout_ref.actor.diffusion_loss.flowrdm_kernel=gaussian
actor_rollout_ref.actor.diffusion_loss.flowrdm_bandwidth_multiplier=0.5
actor_rollout_ref.actor.diffusion_loss.flowrdm_step_size=1.0
actor_rollout_ref.actor.diffusion_loss.flowrdm_representation_mode=dit_text_latent
actor_rollout_ref.model.policy_state_adapters='["default","old"]'
actor_rollout_ref.rollout.rollout_adapter=old
actor_rollout_ref.rollout.calculate_log_probs=False
actor_rollout_ref.rollout.algo.noise_level=0.7
actor_rollout_ref.rollout.algo.sde_window_size=null
actor_rollout_ref.rollout.algo.sde_window_range=null
actor_rollout_ref.actor.ppo_epochs=1
actor_rollout_ref.actor.shuffle=False
actor_rollout_ref.actor.use_kl_loss=False
algorithm.trainer_type=direct_preference
algorithm.sample_source=online
algorithm.old_policy_decay_schedule=copy
algorithm.old_policy_update_interval=1
trainer.use_v1=True
trainer.v1.trainer_mode=sync
trainer.v1.sampler.drop_incomplete_groups=True
```

### `diffusion_loss` Parameters

| Parameter | Type | Default | Description |
|---|---|---|---|
| `flowrdm_kernel` | `str` | `"gaussian"` | MMD kernel type (`"gaussian"` or `"linear"`). |
| `flowrdm_bandwidth_multiplier` | `float` | `0.5` | Positive multiplier applied to the median within-group Euclidean distance when estimating and freezing Gaussian bandwidths on the first active actor mini-batch. |
| `flowrdm_step_size` | `float` | `1.0` | Positive step size $\eta$ multiplying the unit-RMS per-sample direction $g_i$ in the shifted velocity target $v_{\text{old}} - \eta \, g_i$. |
| `flowrdm_representation_mode` | `str` | `"dit_text_latent"` | Feature representation $\phi(x_0)$: `"dit_text_latent"` (frozen base DiT CLIP text hidden states + clean latent) or `"latent"` (clean latent only). |
| `flowrdm_feature_chunk` | `int` | `8` | Micro-chunk size ($\ge 1$) for no-grad frozen DiT feature extraction forwards. |
| `flowrdm_pull_back_chunk` | `int` | `4` | Micro-chunk size ($\ge 1$) for frozen DiT forward + vector-Jacobian pull-back passes. |
| `flowrdm_fixed_bandwidths` | `dict[str, float] \| None` | `None` | Optional non-empty mapping from active representation entry keys (`"latent"` for `latent` mode; `"latent"`, `"text_b6_s65"`, `"text_b8_s50"`, `"text_b12_s80"` for SD3 `dit_text_latent` mode) to fixed positive Gaussian bandwidths. When set, all active representation keys must be supplied, bypassing automatic median estimation. |
| `art_mask_threshold` | `float` | `1e-5` | Drift threshold $\delta$ above which outward velocity updates are masked. |
| `art_reference_noise_level` | `float` | `0.8` | Noise level $\nu$ of the reference SDE used by the outward-drift proxy. |

## Known Limitations and Follow-Ups

- **Model coverage**: Only SD3 / SD3.5 (`StableDiffusion3Pipeline`) registers a
  `flow_rdm` rollout and training adapter pair in this release. Extending
  FlowRDM to additional backbones (such as FLUX.1-dev with per-entry VJP
  normalization, Qwen-Image, Wan2.2, or Cosmos3) requires registering
  backbone-specific representation extractors in dedicated pipeline packages.
- **LoRA and V1 synchronous execution**: Frozen base DiT feature extraction and
  $v_{\text{old}}$ recomputation rely on toggling LoRA adapters on
  `NFTDiffusersFSDPEngine` over complete on-policy groups, so full-parameter
  non-LoRA training and asynchronous V1 trainer modes (`colocate_async` and
  `separate_async`, which do not support `drop_incomplete_groups=True` and can
  buffer trajectories from stale `old` policy weights) are rejected at startup;
  `trainer.v1.trainer_mode` must be `sync`.
- **Extended design-space options**: Cross-round unequal-reward group selection,
  regularized witness weights $(K / K_g + \lambda I)^{-1}\alpha$ for video
  groups, drifting-field targets, and FLUX mean-token KL regularization from the
  paper's broader study are not currently exposed and remain follow-up
  extensions.

## Reference Example

- [`examples/flowrdm_trainer/sd35/run_sd35_medium_ocr_lora_v1.sh`](https://github.com/verl-project/verl-omni/blob/main/examples/flowrdm_trainer/sd35/run_sd35_medium_ocr_lora_v1.sh)
  post-trains `stabilityai/stable-diffusion-3.5-medium` with LoRA on the OCR
  task using `Qwen/Qwen2.5-VL-3B-Instruct`. See the
  [FlowRDM example guide](https://github.com/verl-project/verl-omni/blob/main/examples/flowrdm_trainer/README.md)
  for dataset preparation, launch instructions, and ablation overrides.
