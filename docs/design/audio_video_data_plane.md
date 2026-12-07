# RFC: Video and audio data plane for v1 training

Last updated: 12/07/2026.

**Status:** Proposed; architecture and implementation boundaries are open for discussion.

**Proposed by:** Nguyen Kha Nhat Long ([@knlnguyen1901](https://github.com/knlnguyen1901)).

**Reviewed baseline:** `d8fda00610f547930b60c08cae0e9c54280876d3`.

## Summary

Keep v1 orchestration, replay selection, policy-version tracking, and
TransferQueue. Evolve the bulk-data path so logical training rows can refer to
immutable media and trajectory segments, and each consumer materializes only
its declared fields, representation, and slice.

The first implementation should extend the existing projection and worker-side
materialization paths. Introduce shared-segment and ownership contracts with
their first concrete callers, rather than replacing the queue or adding a
general object service up front. Keep model layouts in pipeline adapters and
algorithm-specific readiness in the existing training/replay layer.

The proposal covers both media understanding and generation:

- Wan2.2 text-to-video and conditioned video generation.
- LTX-2.3 video/audio generation and supported conditioning variants.
- MiniMax H3 joint video/audio generation and reference-conditioned tasks.
- Qwen3-Omni video/audio understanding, with separate contracts for any
  talker/audio-output path.
- MiniCPM-o recipe-supported understanding. The current
  `MiniCPMORLHFDataset` accepts image and audio and explicitly rejects video;
  model-level capability does not establish loader support.

There is no profile of the target workload yet. TransferQueue is a suspected
boundary, not a measured root cause. This document specifies the work needed
to establish the bottleneck, remove avoidable traffic, and evaluate transport
changes without changing the training objective accidentally.

## Motivation and goals

Video introduces large and repeated representations: encoded sources, decoded
frames, processor tensors, encoder features, generated previews, and diffusion
trajectories. A 120-frame RGB clip at 720 by 1280 pixels occupies approximately
316.4 MiB as uint8; one FP32 copy occupies 1265.6 MiB. Multiple representations
and multiple consumers can cost more than the original payload.

Sharing one understanding input across sampled continuations is useful.
Generated outputs from different candidates remain distinct, even when their
prompt is identical. Deduplication must preserve every logical sample, reward,
probability, and GRPO group member.

Goals:

1. Make representation bytes, wire bytes, retained bytes, and critical-path
   time attributable to consumers.
2. Prevent implicit full-row reads and irrelevant reward payloads on qualified
   paths; remove redundant physical representations.
3. Reuse immutable understanding inputs and exact diffusion endpoints while
   preserving model and algorithm semantics.
4. Bound physical memory with admission rules that allow groups to complete.
5. Define publication, completion, cancellation, and recovery before borrowing
   buffers across workers.
6. Choose host staging, GPU transfer, prefetch, and compression from measured
   end-to-end results under concurrent training load.

Out of scope for the initial implementation: replacing v1 replay, replacing
TransferQueue, changing sample selection or GRPO grouping, enabling lossy replay
by default, caching trainable encoder outputs without a gradient path, and
claiming a universal best transport. This RFC is a design document; it does not
implement runtime flags or advertise a measured training speedup.

## Current behavior and existing foundations

The following observations apply to the reviewed baseline. Implementations
must recheck the active recipe and pinned dependencies before changing a path.

| Boundary | Existing behavior | Remaining question or work |
| --- | --- | --- |
| Driver training read | `_read_training_batch` reads a full row by default; an opt-in path reads driver fields and forwards row keys | Qualify projection for each additional consumer and mode |
| Actor/reference dispatch | `_to_diffusion_worker_tensordict` already removes decoded responses and named media artifacts | Avoid the earlier driver materialization and unnecessary repeated fetches; do not reimplement this filter |
| Worker materialization | `materialize_diffusion_trajectory` selects declared fields, checks required fields and row count, and restores duplicate padded keys | Extend this seam with explicit representation/lifetime information |
| Deferred trajectory eligibility | Currently synchronous policy-gradient training with rollout-side rewards and no teacher manager | Async, teacher, direct-preference, and colocated-reward paths require separate qualification |
| Agent publication | Completed sessions are batched into a put per prompt group | Candidate publication and group sampleability need separate events |
| Reward request | The agent can attach all `output.extra_fields` to `tool_extra_fields` and choose a reward worker randomly | Declare scorer fields, avoid unrelated trajectories, and consider locality |
| Named artifacts | A primary media value can also be represented through legacy response/audio fields | Logical aliases need explicit storage/wire deduplication |
| Trajectory layout | Wan uses a chain-style representation; LTX/H3 retain selected current/next arrays | Share exact boundary states where they actually coincide |
| Understanding inputs | Upstream AR processing and storage are session-oriented; exact payload contents depend on the dataset and recipe | Measure repeated processing and physical duplication; do not assume every `raw_prompt` contains decoded media |
| Backend selection | TransferQueue separates metadata from pluggable distributed storage | A backend change cannot remove CPU conversion that happened before publication |

Source entry points:

- [Driver read and eligibility](../../verl_omni/trainer/diffusion/v1/trainer_base.py).
- [Worker projection](../../verl_omni/trainer/diffusion/diffusion_trainer_utils.py).
- [Worker trajectory materializer](../../verl_omni/workers/diffusion_tq.py).
- [Agent reward request](../../verl_omni/agent_loop/diffusion_agent_loop.py)
  and [queue writer](../../verl_omni/agent_loop/diffusion_agent_loop_tq.py).
- [Media artifacts](../advanced/diffusion_media_artifacts.md),
  [named rewards](../algo/named_reward_models.md), and
  [current v1 training](../start/diffusion_v1.md).
- [LTX rollout](../../verl_omni/pipelines/ltx2_flow_grpo/vllm_omni_rollout_adapter.py),
  [H3 rollout](../../verl_omni/pipelines/minimax_h3_flow_grpo/vllm_omni_rollout_adapter.py),
  and [MiniCPM input loader](../../verl_omni/utils/dataset/omni_rl_datasets.py).

## Proposed architecture

### Separate logical records, representations, and consumer requirements

The control plane continues to own sampling, group completion, policy versions,
replay eviction, and optimizer scheduling. Bulk storage owns representations;
consumer-side materialization resolves only the selected views.

```mermaid
flowchart TD
    P["Rollout and input producers"] -->|"sealed segments"| B["Bulk storage"]
    P -->|"row metadata"| R["v1 replay and groups"]
    R -->|"selected row keys"| M["Consumer materializer"]
    B -->|"requested representations"| M
    C["Consumer requirements"] --> M
    M --> A["Actor and reference"]
    M --> W["Reward scorers"]
    M --> L["Artifact export"]
```

Materialization is a consumer-side operation, not a new central payload relay.
Bulk storage starts with the existing TransferQueue backend. A later transport
adapter may resolve the same descriptor to shared host or device storage.

The minimum contracts are:

| Contract | Required information | Owner |
| --- | --- | --- |
| Logical sample | Sample/group/candidate IDs, attempt ID, policy version, selected transitions, reward and replay state | Existing v1 orchestration |
| Representation | Immutable ID, schema version, modality, dtype/layout, geometry, valid lengths, time coordinates, provenance and checksum | Producer/pipeline adapter |
| Field view | Representation ID, ordered segment references, slice/endpoint mapping and reconstruction metadata | Producer plus materializer |
| Consumer requirements | Required/optional fields, representation fidelity, slices, writable-copy need and acceptable device/tier | Actor, reference, teacher, reward or export consumer |
| Read ownership | Run epoch, read identity, completion/cancellation state and physical allocation dependencies | Materializer/backend adapter |

These are conceptual contracts, not finalized public class names. Reuse existing
field declarations and adapters where possible. No model-name branches belong
in the shared trainer, worker, or agent-loop core.

### Consumer views

| Consumer | Bulk data it needs | Information that must remain attached |
| --- | --- | --- |
| Driver advantages and metrics | Selected small score/probability columns | Sample order, masks, group identity and policy version |
| Diffusion actor/reference/teacher | Exact selected replay endpoints and conditioning required by that algorithm | Transition IDs, schedules, valid rows, masks, old-probability convention and model layout |
| Understanding actor | Exact processor inputs; encoder features only under an explicitly valid frozen boundary | Token/media alignment, positions, valid lengths, transform and encoder identity |
| Video/image reward | Declared decoded frames or native supported latent view | Sampling/timebase, geometry, artifact selector and scorer/preprocessor versions |
| Audio reward | Declared waveform, codec or compatible feature view | Sample rate, channels, time span and AV synchronization |
| Export/logging | Encoded artifact or requested preview | Codec/container and timestamps; a bounded export lifetime |

Unknown custom consumers retain a bounded compatibility path until they declare
their requirements. During migration, unsupported optimized configurations must
fail validation before allocation or explicitly use the legacy path. Missing
required fields, rows, geometry or versions must not silently fall back to
empty media or incomplete batches.

Different scorers may share a decode but need different transforms or encoders.
Their completion is independent. A reward result is reusable only when sample,
attempt, media identity, scorer version/configuration and aggregation semantics
match; a descriptor alone does not establish score equivalence.

### Logical rows over shared physical segments

Store immutable input media once per valid reuse scope and map every sampled
continuation to ordered segment references. Keep GRPO rows independent. For
example, two prompts with one and two input segments, each expanded to three
continuations, produce six logical rows over three physical segments and nine
references.

Start with job- or group-scoped sharing. Cross-job content caches, global
distributed reference counting, and external persistence are separate decisions.
One option is a dedicated TransferQueue partition for immutable segments plus
row manifests; another is deduplication in a storage adapter. Benchmark metadata
cost and establish cross-partition clearing/checkpoint behavior before choosing.
Do not emulate deduplication by repeatedly serializing the same Python object.

Intern manifests by representation ID and batch metadata resolution. A remote
lookup per frame can replace a byte bottleneck with a controller bottleneck.

## Input reuse and media identity

Represent processing as a DAG: encoded source, demuxed streams, selected frames
and waveform, processor tensors, then encoder features. Retain only useful
branches. Features can be larger than the encoded source; remote encoding is
not automatically the lower-traffic route.

Use distinct identities:

1. **Source identity:** immutable content or a dataset ID with an explicit
   content/version guarantee. A mutable path is insufficient.
2. **Processed identity:** source plus clip/time selection, FPS/timestamp
   policy, crop/resize, resampling/channel layout, augmentation seed, processor
   and decoder versions, and relevant configuration.
3. **Feature identity:** processed identity plus encoder weights/adapters,
   precision, evaluation/normalization mode, schema and any text conditioning.

Canonical hashing must include full nested numeric-array bytes, dtype, geometry,
type boundaries and deterministic manifest ordering. Truncated `repr`, prompt
text alone, and process-local object IDs are not cross-process content keys.
Reject unsupported carriers or require an explicit adapter. Hash at ingestion
and propagate IDs; avoid repeated host copies or synchronization to hash CUDA
payloads on the hot path.

Reuse frozen encoder features only when the computation is compatible and
deterministic. Frozen weights do not remove dropout or stochastic preprocessing.
Trainable encoders require recomputation or a differentiable activation/gradient
boundary. Prompt-relative positions and alignment may still require rebuilding
when media features are reusable.

Maintain rational timestamp/timebase and sample-position metadata for AV
synchronization. Generic sequence padding must not extend a video patch or audio
geometry dimension to the text-token sequence length. Ragged media needs its
own row geometry and validity masks.

## Exact trajectory representation

For selected transitions S in a linear state chain, each transition t needs
states x_t and x_(t+1). With K selected transitions and c connected runs,

$$
\left|\bigcup_{t\in S}\{t,t+1\}\right|=K+c.
$$

Each run of k transitions has k+1 endpoints. A paired layout stores 2K endpoint
slots; an exact canonical layout stores K+c when shared boundaries have the same
replay representation.

| Selected transitions | Paired slots | Unique slots | Endpoint-byte reduction |
| --- | ---: | ---: | ---: |
| Ten consecutive transitions | 20 | 11 | 45.0% |
| {2, 3, 7} | 6 | 5 | 16.7% |
| {0, 2, 4, 6} | 8 | 8 | 0% |

Store original transition IDs and endpoint indices. Preserve holes in the
selection; selecting adjacent entries in a compact array does not imply adjacent
original timesteps. Verify exact endpoint equality after dtype conversion,
conditioning, masks, guidance synchronization and task-specific packing.

Keep static prompt embeddings and conditions separately from transition-varying
state when their reuse is valid. H3 audio/video schedules, update masks, reference
layouts and probability weights remain explicit. LTX valid audio length and
condition-image layout remain explicit. Sharing a fixed condition does not make
it unnecessary for the forward pass.

Transfer chunks, model microbatches and temporal model patches are different
partitions. A chunked transport does not establish independent temporal model
execution. Prefetch around the actual selected training order and bound it in
bytes.

## Publication, lifetime, and recovery

### Representation readiness is distinct from group sampleability

A candidate may seal its media and start reward scoring before all sibling
candidates finish. The group becomes sampleable only under the existing
algorithm's completion, reward and policy-version rules. A failed or retried
attempt must not mix artifacts or scores with another attempt.

Publish references only after their segments are sealed, or under an explicit
pending/commit protocol with atomic visibility to readers. Readers must never
observe a manifest that appears complete but references uncommitted bytes.

Early publication reduces producer retention only when the producer releases its
references. Storage may then retain those same bytes. Cluster memory falls only
when a view can retire earlier, become smaller, or move to another tier. Measure
all copies and their memory-time, not only agent RSS.

### Completion and reclamation

Keep active read ownership distinct from replay retention. Releasing a training
row must not free bytes still used by a reward, export, transfer or GPU kernel.

| Access path | Completion needed before retiring its dependency |
| --- | --- |
| Borrowed CPU view | All readers of that view have finished |
| Asynchronous H2D from host memory | The copy reading that host memory has completed |
| Borrowed GPU allocation | All dependent kernels/transfers have completed |
| Remote DMA | Backend completion or verified cancellation/quiescence |
| Independent materialized copy | Source copy completes; destination has a separate lifetime |

Timeout is uncertainty, not completion. Quarantine allocations that a delayed
operation may still access. Count retired registrations in the memory budget and
define exhaustion/degraded-mode behavior. Retries and duplicate acknowledgements
must not release another active read. Run/epoch identity must prevent stale
acknowledgements from retiring a new allocation.

Separate allocation, transfer and ownership units. A 16 MiB view can pin a 1 GiB
slab, giving 64-fold retention amplification. Pack similar lifetimes together
and allow selective detach copies when they free a much larger allocation.

### Checkpoint and restart

A checkpoint must capture selected logical rows, group/attempt/policy versions,
consumer state, manifests, and the availability or reconstruction policy for
referenced bytes. Content identity does not make transient storage durable.
Process-local pointers, registrations and leases cannot be reused after restart.

Use the existing replay/checkpoint coordination barrier. Record whether objects
are persisted, reconstructible from immutable sources, or require reissuing the
entire attempt. Reconstruction of historical rollout trajectories additionally
requires the correct old weights, scheduler, RNG behavior and determinism;
seeds alone are insufficient. Reject an incompatible schema or unavailable
mandatory object instead of training a partial restored batch.

## Admission and scheduling

Introduce per-tier physical-byte accounting for producer HBM, host storage,
pinned/registered buffers, retired buffers and consumer prefetch. Count shared
segments once per physical allocation, and count real replicas separately.
Keep logical row limits as a secondary control.

Byte admission needs a progress rule. With capacity for two candidates, admitting
one candidate from each of two groups of size two can block both groups if their
retained state cannot retire until group completion. Reserve enough capacity for
an admitted group's completion path or provide a bounded spill/streaming escape.
Reserve reward/control working-set headroom as well.

If one group exceeds capacity, reservation alone cannot solve it. Define an
oversize policy: reject/reshape before work, spill, or use a validated streaming
representation. An underestimated reservation must use that policy or fail;
waiting indefinitely can reintroduce deadlock.

Cost-aware execution must preserve the selected training distribution. First
select the training group set using existing semantics, then reorder work within
that set. Track duration/modality distribution, dropped groups and policy age.
Choosing whichever short clip finishes first can bias training even if sample
throughput improves.

For an illustrative eight-H100 FSDP2 setup, different DP ranks normally consume
different shards. Do not broadcast the complete batch to every DP rank as a
fetch optimization. Fetch once per actual shard; leader fetch/broadcast applies
only to TP/CP/PP or other cohorts that genuinely need shared inputs.

## Transport, placement, and codecs

First compare projection and sharing using the existing backend. Then benchmark
same-node shared host memory, bounded pinned staging, and GPU-resident
publication on the remaining critical path. A fast device backend cannot undo
an earlier producer-side GPU-to-CPU conversion.

Discover actual GPU interconnect, NIC/NUMA affinity and storage placement.
Compare paths under concurrent FSDP/TP and reward execution: GPU transport and
codecs can compete for NVLink, HBM bandwidth or SM resources. Host staging adds
copies but may avoid a more expensive interference. Place reward processing
near data when that saves more than the resulting rollout contention.

For source bytes D_s, feature bytes D_f and effective link bandwidth B, a simple
serial comparison is D_s/B + C_local versus C_remote + D_f/B. A placement plan
must also include overlap, reuse, storage lifetime and resource contention.
Choose valid trained samples/transitions per second under memory and policy-age
constraints, rather than isolated transfer throughput.

For lossless compression with raw bytes D, compressed/raw ratio r, and serial
encode/decode times C and U, a necessary break-even condition in the serial
model is C+U < (1-r)D/B. Include scratch memory, indexes, staging and exposed
time after overlap. Use captured native tensors; synthetic correlation is not
evidence of actual trajectory compressibility. Reversible XOR/bit transforms
need independently decodable blocks or anchors for random timestep access.
Floating-point subtraction is not a bit-exact replacement for XOR.

Treat lower-precision replay as an algorithm experiment. The shared FlowMatch
scheduler averages elementwise log densities; H3 combines modality-specific
means with explicit weights. Raw joint-density dimensionality arguments do not
directly predict this objective. Stored behavior probabilities and recomputed
old probabilities react differently to quantized endpoints. Validate the actual
recipe's probability reduction, low-noise steps, clipping, loss and gradients.

Token pruning, sparse reward sampling, temporal chunking and stale diffusion
features also require separate semantic/quality studies. Transport optimizations
must not silently enable any of them.

## Complete work backlog within this RFC

P0 establishes correctness and measurement before shared ownership is enabled.
P1 removes representation waste using qualified contracts. P2 requires measured
evidence before increasing implementation complexity. Research items are
optional algorithm changes, not prerequisites for the exact data plane.

| ID | Priority | Work to fix or qualify | Integration boundary | Acceptance evidence |
| --- | --- | --- | --- | --- |
| AV-01 | P0 | Boundary ledger: representations, serialization, wire bytes, lifetime and exposed wait | Producer, queue adapter, consumer materializer | Join metrics by sample/group/attempt; distinguish logical, physical, transferred and replicated bytes |
| AV-02 | P0 | Explicit required/optional consumer fields and fidelity | Existing field declarations and consumers | No implicit full read on qualified paths; missing required inputs fail |
| AV-03 | P0 | Canonical media/provenance identity | Ingestion and processor boundary | Nested-content, dtype, geometry, transform, weight and adapter changes produce correct identities |
| AV-04 | P0 | Sealed publication and separate group readiness | Agent writer and replay | Readers never observe incomplete segments; partial groups never train |
| AV-05 | P0 | Read ownership, cancellation fencing and safe retirement | Backend/materializer and reward/export completion | Timeout, retry, duplicate and stale completion cannot free active bytes |
| AV-06 | P0 | Per-tier byte admission with completion reservation and oversize policy | Producer and consumer admission | Progress under partial-group pressure; bounded live/staging/retired bytes |
| AV-07 | P0 | Checkpoint schema and transient-object recovery | Existing checkpoint/replay barrier | Resume preserves group/attempt/policy identity and required object availability |
| AV-08 | P1 | Qualify driver projection beyond current supported modes | Trainer read and actor/reference/teacher dispatch | Same selected rows and loss inputs with lower driver ingress |
| AV-09 | P1 | Canonical primary media/audio objects with legacy aliases | Rollout output and queue writer | One physical value per identical representation; legacy reward/export views reconstruct exactly |
| AV-10 | P1 | Scorer-specific fields instead of all trajectory extras | Agent reward request and named scorers | Pixel/audio-only requests contain no unrelated trajectory tensors |
| AV-11 | P1 | Single-flight reward delivery and score-authority contract | Reward dispatch, storage locator and aggregation | No redundant transfer/rescore for an identical accepted result; timeout/attempt rules preserved |
| AV-12 | P1 | Process reusable understanding input once per valid scope | Upstream AR processor and prompt-group expansion | Distinct continuations retain identical intended model inputs without repeated transforms |
| AV-13 | P1 | Logical rows over shared physical media segments | Queue representation and materializer | Physical input storage scales with unique segments; GRPO row count/weight unchanged |
| AV-14 | P1 | Validate frozen feature cache eligibility and invalidation | Model/processor adapter | No reuse across incompatible weights, transforms, stochastic state or text conditions |
| AV-15 | P1 | AV timestamps, geometry and ragged materialization | Dataset, representation schema and pipeline | Whole-input alignment preserved; media is not padded to text-token width |
| AV-16 | P1 | Exact endpoint indexing and static-condition sharing | Wan/LTX/H3 adapters | Reconstruct exact endpoints and conditions; savings follow actual selected transitions |
| AV-17 | P1 | Bound repeated actor/reference/teacher materializations | Worker entry and local view cache | Measured saved fetch/assembly cost exceeds added residency; version-safe invalidation |
| AV-18 | P1 | Batch manifest resolution and reduce redundant metadata work | Queue facade and upstream replay integration | No per-frame metadata RPC pattern; controller overhead measured after projection |
| AV-19 | P2 | Registered buffer reuse and failure-safe pooling | Existing backend adapters and upstream queue | Registration amortized; unfinished transfers quarantined; exhaustion bounded and explicit |
| AV-20 | P2 | Producer-side GPU-resident publication capability | Rollout adapter and transport boundary | Avoid earlier CPU conversion where qualified; stream/ownership parity with CPU fallback |
| AV-21 | P2 | Locality-aware placement and correct cohort fetch | Reward routing and parallel topology | Fewer cross-node bytes without unwanted DP replication or compute regression |
| AV-22 | P2 | Bounded prefetch and double buffering | Worker materializer | Lower exposed wait under actual training order without unbounded HBM/pinned growth |
| AV-23 | P2 | Lifetime-aware slab packing and selective detach | Serializer/allocator and export | Lower physical memory-time and fragmentation; alias safety preserved |
| AV-24 | P2 | Optional lossless codecs and random-access block layout | Representation codec adapter | Bit-exact recovery plus end-to-end time/memory improvement on native payloads |
| AV-25 | Research | BF16/FP16/quantized replay | Explicit algorithm variant | Ratio, clipping, gradient and training-quality study with actual scheduler conventions |
| AV-26 | Research | Temporal token reduction for understanding | Encoder/LLM boundary | Matching rollout/training token maps; AV and task-quality evaluation |
| AV-27 | Research | Streaming temporal transforms and rewards | Model/scorer-specific adapter | Boundary/context rules, whole-input comparison and quality criteria |
| AV-28 | Research | Stale diffusion features or trajectory regeneration | Explicit rollout/training variant | Forward/probability consistency and weight/RNG/reconstruction cost evaluated |

Some foundations already exist or are being developed in narrower changes.
Implementation owners should first adopt those paths and restrict each change to
the remaining gap. This backlog does not authorize parallel duplicate work or
assign ownership to contributors without agreement.

## Decisions requested from maintainers

Each decision records a proposed starting point, alternatives, and the evidence
needed to settle it. Acceptance of the RFC need not approve every optional item.

| Decision | Proposed starting point | Alternatives / discussion | Evidence needed |
| --- | --- | --- | --- |
| D1: Scope of first delivery | Measurement, explicit consumer fields and existing projection paths | Shared-segment implementation immediately | A measured payload ledger and one concrete supported caller per new contract |
| D2: Physical sharing location | Job-scoped segments behind the existing queue | Dedicated partition, backend deduplication, external service | Metadata cost, clearing, checkpoint compatibility and ownership complexity |
| D3: Contract ownership | Pipeline declares model layout; consumer declares need; shared core resolves generically | One global field list or model branches in trainer | Exercise at least two materially different model layouts |
| D4: Compatibility behavior | Capability validation before allocation; explicit legacy fallback | Default-on optimization for all recipes | Support matrix covering custom rewards, teacher, direct-preference, validation and export |
| D5: Reward authority | Key results by sample/attempt/media/scorer identity | Rescore at every consumer | Failure, timeout and aggregation equivalence tests |
| D6: Admission guarantee | Group completion reservation plus bounded oversize escape | Candidate-only credit, spill-first or streaming-first | Adversarial group pressure and memory bounds |
| D7: Ownership unit | Immutable segment with actual transport completion | Whole-row/slab lifetime or copy-out only | Reader safety, metadata overhead and retention amplification |
| D8: Durable state | Existing checkpoint barrier plus representation availability policy | Persist all payloads or always regenerate | Recovery time, storage cost and old-weight/source availability |
| D9: Understanding reuse | Processor-output reuse first; frozen features explicitly gated | Encoder disaggregation with backward path | Reuse counts, feature sizes, transform determinism and gradient correctness |
| D10: Endpoint layout | Model-declared endpoint maps with compatibility reconstruction | Keep paired arrays or rewrite every model to one chain | Exact boundaries, selected-step distributions and total storage reduction |
| D11: Transport | Current backend until concurrent-load profiles justify change | Host shared memory, GPU IPC, NIXL/RDMA or other supported backend | Complete-loop time, resource contention, failure semantics and portability |
| D12: Compression | Optional lossless only after structural waste is removed | No codec or algorithm-specific lossy replay | Native-payload break-even, random access, scratch memory and correctness |
| D13: Scheduling | Reorder execution within a fixed sampled group set | Ready-first/length-biased sampling | Sample/modality/duration distribution and policy-age parity |
| D14: Public configuration | Reuse current options; add one capability at a time | New umbrella mode or backend-independent policy object | Concrete callers, stable defaults, errors and checkpoint migration |

## Delivery plan and compatibility gates

| Stage | Deliverable | Gate before enabling the next stage |
| --- | --- | --- |
| A | AV-01/02 ledger and consumer contract review; adopt existing projection/lean-row foundations | Identify one real bottleneck and preserve legacy views |
| B | AV-03/04/09/10 identity, sealed references and projected reward/artifact views | Exact reconstruction; scorer/attempt/group parity |
| C | AV-05/06/07 ownership, admission and checkpoint contracts | Fault matrix and progress tests pass before borrowed shared storage is enabled |
| D | AV-08/11 and AV-12 through AV-18 qualified modes, single-flight delivery, shared inputs/endpoints and bounded fetch reuse | Numerical parity and measured physical-byte reduction on generation and understanding |
| E | AV-19 through AV-24 transport/prefetch/packing/codec experiments | Concurrent-load training improves within fixed memory and policy-age bounds |
| F | Explicit optional algorithm studies | Separate objective/quality review; no silent migration from exact storage |

Stages describe dependencies, not a requirement to merge one large implementation
PR. Overlapping projection, reward-streaming and profiling work remains its own
implementation. The PR description carries coordination links; this document
defines the lasting contracts.

Begin opt-in with one diffusion recipe and one understanding recipe. Extend to
additional trainer modes, teacher paths, model layouts, validation and export
only when their capability matrix is tested. Keep the previous compatible path
available for rollback. Version descriptor/checkpoint schemas explicitly;
reject unsupported versions rather than interpreting them heuristically.

No numeric throughput target is set before profiling. Proposed defaults should
change only after representative fixed-workload A/B results and correctness
gates support them.

## Validation and acceptance

### Workloads and measurements

Run Wan T2V, LTX joint AV, H3 T2VA plus a conditioned/reference variant, Qwen
video-only/audio-only/joint AV, and the supported MiniCPM image+audio path.
Sweep duration, resolution, audio rate, group size, selected timestep count and
contiguity, reward fan-out and replay reuse. Discover topology rather than
assuming an eight-GPU node has a particular interconnect.

Compare baseline, projection-only, representation sharing, lifetime/admission,
and then transport/codec changes as separate ablations. Keep sampled groups,
seeds, schedules, reward definitions and training work fixed. Capture both warm
steady-state and tail behavior under stragglers and concurrent model traffic.

Required metrics: valid trained samples/transitions per second; median/tail step
time; driver and role-to-role wire bytes; unique physical bytes and replicas;
HBM/host/pinned/registered/retired high-water marks and memory-time; put/get and
metadata RPC counts; serialization, decode/processor and assembly time; exposed
fetch wait; group completion; dropped/retried attempts; policy-age distribution;
reward microbatch utilization; and export retention after training.

### Correctness and failure gates

- Exact representations reconstruct identical bytes, dtype, ordering, lengths,
  masks, time coordinates, transition IDs and conditioning.
- Scores, selected groups, probabilities, clipping, loss and gradients match
  the unchanged objective within justified numerical tolerances when execution
  order differs. Exact endpoint storage alone is not a full gradient test.
- Padding duplicate keys preserves order; heterogeneous modalities retain their
  geometry; required missing rows/fields/segments fail explicitly.
- Producer failure before seal, partial publication, retry and cancellation do
  not expose mixed-attempt data or sample a partial group.
- A timeout with possible DMA, duplicate completion and stale-run completion
  cannot recycle active allocations. Retirement/exhaustion remains bounded.
- Oversize groups, underestimated reservations and delayed reward/export
  consumers make progress or use the declared failure/spill policy.
- Checkpoint/resume validates object availability, versions and consumer state;
  shutdown drains or safely fences outstanding work before storage teardown.
- Text/image-only compatibility and unsupported-mode validation are exercised.

Add behavioral tests beside the affected components when implementing a contract;
do not validate production behavior by grepping source text. This documentation
proposal does not substitute synthetic CPU probes for model or GPU benchmarks.

## Alternatives and risks

| Alternative | Benefit | Cost or reason to defer |
| --- | --- | --- |
| Only change the TransferQueue backend | Small deployment-level experiment | Leaves unwanted fields, duplicate representations, prior CPU conversion and lifetime pressure |
| Always copy into consumer-owned memory | Simple ownership and good isolation | Higher copy traffic; useful as a reliable comparison/fallback |
| Always borrow large zero-copy slabs | Fewer immediate copies | Retention amplification, mutation hazards and more demanding completion/recovery |
| Introduce a new global media service first | Independent cache and placement policy | Adds consistency, ownership and operations before measuring whether existing storage suffices |
| Disaggregate every encoder | Independent component scaling | Feature transfer can exceed source transfer; trainable components need backward scheduling |
| Reduce frame/token/replay precision first | Potentially large compute/byte savings | Changes model inputs, reward or probability evaluation and requires quality studies |

Primary risks are false cache reuse, incorrect reclamation, hidden replication,
controller saturation after byte reduction, group starvation, incompatible
checkpoint evolution, and performance gains that disappear under active FSDP/TP
traffic. The staged gates are intended to expose these before default changes.

## Related designs and primary sources

| Source | Relevant mechanism | Boundary of applicability |
| --- | --- | --- |
| [NeMo-RL data-plane facade](https://github.com/NVIDIA-NeMo/RL/blob/1a85f3ab2da60d4c64e849a26a56efc818086a6e/nemo_rl/data_plane/interfaces.py), [packed media](https://github.com/NVIDIA-NeMo/RL/blob/1a85f3ab2da60d4c64e849a26a56efc818086a6e/nemo_rl/data/multimodal_utils.py) and [buffer pool](https://github.com/NVIDIA-NeMo/RL/blob/1a85f3ab2da60d4c64e849a26a56efc818086a6e/nemo_rl/data_plane/nixl/bufpool.py) | Explicit consumer fields, logical/physical separation and unfinished-transfer retirement | Borrow mechanisms; do not transplant an entire framework |
| [Cornserve](https://arxiv.org/html/2603.12118v2) and [Sidecar](https://cornserve.ai/architecture/sidecar/) | Direct component forwarding; host staging to reserve NVLink | Inference dependency replay differs from RL replay |
| [Cornfigurator](https://arxiv.org/html/2512.14098v3) | Profile-guided mixed colocation/disaggregation | Adapt the objective to trained work, policy age and group barriers |
| [DistTrain](https://arxiv.org/html/2408.04275v4) | Heterogeneous multimodal preprocessing and forward/backward scheduling | Trainable encoders cannot be replaced by detached cached features |
| [Reverb](https://github.com/google-deepmind/reverb) | Replay items referencing shared data; rate control | GRPO completion needs additional constraints |
| [TensorDict v0.10 consolidation](https://github.com/pytorch/tensordict/blob/c34264a58b12471dc3e2913ea586b32431872d4c/tensordict/base.py#L5640) | Consolidated storage | Copies during assembly; wire deduplication depends on the serializer |
| [nvCOMP](https://docs.nvidia.com/cuda/nvcomp/index.html) | GPU-oriented lossless/numeric codecs | Benchmark native payloads and concurrent resource demand |
| [Checkmate](https://arxiv.org/html/1910.02653v3) | Cost-aware retention and rematerialization | Historical rollout reconstruction also needs old weights and reproducibility |
| [FastVID](https://arxiv.org/html/2503.11187v3) and [ZipVL](https://arxiv.org/abs/2410.08584) | Temporal token reduction and dynamic sparsity | Algorithm experiments; not transparent media transport |
| [DistriFusion](https://arxiv.org/abs/2402.19481) and [PipeFusion](https://arxiv.org/abs/2405.14430) | Cross-step feature reuse and diffusion parallelism | Approximate forward paths require rollout/training probability consistency |

Published improvements in these systems are not predictions for verl-omni.
The design, compatibility matrix, backlog priorities and validation thresholds
remain subject to maintainer discussion and measured workloads.
