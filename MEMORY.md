# Memory requirements

| Operation/profile | GPU count | Calculated VRAM per GPU (GiB) | Calculated host RAM (GiB) | Input limits / precision |
|---|---:|---:|---:|---|
| Native AR teacher/hidden preparation | 1 | 12 | 24 | one sequence ≤ 256 total prompt+history tokens; BF16/math SDPA; full checkpoint |
| Native AR response training | 1 | 14 | 24 | batch 2; ≤ 256 total tokens/row; shared block checkpointing; BF16 base/FP32 adapters |
| Separate eager finished-audio pipeline: AR/NAR then VAE | 1 | 92 | 28 | batch 1; semantic generation ≤ 9000 tokens, total AR context/latent frames ≤ 24576; BF16 model + FP32 VAE; math-attention upper envelope, no AR offload |

These are **calculated planning budgets, not measured peaks or hard runtime ceilings**. GiB means 2³⁰ bytes. The table bounds one operation at a time; do not add sequential phases, and do add concurrently resident models/jobs. Longer contexts, larger batches, reference audio or different backends require recalculation; the package does not have a universal finite maximum for every accepted request. No benchmark, model construction, forward, GPU query or training run was performed for this document.

Frozen BF16/FP16 weights cost `2P`; FP32 costs `4P`. LoRA costs `r × Σ(in + out)`. The root particle bank is counted once (128 × 4 FP32 values). Rank-8 shared RoutedMLP branches have 6,476 parameters each: router 8→16→16→16→4 and network 12→48→48→48→8; graph variants below use this conservative branch allowance. Critic allocations are included. Frozen weights have no parameter gradients or optimizer moments.

For ParticleGAN 0.11.1 `bispf_optimized`, DualNorm has zero momentum: do **not** add Adam's two full-sized moments. We reserve **64 bytes per trainable scalar** for FP32 parameters/gradients, old/displaced parameters and normalization/constraint temporaries, including protected-normal `.double()` buffers; small scalar step/constraint state fits the workspace allowance. This is a conservative transient envelope, not 64 bytes of persistent optimizer state. No model-weight EMA copy is allocated in the supported RAW policy. A separately identified supervised AdamW comparator uses its actual two FP32 moments.

Activation estimates deliberately include FP32 routed branches and two FP32 attention-sized buffers for eager/math attention. With `L` layers, width `H`, FF width `I`, query heads `N`, tokens `T` and effective accumulated batch `B`, the uncheckpointed training allowance is `64BLTH + 12BLTI + 8BLNT²` bytes. With block checkpointing it is `8BLTH + 64BTH + 12BTI + 8BNT²`; hybrid attention uses only its full-attention layer count in the quadratic term, with recurrent state added separately. These are explicit planning allowances for saved tensors/recomputation, not a promise about every allocator/kernel. Sampling prefill uses `16BTH + 8BTI + 8BNT²`, plus actual KV/recurrent state and any materialized logits. Runtime/workspace allowances below cover Python/framework/CUDA workspaces, allocator fragmentation and the small game state; an executor must still enforce live resource checks.

Host budgets count the stated CPU loading peak, tensor caches and serialization copies plus workspace. They exclude an optional **reclaimable OS file cache** of the complete checkpoint: add the checkpoint file size if deliberately retaining that cache in RAM. Model files remaining on disk are not resident GPU weights. Training duration/update count changes checkpoint disk consumption, not this live memory calculation. RAW/FULL serialization can add CPU copies of trainables; those are included in the host allowances.

Model: **m-a-p/YuE2-3B**, revision **`14fc6c6f146441b1dd6363fcb2e01e82a6914cb7`**.

The table rounds each calculated phase sum upward to the next2 GiB. The byte ledger below gives the unrounded calculation; per-GPU split estimates are listed in device order.

| Phase | Allocation ledger (GiB before rounding) |
|---|---|
| Native AR teacher/hidden preparation | frozen: 6.7627; prefill: 0.0273; workspace: 4.0000 |
| Native AR response training | frozen: 6.7627; trainable_transient: 0.2386; checkpoint_activations: 0.3320; cache: 0.0078; workspace: 6.0000 |
| Separate eager finished-audio pipeline: AR/NAR then VAE | model: 6.7627; VAE: 0.4940; adapter: 0.0149; largest_attention_pair: 72.0000; KV_full_context_upper: 2.6250; linear_prefill: 1.8750; workspace: 8.0000 |

Detailed arithmetic and assumptions:

- **BF16 model bytes**: `7261368448`.
- **VAE FP32 bytes**: `530464520`.
- **LoRA elements**: `3211264`.
- **adapted projections**: `112`.
- **generator plus critic elements**: `4002721`.
- **KV formula**: `2*28*1*8*24576*128*2`.
- **decode**: `FP32 VAE core1024frames+16-frame halos; output bound24576*1920 stereo48k frames; host output bytes=377487360`.
- **host loading**: `full BF16 CPU model + one full7,261,441,640-byte checkpoint loading buffer + FP32 VAE +8 GiB +trainable export copies`.

Scope and limits:

- The core numerical response API refuses waveform rendering; infer.py is a separate official eager pipeline and keeps NAR/VAE frozen/OFF. The whole model parameter total already includes its checkpoint branches; do not add a fictitious second3B model.
- The20 GiB CLI memory_budget_gib is a scheduler setting, not the calculation. Long full-context math attention can require much more. Short songs or a verified memory-efficient attention implementation can use less; that is not a measured claim. Unbounded lyric/prompt/latent requests have no finite universal maximum.
- No quantized model or AR-offload profile is accepted by the current live renderer. Old EMA history is not an enabled prospective profile; use RAW/no EMA.

Source facts (read as text; no model execution):

- [yue2_sliders/native_assets.py](yue2_sliders/native_assets.py)
- [yue2_sliders/native-assets.lock.json](yue2_sliders/native-assets.lock.json)
- [yue2_sliders/lifecycle.py](yue2_sliders/lifecycle.py)
- [yue2_sliders/backend.py](yue2_sliders/backend.py)
- [yue2_sliders/infer.py](https://github.com/HyperGAN/yue2-particle-sliders/blob/cd774d53227d341cfb11b288d5de04e6a3142e0a/yue2_sliders/infer.py)
- [configs/yue2/model.lock.json](configs/yue2/model.lock.json)
- [Pinned model metadata](https://huggingface.co/m-a-p/YuE2-3B/tree/14fc6c6f146441b1dd6363fcb2e01e82a6914cb7) (architecture/parameter metadata or exact file-size lock as described above).
- ParticleGAN 0.11.1 release `d5dec2fe005305082acf382f0939a4bdb51c7131`, `recipes.py:bispf_optimized`, `optim/dualnorm.py`, `optim/direction_blend.py` and `optim/constraint_geometry.py`; shared core `routed_projection.py`, `reference.py:RoutedMLP`, `audio.py:AudioResponseCritic`. These optimizer formulas are shared dependencies, not a new optimizer implementation.

Calculated 2026-11-14. Counts, live runtime qualification and memory requirements are separate facts.

## Short training and pLoRA playback on Modal, 14 December 2026

Use one **A10 with a 2560 MiB host request and limit** for the two exact
[short workloads](configs/yue2/modal-boxes.json) with batched latent generation
and release before decoding. The 2048 MiB attempts timed out on both models.
The 3B worker uses native model identity to avoid hashing the AR weights twice.

| Model | Physical cores requested | First update | Peak training / active replay MiB | Full app cost |
| --- | ---: | ---: | ---: | ---: |
| YuE2 3B, Studio cycle28 | 0.5 | 38.71 s | 7,809 / 7,639 | $0.04289 |
| YuE2 FTW 4.6B, joint2 | 1 | 58.69 s | 9,961 / 9,609 | $0.05320 |

The two runs above reproduced the adapter and all four WAV files from
the corresponding 6144 MiB worker byte for byte. At 6144 MiB, 3B reached
the first update in 38.0 seconds for $0.04040 total and FTW in 41.5 seconds
for $0.04937. Choose the larger limit where those tradeoffs make sense.

A second half-core 3B run also reproduced all five files. Modal charged
$0.00185 for CPU on the reported 3B run, close to one core for that time.
Treat half a core as the request. Use the metered total when budgeting.
A second one-core FTW fit finished on an A10G with different bytes and a
longer runtime. Its half-core comparison was also slower than the A10
reference. The trials do not establish deterministic playback across hosts.

The [16 GB T4 result](configs/yue2/modal-t4.json) is an alternative for
**3B only**. The same panel completed on a T4 with one physical core and
2560 MiB of host memory. It reached the first update in
75.11 seconds. The 52.16 second fit interval and
148.01 seconds of replay cost an estimated
$0.03377 within the $0.04610 app total. Sampled
training and attached playback peaks were 7,686 and
7,526 MiB. An earlier T4 attempt was preempted.
Its separate charge is excluded from the successful run's price.

The T4 adapter and WAVs differed from the A10 reference. Both held-out WAVs
changed between zero and active strength. Direction remains inconclusive.
Use the A10 for faster training and the lower observed app cost. The FTW
runtime rejects the T4 during admission and has no T4 profile.

The peaks use sampled device memory including CUDA context and reservations.
The nominal RAM limit is the Modal request and limit. Mapped checkpoint pages
can take process RSS above this figure. The app charge includes GPU, CPU and
RAM through teacher preparation, 24 updates, RAW export, reload, matched
controls, particle sampling and waveform decode. CPU staging and storage are
separate. First-update timing starts at submission after checkpoint staging.

Each fit used BF16, batch two, rank 16, two caption rows with two history seeds
and four history tokens. The maximum total prefix plus history was 47 tokens
(`size` in the workload). Two held-out prompts used up to 39 input tokens each.
Each prompt generated 100 semantic tokens at strengths zero and 1.75 with the
same seed. Native synthesis used 32 steps and the decoder produced four seconds
of 48 kHz stereo audio. The saved slider was attached for both semantic passes.
The native sampler sets strength to zero for acoustic synthesis. Generate all
latents before releasing the AR network and its adapter scopes. Only then
load the VAE. Without this release the original workers were killed at the
second decoder handoff even with 10 GiB for 3B and 12 GiB for FTW.

The two 3B pairs changed 88 and 99 semantic tokens out of 100. FTW changed
83 and 95. Audio models disagreed on the intended genre change. Treat these
as capacity checks only. Two exploratory panels per model used six more
pairs apiece. All changed, but the calibrated audio tests did not consistently
agree on the direction. FTW also produced full-scale samples in both arms.
Longer songs, different prompts and formulations,
filtered histories, distillation and full training budgets need separate tests.

## Worker cost through saved slider replay

The 14 December 2026 measurements use the actual app charge for the complete job.
The fit and replay estimates use the recorded GPU, CPU and RAM cost per hour,
multiplied by the interval in seconds and divided by 3,600. Both estimates
are already included in the app charge.

| Profile | GPU, host GiB | App setup + time to first update | Fit USD | Replay USD | App USD |
| --- | --- | ---: | ---: | ---: | ---: |
| `yue2-3b` | A10, 2.5 | 40.381 s | 0.01037 | 0.02017 | 0.04289 |
| `yue2-ftw-4.6b` | A10, 2.5 | 61.712 s | 0.01343 | 0.02683 | 0.05320 |

Fit covers the recorded training loop and its internal setup.
Replay includes matched controls and generation with the saved particle adapter.
The startup column includes this app’s setup. Any separate weight preparation
job has its own duration and cost.

## Measured Sliders provider jobs

The [provider catalog](docs/modal-provider.json) covers the following fixed
GPU jobs measured on December 14, 2026. Each job trained a particle, saved
it, reloaded it and sampled against matched controls. Check the exact
`workload` and checkpoint before using these observations for planning.
Fresh training defaults can differ from the measured formulation.

| App model | Trial | GPU / cores / host MiB | Train MiB | Sample MiB | Attached MiB | Job max MiB | First s | App USD | Screen |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `yue2-3b` | `yue-a10-12` | A10 / 0.5 / 2560 | 7,809 | 7,639 | 7,639 | 7,809 | 38.71 | 0.04289 | `audio_inconclusive` |
| `yue2-3b` | `yue03` | A10 / 1 / 6144 | 7,809 | 7,639 | 7,639 | 7,809 | 37.96 | 0.04040 | `audio_inconclusive` |
| `yue2-ftw-4.6b` | `ftw-a10-07` | A10 / 1 / 2560 | 9,961 | 9,609 | 9,609 | 9,961 | 58.69 | 0.05320 | `audio_inconclusive` |
| `yue2-ftw-4.6b` | `ftw03` | A10 / 1 / 6144 | 9,961 | 9,609 | 9,609 | 9,961 | 41.50 | 0.04937 | `audio_inconclusive` |

* `yue2-3b` used `anima-2b-v2`, `bf16`, 24 updates and 2 matched pairs.
* `yue2-ftw-4.6b` used `particle-joint2-r16-v1`, `bf16`, 24 updates and 2 matched pairs.

For each model the first row is the reference. The second is a lower-cost
alternative observed on a separate worker with matching playback settings.

`yue2-ftw-4.6b` remains local-only in Studio.

Generation completed, but the intended audio direction remains unverified.

**Train** covers teacher preparation and fit. **Sample** covers both arms and
**Attached** isolates active generation where available. The job maximum
includes setup, export and reload. Readings can miss spikes. **First** runs
from submission through update one. App USD includes training and all replay
before credits. These observations leave general memory budgets unchanged.

See the [field guide](https://github.com/HyperGAN/particle-slider-runner/blob/develop/docs/provider-metrics.md)
for startup clocks, wall time, itemized charges, evidence and measurement limits.
