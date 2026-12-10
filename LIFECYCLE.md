# YuE2 numerical-response lifecycle

For a fresh fit select the `yue2-joint2` backend (`particle-joint2-r16-v1`). Archived cycle28 RAWs replay through `yue2-anima-v2`. A FULL binds the source of every module its backend, network and critic reach, so an archived FULL packet resumes with the product revision that wrote it. It loads the pinned BF16 YuE2 weights from a local cache. Each positive/neutral pair shares the sampled continuation. The paired game trains on the final native AR state.

```python
from particle_sliders.lifecycle import SessionConfig
from particle_sliders.response import open_response

config = SessionConfig("yue2-joint2", "harpsichord", cache_dir="/path/to/hub",
    device="cuda:0", rows=[
        dict(neutral="soft piano", positive="plucked harpsichord", lyrics="A new day"),
        dict(neutral="quiet piano", positive="metallic harpsichord", lyrics="A river runs"),
    ], steps=1600, batch=2, seed=7, ema_decay=None)
with open_response(config) as run:
    run.train()
    run.checkpoint("training.pt")
    run.export_inference("raw.pt", selection="raw")
```

## Archived PG 0.16.0 sessions

Root package 0.4.2 pins core0.16.0 at `317e0c1c1a234db5d440ab3fad97f50b62e0a04b`, with published ParticleGAN0.16.0/tag v0.16.0 and release profile `release-0.16.0`. Public entrypoints remain `yue2_sliders.lifecycle:BACKEND` and `yue2_sliders.response_native:INFERENCE`; the shared core owns all game/update/optimizer/regularizer mathematics. The runtime delegates to `particle_sliders.engine` and checks its complete source lock.

Default CPU fixtures use width32/auto. Genuine native2048-wide states require explicit continuous input domain, exact local assets and the strict native policy in [the native guide](docs/native-continuous-candidate.md). No projection, token generation or waveform rendering is introduced.

```python
from particle_sliders.lifecycle import SessionConfig
from particle_sliders.response import open_response
c = SessionConfig('yue2', 'fresh-yue2-response', dummy=True,
    rows=[dict(neutral='soft piano', positive='bright piano', lyrics='A new day'),
          dict(neutral='quiet flute', positive='strong flute', lyrics='A river runs')],
    steps=4, seed=7, batch=2, sample_seeds=1, history_tokens=4, ema_decay=None)
with open_response(c) as session:
    session.train()
    session.checkpoint('training.pt')
    session.export_inference('raw.pt', selection='raw')
```

New sessions disable EMA explicitly with `ema_decay=None` and use RAW weights
for training, evaluation, export and inference. Do not add EMA averaging,
comparison or selection. Historical EMA packets retain their original source
and configuration; they cannot resume into this fresh no-EMA configuration.

Use the same exact SessionConfig for continuation. The shared `particle-slider train --interface response` and `infer --mode response` APIs retain their interfaces. Native-only artifacts accept token IDs and exact device/revision/cache_dir runtime options; they return final AR hidden responses. They cannot train/resume, generate tokens or synthesize music.

The128×4 bank, rank8/alpha8 q/k/v/o geometry, frozen model and paired positive/neutral histories are unchanged. PGversion/profile/protocol/source identity is new. Earlier checkpoints and portable artifacts require their exact source environment. [Archived runtime instructions](REPRODUCE.md) and [installation cohorts](INSTALL-COHORTS.md) retain those routes.

Omitted rates keep inherited optimized defaults. The current
[finished-audio decision](LEARNING-RATES.md) selects saved G0.00001 RAW64/h128,
using only the four-case equal-mean piano-stem attack-rise ON−OFF proxy. Reuse
that existing result, with its separator leakage limits; no extra confirmation
or replay is required. The earlier G0.0001 response-SSE screen and retained
native mechanical proofs have distinct scopes. This documentation changes no
source, checkpoint, defaults or response API.

## Merge YuE2 sliders and sample music

Install the merge companion alongside this package in the model's runtime.
The companion exposes the same operation to the standalone CLI and the
central `particle-slider merge` command.

```sh
python -m pip install 'particle-slider-merging @ git+https://github.com/HyperGAN/particle-sliders.git@84c285b38c56d153fb76cd643bb47346579ae29b#subdirectory=packages/particle-slider-merging'
particle-slider-merge --model yue2-3b --slider house.safetensors 0.8 --slider metal.safetensors -0.4 --out house-metal.safetensors
```

Each native source contributes its own signed AR attention delta. A single
strength control scales the combined result during replay. The exact union
stores the source tensors in full. Published routed AR adapters and portable
RAW response exports each require matching model and source cohorts.

With the `native` extra, local model and VAE snapshots, and an FFmpeg build
with libmp3lame, `yue2-merge-sample` accepts a Studio worker request on stdin.
Set `adapter` to the merged file, `strength` to the desired global gain, and
`output` to the destination MP3. The audio path applies the slider while the
AR model generates semantic tokens, then passes those tokens through the
frozen NAR stage and waveform decoder. `yue2-merge-sample --check` reads
the model and its runtime options and verifies local sampling assets.
