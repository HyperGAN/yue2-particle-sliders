# Installation cohorts

Install this checkout in a fresh Python 3.11 or later environment. The current
`yue2-joint2` backend trains `particle-joint2-r16-v1` on core 0.18.1
(`9e3a8986`) and ParticleGAN 0.18.1 with the `unified_v20` recipe. The same
install replays archived cycle28 RAWs through `yue2-anima-v2`.

Paired audio RAWs from 0.18.0 still load. Each signed union and playback rack
must use one ParticleGAN release, even when two releases share a preset.
Use the original environment for source-bound training checkpoints.

```sh
python -m pip install '.[test]'
```

For native YuE2 and FTW use the compatibility wheel built from the locked
YuE source. Its Python modules retain their upstream hashes. The wheel pins
Torch 2.13.0 and safetensors 0.8.0 to satisfy the HyperGAN components extra.

```sh
git clone https://github.com/multimodal-art-projection/YuE.git ../yue-upstream
python -m pip install 'build>=1,<2' 'setuptools==84.2.1' 'wheel==0.48.0'
python -m release_tools.build_torch213_native ../yue-upstream --out dist
python -m pip install --index-url https://download.pytorch.org/whl/cu126 'torch==2.13.0+cu126'
python -m pip install --find-links dist '.[native,vibe,merge]'
```

Native AR responses use the explicit continuous penalty domain. Read [the current lifecycle guide](LIFECYCLE.md).

The routed `yue2` lifecycle verifies the same core and ParticleGAN 0.18.1. The archived YuE2 0.4.2
lifecycle used ParticleGAN 0.16.0 and core 0.16.0 at
`317e0c1c1a234db5d440ab3fad97f50b62e0a04b`. Use the recorded product revision
and dependencies for its source-bound FULL and RAW packets. The [archive guide](REPRODUCE.md)
lists the earlier standalone cohorts.
