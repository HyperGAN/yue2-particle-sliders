# Installation cohorts

Install this checkout in a fresh Python 3.11 or later environment. The current
`yue2-joint2` backend trains `particle-joint2-r16-v1` on core 0.17.0
(`d19d5736`) and ParticleGAN 0.17.0 with the `unified_v17` recipe. The same
install replays archived cycle28 RAWs through `yue2-anima-v2`.

```sh
python -m pip install '.[test]'
```

Native AR responses use the explicit continuous penalty domain. Read [the current lifecycle guide](LIFECYCLE.md).

The routed `yue2` lifecycle verifies the same core and ParticleGAN 0.17.0. The archived YuE2 0.4.2
lifecycle used ParticleGAN 0.16.0 and core 0.16.0 at
`317e0c1c1a234db5d440ab3fad97f50b62e0a04b`. Use the recorded product revision
and dependencies for its source-bound FULL and RAW packets. The [archive guide](REPRODUCE.md)
lists the earlier standalone cohorts.
