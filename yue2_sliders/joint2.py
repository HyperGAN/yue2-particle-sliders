"""Current YuE2 audio slider: the joint2 winner at every AR attention projection.

Shared-net rank-16 branches on every Q/K/V/O projection with one shared
width-384 mixing net and the 256x4 bank, the joint2 comparator critic and
ParticleGAN 0.18.0 ``unified_v20``. Archived cycle28 RAWs load through
``yue2_sliders.anima_v2``.
"""
from particle_sliders import joint2_audio as audio

from .anima_v2 import MODEL, attention_targets, prepare_rows  # noqa: F401
from .anima_v2 import build as _build


def build(options):
    return _build(options, audio)


def open_slider(path, model, identity):
    return audio.load_slider(path, attention_targets(model), MODEL, identity)


BACKEND, INFERENCE = audio.factories('yue2-joint2', 2048, build, prepare_rows)
