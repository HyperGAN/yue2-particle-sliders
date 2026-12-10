"""Archived YuE2 audio slider: cycle28 (anima-2b-v2) at every AR attention projection.

Fresh fits use ``yue2_sliders.joint2``; this backend keeps published cycle28
RAWs and FULL packets replaying.
"""
import json

import torch
from particle_sliders import anima_v2_audio as audio

from .backend import YuE2Backend, attention_targets
from .native_assets import LOCK, MODEL_REVISION, sources
from .response_binding import YuE2ARResponseAdapter
from .response_provider import prepare_rows

MODEL = 'yue2-3b'


def build(options, audio=audio):
    device = options.get('device', 'cpu' if options.get('dummy') else 'cuda:0')
    dummy = options.get('dummy', False)
    if options.get('revision', MODEL_REVISION) != MODEL_REVISION:
        raise ValueError('The YuE2 audio profile requires its pinned AR revision')
    if not dummy and not str(device).startswith('cuda:'):
        raise ValueError('The pinned YuE2 model requires CUDA bfloat16')
    if not dummy:
        from yue2.storage import resolve_model
        path = resolve_model("m-a-p/YuE2-3B", revision=MODEL_REVISION, cache_dir=options.get("cache_dir"),
                             local_files_only=True)
        if sources(path) != json.loads(LOCK.read_text())["model_sources_sha256"]:
            raise ValueError("YuE2 model or tokenizer differs from the pinned asset manifest")
    torch.random.default_generator.manual_seed(options.get('seed', 7))
    if torch.device(device).type == 'cuda':
        torch.cuda.default_generators[torch.device(device).index].manual_seed(options.get('seed', 7))
    backend = YuE2Backend(device=device, cache_dir=options.get('cache_dir'),
                          revision=MODEL_REVISION, dummy=dummy)
    identity = backend.identity
    if dummy:
        identity = {**identity, 'seed': options.get('seed', 7)}
    slider = audio.AudioSlider(attention_targets(backend.model))
    return audio.attach_response(slider, YuE2ARResponseAdapter, backend, identity)


def open_slider(path, model, identity):
    return audio.load_slider(path, attention_targets(model), MODEL, identity)


BACKEND, INFERENCE = audio.factories('yue2-anima-v2', 2048, build, prepare_rows)
