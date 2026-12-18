import json
import os
import subprocess
import sys
from contextlib import contextmanager
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from yue2_sliders import ftw, merge_sample
from yue2_sliders.native_assets import MODEL_REVISION


def test_paired_safetensors_with_zip_prefix_keeps_its_own_alpha(tmp_path):
    import torch
    from particle_sliders.calibration import calibrate
    from safetensors.torch import save_file

    from yue2_sliders.merge import calibrated, is_cycle28, is_raw

    left, right = tmp_path / "a.safetensors", tmp_path / "b.safetensors"
    for path, alpha in ((left, 2.5), (right, 0.5)):
        record = calibrate(alpha, method="test")
        save_file({"v": torch.ones(1)}, str(path), metadata={"audio_slider": json.dumps(record)})

    # Pad only the JSON header to a legal length whose first two bytes spell PK.
    data = left.read_bytes()
    offset = 8 + int.from_bytes(data[:8], "little")
    header = data[8:offset].ljust(19280, b" ")
    left.write_bytes(len(header).to_bytes(8, "little") + header + data[offset:])
    assert left.read_bytes()[:2] == b"PK"
    assert not is_raw(left)
    assert is_cycle28(left)
    assert calibrated([(left, 0.5), (right, -0.5)]) == [(left, 1.25), (right, -0.25)]


@pytest.mark.parametrize("adapter_kind", ["raw", "raw-union", "release", "ftw"])
def test_matched_audio_uses_the_bound_model_and_clock_at_zero(
    tmp_path, monkeypatch, capsys, adapter_kind
):
    raw = tmp_path / "raw.pt"
    with ZipFile(raw, "w") as archive:
        archive.writestr("payload", b"checkpoint")
    union = adapter_kind == "raw-union"
    is_ftw = adapter_kind == "ftw"
    release = adapter_kind in ("release", "ftw")
    model_id = ftw.MODEL if is_ftw else "yue2-3b"
    revision = ftw.REVISION if is_ftw else MODEL_REVISION
    identity = ftw.MODEL_IDENTITY if is_ftw else "pinned-mot"
    adapter = raw if adapter_kind == "raw" else tmp_path / "adapter.safetensors"
    if release:
        adapter.write_bytes(b"release")
    model = object()
    active = 0.0
    stages = []

    @contextmanager
    def open_union(path, *, model):
        assert path == adapter and model == "yue2-3b"
        yield [(raw, 1.0)]

    @contextmanager
    def scaled(gain):
        nonlocal active
        old, active = active, gain
        try:
            yield
        finally:
            active = old

    class Native:
        def response(self):
            pytest.fail("a finished audio sample should use the native semantic sampler")

    native = Native()
    native.backend = SimpleNamespace(dummy=False, identity="pinned-mot")
    native.model = model

    @contextmanager
    def open_bound(path, *, options, operation, native_request):
        assert path == adapter
        assert options == {"device": "cpu", "revision": MODEL_REVISION}
        assert operation == "response" and native_request == {"token_ids": [1]}
        stages.append("bound")
        yield SimpleNamespace(
            binding=SimpleNamespace(response=native.response, network=SimpleNamespace(scaled=scaled))
        )
        stages.append("unbound")

    @contextmanager
    def open_release(runtime, sources):
        assert release and runtime.model is model and runtime.identity == identity
        assert sources == [(adapter, 1.0)]
        stages.append("bound")
        yield scaled
        stages.append("unbound")

    class Pipeline:
        def __init__(self):
            self.weights = {"mot": identity}

        @classmethod
        @contextmanager
        def from_pretrained(cls, base, *, revision, vae_revision, **kwargs):
            assert base == (ftw.MODEL_ID if is_ftw else merge_sample.MODEL_ID)
            assert revision == (ftw.REVISION if is_ftw else MODEL_REVISION)
            assert vae_revision == "decoder-v1"
            assert kwargs["backend"] == "torch-eager"
            stages.append("pipeline")
            yield cls()

        def _load_model(self):
            assert release
            self._model = model
            return model

        def plan(self, *, request):
            assert self._model is model
            return request

        def generate_semantic(self, plan, *, sampling):
            assert self._model is model
            assert (plan.style, plan.lyrics, plan.seed, plan.cot) == (
                "quiet piano", "one verse", 17, "off"
            )
            assert sampling == {"max_tokens": 3, "min_tokens": 3}
            stages.append(("semantic", active))
            return 1 + active

        def synthesize(self, semantic):
            assert active == 0
            return semantic

        def decode(self, value):
            assert active == 0
            assert self._model is None
            assert stages[-1] == "unbound"
            stages.append("decoded")
            return [value]

    monkeypatch.setitem(sys.modules, "yue2", SimpleNamespace(YuE2Pipeline=Pipeline))
    monkeypatch.setitem(sys.modules, "yue2.protocol", SimpleNamespace(SongRequest=SimpleNamespace))
    monkeypatch.setitem(
        sys.modules,
        "particle_slider_merging.union",
        SimpleNamespace(is_union=lambda path: union, open_union=open_union),
    )
    monkeypatch.setitem(
        sys.modules,
        "particle_sliders.inference",
        SimpleNamespace(open_inference=open_bound if not union else None,
                        read_inference=lambda path: {"specification": {"backend": "yue2"}}),
    )
    if union:
        monkeypatch.setattr(merge_sample, "open_merged", open_bound)
    monkeypatch.setattr(merge_sample, "release_rack", open_release)
    monkeypatch.setattr(ftw, "release_rack", open_release)
    monkeypatch.setattr(ftw, "staged_model", lambda opts: None)
    monkeypatch.setattr(
        merge_sample, "_configure_raw_worker", lambda: stages.append("profile"), raising=False
    )
    monkeypatch.setattr(merge_sample, "encoder", lambda opts: "ffmpeg")

    def write_wave(path, samples, rate):
        assert rate == 48000
        path.write_bytes(str(samples[0]).encode())

    def encode(argv, *, check):
        assert check
        wav = Path(argv[argv.index("-i") + 1])
        Path(argv[-1]).write_bytes(wav.read_bytes())

    monkeypatch.setitem(sys.modules, "soundfile", SimpleNamespace(write=write_wave))
    monkeypatch.setattr(merge_sample.subprocess, "run", encode)
    monkeypatch.setattr(sys, "argv", ["yue2-merge-sample"])

    def run(strength, revision=revision):
        output = tmp_path / f"{strength}.mp3"
        request = {
            "model": model_id,
            "scene": {"prompt": "quiet piano", "lyrics": "one verse", "seed": 17, "duration_sec": 0.12},
            "adapter": str(adapter),
            "output": str(output),
            "strength": strength,
            "options": {"device": "cpu", "revision": revision, "vae_revision": "decoder-v1"},
        }
        monkeypatch.setattr(sys, "stdin", StringIO(json.dumps(request)))
        merge_sample.main()
        assert json.loads(capsys.readouterr().out)["output"] == str(output)
        return output

    for strength, expected in [(0.0, b"1.0"), (0.5, b"1.5")]:
        output = run(strength)
        assert output.read_bytes() == expected
    profile = [] if release else ["profile"]
    assert stages == [
        *profile, "pipeline", "bound", ("semantic", 0.0), "unbound", "decoded",
        *profile, "pipeline", "bound", ("semantic", 0.5), "unbound", "decoded",
    ]

    if not release:
        native.backend.identity = "other-weights"
        output = tmp_path / "0.0.mp3"
        output.unlink()
        with pytest.raises(ValueError, match="different model identities"):
            run(0.0)
        assert not output.exists()
        stages.clear()
        with pytest.raises(ValueError, match="requires its exact model revision"):
            run(0.0, revision=None)
        assert stages == []


def test_raw_sample_worker_selects_the_recorded_strict_profile():
    code = """
from yue2_sliders.merge_sample import _configure_raw_worker
from yue2_sliders.native_assets import NUMERICAL_PROFILE, numerical_profile

_configure_raw_worker()
assert numerical_profile({"native_numerical_profile": NUMERICAL_PROFILE})["profile"] == NUMERICAL_PROFILE
"""
    subprocess.run([sys.executable, "-c", code], check=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""))


def test_release_drops_the_last_ar_reference_before_decoder_load():
    import weakref

    class Model:
        pass

    model = Model()
    model.callback = model
    prior = weakref.ref(model)
    pipe = SimpleNamespace(_model=model, _vae=object())
    original_vae = pipe._vae
    del model
    merge_sample.release_for_decode(pipe)
    assert prior() is None
    assert pipe._vae is original_vae
