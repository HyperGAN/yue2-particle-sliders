"""CPU checks for the YuE2 samplers on the shared core (no torch, no GPU).

The native renderer is replaced by a recorder at ``run_native``: everything
up to the JSON request that sliders.ntcai.xyz's worker would pipe to
``yue2_sliders.merge_sample`` is real (slider resolution, union expansion,
calibration, the temporary dose union).
"""

import json
from pathlib import Path
import tomllib

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("safetensors")
pytest.importorskip("particle_slider_merging")
from safetensors.numpy import save_file  # noqa: E402

from particle_sliders.calibration import calibrate  # noqa: E402
from particle_sliders.sampling import registry  # noqa: E402
from particle_sliders.sampling.hub import Hub  # noqa: E402
from particle_sliders.sampling.runner import Runner  # noqa: E402
from particle_slider_merging.union import read_manifest  # noqa: E402

from yue2_sliders import sampler as yue  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TARGETS = ["model.layers.0.self_attn.q_proj", "model.layers.0.self_attn.v_proj"]


def paired(path, value, *, alpha=None, model=yue.MODEL, base="yue2-base-identity",
           method="fit-sweep+ranking", fmt=yue.JOINT2_AUDIO_FORMAT, targets=TARGETS, drop=None):
    """A header-faithful Studio audio RAW: shared-net branches plus a bank."""
    record = dict(format=fmt, model=model, base=base, formulation="particle-joint2-r16-v1",
                  targets=targets, completed_steps=1600, pg_version="0.17.0")
    if alpha is not None:
        record.update(calibrate(alpha, method=method))
    tensors = {"particles": np.full((4, 2), value, np.float32)}
    for target in targets:
        key = "adapters." + target.replace(".", "-")
        tensors[key + ".down.weight"] = np.full((16, 8), value, np.float32)
        tensors[key + ".up.weight"] = np.zeros((8, 16), np.float32)
    if drop:
        del tensors[drop]
    save_file(tensors, str(path), metadata={"audio_slider": json.dumps(record, sort_keys=True)})
    return path


def ftw(path, *, fmt=yue.FTW_FORMAT, formulation=yue.FTW_FORMULATION, alpha=None):
    targets = [f"model.layers.{i}.self_attn.{n}" for i in range(yue.FTW_LAYERS) for n in yue.PROJECTIONS]
    paired(path, 1.0, model=yue.FTW_MODEL, targets=targets, alpha=alpha)
    # Rewrite the record with FTW's own fields.
    record = dict(format=fmt, model=yue.FTW_MODEL, revision=yue.FTW_REVISION, base=yue.FTW_IDENTITY,
                  formulation=formulation, targets=targets, completed_steps=1600)
    if alpha is not None:
        record.update(calibrate(alpha, method="fit-sweep+ranking"))
    from safetensors.numpy import load_file
    save_file(load_file(str(path)), str(path), metadata={"audio_slider": json.dumps(record)})
    return path


class Recorder:
    """Stands in for the merge_sample subprocess and writes the song file."""

    def __init__(self):
        self.calls = []

    def __call__(self, native):
        adapter = native["adapter"]
        manifest = None
        if adapter and adapter.endswith("rack.safetensors"):
            manifest = read_manifest(adapter)
        self.calls.append({**native, "manifest": manifest})
        Path(native["output"]).write_bytes(b"ID3 fake mp3")
        return {"output": native["output"], "nsfw_level": "safe"}


@pytest.fixture
def renderer(monkeypatch):
    recorder = Recorder()
    monkeypatch.setattr(yue.Yue2Sampler, "run_native", lambda self, native: recorder(native))
    return recorder


@pytest.fixture
def runner(tmp_path):
    return Runner(yue.Yue2Sampler(), output_dir=tmp_path / "out")


def request(*sliders, seed=1709, **options):
    return {"schema": "particle-slider-sample-v1", "model": yue.MODEL, "prompt": "warm folk, acoustic guitar",
            "seed": seed, "sliders": list(sliders), "options": {"duration_sec": 10, **options}}


def test_entry_points_name_both_models():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    points = project["entry-points"]["particle_sliders.samplers"]
    assert points == {"yue2-3b": "yue2_sliders.sampler:Yue2Sampler",
                      "yue2-ftw-4.6b": "yue2_sliders.sampler:Yue2FtwSampler"}
    for model, target in points.items():
        module, _, name = target.partition(":")
        assert module == yue.__name__ and getattr(yue, name).info.model == model
    core = next(d for d in project["dependencies"] if d.startswith("particle-sliders-core"))
    assert "@105b6804fede1de032405f68797e7abe87a173d8#" in core


def test_describe_through_the_registry_and_hub(monkeypatch):
    monkeypatch.setattr(registry, "_extra", {yue.MODEL: yue.Yue2Sampler, yue.FTW_MODEL: yue.Yue2FtwSampler})
    described = {d["model"]: d for d in Hub(models=(yue.MODEL, yue.FTW_MODEL)).describe()}
    for model in (yue.MODEL, yue.FTW_MODEL):
        info = described[model]
        assert info["schema"] == "particle-slider-sampler-v1" and info["modality"] == "audio"
        assert info["composition"] == "rack" and info["merge_modes"] == ["exact"]
        assert info["comfyui"] == "plugin" and info["outputs"] == ["mp3"]
        assert info["links"]["code"] == "https://github.com/HyperGAN/yue2-particle-sliders"
        assert any("INT8" in n or "ComfyUI" in n for n in info["notes"])
    assert described[yue.MODEL]["links"]["model"] == "https://huggingface.co/m-a-p/YuE2-3B"
    assert described[yue.FTW_MODEL]["links"]["model"] == "https://huggingface.co/goldhub/YuE2-RS-FTW-4.6B"
    # Aliases resolve to the registered model.
    assert registry.open_sampler("yue2-ftw").info.model == yue.FTW_MODEL


def test_header_validation_reads_identity_and_refuses_foreign(tmp_path):
    sampler = yue.Yue2Sampler()
    identity = sampler.validate_adapter(paired(tmp_path / "a.safetensors", 1.0), yue.MODEL)
    assert identity["kind"] == "paired-audio" and identity["base"] == "yue2-base-identity"
    assert identity["layout"] == [[TARGETS[0], 8, 8], [TARGETS[1], 8, 8]]
    # Archived cycle28 and joint2 share the frozen base and layout (site audio merge rule).
    cycle = paired(tmp_path / "c.safetensors", 1.0, fmt=yue.CYCLE28_AUDIO_FORMAT)
    assert sampler.validate_adapter(cycle, yue.MODEL) == identity
    with pytest.raises(ValueError, match="trained on"):
        sampler.validate_adapter(paired(tmp_path / "ftw.safetensors", 1.0, model=yue.FTW_MODEL), yue.MODEL)
    with pytest.raises(ValueError, match="missing the branch"):
        sampler.validate_adapter(paired(tmp_path / "x.safetensors", 1.0,
                                        drop="adapters.model-layers-0-self_attn-v_proj.up.weight"), yue.MODEL)
    with pytest.raises(ValueError, match="serves"):
        sampler.validate_adapter(tmp_path / "a.safetensors", yue.FTW_MODEL)
    (tmp_path / "junk.safetensors").write_bytes(b"not a header")
    with pytest.raises(ValueError):
        sampler.validate_adapter(tmp_path / "junk.safetensors", yue.MODEL)
    save_file({"w": np.zeros(2, np.float32)}, str(tmp_path / "bare.safetensors"))
    with pytest.raises(ValueError, match="not a YuE2 adapter"):
        sampler.validate_adapter(tmp_path / "bare.safetensors", yue.MODEL)


def test_ftw_header_validation(tmp_path):
    sampler = yue.Yue2FtwSampler()
    shared = sampler.validate_adapter(ftw(tmp_path / "s.safetensors"), yue.FTW_MODEL)
    assert shared["format"] == yue.FTW_FORMAT and shared["base"] == yue.FTW_IDENTITY
    routed = sampler.validate_adapter(ftw(tmp_path / "r.safetensors", fmt=yue.FTW_ROUTED_FORMAT,
                                          formulation=yue.FTW_ARCHIVED_FORMULATION), yue.FTW_MODEL)
    assert routed["formulation"] != shared["formulation"]  # an exact union refuses this mix
    with pytest.raises(ValueError, match="FTW"):
        sampler.validate_adapter(paired(tmp_path / "3b.safetensors", 1.0), yue.FTW_MODEL)


def test_release_header_validation(tmp_path):
    from yue2_sliders.defaults import MODEL_ID, UPSTREAM_REVISION

    arch = dict(num_hidden_layers=1, hidden_size=8)
    targets = [f"model.layers.0.self_attn.{n}" for n in yue.PROJECTIONS]
    tensors = {}
    for path in targets:
        prefix = "adapters." + path.replace(".", "-")
        tensors.update({prefix + ".lora_down.weight": np.zeros((4, 8), np.float32),
                        prefix + ".lora_up.weight": np.zeros((8, 4), np.float32),
                        prefix + ".alpha": np.array(8.0, np.float32)})
    record = dict(format=yue.RELEASE_FORMATS[0], model_id=MODEL_ID, upstream_revision=UPSTREAM_REVISION,
                  architecture=arch, targets=targets, model_identity={"sha256": "abc"})
    save_file(tensors, str(tmp_path / "r.safetensors"), metadata={"yue2_particle_sliders": json.dumps(record)})
    identity = yue.Yue2Sampler().validate_adapter(tmp_path / "r.safetensors", yue.MODEL)
    assert identity["kind"] == "release" and identity["architecture"] == arch


def test_base_render_has_no_adapter(runner, renderer):
    receipt = runner.sample(request())
    (call,) = renderer.calls
    assert call["adapter"] is None and call["strength"] == 0.0 and receipt["rack"] == []
    assert call["scene"] == {"prompt": "warm folk, acoustic guitar", "lyrics": "[Instrumental]",
                             "seed": 1709, "duration_sec": 10.0, "modality": "audio"}
    assert call["model"] == yue.MODEL and receipt["route"] == "base" and receipt["format"] == "mp3"


def test_single_slider_reaches_the_runtime_at_strength_times_alpha(runner, renderer, tmp_path):
    slider = paired(tmp_path / "a.safetensors", 1.0, alpha=0.75)
    receipt = runner.sample(request(f"{slider}:2"))
    (call,) = renderer.calls
    assert call["adapter"] == str(slider.resolve()) and call["strength"] == 1.5
    assert receipt["rack"][0]["alpha"] == 0.75 and receipt["rack"][0]["dose"] == 1.5
    assert receipt["native_strength"] == 1.5 and receipt["route"] == "single"
    assert "strict_music_vibe" not in call  # prompt-pair slider: the site's default profile


def test_two_sliders_render_one_dose_union_at_strength_one(runner, renderer, tmp_path):
    a = paired(tmp_path / "a.safetensors", 1.0, alpha=2.0)
    b = paired(tmp_path / "b.safetensors", 3.0, alpha=0.5)
    receipt = runner.sample(request(f"{a}:0.5", f"{b}:-1"))
    (call,) = renderer.calls
    assert call["strength"] == 1.0 and receipt["route"] == "union"
    weights = sorted(leaf["weight"] for leaf in call["manifest"]["leaves"])
    assert weights == [-0.5, 1.0]  # each weight is strength x that slider's alpha
    assert sorted(leaf["dose"] for leaf in receipt["rack"]) == [-0.5, 1.0]


def test_saved_exact_merge_renders_like_its_rack(runner, renderer, tmp_path):
    a = paired(tmp_path / "a.safetensors", 1.0, alpha=2.0)
    b = paired(tmp_path / "b.safetensors", 3.0, alpha=0.5)
    merged = runner.merge([f"{a}:0.5", f"{b}:-1"])
    assert merged["mode"] == "exact" and merged["leaf_count"] == 2
    rack = runner.sample(request(f"{a}:0.5", f"{b}:-1", lyrics="[verse]\nla"))
    union = runner.sample(request(f"{merged['output']}:1", lyrics="[verse]\nla"))
    assert rack["rack"] == union["rack"]
    first, second = renderer.calls
    assert first["manifest"]["leaves"] == second["manifest"]["leaves"]
    # Half strength on the merge halves every dose, alpha intact.
    runner.sample(request(f"{merged['output']}:0.5", seed=2))
    assert sorted(l["weight"] for l in renderer.calls[-1]["manifest"]["leaves"]) == [-0.25, 0.5]


def test_merge_refuses_mixed_models(runner, tmp_path):
    from particle_sliders.sampling import RequestError

    a = paired(tmp_path / "a.safetensors", 1.0, alpha=1.0)
    other = paired(tmp_path / "o.safetensors", 1.0, base="another-base", alpha=1.0)
    with pytest.raises((ValueError, RequestError), match="cohorts differ"):
        runner.merge([str(a), str(other)])


def test_music_vibe_sliders_replay_under_the_strict_profile(runner, renderer, tmp_path):
    vibe = paired(tmp_path / "v.safetensors", 1.0, alpha=0.5, method=yue.MUSIC_VIBE_METHOD)
    runner.sample(request(str(vibe)))
    assert renderer.calls[-1]["strict_music_vibe"] is True and renderer.calls[-1]["strength"] == 0.5
    runner.sample(request(deterministic=True))
    assert renderer.calls[-1]["strict_music_vibe"] is True


def test_runtime_options_come_from_the_environment(runner, renderer, monkeypatch):
    monkeypatch.setenv("YUE2_SAMPLER_OPTIONS", json.dumps({"cache_dir": "/models", "device": "cuda:1"}))
    runner.sample(request())
    assert renderer.calls[-1]["options"] == {"cache_dir": "/models", "device": "cuda:1"}
    monkeypatch.setenv("YUE2_SAMPLER_OPTIONS", json.dumps({"output": "/etc"}))
    from particle_sliders.sampling import RequestError
    with pytest.raises(RequestError, match="YUE2_SAMPLER_OPTIONS"):
        runner.sample(request(seed=4))


def test_bad_requests_are_refused_before_rendering(runner, renderer):
    from particle_sliders.sampling import RequestError

    for bad in ({"tempo": 3}, {"duration_sec": 0}, {"lyrics": 4}, {"format": "wav"}):
        with pytest.raises(RequestError):
            runner.sample({**request(), "options": bad})
    with pytest.raises(RequestError):
        runner.sample({**request(), "negative_prompt": "drums"})
    assert renderer.calls == []


def test_ftw_rack_keeps_its_model(tmp_path, renderer):
    runner = Runner(yue.Yue2FtwSampler(), output_dir=tmp_path / "out")
    slider = ftw(tmp_path / "f.safetensors", alpha=1.25)
    runner.sample({**request(str(slider)), "model": "yue2-ftw"})
    assert renderer.calls[-1]["model"] == yue.FTW_MODEL and renderer.calls[-1]["strength"] == 1.25


def test_subprocess_receipt_is_the_last_stdout_line(tmp_path, monkeypatch):
    sampler = yue.Yue2Sampler()
    out = tmp_path / "song.mp3"
    script = tmp_path / "fake_renderer.py"
    script.write_text("import json, sys\nreq = json.load(sys.stdin)\nopen(req['output'], 'wb').write(b'x')\n"
                      "print('log line')\nprint(json.dumps({'output': req['output'], 'nsfw_level': 'safe'}))\n")
    import sys
    monkeypatch.setattr(sampler, "command", (sys.executable, str(script)))
    assert sampler.run_native({"output": str(out)}) == {"output": str(out), "nsfw_level": "safe"}


def test_torch_constants_match_the_native_modules():
    pytest.importorskip("torch")
    from particle_sliders import anima_v2_audio, joint2, joint2_audio

    from yue2_sliders import ftw, merge

    assert (yue.JOINT2_AUDIO_FORMAT, yue.CYCLE28_AUDIO_FORMAT) == (joint2_audio.FORMAT, anima_v2_audio.FORMAT)
    assert set(yue.RELEASE_FORMATS) == merge.RELEASE_FORMATS and yue.MODEL == merge.MODEL
    assert (yue.FTW_MODEL, yue.FTW_MODEL_ID, yue.FTW_REVISION) == (ftw.MODEL, ftw.MODEL_ID, ftw.REVISION)
    assert (yue.FTW_FORMAT, yue.FTW_ROUTED_FORMAT) == (ftw.FORMAT, ftw.ROUTED_FORMAT)
    assert (yue.FTW_FORMULATION, yue.FTW_ARCHIVED_FORMULATION) == (ftw.FORMULATION, ftw.ARCHIVED_FORMULATION)
    assert yue.FTW_IDENTITY == ftw.MODEL_IDENTITY and yue.FTW_FORMULATION == joint2.PROFILE
