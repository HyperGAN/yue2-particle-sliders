import pytest
import torch
from safetensors.torch import save_file

pytest.importorskip("particle_slider_merging.union")
import json
from types import SimpleNamespace

from particle_slider_merging.task import merge

from yue2_sliders.backend import TinyYuE2, architecture_of, attention_targets
from yue2_sliders.defaults import MODEL_ID, UPSTREAM_REVISION
from yue2_sliders.merge import merge as provider
from yue2_sliders.merge import release_rack
from yue2_sliders.slider import ParticleSlider
from yue2_sliders.stamp import locked_stamp


def weights(tmp_path, seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = TinyYuE2()
        slider = ParticleSlider(model, locked_stamp()[0])
        with torch.no_grad():
            for branch in slider.adapters.values():
                branch.lora_up.weight.normal_(std=0.05)
        record = {
            "format": "yue2-particle-sliders-routed-ar-v1",
            "model_id": MODEL_ID,
            "upstream_revision": UPSTREAM_REVISION,
            "dummy": True,
            "rank": 8,
            "alpha": 8.0,
            "particles": 128,
            "particle_dim": 4,
            "architecture": architecture_of(model),
            "targets": slider.target_names,
        }
        path = tmp_path / f"source-{seed}.safetensors"
        save_file(
            slider.state_dict(),
            str(path),
            metadata={"yue2_particle_sliders": json.dumps(record)},
        )
        return path


def test_published_signed_merge_keeps_every_target_and_restores_base(tmp_path):
    model = TinyYuE2().eval()
    host = SimpleNamespace(model=model, dummy=True, identity={})
    inputs = torch.randn(3, 32)
    targets = list(attention_targets(model).values())

    def sample():
        return torch.stack([layer(inputs) for layer in targets])

    base = sample()
    left, right = weights(tmp_path, 13), weights(tmp_path, 18)
    output = tmp_path / "combined.safetensors"
    merge("yue2-3b", [(left, -0.75), (right, 0.5)], output, provider=provider)
    deltas = []
    for source in (left, right):
        with release_rack(host, [(source, 1.0)]) as scaled, scaled(1.0):
            deltas.append(sample() - base)
    with release_rack(host, [(output, 1.0)]) as scaled:
        for alpha in (0.0, 0.25, 1.0):
            with scaled(alpha):
                torch.testing.assert_close(
                    sample(),
                    base + alpha * (-0.75 * deltas[0] + 0.5 * deltas[1]),
                    rtol=1e-5,
                    atol=5e-7,
                )
    assert all("forward" not in vars(layer) for layer in targets)
    torch.testing.assert_close(sample(), base, rtol=0, atol=0)


def test_raw_seed_identity_requires_the_same_frozen_model():
    from yue2_sliders.merge import raw_cohort

    def packet(seed, digest):
        return {
            "specification": {
                "configuration": {
                    "base_seed": seed,
                    "architecture": {"hidden_size": 2048},
                },
                "identity": {
                    "model": {"base_seed": seed, "frozen_base_sha256": digest}
                },
            }
        }

    assert raw_cohort(packet(13, "0" * 64)) == raw_cohort(packet(81, "0" * 64))
    assert raw_cohort(packet(13, "0" * 64)) != raw_cohort(packet(81, "1" * 64))
    inconsistent = packet(13, "0" * 64)
    inconsistent["specification"]["configuration"]["base_seed"] = 81
    with pytest.raises(ValueError, match="consistent source seed"):
        raw_cohort(inconsistent)


@pytest.mark.parametrize("profile", ["joint2", "anima_v2"])
def test_paired_audio_raws_load_by_their_recorded_format(tmp_path, profile):
    from importlib import import_module

    from yue2_sliders.merge import paired_profile, validate

    audio = import_module(f"particle_sliders.{profile}_audio")
    model = TinyYuE2().eval().requires_grad_(False)
    identity = {"dummy": True, "seed": 5}
    source = audio.AudioSlider(attention_targets(model))
    try:
        with torch.no_grad():
            for layer in source.adapters.values():
                layer.up.weight.normal_(std=0.05)
    finally:
        source.close()
    record = dict(format=audio.FORMAT, model="yue2-3b", formulation=audio.profile.geometry(),
                  base=identity, targets=source.targets, completed_steps=1,
                  pg_version=audio.profile.PG_VERSION)
    path = tmp_path / "paired.safetensors"
    save_file({k: v.detach().float().contiguous() for k, v in source.state_dict().items()}, str(path),
              metadata={"audio_slider": json.dumps(record, sort_keys=True)})
    assert paired_profile(path)[0] is audio
    assert validate(path, "yue2-3b")["format"] == audio.FORMAT
    probe = torch.randn(2, 32)
    target = list(attention_targets(model).values())[-1]
    base = target(probe)
    with release_rack(SimpleNamespace(model=model, identity=identity), [(path, 1.0)]) as scale:
        with scale(0):
            torch.testing.assert_close(target(probe), base, rtol=0, atol=0)
        with scale(1):
            assert not torch.equal(target(probe), base)
    assert torch.equal(target(probe), base)

    # 0.18.0 and 0.18.1 share a preset. The engine stamp still separates their unions.
    previous = tmp_path / "previous.safetensors"
    record.update(pg_version="0.18.0", formulation=audio.profile.geometry(pg_version="0.18.0"))
    save_file({k: v.detach().float().contiguous() for k, v in source.state_dict().items()}, previous,
              metadata={"audio_slider": json.dumps(record)})
    assert validate(previous, "yue2-3b")["pg_version"] == "0.18.0"
    runtime = SimpleNamespace(model=model, identity=identity)
    with release_rack(runtime, [(previous, 1.0)]) as scale, scale(1):
        assert not torch.equal(target(probe), base)
    with pytest.raises(ValueError, match="cohorts differ"):
        merge("yue2-3b", [(previous, 1.), (path, 1.)], tmp_path / "mixed.safetensors", provider=provider)
    with pytest.raises(ValueError, match="ParticleGAN release"):
        with release_rack(runtime, [(previous, 1.), (path, 1.)]):
            pytest.fail("mixed releases reached renderer")
