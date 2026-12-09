import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from yue2_sliders import ftw
from yue2_sliders.backend import TinyYuE2, _TinyConfig, attention_targets
from yue2_sliders.response_native import NativeOwner
from yue2_sliders.slider import ParticleSlider


def test_ftw_raw_rack_checks_the_base_and_restores_all_projections(tmp_path):
    host = TinyYuE2(_TinyConfig(num_hidden_layers=38)).eval()
    runtime = SimpleNamespace(model=host, identity=ftw.MODEL_IDENTITY)
    owner = NativeOwner(
        host, slider_factory=lambda model: ParticleSlider(model, ftw.stamp())
    )
    slider = owner.attach_slider(host)
    with torch.no_grad():
        for adapter in slider.adapters.values():
            adapter.lora_up.weight.fill_(0.05)
    path = tmp_path / "ftw.safetensors"
    header = {
        "format": ftw.FORMAT,
        "model": ftw.MODEL,
        "revision": ftw.REVISION,
        "base": ftw.MODEL_IDENTITY,
        "formulation": ftw.FORMULATION,
        "targets": slider.target_names,
        "completed_steps": 1,
        "pg_version": ftw.PG_VERSION,
    }
    save_file(slider.state_dict(), path, metadata={"audio_slider": json.dumps(header)})
    owner.close()
    probe = torch.randn(2, 32)
    targets = list(attention_targets(host).values())
    base = targets[-1](probe)
    with ftw.release_rack(runtime, [(path, 1.0)]) as scale:
        with scale(0):
            torch.testing.assert_close(targets[-1](probe), base, rtol=0, atol=0)
        with scale(1):
            assert not torch.equal(targets[-1](probe), base)
    assert all("forward" not in vars(target) for target in targets)
    with pytest.raises(ValueError, match="pinned 38-layer"):
        ftw.validate(path, "yue2-3b")
    with (
        pytest.raises(ValueError, match="original base"),
        ftw.release_rack(SimpleNamespace(model=host, identity={}), [(path, 1.0)]),
    ):
        pytest.fail("a foreign checkpoint must be rejected before attachment")


def test_ftw_prepares_both_captions_with_the_recorded_semantic_history():
    history = [151701, 151702, 151703, 151704]
    native = SimpleNamespace(
        backend=SimpleNamespace(
            prefix=lambda caption, lyrics: [100 if caption == "baseline" else 200, 300],
        ),
        model=SimpleNamespace(config=SimpleNamespace(max_position_embeddings=128)),
        prepare=lambda row: row,
    )
    [row] = ftw.prepare_rows(native, {
        "rows": [{
            "neutral": "baseline", "positive": "target",
            "lyrics": "A shared line", "history_ids": history,
        }],
    })
    assert row.neutral_ids == (100, 300, *history)
    assert row.positive_ids == (200, 300, *history)
    assert row.history_tokens == len(history)
