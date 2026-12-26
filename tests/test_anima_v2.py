"""The native audio profiles, FULL continuation and both RAW exports agree.

The fresh joint2 backend and the archived cycle28 backend run the same checks.
"""
from types import SimpleNamespace

import pytest
import torch

from particle_sliders import anima_v2_audio, joint2_audio
from particle_sliders.anima_v2 import PairedFormCritic, pair_condition
from particle_sliders.inference import open_inference
from particle_sliders.joint2 import JointComparatorCritic
from particle_sliders.lifecycle import SessionConfig, read_packet
from particle_sliders.response import open_response
from yue2_sliders import anima_v2, joint2

PROFILES = {
    "joint2": SimpleNamespace(host=joint2, audio=joint2_audio, critic=JointComparatorCritic,
                              formulation="particle-joint2-r16-v1"),
    "cycle28": SimpleNamespace(host=anima_v2, audio=anima_v2_audio, critic=PairedFormCritic,
                               formulation="anima-2b-v2"),
}


@pytest.fixture(params=sorted(PROFILES))
def profile(request):
    return PROFILES[request.param]


@pytest.fixture
def config(profile):
    rows = [dict(neutral="plain strings", positive="dry harpsichord", lyrics=part) for part in ("verse", "chorus")]
    return SessionConfig(profile.host.BACKEND.name, "native-audio-test", dummy=True,
        rows=rows, steps=2, seed=17, batch=2, formulation=profile.formulation)


def test_installed_current_backend_and_raw_load_at_zero_updates(config):
    with open_response(config) as run:
        game = run.game
        assert game.signature["pg_version"] == "0.20.1"
        assert game.recipe.critic_formulation == "unified_v22"
        assert game.recipe.optimizer_family == "unified_v22_equil"
        ids = list(game.rows[0].row.neutral_ids)
        expected = game.backend._response(ids, scale=1.).detach().clone()
        artifact = run.export_inference()
        assert artifact["origin"]["completed_steps"] == 0
        assert artifact["origin"]["pg_version"] == "0.20.1"

    with open_inference(artifact, operation="response") as reopened:
        assert torch.equal(expected, reopened.response(ids=ids, strength=1.))


def test_two_updates_and_native_replay(tmp_path, config, profile):
    host, audio = profile.host, profile.audio
    full = tmp_path / "training.pt"
    raw = tmp_path / "raw.pt"
    weights = tmp_path / "slider.safetensors"
    with host.BACKEND.open(config) as run:
        game = run.game
        assert game.signature["pg_version"] == "0.20.1"
        assert game.prior.z is game.backend.slider.particles
        assert tuple(game.prior.z.shape) == (256, 4)
        assert isinstance(game.critic, profile.critic)
        assert game.sigma == .15 and game.response_scale == 1.
        row = game.rows[0]
        torch.testing.assert_close(game.provider.conditions(torch.tensor([0])),
                                   pair_condition(row.target, row.neutral))
        run.train(stop_after=1)
        run.checkpoint(full)
        run.train()
        expected = game.export_state_dict()["network"]

    with host.BACKEND.open(config) as run:
        run.restore(read_packet(full))
        run.train()
        assert all(torch.equal(v, expected[k]) for k,v in run.game.network.state_dict().items())
        row = run.game.rows[0].row
        edited = run.game.backend._response(row.neutral_ids, scale=1.).detach()
        base = run.game.backend._response(row.neutral_ids, scale=0.).detach()
        assert not torch.equal(edited, base)
        run.export_inference(raw)
        audio.write_slider(run, weights, host.MODEL)

    with open_inference(raw, backend=host.INFERENCE, operation="response") as session:
        assert torch.equal(edited, session.response(ids=list(row.neutral_ids)))
        assert torch.equal(base, session.response(ids=list(row.neutral_ids), strength=0.))
        native = session.binding.audio_native
        with native.network.scaled(0.), audio.load_slider(weights, host.attention_targets(native.model),
                host.MODEL, native.model_identity) as slider, slider.scaled(1.):
            assert torch.equal(edited, native._hidden(row.neutral_ids).float())


def test_vibe_delivers_only_the_final_joint2_candidate(tmp_path):
    pytest.importorskip("particle_sliders_vibe")
    from functools import partial
    from particle_sliders.export_v2 import EXPORT_V2, verify_receipt
    from particle_sliders_vibe import read_json, write_json
    from particle_sliders_vibe.music_native import train_raw, write_candidate

    rows = [dict(neutral="plain", positive="bright", lyrics=part) for part in ("verse", "chorus")]
    write_json(tmp_path / "fit-inputs.json", {"rows": rows})
    checkpoints = train_raw(
        tmp_path, joint2.BACKEND.name, dict(dummy=True, formulation=PROFILES["joint2"].formulation),
        rows, 2, 17, lambda *_: None, open_fit=joint2.BACKEND.open,
        export=partial(write_candidate, model=joint2.MODEL),
    )
    first, final = [tmp_path / entry["path"] for entry in checkpoints]
    assert "export_v2" not in read_json(first.with_name("receipt.json"))
    proof = verify_receipt(final)
    assert proof["policy"] == EXPORT_V2 and proof["sha256"] == checkpoints[-1]["sha256"]
    assert proof == read_json(final.with_name("receipt.json"))["export_v2"]
    assert proof["report"]["num_groups"] == 2
    assert joint2_audio.read_record(final)["completed_steps"] == 2
