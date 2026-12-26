import json
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from yue2_sliders import ftw
from yue2_sliders.backend import TinyYuE2, YuE2Backend, _TinyConfig, attention_targets
from yue2_sliders.response_native import NativeOwner
from yue2_sliders.slider import ParticleSlider


@pytest.mark.parametrize("formulation", [ftw.FORMULATION, ftw.ARCHIVED_FORMULATION])
def test_ftw_raw_rack_checks_the_base_and_restores_all_projections(tmp_path, formulation):
    host = TinyYuE2(_TinyConfig(num_hidden_layers=38)).eval()
    runtime = SimpleNamespace(model=host, identity=ftw.MODEL_IDENTITY)
    owner = NativeOwner(
        host, slider_factory=lambda model: ParticleSlider(model, ftw.stamp_for(formulation))
    )
    slider = owner.attach_slider(host)
    with torch.no_grad():
        for adapter in slider.adapters.values():
            adapter.lora_up.weight.fill_(0.05)
    path = tmp_path / "ftw.safetensors"
    header = {
        "format": ftw.ROUTED_FORMAT,
        "model": ftw.MODEL,
        "revision": ftw.REVISION,
        "base": ftw.MODEL_IDENTITY,
        "formulation": formulation,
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


def test_ftw_trains_the_current_stamp_and_loads_the_archived_one():
    from particle_sliders import joint_softmin_formulation, winning_formulation

    assert ftw.stamp() is winning_formulation()
    assert ftw.stamp().formulation_id == ftw.FORMULATION == "particle-joint2-r16-v1"
    assert ftw.stamp().spec["critic"] == "joint2"
    archived = ftw.archived_stamp()
    assert archived.formulation_id == joint_softmin_formulation().formulation_id == "particle-joint-1600-v1"
    assert archived.spec["critic"] == "joint"
    settings = ftw.fixed_settings()
    assert (settings["rank"], settings["alpha"]) == (16, 8.0)
    assert (settings["generator_lr"], settings["critic_lr"], settings["prior_lr"]) == (
        archived.spec["g_lr"], archived.spec["d_lr"], archived.spec["particle_lr"])
    with pytest.raises(ValueError, match="Unknown FTW formulation"):
        ftw.stamp_for("anima-2b-v2")


def test_ftw_shared_game_full_resume_and_rack(tmp_path, monkeypatch):
    from particle_sliders import joint2
    from particle_sliders.export_v2 import export_weights, verify_receipt, write_receipt
    from particle_sliders.joint2_game import Joint2Game
    from particle_sliders.lifecycle import SessionConfig, read_packet

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(64)
        host = YuE2Backend(dummy=True)
        host.model = TinyYuE2(_TinyConfig(hidden_size=128, num_hidden_layers=38)).eval().requires_grad_(False)
    host.prefix = lambda text, lyrics: [1, {"neutral": 2, "target": 3}[text]]
    host.identity = ftw.MODEL_IDENTITY
    monkeypatch.setattr(ftw, "YuE2Backend", lambda *args, **kwargs: host)
    capabilities = replace(ftw.BACKEND.capabilities, response_shape=(1, 128))
    backend = replace(ftw.BACKEND, capabilities=capabilities, validate=lambda options: None)
    rows = [dict(neutral="neutral", positive="target", lyrics="line", history_ids=[i]) for i in (4, 5)]
    config = SessionConfig(ftw.MODEL, "ftw-test", device="cpu", steps=2, rows=rows,
                           formulation=ftw.FORMULATION)
    projected = list(attention_targets(host.model).values())
    with backend.open(config) as run:
        game = run.game
        slider = game.backend.slider
        assert isinstance(game, Joint2Game)
        for key, value in joint2.geometry().items():
            assert game.signature["formulation"][key] == value
        assert len(slider.adapters) == 152
        assert {id(branch.net) for branch in slider.adapters.values()} == {id(slider.net)}
        assert slider.particles.shape == (256, 4)
        assert game.critic.joint.channels == 64
        probe = game.rows[0]
        condition = joint2.pair_condition(probe.target, probe.neutral)
        assert game.critic(torch.zeros_like(probe.target), condition).item() == 0
        run.train(stop_after=1)
        candidate = tmp_path / "checkpoint.safetensors"
        with pytest.raises(ValueError, match="completed"):
            ftw.write_slider(run, candidate)
        assert ftw.write_candidate(run, candidate)["completed_steps"] == 1
        assert ftw.validate(candidate, ftw.MODEL)["format"] == ftw.FORMAT
        run.checkpoint(tmp_path / "full.pt")
        run.train(stop_after=2)
        expected = game.backend.sample(probe)
    assert all("forward" not in vars(target) for target in projected)

    raw = tmp_path / "resumed.safetensors"
    calibrated = tmp_path / "teacher.safetensors"
    with backend.open(config) as run:
        run.restore(read_packet(tmp_path / "full.pt"))
        run.train(stop_after=2)
        torch.testing.assert_close(run.game.backend.sample(probe), expected, atol=0, rtol=0)
        ftw.write_slider(run, raw)
        run.checkpoint(tmp_path / "final-full.pt")
        with export_weights(run.game) as proof:
            adjusted = run.game.backend.sample(probe)
            ftw.write_slider(run, calibrated)
        write_receipt(calibrated, proof)
        metadata = verify_receipt(calibrated)
        assert metadata["report"]["num_sites"] == 152
        assert metadata["report"]["num_groups"] == 1
        torch.testing.assert_close(run.game.backend.sample(probe), expected, atol=0, rtol=0)
    with ftw.release_rack(host, [(calibrated, 1.)]) as scale, scale(1.):
        actual = host.hidden(list(probe.row.neutral_ids), checkpointing=False)[:, -1]
        torch.testing.assert_close(actual, adjusted, atol=0, rtol=0)
    assert ftw.validate(raw, ftw.MODEL)["format"] == ftw.FORMAT
    from safetensors import safe_open
    from safetensors.torch import load_file

    with safe_open(str(raw), framework="pt") as archive:
        record = json.loads(archive.metadata()["audio_slider"])
    previous = tmp_path / "previous.safetensors"
    record["pg_version"] = "0.17.0"
    save_file(load_file(raw), previous, metadata={"audio_slider": json.dumps(record)})
    with pytest.raises(ValueError, match="FTW adapter"):
        ftw.validate(previous, ftw.MODEL)
    record["geometry"]["preset"] = "unified_v17"
    save_file(load_file(raw), previous, metadata={"audio_slider": json.dumps(record)})
    assert ftw.validate(previous, ftw.MODEL)["format"] == ftw.FORMAT
    with ftw.release_rack(host, [(raw, 1.)]) as scale, scale(1.):
        actual = host.hidden(list(probe.row.neutral_ids), checkpointing=False)[:, -1]
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert all("forward" not in vars(target) for target in projected)


    from particle_sliders import calibration
    for fields in (
        calibration.calibrate(.5, method="music-development-search"),
        calibration.calibrate(.5, method="music-development-only", gain=.3, intact=True,
                              sweep=[[.25, .1], [.5, .3], [.75, .2], [1., None]]),
    ):
        served = calibration.stamp(raw, tmp_path / (fields["alpha_detail"]["method"] + ".safetensors"), fields)
        with ftw.release_rack(host, [(served, 1.)]) as scale, scale(2.):
            actual = host.hidden(list(probe.row.neutral_ids), checkpointing=False)[:, -1]
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_both_yue_vibes_consume_the_exact_auditioned_history():
    from yue2_sliders import vibe, ftw_vibe

    selected = [dict(case=dict(neutral="bright folk", lyrics="Blue sky"), neutral=dict(semantic=list(range(24))),
                     winner=dict(caption="soft folk", positive=dict(semantic=list(range(100, 124)))))]
    assert vibe.teacher_rows is ftw_vibe.teacher_rows
    rows = vibe.teacher_rows(selected)
    assert [r["history_ids"] for r in rows] == [list(range(4)), list(range(24)),
                                               list(range(100, 104)), list(range(100, 124))]
    assert all(r["lyrics"] == "Blue sky" and r["positive"] == "soft folk" for r in rows)
    selected[0]["winner"]["positive"]["semantic"] = []
    with pytest.raises(ValueError, match="semantic history"):
        vibe.teacher_rows(selected)
