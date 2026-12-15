import hashlib
import json

import pytest

from yue2_sliders import ftw
from yue2_sliders.native_assets import LOCK, MODEL_REVISION
from yue2_sliders.resources import CONFIGS


@pytest.mark.parametrize("model", ["yue2-3b", "yue2-ftw-4.6b"])
def test_box_binds_the_correct_model_and_finished_audio_panel(model):
    catalog = json.loads((CONFIGS / "modal-boxes.json").read_text())
    assert catalog["schema"] == "particle-slider-modal-boxes-v1"
    profile = catalog["profiles"][model]
    w = profile["workload"]
    if model == ftw.MODEL:
        assert w["formulation"] == ftw.FORMULATION
        assert w["model_revision"] == ftw.REVISION
        assert w["checkpoint_sha256"] == ftw.WEIGHTS["sha256"]
    else:
        assert w["formulation"] == "anima-2b-v2"
        assert w["model_revision"] == MODEL_REVISION
        assert w["checkpoint_sha256"] == json.loads(LOCK.read_text())["model_sources_sha256"]["model.safetensors"]
    assert (w["batch_size"], w["updates"], w["sampling_steps"]) == (2, 24, 32)
    sampling = w["sampling"]
    assert sampling["adapter"] == "particle" and sampling["strength"] == 1.75
    assert sampling["pairs"] == 2 and sampling["release_before_decode"] is True
    assert 25 * sampling["duration_ms"] == sampling["semantic_tokens"] * 1000 == 100000
    box = profile["box"]
    cores = 1 if model == ftw.MODEL else .5
    assert box == {"gpu": "A10", "cpu": cores, "memory": 2560}
    measurement = profile["measurement"]
    data = json.dumps(dict(model=model, box=box, workload=w), sort_keys=True, separators=(",", ":"))
    assert hashlib.sha256(data.encode()).hexdigest() == measurement["profile_sha256"]
    assert set(measurement["phases"]) == {"setup", "training", "control", "attached"}
    assert all(part["seconds"] > 0 and part["device_peak_mib"] > 0
               for part in measurement["phases"].values())
    assert measurement["app_usd"] > 0
    assert measurement["backprop_timer"] == "phase"
    assert measurement["worker_hour_usd"] == (1.0573 if model == ftw.MODEL else 1.03365)
    first = measurement["first_update_seconds"] + measurement["app_setup_seconds"]
    assert abs(first - measurement["launcher_to_first_seconds"]) < .003
    evidence = profile["evidence"]
    assert evidence["screen"] == "audio_inconclusive"
    assert evidence["attached_samples"] == evidence["pairs"] == 2
    replay = sum(measurement["phases"][arm]["seconds"] for arm in ("control", "attached"))
    total = (measurement["backprop_seconds"] + replay) * measurement["worker_hour_usd"] / 3600
    assert abs(total - evidence["fit_replay_worker_usd"]) < 1e-6
    assert 0 < total <= measurement["app_usd"]


def test_t4_panel_measures_only_the_3b_workload():
    t4 = json.loads((CONFIGS / "modal-t4.json").read_text())
    assert t4["schema"] == "particle-slider-modal-boxes-v1"
    assert set(t4["profiles"]) == {"yue2-3b"}
    row = t4["profiles"]["yue2-3b"]
    original = json.loads((CONFIGS / "modal-boxes.json").read_text())["profiles"]["yue2-3b"]
    assert row["workload"] == original["workload"]
    assert row["box"] == {"gpu": "T4", "cpu": 1, "memory": 2560}
    m = row["measurement"]
    locked = dict(model="yue2-3b", box=row["box"], workload=row["workload"])
    blob = json.dumps(locked, sort_keys=True, separators=(",", ":")).encode()
    assert hashlib.sha256(blob).hexdigest() == m["profile_sha256"]
    assert m["adapter_sha256"] != original["measurement"]["adapter_sha256"]
    replay = sum(m["phases"][arm]["seconds"] for arm in ("control", "attached"))
    evidence = row["evidence"]
    assert abs(replay - evidence["replay_s"]) < .001
    cost = (m["backprop_seconds"] + replay) * m["worker_hour_usd"] / 3600
    assert abs(cost - evidence["fit_replay_worker_usd"]) < 1e-6
    assert 0 < cost <= m["app_usd"]
    assert evidence["screen"] == "audio_inconclusive"
    assert evidence["pairs"] == evidence["attached_samples"] == evidence["changed"] == 2
