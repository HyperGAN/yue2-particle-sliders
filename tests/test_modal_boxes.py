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
