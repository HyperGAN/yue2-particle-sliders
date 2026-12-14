"""A single native weight digest must still match the original asset lock."""
from hashlib import sha256
import json
import sys
from types import SimpleNamespace

import pytest

from yue2_sliders import anima_v2


@pytest.fixture
def snapshot(tmp_path, monkeypatch):
    root = tmp_path / "model"
    root.mkdir()
    record = {"sha256": sha256(b"data").hexdigest(), "bytes": 4}
    (root / "model.safetensors").write_bytes(b"data")
    (root / "weights_manifest.json").write_text(json.dumps({"files": {"model.safetensors": record}}))
    (root / "qwen.tiktoken").write_bytes(b"vocab")
    lock = tmp_path / "lock.json"
    lock.write_text(json.dumps({"model_sources_sha256": {
        f.name: sha256(f.read_bytes()).hexdigest() for f in root.iterdir()
    }}))
    monkeypatch.setattr(anima_v2, "LOCK", lock)
    return root, record


def test_single_native_hash_and_no_redundant_checkpoint_scan(snapshot, monkeypatch):
    root, expected = snapshot
    read = anima_v2.file_sha256
    observed = []

    def track(path):
        observed.append(path.name)
        return read(path)

    monkeypatch.setattr(anima_v2, "file_sha256", track)
    assert anima_v2._check_snapshot(root) == expected
    assert sorted(observed) == ["qwen.tiktoken", "weights_manifest.json"]


@pytest.mark.parametrize("name", ["qwen.tiktoken", "extra", "weights_manifest.json", "model.safetensors"])
def test_reject_modified_manifest_tokenizer_weight_length_or_file_set(snapshot, name):
    root, _ = snapshot
    (root / name).write_bytes(b"changed")
    with pytest.raises(ValueError, match="pinned"):
        anima_v2._check_snapshot(root)


def test_reject_native_digest_change_even_if_size_and_manifest_match(snapshot, monkeypatch):
    root, _ = snapshot
    (root / "model.safetensors").write_bytes(b"evil")
    storage = SimpleNamespace(resolve_model=lambda *args, **kwargs: root)
    monkeypatch.setitem(sys.modules, "yue2.storage", storage)
    monkeypatch.setattr(anima_v2.torch.cuda, "default_generators", [SimpleNamespace(manual_seed=lambda _: None)])
    identity = {"files": {"model.safetensors": {"sha256": sha256(b"evil").hexdigest(), "bytes": 4}}}
    monkeypatch.setattr(anima_v2, "YuE2Backend", lambda **kw: SimpleNamespace(identity=identity))
    with pytest.raises(ValueError, match="Loaded YuE2 weights"):
        anima_v2.build({"device": "cuda:0"})
