import hashlib
import importlib.util
import json
from pathlib import Path
import random
import zipfile

import pytest

spec = importlib.util.spec_from_file_location(
    "cold_reference", Path(__file__).parents[1] / "scripts/maintenance/v7_cold_reference_archive.py")
cold = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cold)


def entry(path):
    return {"path": str(path), "sha256": cold.sha_file(path), "signature": cold.signature(path)}


def test_exact_restore_and_shared_zip_payload(tmp_path, monkeypatch):
    monkeypatch.setattr(cold, "CHUNK", 16384)
    payload = random.Random(3).randbytes(256 * 1024)
    originals = []
    root = tmp_path / "cold"
    root.mkdir()
    for name, prefix in [("one.pt", "one"), ("two.pt", "different_prefix")]:
        path = tmp_path / name
        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as archive:
            archive.writestr(prefix + "/data/0", payload)
            archive.writestr(prefix + "/metadata", name.encode())
        originals.append((path, path.read_bytes()))
        result = cold.archive_one(entry(path), root, check_users=lambda _: None)
        assert not path.exists()
        assert path.with_name(path.name + ".cold.json").exists()
        manifest = Path(result["manifest"])
        assert cold.verify(json.loads(manifest.read_bytes())) == hashlib.sha256(originals[-1][1]).hexdigest()
    assert sum(p.stat().st_size for p in (root / "objects").iterdir()) < len(payload) * 1.1
    for path, original in originals:
        marker = json.loads(path.with_name(path.name + ".cold.json").read_bytes())
        cold.restore(Path(marker["manifest"]))
        assert path.read_bytes() == original
        with pytest.raises(AssertionError):
            cold.restore(Path(marker["manifest"]))


def test_corrupt_durable_chunk_cannot_retire_original(tmp_path):
    root = tmp_path / "cold"
    root.mkdir()
    path = tmp_path / "reference.pt"
    original = b"exact-full-reference" * 400
    path.write_bytes(original)
    def corrupt(manifest):
        (Path(manifest["objects"]) / manifest["chunks"][0]["sha256"]).write_bytes(b"broken")
    with pytest.raises(Exception):
        cold.archive_one(entry(path), root, check_users=lambda _: None, after_manifest=corrupt)
    assert path.read_bytes() == original
    assert not path.with_name(path.name + ".cold.json").exists()


def test_interruption_keeps_source_and_recoverable_manifest(tmp_path):
    root = tmp_path / "cold"
    root.mkdir()
    path = tmp_path / "reference.pt"
    path.write_bytes(b"reference" * 800)
    original = path.read_bytes()
    def stop(_):
        raise RuntimeError("interrupted after durable manifest")
    with pytest.raises(RuntimeError, match="interrupted"):
        cold.archive_one(entry(path), root, check_users=lambda _: None, after_manifest=stop)
    assert path.read_bytes() == original
    manifest = json.loads(next((root / "manifests").iterdir()).read_bytes())
    assert cold.verify(manifest) == hashlib.sha256(original).hexdigest()


def test_enospc_keeps_source(tmp_path, monkeypatch):
    root = tmp_path / "cold"
    root.mkdir()
    path = tmp_path / "reference.pt"
    path.write_bytes(b"original")
    def fail(*_):
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(cold, "store_chunk", fail)
    with pytest.raises(OSError):
        cold.archive_one(entry(path), root, check_users=lambda _: None)
    assert path.read_bytes() == b"original"


def test_unknown_hardlink_and_wrong_expected_hash_preserve_original(tmp_path):
    root = tmp_path / "cold"
    root.mkdir()
    path = tmp_path / "reference.pt"
    path.write_bytes(b"original")
    link = tmp_path / "other.pt"
    link.hardlink_to(path)
    with pytest.raises(AssertionError):
        cold.archive_one(entry(path), root, check_users=lambda _: None)
    link.unlink()
    record = entry(path)
    record["sha256"] = "0" * 64
    with pytest.raises(AssertionError, match="original verified hash"):
        cold.archive_one(record, root, check_users=lambda _: None)
    assert path.read_bytes() == b"original"
