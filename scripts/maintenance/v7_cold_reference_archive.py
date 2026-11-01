"""Explicit server-only cold archive for an exact list of closed reference files.

No tensor deserialization: raw ZIP member boundaries align shared byte chunks.
Only a verified complete reconstruction permits retiring an original file.
Legacy readers must restore a retired file first; no fake .pt is installed.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import stat
import struct
import subprocess
import tempfile
import traceback
import zipfile
import zlib

CHUNK = 4 * 1024**2
FORMAT = "opop.server-cold-reference.v1"


def now():
    return datetime.now(timezone.utc).isoformat()


def fsync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def save(path, value):
    path = Path(path)
    fd, name = tempfile.mkstemp(prefix=".publish-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
        fsync_dir(path.parent)
    finally:
        Path(name).unlink(missing_ok=True)


def signature(path):
    s = path.lstat()
    return {"inode": s.st_ino, "device": s.st_dev, "bytes": s.st_size,
            "mtime_ns": s.st_mtime_ns, "nlink": s.st_nlink, "mode": s.st_mode,
            "uid": s.st_uid, "gid": s.st_gid}


def sha_file(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while data := stream.read(CHUNK):
            result.update(data)
    return result.hexdigest()


def disk(path):
    values = subprocess.check_output(
        ["df", "-B1", "--output=size,used,avail", str(path)], text=True)
    size, used, available = map(int, values.splitlines()[-1].split())
    return {"size_bytes": size, "used_bytes": used, "available_bytes": available}


def no_users(paths):
    assert not subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
        text=True).strip(), "GPU workers are active"
    names = {str(p) for p in paths}
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit() or int(proc.name) == os.getpid():
            continue
        try:
            for link in (proc / "fd").iterdir():
                if str(link.resolve()) in names:
                    raise RuntimeError(f"Selected archive is open by PID {proc.name}")
            maps = (proc / "maps").read_text(errors="replace")
            if any(name in maps for name in names):
                raise RuntimeError(f"Selected archive is mapped by PID {proc.name}")
        except (FileNotFoundError, ProcessLookupError):
            continue


def boundaries(path):
    """Partition every original byte; no ZIP rewriting or tensor interpretation."""
    size = path.stat().st_size
    points = {0, size}
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive, path.open("rb") as stream:
            for item in archive.infolist():
                stream.seek(item.header_offset)
                header = stream.read(30)
                assert len(header) == 30 and header[:4] == b"PK\x03\x04"
                name_bytes, extra_bytes = struct.unpack_from("<HH", header, 26)
                start = item.header_offset + 30 + name_bytes + extra_bytes
                end = start + item.compress_size
                assert 0 <= item.header_offset < start <= end <= size
                points.update((item.header_offset, start, end))
    return sorted(points)


def store_chunk(directory, raw):
    key = hashlib.sha256(raw).hexdigest()
    path = directory / key
    if not path.exists():
        encoded = zlib.compress(raw, level=1)
        fd, name = tempfile.mkstemp(prefix=".chunk-", dir=directory)
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(encoded)
                stream.flush()
                os.fsync(stream.fileno())
            try:
                os.link(name, path)
                fsync_dir(directory)
            except FileExistsError:
                pass
        finally:
            Path(name).unlink(missing_ok=True)
    return {"sha256": key, "bytes": len(raw)}


def decoded_chunks(manifest):
    directory = Path(manifest["objects"])
    for item in manifest["chunks"]:
        key = item["sha256"]
        assert len(key) == 64 and all(c in "0123456789abcdef" for c in key)
        raw = zlib.decompress((directory / key).read_bytes())
        assert len(raw) == item["bytes"]
        assert hashlib.sha256(raw).hexdigest() == key, "Cold chunk hash mismatch"
        yield raw


def verify(manifest, sink=None):
    assert manifest["format"] == FORMAT
    digest = hashlib.sha256()
    length = 0
    for raw in decoded_chunks(manifest):
        digest.update(raw)
        length += len(raw)
        if sink is not None:
            sink.write(raw)
    assert length == manifest["bytes"]
    assert digest.hexdigest() == manifest["sha256"], "Full reconstruction hash mismatch"
    return digest.hexdigest()


def archive_one(entry, root, *, check_users=no_users, after_manifest=None):
    source = Path(entry["path"])
    before = signature(source)
    assert source.is_absolute() and not source.is_symlink()
    assert stat.S_ISREG(before["mode"]) and before["nlink"] == 1
    assert before == entry["signature"], "Source changed since plan"
    check_users([source])
    objects = root / "objects"
    objects.mkdir(exist_ok=True)
    manifests = root / "manifests"
    manifests.mkdir(exist_ok=True)
    positions = boundaries(source)
    chunks = []
    digest = hashlib.sha256()
    with source.open("rb") as stream:
        for start, end in zip(positions, positions[1:]):
            assert stream.tell() == start
            left = end - start
            while left:
                raw = stream.read(min(left, CHUNK))
                assert raw
                left -= len(raw)
                digest.update(raw)
                chunks.append(store_chunk(objects, raw))
        assert stream.read(1) == b""
    assert digest.hexdigest() == entry["sha256"], "Source differs from original verified hash"
    assert signature(source) == before
    manifest = {"format": FORMAT, "at": now(), "path": str(source),
                "sha256": entry["sha256"], "bytes": before["bytes"],
                "signature": before, "objects": str(objects), "chunks": chunks}
    manifest_path = manifests / (hashlib.sha256(str(source).encode()).hexdigest() + ".json")
    assert not manifest_path.exists()
    save(manifest_path, manifest)
    if after_manifest:
        after_manifest(manifest)
    # Freshly read durable chunks, not in-memory original data.
    verify(json.loads(manifest_path.read_bytes()))
    check_users([source])
    assert signature(source) == before
    marker = source.with_name(source.name + ".cold.json")
    assert not marker.exists()
    save(marker, {"format": FORMAT, "manifest": str(manifest_path),
                  "original_sha256": entry["sha256"], "bytes": before["bytes"],
                  "restore_required": True})
    # Exact planned file only, after durable whole-byte reconstruction succeeded.
    source.unlink()
    fsync_dir(source.parent)
    return {"path": str(source), "manifest": str(manifest_path),
            "manifest_sha256": sha_file(manifest_path), "sha256": entry["sha256"],
            "bytes": before["bytes"], "chunks": len(chunks), "status": "cold_verified"}


def restore(manifest_path):
    manifest = json.loads(manifest_path.read_bytes())
    target = Path(manifest["path"])
    assert target.is_absolute() and not target.exists() and not target.is_symlink()
    fd, name = tempfile.mkstemp(prefix=".restore-", dir=target.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            verify(manifest, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(name, stat.S_IMODE(manifest["signature"]["mode"]))
        os.chown(name, manifest["signature"]["uid"], manifest["signature"]["gid"])
        ns = manifest["signature"]["mtime_ns"]
        os.utime(name, ns=(ns, ns))
        os.link(name, target)  # Never overwrite a newly restored/existing file.
        fsync_dir(target.parent)
    finally:
        Path(name).unlink(missing_ok=True)
    return {"status": "restored", "path": str(target), "sha256": manifest["sha256"]}


def migrate(args):
    root = args.root.resolve()
    plan = json.loads((root / "plan.json").read_bytes())
    assert not (root / "journal.jsonl").exists(), "Inspect partial work; do not rerun"
    before = disk(root)
    for path, expected in plan["protected"].items():
        assert sha_file(Path(path)) == expected
    no_users([Path(e["path"]) for e in plan["files"]])
    completed = []
    with (root / "journal.jsonl").open("x", encoding="utf-8") as journal:
        for index, entry in enumerate(plan["files"]):
            # A full new compressed copy can transiently be slightly larger.
            assert disk(root)["available_bytes"] > entry["signature"]["bytes"] + 64 * 1024**2, "Insufficient durable staging room; original preserved"
            receipt = archive_one(entry, root)
            completed.append(receipt)
            journal.write(json.dumps({"at": now(), **receipt}) + "\n")
            journal.flush()
            os.fsync(journal.fileno())
            save(root / "progress.json", {"at": now(), "completed": index + 1,
                 "total": len(plan["files"]), "df": disk(root)})
    for path, expected in plan["protected"].items():
        assert sha_file(Path(path)) == expected
    after = disk(root)
    return {"files": len(completed), "bytes_preserved": sum(r["bytes"] for r in completed),
            "objects": sum(1 for _ in (root / "objects").iterdir()),
            "encoded_bytes": sum(p.stat().st_size for p in (root / "objects").iterdir()),
            "df_before": before, "df_after": after,
            "actual_df_released_bytes": after["available_bytes"] - before["available_bytes"],
            "protected_unchanged": len(plan["protected"]),
            "journal_sha256": sha_file(root / "journal.jsonl")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--restore", type=Path)
    args = parser.parse_args()
    if args.restore:
        print(json.dumps(restore(args.restore)))
        return 0
    assert args.root
    try:
        result = migrate(args)
        final = {"phase": "completed", "finished_at": now(), "results": {"maintenance": result}}
    except Exception as exc:
        final = {"phase": "failed", "finished_at": now(), "results": {"maintenance": {
            "error_type": type(exc).__name__, "error": str(exc), "traceback": traceback.format_exc()}}}
    save(args.root / "controller-completed.json", final)
    save(args.root / "followup-completed.json", final)
    return 0 if final["phase"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
