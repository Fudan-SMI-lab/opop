"""Journaled, reversible encoding of a closed immutable reference cache.

All aliases must be declared and accounted for by inode link counts. Decoded
bytes retain their original SHA256 identity. This never runs models or workers.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import uuid

from kernel_optimizer.store.materialization import encode_blob, decode_blob


def now():
    return datetime.now(timezone.utc).isoformat()


def save(path, value):
    temp = path.with_name(path.name + ".writing")
    with temp.open("w") as out:
        json.dump(value, out, separators=(",", ":"))
        out.flush(); os.fsync(out.fileno())
    os.replace(temp, path)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def disk(path):
    values = subprocess.check_output(
        ["df", "-B1", "--output=size,used,avail", str(path)], text=True,
    ).splitlines()[-1].split()
    return dict(zip(("size_bytes", "used_bytes", "available_bytes"), map(int, values)))


def publish(source, aliases, *, symlink=False):
    for path in aliases:
        temporary = path.with_name(".lossless-link-" + uuid.uuid4().hex)
        try:
            if symlink:
                temporary.symlink_to(source)
            else:
                os.link(source, temporary)
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
    for parent in {p.parent for p in aliases}:
        fd = os.open(parent, os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def write_encoded(path, encoded):
    with path.open("xb") as out:
        out.write(encoded); out.flush(); os.fsync(out.fileno())
    assert digest(path) == hashlib.sha256(encoded).hexdigest()


def migrate(args):
    root, cache = args.root.resolve(), args.cache.resolve()
    dirs = [cache] + [p.resolve() for p in args.aliases]
    assert len(set(dirs)) == len(dirs)
    assert not subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True,
    ).strip(), "GPU workers must have finished"
    bootstrap = args.bootstrap_dir.resolve()
    bootstrap.mkdir(parents=True, exist_ok=False)
    protected = {str(p.resolve()): digest(p) for p in args.protect}
    names = {p.name for p in cache.iterdir() if p.is_file()}
    assert all(len(n) == 64 and all(c in "0123456789abcdef" for c in n) for n in names)
    assert all({p.name for p in d.iterdir() if p.is_file()} <= names for d in dirs[1:])
    entries = []
    for name in names:
        source = cache / name; stat = source.stat()
        indices = [i for i, d in enumerate(dirs) if (d / name).exists()]
        assert all(not (dirs[i] / name).is_symlink() for i in indices)
        assert all(((dirs[i]/name).stat().st_dev, (dirs[i]/name).stat().st_ino) ==
                   (stat.st_dev, stat.st_ino) for i in indices)
        assert stat.st_nlink == len(indices), "undeclared immutable alias"
        entries.append({"sha256": name, "bytes": stat.st_size, "inode": stat.st_ino,
                        "mtime_ns": stat.st_mtime_ns, "aliases": indices})
    entries.sort(key=lambda x: (-x["bytes"], x["sha256"]))
    before = disk(cache)
    plan = {"at": now(), "directories": list(map(str, dirs)), "objects": entries,
            "protected": protected, "df_before": before, "bootstrap": str(bootstrap)}
    save(root / "plan.json", plan)
    (root / "RESTORE.md").write_text(
        "All declared paths are retained. Compressed objects decode to their original "
        "SHA256-named bytes using kernel_optimizer.store.materialization.decode_blob; "
        "reference_store.load_reference transparently reads both encodings. To restore "
        "raw representation, decode one canonical object, verify SHA256, write/fsync a "
        "new file, then atomically relink every alias listed in plan.json. Never write "
        "through an existing hardlink. Original inode numbers are not restored.\n\n"
        "If interrupted during bootstrap, some aliases may be symlinks to the durable "
        "server-root staging file recorded in journal.jsonl. Do not remove staging. "
        "Those paths remain readable. Copy the encoded staging file to data storage, "
        "verify its encoded hash, atomically relink every declared alias, then remove "
        "only that completed staging file. Do not rerun this controller over a partial "
        "migration; inspect its journal and remaining paths first.\n",
        encoding="utf-8",
    )
    saved = 0; changed = 0
    with (root / "journal.jsonl").open("x") as journal:
        def record(value):
            journal.write(json.dumps({"at": now(), **value}, separators=(",", ":")) + "\n")
            journal.flush(); os.fsync(journal.fileno())
        for index, entry in enumerate(entries):
            name = entry["sha256"]; source = cache / name
            assert source.stat().st_ino == entry["inode"]
            original = source.read_bytes(); raw = decode_blob(original)
            assert hashlib.sha256(raw).hexdigest() == name
            encoded = encode_blob(raw)
            assert hashlib.sha256(decode_blob(encoded)).hexdigest() == name
            if len(encoded) >= len(original):
                record({"object": name, "status": "verified_unchanged", "bytes": len(original)})
                continue
            aliases = [dirs[i] / name for i in entry["aliases"]]
            stage_on_root = disk(cache)["available_bytes"] < len(encoded) + 2 * 1024**2
            stage_dir = bootstrap if stage_on_root else cache
            assert disk(stage_dir)["available_bytes"] > len(encoded) + 1024**2, "insufficient durable staging capacity"
            staged = stage_dir / (".compressed-" + name)
            write_encoded(staged, encoded)
            record({"object": name, "status": "prepared", "staging": str(staged),
                    "encoded_sha256": hashlib.sha256(encoded).hexdigest(),
                    "before_bytes": len(original), "after_bytes": len(encoded),
                    "bootstrap": stage_on_root})
            if stage_on_root:
                publish(staged, aliases, symlink=True)
                record({"object": name, "status": "durable_bootstrap_aliases"})
                deadline = time.monotonic() + 120
                while disk(cache)["available_bytes"] < len(encoded) + 1024**2:
                    if time.monotonic() >= deadline:
                        raise RuntimeError("quota reclamation pending; durable bootstrap aliases preserved")
                    time.sleep(2)
                data_stage = cache / (".compressed-" + name)
                write_encoded(data_stage, encoded)
                publish(data_stage, aliases)
                data_stage.unlink(); staged.unlink()
            else:
                publish(staged, aliases); staged.unlink()
            assert digest(source) == hashlib.sha256(encoded).hexdigest()
            inode = source.stat().st_ino
            assert all(not p.is_symlink() and p.stat().st_ino == inode for p in aliases)
            saved += len(original) - len(encoded); changed += 1
            record({"object": name, "status": "committed", "inode": inode})
            if index % 32 == 0:
                save(root / "progress.json", {"at": now(), "processed": index + 1,
                     "total": len(entries), "changed": changed, "logical_saved": saved})
    assert all(digest(Path(p)) == h for p, h in protected.items())
    bootstrap.rmdir()
    after = disk(cache)
    return {"objects": len(entries), "changed": changed, "logical_saved_bytes": saved,
            "df_before": before, "df_after": after,
            "actual_df_released_bytes": after["available_bytes"] - before["available_bytes"],
            "protected_unchanged": len(protected), "journal_sha256": digest(root / "journal.jsonl")}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--aliases", type=Path, action="append", default=[])
    parser.add_argument("--bootstrap-dir", type=Path, required=True)
    parser.add_argument("--protect", type=Path, action="append", default=[])
    args = parser.parse_args()
    try:
        result = migrate(args)
        final = {"phase": "completed", "finished_at": now(), "results": {"maintenance": result}}
    except Exception as exc:
        import traceback
        final = {"phase": "failed", "finished_at": now(), "results": {
            "maintenance": {"error_type": type(exc).__name__, "error": str(exc),
                            "traceback": traceback.format_exc()}}}
    save(args.root / "controller-completed.json", final)
    save(args.root / "followup-completed.json", final)
    return 0 if final["phase"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
