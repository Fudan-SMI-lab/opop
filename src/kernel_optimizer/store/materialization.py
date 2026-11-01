"""Atomic content storage and independent copy-on-write materialization."""
from __future__ import annotations

import errno
import hashlib
import os
from pathlib import Path
import shutil
import tempfile


def store_blob(directory: Path, raw: bytes) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / hashlib.sha256(raw).hexdigest()
    if path.exists():
        return path
    fd, name = tempfile.mkstemp(prefix=".blob-", dir=directory)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(raw)
        # Publish once, without replacing an inode another writer may already
        # be linking. A stale exists() check is normal for concurrent writers.
        # The temporary lives on the same filesystem; readers see only a fully
        # written object. A losing identical writer discards its own temporary.
        try:
            os.link(temporary, path)
        except FileExistsError:
            pass
    finally:
        temporary.unlink(missing_ok=True)
    return path


def materialize(source: Path, destination: Path) -> str:
    """Keep independent file identity; fall back to copying, never hard-link."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".materialize-", dir=destination.parent)
    temporary = Path(name)
    os.close(fd)
    method = "copy"
    try:
        try:
            import fcntl
            with source.open("rb") as original, temporary.open("wb") as output:
                fcntl.ioctl(output.fileno(), 0x40049409, original.fileno())  # Linux FICLONE
            method = "reflink"
        except ImportError:
            shutil.copyfile(source, temporary)
        except OSError as exc:
            if exc.errno not in {errno.EXDEV, errno.EINVAL, errno.ENOTTY,
                                 errno.ENOSYS, errno.EOPNOTSUPP}:
                raise
            shutil.copyfile(source, temporary)
        os.replace(temporary, destination)
        return method
    finally:
        temporary.unlink(missing_ok=True)


def link_immutable_blob(source: Path, destination: Path) -> str:
    """Share an immutable CAS object; writable working copies use materialize().

    Some quota filesystems charge reflinks per inode. CAS aliases therefore use
    hard links, and all CAS creation/replacement must remain atomic.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".blob-link-", dir=destination.parent)
    os.close(fd)
    temporary = Path(name)
    temporary.unlink()
    try:
        try:
            os.link(source, temporary)
            method = "immutable_hardlink"
        except OSError as exc:
            if exc.errno not in {errno.EXDEV, errno.EPERM, errno.EOPNOTSUPP}:
                raise
            shutil.copyfile(source, temporary)
            method = "copy"
        os.replace(temporary, destination)
        return method
    finally:
        temporary.unlink(missing_ok=True)
