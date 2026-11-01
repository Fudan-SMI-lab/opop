"""Atomic content storage and independent copy-on-write materialization."""
from __future__ import annotations

import errno
import hashlib
import os
from pathlib import Path
import shutil
import tempfile
import zlib


_COMPRESSED_MAGIC = b"opop.lossless-blob.v1\0"
_ZSTD_MAGIC = b"opop.lossless-blob.zstd.v1\0"


def encode_blob(raw: bytes) -> bytes:
    """Optionally compress bytes; content identity always hashes decoded bytes."""
    from kernel_optimizer.store.lossless_codec import compress_zstd
    payload = compress_zstd(raw)
    magic = _ZSTD_MAGIC
    if payload is None:
        # A fixed fast lossless fallback, not a per-case parameter search.
        payload = zlib.compress(raw, level=1)
        magic = _COMPRESSED_MAGIC
    encoded = magic + len(raw).to_bytes(8, "big") + payload
    return encoded if len(encoded) < len(raw) else raw


def decode_blob(encoded: bytes) -> bytes:
    if encoded.startswith(_ZSTD_MAGIC):
        from kernel_optimizer.store.lossless_codec import decompress_zstd
        offset = len(_ZSTD_MAGIC)
        if len(encoded) < offset + 8:
            raise ValueError("truncated lossless blob header")
        length = int.from_bytes(encoded[offset:offset + 8], "big")
        return decompress_zstd(encoded[offset + 8:], length)
    if not encoded.startswith(_COMPRESSED_MAGIC):
        return encoded
    offset = len(_COMPRESSED_MAGIC)
    if len(encoded) < offset + 8:
        raise ValueError("truncated lossless blob header")
    length = int.from_bytes(encoded[offset:offset + 8], "big")
    decoder = zlib.decompressobj()
    raw = decoder.decompress(encoded[offset + 8:]) + decoder.flush()
    if not decoder.eof or decoder.unused_data or len(raw) != length:
        raise ValueError("invalid lossless blob payload")
    return raw


def read_blob(path: Path) -> bytes:
    raw = decode_blob(path.read_bytes())
    if hashlib.sha256(raw).hexdigest() != path.name:
        raise ValueError("content-addressed blob hash mismatch")
    return raw


def store_blob(directory: Path, raw: bytes, *, compress: bool = False) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / hashlib.sha256(raw).hexdigest()
    if path.exists():
        return path
    encoded = encode_blob(raw) if compress else raw
    fd, name = tempfile.mkstemp(prefix=".blob-", dir=directory)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(encoded)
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
