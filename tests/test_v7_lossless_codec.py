import hashlib
import zlib

import pytest

from kernel_optimizer.store import lossless_codec as codec
from kernel_optimizer.store import materialization as storage


def test_native_codec_preserves_embedded_nuls_and_does_not_hide_trailing_data():
    if codec.zstd_library() is None:
        pytest.skip("system libzstd unavailable")
    raw = bytes(range(256)) * 1000
    encoded = codec.compress_zstd(raw)
    assert codec.decompress_zstd(encoded, len(raw)) == raw
    with pytest.raises(ValueError):
        codec.decompress_zstd(encoded[:-1], len(raw))
    with pytest.raises(ValueError, match="extra"):
        codec.decompress_zstd(encoded + b"extra", len(raw))
    with pytest.raises(ValueError):
        codec.decompress_zstd(encoded, len(raw) + 1)
    with pytest.raises(ValueError):
        codec.decompress_zstd(encoded, len(raw) - 1)


def test_native_new_encoding_keeps_original_identity_and_old_zlib(tmp_path):
    if codec.zstd_library() is None:
        pytest.skip("system libzstd unavailable")
    raw = b"complete reference\0\xff\x80\x00" * 1000
    key = hashlib.sha256(raw).hexdigest()
    path = storage.store_blob(tmp_path, raw, compress=True)
    assert path.name == key and path.read_bytes().startswith(storage._ZSTD_MAGIC)
    assert storage.read_blob(path) == raw
    for level in (1, 6):
        old = storage._COMPRESSED_MAGIC + len(raw).to_bytes(8, "big") + zlib.compress(raw, level)
        assert storage.decode_blob(old) == raw
    inode = path.stat().st_ino
    assert storage.store_blob(tmp_path, raw, compress=True) == path
    assert path.stat().st_ino == inode


def test_missing_native_encoder_falls_back_but_missing_decoder_fails(monkeypatch):
    native = codec.compress_zstd(b"reference" * 1000)
    monkeypatch.setattr(codec, "zstd_library", lambda: None)
    raw = b"reference" * 1000
    encoded = storage.encode_blob(raw)
    assert encoded.startswith(storage._COMPRESSED_MAGIC)
    assert storage.decode_blob(encoded) == raw
    if native is not None:
        with pytest.raises(RuntimeError, match="libzstd"):
            codec.decompress_zstd(native, len(raw))


def test_native_failures_propagate_without_silent_codec_retry(monkeypatch, tmp_path):
    def fail(_):
        raise ValueError("native compression failure")
    monkeypatch.setattr(codec, "compress_zstd", fail)
    with pytest.raises(ValueError, match="native compression failure"):
        storage.store_blob(tmp_path, b"reference" * 100, compress=True)
    assert not list(tmp_path.iterdir())
