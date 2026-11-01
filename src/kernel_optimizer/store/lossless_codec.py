"""Optional system Zstandard for fast lossless reference persistence.

No model/tensor interpretation and no compression-level tuning. Existing raw and
zlib representations remain handled by materialization.decode_blob.
"""
from __future__ import annotations

import ctypes
import ctypes.util
from functools import lru_cache


@lru_cache(maxsize=1)
def zstd_library():
    name = ctypes.util.find_library("zstd")
    if name is None:
        return None
    try:
        lib = ctypes.CDLL(name)
        signatures = {
            "ZSTD_compressBound": ([ctypes.c_size_t], ctypes.c_size_t),
            "ZSTD_compress": ([ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
                               ctypes.c_size_t, ctypes.c_int], ctypes.c_size_t),
            "ZSTD_decompress": ([ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
                                 ctypes.c_size_t], ctypes.c_size_t),
            "ZSTD_findFrameCompressedSize": ([ctypes.c_void_p, ctypes.c_size_t], ctypes.c_size_t),
            "ZSTD_isError": ([ctypes.c_size_t], ctypes.c_uint),
            "ZSTD_getErrorName": ([ctypes.c_size_t], ctypes.c_char_p),
        }
        for name, (arguments, result) in signatures.items():
            function = getattr(lib, name)
            function.argtypes = arguments
            function.restype = result
    except (OSError, AttributeError):
        # Unsupported hosts still create portable zlib references. A reader
        # of an existing Zstandard object must have its decoder available.
        return None
    return lib


def checked(lib, result):
    if lib.ZSTD_isError(result):
        raise ValueError("invalid Zstandard blob: " + lib.ZSTD_getErrorName(result).decode())
    return result


def compress_zstd(raw: bytes) -> bytes | None:
    lib = zstd_library()
    if lib is None:
        return None
    capacity = checked(lib, lib.ZSTD_compressBound(len(raw)))
    target = ctypes.create_string_buffer(capacity)
    # c_char_p keeps the complete bytes object alive; explicit lengths retain
    # embedded NULs, without another full input buffer copy.
    source = ctypes.c_char_p(raw)
    size = checked(lib, lib.ZSTD_compress(target, capacity, source, len(raw), 1))
    return ctypes.string_at(target, size)


def decompress_zstd(encoded: bytes, length: int) -> bytes:
    lib = zstd_library()
    if lib is None:
        raise RuntimeError("libzstd is required to read this lossless reference blob")
    source = ctypes.c_char_p(encoded)
    frame_size = checked(lib, lib.ZSTD_findFrameCompressedSize(source, len(encoded)))
    if frame_size != len(encoded):
        raise ValueError("extra Zstandard blob payload")
    target = ctypes.create_string_buffer(length)
    size = checked(lib, lib.ZSTD_decompress(target, length, source, len(encoded)))
    if size != length:
        raise ValueError("invalid lossless blob length")
    return ctypes.string_at(target, size)
