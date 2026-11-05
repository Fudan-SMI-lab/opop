"""Bounded-memory startup log tail for the one diagnostic read in OpencodeServer.

`read_startup_log_tail(path)` returns exactly the last 2000 characters of
`Path(path).read_text(encoding="utf-8", errors="replace")`, but never holds the
whole decoded log in memory: the file is streamed in bounded binary chunks
through the same incremental UTF-8 decoder and the same universal-newline
translation that text mode performs, and only a 2000-character tail is retained.
See log_tail_contract.md for the developer contract this module must keep.
"""

from __future__ import annotations

import codecs
from pathlib import Path
from typing import BinaryIO

#: The fixed diagnostic length the legacy `[-2000:]` expression produced.
TAIL_CHARS = 2000
#: Upper bound on the bytes requested per read. Feeding bounded binary chunks to
#: the incremental decoder keeps every decode request at most this many bytes and
#: the decoded chunk at most this many characters.
READ_CHUNK_BYTES = 65536


def _translate_newlines(chunk: str, pending_cr: bool) -> tuple[str, bool]:
    """Apply text-mode universal-newline translation to one decoded chunk.

    Text mode with the default newline=None turns CRLF and a standalone CR into
    a single LF, and this must also hold when a CRLF pair is split across two
    chunks. `pending_cr` says the previous chunk ended with a CR that was already
    emitted as an LF; when this chunk starts with an LF, that LF completes the
    pair and is dropped so the pair yields exactly one LF. The returned flag
    carries the same state forward for a CR at this chunk's end, including at
    EOF, where a trailing CR is already an LF. Every other character (NEL,
    U+2028, U+2029, ...) passes through untouched, exactly as in text mode.
    """
    if pending_cr and chunk.startswith("\n"):
        chunk = chunk[1:]
    pending_cr = chunk.endswith("\r")
    return chunk.replace("\r\n", "\n").replace("\r", "\n"), pending_cr


def _tail_from_binary_stream(stream: BinaryIO) -> str:
    """Read a binary stream to normal EOF and return the last TAIL_CHARS chars.

    Reads at most READ_CHUNK_BYTES per request until a read returns no bytes at
    EOF, decodes each chunk with the incremental UTF-8 decoder (errors=replace),
    applies universal-newline translation, and keeps only the running tail.
    A malformed or incomplete trailing sequence is flushed exactly as the legacy
    whole-file decode does. OSError from any read propagates; the caller owns
    closing the stream.
    """
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    tail = ""
    pending_cr = False
    while True:
        raw = stream.read(READ_CHUNK_BYTES)
        if not raw:
            break
        decoded = decoder.decode(raw)
        if decoded:
            translated, pending_cr = _translate_newlines(decoded, pending_cr)
            if translated:
                tail = (tail + translated)[-TAIL_CHARS:]
    decoded = decoder.decode(b"", True)
    if decoded:
        translated, pending_cr = _translate_newlines(decoded, pending_cr)
        if translated:
            tail = (tail + translated)[-TAIL_CHARS:]
    return tail


def read_startup_log_tail(path: Path) -> str:
    """Last TAIL_CHARS characters of the startup log, equal to the legacy read.

    Identical, for an unchanged finite file, to
    `Path(path).read_text(encoding="utf-8", errors="replace")[-2000:]`,
    counting Unicode characters, with UTF-8 BOM, supplementary and combining
    characters, embedded NULs, invalid UTF-8 and incomplete trailing sequences
    handled by the same codec, and CRLF/CR translated to LF. Memory is bounded by
    one chunk of decoder state plus the tail; a very long line cannot grow it.
    OSError (missing path, unreadable file, late read error) propagates.
    """
    with Path(path).open("rb") as handle:
        return _tail_from_binary_stream(handle)
