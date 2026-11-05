"""Bounded startup log tail: exact parity with the legacy diagnostic read.

Covers the one changed diagnostic point in ``OpencodeServer._wait_healthy``: the
legacy ``self.log_path.read_text(encoding="utf-8", errors="replace")[-2000:]``
decoded the whole startup log before keeping the last 2000 characters. The new
``kernel_optimizer.agents.log_tail.read_startup_log_tail`` must return the exact
same string with bounded retention, and the caller's failure semantics must not
move.

In-process parts use fixed binary fixtures, stream doubles with pre-chosen read
pieces, labelled fault doubles, and process/clock/HTTP doubles for the
``_wait_healthy`` branches. One evidence test launches exactly TWO fresh CPU
subprocesses (legacy expression once, new helper once) against one fixed 64 MiB
synthetic logfile built in bounded chunks; it contains no private, provider or
user data, and every fact each arm observes is persisted before any assertion.
No real server, network, provider, model, GPU or LocalExecutor is involved.
"""

from __future__ import annotations

import ast
import codecs
import hashlib
import inspect
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from kernel_optimizer.agents import log_tail, runtime
from kernel_optimizer.agents.log_tail import read_startup_log_tail
from kernel_optimizer.config import OpencodeConfig


def _legacy_tail(path: Path) -> str:
    """The replaced expression, used in-process as the parity oracle."""
    return path.read_text(encoding="utf-8", errors="replace")[-2000:]


# --------------------------------------------------------------------------------------------------
# Fixed binary parity cases: the helper must equal the legacy read on every one.
# --------------------------------------------------------------------------------------------------

_PARITY_CASES: list[tuple[str, bytes]] = [
    ("empty", b""),
    ("short_ascii", b"hello startup log"),
    ("no_trailing_newline", b"line one\nline two without final newline"),
    ("trailing_newline", b"line one\nline two\n"),
    ("crlf_pairs", b"one\r\ntwo\r\nthree\r\n"),
    ("standalone_cr", b"one\rtwo\rthree"),
    ("cr_at_eof", b"before\r"),
    ("crlf_at_eof", b"before\r\n"),
    ("cr_then_crlf_runs", b"a\r\rb\r\n\r\r\n"),
    ("newline_soup", b"\n\r\n\r\n\n\r\r"),
    ("utf8_bom_only", b"\xef\xbb\xbf"),
    ("utf8_bom_then_text", b"\xef\xbb\xbffirst line\nsecond\r\n"),
    ("embedded_nul", b"a\x00b\x00\n"),
    ("nul_only", b"\x00"),
    ("unicode_separators_kept", "x\u2028y\u2029z\u0085w\r\n".encode("utf-8")),
    ("two_byte_seq", "caf\u00e9\r\n".encode("utf-8")),
    ("three_byte_seq", "\u5bbd\u5ea6\u68c0\u67e5\r".encode("utf-8")),
    ("four_byte_supplementary", "rocket \U0001F680 CJK-ext \U0002000B\n".encode("utf-8")),
    ("combining_marks", "e\u0301a\u030a\u0327 o\u0308\u0304\n".encode("utf-8")),
    ("invalid_stray_bytes", b"\xff\xfftail"),
    ("invalid_continuation", b"\xc3\x28 abc \x80\x80"),
    ("overlong_two_byte", b"\xc0\x80"),
    ("overlong_three_byte", b"\xe0\x80\x80"),
    ("encoded_surrogate", b"\xed\xa0\x80"),
    ("too_large_codepoint", b"\xf4\x90\x80\x80"),
    ("incomplete_trailing_two_byte", b"ok text\xc3"),
    ("incomplete_trailing_three_byte", b"ok text\xe5\xae"),
    ("incomplete_trailing_four_byte", b"ok text\xf0\x9f\x9a"),
    ("mixed_everything",
     b"\xef\xbb\xbfstart\r\n" + "\u5bbd\u5ea6 \U0001F680 e\u0301\u2028".encode("utf-8")
     + b"\x00\xff\xc3\x28\r" + b"\xed\xa0\x80\xf4\x90\x80\x80\n" + b"end\xf0\x9f"),
    ("exact_2000_ascii", b"y" * 2000),
    ("exact_2001_ascii", b"y" * 2001),
    ("long_oversized_single_line", b"z" * 5000),
    ("long_line_then_newlines", b"q" * 3000 + b"\r\n" + b"r" * 100 + b"\r"),
]


@pytest.mark.parametrize("name,data", _PARITY_CASES, ids=[c[0] for c in _PARITY_CASES])
def test_parity_with_legacy_read_on_fixed_binary_cases(tmp_path, name, data):
    log = tmp_path / f"{name}.log"
    log.write_bytes(data)
    assert read_startup_log_tail(log) == _legacy_tail(log)


@pytest.mark.parametrize("chunk", [1, 2, 3, 5, 7, 64])
@pytest.mark.parametrize("name,data", _PARITY_CASES, ids=[c[0] for c in _PARITY_CASES])
def test_parity_across_chunk_size_sweep(tmp_path, monkeypatch, chunk, name, data):
    """Every fixed case must survive any chunk boundary, including byte-by-byte."""
    log = tmp_path / f"{name}.log"
    log.write_bytes(data)
    monkeypatch.setattr(log_tail, "READ_CHUNK_BYTES", chunk)
    assert read_startup_log_tail(log) == _legacy_tail(log)


class _SlicedStream:
    """Binary stream double that yields exact pre-chosen pieces and records requests.

    Records (requested, returned) for every read so tests can distinguish the
    requested size from what the underlying file returned; a zero returned length
    at normal EOF is expected and not an error.
    """

    def __init__(self, data: bytes, pieces: list[bytes]):
        self._data = data
        self._pieces = list(pieces)
        self.requests: list[tuple[int, int]] = []
        self._served = b""

    def read(self, size: int = -1) -> bytes:
        if not self._pieces:
            self.requests.append((size, 0))
            return b""
        piece = self._pieces.pop(0)
        if size is not None and size >= 0:
            piece = piece[:size]
        self._served += piece
        self.requests.append((size, len(piece)))
        return piece

    @property
    def served_complete(self) -> bool:
        return self._served == self._data


_SPLIT_PAYLOAD = (
    b"A" + "\u00e9".encode("utf-8")
    + b"B" + "\u4e2d".encode("utf-8")
    + b"C" + "\U0001F680".encode("utf-8")
    + b"\r\n" + b"\r" + b"\x00" + "\u2028".encode("utf-8")
    + b"\xff\x80" + b"\r" + b"\n" + "\u0301".encode("utf-8")
)


def test_parity_with_splits_inside_every_sequence_and_newline(tmp_path):
    """Split the stream at every byte position: each UTF-8 sequence length, CR/CRLF pairs, all."""
    oracle = tmp_path / "split-payload.log"
    oracle.write_bytes(_SPLIT_PAYLOAD)
    expected = _legacy_tail(oracle)
    for cut in range(1, len(_SPLIT_PAYLOAD) + 1):
        two_piece = [_SPLIT_PAYLOAD[:cut], _SPLIT_PAYLOAD[cut:]]
        three_piece = [_SPLIT_PAYLOAD[:cut], _SPLIT_PAYLOAD[cut:cut + 1], _SPLIT_PAYLOAD[cut + 1:]]
        for pieces in (two_piece, three_piece):
            stream = _SlicedStream(_SPLIT_PAYLOAD, pieces)
            got = log_tail._tail_from_binary_stream(stream)
            assert got == expected, f"mismatch at cut={cut} pieces={len(pieces)}"
            assert stream.served_complete, f"traversal incomplete at cut={cut}"


@pytest.mark.parametrize("fill", [65534, 65535, 65536, 65537, 131072])
def test_parity_at_the_real_chunk_boundary(tmp_path, fill):
    """Boundaries around the shipped 65536-byte chunk, with CRLF and a 4-byte char at the seam."""
    data = b"x" * fill + b"\r\n" + "\U0001F680".encode("utf-8") + b"\r" + b"tail\r\n"
    log = tmp_path / "chunk-boundary.log"
    log.write_bytes(data)
    assert read_startup_log_tail(log) == _legacy_tail(log)


def test_oversized_single_line_cannot_change_the_result(tmp_path):
    """A multi-chunk single line with no newline at all still yields the legacy tail."""
    data = b"L" * (65536 * 3 + 17)
    log = tmp_path / "one-huge-line.log"
    log.write_bytes(data)
    assert read_startup_log_tail(log) == _legacy_tail(log)
    assert read_startup_log_tail(log) == "L" * 2000


# --------------------------------------------------------------------------------------------------
# Instrumented bounded reads: requested size vs returned length, complete traversal, EOF of zero.
# --------------------------------------------------------------------------------------------------

class _ChunkedFileDouble:
    """In-memory binary stream that honours the requested size like a real file."""

    def __init__(self, data: bytes):
        self._data = data
        self._pos = 0
        self.requests: list[tuple[int, int]] = []

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            piece, self._pos = self._data[self._pos:], len(self._data)
        else:
            piece = self._data[self._pos:self._pos + size]
            self._pos += len(piece)
        self.requests.append((size, len(piece)))
        return piece


def test_reads_are_bounded_and_traversal_is_complete(tmp_path):
    data = (b"m" * 65535 + b"\r\n" + "\u5bbd".encode("utf-8") + b"\xff") * 3 + b"end\xc3"
    oracle = tmp_path / "instrumented.log"
    oracle.write_bytes(data)
    stream = _ChunkedFileDouble(data)
    got = log_tail._tail_from_binary_stream(stream)
    assert got == _legacy_tail(oracle)
    assert sum(returned for _, returned in stream.requests) == len(data), "file not fully traversed"
    zero_returns = [i for i, (_, returned) in enumerate(stream.requests) if returned == 0]
    assert len(zero_returns) <= 1 and (not zero_returns or zero_returns[0] == len(stream.requests) - 1), (
        "a zero-length return is only normal EOF and must be final")
    assert stream.requests[0][0] > 0
    for requested, returned in stream.requests:
        assert 0 < requested <= 65536, f"unbounded read request: {requested}"
        assert 0 <= returned <= requested
    assert len(stream.requests) >= -(-len(data) // 65536)


def test_empty_stream_reads_once_and_returns_empty_string():
    stream = _ChunkedFileDouble(b"")
    assert log_tail._tail_from_binary_stream(stream) == ""
    assert stream.requests and stream.requests[-1][1] == 0


def test_shipped_chunk_constant_is_the_documented_bound():
    assert log_tail.READ_CHUNK_BYTES == 65536
    assert log_tail.TAIL_CHARS == 2000


def test_helper_avoids_unbounded_read_primitives():
    """Structural guard on the NEW module only; no legacy API behavior is asserted here."""
    tree = ast.parse(inspect.getsource(log_tail))
    banned_calls = {"read_text", "read_bytes", "readlines", "mmap", "seek", "readall",
                    "truncate", "write", "writelines"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] in {"__future__", "codecs"}, (
                    f"unexpected import {alias.name}")
        if isinstance(node, ast.ImportFrom):
            assert node.module in {"__future__", "codecs", "pathlib", "typing"}, (
                f"unexpected import from {node.module}")
        if isinstance(node, ast.Call):
            func = node.func
            name = getattr(func, "attr", None) or getattr(func, "id", None)
            assert name not in banned_calls, f"banned primitive called: {name}"
            if name == "read":
                for arg in node.args:
                    assert not (isinstance(arg, ast.Constant) and isinstance(arg.value, int)
                                and arg.value < 0), "read(-1): whole-stream read"


# --------------------------------------------------------------------------------------------------
# Fault handling: labelled faults only, exact exception types, owned handles closed.
# --------------------------------------------------------------------------------------------------

def test_missing_path_propagates_file_not_found(tmp_path):
    with pytest.raises(OSError) as excinfo:
        read_startup_log_tail(tmp_path / "absent-startup.log")
    assert isinstance(excinfo.value, FileNotFoundError)


def test_directory_open_failure_propagates(tmp_path):
    with pytest.raises(IsADirectoryError):
        read_startup_log_tail(tmp_path)


class _FaultingHandle:
    """Binary handle double that raises a labelled exception on the Nth read."""

    def __init__(self, data: bytes, fail_on: int, exc: BaseException):
        self._stream = _ChunkedFileDouble(data)
        self._fail_on = fail_on
        self._exc = exc
        self._calls = 0
        self.closed = False

    def read(self, size: int = -1) -> bytes:
        self._calls += 1
        if self._calls == self._fail_on:
            raise self._exc
        return self._stream.read(size)

    def close(self) -> None:
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc_info) -> bool:
        self.close()
        return False


class _PathOpenShim:
    """Stands in for ``Path(path)`` inside the helper so a faulting handle is opened."""

    def __init__(self, handle: _FaultingHandle):
        self._handle = handle

    def open(self, mode: str = "rb"):
        assert mode == "rb"
        return self._handle


def _install_faulting_path(monkeypatch, data: bytes, fail_on: int, exc: BaseException) -> _FaultingHandle:
    handle = _FaultingHandle(data, fail_on=fail_on, exc=exc)
    monkeypatch.setattr(log_tail, "Path", lambda p: _PathOpenShim(handle))
    return handle


def test_late_read_oserror_propagates_with_handle_closed(tmp_path, monkeypatch):
    """A read that fails after chunks already succeeded is a plain propagating OSError."""
    data = b"a" * 200000
    handle = _install_faulting_path(monkeypatch, data, fail_on=3,
                                    exc=OSError("labelled late read fault"))
    with pytest.raises(OSError) as excinfo:
        read_startup_log_tail(tmp_path / "late-fault.log")
    assert "labelled late read fault" in str(excinfo.value)
    assert handle.closed, "the owned handle was not closed on the error path"


def test_first_read_oserror_propagates(tmp_path, monkeypatch):
    handle = _install_faulting_path(monkeypatch, b"anything", fail_on=1,
                                    exc=OSError("labelled open-time read fault"))
    with pytest.raises(OSError):
        read_startup_log_tail(tmp_path / "early-fault.log")
    assert handle.closed


def test_non_oserror_keeps_its_actual_type(tmp_path, monkeypatch):
    handle = _install_faulting_path(monkeypatch, b"x" * 10, fail_on=2,
                                    exc=ValueError("labelled non-OSError fault"))
    with pytest.raises(ValueError) as excinfo:
        read_startup_log_tail(tmp_path / "value-fault.log")
    assert "labelled non-OSError fault" in str(excinfo.value)
    assert handle.closed


# --------------------------------------------------------------------------------------------------
# The one callsite: OpencodeServer._wait_healthy, driven with process/clock/HTTP doubles.
# --------------------------------------------------------------------------------------------------

_STARTUP_URL = "http://127.0.0.1:4096"


class _DeadProc:
    """Process double whose server already exited; poll reports the rc every time."""

    def __init__(self, rc: int):
        self.returncode = rc

    def poll(self):
        return self.returncode


class _LiveProc:
    """Process double whose server is still starting; poll reports not-exited."""

    def poll(self):
        return None


class _HTTPGetDouble:
    """HTTP double around the health probe: records calls, never touches a network."""

    def __init__(self, status: int | None = 200, error: Exception | None = None):
        self.status = status
        self.error = error
        self.calls: list[str] = []

    def __call__(self, url, timeout=None):
        self.calls.append(url)
        if self.error is not None:
            raise self.error
        return SimpleNamespace(status_code=self.status)


class _ForbiddenLogRead:
    """Sentinel standing in for the helper: branches that must not read the log."""

    def __init__(self):
        self.calls = 0

    def __call__(self, path):
        self.calls += 1
        raise AssertionError("this _wait_healthy branch must not read the startup log")


class _Clock:
    """Clock double: monotonic advances only through the runtime's own sleep calls."""

    def __init__(self, start: float = 1000.0):
        self.now = start
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def _make_server(log_path: Path, startup_timeout_s: float = 60.0) -> runtime.OpencodeServer:
    cfg = OpencodeConfig(server_url=_STARTUP_URL, startup_timeout_s=startup_timeout_s)
    return runtime.OpencodeServer(cfg, log_path=log_path)


def _install_http(monkeypatch, double: _HTTPGetDouble) -> None:
    monkeypatch.setattr(runtime, "httpx",
                        SimpleNamespace(get=double, HTTPError=httpx.HTTPError))


def _write_small_fixture(path: Path) -> None:
    body = (
        b"startup small fixture\r\n"
        + b"s" * 2500 + b"\n"
        + b"cr-only line\r"
        + "\u5bbd\u5ea6 e\u0301 \U0001F680\n".encode("utf-8")
        + b"bad bytes \xff\xc3\x28\r\n"
        + b"nul \x00\n"
        + b"truncated \xf0\x9f"
    )
    path.write_bytes(body)


def test_wait_healthy_exited_branch_error_text_is_exactly_preserved(tmp_path, monkeypatch):
    """Complete AgentCallError text (rc, URL, spacing, exact 2000-char tail) with the real helper."""
    log_path = tmp_path / "small-startup.log"
    _write_small_fixture(log_path)
    expected_tail = _legacy_tail(log_path)
    assert len(expected_tail) == 2000

    srv = _make_server(log_path)
    srv.proc = _DeadProc(7)
    http = _HTTPGetDouble(status=200)
    _install_http(monkeypatch, http)

    with pytest.raises(runtime.AgentCallError) as excinfo:
        srv._wait_healthy()
    assert str(excinfo.value) == (
        "opencode serve exited rc=7 "
        "(was starting on http://127.0.0.1:4096; a bare ServeError here usually means "
        f"another process already holds that port): {expected_tail}"
    )
    assert http.calls == [], "an HTTP request was made after the process had already exited"


def test_wait_healthy_missing_log_keeps_the_old_empty_tail_error(tmp_path, monkeypatch):
    srv = _make_server(tmp_path / "never-written.log")
    srv.proc = _DeadProc(1)
    http = _HTTPGetDouble(status=200)
    _install_http(monkeypatch, http)
    with pytest.raises(runtime.AgentCallError) as excinfo:
        srv._wait_healthy()
    assert str(excinfo.value) == (
        "opencode serve exited rc=1 "
        "(was starting on http://127.0.0.1:4096; a bare ServeError here usually means "
        "another process already holds that port): "
    )
    assert http.calls == []


def test_wait_healthy_helper_oserror_is_not_a_retry_or_new_error(tmp_path, monkeypatch):
    """A late-fault read failure surfaces exactly like the legacy read failure: empty tail."""
    log_path = tmp_path / "late-fault-startup.log"
    _write_small_fixture(log_path)
    srv = _make_server(log_path)
    srv.proc = _DeadProc(3)
    http = _HTTPGetDouble(status=200)
    _install_http(monkeypatch, http)
    calls: list[Path] = []

    def faulting_helper(path):
        calls.append(path)
        raise OSError("labelled late-fault read inside the helper")

    monkeypatch.setattr(runtime, "read_startup_log_tail", faulting_helper)
    with pytest.raises(runtime.AgentCallError) as excinfo:
        srv._wait_healthy()
    assert str(excinfo.value).endswith("holds that port): ")
    assert len(calls) == 1, "the read failure became a retry or a second read"
    assert http.calls == []


def test_wait_healthy_healthy_branch_returns_without_reading_the_log(tmp_path, monkeypatch):
    log_path = tmp_path / "healthy-startup.log"
    _write_small_fixture(log_path)
    srv = _make_server(log_path)
    srv.proc = _LiveProc()
    http = _HTTPGetDouble(status=200)
    forbidden = _ForbiddenLogRead()
    _install_http(monkeypatch, http)
    monkeypatch.setattr(runtime, "read_startup_log_tail", forbidden)

    assert srv._wait_healthy() is None
    assert http.calls == [f"{_STARTUP_URL}/config"]
    assert forbidden.calls == 0


def test_wait_healthy_timeout_branch_preserves_deadline_pacing_and_skips_the_log(
        tmp_path, monkeypatch):
    log_path = tmp_path / "timeout-startup.log"
    _write_small_fixture(log_path)
    srv = _make_server(log_path, startup_timeout_s=10.0)
    srv.proc = _LiveProc()
    error = httpx.ConnectError("labelled HTTP double: connection refused")
    http = _HTTPGetDouble(error=error)
    forbidden = _ForbiddenLogRead()
    clock = _Clock()
    _install_http(monkeypatch, http)
    monkeypatch.setattr(runtime, "read_startup_log_tail", forbidden)
    monkeypatch.setattr(runtime, "time",
                        SimpleNamespace(monotonic=clock.monotonic, sleep=clock.sleep))

    with pytest.raises(runtime.AgentCallError) as excinfo:
        srv._wait_healthy()
    assert str(excinfo.value) == (
        f"opencode server not healthy at {_STARTUP_URL}: labelled HTTP double: connection refused")
    assert forbidden.calls == 0
    assert clock.sleeps == [0.5] * 20, "the sleep/HTTP/poll pacing of the deadline changed"
    assert len(http.calls) == 20


def test_runtime_module_surface_is_unchanged():
    """Everything the module exported before the change is still there, and the new name is only
    the helper import."""
    expected = {
        "AgentCallError", "PromptResult", "provider_failure", "_free_port", "resolve_opencode",
        "_shell_for_opencode", "_looks_like_port_conflict", "_CUDA_ONLY_ENV", "OpencodeServer",
        "OpencodeClient", "_FENCED_JSON", "extract_fenced_json", "_memory_pressure",
        "_output_fingerprint",
    }
    missing = expected - set(vars(runtime))
    assert not missing, f"runtime lost existing exports: {sorted(missing)}"
    assert vars(runtime)["read_startup_log_tail"] is log_tail.read_startup_log_tail


def test_the_helper_has_exactly_one_callsite_in_runtime():
    module_src = inspect.getsource(runtime)
    assert module_src.count("read_startup_log_tail") == 2, (
        "expected exactly the import line and the single diagnostic call")
    method_src = inspect.getsource(runtime.OpencodeServer._wait_healthy)
    assert "read_startup_log_tail(self.log_path)" in method_src
    assert 'tail = ""' in method_src and "except OSError:" in method_src, (
        "the empty-tail fallback / OSError catch moved out of the caller boundary")


# --------------------------------------------------------------------------------------------------
# Two-subprocess evidence: legacy expression once, new helper once, one fixed 64 MiB fixture.
# --------------------------------------------------------------------------------------------------

_TOTAL_BYTES = 64 * 1024 * 1024
_WRITE_CHUNK = 1024 * 1024
_REGION_PATTERN = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789+/"
_ARM_WAIT_S = 180.0

_FIXTURE_SUFFIX = (
    b"|startup-log-tail fixture suffix|\r\n"
    b"standalone-cr|\r"
    + "\u5bbd\u5ea6 combining e\u0301 rocket \U0001F680 nul \x00\r\n".encode("utf-8")
    + b"malformed \xff\xfe overlong \xc0\x80 badcont \xc3\x28 surrogate \xed\xa0\x80 "
      b"toolarge \xf4\x90\x80\x80\r\n"
    + "separators \u2028 \u2029 \u0085 kept\r\n".encode("utf-8")
    + b"incomplete-trailing \xf0\x9f"
)

_LEGACY_ARM_SCRIPT = '''"""Legacy arm child: one whole-file startup-log tail read (evidence only).

Times exactly the single legacy read expression; the full decoded log exists only
inside that expression, and no reference to it is kept afterwards. Writes its own
report (full returned string, full UTF-8 encoding and hash, VmHWM, platform).
"""
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

log_path = Path(sys.argv[1])
report_path = Path(sys.argv[2])

report = {
    "arm": "legacy",
    "read_method": "Path.read_text(encoding='utf-8', errors='replace')[-2000:]",
    "memory_method": "VmHWM from Linux /proc/self/status, whole-child peak in KiB "
                     "(not interval attribution)",
    "timer": "time.monotonic around the single read expression only",
    "platform": platform.platform(),
    "python": sys.version.split()[0],
    "interpreter": sys.executable,
    "missing": [],
}

t0 = time.monotonic()
tail = log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
elapsed_s = time.monotonic() - t0

vmhwm_kib = None
try:
    with open("/proc/self/status", "r", encoding="ascii", errors="replace") as status:
        for line in status:
            if line.startswith("VmHWM:"):
                vmhwm_kib = int(line.split()[1])
                break
except OSError as exc:
    report["missing"].append(f"/proc/self/status read failed: {exc!r}")
if vmhwm_kib is None:
    report["missing"].append("VmHWM line unavailable on this kernel")

payload = tail.encode("utf-8")
report.update({
    "elapsed_s": elapsed_s,
    "vmhwm_kib": vmhwm_kib,
    "tail": tail,
    "tail_chars": len(tail),
    "tail_utf8_hex": payload.hex(),
    "tail_utf8_sha256": hashlib.sha256(payload).hexdigest(),
})
report_path.write_text(json.dumps(report, ensure_ascii=True, indent=2), encoding="utf-8")
sys.stdout.write(f"LEGACY ARM COMPLETE chars={len(tail)} sha256={report['tail_utf8_sha256']}\\n")
'''

_NEW_ARM_SCRIPT = '''"""Bounded arm child: one helper startup-log tail read (evidence only).

Imports the framework normally from the inherited configured PYTHONPATH; the
import happens before the timed call. Times exactly the single helper call.
"""
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

from kernel_optimizer.agents.log_tail import read_startup_log_tail

log_path = Path(sys.argv[1])
report_path = Path(sys.argv[2])

report = {
    "arm": "new",
    "read_method": "kernel_optimizer.agents.log_tail.read_startup_log_tail(path)",
    "memory_method": "VmHWM from Linux /proc/self/status, whole-child peak in KiB "
                     "(not interval attribution)",
    "timer": "time.monotonic around the single helper call only",
    "platform": platform.platform(),
    "python": sys.version.split()[0],
    "interpreter": sys.executable,
    "missing": [],
}

t0 = time.monotonic()
tail = read_startup_log_tail(log_path)
elapsed_s = time.monotonic() - t0

vmhwm_kib = None
try:
    with open("/proc/self/status", "r", encoding="ascii", errors="replace") as status:
        for line in status:
            if line.startswith("VmHWM:"):
                vmhwm_kib = int(line.split()[1])
                break
except OSError as exc:
    report["missing"].append(f"/proc/self/status read failed: {exc!r}")
if vmhwm_kib is None:
    report["missing"].append("VmHWM line unavailable on this kernel")

payload = tail.encode("utf-8")
report.update({
    "elapsed_s": elapsed_s,
    "vmhwm_kib": vmhwm_kib,
    "tail": tail,
    "tail_chars": len(tail),
    "tail_utf8_hex": payload.hex(),
    "tail_utf8_sha256": hashlib.sha256(payload).hexdigest(),
})
report_path.write_text(json.dumps(report, ensure_ascii=True, indent=2), encoding="utf-8")
sys.stdout.write(f"NEW ARM COMPLETE chars={len(tail)} sha256={report['tail_utf8_sha256']}\\n")
'''


def _build_64mib_fixture(path: Path) -> None:
    """One fixed 64 MiB synthetic logfile, written in bounded 1 MiB chunks.

    An unbroken ASCII region (no newlines) followed by a predetermined small
    suffix with CRLF, a standalone CR, multibyte Unicode, malformed bytes and an
    incomplete trailing UTF-8 sequence. No private, provider or user data.
    """
    region_len = _TOTAL_BYTES - len(_FIXTURE_SUFFIX)
    assert region_len > 0 and len(_REGION_PATTERN) == 64
    block = _REGION_PATTERN * (_WRITE_CHUNK // len(_REGION_PATTERN))
    with path.open("wb") as fh:
        remaining = region_len
        while remaining >= len(block):
            fh.write(block)
            remaining -= len(block)
        if remaining:
            fh.write((_REGION_PATTERN * (remaining // len(_REGION_PATTERN) + 1))[:remaining])
        fh.write(_FIXTURE_SUFFIX)
    assert path.stat().st_size == _TOTAL_BYTES


def _expected_tail_from_construction() -> str:
    """The 2000-char tail implied by the fixture's construction, without reading the fixture.

    The ASCII region is newline-free, so universal-newline translation applies
    only inside the suffix; decoding the suffix with the same incremental codec
    and translating it the way text mode does gives the full expected tail.
    """
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    decoded_suffix = decoder.decode(_FIXTURE_SUFFIX, True)
    translated_suffix = decoded_suffix.replace("\r\n", "\n").replace("\r", "\n")
    region_len = _TOTAL_BYTES - len(_FIXTURE_SUFFIX)
    needed = max(0, 2000 - len(translated_suffix))
    pattern = _REGION_PATTERN.decode("ascii")
    start = (region_len - needed) % len(pattern)
    pool = pattern * (needed // len(pattern) + 2)
    return (pool[start:start + needed] + translated_suffix)[-2000:]


def _source_facts(path: Path) -> dict:
    """SHA256 (streamed), exact size and stat device/inode/nlink of the fixture."""
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as fh:
        while True:
            block = fh.read(_WRITE_CHUNK)
            if not block:
                break
            digest.update(block)
            size += len(block)
    st = path.stat()
    return {"sha256": digest.hexdigest(), "size": size, "st_size": st.st_size,
            "dev": st.st_dev, "ino": st.st_ino, "nlink": st.st_nlink}


def _write_evidence(path: Path, payload: dict, secondary: list[str]) -> None:
    """Persist evidence; an IO failure is a separate recorded failure, never a silent success."""
    try:
        path.write_text(json.dumps(payload, ensure_ascii=True, indent=2), encoding="utf-8")
    except OSError as exc:
        secondary.append(f"evidence write failed for {path.name}: {exc!r}")


def _run_arm(name: str, script_path: Path, log_path: Path, evidence_dir: Path,
             secondary: list[str]) -> dict:
    """Run one evidence child with FILE stdout/stderr and persist everything it produced.

    Launch evidence (argv, PID, complete script bytes/hash) is persisted inside
    the child-ownership try/finally; completion, returncode, observed reaping,
    complete stdout/stderr and the child's full report are persisted before any
    assertion and before the next arm. Unavailable facts stay null/labelled.
    """
    report_path = evidence_dir / f"{name}.report.json"
    stdout_path = evidence_dir / f"{name}.stdout"
    stderr_path = evidence_dir / f"{name}.stderr"
    argv = [sys.executable, str(script_path), str(log_path), str(report_path)]
    record: dict = {"arm": name, "argv": argv, "pid": None, "returncode": None,
                    "timed_out": False, "reaped": None, "stdout": None, "stderr": None,
                    "report": None, "missing": []}
    try:
        script_bytes = script_path.read_bytes()
    except OSError as exc:
        secondary.append(f"script read failed for {script_path.name}: {exc!r}")
        script_bytes = b""
    record["script"] = script_bytes.decode("utf-8", errors="replace")
    record["script_sha256"] = hashlib.sha256(script_bytes).hexdigest()

    with stdout_path.open("wb") as out_fh, stderr_path.open("wb") as err_fh:
        try:
            proc = subprocess.Popen(argv, stdout=out_fh, stderr=err_fh)
        except OSError as exc:
            record["missing"].append(f"launch failed: {exc!r}")
            _write_evidence(evidence_dir / f"{name}.evidence.json", record, secondary)
            return record
        try:
            record["pid"] = proc.pid
            _write_evidence(evidence_dir / f"{name}.launch.json", record, secondary)
            try:
                record["returncode"] = proc.wait(timeout=_ARM_WAIT_S)
            except subprocess.TimeoutExpired:
                record["timed_out"] = True
                record["missing"].append(
                    f"owned child exceeded {_ARM_WAIT_S}s and was killed")
                try:
                    proc.kill()
                    record["returncode"] = proc.wait(timeout=30)
                except Exception as exc:  # noqa: BLE001 -- cleanup must not mask the first failure
                    record["missing"].append(f"cleanup of owned child failed: {exc!r}")
        finally:
            try:
                record["reaped"] = proc.poll() is not None
            except OSError as exc:
                record["missing"].append(f"reaping observation failed: {exc!r}")
            _write_evidence(evidence_dir / f"{name}.completion.json", {
                "arm": name, "pid": record["pid"], "returncode": record["returncode"],
                "timed_out": record["timed_out"], "reaped": record["reaped"],
                "missing": list(record["missing"]),
            }, secondary)

    record["stdout"] = stdout_path.read_text(encoding="utf-8", errors="replace")
    record["stderr"] = stderr_path.read_text(encoding="utf-8", errors="replace")
    if report_path.exists():
        try:
            record["report"] = json.loads(report_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            record["missing"].append(f"child report unparsable: {exc!r}")
    else:
        record["missing"].append("child report unavailable")
    _write_evidence(evidence_dir / f"{name}.evidence.json", record, secondary)
    return record


def test_two_subprocesses_legacy_read_once_vs_helper_once_on_one_64mib_fixture(tmp_path):
    """Exactly two fresh CPU children, sequentially, same interpreter and fixture.

    Arm 1 performs the legacy whole-file read expression once; arm 2 calls the new
    helper once. Each child persists the FULL returned tail, its UTF-8 encoding
    and hash, its own VmHWM, platform and the elapsed time of its single read.
    Equality is asserted only after both arms independently persisted evidence.
    No threshold on time or memory is asserted: fixed order, page cache, import
    and scheduling confound those, so they are recorded as facts only.
    """
    evidence_dir = tmp_path / "startup-log-tail-evidence"
    evidence_dir.mkdir()
    fixture = tmp_path / "startup-log-64mib.log"
    legacy_script = evidence_dir / "arm_legacy.py"
    new_script = evidence_dir / "arm_new.py"
    legacy_script.write_text(_LEGACY_ARM_SCRIPT, encoding="utf-8")
    new_script.write_text(_NEW_ARM_SCRIPT, encoding="utf-8")
    secondary: list[str] = []

    _build_64mib_fixture(fixture)
    before = _source_facts(fixture)

    legacy = _run_arm("legacy", legacy_script, fixture, evidence_dir, secondary)
    after_legacy = _source_facts(fixture)
    new = _run_arm("new", new_script, fixture, evidence_dir, secondary)
    after_new = _source_facts(fixture)

    expected_tail = _expected_tail_from_construction()
    _write_evidence(evidence_dir / "manifest.json", {
        "fixture": str(fixture),
        "fixture_size": _TOTAL_BYTES,
        "fixture_sha256_before": before["sha256"],
        "fixture_sha256_after_legacy_arm": after_legacy["sha256"],
        "fixture_sha256_after_new_arm": after_new["sha256"],
        "source_before": before,
        "source_after_legacy_arm": after_legacy,
        "source_after_new_arm": after_new,
        "expected_tail": expected_tail,
        "expected_tail_utf8_sha256": hashlib.sha256(expected_tail.encode("utf-8")).hexdigest(),
        "legacy": {k: legacy[k] for k in
                   ("pid", "returncode", "timed_out", "reaped", "missing")},
        "new": {k: new[k] for k in ("pid", "returncode", "timed_out", "reaped", "missing")},
        "secondary_failures": list(secondary),
        "note": "facts only; no performance or memory-gain claim is made from this evidence",
    }, secondary)

    problems: list[str] = []
    for arm, rec in (("legacy", legacy), ("new", new)):
        if rec["timed_out"]:
            problems.append(f"{arm} arm exceeded {_ARM_WAIT_S}s")
        if rec["returncode"] != 0:
            problems.append(f"{arm} arm returncode={rec['returncode']}")
        if rec["report"] is None:
            problems.append(f"{arm} arm report unavailable: {rec['missing']}")
    if problems:
        problems.extend(f"secondary evidence failure: {item}" for item in secondary)
        pytest.fail("; ".join(problems) + f" (evidence kept under {evidence_dir})", pytrace=False)
    assert secondary == [], "evidence persistence itself reported failures"

    assert before == after_legacy == after_new, (
        "the fixture changed across an arm: sha256/size/dev/ino/nlink must be preserved")
    assert before["size"] == _TOTAL_BYTES and before["st_size"] == _TOTAL_BYTES

    legacy_report, new_report = legacy["report"], new["report"]
    assert legacy_report["tail"] == new_report["tail"] == expected_tail, (
        "legacy expression, helper and construction-derived expectation disagree")
    assert legacy_report["tail_utf8_hex"] == new_report["tail_utf8_hex"]
    assert legacy_report["tail_utf8_sha256"] == new_report["tail_utf8_sha256"]
    assert len(legacy_report["tail"]) == 2000
    for label, rep in (("legacy", legacy_report), ("new", new_report)):
        assert rep["missing"] == [], f"{label} arm missed facts: {rep['missing']}"
        assert isinstance(rep["vmhwm_kib"], int) and rep["vmhwm_kib"] > 0, (
            f"{label} arm did not capture its own VmHWM")
        assert isinstance(rep["elapsed_s"], float) and rep["elapsed_s"] >= 0.0
        assert rep["platform"] and rep["memory_method"]
    for rec in (legacy, new):
        assert rec["reaped"] is True and not rec["timed_out"]
        assert isinstance(rec["pid"], int)
    assert legacy["stdout"].startswith("LEGACY ARM COMPLETE")
    assert new["stdout"].startswith("NEW ARM COMPLETE")
