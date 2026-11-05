"""v7: explicit startup health HTTP connection reuse (KERNEL_OPT_STARTUP_HTTP_REUSE).

Contract under test (see agents/startup_http_contract.md): absent/"0" keeps the
original top-level httpx.get path with zero client construction/close/cookie
operations, "1" lets exactly ONE lazily created private httpx.Client serve the
existing GET points of exactly one `_wait_healthy` invocation with top-level
cookie independence, and any other spelling raises ValueError at invocation
entry before any other work. The original GET URL, timeout=3.0, redirect
behaviour, HTTPError handling, 0.5s sleeps, deadline clock positions, process
exit priority and COMPLETE error messages are unchanged, and the one client is
closed exactly once on every exit path with an explicit composite error shape
when a close failure rides on a primary failure.

Declared real subprocesses: EXACTLY ONE -- the single test-owned, stdlib-only
HTTP/1.1 loopback server child in `test_two_real_wait_healthy_arms_...`, on a
dynamically assigned loopback port, with no framework/model/Torch imports. Every
other test in this file is in-process and uses only the clearly labelled narrow
doubles below (`_Fake*`/`_*Double`), injected on the runtime-owned dependency
surface (`runtime.time`, `runtime.httpx`, `runtime.read_startup_log_tail`,
`startup_http.httpx`) -- never as a global stdlib/HTTPX replacement.
"""

from __future__ import annotations

import ast
import hashlib
import json
import platform
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from kernel_optimizer.agents import runtime, startup_http
from kernel_optimizer.config import OpencodeConfig

VAR = startup_http.STARTUP_HTTP_REUSE_ENV
BASE = "http://127.0.0.1:1"
URL = f"{BASE}/config"


# --------------------------------------------------------------------------------------------------
# Clearly labelled in-process doubles (narrow dependency surface only)
# --------------------------------------------------------------------------------------------------


class _FakeClock:
    """Clock double for `runtime.time`: records monotonic/sleep in exact order."""

    def __init__(self, events: list) -> None:
        self._events = events
        self._now = 0.0

    def monotonic(self):
        self._events.append(("monotonic", self._now))
        return self._now

    def sleep(self, seconds):
        self._events.append(("sleep", seconds))
        self._now += seconds


class _FakeHttpxModule:
    """HTTPX module double for `runtime.httpx`: records top-level GETs only."""

    HTTPError = httpx.HTTPError  # the real class, so the production handler binds

    def __init__(self, events: list, script=(), during_get=None) -> None:
        self._events = events
        self._script = list(script)
        self._i = 0
        self._during_get = during_get

    def get(self, url, timeout=None, **extra):
        if self._during_get is not None:
            self._during_get()
        self._events.append(("httpx_get", url, timeout, tuple(sorted(extra))))
        item = self._script[min(self._i, len(self._script) - 1)]
        self._i += 1
        if callable(item):
            item = item()
        if isinstance(item, BaseException):
            raise item
        return item


class _RecordingCookies(httpx.Cookies):
    """A REAL httpx cookie jar that records owner clear() calls (labelled double)."""

    def __init__(self, events: list, ordinal: int) -> None:
        super().__init__()
        self._events = events
        self._ordinal = ordinal

    def clear(self, *args, **kwargs):
        self._events.append(("cookies_clear", self._ordinal))
        return super().clear(*args, **kwargs)


class _ClientDouble:
    """One owned-client double: records GETs, cookie state at request time, closes."""

    def __init__(self, events: list, ordinal: int, script=(), close_error=None,
                 during_get=None, set_cookie_after_get=False, barrier=None) -> None:
        self._events = events
        self._ordinal = ordinal
        self._script = list(script)
        self._i = 0
        self._close_error = close_error
        self._during_get = during_get
        self._set_cookie_after_get = set_cookie_after_get
        self._barrier = barrier
        self.cookies = _RecordingCookies(events, ordinal)
        self.close_calls = 0

    def get(self, url, timeout=None, **extra):
        if self._during_get is not None:
            self._during_get()
        self._events.append(("client_get", self._ordinal, url, timeout,
                             tuple(sorted(extra)), len(self.cookies)))
        item = self._script[min(self._i, len(self._script) - 1)]
        self._i += 1
        if callable(item):
            item = item()
        if self._set_cookie_after_get:
            # Emulate what real HTTPX does to a Client jar on a Set-Cookie response.
            self.cookies.set("startup_health", "503", domain="127.0.0.1", path="/")
            self._events.append(("cookie_set", self._ordinal))
        if self._barrier is not None:
            self._events.append(("barrier_enter", self._ordinal))
            self._barrier.wait(timeout=30.0)
        if isinstance(item, BaseException):
            raise item
        return item

    def close(self):
        self.close_calls += 1
        self._events.append(("client_close", self._ordinal))
        if self._close_error is not None:
            raise self._close_error


class _FakeStartupHttpxModule:
    """HTTPX module double for `startup_http.httpx`: constructs client doubles."""

    HTTPError = httpx.HTTPError

    def __init__(self, events: list, script=(), close_error=None, ctor_error=None,
                 **client_kw) -> None:
        self._events = events
        self._script = list(script)
        self._close_error = close_error
        self._ctor_error = ctor_error
        self._client_kw = client_kw
        self.constructed: list[_ClientDouble] = []

    def Client(self, *args, **kwargs):
        if self._ctor_error is not None:
            self._events.append(("client_new_failed",))
            raise self._ctor_error
        ordinal = len(self.constructed) + 1
        client = _ClientDouble(self._events, ordinal, self._script,
                               close_error=self._close_error, **self._client_kw)
        self.constructed.append(client)
        self._events.append(("client_new", ordinal))
        return client


class _FakeProcDouble:
    """Process double: mutable rc so a test can exit the child mid-wait."""

    def __init__(self, events: list, rc=None) -> None:
        self._events = events
        self.rc = rc
        self.returncode = rc
        self.polls = 0

    def poll(self):
        self.polls += 1
        self._events.append(("poll", self.rc))
        self.returncode = self.rc
        return self.rc


class _ScriptedTail:
    """Log-tail double for `runtime.read_startup_log_tail` (labelled)."""

    def __init__(self, events: list, result="") -> None:
        self._events = events
        self._result = result
        self.calls = 0

    def __call__(self, path):
        self.calls += 1
        self._events.append(("tail", str(path)))
        if isinstance(self._result, BaseException):
            raise self._result
        return self._result


def _install_doubles(monkeypatch, *, script=(), close_error=None, ctor_error=None,
                     tail_result="", proc_rc=None, attach_proc=False,
                     startup_timeout_s=10.0, during_get=None, **client_kw):
    """Patch only the runtime-owned dependency surface and build a real server."""
    events: list = []
    clock = _FakeClock(events)
    http_mod = _FakeHttpxModule(events, script, during_get=during_get)
    sh_mod = _FakeStartupHttpxModule(events, script=script, close_error=close_error,
                                     ctor_error=ctor_error, during_get=during_get,
                                     **client_kw)
    tail = _ScriptedTail(events, tail_result)
    monkeypatch.setattr(runtime, "time", clock)
    monkeypatch.setattr(runtime, "httpx", http_mod)
    monkeypatch.setattr(startup_http, "httpx", sh_mod)
    monkeypatch.setattr(runtime, "read_startup_log_tail", tail)
    srv = runtime.OpencodeServer(
        OpencodeConfig(server_url=BASE, startup_timeout_s=startup_timeout_s),
        log_path=Path("opencode-server-test.log"))
    proc = _FakeProcDouble(events, rc=proc_rc)
    if proc_rc is not None or attach_proc:
        srv.proc = proc
    return SimpleNamespace(events=events, clock=clock, http=http_mod, sh=sh_mod,
                           tail=tail, srv=srv, proc=proc)


def _ok(status):
    return httpx.Response(status)


# --------------------------------------------------------------------------------------------------
# Option parsing: exact spelling, entry capture
# --------------------------------------------------------------------------------------------------


def test_option_parse_exact_spelling():
    assert startup_http.parse_startup_reuse(None) is False
    assert startup_http.parse_startup_reuse("0") is False
    assert startup_http.parse_startup_reuse("1") is True
    for bad in ["", "01", " 1", "1 ", "2", "-1", "0x1", "true", "yes", "on",
                "1\n", "\x001", "0 "]:
        with pytest.raises(ValueError) as caught:
            startup_http.parse_startup_reuse(bad)
        assert VAR in str(caught.value), (
            f"the error for {bad!r} does not name the variable it came from")
        assert repr(bad) in str(caught.value), (
            f"the error for {bad!r} does not show the offending value")


def test_invalid_option_fails_before_any_side_effect(monkeypatch):
    """Any other value must raise at entry, before clock/poll/log/HTTP/sleep."""
    for bad in ["bogus", "", "01", " 1"]:
        monkeypatch.setenv(VAR, bad)
        d = _install_doubles(monkeypatch, script=[_ok(200)], attach_proc=True)
        with pytest.raises(ValueError) as caught:
            d.srv._wait_healthy()
        assert repr(bad) in str(caught.value)
        assert d.events == [], (
            f"invalid value {bad!r} was not rejected before every side effect: {d.events}")
        assert d.sh.constructed == [] and d.tail.calls == 0 and d.proc.polls == 0


def test_option_captured_once_at_entry_under_environment_mutation(monkeypatch):
    """The mode is frozen at entry; mutating the env mid-call changes nothing."""
    # (a) enabled at entry, corrupted mid-call: still the one client, no ValueError.
    monkeypatch.setenv(VAR, "1")

    def corrupt_after_first():
        monkeypatch.setenv(VAR, "junk")

    d = _install_doubles(monkeypatch, script=[_ok(503), _ok(200)],
                         during_get=corrupt_after_first)
    assert d.srv._wait_healthy() is None
    assert [e[0] for e in d.events].count("client_get") == 2
    assert [e[0] for e in d.events].count("httpx_get") == 0
    assert len(d.sh.constructed) == 1

    # (b) absent at entry, set to "1" mid-call: the call stays on the legacy path.
    monkeypatch.delenv(VAR, raising=False)

    def enable_after_first():
        monkeypatch.setenv(VAR, "1")

    d = _install_doubles(monkeypatch, script=[_ok(503), _ok(200)],
                         during_get=enable_after_first)
    assert d.srv._wait_healthy() is None
    assert [e[0] for e in d.events].count("httpx_get") == 2
    assert d.sh.constructed == []

    # (c) enabled at entry, unset mid-call: still the one client for later GETs.
    monkeypatch.setenv(VAR, "1")

    def unset_after_first():
        monkeypatch.delenv(VAR, raising=False)

    d = _install_doubles(monkeypatch, script=[_ok(503), _ok(200)],
                         during_get=unset_after_first)
    assert d.srv._wait_healthy() is None
    assert [e[0] for e in d.events].count("client_get") == 2
    assert len(d.sh.constructed) == 1


# --------------------------------------------------------------------------------------------------
# Default-off: the original path with zero owned-client operations
# --------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["absent", "zero"])
def test_default_off_makes_zero_owned_client_operations(monkeypatch, mode):
    if mode == "absent":
        monkeypatch.delenv(VAR, raising=False)
    else:
        monkeypatch.setenv(VAR, "0")
    d = _install_doubles(monkeypatch, script=[_ok(503), httpx.ConnectError("e1"), _ok(200)])
    assert d.srv._wait_healthy() is None
    gets = [e for e in d.events if e[0] == "httpx_get"]
    assert len(gets) == 3, "the polling itself must not change"
    for e in gets:
        assert e[1] == URL and e[2] == 3.0 and e[3] == (), (
            f"a default-off GET changed shape: {e}")
    client_events = [e[0] for e in d.events
                     if e[0].startswith("client_") or e[0] == "cookies_clear"]
    assert client_events == [], (
        f"default-off performed owned-client operations: {client_events}")


def test_default_off_timeout_message_is_unchanged(monkeypatch):
    monkeypatch.delenv(VAR, raising=False)
    d = _install_doubles(monkeypatch,
                         script=[httpx.ConnectError("first"), httpx.ConnectError("second"),
                                 httpx.ConnectError("third refusal")],
                         startup_timeout_s=1.2)
    with pytest.raises(runtime.AgentCallError) as caught:
        d.srv._wait_healthy()
    assert str(caught.value) == (
        "opencode server not healthy at http://127.0.0.1:1: third refusal"), (
        "the deadline message changed, or last_err is not the LAST error")
    assert [e[0] for e in d.events].count("httpx_get") == 3


# --------------------------------------------------------------------------------------------------
# Enabled: lazy allocation points, request flow, exact order and counts
# --------------------------------------------------------------------------------------------------


def test_enabled_no_client_when_process_already_exited(monkeypatch):
    for mode, prepare in (("enabled", lambda m: m.setenv(VAR, "1")),
                          ("default", lambda m: m.delenv(VAR, raising=False))):
        prepare(monkeypatch)
        d = _install_doubles(monkeypatch, script=[_ok(200)], proc_rc=7,
                             tail_result="SOME TAIL")
        with pytest.raises(runtime.AgentCallError) as caught:
            d.srv._wait_healthy()
        assert str(caught.value) == (
            "opencode serve exited rc=7 (was starting on http://127.0.0.1:1; a bare "
            "ServeError here usually means another process already holds that port): "
            "SOME TAIL"), f"[{mode}] the exited-process message changed"
        assert d.sh.constructed == [], f"[{mode}] a client was built for a dead child"
        assert d.events == [("monotonic", 0.0), ("monotonic", 0.0), ("poll", 7),
                            ("tail", "opencode-server-test.log")], (
            f"[{mode}] an exited child still caused work: {d.events}")


def test_enabled_no_client_when_deadline_already_exhausted(monkeypatch):
    monkeypatch.setenv(VAR, "1")
    d = _install_doubles(monkeypatch, script=[_ok(200)], startup_timeout_s=0.0)
    with pytest.raises(runtime.AgentCallError) as caught:
        d.srv._wait_healthy()
    assert str(caught.value) == "opencode server not healthy at http://127.0.0.1:1: None"
    assert d.sh.constructed == []
    assert d.events == [("monotonic", 0.0), ("monotonic", 0.0)], (
        f"work happened on an exhausted deadline: {d.events}")


def test_enabled_success_after_non200_and_httperror(monkeypatch):
    monkeypatch.setenv(VAR, "1")
    d = _install_doubles(monkeypatch,
                         script=[_ok(503), httpx.ConnectError("mid-wait"), _ok(200)])
    assert d.srv._wait_healthy() is None
    assert len(d.sh.constructed) == 1, "more than one client was created"
    client = d.sh.constructed[0]
    assert client.close_calls == 1, "the owned client was not closed exactly once"
    assert [e[0] for e in d.events].count("client_get") == 3
    assert [e[0] for e in d.events].count("httpx_get") == 0, "no fallback to top-level GET"
    sleeps = [e for e in d.events if e[0] == "sleep"]
    assert sleeps == [("sleep", 0.5), ("sleep", 0.5)], (
        f"the original 0.5s cadence changed: {sleeps}")


def test_enabled_exact_get_sleep_clock_order_and_counts(monkeypatch):
    monkeypatch.setenv(VAR, "1")
    d = _install_doubles(monkeypatch, script=[_ok(503), _ok(503), _ok(200)])
    assert d.srv._wait_healthy() is None
    assert d.events == [
        ("monotonic", 0.0), ("monotonic", 0.0),
        ("client_new", 1), ("cookies_clear", 1),
        ("client_get", 1, URL, 3.0, (), 0),
        ("sleep", 0.5),
        ("monotonic", 0.5),
        ("cookies_clear", 1),
        ("client_get", 1, URL, 3.0, (), 0),
        ("sleep", 0.5),
        ("monotonic", 1.0),
        ("cookies_clear", 1),
        ("client_get", 1, URL, 3.0, (), 0),
        ("client_close", 1),
    ], "GET/sleep/clock/allocation order or counts diverged from the original loop"


def test_default_off_exact_get_sleep_clock_order_and_counts(monkeypatch):
    monkeypatch.delenv(VAR, raising=False)
    d = _install_doubles(monkeypatch, script=[_ok(503), _ok(503), _ok(200)])
    assert d.srv._wait_healthy() is None
    assert d.events == [
        ("monotonic", 0.0), ("monotonic", 0.0),
        ("httpx_get", URL, 3.0, ()),
        ("sleep", 0.5),
        ("monotonic", 0.5),
        ("httpx_get", URL, 3.0, ()),
        ("sleep", 0.5),
        ("monotonic", 1.0),
        ("httpx_get", URL, 3.0, ()),
    ], "the default-off order or counts diverged from the original loop"


def test_enabled_timeout_last_err_and_complete_text(monkeypatch):
    monkeypatch.setenv(VAR, "1")
    d = _install_doubles(monkeypatch,
                         script=[httpx.ConnectError("first"), httpx.ConnectError("second"),
                                 httpx.ConnectError("third refusal")],
                         startup_timeout_s=1.2)
    with pytest.raises(runtime.AgentCallError) as caught:
        d.srv._wait_healthy()
    assert str(caught.value) == (
        "opencode server not healthy at http://127.0.0.1:1: third refusal")
    assert d.sh.constructed[0].close_calls == 1, (
        "the owned client leaked past a deadline failure")
    assert [e[0] for e in d.events].count("client_get") == 3


def test_enabled_process_exit_mid_wait_closes_the_client(monkeypatch):
    monkeypatch.setenv(VAR, "1")
    holder = {}

    def exit_child_after_first_get():
        proc = holder.get("proc")
        if proc is not None and not holder.get("armed"):
            holder["armed"] = True
            proc.rc = 8
            proc.returncode = 8

    d = _install_doubles(monkeypatch, script=[_ok(503)], attach_proc=True,
                         tail_result="TAIL B", during_get=exit_child_after_first_get)
    holder["proc"] = d.proc
    with pytest.raises(runtime.AgentCallError) as caught:
        d.srv._wait_healthy()
    assert str(caught.value) == (
        "opencode serve exited rc=8 (was starting on http://127.0.0.1:1; a bare "
        "ServeError here usually means another process already holds that port): TAIL B")
    assert len(d.sh.constructed) == 1
    assert d.sh.constructed[0].close_calls == 1, "client stayed open across a dead child"
    assert [e[0] for e in d.events].count("client_get") == 1


def test_process_exit_message_parity_and_oserror_tail(monkeypatch):
    """Complete message parity across modes, including the OSError tail branch."""
    with_tail = ("opencode serve exited rc=3 (was starting on http://127.0.0.1:1; a "
                 "bare ServeError here usually means another process already holds "
                 "that port): ")
    messages = {}
    for mode, prepare in (("enabled", lambda m: m.setenv(VAR, "1")),
                          ("default", lambda m: m.delenv(VAR, raising=False))):
        prepare(monkeypatch)
        d = _install_doubles(monkeypatch, script=[_ok(200)], proc_rc=3,
                             tail_result=OSError("log unreadable"))
        with pytest.raises(runtime.AgentCallError) as caught:
            d.srv._wait_healthy()
        messages[mode] = str(caught.value)
        assert d.sh.constructed == [], f"[{mode}] a client was built for a dead child"
    assert messages["enabled"] == messages["default"] == with_tail, (
        f"the OSError tail branch diverged: {messages}")


# --------------------------------------------------------------------------------------------------
# Cookie independence and per-call ownership
# --------------------------------------------------------------------------------------------------


def test_cookie_independence_between_health_gets(monkeypatch):
    monkeypatch.setenv(VAR, "1")
    d = _install_doubles(monkeypatch, script=[_ok(503), _ok(503), _ok(200)],
                         set_cookie_after_get=True)
    assert d.srv._wait_healthy() is None
    client = d.sh.constructed[0]
    # Every response "set" a cookie (3 cookie_set events prove the jar really filled).
    assert [e[0] for e in d.events].count("cookie_set") == 3
    gets = [e for e in d.events if e[0] == "client_get"]
    assert len(gets) == 3
    for e in gets:
        assert e[5] == 0, (
            f"a later health GET carried cookies from an earlier response: {e}")
    assert [e[0] for e in d.events].count("cookies_clear") == 3

    # A SECOND enabled invocation gets a fresh client with a fresh, empty jar.
    monkeypatch.setenv(VAR, "1")
    d2 = _install_doubles(monkeypatch, script=[_ok(200)], set_cookie_after_get=True)
    assert d2.srv._wait_healthy() is None
    assert d2.sh.constructed[0] is not client, "the same client was reused across calls"
    assert [e for e in d2.events if e[0] == "client_get"][0][5] == 0


def test_unique_ownership_per_call_and_no_instance_storage(monkeypatch):
    monkeypatch.setenv(VAR, "1")
    d = _install_doubles(monkeypatch, script=[_ok(503), _ok(200)])
    srv = d.srv
    assert srv._wait_healthy() is None
    assert srv._wait_healthy() is None
    news = [e for e in d.events if e[0] == "client_new"]
    closes = [e for e in d.events if e[0] == "client_close"]
    assert news == [("client_new", 1), ("client_new", 2)], (
        "each invocation must construct its own client")
    assert closes == [("client_close", 1), ("client_close", 2)]
    assert d.events.index(("client_close", 1)) < d.events.index(("client_new", 2)), (
        "the first client outlived its own invocation")
    assert not any(isinstance(v, _ClientDouble) for v in vars(srv).values()), (
        "a reusable client was stored on the server object")
    assert not any(isinstance(v, _ClientDouble) for v in vars(startup_http).values()), (
        "a reusable client was cached at module level")


def test_concurrent_calls_own_distinct_clients(monkeypatch):
    monkeypatch.setenv(VAR, "1")
    barrier = threading.Barrier(2)
    d = _install_doubles(monkeypatch, script=[_ok(200)], barrier=barrier)
    srv_b = runtime.OpencodeServer(
        OpencodeConfig(server_url=BASE, startup_timeout_s=10.0),
        log_path=Path("opencode-server-test.log"))
    outcomes = {}

    def run(srv, key):
        try:
            outcomes[key] = {"return": srv._wait_healthy()}
        except BaseException as exc:  # recorded, re-raised in the main thread below
            outcomes[key] = {"error": f"{type(exc).__name__}: {exc}"}

    t1 = threading.Thread(target=run, args=(d.srv, "a"))
    t2 = threading.Thread(target=run, args=(srv_b, "b"))
    t1.start()
    t2.start()
    t1.join(timeout=30.0)
    t2.join(timeout=30.0)
    assert not t1.is_alive() and not t2.is_alive(), "a concurrent call never finished"
    assert outcomes == {"a": {"return": None}, "b": {"return": None}}, outcomes
    at_barrier = {e[1] for e in d.events if e[0] == "barrier_enter"}
    assert at_barrier == {1, 2}, (
        f"two concurrent calls did not own two distinct live clients: {at_barrier}")
    closes = sorted(e[1] for e in d.events if e[0] == "client_close")
    assert closes == [1, 2], "each concurrent call must close exactly its own client"


# --------------------------------------------------------------------------------------------------
# Failure matrix: construction, close-only, primary+close, BaseException, nested groups
# --------------------------------------------------------------------------------------------------


def test_construction_failure_propagates_without_close_or_retry(monkeypatch):
    monkeypatch.setenv(VAR, "1")
    ctor_error = RuntimeError("client construction refused")
    d = _install_doubles(monkeypatch, script=[_ok(200)], ctor_error=ctor_error)
    with pytest.raises(RuntimeError) as caught:
        d.srv._wait_healthy()
    assert caught.value is ctor_error, "the construction error object was replaced"
    assert d.events == [("monotonic", 0.0), ("monotonic", 0.0), ("client_new_failed",)], (
        f"construction failed into an unexpected path: {d.events}")
    assert not any(e[0] in ("client_get", "httpx_get", "sleep", "client_close")
                   for e in d.events), (
        "a failed construction was retried, fell back to top-level GET, or invented a close")


def test_close_only_failure_propagates(monkeypatch):
    monkeypatch.setenv(VAR, "1")
    close_error = OSError("close refused")
    d = _install_doubles(monkeypatch, script=[_ok(200)], close_error=close_error)
    with pytest.raises(OSError) as caught:
        d.srv._wait_healthy()
    assert caught.value is close_error, "the close error object was replaced"
    assert d.sh.constructed[0].close_calls == 1
    assert [e[0] for e in d.events].count("client_get") == 1


def test_primary_preserved_when_close_succeeds(monkeypatch):
    monkeypatch.setenv(VAR, "1")
    primary = RuntimeError("primary kept")
    cause = KeyError("root cause")
    primary.__cause__ = cause
    d = _install_doubles(monkeypatch, script=[primary])
    with pytest.raises(RuntimeError) as caught:
        d.srv._wait_healthy()
    assert caught.value is primary, "the primary exception object was replaced"
    assert caught.value.__cause__ is cause, "the primary exception's cause was overwritten"
    assert d.sh.constructed[0].close_calls == 1


def test_primary_plus_close_failure_raises_ordered_group(monkeypatch):
    monkeypatch.setenv(VAR, "1")
    close_error = ValueError("late close failure")
    d = _install_doubles(monkeypatch, script=[httpx.ConnectError("no server")],
                         close_error=close_error, startup_timeout_s=1.2)
    with pytest.raises(BaseExceptionGroup) as caught:
        d.srv._wait_healthy()
    group = caught.value
    assert isinstance(group, ExceptionGroup), (
        "all-Exception members must hit the standard automatic ExceptionGroup downcast")
    assert len(group.exceptions) == 2
    first, second = group.exceptions
    assert isinstance(first, runtime.AgentCallError)
    assert str(first) == "opencode server not healthy at http://127.0.0.1:1: no server"
    assert second is close_error, "the close error must be the exact second member"
    assert d.sh.constructed[0].close_calls == 1


def test_baseexception_primary_makes_a_real_baseexceptiongroup(monkeypatch):
    monkeypatch.setenv(VAR, "1")
    interrupt = KeyboardInterrupt("interrupted mid-wait")
    close_error = OSError("close also failed")
    d = _install_doubles(monkeypatch, script=[interrupt], close_error=close_error)
    with pytest.raises(BaseExceptionGroup) as caught:
        d.srv._wait_healthy()
    group = caught.value
    assert not isinstance(group, ExceptionGroup), (
        "a KeyboardInterrupt member must NOT downcast to ExceptionGroup")
    assert group.exceptions[0] is interrupt
    assert group.exceptions[1] is close_error


def test_baseexception_alone_is_preserved_and_client_closed(monkeypatch):
    monkeypatch.setenv(VAR, "1")
    interrupt = KeyboardInterrupt("interrupted alone")
    d = _install_doubles(monkeypatch, script=[interrupt])
    with pytest.raises(KeyboardInterrupt) as caught:
        d.srv._wait_healthy()
    assert caught.value is interrupt, "the BaseException object was replaced"
    assert d.sh.constructed[0].close_calls == 1


def test_close_helper_group_identity_order_and_no_flattening(monkeypatch):
    """Helper-unit contract: exact members, order, nested groups kept as members."""
    close_error = OSError("close failed too")
    inner = ExceptionGroup("inner failures", [ValueError("a"), TypeError("b")])
    d = _install_doubles(monkeypatch, script=[_ok(200)], close_error=close_error)
    owner = startup_http.StartupHttpClientOwner()
    owner.allocate()  # uses the patched startup_http.httpx double module
    assert len(d.sh.constructed) == 1, "the owner did not construct its one client"
    with pytest.raises(BaseExceptionGroup) as caught:
        owner.close(inner)
    group = caught.value
    assert group is not inner, "the inner group was re-raised instead of aggregated"
    assert len(group.exceptions) == 2
    assert group.exceptions[0] is inner, "the nested group was not kept as one member"
    assert len(inner.exceptions) == 2, "the nested group was flattened"
    assert group.exceptions[1] is close_error, "close error must be exactly second"
    assert d.sh.constructed[0].close_calls == 1
    # No client, no close, no error:
    startup_http.StartupHttpClientOwner().close(ValueError("primary without client"))


# --------------------------------------------------------------------------------------------------
# Static scope: no unrelated code edits
# ---------------------------------------------------------------------------------------------------

# sha256 of ast.get_source_segment(...).strip() for every definition and module-level
# assignment of the ORIGINAL agents/runtime.py, except OpencodeServer._wait_healthy
# (the one method this revision integrates). Generated statically from the frozen
# original; the same extraction runs below on the module under test.
_ORIGINAL_RUNTIME_DEF_HASHES = {
    "AgentCallError": "d802e5f0e578bd3a62b0b921668067271b28c3edd24702e183a4e39cbef5ce3f",
    "OpencodeClient.__init__": "cf095dc1f4cf89a97f8139dfd505053824072307aeb9e07e98f5923fdfcbf383",
    "OpencodeClient._abort_and_close": "b76d6e096870b02d793a199f47d18dfd7b6e1ffb5d2354821f1a6921db40c404",
    "OpencodeClient._prompt": "114747262c717a94a608a1c1d7a6684388f130ff60308b92fb48711eb85d473e",
    "OpencodeClient._session_is_working": "5e9417cab1fb9e505c57688cd33b7cdc8723abff3576aa08a1ed83c12a9de09e",
    "OpencodeClient.abort": "92e9651dc7af8a2814479f53098b9e602b4822b564a795dfcb505b153dc68a78",
    "OpencodeClient.close": "450210de7157e10070ee00537e4325e903a9a14ca4cbc395321c3fff4b9ecf9c",
    "OpencodeClient.collect_usage": "98ca014e8ed33f20fe9493f487c0daaaf4f8f74830d89cdf6a4c6cc3bd57b5d3",
    "OpencodeClient.create_session": "2f5858b99ceb6a00016c722e71100f050f13b8cc262aec8aed58247aecc5078f",
    "OpencodeClient.idle_abort_s": "55f44088126d79cbaaf31b85afb112aee6065529cc1258ffed8a839c058f73b3",
    "OpencodeClient.prompt": "bff9de8e0ec562a16b3cda24869fb7adf05fdbb67556b1f918cbe653991cbeea",
    "OpencodeClient.respond_permission": "5c67098a23954a1c435ca9609bfa7a20f6bd8c007ecca5d27c14f059133baf41",
    "OpencodeServer.__init__": "347aab730dd49ce6944966ae4fe910047d8c4a536cb022060b12197b838f57b3",
    "OpencodeServer._reap_failed_proc": "aa59c09b7a6a18d61491a2e21be4b49b952feb44060c6456aeabd4448506f44d",
    "OpencodeServer._start_once": "654529bd0f59279b0170209cebee381f99ded31f58fbe2c0b454c01b2d4f84d0",
    "OpencodeServer.start": "7ce318634f9309fcedd1f183c518c5718f909372d9c1330350254bd08e0a77e5",
    "OpencodeServer.stop": "4e18a0bac94555c6352b9f893152e4b8c639e6442ac269a97044f2b97c87e579",
    "OpencodeServer.version": "5ac55e356542dcaa1998c3d795353580996dd21a916c0981bfb6a8e84e9895bb",
    "PromptResult": "0a41c258c665062d0826e2499cf98eeccc020dd7077ea58627c626d98d19df44",
    "_CUDA_ONLY_ENV": "5de39121134cc20cadff63f2111d37c2285dd60ec99620c36ae27be083a0dcf4",
    "_FENCED_JSON": "a2665bd5bef98e6e15109d5588f0bd8605629b055eb0d2ce8213f9ca9a39ba8e",
    "_free_port": "14aaa54187e2bdef852fb664b1cc5c7a09d7a0207d1d372c60eb195771606a31",
    "_looks_like_port_conflict": "b802779ad441b87f278c921af80bc2a86f68de522bafc4881ac56e6ed8b85eb2",
    "_memory_pressure": "43f65d474f81e871d413d24277651b00c2bb881bbdab53f29f580986fd70a328",
    "_output_fingerprint": "c2f809fcc879ce7528a23e303749d47542ab080acb49a774bbd211390b3e342a",
    "_shell_for_opencode": "3971709ed01a0082c905306defd40519979e0b1f13a5c09668226efb10abc970",
    "extract_fenced_json": "806165739a1c945d9d0924f23959dc79c1000d01268596a5f30bf50815fac34b",
    "provider_failure": "6b3a441dbe470890661260fd2f94458ff0fe1de89ca3d0f98209e9e3e37d6fb4",
    "resolve_opencode": "b1bfb6e07451034a8f7501a96adb370b6c2151314ba88bbaa073e898b650fa22",
}


def test_no_unrelated_code_edits_in_runtime_module():
    source = Path(runtime.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)

    def canon(node):
        seg = ast.get_source_segment(source, node)
        return hashlib.sha256(seg.strip().encode("utf-8")).hexdigest()

    actual = {}
    server_node = None
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if isinstance(node, ast.ClassDef):
                if node.name == "OpencodeServer":
                    server_node = node
                for m in node.body:
                    if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        key = f"{node.name}.{m.name}"
                        if key == "OpencodeServer._wait_healthy":
                            continue
                        actual[key] = canon(m)
                if node.name not in ("OpencodeServer", "OpencodeClient"):
                    actual[node.name] = canon(node)
            else:
                actual[node.name] = canon(node)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for t in targets:
                if isinstance(t, ast.Name):
                    actual[t.id] = canon(node)

    changed = {k for k in set(actual) | set(_ORIGINAL_RUNTIME_DEF_HASHES)
               if actual.get(k) != _ORIGINAL_RUNTIME_DEF_HASHES.get(k)}
    assert changed == set(), (
        f"definitions beyond OpencodeServer._wait_healthy changed: {sorted(changed)}")

    wait_src = None
    for node in ast.walk(server_node):
        if isinstance(node, ast.FunctionDef) and node.name == "_wait_healthy":
            wait_src = ast.get_source_segment(source, node)
    assert wait_src is not None
    for anchor in ["httpx.get(", "owner.get(", "timeout=3.0", "time.sleep(0.5)",
                   "read_startup_log_tail(", "startup_reuse_enabled()",
                   "exited rc=", "not healthy at "]:
        assert anchor in wait_src, f"_wait_healthy lost the anchor {anchor!r}"
    assert "os.environ" not in wait_src, (
        "environment capture must stay in the helper, not the server method")


# --------------------------------------------------------------------------------------------------
# The ONE declared real child: a stdlib-only loopback HTTP/1.1 server, two real arms.
#
# The parent calls the real public OpencodeServer._wait_healthy exactly twice --
# KERNEL_OPT_STARTUP_HTTP_REUSE absent, then "1" -- against fresh ordinary servers
# whose base_url points at this child. HTTPX and the OS TCP stack are real and
# unpatched here; no opencode process is spawned, no provider/SSE/network/creds.
# --------------------------------------------------------------------------------------------------

_SERVER_CHILD_SCRIPT = r'''"""Test-owned minimal HTTP/1.1 loopback server (stdlib only).

Serves exactly the fixed sequence 503,503,200,503,503,200 on /config with
correct framing (Content-Length) and keep-alive, records every accept/request/
response/close event with ordered timestamps, and exits after the last owned
connection closes. Unsuccessful responses deliberately send Set-Cookie: later
requests carrying no Cookie header is the behaviour under test.
"""
import json
import os
import socket
import sys
import time
import traceback

SEQUENCE = [503, 503, 200, 503, 503, 200]
BODY_503 = b'{"status":"starting"}\n'
BODY_200 = b'{"status":"ok"}\n'
ACCEPT_TIMEOUT_S = 60.0
IO_TIMEOUT_S = 30.0


def now():
    return round(time.time(), 6)


def emit(events, record):
    events.write(json.dumps(record).encode("utf-8") + b"\n")


def serve(conn, conn_no, served, events):
    buf = b""
    while True:
        while b"\r\n\r\n" not in buf:
            chunk = conn.recv(65536)
            if not chunk:
                emit(events, {"event": "close", "conn": conn_no, "how": "eof",
                              "t": now()})
                return served
            buf += chunk
        head, _, rest = buf.partition(b"\r\n\r\n")
        lines = head.split(b"\r\n")
        method, path, version = lines[0].decode("latin-1").split(" ", 2)
        headers = {}
        for line in lines[1:]:
            k, _, v = line.decode("latin-1").partition(":")
            headers[k.strip().lower()] = v.strip()
        body_length = int(headers.get("content-length", "0"))
        while len(rest) < body_length:
            chunk = conn.recv(65536)
            if not chunk:
                raise ConnectionError("eof inside a request body")
            rest += chunk
        body, buf = rest[:body_length], rest[body_length:]
        emit(events, {"event": "request", "conn": conn_no, "method": method,
                      "path": path, "version": version, "headers": headers,
                      "body_len": len(body), "body": body.decode("latin-1"),
                      "t": now()})
        status = SEQUENCE[served]
        served += 1
        payload = BODY_503 if status == 503 else BODY_200
        reason = "Service Unavailable" if status == 503 else "OK"
        out = [f"HTTP/1.1 {status} {reason}",
               f"Content-Length: {len(payload)}",
               "Content-Type: application/json",
               "Connection: keep-alive"]
        if status != 200:
            out.append("Set-Cookie: startup_health=503; Path=/")
        conn.sendall(("\r\n".join(out) + "\r\n\r\n").encode("latin-1") + payload)
        emit(events, {"event": "response", "conn": conn_no, "status": status,
                      "headers": out, "body": payload.decode("latin-1"),
                      "served": served, "t": now()})


def main(argv):
    events_path, ready_path, exit_path = argv[1], argv[2], argv[3]
    events = open(events_path, "ab", buffering=0)
    served = 0
    accepted = 0
    outcome = "sequence_complete"
    try:
        listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listener.bind(("127.0.0.1", 0))
        listener.listen(8)
        listener.settimeout(ACCEPT_TIMEOUT_S)
        port = listener.getsockname()[1]
        with open(ready_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"event": "ready", "pid": os.getpid(), "port": port,
                                 "python": sys.version.split()[0], "argv": list(argv),
                                 "sequence": SEQUENCE, "t": now()}) + "\n")
        while served < len(SEQUENCE):
            conn, peer = listener.accept()
            accepted += 1
            conn.settimeout(IO_TIMEOUT_S)
            emit(events, {"event": "accept", "conn": accepted, "peer": list(peer),
                          "t": now()})
            served = serve(conn, accepted, served, events)
            conn.close()
        return 0
    except BaseException:
        outcome = "error_recorded"
        traceback_text = traceback.format_exc()
        try:
            with open(exit_path, "w", encoding="utf-8") as fh:
                fh.write(json.dumps({"event": "child_error", "pid": os.getpid(),
                                     "accepted": accepted, "served": served,
                                     "traceback": traceback_text, "t": now()}) + "\n")
        except OSError:
            pass
        return 2
    finally:
        events.close()
        try:
            with open(exit_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps({"event": "child_exit", "pid": os.getpid(),
                                     "outcome": outcome, "accepted": accepted,
                                     "served": served, "t": now()}) + "\n")
        except OSError:
            pass


if __name__ == "__main__":
    sys.exit(main(sys.argv))
'''


def _read_jsonl(path: Path):
    out = []
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except ValueError:  # a torn trailing write is preserved as-is, never guessed
            out.append({"event": "unparsable_line", "raw": line})
    return out


def _exc_record(exc: BaseException):
    return {"type": type(exc).__name__, "str": str(exc),
            "traceback": "".join(traceback.format_exception(exc)).strip()}


def test_two_real_wait_healthy_arms_against_one_loopback_server_child(tmp_path, monkeypatch):
    """One real child, two real `_wait_healthy` calls, full evidence, then asserts."""
    from kernel_optimizer.project.runtime_config import framework_import_root

    ev_dir = tmp_path / "loopback-evidence"
    ev_dir.mkdir()
    script_path = ev_dir / "server_child.py"
    script_path.write_text(_SERVER_CHILD_SCRIPT, encoding="utf-8")
    script_hash = hashlib.sha256(script_path.read_bytes()).hexdigest()
    events_path = ev_dir / "server_events.jsonl"
    ready_path = ev_dir / "ready.json"
    exit_path = ev_dir / "child_exit.json"
    log_path = ev_dir / "child_stdout_stderr.log"

    report = {
        "declaration": {"new_real_children": 1,
                        "kind": "stdlib-only HTTP/1.1 loopback server child",
                        "in_process_doubles_only_elsewhere": True},
        "phases": [],
        "environment_variable": VAR,
        "child": {"argv": None, "script": str(script_path), "script_sha256": script_hash,
                  "pid": None, "ready": None, "log_path": str(log_path)},
        "framework": {
            "import_root": str(framework_import_root()),
            "runtime_source": str(Path(runtime.__file__).resolve()),
            "startup_http_source": str(Path(startup_http.__file__).resolve()),
            "python": platform.python_version(),
            "python_executable": sys.executable,
            "httpx_version": httpx.__version__,
        },
        "arms": [],
        "final": None,
    }

    def write_report():
        (ev_dir / "parent_report.json").write_text(
            json.dumps(report, indent=1, sort_keys=True, default=str), encoding="utf-8")

    def phase(name, **fields):
        report["phases"].append({"phase": name, "t": time.time(), "fields": fields})
        write_report()

    def server_events_so_far():
        return _read_jsonl(events_path)

    primary: BaseException | None = None
    proc: subprocess.Popen | None = None
    log_handle = None
    cleanup_error: BaseException | None = None
    try:
        monkeypatch.delenv(VAR, raising=False)  # arm 1: the option is ABSENT
        log_handle = log_path.open("wb")
        argv = [sys.executable, str(script_path), str(events_path), str(ready_path),
                str(exit_path)]
        t0 = time.monotonic()
        proc = subprocess.Popen(argv, stdout=log_handle, stderr=subprocess.STDOUT,
                                cwd=str(ev_dir))
        report["child"]["argv"] = argv
        report["child"]["pid"] = proc.pid  # recorded immediately, inside the ownership try
        phase("spawn", pid=proc.pid, argv=argv, script_sha256=script_hash)

        ready = None
        while time.monotonic() - t0 < 15.0:
            if ready_path.exists():
                candidates = [r for r in _read_jsonl(ready_path) if r.get("event") == "ready"]
                if candidates:
                    ready = candidates[-1]
                    break
            if proc.poll() is not None:
                break
            time.sleep(0.02)
        if ready is None:
            raise AssertionError(
                f"loopback child never became ready (poll rc={proc.poll()!r})")
        port = ready["port"]
        report["child"]["ready"] = ready
        phase("ready", ready=ready, waited_s=time.monotonic() - t0)
        base_url = f"http://127.0.0.1:{port}"
        assert ready["pid"] == proc.pid, "ready record and Popen disagree on the child pid"

        # ---- arm 1: option ABSENT (original top-level path), real HTTPX + real TCP ----
        arm1 = runtime.OpencodeServer(
            OpencodeConfig(server_url=base_url, startup_timeout_s=30.0),
            log_path=ev_dir / "opencode-arm1.log")
        assert arm1.proc is None, "no opencode process may be spawned by this test"
        try:
            outcome1 = {"mode": "absent", "api": {"return": arm1._wait_healthy()}}
        except BaseException as exc:
            outcome1 = {"mode": "absent", "api": {"error": _exc_record(exc)}}
        report["arms"].append(outcome1)
        phase("arm1_absent_complete", outcome=outcome1, server_events=server_events_so_far())

        # ---- arm 2: option "1" (one owned client), same child, same real HTTPX ----
        monkeypatch.setenv(VAR, "1")
        arm2 = runtime.OpencodeServer(
            OpencodeConfig(server_url=base_url, startup_timeout_s=30.0),
            log_path=ev_dir / "opencode-arm2.log")
        assert arm2.proc is None
        try:
            outcome2 = {"mode": "1", "api": {"return": arm2._wait_healthy()}}
        except BaseException as exc:
            outcome2 = {"mode": "1", "api": {"error": _exc_record(exc)}}
        report["arms"].append(outcome2)
        phase("arm2_enabled_complete", outcome=outcome2, server_events=server_events_so_far())

        # ---- the child exits on its own after the last owned connection closed ----
        try:
            child_rc = proc.wait(timeout=15.0)
            exited_how = "normal_wait"
        except subprocess.TimeoutExpired:
            child_rc = proc.poll()
            exited_how = "timeout_backstop"
        log_text = log_path.read_text(encoding="utf-8", errors="replace")
        report["final"] = {
            "child_rc": child_rc, "exited_how": exited_how,
            "child_exit_records": _read_jsonl(exit_path),
            "child_stdout_stderr": log_text,
            "server_events": server_events_so_far(),
            "elapsed_s": time.monotonic() - t0,
        }
        phase("final_evidence_persisted", child_rc=child_rc,
              events_count=len(report["final"]["server_events"]))

        # ---- assertions: only after all essential evidence was persisted ----
        events = report["final"]["server_events"]
        requests = [e for e in events if e["event"] == "request"]
        responses = [e for e in events if e["event"] == "response"]
        accepts = [e for e in events if e["event"] == "accept"]
        closes = [e for e in events if e["event"] == "close"]
        timestamps = [e["t"] for e in events]

        assert outcome1["api"] == {"return": None} and outcome2["api"] == {"return": None}, (
            f"a health wait failed or changed its return value: {report['arms']}")
        assert len(requests) == 6, f"expected exactly six GETs, saw {len(requests)}"
        assert [r["method"] for r in requests] == ["GET"] * 6
        assert all(r["path"] == "/config" for r in requests), "unexpected endpoint polled"
        assert [r["status"] for r in responses] == [503, 503, 200, 503, 503, 200], (
            "the fixed response sequence was not observed")
        for r in requests:
            assert "cookie" not in {k.lower() for k in r["headers"]}, (
                f"a health GET carried cookies: {r}")
            assert r["headers"].get("host") == f"127.0.0.1:{port}", (
                f"unexpected host header: {r['headers'].get('host')}")
        assert sum("Set-Cookie:" in h for resp in responses for h in resp["headers"]) == 4, (
            "the unsuccessful responses were expected to send Set-Cookie")
        assert all("Set-Cookie:" not in h
                   for resp in responses if resp["status"] == 200 for h in resp["headers"])
        assert timestamps == sorted(timestamps), "server event timestamps are not ordered"

        # Connection identities: 3 legacy connections for arm 1, 1 reused for arm 2.
        arm1_conns = [r["conn"] for r in requests[:3]]
        arm2_conns = [r["conn"] for r in requests[3:]]
        assert sorted(set(arm1_conns)) == arm1_conns and len(set(arm1_conns)) == 3, (
            f"arm 1 (absent) did not use three separate connections: {arm1_conns}")
        assert arm2_conns == [arm2_conns[0]] * 3, (
            f"arm 2 (enabled) did not reuse ONE connection for its three GETs: {arm2_conns}")
        assert [a["conn"] for a in accepts] == [1, 2, 3, 4], (
            f"unexpected accepted-connection identities: {accepts}")
        assert [c["conn"] for c in closes] == [1, 2, 3, 4] and all(
            c["how"] == "eof" for c in closes), f"unexpected close observations: {closes}"
        # The original 0.5s poll cadence, corroborated server-side (not ordering proof).
        for earlier, later in zip(requests[:2] + requests[3:5],
                                  requests[1:3] + requests[4:6]):
            assert later["t"] - earlier["t"] >= 0.45, (
                f"the 0.5s sleep cadence was not kept: {earlier['t']} -> {later['t']}")

        assert child_rc == 0 and exited_how == "normal_wait", (
            f"the child did not exit cleanly on its own: rc={child_rc!r}, {exited_how}")
        assert [r.get("event") for r in report["final"]["child_exit_records"]] == \
            ["child_exit"], report["final"]["child_exit_records"]
        assert "Traceback" not in log_text, f"the child logged an error: {log_text}"
        phase("assertions_passed", events=len(events))
    except BaseException as exc:
        primary = exc
        raise
    finally:
        # Parent finally evidence: reap ONLY the one declared child, bounded, honestly.
        try:
            cleanup = {"phase": "parent_finally", "t": time.time()}
            if proc is not None:
                rc = proc.poll()
                if rc is not None:
                    cleanup["child"] = {"mode": "already_exited", "rc": rc,
                                        "reaped_via": "poll"}
                else:
                    cleanup["child"] = {"mode": "emergency_backstop_terminate"}
                    proc.terminate()
                    try:
                        cleanup["child"]["rc_after_terminate"] = proc.wait(timeout=5.0)
                        cleanup["child"]["reaped"] = True
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        try:
                            cleanup["child"]["rc_after_kill"] = proc.wait(timeout=5.0)
                            cleanup["child"]["reaped"] = True
                        except subprocess.TimeoutExpired:
                            cleanup["child"]["reaped"] = False
            else:
                cleanup["child"] = {"mode": "spawn_never_happened"}
            if log_handle is not None:
                if not log_handle.closed:
                    log_handle.close()
                cleanup["child_log_text"] = log_path.read_text(
                    encoding="utf-8", errors="replace")
            cleanup["server_events_at_cleanup"] = server_events_so_far()
            if primary is not None:
                cleanup["primary_failure"] = _exc_record(primary)
            report["phases"].append(cleanup)
            write_report()
        except BaseException as ce:
            cleanup_error = ce
            try:
                (ev_dir / "parent_cleanup_error.txt").write_text(
                    "".join(traceback.format_exception(ce)), encoding="utf-8")
            except OSError:
                pass
    if primary is not None:
        raise primary
    if cleanup_error is not None:
        raise cleanup_error
