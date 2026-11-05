"""Runtime.__enter__ failed-entry ownership: unwind THIS entry's acquisitions only.

Contract under test (src/kernel_optimizer/runtime_enter_contract.md): a `with` statement
whose `__enter__` raises never calls `__exit__` (official Python 3.12 semantics), so the
entry itself must unwind exactly what THIS invocation acquired, in reverse setup order,
attempting every eligible cleanup once, and then either re-raise the original setup
exception object unchanged (cleanups succeeded) or a standard BaseExceptionGroup with the
setup exception first and the cleanup failures in attempted order.

All matrix tests are in-process with explicit narrow factory/resource doubles (the real
`Runtime`, real `AppConfig`, doubled server/client/responder). Exactly ONE test uses a
real CPU child, as the owned server-resource stand-in; it is not an opencode server, a
provider, a network endpoint or a model, and no other test spawns anything.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import pytest

import kernel_optimizer
from kernel_optimizer import wiring
from kernel_optimizer.config import AppConfig
from kernel_optimizer.project.runtime_config import framework_import_root


class _SetupFailure(Exception):
    """Identifiable setup failure raised by a factory double."""


class _CleanupFailure(Exception):
    """Identifiable failure raised by a resource double's cleanup method."""


class _DeliberateClientSetupFailure(Exception):
    """The one identifiable setup error of the real-child scenario."""


class _ServerDouble:
    def __init__(self, calls, *, start_error=None, stop_error=None):
        self.calls = calls
        self.start_error = start_error
        self.stop_error = stop_error
        self.start_calls = 0
        self.stop_calls = 0
        self.base_url = "http://double-server.test/opencode"

    def start(self):
        self.start_calls += 1
        self.calls.append("server.start")
        if self.start_error is not None:
            self.calls.append("server.start.failed")
            raise self.start_error
        return self.base_url

    def stop(self):
        self.stop_calls += 1
        self.calls.append("server.stop")
        if self.stop_error is not None:
            self.calls.append("server.stop.failed")
            raise self.stop_error


class _ClientDouble:
    def __init__(self, calls, base_url, kwargs, *, close_error=None, falsy=False):
        self.calls = calls
        self.base_url = base_url
        self.kwargs = dict(kwargs)
        self.close_error = close_error
        self.close_calls = 0
        self._falsy = falsy

    def __bool__(self):
        return not self._falsy

    def close(self):
        self.close_calls += 1
        self.calls.append("client.close")
        if self.close_error is not None:
            self.calls.append("client.close.failed")
            raise self.close_error


def _client_factory(calls, made, *, error=None, close_error=None, falsy=False):
    def factory(base_url, **kwargs):
        calls.append("client.new")
        if error is not None:
            calls.append("client.new.failed")
            raise error
        client = _ClientDouble(calls, base_url, kwargs, close_error=close_error, falsy=falsy)
        made.append(client)
        return client

    return factory


class _ResponderDouble:
    def __init__(self, calls, base_url, *, start_error=None, stop_error=None, falsy=False):
        self.calls = calls
        self.base_url = base_url
        self.start_error = start_error
        self.stop_error = stop_error
        self.start_calls = 0
        self.stop_calls = 0
        self._falsy = falsy

    def __bool__(self):
        return not self._falsy

    def start(self):
        self.start_calls += 1
        self.calls.append("responder.start")
        if self.start_error is not None:
            self.calls.append("responder.start.failed")
            raise self.start_error

    def stop(self):
        self.stop_calls += 1
        self.calls.append("responder.stop")
        if self.stop_error is not None:
            self.calls.append("responder.stop.failed")
            raise self.stop_error


def _responder_factory(calls, made, *, error=None, start_error=None, stop_error=None,
                       falsy=False):
    def factory(base_url):
        calls.append("responder.new")
        if error is not None:
            calls.append("responder.new.failed")
            raise error
        responder = _ResponderDouble(calls, base_url, start_error=start_error,
                                     stop_error=stop_error, falsy=falsy)
        made.append(responder)
        return responder

    return factory


def _install(tmp_path, monkeypatch, *, responder=False, observe=False,
             server_start_error=None, server_stop_error=None,
             client_error=None, client_close_error=None, client_falsy=False,
             responder_error=None, responder_start_error=None, responder_stop_error=None,
             responder_falsy=False):
    """One real Runtime per scenario; server/client/responder replaced by narrow doubles."""
    calls: list[str] = []
    clients: list[_ClientDouble] = []
    responders: list[_ResponderDouble] = []
    cfg = AppConfig()
    if responder:
        cfg.opencode.permission_mode = "sse_auto_approve"
    if observe:
        cfg.usage.mode = "observe_only"
        cfg.usage.path = Path(tmp_path) / "usage.sqlite"
    rt = wiring.Runtime(cfg)
    server = _ServerDouble(calls, start_error=server_start_error, stop_error=server_stop_error)
    rt.server = server
    monkeypatch.setattr(wiring, "OpencodeClient", _client_factory(
        calls, clients, error=client_error, close_error=client_close_error,
        falsy=client_falsy))
    monkeypatch.setattr(wiring, "PermissionAutoResponder", _responder_factory(
        calls, responders, error=responder_error, start_error=responder_start_error,
        stop_error=responder_stop_error, falsy=responder_falsy))
    return rt, calls, clients, responders, server


# ---------------------------------------------------------------------------------------------
# Successful entry and the unchanged normal __exit__
# ---------------------------------------------------------------------------------------------


def test_entry_without_responder_keeps_setup_sequence_and_parameters(tmp_path, monkeypatch):
    """No-responder mode: exact original sequence, exact constructor parameters."""
    rt, calls, clients, responders, server = _install(tmp_path, monkeypatch)
    rt.cfg.opencode.request_timeout_s = 987.0
    rt.cfg.opencode.memory_abort_frac = 0.42
    rt.cfg.opencode.resource_poll_s = 3.25
    rt.cfg.opencode.idle_abort_frac = 0.0
    with rt as entered:
        assert entered is rt
        assert calls == ["server.start", "client.new"]
        assert responders == []
    assert calls == ["server.start", "client.new", "client.close", "server.stop"]
    assert clients[0].kwargs == {
        "timeout_s": 987.0,
        "memory_abort_frac": 0.42,
        "resource_poll_s": 3.25,
        "idle_abort_frac": 0.0,
        "usage_ledger": None,
    }
    assert clients[0].base_url == server.base_url
    assert clients[0].close_calls == 1 and server.stop_calls == 1


def test_entry_with_responder_constructs_and_starts_it(tmp_path, monkeypatch):
    """sse_auto_approve mode: responder built with the same base URL, then started."""
    rt, calls, clients, responders, server = _install(tmp_path, monkeypatch, responder=True)
    with rt:
        pass
    assert calls == ["server.start", "client.new", "responder.new", "responder.start",
                     "responder.stop", "client.close", "server.stop"]
    assert responders[0].base_url == server.base_url
    assert responders[0].start_calls == 1 and responders[0].stop_calls == 1


def test_body_failure_reaches_the_unchanged_normal_exit(tmp_path, monkeypatch):
    """A failure AFTER a successful entry still gets the ordinary __exit__ and its summary."""
    rt, calls, clients, responders, server = _install(
        tmp_path, monkeypatch, responder=True, observe=True)
    body_error = RuntimeError("body failed after a successful entry")
    with pytest.raises(RuntimeError) as ei:
        with rt:
            raise body_error
    assert ei.value is body_error
    assert calls == ["server.start", "client.new", "responder.new", "responder.start",
                     "responder.stop", "client.close", "server.stop"]
    assert rt.usage_ledger.path.with_suffix(".json").exists(), (
        "the normal __exit__ must keep writing the usage summary")


# ---------------------------------------------------------------------------------------------
# Setup failures: what is owned, what is unwound, in which order
# ---------------------------------------------------------------------------------------------


def test_server_start_failure_propagates_without_any_stop(tmp_path, monkeypatch):
    """server.start never returned: pre-boundary, so nothing is stopped on its behalf."""
    boom = _SetupFailure("server.start failed before the ownership boundary")
    rt, calls, clients, responders, server = _install(
        tmp_path, monkeypatch, server_start_error=boom)
    with pytest.raises(_SetupFailure) as ei:
        with rt:
            raise AssertionError("the body must not run")
    assert ei.value is boom
    assert calls == ["server.start", "server.start.failed"]
    assert server.stop_calls == 0
    assert clients == [] and responders == []
    assert rt.client is None and rt.responder is None


def test_client_constructor_failure_unwinds_server_only(tmp_path, monkeypatch):
    """The client constructor returned no object: server-only cleanup, original error."""
    boom = _SetupFailure("client constructor failed")
    rt, calls, clients, responders, server = _install(
        tmp_path, monkeypatch, client_error=boom)
    with pytest.raises(_SetupFailure) as ei:
        with rt:
            raise AssertionError("the body must not run")
    assert ei.value is boom
    assert calls == ["server.start", "client.new", "client.new.failed", "server.stop"]
    assert server.stop_calls == 1
    assert clients == [] and responders == []


def test_responder_constructor_failure_unwinds_client_and_server(tmp_path, monkeypatch):
    """Responder constructor returned no object: client+server cleanup, no responder stop."""
    boom = _SetupFailure("responder constructor failed")
    rt, calls, clients, responders, server = _install(
        tmp_path, monkeypatch, responder=True, responder_error=boom)
    with pytest.raises(_SetupFailure) as ei:
        with rt:
            raise AssertionError("the body must not run")
    assert ei.value is boom
    assert calls == ["server.start", "client.new", "responder.new", "responder.new.failed",
                     "client.close", "server.stop"]
    assert clients[0].close_calls == 1
    assert server.stop_calls == 1
    assert responders == []


def test_responder_start_failure_unwinds_all_three_in_reverse_order(tmp_path, monkeypatch):
    """The responder object WAS returned, so it is stopped even though its start() raised."""
    boom = _SetupFailure("responder start failed")
    rt, calls, clients, responders, server = _install(
        tmp_path, monkeypatch, responder=True, responder_start_error=boom)
    with pytest.raises(_SetupFailure) as ei:
        with rt:
            raise AssertionError("the body must not run")
    assert ei.value is boom
    assert calls == ["server.start", "client.new", "responder.new", "responder.start",
                     "responder.start.failed", "responder.stop", "client.close", "server.stop"]
    assert responders[0].stop_calls == 1
    assert clients[0].close_calls == 1
    assert server.stop_calls == 1


def test_falsy_returned_objects_are_still_owned_and_cleaned(tmp_path, monkeypatch):
    """Ownership is identity, not truthiness: falsy doubles are still unwound."""
    boom = _SetupFailure("responder start failed with falsy resources in play")
    rt, calls, clients, responders, server = _install(
        tmp_path, monkeypatch, responder=True, client_falsy=True, responder_falsy=True,
        responder_start_error=boom)
    with pytest.raises(_SetupFailure) as ei:
        with rt:
            raise AssertionError("the body must not run")
    assert ei.value is boom
    assert bool(clients[0]) is False and bool(responders[0]) is False
    assert calls == ["server.start", "client.new", "responder.new", "responder.start",
                     "responder.start.failed", "responder.stop", "client.close", "server.stop"]
    assert responders[0].stop_calls == 1
    assert clients[0].close_calls == 1
    assert server.stop_calls == 1


# ---------------------------------------------------------------------------------------------
# Simultaneous setup + cleanup failures: the explicit aggregate
# ---------------------------------------------------------------------------------------------


def test_one_cleanup_failure_aggregates_behind_the_setup_error(tmp_path, monkeypatch):
    """Setup first, then the cleanup failure; all-Exception membership downcasts."""
    boom = _SetupFailure("client constructor failed")
    cleanup = _CleanupFailure("server.stop failed during the unwind")
    rt, calls, clients, responders, server = _install(
        tmp_path, monkeypatch, client_error=boom, server_stop_error=cleanup)
    with pytest.raises(BaseExceptionGroup) as ei:
        with rt:
            raise AssertionError("the body must not run")
    group = ei.value
    assert isinstance(group, BaseExceptionGroup)
    assert type(group) is ExceptionGroup, "all-Exception membership must downcast to ExceptionGroup"
    assert group.args[0] == wiring._FAILED_ENTRY_GROUP_MESSAGE
    assert "Runtime.__enter__" in group.args[0]
    assert len(group.exceptions) == 2
    assert group.exceptions[0] is boom
    assert group.exceptions[1] is cleanup
    assert server.stop_calls == 1, "a cleanup that raised must not be retried"


def test_all_three_cleanup_failures_keep_the_setup_error_first(tmp_path, monkeypatch):
    """Every cleanup is attempted once despite earlier failures; order is attempt order."""
    boom = _SetupFailure("responder start failed")
    r_err = _CleanupFailure("responder.stop failed")
    c_err = _CleanupFailure("client.close failed")
    s_err = _CleanupFailure("server.stop failed")
    rt, calls, clients, responders, server = _install(
        tmp_path, monkeypatch, responder=True, responder_start_error=boom,
        responder_stop_error=r_err, client_close_error=c_err, server_stop_error=s_err)
    with pytest.raises(BaseExceptionGroup) as ei:
        with rt:
            raise AssertionError("the body must not run")
    group = ei.value
    assert len(group.exceptions) == 4
    assert [group.exceptions[i] is obj for i, obj in enumerate((boom, r_err, c_err, s_err))] == [
        True, True, True, True]
    assert calls == ["server.start", "client.new", "responder.new", "responder.start",
                     "responder.start.failed",
                     "responder.stop", "responder.stop.failed",
                     "client.close", "client.close.failed",
                     "server.stop", "server.stop.failed"]
    assert responders[0].stop_calls == 1
    assert clients[0].close_calls == 1
    assert server.stop_calls == 1


@pytest.mark.parametrize("failing_layer,failure_call", [
    ("responder.stop", "responder.stop.failed"),
    ("client.close", "client.close.failed"),
    ("server.stop", "server.stop.failed"),
])
def test_a_cleanup_failure_at_each_layer_joins_the_group(
        tmp_path, monkeypatch, failing_layer, failure_call):
    """Each cleanup layer alone can be the failing one; the others still run once."""
    boom = _SetupFailure("responder start failed")
    layer_error = _CleanupFailure(f"{failing_layer} failed during the unwind")
    rt, calls, clients, responders, server = _install(
        tmp_path, monkeypatch, responder=True, responder_start_error=boom,
        responder_stop_error=layer_error if failing_layer == "responder.stop" else None,
        client_close_error=layer_error if failing_layer == "client.close" else None,
        server_stop_error=layer_error if failing_layer == "server.stop" else None)
    with pytest.raises(BaseExceptionGroup) as ei:
        with rt:
            raise AssertionError("the body must not run")
    group = ei.value
    assert len(group.exceptions) == 2
    assert group.exceptions[0] is boom and group.exceptions[1] is layer_error
    assert calls.count(failure_call) == 1
    assert responders[0].stop_calls == 1
    assert clients[0].close_calls == 1
    assert server.stop_calls == 1


# ---------------------------------------------------------------------------------------------
# BaseException on both sides, and pre-existing groups
# ---------------------------------------------------------------------------------------------


def test_setup_base_exception_is_re_raised_as_the_same_object_with_cause_and_context(
        tmp_path, monkeypatch):
    """KeyboardInterrupt during setup: same object, same __cause__ and __context__."""
    rt, calls, clients, responders, server = _install(tmp_path, monkeypatch)
    cause = ValueError("the underlying reason")
    interrupt = KeyboardInterrupt("interrupted while constructing the client")
    interrupt.__cause__ = cause
    contexts: list[BaseException] = []

    def factory(base_url, **kwargs):
        calls.append("client.new")
        try:
            raise ValueError("context during client construction")
        except ValueError as inner:
            contexts.append(inner)
            calls.append("client.new.failed")
            raise interrupt

    monkeypatch.setattr(wiring, "OpencodeClient", factory)
    with pytest.raises(KeyboardInterrupt) as ei:
        with rt:
            raise AssertionError("the body must not run")
    assert ei.value is interrupt
    assert type(ei.value) is KeyboardInterrupt
    assert ei.value.__cause__ is cause
    assert ei.value.__context__ is contexts[0]
    assert calls[-1] == "server.stop" and server.stop_calls == 1


def test_cleanup_base_exception_joins_the_group_without_downcast(tmp_path, monkeypatch):
    """A SystemExit out of cleanup keeps the group a plain BaseExceptionGroup."""
    boom = _SetupFailure("client constructor failed")
    exit_error = SystemExit(7)
    rt, calls, clients, responders, server = _install(
        tmp_path, monkeypatch, client_error=boom, server_stop_error=exit_error)
    with pytest.raises(BaseExceptionGroup) as ei:
        with rt:
            raise AssertionError("the body must not run")
    group = ei.value
    assert type(group) is BaseExceptionGroup
    assert not isinstance(group, ExceptionGroup)
    assert group.exceptions[0] is boom
    assert group.exceptions[1] is exit_error and exit_error.code == 7
    assert server.stop_calls == 1


def test_a_pre_existing_setup_group_is_not_flattened(tmp_path, monkeypatch):
    """A setup error that is already a group stays one intact member, first."""
    inner_a, inner_b = ValueError("inner-a"), ValueError("inner-b")
    pre = ExceptionGroup("pre-existing setup group", [inner_a, inner_b])

    rt, calls, clients, responders, server = _install(tmp_path, monkeypatch, client_error=pre)
    with pytest.raises(ExceptionGroup) as ei:
        with rt:
            raise AssertionError("the body must not run")
    assert ei.value is pre
    assert list(ei.value.exceptions) == [inner_a, inner_b]
    assert server.stop_calls == 1

    cleanup = _CleanupFailure("server.stop failed during the unwind")
    rt2, calls2, _, _, server2 = _install(tmp_path, monkeypatch, client_error=pre,
                                          server_stop_error=cleanup)
    with pytest.raises(BaseExceptionGroup) as ei2:
        with rt2:
            raise AssertionError("the body must not run")
    group = ei2.value
    assert len(group.exceptions) == 2
    assert group.exceptions[0] is pre
    assert list(group.exceptions[0].exceptions) == [inner_a, inner_b]
    assert group.exceptions[1] is cleanup


# ---------------------------------------------------------------------------------------------
# Stale fields, single attempts, no summary on failed entry
# ---------------------------------------------------------------------------------------------


def test_failed_reentry_never_cleans_the_previous_invocations_objects(tmp_path, monkeypatch):
    """A failed second entry unwinds only the second entry's acquisitions."""
    rt, calls, clients, responders, server = _install(tmp_path, monkeypatch, responder=True)
    with rt:
        pass
    first_client, first_responder = clients[0], responders[0]
    assert first_client.close_calls == 1 and first_responder.stop_calls == 1
    assert server.stop_calls == 1

    boom = _SetupFailure("second entry client constructor failed")
    monkeypatch.setattr(wiring, "OpencodeClient", _client_factory(calls, [], error=boom))
    with pytest.raises(_SetupFailure) as ei:
        with rt:
            raise AssertionError("the body must not run")
    assert ei.value is boom
    assert first_client.close_calls == 1, "a stale client field was re-closed by a failed re-entry"
    assert first_responder.stop_calls == 1, "a stale responder was stopped by a failed re-entry"
    assert server.stop_calls == 2, "entry 2 restarted the server, so entry 2 must stop it"
    assert len(responders) == 1, "the responder constructor must not run again in entry 2"
    assert calls == ["server.start", "client.new", "responder.new", "responder.start",
                     "responder.stop", "client.close", "server.stop",
                     "server.start", "client.new", "client.new.failed", "server.stop"]
    assert rt.client is first_client and rt.responder is first_responder


def test_failed_entry_attempts_each_cleanup_once_and_writes_no_summary(
        tmp_path, monkeypatch):
    """Each eligible cleanup exactly once; no usage summary export on failed entry."""
    boom = _SetupFailure("responder start failed")
    rt, calls, clients, responders, server = _install(
        tmp_path, monkeypatch, responder=True, observe=True, responder_start_error=boom)
    with pytest.raises(_SetupFailure) as ei:
        with rt:
            raise AssertionError("the body must not run")
    assert ei.value is boom
    assert responders[0].stop_calls == 1
    assert clients[0].close_calls == 1
    assert server.stop_calls == 1
    assert not rt.usage_ledger.path.with_suffix(".json").exists(), (
        "a failed entry must not export a usage summary")


# ---------------------------------------------------------------------------------------------
# The ONE real CPU child: an owned server-resource stand-in
# ---------------------------------------------------------------------------------------------


_CHILD_SCRIPT = '''\
"""Test-owned stand-in for an acquired server resource: record facts, then stay alive.

Deliberately stdlib-only: no network, no model, no Torch/GPU, no profiler, no framework
import. Exits alone after the deadline so no bug can leak it forever.
"""
import json
import os
import platform
import sys
import time
from pathlib import Path

_DEADLINE_S = 120.0


def main() -> None:
    here = Path(__file__).resolve().parent
    record = {
        "pid": os.getpid(),
        "argv": list(sys.argv),
        "python": sys.executable,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "ready": True,
    }
    (here / "child-facts.json").write_text(json.dumps(record), encoding="utf-8")
    deadline = time.monotonic() + _DEADLINE_S
    while time.monotonic() < deadline:
        time.sleep(0.05)


main()
'''


class _OwnedChildServerDouble:
    """Narrow server double whose single acquisition is one real, tiny Python child.

    It stands in for the server RESOURCE only. start() launches the child, captures the
    real Popen immediately inside an ownership try, waits a bounded time for the child's
    readiness record, then returns a dummy base URL that nothing ever contacts. stop()
    terminates and reaps only this double's own captured child, with bounded waits.
    emergency_reap() is TEST-OWNED secondary cleanup, recorded separately so it can never
    be mistaken for the framework-triggered unwind.
    """

    def __init__(self, root, calls, evidence):
        self._root = Path(root)
        self._calls = calls
        self._child = evidence["child"]
        self.proc = None
        self.popen_calls = 0
        self.stop_calls = 0
        self.cleanup_errors: list[BaseException] = []
        self._log = None

    def _note(self, event, **facts):
        entry = {"event": event, "t": time.time()}
        entry.update(facts)
        self._child["ipc_sequence"].append(entry)

    def start(self) -> str:
        self._calls.append("server.start")
        script_path = self._root / "owned-child-server-standin.py"
        script_path.write_text(_CHILD_SCRIPT, encoding="utf-8")
        self._child["script_path"] = str(script_path)
        self._child["script_sha256"] = hashlib.sha256(
            _CHILD_SCRIPT.encode("utf-8")).hexdigest()
        argv = [sys.executable, str(script_path)]
        self._child["argv"] = list(argv)
        log_path = self._root / "child-stdout-stderr.log"
        self._child["stdout_stderr_file"] = str(log_path)
        self.popen_calls += 1
        self._note("launch_entered", argv=list(argv))
        try:
            self._log = log_path.open("wb")
            self.proc = subprocess.Popen(
                argv, cwd=str(self._root), stdout=self._log, stderr=subprocess.STDOUT)
        except BaseException as exc:
            self._note("launch_failed", error=repr(exc))
            self.cleanup_errors.append(exc)
            raise
        self._child["launch_pid"] = self.proc.pid
        self._note("launched", pid=self.proc.pid)

        readiness = None
        readiness_path = self._root / "child-facts.json"
        deadline = time.monotonic() + 10.0
        while readiness is None and time.monotonic() < deadline:
            if self.proc.poll() is not None:
                self._note("child_exited_before_ready", returncode=self.proc.returncode)
                break
            if readiness_path.exists():
                try:
                    readiness = json.loads(readiness_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    readiness = None
            if readiness is None:
                time.sleep(0.05)
        if readiness is None:
            self._child["missing_facts"].append("readiness_record")
            failure = RuntimeError("stand-in child never reported readiness")
            self.cleanup_errors.append(failure)
            raise failure
        self._child["readiness_record"] = readiness
        self._child["readiness_pid"] = readiness.get("pid")
        self._child["readiness_at"] = time.monotonic()
        self._note("readiness_seen", pid=readiness.get("pid"))
        return "http://127.0.0.1:1"

    def _reap(self, *, emergency: bool) -> None:
        proc = self.proc
        if proc is None:
            self._note("reap_no_child", emergency=emergency)
            return
        label = "emergency_cleanup" if emergency else "stop"
        if proc.poll() is None:
            self._note(label + "_terminate", pid=proc.pid)
            try:
                proc.terminate()
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                self._note(label + "_escalate_kill", pid=proc.pid)
                proc.kill()
                proc.wait(timeout=5.0)
        self._child["returncode"] = proc.returncode
        self._child["reaped"] = proc.poll() is not None
        self._note(label + "_reaped", returncode=proc.returncode)

    def stop(self) -> None:
        self._calls.append("server.stop")
        self.stop_calls += 1
        self._note("stop_called")
        self._reap(emergency=False)
        self._close_log()

    def emergency_reap(self) -> None:
        """Test-owned backstop for the child only; runs after evidence, before assertions."""
        if self.proc is not None and self.proc.poll() is None:
            self._child["emergency_cleanup_ran"] = True
        self._reap(emergency=True)
        self._close_log()

    def _close_log(self) -> None:
        if self._log is not None:
            try:
                self._log.close()
            except OSError as exc:
                self._child["missing_facts"].append("stdout_stderr_close")
                self._note("log_close_failed", error=repr(exc))
            self._log = None

    def capture_log_text(self) -> None:
        try:
            self._child["stdout_stderr_text"] = self._root.joinpath(
                "child-stdout-stderr.log").read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            self._child["missing_facts"].append("stdout_stderr_text")
            self._note("log_read_failed", error=repr(exc))


def test_failed_entry_unwinds_exactly_one_real_owned_child(tmp_path, monkeypatch):
    """Actual Runtime entry must unwind a really-acquired process via the server double.

    The narrow server double launches ONE tiny stdlib-only Python child, captures its
    Popen inside an ownership try, waits bounded for its readiness record and returns a
    dummy base URL. The client constructor double then raises one identifiable setup
    error AFTER that readiness. The revised Runtime.__enter__ must stop the double
    exactly once (reaping the child), never run the `with` body, never reach __exit__
    (which would stop the server a second time) and re-raise the original setup error.
    Full partial evidence is persisted in a finally BEFORE any semantic assertion; the
    emergency reaper is test-owned and recorded separately, and on a successful unwind
    it must find nothing to do.
    """
    wiring_path = Path(wiring.__file__).resolve()
    evidence = {
        "scenario": "Runtime failed-entry unwind of one real owned CPU child "
                    "(server-resource stand-in)",
        "parent": {"pid": os.getpid(), "python": sys.executable, "version": sys.version,
                   "platform": platform.platform(), "cwd": os.getcwd()},
        "framework": {
            "wiring_path": str(wiring_path),
            "wiring_sha256": hashlib.sha256(wiring_path.read_bytes()).hexdigest(),
            "kernel_optimizer_file": str(Path(kernel_optimizer.__file__).resolve()),
            "framework_import_root": str(framework_import_root()),
        },
        "child": {"ipc_sequence": [], "missing_facts": [], "emergency_cleanup_ran": False},
        "runtime_calls": [],
        "setup_error": None,
        "cleanup_failures": [],
        "report_errors": [],
    }
    calls: list[str] = []
    server = _OwnedChildServerDouble(tmp_path, calls, evidence)
    setup_error = _DeliberateClientSetupFailure(
        "client construction deliberately failed after stand-in readiness")

    def client_that_fails_after_readiness(base_url, **kwargs):
        calls.append("client.new")
        evidence["child"]["client_ctor_at"] = time.monotonic()
        calls.append("client.new.failed")
        raise setup_error

    def responder_must_not_be_constructed(base_url):
        raise AssertionError("responder constructed in the child scenario")

    monkeypatch.setattr(wiring, "OpencodeClient", client_that_fails_after_readiness)
    monkeypatch.setattr(wiring, "PermissionAutoResponder", responder_must_not_be_constructed)

    rt = wiring.Runtime(AppConfig())
    rt.server = server
    body_ran = False
    scenario_error = None
    try:
        try:
            with rt:
                body_ran = True
        except BaseException as exc:
            scenario_error = exc
    finally:
        try:
            server.emergency_reap()
        except BaseException as exc:
            evidence["report_errors"].append(f"emergency cleanup: {exc!r}")
        try:
            server.capture_log_text()
        except BaseException as exc:
            evidence["report_errors"].append(f"log capture: {exc!r}")
        evidence["setup_error"] = {
            "type": type(scenario_error).__name__ if scenario_error is not None else None,
            "text": str(scenario_error) if scenario_error is not None else None,
            "is_original_object": scenario_error is setup_error,
        }
        evidence["cleanup_failures"] = [repr(e) for e in server.cleanup_errors]
        evidence["runtime_calls"] = list(calls)
        try:
            Path(tmp_path).joinpath("evidence.json").write_text(
                json.dumps(evidence, indent=2, sort_keys=True), encoding="utf-8")
        except BaseException as exc:
            evidence["report_errors"].append(f"evidence write: {exc!r}")
            try:
                Path(tmp_path).joinpath("evidence-write-failure.txt").write_text(
                    repr(exc), encoding="utf-8")
            except BaseException as exc2:
                evidence["report_errors"].append(f"evidence fallback write: {exc2!r}")

    assert server.popen_calls == 1, "exactly one child may be launched; no retry arm"
    assert server.stop_calls == 1, (
        "the unwind must stop the double exactly once; a second stop would mean __exit__ ran")
    assert not body_ran, "the with-body must not run when __enter__ fails"
    assert scenario_error is setup_error, "the original setup error object must be re-raised"
    assert type(scenario_error) is _DeliberateClientSetupFailure
    assert evidence["cleanup_failures"] == []
    child = evidence["child"]
    assert child["emergency_cleanup_ran"] is False, (
        "the emergency reaper had to act; the entry unwind did not reap the child itself")
    assert child["missing_facts"] == []
    assert child["returncode"] is not None and child["reaped"] is True
    assert child["launch_pid"] is not None
    assert child["readiness_pid"] == child["launch_pid"], (
        "the readiness record came from a different process than the launched child")
    assert child["readiness_record"]["python"] == sys.executable
    assert child["readiness_at"] <= child["client_ctor_at"], (
        "the client constructor failed BEFORE the child reported readiness")
    assert calls == ["server.start", "client.new", "client.new.failed", "server.stop"]
    assert rt.client is None and rt.responder is None

    saved = json.loads(Path(tmp_path).joinpath("evidence.json").read_text(encoding="utf-8"))
    for key in ("parent", "framework", "child", "runtime_calls", "setup_error",
                "cleanup_failures", "report_errors"):
        assert key in saved, f"evidence is missing the {key!r} facts"
    assert saved["setup_error"]["is_original_object"] is True
    assert saved["report_errors"] == []
