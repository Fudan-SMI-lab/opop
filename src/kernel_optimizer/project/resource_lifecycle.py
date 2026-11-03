"""Explicit lifecycle for resources a candidate owns for one binding session.

A candidate's build(context) may create resources whose release must not
depend on garbage collection, on guessing how borrowed framework objects shut
down, or on patching process-global teardown: captured collectives, private
caches, staging buffers, worker-local handles. The binding session already
restores its own patches and hooks and drops its references; this module adds
the missing owner-declared teardown next to them.

Scope, stated truthfully rather than claimed solved: the framework only calls
the callbacks an owner registers, in a documented order, exactly once per
session. It never introspects resources, never calls close()/reset()/__exit__
on objects nobody registered, never synchronizes devices or collectives,
never destroys a process group, never forces garbage collection, never empties
caches and never patches process-global functions. Whether a particular
resource is actually safe to release at close time -- including asynchronous
CUDA/NCCL work and remote peers -- is the registering owner's responsibility
and is not established here. Asynchronous rank failures, every teardown hang
and arbitrary borrowed state are out of scope. See
candidate_resource_contract.md for the candidate-facing rules.
"""
from __future__ import annotations

import threading
from functools import partial


class ResourceCleanupError(RuntimeError):
    """Every registered cleanup was attempted; at least one failed.

    ``failures`` pairs each registered label (or ``None``) with the exception
    its cleanup raised, in the order the cleanups ran. The first failure is
    also chained as ``__cause__`` of this error, and when close ran while a
    primary execution failure was already propagating, normal exception
    chaining keeps that primary failure inspectable as ``__context__``. A
    cleanup failure is never turned into a successful quality, worker or
    acceptance outcome: this error propagates through the session's normal
    close path instead.
    """

    def __init__(self, scope: str, failures):
        self.scope = str(scope)
        self.failures = tuple(failures)
        self.primary_failure = None
        rendered = "; ".join(f"[{label or 'unlabelled'}] {type(exc).__name__}: {exc}"
                             for label, exc in self.failures)
        super().__init__(f"{self.scope}: {len(self.failures)} cleanup failure(s): {rendered}")


class SessionResources:
    """One binding session's registry of owner-declared cleanup callbacks.

    Public surface for candidates: ``register(...)`` and the ``closed``
    property. ``close()`` is driven by the owning BindingSession exactly once,
    after the final invocation/observation of the session, outside the clean
    timed regions, and before the evaluator releases adapter state or the
    outer worker destroys its default process group.

    Ordering and lifetime guarantees:

    * Cleanups run in reverse registration order, so the laziest resource
      unwinds first, after the session already removed its module hooks and
      attempted restoration of its patched callables. Failed hook removal or
      restoration stays an error, not a guarantee that restoration succeeded.
    * ``close()`` is once-only and reentrant: a second close, including one
      re-entered from inside a cleanup callback, returns without running or
      restarting anything. A concurrent close also returns immediately; it is
      not a wait for another thread's close to finish.
    * Registering while close drains (a cleanup releasing a nested owned
      resource) extends the same drain and runs before close finishes.
      Registering after close raises ``RuntimeError`` instead of silently
      leaking the resource.
    * Every cleanup is attempted even when earlier ones fail; all failures are
      aggregated into one :class:`ResourceCleanupError`.
    * After close, the callbacks and their resource/state closures are
      dropped from the registry. Propagated exceptions can retain traceback
      frames and their objects until those exceptions are released.

    An owner whose cleanup keeps registering new work can keep the drain
    running indefinitely; that is the owner's behavior, not a framework
    guarantee.
    """

    def __init__(self, *, scope: str = "binding session resources"):
        self._scope = f"{scope} cleanup"
        self._lock = threading.RLock()
        self._pending: list = []
        self._state = "open"  # open -> draining -> closed

    @property
    def closed(self) -> bool:
        """True once this session's cleanup has finished; registration then fails."""
        with self._lock:
            return self._state == "closed"

    def register(self, cleanup, *, label: str | None = None) -> None:
        """Register one no-argument cleanup callback owned by this session.

        ``cleanup`` must be a callable taking no arguments; a bound method such
        as ``owned_resource.close`` works directly. ``label`` is an optional
        nonempty string reproduced verbatim in failure reporting. The callback
        and everything its closure retains stay referenced until this session
        closes; an owner that releases a resource earlier must do so itself and
        keep the callback idempotent. Usable during build(context) and during
        later lazy initialization by this same session, until close.
        """
        if not callable(cleanup):
            raise TypeError("resource cleanup must be a no-argument callable")
        if label is not None and (not isinstance(label, str) or not label):
            raise ValueError("resource label must be a nonempty string when provided")
        with self._lock:
            if self._state == "closed":
                raise RuntimeError(
                    f"{self._scope}: this session is already closed, so a new registration would "
                    "never run; register during build or this session's lazy initialization, and "
                    "release resources you close earlier through your own idempotent callback")
            self._pending.append((label, cleanup))

    def close(self) -> None:
        """Drain every registered cleanup once; raise if any of them failed.

        The owning session calls this exactly once inside its own close(). All
        callbacks are attempted even when earlier ones fail, then a single
        ResourceCleanupError carries every failure together. Reentrant or
        repeated calls return immediately.
        """
        with self._lock:
            if self._state != "open":
                # Once-only and reentrant: a callback re-entering close() or a
                # second close() must not restart or duplicate the drain.
                return
            self._state = "draining"
        failures = []
        while True:
            # Empty detection and closing share the registration lock. Any
            # accepted concurrent registration is drained; later ones fail.
            with self._lock:
                if not self._pending:
                    self._state = "closed"
                    break
                label, cleanup = self._pending.pop()
            try:
                cleanup()
            except BaseException as exc:
                # Recorded, never silenced and never allowed to mask the
                # remaining callbacks: every registration still runs.
                failures.append((label, exc))
            finally:
                del cleanup
        if failures:
            raise ResourceCleanupError(self._scope, failures) from failures[0][1]


class ResourceCleanupStack:
    """Evaluator callback stack preserving failures from every composed binding.

    Like ExitStack.callback, callbacks cannot suppress a primary exception.
    All callbacks run, including adapter-reference release. Cleanup errors keep
    their individual failures and expose the original exception explicitly.
    Ordinary contextlib.ExitStack can lose earlier callback errors when entry
    itself succeeded; this stack does not rely on implicit exception chaining.
    """

    def __init__(self):
        self._resources = SessionResources(scope="evaluation resources")

    def callback(self, function, /, *args, **kwargs):
        self._resources.register(partial(function, *args, **kwargs),
                                 label=getattr(function, "__qualname__", "callback"))
        return function

    def __enter__(self):
        return self

    def __exit__(self, exc_type, primary, traceback):
        try:
            self._resources.close()
        except ResourceCleanupError as error:
            # Keep the familiar per-session error for one failed binding;
            # multiple failures remain nested and individually inspectable.
            if len(error.failures) == 1 and isinstance(error.failures[0][1], ResourceCleanupError):
                error = error.failures[0][1]
            error.primary_failure = primary
            if primary is not None:
                raise error from primary
            raise error
        return False
