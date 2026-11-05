"""Per-invocation startup-health HTTP ownership (``KERNEL_OPT_STARTUP_HTTP_REUSE``).

``OpencodeServer._wait_healthy`` polls ``GET <base_url>/config`` until the server
answers 200. Each top-level ``httpx.get`` stands up a fresh connection, so every
poll pays connection setup again. An ``httpx.Client`` can reuse one keep-alive
connection across those polls -- but it also persists cookies and configuration,
which a stateless health probe must not do, and a client that outlives the wait
would be a resource the server never asked to own.

This module owns the ONE client a single enabled ``_wait_healthy`` invocation may
use: capture of the runtime option, lazy allocation, explicit per-request cookie
clearing, and exactly-once close with the composite-error contract spelled out in
startup_http_contract.md. Nothing here is a cache: no module, class or instance
state survives a call, and nothing is ever stored on the server object.
"""

from __future__ import annotations

import os

import httpx

#: The owned runtime option. Absent or the exact string "0" keeps the original
#: top-level ``httpx.get`` path; the exact string "1" enables connection reuse for
#: exactly one ``_wait_healthy`` invocation. Every other spelling is an error, so
#: a typo cannot silently fall back to the disabled behaviour.
STARTUP_HTTP_REUSE_ENV = "KERNEL_OPT_STARTUP_HTTP_REUSE"

_CLOSE_GROUP_MESSAGE = (
    "startup health wait failed and closing its owned HTTPX client also failed"
)


def parse_startup_reuse(raw: str | None) -> bool:
    """Parse the option's exact spelling.

    ``None`` (absent) and ``"0"`` select the original top-level path, ``"1"``
    selects reuse. Exact strings only: this is a switch, not a number, so
    ``"01"``, ``" 1"`` or ``"true"`` must fail loudly rather than enable or
    disable reuse by accident.
    """
    if raw is None or raw == "0":
        return False
    if raw == "1":
        return True
    raise ValueError(
        f"{STARTUP_HTTP_REUSE_ENV} must be unset, '0' or '1' (got {raw!r}); "
        "any other spelling is an error, not a silently disabled feature"
    )


def startup_reuse_enabled() -> bool:
    """Capture the option once from the live environment, absence included.

    Called exactly once per ``_wait_healthy`` invocation, at entry, before any
    other work: later environment mutation during the wait cannot flip or
    invalidate the mode already captured, and this function never mutates the
    environment itself.
    """
    return parse_startup_reuse(os.environ.get(STARTUP_HTTP_REUSE_ENV))


class StartupHttpClientOwner:
    """The one private ``httpx.Client`` a single enabled ``_wait_healthy`` owns.

    One instance is created per invocation and dropped when it returns, so
    concurrent or reentrant invocations each own a distinct client and no
    connection pool is ever shared across calls. The client is allocated lazily
    (see ``allocate``), never stored on the server object, and closed exactly
    once on every exit path (see ``close``).
    """

    def __init__(self) -> None:
        self._client: httpx.Client | None = None

    def allocate(self) -> None:
        """Create the client at most once, with ordinary HTTPX defaults.

        The caller invokes this at the first point that would issue the existing
        GET -- after the process-exit check and only while the startup deadline
        still runs -- and OUTSIDE the ``httpx.HTTPError`` handler, so a failed
        construction surfaces as the caller's error and is never mistaken for a
        "not healthy yet" observation, retried, or regenerated on the next poll.
        """
        if self._client is None:
            self._client = httpx.Client()

    def get(self, url: str, timeout: float) -> httpx.Response:
        """One health GET with the cookie independence of a top-level request.

        A Client retains response cookies in its jar and would replay them on
        later requests, which a stateless health probe must not do. The jar is
        cleared here, locally and explicitly, before every request -- no global
        patching -- so cookies set by an earlier health response (a failing
        server may well send ``Set-Cookie`` with its 503s) never appear on a
        later one. URL, timeout and every other request property are passed
        through untouched.
        """
        client = self._client
        client.cookies.clear()
        return client.get(url, timeout=timeout)

    def close(self, primary: BaseException | None) -> None:
        """Close the owned client exactly once and compose failures honestly.

        Called with the invocation's primary exception (``None`` on success).
        Closing never happens when no client was allocated: no object, no
        invented close. When closing succeeds it leaves the primary exception,
        if any, exactly as it was. A close-only failure propagates as the close
        error itself. When a primary failure is in flight AND closing also
        fails, one standard ``BaseExceptionGroup`` is raised carrying the exact
        original exception first and the exact close error second -- nested
        groups are preserved as members, never flattened, and no ad-hoc
        attributes or cause rewrites are attached. With all-``Exception``
        members the group is the ordinary automatically downcast
        ``ExceptionGroup``.
        """
        client, self._client = self._client, None
        if client is None:
            return
        try:
            client.close()
        except BaseException as close_error:
            if primary is None:
                raise
            raise BaseExceptionGroup(_CLOSE_GROUP_MESSAGE, [primary, close_error])
