# Startup health HTTP connection reuse -- developer contract

Scope: `OpencodeServer._wait_healthy` only, plus the narrow helper module
`agents/startup_http.py`. Nothing else in this package changes: no config field,
no CLI flag, no Agent contract, no provider limit, no admission rule, no change
to `start`, `stop`, retries, port reservation, process ownership, the server
environment, permission decisions or provider cancellation.

## The owned runtime option `KERNEL_OPT_STARTUP_HTTP_REUSE`

* Absent, or the exact string `"0"`: the original path. Every existing GET is a
  top-level `httpx.get(f"{self.base_url}/config", timeout=3.0)` exactly as
  before, and this revision adds NO client construction, close or cookie
  operation to that path. Parsing the option has real (small) overhead per
  `_wait_healthy` invocation; no literal zero-overhead claim is made.
* Exact string `"1"`: connection reuse for exactly ONE `_wait_healthy`
  invocation. The invocation owns at most ONE lazily created `httpx.Client`,
  used for every GET point of that call.
* Every other spelling (`""`, `"01"`, `" 1"`, `"true"`, ...) raises `ValueError`
  naming the variable and the offending value, before the deadline clock, before
  process polling, before log reads, before any HTTP/client creation and before
  any sleep.
* The option is captured exactly once at invocation entry (absence included).
  Environment mutation during the wait cannot flip, invalidate or re-validate
  the captured mode. The environment itself is never mutated here.

## Ownership rules (enabled mode)

* The one client is allocated at the FIRST point that would execute the existing
  GET: after the process-exit check and only while the startup deadline still
  runs. An already-exited child or an already-exhausted deadline allocates
  nothing. Allocation happens outside the `httpx.HTTPError` handler, so a failed
  construction is the caller's error -- never recorded as `last_err`, never
  retried, never regenerated on a later poll, and (no object existing) never
  closed.
* No global, class, instance or cross-call cache. The client is never stored on
  `self`; concurrent or reentrant `_wait_healthy` invocations each construct and
  close their own distinct client.
* Ordinary HTTPX defaults only: no HTTP/2 toggle, custom transport retry,
  pool-size tuning, proxies, headers, auth or SSL overrides, no
  auth/proxy/certificate/environment detours, and no sharing of credentials,
  cookies or session state with `OpencodeClient` or SSE. The client captures its
  transport configuration at construction, so no parity is claimed against
  environment mutation DURING the call.

## Request semantics preserved exactly

The GET URL, the absence of any new body/query/auth/header, `timeout=3.0`, the
default redirect behaviour, `status_code == 200` success, the existing
`httpx.HTTPError` handling and `last_err` update, the `time.sleep(0.5)` cadence,
the deadline clock calls and checks in their original positions, the
process-exit priority ahead of every GET, and the COMPLETE existing error
messages are unchanged. The accepted startup log-tail helper and its
call/error handling (`read_startup_log_tail`, `OSError` pass) are unchanged. No
extra GET, no health endpoint, no fallback to top-level `httpx.get`, no client
regeneration, and no retries beyond the original loop. An `HTTPError` from the
owned client follows the original handler with no extra attempt in the same
iteration. Client construction time sits naturally inside the existing startup
deadline; nothing is deducted from it.

## Cookie independence

A top-level request is stateless: response cookies from one health GET never
appear on later ones. An `httpx.Client` would normally persist and replay them.
The owner therefore clears its client's cookie jar locally and explicitly before
every GET (no global patching of HTTPX or the standard library), so every health
GET carries the same cookie independence as a top-level request.

## Close and failure composition (enabled mode)

* The one successfully returned client is closed exactly once on EVERY exit
  path: success, deadline exhaustion, exited process, any exception, and any
  `BaseException`. No allocated client means no invented close.
* Close succeeds + a primary exception in flight: the original exception object,
  type and cause are preserved untouched.
* Close fails with no primary: the close error itself propagates, even when the
  health wait had succeeded.
* Primary AND close both fail: one standard `BaseExceptionGroup` is raised
  containing the exact original exception FIRST and the exact close error SECOND
  (with all-`Exception` members this is the ordinary automatically downcast
  `ExceptionGroup`). Nested groups stay members -- never flattened -- and no
  ad-hoc attributes are attached, no causes overwritten, nothing suppressed or
  retried. This explicit aggregate is a NEW enabled-path composite error shape;
  it is not a claim that the deadline `AgentCallError` type is unchanged when a
  close failure rides on top of it.
* Construction and close failures are never swallowed and never reported as
  health success. No new exception framework is introduced.

## Rollback / default

Default-off is the shipped state: unset the variable (or set it to `"0"`) and
every `_wait_healthy` call takes the original top-level path. Full rollback of
this feature = revert `_wait_healthy` and its import in `agents/runtime.py` to
the previous revision and delete `agents/startup_http.py`, this contract and
`tests/test_v7_startup_http_reuse.py`. No config, wiring, worker or evaluator
change participates, so nothing else needs restoring.

## Actual limitations (no claims beyond)

* No hard-realtime, suspend-clock or monotonic-source guarantee beyond what
  `time.monotonic()` already provided.
* No universal cleanup after an OS-level kill or hang of THIS process; the owner
  lives and dies with one Python-level call.
* No thread-safe caller mutation, no cross-thread sharing of the owned client,
  and no server-side session persistence is created by reuse.
* No TLS/proxy generality beyond ordinary HTTPX defaults; no descriptor or RSS
  cap; no security boundary is added or changed.
* Fewer accepted TCP connections in one local fixture is transport evidence
  only; elapsed time, import cost, page cache and scheduling order confound any
  timing comparison, so no whole-task or throughput gain is claimed.

Production and accepted framework sources are otherwise frozen; this contract
governs only the files named above.
