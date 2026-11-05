# `Runtime.__enter__` failed-entry ownership and unwind contract

Developer-only contract for the failed-entry unwind added to `Runtime.__enter__`
(`src/kernel_optimizer/wiring.py`). This is a construction-unwind contract only. It is
not a revision of `Runtime.__exit__`, session cleanup, the watchdog, the server, the
client, the responder or the usage ledger, and it records no claim about any past
incident: the gap it closes is source-level (a `with` statement whose `__enter__`
raises never calls `__exit__`, per the official Python 3.12 `with`-statement
semantics, which expand the statement so that the body's `try/finally` -- and thus
`__exit__` -- exists only after `__enter__` returns).

## 1. Boundary: what this entry owns

`Runtime.__enter__` acquires, in order: a started server (`self.server.start()`), a
client (`OpencodeClient(...)`), and -- only when
`cfg.opencode.permission_mode == "sse_auto_approve"` -- a started responder
(`PermissionAutoResponder(base_url)` then `.start()`).

A resource is owned by THIS invocation exactly when the corresponding step RETURNED:

| Step                        | Owned when                                   | Not owned when                     |
|-----------------------------|----------------------------------------------|------------------------------------|
| server                      | `server.start()` returned                    | `server.start()` raised (any point)|
| client                      | the `OpencodeClient` constructor returned    | the constructor raised             |
| responder                   | the `PermissionAutoResponder` constructor returned (its `.start()` may still raise) | the constructor raised |

Rules that follow from this table, all enforced in code:

- **Identity, never truthiness.** Ownership records are checked with `is not None`.
  A falsy object a constructor did return (empty container, `__bool__`-false double)
  is owned and cleaned; `None` means "no object was returned" and gets no cleanup.
- **No invented cleanup for constructor failures.** A constructor that raised owns its
  own partial state. The unwind calls no method on an object it never received.
- **`server.start` failure is pre-boundary.** It propagates exactly as before, with no
  extra `stop()`. Whatever `OpencodeServer.start` allocated before returning (including
  its own retry/reap bookkeeping) stays the server's responsibility.
- **Local records, not fields.** Ownership is tracked in `__enter__` locals. The
  pre-existing `self.client` / `self.responder` fields may hold a PREVIOUS invocation's
  objects; a failed re-entry never cleans those, only what the current call acquired.
  Field assignment order is unchanged, so a failed entry leaves the fields exactly as
  the previous code left them.
- Out of scope: `Runtime.__init__`, `UsageLedger` ownership, borrowed/global HTTP
  clients, process scanning, introspection of resource internals.

## 2. Unwind order and attempt semantics

On any setup failure AFTER the boundary is crossed (i.e. any `BaseException` from a
step at or after the client construction, or from within `__enter__` after
`server.start()` returned), cleanup runs in REVERSE setup order:

1. `responder.stop()` -- only if a responder object was returned (including when its
   `start()` raised),
2. `client.close()` -- only if a client object was returned,
3. `server.stop()` -- only if `server.start()` returned.

Each eligible cleanup is attempted EXACTLY ONCE, and every remaining eligible cleanup
is still attempted when an earlier one raises. There is no retry, no timeout, no
cancellation, no GC/`empty_cache`, no PID scanning and no thread joining: the unwind
calls the existing resource methods and nothing else. No usage summary or any other
accounting export happens on a failed entry.

## 3. Error semantics

Let `setup` be the original setup exception object and `cleanup_i` the failures of the
cleanups in the order they were attempted (a subset of responder, client, server).

- **All eligible cleanups succeeded** (`cleanup` list empty): the ORIGINAL `setup`
  object is re-raised (bare `raise`). Its type, message, traceback, `__cause__` and
  `__context__` are preserved untouched; nothing is wrapped, replaced, copied,
  stringified or annotated.
- **At least one cleanup failed**: a standard `BaseExceptionGroup` is raised with the
  message `_FAILED_ENTRY_GROUP_MESSAGE` ("Runtime.__enter__ failed and unwinding the
  resources this entry acquired also failed" -- a stable string that names Runtime
  entry and the cleanup failure) and members `[setup, cleanup_1, cleanup_2, ...]`:
  the exact setup exception object FIRST, then the exact cleanup exception objects in
  actual attempted order. Member objects are the originals -- never copies, never
  re-wrapped, and their own `__cause__`/`__context__` are never overwritten.
  - `BaseExceptionGroup`'s ordinary automatic downcast to `ExceptionGroup` when every
    member is an `Exception` is expected and relied upon; callers should catch
    `BaseExceptionGroup` to see both shapes.
  - A pre-existing exception group as the setup error is NOT flattened: it is one
    member, itself intact.
  - THE TOP-LEVEL TYPE IS NOT UNCHANGED IN THIS CASE. When setup and cleanup both
    fail, callers that previously saw `setup` now see the group. That is the explicit
    aggregate behaviour this change introduces; when all cleanups succeed the
    top-level type and object are exactly as before.
- Both the setup handler and each cleanup guard catch `BaseException`, not only
  `Exception` (e.g. `KeyboardInterrupt` during setup, `SystemExit` out of a cleanup).

## 4. Compatibility

- Successful entry: identical setup sequence (`server.start` -> client construction
  with the same keyword parameters -> optional responder construction + start ->
  `return self`), identical field assignment, identical `self` return.
- `Runtime.__exit__` is byte-for-byte unchanged, including its error semantics and its
  usage-summary write. A body failure after a successful entry still reaches that
  normal `__exit__` path.
- `Runtime.__init__`, `OpencodeServer.start/stop`, `OpencodeClient`,
  `PermissionAutoResponder`, `UsageLedger`, builder functions and all config code are
  untouched. No new public API, flags, config keys, caps, scheduler, pool, registry,
  retry or timeout policy.
- No single-use enforcement is introduced and REUSE/CONCURRENCY SAFETY IS NOT
  PROMISED: the contract is per-invocation. A second, concurrent or interleaved
  `__enter__` on one `Runtime` is not made safe by this change (each invocation only
  unwinds its own acquisitions; interleaving remains the caller's problem).

## 5. Limitations (explicitly not solved)

- Cleanup callbacks that hang: the unwind waits for each existing resource method;
  there is deliberately no timeout or thread-join policy here.
- `MemoryError` while constructing the aggregate group, an OS-level kill of the
  process, or a destructor-level failure after group construction: not universally
  solvable at this layer; partial evidence may be lost.
- Resources allocated INSIDE a constructor that then raised: owned by that
  constructor's own error path (per the boundary table above).
- The group does not deduplicate, order by severity, or suppress secondary errors;
  the setup error is merely first.
- Evidence of the unwind is the raised exception (and, in tests, recorded call
  order). No summary/accounting export exists on failed entry by design.

## 6. Rollback

Reverting this change is exactly: restore the original `Runtime.__enter__` body
(start, construct client, optionally construct+start responder, `return self`, no
`try`), delete the private `Runtime._unwind_failed_entry` helper and the
`_FAILED_ENTRY_GROUP_MESSAGE` module constant, and delete
`tests/test_v7_runtime_enter.py`. No other production or test file references them,
so nothing else changes. Behaviour after rollback: failed entries again leave
already-acquired resources for the caller/OS, and no exception group described in
section 3 can be produced.
