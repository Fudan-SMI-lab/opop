# Contract: `Sandbox.write_input_exclusive`

Status: new, explicit, opt-in capability. No flag, no callsite migration: every existing
caller keeps `write_input` and its behavior. All pre-existing definitions in
`agents/sandbox.py` (`Sandbox.__init__`, `write_input`, `read_output`, `exists`,
`list_outputs`, `_resolve`, `PERMISSION_CONFIG`, `SandboxFactory`, `PermissionAutoResponder`)
are literally unchanged; `tests/test_v7_sandbox_write_exclusive.py` enforces this by static
literal comparison (the revision must equal the previous file plus exactly the one new
method block).

## API

```python
def write_input_exclusive(self, rel: str, content: str | bytes) -> Path
```

## Promised semantics (the whole promise)

1. Calls the existing `self._resolve(rel)` exactly once. Escape checking, symlink following
   and containment are whatever `_resolve` already does — unchanged, no new path policy.
2. Calls the resolved path's parent `mkdir(parents=True, exist_ok=True)` with the same
   arguments `write_input` uses. This may already have created directories when a later step
   fails; that is expected and is not rolled back.
3. Selects the branch by the ordinary rule `isinstance(content, bytes)`:
   - bytes: one `path.open("xb")`
   - otherwise (str): one `path.open("x", encoding="utf-8")`

   Mode `"x"` is exclusive creation per the official Python 3.12 documentation of
   `open`/`Path.open` (https://docs.python.org/3.12/library/functions.html#open,
   https://docs.python.org/3.12/library/pathlib.html#pathlib.Path.open): it fails if the
   file exists. Binary/text and UTF-8 follow ordinary `open` semantics.
4. Inside that single ordinary open context, calls `write(content)` exactly once with the
   caller's exact object — no conversion, no encoding copy, no appended newline (text
   newline translation is the default `open` behavior and nothing more), no buffering change,
   no manual flush, no fsync, no write-all retry helper.
5. Returns the exact resolved `Path` object from `_resolve`, and only after the context has
   exited (closed) successfully.

Supported content is ordinary `str`/`bytes`, including empty values. No validation or
behavior is promised for any other content type.

## Error behaviour

- An existing resolved destination causes the native exclusive-open error (CPython/Linux:
  `FileExistsError` with `errno == EEXIST`). There is no exists/stat precheck, no read, no
  truncation, replacement, chmod, copy, unlink, rename, temp file or fallback of any kind.
- Errors from `_resolve`, `mkdir`, `open`, context entry, `write`, and context close, plus
  `BaseException` (e.g. `KeyboardInterrupt`), follow ordinary control flow: not caught, not
  wrapped, not suppressed, no exception groups, no overwritten `__context__`/`__cause__`, no
  ad hoc attached attributes. Ordinary context-manager close still runs after a failed write
  and can mask the write error while keeping it as `__context__`, exactly like any `with
  open(...)` block.
- Nothing retries acquisition, write or close.

## Failure states

Exclusive creation is not atomic publication. If a later write or close fails, a newly
created file may remain empty or partial at the resolved destination; no rollback, delete or
completion claim is made. A concurrent reader may observe partial content while the write is
in progress.

## Path semantics

Exclusivity is promised for the RESOLVED destination returned by the existing `_resolve`,
not for the original lexical input. `_resolve` may follow a contained symlink — including a
dangling link whose target is a missing contained destination, which this method would then
create exclusively. That is inherited behavior; this change introduces no symlink policy.
Resolving first and opening afterwards is not a race-free sandbox: a path created or
redirected between `_resolve` and `open` is not defended against.

## Explicit non-guarantees

No security isolation, hardlink/mount provenance, concurrent-path-race safety, power-cut
durability, filesystem snapshot semantics, universal cleanup, memory cap, or
performance/speed/RSS/token/whole-task gain is claimed or intended. No pool, lock, registry,
GC hook, backup mechanism, migration or permission change is introduced.

## Evidence and its limits

`tests/test_v7_sandbox_write_exclusive.py` provides in-process tests with explicit
instance/path/file doubles (order/cardinality, resolve-once, mkdir arguments, modes and
encoding, exact content identity, empty content, returned-path identity after close, no
precheck, collision before write with no close, fault propagation for
resolve/mkdir/open/enter/write/close, `BaseException`, close masking) and exactly one native
Linux child exercise with exactly two public calls on the same relative path: a Unicode/NUL/
CRLF create, then a different non-UTF-8 bytes payload that must collide with a real
`FileExistsError`. Receipts (per-call reports, child report, parent report, PID record,
stdout/stderr logs, owned-fixture and framework-source inventories) are persisted before
semantic assertions. This is finite Linux API evidence — not a Windows, concurrent-race,
security, durability or performance proof, and no test result is claimed for generation
time; the frozen helper executes them independently.

## Rollback

Remove the `write_input_exclusive` method from `agents/sandbox.py` (no imports were added),
delete `sandbox_write_exclusive_contract.md`, `tests/test_v7_sandbox_write_exclusive.py` and
`change.json`. Nothing else — callers, config, permissions, runtime — references the method.
