# Developer contract: `KERNEL_OPT_EVENT_FSYNC` — explicit event-file sync in `RunStore.append`

This contract describes exactly what the `KERNEL_OPT_EVENT_FSYNC` option does,
what it deliberately does not do, and which failure ambiguities remain. It is a
developer-facing agreement, not a durability guarantee.

## Option and ownership

- The option is the process environment variable `KERNEL_OPT_EVENT_FSYNC`,
  read only inside `RunStore.append` (`src/kernel_optimizer/store/run_store.py`).
- It is owned by this process. It is not an inherited job quota, not a field on
  any configuration object, and it never mutates the caller's environment or
  configuration.
- The value is captured exactly once, at append entry, including absence
  (`os.environ.get` returns `None` when unset). It is never re-read in helpers,
  never captured at `RunStore` construction, and a mid-call change of the
  environment mapping cannot change the behavior of an append that already
  started.
- Ordinary `os.environ` values are strings. Nothing is trimmed, normalized or
  budget-inferred; the comparison is exact string equality.

## Accepted values

| Value | Behavior |
| --- | --- |
| absent | original append path |
| exact string `"0"` | original append path |
| exact string `"1"` | explicit file synchronization (below) |
| anything else | `ValueError` |

"Anything else" includes empty string, `"01"`, `" 1"`, `"1\n"`, `"true"`,
`"2"`, and non-string values that a controlled mapping double may produce
(`1`, `0`, `True`, `False`, `1.0`, `b"1"`, ...). The `ValueError` is raised
before the per-instance append lock is acquired, before `time.time()` is read,
before the `Event` is constructed or serialized, and before the events file is
opened or written. No partial state exists when validation fails: the sequence
counter and the file are untouched.

## Enabled mode (`"1"`): precise success sequence

For each enabled append, after the existing `f.write(line + "\n")` and inside
the existing file context and the existing per-instance append lock, exactly:

1. `f.flush()` — one explicit Python-buffer flush;
2. `os.fsync(f.fileno())` — one file fsync on the append handle's fd.

There is no redundant pre-sync, no post-close sync, no directory sync. The
ordinary context-manager close still follows the fsync. Only after successful
context exit do the existing `self._seq += 1` and the `Event` return happen.
This is the sequence documented by the official Python 3.12 `os.fsync`
reference: flush the buffered Python file before `os.fsync(file.fileno())`
(https://docs.python.org/3.12/library/os.html#os.fsync).

`RunStore.create` routes its `RUN_CREATED` append through `append` and therefore
obeys an explicitly enabled option. There is no bypass and no second call site.

## Default-off (absent or `"0"`)

The append path is the original one: same public signature, same `Event`
identity and payload aliasing, same `time.time()` call point (after lock
acquisition), same JSON key order with `ensure_ascii=False` / `default=str`,
same UTF-8 encoding and trailing newline, same append file mode and opening
point, same lock scope, same sequence arithmetic. There are zero extra explicit
`flush`/`fileno`/`fsync` calls; the ordinary context close may itself flush.
Default-off is not literally zero-overhead identity: it adds one environment
lookup and comparison per append.

## Error semantics and ambiguity (truthful statements)

- Nothing is caught, suppressed, retried, wrapped or replaced. Failures of
  `open`, `write`, `flush`, `fileno`, `fsync`, `close` — and `BaseException`s
  such as `KeyboardInterrupt` — propagate with ordinary context-manager
  semantics. When the file body raised and the subsequent close also fails,
  the close error becomes the primary exception and the earlier failure is
  attached as its `__context__`.
- On any failure `self._seq` is not advanced by this method, yet a complete or
  partial line may already be observable in `events.jsonl` (the flush may have
  run, and a successful close flushes remaining buffered bytes). A caller
  retry can therefore duplicate sequence numbers and data. This pre-existing
  ambiguity is not repaired by this option.
- This contract does not promise that a failed append wrote nothing, that a
  completed append is atomically durable, or that future reads are snapshots.

## Limits

- File `fsync` does not add directory-entry synchronization, a multiprocess
  lock, transaction/atomic-append semantics, or universal power-loss and
  device-cache durability. It does not sandbox anything.
- The operation may block and increase IO latency. OS kill, callback hangs,
  unusual filesystems/hardware and allocation/reporting failures are not
  universally solved.
- No new exception grouping, rollback/truncation, lock algorithm, temporary
  publisher, schema/event, automatic retry, cache or transaction policy was
  introduced.
- In-process tests use explicit narrow test-owned doubles; they are not OS
  syscall traces, native concurrency, power-loss or multiplatform proofs. The
  single native Linux child test records one real `os.fsync` return on this
  filesystem before the append returns — it is not a power-cut test or a
  throughput comparison.

## Rollback

Unset `KERNEL_OPT_EVENT_FSYNC` (or set it to `"0"`) to restore the original
runtime path. Removing the feature means reverting the `append` hunk and the
private `_EVENT_FSYNC_OPTION` constant in `run_store.py` and deleting this
contract plus `tests/test_v7_event_fsync.py`; no other artifact, call site or
configuration depends on it.
