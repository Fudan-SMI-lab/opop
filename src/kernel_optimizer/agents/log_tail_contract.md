# Developer contract: bounded startup log tail

`kernel_optimizer.agents.log_tail.read_startup_log_tail(path: Path) -> str` replaces exactly one
expression: the exited-process diagnostic read in `OpencodeServer._wait_healthy`, which used to be
`self.log_path.read_text(encoding="utf-8", errors="replace")[-2000:]`. That expression decoded the
whole startup log before keeping only the last 2000 characters; this contract keeps the diagnostic
result byte-for-byte identical while bounding what is retained.

## Result parity (must hold for any unchanged finite file)

- The return value equals `Path(path).read_text(encoding="utf-8", errors="replace")[-2000:]`
  character-for-character, including: empty and short files (result shorter than 2000, empty string
  for an empty file), files longer than 2000 characters, a UTF-8 BOM (kept as U+FEFF; `utf-8`, not
  `utf-8-sig`), supplementary (4-byte) characters, combining characters, embedded NUL bytes,
  invalid UTF-8 and incomplete trailing sequences (replaced exactly as the legacy codec does, one
  U+FFFD per maximal invalid subpart, flushed at EOF), and text-mode universal newline conversion
  (CRLF and standalone CR each become one LF, including a pair split across two read chunks, a CR
  at EOF, and CR LF sequences around multibyte characters).
- Length is counted in Python Unicode characters, never bytes or lines. Trailing newlines are
  preserved. Unicode line separators other than CR/LF (NEL U+0085, LS U+2028, PS U+2029) keep their
  original characters. No byte is dropped, no fragment is decoded independently, no encoding is
  switched, and no clock/encoding metadata is invented.

## Bounded retention (the reason this module exists)

- The file is read to normal EOF in bounded chunks; every `read` request asks for at most
  `READ_CHUNK_BYTES` (65536) bytes, fed to the standard incremental UTF-8 decoder
  (`codecs.getincrementaldecoder("utf-8")` with `errors="replace"`), so decoded chunks are also
  bounded. Normal EOF is the zero-length read; it must not be treated as an error.
- Retained working state is one chunk of decoder state, one pending-CR flag, and the running tail
  of at most 2000 characters. Prior chunks and lines are never accumulated; a very long line
  cannot grow retained state with that line's length. The bound is on chunk/decoder/tail state,
  not a claim about process RSS or allocator overhead. All input is still decoded; CPU/IO need not
  decrease.
- Forbidden in this module: `read(-1)` / whole-file reads, `read_bytes`, whole-file `read_text`,
  `readlines`/line-list joining of the full log, `mmap`, unbounded line buffering, caches,
  seek-from-end heuristics, repeated full reads, source rewrites, new logfiles, compression,
  deletion, migration, or provider-log scans.

## Error semantics

- `OSError` from opening or reading (missing path, unreadable file, a late read error after some
  chunks were already consumed) propagates unchanged. There is no partial-tail success, no second
  read, and no fallback inside the helper. Any other exception keeps its actual type; nothing is
  broadened or converted. The owned handle is closed on normal and error paths.

## Caller boundary (the only callsite)

- The helper is used only in the exited-process branch of `OpencodeServer._wait_healthy`. The
  existing `except OSError: pass` and the `tail = ""` empty-tail fallback stay at that same
  caller boundary, so a missing or faulting log still yields the legacy AgentCallError with an
  empty tail.
- The complete AgentCallError message, URL/returncode/spacing, conflict classification
  (`_looks_like_port_conflict`), configured startup attempts, sleep/HTTP/poll/deadline behavior,
  spawn/reap/stop ownership, and provider/runtime configuration are unchanged. No retry behavior
  is added or altered here: a helper read failure surfaces exactly as the legacy read failure did.
- No new environment flag, config key, Agent delivery, or used-contract change. The helper is
  explicit and the sole existing callsite picks it up automatically.

## Non-goals / known limits

- Appends, truncation, or replacement of the source during reading are not an atomic snapshot.
  No filesystem isolation, confidentiality redaction, durability, or universal cleanup is claimed.
- No performance claim is part of this contract; fixed order, page cache, import and scheduling
  effects confound time and RSS comparisons. Evidence collection records facts only.

## Tests

`tests/test_v7_startup_log_tail.py` is the enforcement: fixed-binary parity cases (including every
UTF-8 sequence length split at each internal byte position), chunk-boundary CR/CRLF splits,
instrumented bounded reads (requested size vs returned length, zero at EOF), controlled faults,
`_wait_healthy` branch doubles, and one two-subprocess evidence comparison against the legacy
expression on a fixed 64 MiB fixture.
