# Independent explicit bounded sandbox output reading

Implement one additive generic API in the delivered supported framework.
This is a source-informed capability task, not evidence of historical OOM,
performance bottlenecks or prior workload failures. No closed feature repairs.

## Outputs and immutable boundaries

Return exactly:
- src/kernel_optimizer/agents/sandbox.py
- src/kernel_optimizer/agents/sandbox_read_bounded_contract.md
- tests/test_v7_sandbox_read_bounded.py
- change.json

The Python source may add ONLY Sandbox.read_output_bounded(self, rel: str,
max_bytes: int) -> str and necessary narrow imports/private plumbing.
ALL old definitions must remain literally unchanged: read_output, _resolve,
write_input, list_outputs, exists, factories, permission config and responder.
No existing tests/config/runtime/worker/evaluator/store/wiring/used MD changes.
No environment flag or automatic callsite migration. No production application.
change.json has nonempty summary/reasoning/compatibility/tests/limitations/rollback
strings. Report intended tests as intended, not as executed results.

## Source fact and API contract

Current read_output returns self._resolve(rel).read_text(encoding="utf-8"):
it materializes the full input. The new opt-in API provides an encoded-byte
acceptance bound chosen explicitly by the caller. It does not truncate text.

1. max_bytes MUST have exact builtin type int and be >=0. Reject bool,
   int subclasses, floats, strings, None and negative ints with fixed
   ValueError("max_bytes must be a nonnegative builtin int").
   Validate BEFORE inspecting rel, calling _resolve or any I/O.
   No coerce/normalize/hostile repr, no automatic threshold/cap.
2. Call existing self._resolve(rel) exactly once. Open the returned path
   exactly once in binary read mode under an ordinary context.
   Keep existing path/symlink/missing/directory error behavior; no stat-size
   shortcut, regular-file restriction, path grammar, inode trust or extra open.
3. Read with positive explicit requests <=65536 bytes. Continue on nonempty
   short reads. Do not request or consume more than max_bytes+1 total bytes.
   The one extra byte detects overflow. EOF b'' is normal, not a failed read.
   Empty file at limit0 succeeds; nonempty limit0 overflows after one byte.
   Exact-size input needs EOF confirmation, without a read(0) loop.
4. Retain at most max_bytes+1 encoded bytes (e.g. one growing bytearray).
   No unbounded read, read_bytes, read_text, readline, whole-file stat,
   mmap, readinto with an unbounded allocation, file_digest, whole-content
   list/join, second pass, seeking, cache, compression/JSON/tensor loading.
   Do not preallocate proportional to a huge max_bytes for a small input.
   Ordinary binary buffering can prefetch OS bytes: this is an API consumed
   byte/read-request bound, NOT a syscall read-ahead guarantee.
5. If consumed byte count exceeds max_bytes, raise fixed
   ValueError("sandbox output exceeds max_bytes") BEFORE decoding anything.
   Overlimit malformed UTF8 therefore reports the size error intentionally.
   No partial result, summary, fallback, retry or catch/wrap.
6. On fitting complete input, close the binary context successfully before
   strict UTF8 decode and universal newline translation. Return EXACT full
   string as legacy read_output for stable fitting input: preserve BOM/NUL/
   supplementary and combining Unicode; CRLF and CR become LF, no extra
   trailing newline, invalid/incomplete UTF8 raises UnicodeDecodeError.
   Do not silently replace or ignore malformed data.
   Close can override a read/overflow fault with normal exception context;
   preserve ordinary context behavior, no new ExceptionGroup/cleanup framework.
   Decode errors happen after close. Do not promise exact decode error byte
   offset parity with TextIOWrapper chunk boundaries; require same error class
   and strict failure, and exact complete string parity on valid input.
7. No write/delete/cleanup of source or other files, no lock/permission policy.
   The bound is encoded input bytes, not Unicode chars or final str size.
   Full bounded payload, decode result, newline transformation, transient
   buffers and interpreter allocations remain. No uniform RSS cap, all-task
   memory budget, deadline, security isolation or atomic FS snapshot guarantee.
   Path resolution can race; a stream/pipe may block; max_bytes is caller chosen.
   No claims about OS kills, malicious doubles, reentrancy or concurrent changes.

Official Python3.12 docs (paraphrase only):
https://docs.python.org/3.12/library/pathlib.html#pathlib.Path.read_text
describes opening/reading/closing text.
https://docs.python.org/3.12/library/functions.html#open
describes strict/default text decoding and universal newline translation:
CR, LF, CRLF are translated to LF with newline=None.
These support language/API semantics, not native memory/performance evidence.
No network access during generation is needed or allowed.

## Fixed execution after generation (not yours to run)

Controller freezes two small src/tests/pyproject copies before the Agent.
Original once then revision same six plus your new tests once, each600s:
test_opencode_port_reservation, test_g18_cross_platform,
test_v6_provider_recovery, test_v6_usage, test_v6_generation_snapshot,
test_v6_worker_environment.
Original failure stops revision; every failure remains immutable.
Per-label TMP/reference cache, native per-RunStore CAS, shared artifact env and
all feature flags initially unset. No repair/retry/retest/automatic application.

## New in-process tests

Use actual new method plus narrow explicit method/path/binary-stream doubles;
no copied algorithm/AST-extracted exec, no global pathlib/os/io monkeypatch.
In-process tests must spawn no children and use no additional real filesystem
experiment; the one native fixture below covers actual FS.
Cover zero/negative/invalid types including subclasses/hostile repr priority,
same original _resolve arguments/call count and exact propagated exceptions,
open once, no read on acquire failure, close exactly once after successful enter,
normal short reads, EOF, <=65536 positive requests, consumed <=limit+1,
no whole-input/second-pass/seek/stat path, exactlimit/overlimit incl malformed,
BOM/NUL/supplementary/combining/CRLF/CR/LF boundary cases, final newline parity,
strict invalid/truncated UTF8 after closure, close masking read or overflow
with ordinary context, BaseException and error identity where applicable.
Counters should record actual calls and full arguments/results, not mirror
implementation assertions or confuse normal zero-byte EOF with read request0.
Legacy method and all other definitions stay literal; no test edits to fix old
fixtures. No broad safety/cleanup certification from finite cases.

## Exactly one native Linux CPU child, two new API calls

Create ONE fresh owned small file in a parent-owned Sandbox root:
65536 ASCII bytes followed by a small deterministic UTF8 suffix containing
CRLF, lone CR, LF, BOM, NUL, supplementary and combining characters.
Keep full fixture bytes, complete expected text and exact encoded byte count.
Parent may call legacy read_output ONCE only for this new fixture's expected
text before child startup. The child must make EXACTLY TWO sequential calls
to actual read_output_bounded on the same file and Sandbox object:
- first max_bytes=actual byte length -> complete string success;
- only after first outcome is independently persisted AND fully checked,
  second max_bytes=length-1 -> the prescribed ValueError (record full type/message).
Each call has its own partial finally saving full input args/outcome/error
BEFORE semantic assertions and before next call. Stop before second if first
unexpectedly fails, returns wrong data or cannot persist its record.
For second record expected ValueError distinctly from unexpected errors.
No third call, no retry, no child legacy method/provenance API call.
No API/resolve/open/read substitution, sys.path/sys.modules/__file__ hacks.
Normal root-first framework import must actually point to isolated revision.

Parent independently records correct framework core (sorted relative POSIX
UTF8 path + NUL + 32 raw per-file SHA256 bytes), complete ordered source
path-size-SHA inventory BEFORE/AFTER, imported module path and SHA separately.
Save full fixture bytes (base64), SHA/size/dev/inode/nlink/mode/mtime beforeafter;
exclude atime. Preserve full returned string and UTF8 bytes, not only hash or
length. Version/platform/fullscript/argv/raw FILE stdout+stderr/exits/reaping.

PARENT must persist actual Popen-returned PID immediately to a SEPARATE file
inside the process ownership try. A child self-report is not that record.
Ownership must cover launch record writes; hold real process handle for bounded
emergency cleanup even if recording raises. All waits including after kill
bounded; any BaseException follows owned terminate/kill/reap attempts. Record
test emergency cleanup separately from normal API file closure. No invented PID,
exit, reaped or unknown facts; do not default missing success fields to true.
Parent and child each have an enclosing partial finally before assertions.
Preserve primary failure plus separate report/cleanup errors; do not retry
experiment/report to manufacture passing evidence or mask first failure.
Unexpected setup/import/report failures may limit evidence; state these limits.

All other new tests only in-process doubles, no extra native child/arm,
LocalExecutor/model/Torch/GPU/process-group/provider/network/profiler/benchmark,
large fixtures, performance/RSS comparison, repeated timing/tuning or gain gate.
Single small native parity/overflow evidence does not prove syscall bounds,
uniform memory savings, security, Windows, race freedom or universal cleanup.
No new tensor references needed.

## Generation-time constraints

STATIC ONLY: read supplied current code/tests/generic evidence, write the four
allowed outputs, edit them, use in-memory AST parse/compile without executing.
Do NOT run/import target APIs/framework, pytest/CLI, copied read/decode/context
algorithms, filesystem/hash/JSON semantic probes, children/threads/network,
worker/model/Torch/GPU/PG/profiler/benchmarks. No py_compile/cache files.
NO extra checker files; in-memory static checks only. Do not read any provider
config body/auth/history, old failed feature implementation, /tmp old source,
model/workload/candidate/adapter/trace or private data. Do not create/delete
evidence, overlay sources, mutate sys.path or launch child Agents.
The surrounding FS is not hermetic: delivery is not proof of isolation.
Only narrow code-supported semantic review can permit selective application
and subsequent NEW ordinary use. No stable speed or whole-task gain claim.
