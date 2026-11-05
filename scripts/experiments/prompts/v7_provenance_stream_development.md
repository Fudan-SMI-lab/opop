# Explicit bounded file reads for framework provenance hashing

You are the one generic framework development Agent. Generate code and a NEW CPU
test; do not run them. The caller performs one frozen original suite and one frozen
revision suite. There is no repair turn, application, third arm or retry after the
first outer failure. Use only current generic framework code and delivered evidence.
All old workload/model/candidate/adapter/trace campaigns and failed features are
CLOSED. This is not a model-weight hash sweep, reference-cache change, artifact
ingestion/export repair, parser repair or Runtime shutdown repair.

## Source fact and narrow objective

`runtime/provenance.py` currently enumerates all `.py` and `.md` files under the
actual imported kernel_optimizer package, sorts paths, and for every path hashes
`path.read_bytes()`. It combines relative POSIX pathname UTF-8 bytes plus NUL and
the raw 32-byte per-file SHA256 into the final SHA256. The result includes exactly
`sha256`, `files`, and the existing `scope` string. Full-file Python byte buffers
are a source allocation fact, not proof of a historical bottleneck/OOM or gain.

Add owned runtime option `KERNEL_OPT_FRAMEWORK_HASH_STREAM`:
- absent or exact `0`: original per-file read_bytes path;
- exact `1`: bounded per-file byte reads;
- anything else: ValueError before source-root resolution/enumeration/file IO.
Read this option ONCE per public `framework_source()` invocation, including
absence, before resolving the package root. The private file helper must not
consult environment. Do not mutate environment or caller/global configuration.
Preserve the current public no-argument signature and returned mapping schema.

Enabled mode opens EACH listed file once in binary mode, hashes ALL bytes in
order with requests of at most 65536 bytes, including correct EOF/empty/short-read
handling, and closes the one returned handle through ordinary context-manager
semantics. Retain only bounded current read buffers and incremental SHA state per
file. Do not use whole-file read/read_bytes/mmap/join/list accumulation, codec,
JSON parsing, file_digest, stat-only trust, cross-call cache, parallel hashing,
directory index, or early digest reuse. Each file is actually reread each call.
Full filename list and sort remain as before; this is not constant-memory whole
tree enumeration or an RSS cap. More read calls may cost CPU/IO overhead.

Keep EXACT original root resolution, rglob enumeration, `is_file`/suffix filtering,
sort order, relative path spelling, NUL separators, raw digest contribution, file
count and scope. Do not add exclusions, strict regular-file/symlink policy, source
hash labels, special model paths or schema fields. No model weights, references,
private config or history are introduced into the hash input. Existing symlink
and filesystem behavior remains; source changes during a scan are NOT an atomic
snapshot or immutability/security guarantee. Do not catch/retry/fallback or wrap
file/read/close errors. Default-off only adds option parsing overhead, not literal
zero overhead. All other runtime/worker/Agent callsites remain literal unchanged.

## Allowed final outputs (exactly four)

1. `src/kernel_optimizer/runtime/provenance.py` -- only necessary imports, option
   parsing, private bounded file helper, and the single mode-dependent per-file
   digest expression in framework_source. No traversal refactor.
2. `src/kernel_optimizer/runtime/provenance_stream_contract.md` -- NEW developer
   contract with algorithm, ownership/error boundaries, rollback and limitations.
3. `tests/test_v7_provenance_stream.py` -- NEW tests only.
4. `change.json` -- nonempty string fields summary, reasoning, compatibility,
   tests, limitations, rollback. Describe actual implemented behavior and limits.

No existing tests/config/agents/wiring/execution/worker/codec/materialization/
reference-store/usedMD changes. No source or production writes. Only these output
paths may be written; copy delivered source to its allowed output path if needed.
No extra scratch/checker files. AST parsing and compile-without-execution in memory
are permitted. No py_compile/pycache or source execution.

## Frozen outer validation

The caller freezes two small source/tests/pyproject copies BEFORE generation.
Original runs these SIX files once, then only if it passes revision runs the SAME
six plus your new test file once, 600s per suite:
`test_v6_usage.py`, `test_v6_provider_recovery.py`,
`test_v6_generation_snapshot.py`, `test_v6_worker_environment.py`,
`test_g18_cross_platform.py`, `test_opencode_port_reservation.py`.
Each label has a separate TMP/reference path and no shared artifact cache. All
feature flags including this new option are unset initially. The new tests set
only their explicitly controlled values. Do not modify a failing old test or run
any suite, helper, probe or benchmark during generation. First outer failure is
preserved and ends this batch without repair/retest/application.

## NEW in-process tests

Exercise the actual public function and actual private helper, not copied logic
or AST-extracted execution. Cover exact flag syntax, captured absence/value during
environment mutation, validation before filesystem access, default-off original
read_bytes path and no streaming helper calls, and enabled no read_bytes calls.
Use fresh small owned source trees for bytes/digest/path-order/empty/Unicode name/
nested path/.py-.md filtering parity. Label controlled root/path wrappers as
doubles; do not claim they are the actual package root. Do not change sys.path,
sys.modules, import origins or actual framework source files to build fixtures.
Narrow runtime-module-owned Path wrappers or helper inputs are allowed in tests;
never globally patch pathlib/hashlib/stdlib to influence other modules.

Check bounded read request sizes, empty file, multiple chunks, deliberately short
reads, complete SHA bytes, one open/close per file, no full-buffer retention and
no across-call cache. Distinguish read-call counter proof from OS syscall counts.
Preserve full original result and declared error order with explicit in-process
open/read/close/traversal fault doubles; retain exception objects and actual cause
relationships, no assumed immutable context. Controlled doubles are not native
filesystem concurrency or multiplatform guarantees. No new filesystem mutation
policy: it remains possible for concurrent edits to yield a mixed scan.

## Exactly ONE fresh CPU child, one actual public source-hash call

Use one test-owned Linux CPU subprocess. It imports this isolated revision root
first normally, sets `KERNEL_OPT_FRAMEWORK_HASH_STREAM=1`, then calls the actual
`framework_source()` EXACTLY ONCE over its actual imported package. Do not rewrite
`__file__`, redirect root, substitute filesystem/hash results or source files in
this native case. Do not import Torch, model code or workers. Do not call
framework_source again merely to record its own provenance: record its one actual
result, imported module path+SHA and package root separately.

The parent outside the call computes the original full-byte algorithm independently
over that SAME actual revision tree, saving the COMPLETE ordered path/per-file
byte-count/SHA inventory and expected final result. Compare the child's full
returned result, all source inventory before/after, actual import root/path and
script bytes. This checks real API consumption and digest parity, not native
bounded-read syscall counts, a large-file RSS saving or a performance comparison.
No large storage fixture or second child/arm is needed. No Tensor references.

Capture the actual launch argv/PID immediately to a separate file INSIDE the
process-ownership try; assigning PID only to a Python dict is not persistence.
Use stdout/stderr FILES, not PIPE. Persist full child result/error, actual Python
version/platform/import paths/source inventory, full stdout/stderr, observed
exit/wait-reaping, and missing facts explicitly. Parent and child own finally
blocks attempt partial evidence BEFORE semantic assertions. If recording itself
fails, preserve original primary failure and separately retain/report recording
and cleanup failures without silently swallowing or replacing primary. Do not
invent PID, exit or complete flags. Bounded waits/termination only for this one
owned child; emergency cleanup is separately labeled from ordinary completion.
No child descendants, server/provider/network, LocalExecutor, GPU/PG/profiler or
benchmark, repeats/sweeps/tuning/positive-gain thresholds. No claimed measured
memory/speed/Agent token-time-decision/GPU whole-task gain. Native success is not
universal cleanup/durability/OS-kill proof.

## Generation boundary

Generation is STATIC ONLY. No actual or copied dynamic regex/hashlib/filesystem/
context-manager/import/process/thread/storage probes. No pytest, target API/CLI,
worker/model/Torch/GPU/PG/profiler/benchmark, network, nested Agent, environment or
import overlays, sys.path/sys.modules hacks, source overwrite or evidence delete.
Do not read provider/auth configs (including the sandbox's opencode.json), private
runtime DB/history, snapshots bodies from older roles, old candidates, failed
feature implementations, models or references. Current generic delivered code is
the starting point; do not browse unrelated /tmp source copies. Filesystem access
is not hermetic, so any additional current-source reads are disclosed at review;
delivery alone does not prove consumption or compliance.

The real development Agent remains GLM5.3/ProjectAgents/observe-only with no API
cap, request_timeout=None, idle_abort_frac=0, memory_abort_frac=.92, CUDA hidden.
Accepted startup HTTP reuse is used in ordinary development only; tests start
with flags unset. Do not modify these settings or force provider failures. Only
terminal review of actual commands, all output edit chains, complete tests and
native evidence can support later exact selective application and NEW ordinary
use. Source b1fc198 and production stay frozen. Goal remains PAUSED; do not call
Goal tools. Closing this batch does not complete the overall framework.
