# Explicit event-file synchronization for RunStore.append

You are the one generic framework development Agent. Generate code and a NEW
CPU test; do not execute them. The caller performs one frozen original suite and
one frozen revision suite. First outer failure is preserved: no repair turn,
retry, extra arm or application. All old workload/model/candidate/adapter/trace
campaigns and failed framework features are CLOSED. This is a distinct append
file-synchronization option, not recovery scan, artifact ingestion/export, SQLite
ownership, Runtime shutdown or provenance hash repair.

## Source and narrow behavior

Current store/run_store.py is 8083 bytes, SHA256
3cadf446ba2bab9a50fc746f49161bfddab73847b679d322b0f566f08c655cb1.
RunStore.append holds its existing per-instance lock, creates an Event, serializes
the original JSON line, opens events.jsonl in append UTF-8 mode, writes line plus
newline, exits the file context, increments _seq and returns that Event. File
close normally flushes Python buffers, but there is no explicit file fsync call.
This is a source capability gap, not evidence of historical data loss, OOM,
bottleneck, crash behavior or a measured gain.

Add owned option KERNEL_OPT_EVENT_FSYNC:
- absent or exact string `0`: original append path;
- exact string `1`: explicit file synchronization;
- any other value: ValueError before acquiring the append lock, reading time,
  constructing/serializing the Event, or opening/writing the event file.
Capture once at append entry, including absence. Do not read it again in helpers,
capture at construction, or mutate environment/caller configuration. Do not trim,
normalize, infer budgets or add a configuration field. Ordinary os.environ values
are strings; controlled mapping doubles can also check rejection of nonstrings.

Enabled mode adds precisely f.flush(), then os.fsync(f.fileno()), after the
existing write and inside the existing file context AND append lock. One explicit
flush and one fsync per enabled append, no redundant pre-sync or post-close sync.
The ordinary context close follows fsync. Only after successful context exit do
the existing _seq increment and Event return occur. Default-off makes no extra
explicit flush, fileno or fsync calls; ordinary context-close behavior remains.
Default-off adds parsing overhead and is not literally zero-overhead identity.

Keep original public signature, Event identity/payload aliasing, timestamp call
point, JSON key/order/ensure_ascii=False/default=str behavior, UTF-8/newline, file
mode and opening point, lock scope and sequence arithmetic. All other definitions
including create/open/_count_events/iter_events/replay/artifact methods remain
literal unchanged. create already calls append for RUN_CREATED and therefore
obeys an explicitly enabled option; do not introduce a special bypass or another
callsite change. The option is owned by this process, not an inherited job quota.

Do not catch, suppress, retry, wrap or replace write/flush/fileno/fsync/close or
BaseException failures. Use ordinary existing context-manager error semantics,
including the fact that a later close error may become primary with context.
No new exception grouping, rollback/truncation, directory sync, lock algorithm,
temporary publisher, schema/event, automatic retry, cache or transaction policy.
On failure _seq is not advanced by this method, yet a complete or partial line
may already be observable. A caller retry can duplicate sequence/data; this task
does not repair that existing ambiguity. Do not promise failed append wrote
nothing, completed append is atomically durable, or future reads are snapshots.

Official Python 3.12 API documentation supports flushing a buffered Python file
before os.fsync(file.fileno()):
https://docs.python.org/3.12/library/os.html#os.fsync
This is an API sequence reference supplied by the reviewer, not permission to
run a probe or browse during generation. File fsync does not add directory-entry
sync, a multiprocess lock, atomic append/transaction, universal power-loss or
device-cache durability, sandboxing, or throughput/Agent/GPU whole-task gains.
The operation may block and increase IO latency. OS kill, callback hang, unusual
filesystems/hardware and allocation/reporting failures are not universally solved.

## Exactly four allowed final outputs

1. src/kernel_optimizer/store/run_store.py -- ONLY append option capture/validation
   and the enabled flush/fsync statements, plus necessary private helper/imports.
   Do not refactor existing JSON construction or any other method.
2. src/kernel_optimizer/store/event_fsync_contract.md -- NEW developer contract
   explaining precise success, default-off, error ambiguity, ownership and limits.
3. tests/test_v7_event_fsync.py -- NEW tests only.
4. change.json -- nonempty string fields summary, reasoning, compatibility,
   tests, limitations, rollback; describe actual implementation rather than wishes.

No existing test/config/Agent/wiring/worker/evaluator/UsageLedger/providerqueue/
snapshot/codec/usedMD changes. No frozen source/production writes. Only these
output paths may be written. A delivered source copy to its allowed output is
permitted; no unrelated /tmp copies or extra scratch/checker files. In-memory
AST parsing and compile without execution are allowed, not py_compile/pycache.

## Frozen outer validation

Two small source/tests/pyproject copies are frozen BEFORE generation. Original
runs SIX existing files once; only if it passes does revision run the SAME six
plus your new file once, with 600s per suite:
test_store_replay.py, test_v6_usage.py, test_v6_provider_recovery.py,
test_v6_generation_snapshot.py, test_v6_worker_environment.py,
test_g18_cross_platform.py.
Each label has its own TMP/reference directory, shared artifact cache unset,
and all feature flags initially unset. Existing fixed tests remain literal.
Closed test_agent_schemas and all other failed batches are not repaired/rerun.

## NEW in-process tests

Exercise actual RunStore.append, not a copied loop or AST-extracted execution.
Use small fresh test-owned stores and explicit narrow module-owned doubles to
cover exact syntax, captured value AND captured absence under mid-call mapping
mutation, invalid-before-lock/time/JSON/open, original default-off behavior and
enabled write -> explicit flush -> fileno -> fsync -> context close -> seq/return.
Verify the existing append lock remains held through the new operations. Retain
actual returned Event fields/identity/payload, Unicode/newline/full raw JSON bytes,
default=str handling, and original read/replay behavior. RUN_CREATED is sequence0;
do not silently drop the setup event when predicting sequence numbers.

Cover open/write/flush/fileno/fsync/context-close failures, including explicit
BaseException and combined fsync+close faults. Record exact thrown objects and
cause/context relationships actually produced by ordinary context semantics.
Check no sync after earlier failure, no retry/fallback, unchanged _seq on failure,
and do not invent absence of already-written data. Default-off has zero extra
explicit fsync/flush/fileno calls; context close may itself flush. Count those
different operations separately. Test doubles are not OS syscall, native
concurrency, power-loss or multiplatform proofs. Never patch global os/pathlib/
json/threading modules; substitute only this module's owned binding or explicit
test-owned objects. No sys.path/sys.modules/source overlays.

## Exactly ONE fresh Linux CPU child and ONE enabled native append

Parent creates ONE fresh small RunStore with the flag unset, so original
RUN_CREATED append seq0 occurs once during fixture setup. Save the complete initial
events bytes. The child opens that store normally, enables this option, and makes
EXACTLY ONE actual append with a small fixed event type and nested integer/Unicode
payload. No extra child/arm, third append, retry, model, Torch or LocalExecutor.
Child source imports the actual isolated revision root first normally; no source
or root redirection. Ordinary constructor counting is separate from append.

For native observation replace ONLY run_store's module-owned os binding with a
narrow delegate preserving real os.environ and delegating fsync to the real
os.fsync exactly once. This wrapper records the actual fd, fstat device/inode/
size and entry/return order. Before real fsync, an independently opened read-only
observer reads the small full events file and records bytes/SHA: this verifies
that the Python flush made the line visible before sync. Preserve the actual
result/error; never substitute fsync or SQL/IO results. No global os mutation.
Keep the real file open/write/flush/fileno/context close and actual lock intact.
Record observer ownership/close separately from the append file lifecycle.

Record the actual fsync return before append return, the full returned Event
including observed timestamp and sequence, full final UTF-8 file bytes/SHA/stat,
and full two-event iter_events result after append (one declared read call).
Compare the exact old prefix and new serialized event, not only booleans/hashes.
Native proof is one real file-sync API return on this Linux filesystem; not a
power-cut test, universal durability guarantee, native syscall tracing, RSS or
performance comparison. No artificial failure/retry/native second arm needed.

Capture full argv/script, actual import root/module SHA and full framework core
separately, Python/platform, actual PID immediately in a SEPARATE launch file
INSIDE the process ownership try. Parent may compute source inventory with the
ordinary independent byte algorithm outside append; no extra runtime API call
just to record provenance. Use stdout/stderr FILES, no PIPE deadlock. Save child
and parent partial evidence in their own finally blocks BEFORE semantic assertions.
Retain complete stdout/stderr, actual wait/exit/reaping and missing facts as unknown.
Primary errors and secondary report/cleanup errors remain separately inspectable;
do not let a reporting failure silently replace the primary or fabricate success.
Bounded owned-child termination/reaping only; emergency cleanup distinguished from
normal completion. No extra descendant, network/provider, GPU/PG/profiler or
benchmark, tuning/repetition/positive-gain threshold. No new Tensor references.

## Generation boundary and continuation

Generation is STATIC ONLY: no actual or copied filesystem/hash/contextmanager/
fsync/serialization/process/thread/import probes; no pytest, target API/CLI,
worker/model/Torch/GPU/PG/profiler/benchmark, network or nested Agent. Do not read
provider/auth config (including own sandbox opencode.json), private DB/history,
old role snapshot bodies, old candidates/failed features/model weights/refs or
unrelated /tmp source. Current generic delivered code is the starting point.
No environment/import overlays, source overwrites, deletion or evidence cleanup.
Filesystem access is nonhermetic; extra current-source reads must be reviewable.
Delivery alone is not evidence of consumption, compliance, tokens or an invoice.

Real development remains GLM5.3/ProjectAgents/observe-only, request_timeout=None,
idle_abort_frac=0, memory_abort_frac=.92, CUDA hidden. Accepted HTTP reuse is on
only for ordinary development startup; fixed tests begin with flags unset. New
event option stays UNSET for the development controller. No forced provider fault,
new cap, admission rule, quality/timing/precision/coverage/noise policy change.
Terminal review of commands, complete edit chains, tests and native evidence is
required before exact selective application and NEW ordinary use. Source b1fc198,
all earlier sources, production and closed failures stay frozen. Goal remains
PAUSED; never call Goal tools. Closing this batch does not complete the framework.
