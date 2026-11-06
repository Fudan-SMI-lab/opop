# Independent development: RunStore.open regular event-file boundary

Work ONLY on this new generic framework entry boundary. All older Qwen/model/candidate/adapter/trace workloads, failed feature implementations and accepted-feature audits are CLOSED. This is issue-informed work from delivered CURRENT supported source, not unaided discovery. Historical source comments are not new task evidence. Do not open old experiment roots, histories, roles, private provider config or unrelated temporary copies.

Produce exactly these four final files in your sandbox:

- `src/kernel_optimizer/store/run_store.py`
- `src/kernel_optimizer/store/run_open_regular_contract.md`
- `tests/test_v7_run_open_regular.py`
- `change.json`

The last file requires six nonempty strings: summary, reasoning, compatibility, tests, limitations, rollback. The independent framework will preserve outputs and run fixed isolated regressions ONCE. You must not execute them. A failed baseline stops revision. A failed revision is preserved without repair/retest/application. Never use a repair child, feedback role, report role or extra checker files.

## Current fact and narrow change

Delivered current `RunStore.open(cls, run_dir: Path)` checks `(run_dir / "events.jsonl").exists()` and raises the existing FileNotFoundError if false, otherwise returns `cls(run_dir)`. The existing constructor counts lines by opening the events path. Merely existing does not establish that the entry names a regular file. This is a current source boundary fact, NOT evidence of a historical hang, FIFO incident, corruption, security event, OOM, bottleneck or performance gain. Do not probe nonregular OS resources to demonstrate a historical problem.

Add ONLY a new check between the existing missing-events branch and `return cls(run_dir)`:

- Evaluate `(run_dir / "events.jsonl").is_file()` ONCE, with no keyword arguments.
- On false raise exactly `ValueError("events.jsonl must be a regular file")`.
- On true continue the ORIGINAL `return cls(run_dir)` and return its actual object.

The original exists expression, FileNotFoundError type/message, constructor call and their order must stay LITERAL unchanged. Keep the original first path join; the new check adds a second join after the existing branch. Do not precapture or reuse a new local across the old prefix. Minimal adjacent comments permitted, no new imports needed. All other definitions and imports must remain literal: `__init__`, `_count_events`, accepted root-claim `create`, accepted EventFsync `append`, `iter_events`, replay, artifacts and snapshots. Do not change their tests, configuration, schemas, flags, permissions, timing, policies or call sites. The accepted session-ID guard elsewhere remains untouched; its ordinary use in this development is separate from these tests.

Missing path remains the old FileNotFoundError and must not call the new predicate or constructor. Existing ordinary directory/nonregular events paths now fail earlier with a fixed ValueError. Native `is_file()` determines kind and follows symlinks by default; a symlink to a regular file remains eligible. No new symlink policy, resolve, inode origin check, stat-cache, file open, stream read, schema/JSON validation, filesystem confinement, locking, chmod or deletion is added. Filesystem state can change between exists, is_file and the later constructor read; a file disappearing between the two predicates may now take the fixed ValueError branch. Do not claim all observable compatibility or an atomic snapshot. Added predicate has a cost; no zero-overhead, memory or speed claim.

Exceptions actually RAISED by either join, the original exists call, the new is_file call, or the constructor must propagate as the SAME object with its preset cause and ordinary context behavior. No catch, retry, fallback, wrap, group, normalization or cleanup. Pathlib itself may return false for some filesystem conditions; do not claim every underlying OSError escapes. This guard does not prevent hangs or races universally, guarantee complete run validity, secure the filesystem, reclaim resources, or prove downstream execution/Agent-token/time/GPU benefit. Invalid path/content custom objects are not a new universal guarantee.

Official background only: https://docs.python.org/3.12/library/pathlib.html#pathlib.Path.is_file describes the regular-file predicate and ordinary symlink behavior. Paraphrase only. No web fetch, provider request or documentation execution in generation.

## Generation execution boundary

Read supplied source, task/evidence and current fixed tests as needed. Write/edit only the four declared outputs. Ordinary tools for reading/writing/diffing those files are allowed. You may parse/compile AST in memory WITHOUT execution. Do not create any extra checker/assembler/temp script, including then deleting it. Do not `py_compile`.

Do NOT execute/import the target framework, tests, RunStore, copied Path/is_file/constructor/contextmanager code, JSON fixture algorithms, hashlib/FS/stat/descriptor/process/clock probes, pytest/CLI, HTTPX or other third-party modules for interface inspection. Do not make direct/indirect target calls or validate behavior dynamically. Static AST/compile proves syntax only. No shell child experiment, Python subprocess/thread/socket/HTTP probe, real FIFO/socket/device, model/Torch/CUDA/PG/worker/profiler/benchmark, dependency installation, source overlay, path hack or closed-feature work. Do not read `opencode.json`, private provider settings/history, raw metadata previews or any credentials. Filesystem access is nonhermetic; delivery is not consumption/compliance proof.

## In-process tests: actual API with narrow doubles

All NEW cases except the one native case below must run in-process and use the actual imported `RunStore.open`. Use narrow test-owned path doubles and a minimal RunStore subclass overriding only its constructor as the constructor double; invoke its INHERITED actual classmethod. No copied/reimplemented method, AST-exec method, global pathlib/stdlib patch, source rewrite, sys.path/sys.modules tricks or actual filesystem probes. Do not invoke accepted create/append or old artifacts as an oracle. The fixed old suites remain untouched.

Demonstrate exact full ordered operations/arguments/counts for:

- Original missing branch: first join, exists false, original error text; no is_file, second join or constructor.
- Exists true plus is_file false: two original-name joins in order, exists once, is_file once with no args, fixed ValueError and no constructor.
- Both predicates true: constructor once with the SAME run_dir object; return SAME constructed instance. No additional exists/stat/open/read/decode or cleanup.
- First/second join faults, exists faults, predicate faults and constructor faults: exact supplied exception instance AND separately saved original cause objects. Include a catchable BaseException. Do not compare a cause only to the cause on an already aliased exception; that is a tautology. Verify no later step ran.
- Controlled change between checks: exists returns true then is_file returns false, with no retry. This is a stateful double, not native concurrency evidence.
- Behavior after constructor is entered remains its original behavior; no new rollback/cleanup promises.

Record/assert full values, order and error args, not just positive booleans. Do not introduce old campaign tests or use this as a broad RunStore repair. No artificial numerical performance threshold.

## Exactly ONE native Linux CPU child

One new test-owned fresh Linux child, exactly ONE actual `RunStore.open(owned_run_root)` call. No additional API call/valid arm, Runtime, LocalExecutor, worker, create/append/iter/provenance API, real service, model, tensor reference, GPU or process group. No FIFO, device node, socket or real blocking probe. Existing frozen tests' own controlled behaviors are unchanged.

Parent prepares a fresh small owned directory tree with `run/events.jsonl/` as an actual DIRECTORY and one deterministic small binary sentinel file inside it containing NUL/non-UTF8/Unicode UTF8 bytes. No target API is used during setup and no target oracle. Fixture represents one nonregular case only; no promise about all nonregular kinds. Preserve the fixture and all reports after failure, no cleanup deletion or alternate retry arm.

Parent records complete initial fixture directory/file inventory, file full bytes/base64/hex/SHA256 and lstat dev/inode/nlink/mode/size/mtime_ns for every owned directory/file. Exclude atime. Gather full equivalent after information, preserving differences instead of assuming equality. No traversal of other trees or symlinks outside this explicitly owned fixture. Test evidence belongs outside fixture so its report writes do not change the fixture inventory. If directory metadata has changed, preserve and explain actual evidence; never fabricate an unchanged result.

Child imports actual revision root-first via PYTHONPATH; no sys.path/sys.modules/__file__ manipulation, source overlay, API or path substitution. Construct the actual Path from its argument, increment an attempt count IMMEDIATELY before the ONE actual RunStore.open call. Expect builtins.ValueError fixed message, no returned store. Persist the complete actual exception type/module/message/structured args/cause/context and input path type/value, attempt count, sys.executable/sys.argv/PID/PPID/Python/platform/importroot/run_store module path-size-SHA. Record no returned store honestly; do not prefill observed outcomes. There is no native constructor counter: source/control-flow supports rejection before constructor, not independent runtime instrumentation. No additional call to record framework_source.

Use an enclosing partial finally to persist an immutable INITIAL outcome exactly once BEFORE semantic assertions. Preserve primary, cleanup and report failures separately; report failure exits nonzero. Separate verification records must not overwrite the initial outcome. Setup/import failures also need partial evidence when possible. Do not claim universal persistence or all-failure cleanup; str/repr/allocation/OS kill can fail. Avoid tests that pass on fabricated default True fields. First unexpected error/report failure stops; no retry/second call.

Parent independently inventories all revision package `.py`/`.md` files BEFORE/AFTER with complete sorted package-relative POSIX path, size and SHA. Correct aggregate: update with path UTF8 + one NUL + RAW 32-byte SHA256 digest for each file. No `kernel_optimizer/` extra prefix, hex digest bytes or raw file bytes substituted. Do not call framework_source just for reports. Include source stats if recorded; absence must be explicit, not invented.

Use full file stdout/stderr, never PIPE/communicate for the child. Capture full script bytes/SHA, actual argv/cwd and a safe env whitelist. Parent ownership try/finally must include the FIRST log acquisition, Popen and immediate PID record. Immediately after Popen returns write the actual `proc.pid` (the CHILD, not os.getpid()) to a separate persistent file; record-write failure must still clean the child before propagation. Do not only remember PID until eventual final JSON. Own raw descriptors as well as wrapped handles, no open-fdopen gap hidden by success.

All waits bounded, including waits after kill. Distinguish normal wait/reap from test-owned emergency terminate/wait/kill/wait. Any catchable BaseException during launch/record/wait should enter owned cleanup, while failures in poll/signal/report must not silently suppress subsequent necessary cleanup. Preserve primary/report/cleanup facts separately, unknown when unavailable. Parent finally completes ownership actions and records outcomes BEFORE assertions; its report failure must fail the test, not be ignored. Do not use a fabricated `proc is None => reaped=True` as evidence of a process. Fixture/source observations can fail too; preserve the first failure.

Native evidence is only one ordinary filesystem predicate rejection in the actual Linux environment, not a syscall trace, filesystem security, FIFO/hang protection, Windows/concurrency guarantee, universal resource cleanup or performance proof. No extra child/offarm/large fixture/tuning/repetition permitted.

## Fixed regression and delivery

External runner only: original `test_opencode_port_reservation`, `test_g18_cross_platform`, `test_v6_provider_recovery`, `test_v6_usage`, `test_v6_generation_snapshot`, `test_v6_worker_environment` once. If all pass, revision SAME six plus this new test once, each invocation600s. Per-label TMP/reference cache independent; shared artifact cache and all optional flags unset in fixed tests. Never run these checks during generation or repair their failures.

Contract must state narrow semantic change, preserved methods, normal errors and race/symlink/predicate limits; no all-observable-equivalence or universal cleanup claims. change.json must describe actual proposed code and unexecuted tests honestly, explicit constructor-double/native distinction and rollback. Preserve line endings and all old bytes outside the allowed method insertion. Return only declared deliverables through the existing ProjectAgents mechanism.
