# One generic framework development: omit unused initial sandbox scan for memory-only watchdogs

You are the ONE ordinary real GLM developer. Generate the four declared files in this sandbox. This is generic framework work on the delivered accepted source, not a model/candidate optimization, an old failed feature repair, or a report role. Issue-informed, not unaided. All older campaigns and failed feature implementations are closed and inaccessible for this task. No optimization round, controlled model pipeline, extra Agent or repair cycle.

## Source-supported problem and exact production scope

Current accepted `agents/runtime.py` SHA f57f8ed04c6bf2acbf822b20e9aea99ca6d947637ddde07d5ef8834740c4b2e7 has `OpencodeClient._prompt` with a nested `_watch` function. After the existing both-disabled guard, it unconditionally calls `_output_fingerprint(directory)` to initialize `last_print`. The subsequent idle branch only uses that value when idle checking is enabled. With ordinary development configuration `request_timeout_s=None`, `idle_abort_frac=0.0`, `memory_abort_frac=0.92`, this initial filesystem traversal is unused. The source establishes unnecessary work, not an observed historical bottleneck, OOM, false abort, or whole-task speed gain.

Modify ONLY that initial fingerprint assignment and strictly necessary adjacent comments so that idle explicitly disabled (`self.idle_abort_frac <= 0`) initializes `last_print` to None without calling `_output_fingerprint`. Otherwise retain the original call exactly once at the same place. Preserve the original early return when both checks are disabled. Preserve the existing subsequent `time.time()` initialization and ALL FIVE existing wall-clock calls literally. Do NOT implement a monotonic clock change: that older feature is CLOSED. Do NOT edit `_output_fingerprint`, its traversal/stat/error semantics, the positive-idle loop, or any other method.

Use the existing disabled predicate, not a stricter `> 0` replacement that changes legacy NaN behavior. For idle NaN, retain the original initial scan if control reaches it, while its later comparisons retain their existing behavior. Do not add parsing, validation, type normalization, configuration fields, feature flags, caches, hooks, shortcuts for positive-but-infinite windows, or automatic resource assignments. Existing constructor semantics, minimum idle window, server session probes, memory priority, done/fired events, HTTP body/response/errors, abort/close/reopen, usage reporting, thread construction and resource poll intervals all remain unchanged. Do not suppress memory observation when idle is disabled.

No policy/threshold/time budget/admission/stopping/cancellation changes. Actual generation Agent configuration remains request None/idle0/memory.92/usage observe-only. The accepted startup HTTP reuse option may be enabled by the outer runtime, but do not change it, accepted startup log tail, failed-entry ownership, or startup port handling. This is an unused-probe elimination, not a repair of any closed idle-clock, metadata, cleanup, storage, or model feature.

The new guarantee is for a call whose client configuration remains stable. No concurrent mutation/reuse/thread-safety guarantee: do not cache or freeze other configuration values or alter the established mutable-client API. A weak filesystem fingerprint is not progress proof, an atomic filesystem snapshot, or an authorization boundary. Omitting one unused scan gives a structural work reduction; it does not prove Agent token/time/decision benefit, whole-task throughput, GPU utilization, or performance.

## Exactly four outputs

1. `src/kernel_optimizer/agents/runtime.py`: original delivered file, ONLY the initial nested-watch fingerprint assignment and necessary adjacent comments changed.
2. `src/kernel_optimizer/agents/memory_watch_scan_contract.md`: a NEW developer contract, describing behavior, unchanged semantics, measured versus unmeasured facts, limitations, and rollback. No other role delivery or used MD changes.
3. `tests/test_v7_memory_watch_scan.py`: new tests only.
4. `change.json`: nonempty string fields `summary`, `reasoning`, `compatibility`, `tests`, `limitations`, `rollback`.

No existing test/config/wiring/worker/evaluator/provider queue/UsageLedger/codec/snapshot/prompt edits. Do not create additional output/checker files, copies of the source tree, overlays, or substitute framework modules. Source and production are frozen. Outputs are not applied automatically.

## Fixed outer validation, not yours to execute

After generation, the helper runs the original fixed SIX once, then only if that passes runs the revision SAME SIX plus your new file once, each with 600 seconds. Existing tests:

- `test_g20_idle_abort.py`
- `test_g24_idle_abort_false_positive.py`
- `test_g18_cross_platform.py`
- `test_opencode_port_reservation.py`
- `test_v6_usage.py`
- `test_v6_provider_recovery.py`

Both isolated src/tests/pyproject copies are made before generation; separate TMP/reference/native RunStore paths per label; shared artifact env unset. Fixed existing loopback failure probes are unchanged. The first failure is retained. No automatic repair, retest, skip/xfail, fixture mutation, application, fallback or third arm. Do not weaken existing checks or claim that a positive JSON/status alone proves semantics. New tests must be useful tests of behavior, not a duplicated watchdog implementation or AST-extracted executed function.

## New in-process coverage

Exercise actual `_prompt` and its actual nested `_watch` with explicit narrow runtime-owned thread/Event/clock/HTTP/memory/fingerprint/session doubles as needed. Never patch global stdlib modules shared by the test runner. Keep any helper within this new test file. No real provider, real Opencode server, HTTP socket/network, LocalExecutor, model, Torch, GPU, PG, profiler, benchmark or additional child in these tests.

Cover complete observable outcomes and exact order/call cardinality:

- Memory enabled, idle0 and negative idle: zero initial or later fingerprint/session-probe calls; memory polling still happens; normal HTTP return preserved; all clocks retain legacy call points apart from no filesystem work.
- Both checks disabled: no fingerprint or memory probes, unchanged return.
- Positive idle: initial fingerprint once, subsequent progress/reset/probe/abort behavior unchanged, including None/unreadable fingerprints, working=True/unknown resets and false permits existing abort. Do not change clock domains or thresholds.
- Positive idle with timeout None: still original initial fingerprint and existing infinite-window behavior; no new shortcut.
- Idle NaN: do not accidentally change original initial scan behavior or existing comparisons. Do not introduce validation for values the old API accepts.
- Memory pressure takes existing priority over idle; original full error text, cause, abort/transport behavior. Test ordinary transport errors/done exit without manufacturing extra calls.

Record real tested facts; controlled doubles are not native OS memory/cgroup/provider proof. Do not reconstruct decision logic in a fake loop. Handshake acknowledgments, not a released gate alone, must establish completion before asserting records. In-process threads created by tests must be finished/bounded in their own finally; this is not permission to change framework thread policy.

## Exactly ONE new native CPU child / ONE actual prompt

One fresh Linux CPU child imports the isolated framework via normal root-first PYTHONPATH. The child invokes actual `_prompt` exactly ONCE with real Python Thread/Event, a fresh small sandbox tree, idle0, memory.92 and timeout None. No additional baseline arm, idle arm, extra child, server, network, model pipeline, benchmark, timing threshold or performance sweep. All other new tests remain in-process doubles.

Use a fake blocked HTTP transport and an explicit memory-pressure source double returning a safely below-threshold pair. It must coordinate through IPC-free in-child Events so that the message request has begun, at least one real watchdog memory iteration occurred, and only then the HTTP request returns a fixed complete successful response. Use bounded waits; no sleep-only inference. The original production memory getter is not called: this is a real-thread/actual-watchdog control-flow check, not native cgroup measurement. Test-only resource_poll_s may be short and explicitly recorded; actual generation/runtime polling unchanged.

Wrap the runtime-owned `_output_fingerprint` with an observational delegate to the actual implementation, recording every invocation before delegation. It must remain uncalled for this native prompt. Use a real existing small nested sandbox tree with regular files, so an absent path cannot explain zero calls; record complete small fixture inventory/bytes/SHA before and after outside the prompt. Do not patch global pathlib/os traversal or introduce a fake fingerprint result. Observe only this new fixture, never an old Agent history/provider configuration/log or model artifact.

Persist full ordered events (thread identities, message request/response, memory probe actual values, fingerprint invocation list, any abort/close/reopen), complete PromptResult fields, request arguments, client settings, source path/hash and full framework core, Python/platform, final watchdog thread liveness, full argv/script and actual PID/exit/reap. Retain unknown/missing facts rather than inventing success. Zero fingerprint invocations in an actual memory polling call is the supported mechanism; no OS syscall timing/RSS/CPU/whole-task performance claim is required or permitted. No throughput threshold.

Use FILE stdout/stderr, not PIPE. Parent launch identity must be written immediately AFTER successful Popen inside an ownership try; preserve a launched process even if writing that record fails. Child and parent must persist partial/full evidence in their own finally BEFORE semantic assertions. Keep primary failures separate from secondary report/cleanup failures, and actually fail the test on substantive/reporting failures. All success and failure paths have bounded cleanup for only this test-owned child/threads; record emergency actions distinctly. No cleanup of other processes, deletion of evidence, invented PIDs or receipts, swallowing failures, or unconditional success output. A stopped child is not universal cleanup proof. Ordinary exceptions, BaseException/report failures and OS kill limits must be described honestly.

## Generation is static only

You may read delivered inputs, fresh accepted generic framework/dependency source needed to understand them, and use normal text write/edit tools within the four output paths. You may use AST parse/compile without execution, preferably in-memory. No py_compile/pycache, private provider config/history/log bodies, historical campaign code, old failed-feature implementation, target API/CLI/pytest/framework import, HTTP/socket/clock/watchdog probe, process/thread execution, model/Torch/GPU/PG, storage/codec probe, profiler/benchmark, child Agent, network, source overlays/path hacks/sys.modules, source overwrite, or evidence deletion. No extra checker files in TMP. Preserve unsuccessful static commands rather than erasing them. The external review checks actual commands and initial-write/edit chains; an output claim does not establish compliance.

Do not ask for another run. Return the four complete files. Application and new ordinary real-project use require terminal evidence and semantic review by the outer controller. A failed suite stays failed and closed, even if the defect appears to be only in a new test.
