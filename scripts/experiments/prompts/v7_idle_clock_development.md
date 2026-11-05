# One generic Agent idle-interval clock change

You are the SAME real GLM framework developer, using existing ProjectAgents/tools with observe-only usage. Produce four requested outputs. This is new elapsed-clock correctness in the existing Agent watchdog, not a new stopping policy, retry loop, performance campaign or repair of any closed candidate, worker, storage, SQLite, trace or lifecycle feature.

Read delivered current source/tests/task/evidence. Source historical comments are not evidence that a wall-clock adjustment actually caused any earlier incident; do not read past runs, private provider config/history, prior generated features or old results. The accepted startup-log-tail implementation in current source stays unchanged. Do not treat a directory listing or metadata delivery as full semantic consumption.

Generation is STATIC ONLY. Text reading/writing and AST parsing/compile without execution are allowed. No target API/CLI/pytest, clock/watchdog/dynamic-import probes, worker/model/Torch/GPU/PG/profiler/benchmark, subprocess test execution, network, nested Agents, path overlays/sys.path/sys.modules, private provider-config/history, source/production overwrites or evidence deletion. Do not use py_compile. Keep generated code, static checker files and scratch output within the allowed output paths; prefer in-memory static AST review over writing extra scripts. The outer controller runs the first fixed validation once, with no repair/retest on failure.

## Supported source and objective

`agents/runtime.py`, nested `OpencodeClient._prompt._watch`, uses `time.time()` for last_change initialization, progress reset, elapsed comparison, reset after a working/unknown session probe, and idle-minute diagnostics. Calendar-time adjustments can affect those local duration differences. This is a source-level vulnerability to clock jumps, not a demonstrated historical false abort, hang or resource cost. The supplied official Python3.12 time documentation paraphrase states that time.monotonic is unaffected by system-clock updates, has an unspecified reference point, and is useful for differences only. No documentation fetch or system-clock manipulation during generation.

Use one monotonic time domain consistently for those existing local idle interval values and their diagnostic duration. Preserve existing points at which the clock is read, the resets, branches and comparison operators. Change only the five existing idle clock calls plus strictly necessary explanatory comments; do not refactor the watchdog, add caching, timestamps, instrumentation, new imports unless necessary, or any public API. All other runtime source bytes must stay unchanged, including the accepted startup log tail call and import.

## Compatibility and explicit limits

The configured idle fraction, derived minimum60s window, request_timeout=None/infinite window, memory threshold, resource polling interval, fingerprint and session-probe semantics, done/fired events, thread creation/daemon behavior, transport abort/close/reopen, exceptions and error-message templates stay unchanged. Fingerprint change resets the existing window. A silent filesystem is insufficient: only the existing explicit not-working probe permits idle abort. True or unknown resets the existing window exactly as before. Preserve memory-priority ordering, no-directory/unreadable fingerprint handling, and disabled path behavior. Do not repair unrelated legacy semantics such as whether an unknown fingerprint resets a window.

No new cap or stopping/admission rule. This development Agent keeps existing request_timeout=None, idle_abort_frac=0, memory_abort_frac=0.92 and observe-only usage. Do not change that config to exercise the feature on the real Agent. Any enabled idle guard is exercised only against test fixtures/doubles. No real provider call is aborted or resumed by tests.

Do not replace calendar-time event timestamps, provider Retry-After/Date handling, persisted schedules, model timing, worker timeouts, quality/noise/precision/coverage policy, filesystem mtimes, or any other clocks. Do not compare monotonic absolute values across processes or claim UTC meaning. Monotonic does not prove hard-real-time deadlines, thread scheduling fairness, suspend behavior across every OS, watchdog join/cleanup guarantees or throughput improvement. Guard output elapsed values may correctly differ from the old implementation when wall time changes; formatting and rule logic do not.

## Four allowed outputs

1. `src/kernel_optimizer/agents/runtime.py`: only the five local idle-clock call sites in `_watch` and necessary comments.
2. `src/kernel_optimizer/agents/idle_clock_contract.md`: new developer-only scope/clock/policy/limits/rollback contract.
3. `tests/test_v7_idle_clock.py`: new tests, no existing test modifications.
4. `change.json`: nonempty summary, reasoning, compatibility, tests, limitations, rollback strings. Do not claim tests have executed during generation.

No config/worker/evaluator/UsageLedger/provider queue/used-contract/snapshot/other-Agent changes. Keep all historical failed features closed and unapplied.

## Fixed outer validation

Original SIX files once; if they pass, revision same SIX plus new once; each stage600s. Fixed files: test_g20_idle_abort.py, test_g24_idle_abort_false_positive.py, test_g18_cross_platform.py, test_opencode_port_reservation.py, test_v6_usage.py, test_v6_provider_recovery.py. Copies and per-stage TMP/reference/CAS are isolated. Existing fixed tests include their pre-existing loopback port9 failure probes; do not change them or add a real server/provider. No separate reruns, no application on failure, no dependency changes.

### Controlled in-process cases

Drive the actual `_prompt` and its actual nested watchdog via appropriate thread/event/HTTP/clock doubles; never reimplement or AST-extract-and-exec a duplicate decision loop. A thread factory may capture the actual target for deterministic controlled execution. Avoid globally replacing the stdlib time/threading module used by the test runner; use narrow module-owned stand-ins and restore them.

Independently control wall and monotonic clocks. Demonstrate that a forward wall jump cannot trigger a premature idle probe/abort, and a backward jump cannot postpone an otherwise due existing decision. Test exact boundary, progress reset, True/None probe reset, no-directory/unreadable behavior, disabled guards, infinite idle window, memory-priority abort, done cancellation, normal result and transport exception branches. Assert actual call order/cardinality, which requests occurred, full error/result values, transport close/reopen and elapsed diagnostic value, not only helper returns or positive flags. Ordinary no-jump cases must preserve existing behavior. Do not add a new hard deadline, alter global host clock, sleep for the real60s floor, or create extra child processes.

Faults and clocks are explicit doubles. Failed/unknown clocks are not grounds for inventing a new watchdog recovery policy. Keep source diff visibly confined to declared clock sites. Do not assert brittle total timing or force a positive performance gain.

### Exactly ONE new native CPU child

One fresh Python child, one actual `OpencodeClient._prompt` invocation with its real Python watchdog Thread/Event synchronization, a fresh small generic sandbox and blocked HTTP transport DOUBLE. No socket/network/server/provider/model/worker/GPU/PG or extra child/prompt/benchmark arm. Use existing test interpreter/root-first environment; do not prepend the package subdirectory or import overlays. Actual imported runtime file SHA and framework core must be persisted.

Use synchronized test-owned clock/fingerprint/HTTP stand-ins to execute one bounded scenario: the unchanged fingerprint is initially below its existing elapsed threshold despite a forward wall-clock jump; advance the monotonic test clock to the due threshold while the wall clock moves backward; let the existing explicit not-working probe permit the normal idle-abort path and unblock the fake transport. Do not modify real OS clock. Handshake barriers/Events and recorded observations must establish ordering, not sleep-only timing assumptions. No need to measure speed. Other combinations belong to in-process deterministic tests.

Record complete ordered clock calls/values, poll/probe/request/abort/close events, full prompt result or expected AgentCallError, actual watchdog thread identity and final liveness, current source/core identity, child argv/script/fullscriptSHA/startedPID/exit/reaping/full FILE stdoutstderr/Python-platform versions. Distinguish real Thread/Event execution from fake clock/network/provider behavior. A completed instrumented scenario is not provider cancellation or general resource-gain proof.

Persist each available phase before assertions. Launch PID recording must be inside the ownership try. Both child and parent must attempt partial evidence persistence in finally; keep original exceptions plus separate cleanup/report errors. Use file logs rather than PIPE, bounded waits and bounded test-owned-child termination/reaping on every exceptional path; never terminate another process. Do not invent missing PID/result facts, suppress evidence errors, or add a replacement child if one fails. Store full event sequences and outcomes before semantic checks. Explicitly report limits if filesystem/kill/thread failures prevent proof. No further experiments beyond the declared fixed suite and one child.

The outer controller reviews all generated commands, initial writes/edits, immutable input consumption, complete tests/native evidence and failure chains. Passing tests alone is not semantic acceptance. Return the four requested files; do not run them or apply them.
