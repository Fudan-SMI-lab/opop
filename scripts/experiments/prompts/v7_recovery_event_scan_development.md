# Explicit selective-retention event reading for existing recovery

You are the same ordinary framework developer Agent, using the supplied current source and tests. Produce one isolated generic implementation. Do not modify a closed implementation, workload, candidate, adapter, trace or prior failure. You have no such material supplied. This is issue-informed development, not an unaided claim.

The supported `RunStore.iter_events()` parses the whole event log into an in-memory list. `project.recovery.resume_generation()` then uses only PROJECT_AGENT_STARTED and PROJECT_AGENT_FINISHED records. Every other full Event and payload remains live in the list for the recovery call. Introduce an explicit optional read path that still reads and parses ALL records but retains only those two event types for this consumer. Preserve the full on-disk log and all original recovery behavior. This is a host-memory change, not a workload algorithm or an event-log pruning/summary mechanism.

## Outputs and edit boundary

Return exactly these five complete UTF-8 files, at these paths:

1. `src/kernel_optimizer/store/run_store.py`
2. `src/kernel_optimizer/project/recovery.py`
3. `src/kernel_optimizer/store/recovery_event_scan_contract.md`
4. `tests/test_v7_recovery_event_scan.py`
5. `change.json`

The last JSON contains nonempty string fields summary, reasoning, compatibility, tests, limitations, rollback. Code and tests must support the assertions in it. Do not edit existing tests, config, agents, workflow, provider queue, snapshots, worker, evaluation, materialization or used prompts/contracts. Add the new contract for developers only; do not deliver anything to another role. Preserve existing RunStore.iter_events, replay, append, sequence assignment, locking and artifact behavior. Do not start any Agent yourself.

## New public read-only API

Add `RunStore.select_events(event_types)` returning a list of complete `Event` records in original file order. `event_types` is an explicit nonempty exact built-in tuple of unique nonempty exact built-in str values; reject unsupported selector types and duplicate/empty values before opening the log. No predicate, regex, expression, implicit expansion, count cap, top-k, pagination, index, cache or arbitrary alternate path. Do not normalize event names. This public API never reads environment settings.

For supported selectors, use the same file path, UTF-8 handling, text iteration, blank-line handling, JSON interpretation and Event field accesses as the current iter_events. Parse every nonblank line and construct/check the same Event fields even for records whose type is not selected. In particular, malformed JSON, invalid UTF-8, a non-object record or missing required fields in an excluded record must still fail; no skipped validation, early stop or partial success. Do not add a stricter event schema: existing payloads and seq/ts/type values must retain their interpretation, including legacy JSON nonfinite acceptance, nested null/empty/absent distinctions and types not normally emitted by append. JSON can give a type field that is a list or dict: it must not become a new unhashable-membership exception where legacy string comparisons simply did not match. Retain full records of selected types with all fields/values/order/duplicates intact. Missing-file behavior stays an empty list, as in the existing reader. Do not write or repair the file. Return no partial list on failure.

The scan must not first create the full list, read the entire file into a bytes/string buffer, mmap it or parse excluded records into a retained index. Memory may scale with all selected payloads, the largest individual line/decoded record and normal text buffering; no constant-memory claim. Do not change append concurrency or promise an immutable file snapshot: as with the existing path, concurrent edits/appends are not isolated. No sidecar, cache, re-read, checkpoint or history migration.

## Opt-in integration in the SAME recovery entry

Owned runtime option `KERNEL_OPT_RECOVERY_EVENT_SCAN`: unset or exact `0` uses the old iter_events path; exact `1` uses select_events with the two exact types above; any other value is an explicit ValueError. Read this option once per resume_generation call, after its existing sandbox-directory guard and before reading the log, provider work or creating trial/output artifacts. Do not mutate os.environ or add it to config/Agent inputs. The store API is usable independently of the option.

Keep all downstream recovery code and decisions unchanged: first and last matching start semantics, original role/session selection, optimizer-finished guard across all matching records, stale-parent/discovery errors, candidate prior-selection matching and first-start seq cutoff, configured prompts, continuation of the same session, output validation and saved metadata. All selected events are retained until the existing consumer finishes, so later comparisons see the same records. Do not change recovery authorization, automatically resume any run, retry workers, launch a new helper Agent, alter quality/coverage/timing/noise/precision/policy/acceptance, or return success for an invalid or completed session. No new recovery/scheduler algorithm. The feature must not cause skipped/repeated provider, workload or evaluation calls.

## Tests: one fixed CPU suite, no repair loop

The outer helper runs the six unchanged supplied files once on the original tree. Only if that passes, it runs those same six plus your new file once on the isolated revision. No later repair/retest/application is automatic. You must not invoke pytest, CLI, worker, target API or dynamic probes during generation. Read the delivered fixture interfaces and source; do not invent a fake success or change old expectations.

Your new file should exercise:

- Public API equality to the original reader followed by exact type selection, with full structures and retained ordering, duplicate records, empty/missing files, blank lines, Unicode and a valid unterminated final line. Selector validation is separate from record validation.
- Excluded malformed or missing-field records, invalid UTF-8, unusual JSON field types, and errors after the last selected event. Compare actual exception classes against the old reader, without claiming identical stack locations. No hidden truncation, fallback or early success.
- Structural one-pass reading of the complete log, including excluded records, with no whole-file read or hidden full-list construction. Label wrappers/counters as doubles; do not treat a counter of an outer helper call as a count of underlying reads or decoded records. Do not count your own post-test verification as an operation performed by the implementation.
- Default-off, exact option validation before log/provider/trial activity, and enabled actual resume_generation entry behavior. Use fresh controlled fixtures and clearly labelled Runtime/ProjectAgents/evaluation doubles; exercise optimizer same-session continuation, completed optimizer refusal, and selection/candidate semantics including first/last start and prior-selection cutoff. Persist full relevant inputs, returned/saved metadata and recorded provider/evaluation call arguments, not only booleans. Normalize only random trial identifiers for explicit comparison; preserve all semantic values. Do not contact the real provider or resume a historical session in these tests.

Include ONE fixed Linux CPU storage-memory fixture: one approximately 64 MiB valid events.jsonl, with large unrelated payloads and a small set of complete selected records. Build it once outside the measured children using bounded construction. Persist exact size/SHA and generation specification. Execute exactly two fresh subprocesses, one legacy full read plus the same final type selection, one the new public select_events. Each child makes one measured API call, with no size sweep, repeated benchmark, tuning or retries. It may use a RunStore created before the timer; record that its constructor scans the log separately, so the measured read-count assertion is not a total-process IO count.

Each child must independently report full selected records, elapsed monotonic time, and Linux `/proc/self/status` VmHWM with the actual units and method. Read VmHWM in the executed child, not from a pytest parent's inherited ru_maxrss or a parent wait4 maximum; record platform/method limitations, imports, process setup and filesystem cache order. Memory and time values are measurements, not passing thresholds. Do not assert that the new path must be faster or use a fixed percentage less memory. Structural checks and exact equality establish correctness separately. The result cannot establish Agent token/time/decision or GPU whole-task benefit.

Save each actual child argv, entry bytes/hash, PID immediately after launch, then exit/status/full stdout and stderr paths and returned metrics in finally BEFORE any semantic assertions. Use file-backed output, bounded waits and cleanup only for owned children. Preserve failed outputs and partial records; no deletion or successful-subprocess retry. Avoid patching the shared subprocess module in a way that suppresses your own evidence children. Retain the source event fixture and exact selected output bytes. Do not read private provider configuration/history, actual old event logs or model data.

## Generation restrictions

During generation only inspect supplied current sources/tests and write the requested outputs. Static AST parsing/compile without execution is allowed. Do not run any framework API, CPU model, profiler, workload, CLI, test, worker, event-log benchmark or target dynamic probe. Do not import the target framework dynamically, change PYTHONPATH/sys.path/sys.modules, create source copies/overlays, touch private provider/auth/history, install packages, access network, run GPU/PG tools, delete evidence or pycache, alter the frozen original/revision/source/production trees, or launch nested Agents. Tests may describe CPU subprocess fixtures for the fixed outer run; you may not run them yourself. No code under test is to be imported or evaluated for a generation-time probe.

Document boundaries honestly: full log still read/parsed, retained matching history can be large, file races remain, no FS isolation or universal recovery safety, CPU measurements may show no benefit, and no GPU or Agent-token benefit is inferred. Rollback is disabling the option and using the unchanged supported source; generated revision remains isolated pending actual review. Do not include a report role or a follow-up integration loop.
