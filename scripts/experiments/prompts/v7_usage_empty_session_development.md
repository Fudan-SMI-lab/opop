# UsageLedger: exact empty-session summary filtering

You are the ONE real GLM framework developer for this fresh generic task. Work only on the delivered current source, these instructions and current generic fixed tests. This is issue-informed work, not unaided discovery. Filesystem access is not hermetic; do not treat availability as permission to read unrelated files. Do not inspect old campaigns, failed feature implementations, private provider/auth/config/history, other sessions, models or reference tensors. No network, dependencies, installs, extra agents or repair child. Ordinary generation uses the existing model, tools and API configuration without new token/time/stopping caps. Do not alter that configuration.

Generation is STATIC ONLY. You may read delivered source and write the four outputs, inspect diffs, and parse/compile Python AST in memory without executing it. Do NOT execute pytest, target APIs, framework imports, copied summary/SQLite/JSON/context-manager algorithms, filesystem or descriptor experiments, clocks, process/thread/lock probes, worker/model/Torch/GPU/PG, profiling or benchmarking. No extra checker files (including temporary scripts), /dev/null experiments, source overlays, sys.path/sys.modules/__file__ hacks, old source copies, evidence deletion, source-baseline writes or automatic application. A source checker is not semantic proof. Tool failures remain evidence; do not disguise them with a later successful pipeline command.

## Exact source change

The delivered `current/src/kernel_optimizer/store/usage.py` has `UsageLedger.summary(self, session: str | None = None)` and currently selects its WHERE clause with `if session`. `observe` stores a supplied string session without excluding the empty string, then calls summary(session). Thus summary("") currently chooses the all-sessions branch. This is a current source fact, not proof of historical incorrect billing, a security incident, resource failure, bottleneck or performance gain.

Change ONLY that dispatch condition to `session is not None`, with a necessary adjacent comment if useful. Preserve both branch tuples exactly: `(" WHERE session=?", (session,))` and `("", ())`. Preserve both existing SQL statement strings, their execution order, fetchall calls, ordinary connection context, aggregation loops, cost math, tokens, return-field order/schema/scope, and ALL other definitions literally. In particular do not change `_connect`, `__init__`, `observe`, `unavailable`, SQLite schema/pragmas/transactions, connection lifetime/closing, configuration, call sites or usage policy. This is an argument-selection boundary, not a connection-management or recovery task.

For the declared ordinary `str | None` input domain:

- Omitted or explicit None still selects all sessions with no WHERE/parameters.
- A nonempty string still selects that exact session with the existing bound parameter.
- The empty string now selects only rows with session == "" in BOTH messages and observations. It is not normalized, replaced, stripped or converted. Preserve the passed object in the parameters tuple; no new validator or unsupported-type guarantee.
- No environment switch, cache, retry, fallback, exception wrapper, new connection, extra query, query rewrite, migration, list streaming, budget, stopping policy or parameter-quality/timing behavior.
- Existing missing/unfinished/cost/token/observation semantics remain exactly the same for the selected rows. Empty selection still has the original zero/None/empty mappings behavior. Provider cost remains an estimate, not an invoice.
- Existing IO/SQLite/JSON/aggregation/context errors propagate normally. Ordinary context exit may mask an earlier error while retaining its context. Do not introduce exception guarantees stronger than the existing control flow.

The behavior for empty session is a deliberate correction; do not claim byte-identical behavior for every input or timestamp. This does not make summaries atomic snapshots, multi-query isolation, security boundaries, durable accounting, a complete ledger, constant-memory queries, RSS bounds or Agent token/time/decision/GPU whole-task improvements. Full fetched rows and parsed tokens remain allocated. No performance comparison is required or authorized.

API background only: https://docs.python.org/3.12/library/sqlite3.html#how-to-use-placeholders-to-bind-values-in-sql-queries describes binding values with `?` placeholders. The existing code already uses this; do not change or probe it during generation. This documentation is not evidence about native concurrency, past errors or measured gains.

## Four outputs only

1. `src/kernel_optimizer/store/usage.py`: only the conditional and necessary adjacent comment.
2. `src/kernel_optimizer/store/usage_empty_session_contract.md`: accurate scope, empty/None/nonempty semantics, error boundaries, compatibility and rollback.
3. `tests/test_v7_usage_empty_session.py`: focused actual-API tests and the ONE native case below.
4. `change.json`: six nonempty string fields `summary`, `reasoning`, `compatibility`, `tests`, `limitations`, `rollback`. Describe proposed validation honestly; you did not run it.

Do not modify any existing test, helper, config, class field, worker, Agent, RunStore, evaluator, provider queue, snapshot infrastructure, codec/reference store, used Markdown, accepted feature or production source. Do not rewrite formatting or unrelated comments. All outputs will be consumed externally; prose is not evidence that a test assertion executed.

## Frozen external validation

The harness freezes two separate small source/test/pyproject copies before your generation. It runs the ORIGINAL six test files once; only if that succeeds, the revision runs the SAME six plus your new test once. Each invocation has a 600-second harness timeout. The fixed files are:

- `test_v6_usage.py`
- `test_v6_provider_recovery.py`
- `test_v6_generation_snapshot.py`
- `test_v6_worker_environment.py`
- `test_g18_cross_platform.py`
- `test_opencode_port_reservation.py`

Per-label TMP/reference caches are fresh; shared artifact env and all feature flags are unset in tests. Existing fixed test process behavior is unchanged and is not permission for new provider probes. First failure is preserved. NO patch/retest, changed fixture after results, third arm, retries, extra subprocess, automated application or repair-until-pass. Do not run any validation yourself.

## In-process tests: actual summary and narrow doubles

All NEW cases other than the single native case must run in-process against the actual imported `UsageLedger.summary`, with narrow instance-owned connection/query/context/row/JSON fault doubles where needed. No real SQLite/FS/process/thread/lock experiments in these cases. Do not copy the summary implementation, AST-execute a rewritten function, patch the global stdlib module, or hack import roots. An instance can be made without invoking the real constructor for these controlled cases. Restore any module-owned proxy binding in finally/fixture teardown. Do not pin unrelated whole-module source bytes as a substitute for behavior.

Cover omitted/explicit None, nonempty and empty session; full exact SQL strings and tuples for BOTH queries, original ordering/once/fetchall counts; accepted string parameter identity; same result field order and complete values; selected versus excluded messages/observations; no rows, all-cost-missing, zero cost, unfinished messages and nested flattened token keys already supplied in rows; full original scope text. Verify that observation filtering follows the same branch as message filtering. Do not introduce normalization or a new schema.

Use controlled faults to verify stop points and identity/cause preservation through the existing context: connection acquisition, first/second execute or fetchall, malformed token JSON and context exit. Include a catchable BaseException and at least one preset explicit cause. For combined body/context-exit faults, record the actual standard context behavior; do not require the earlier exception to stay primary when exit raises. Any claimed identity/order/count proof must be asserted on actual calls, not a positive summary string. This is finite coverage, not every-failure persistence or connection-release proof. Do not close or redesign framework-owned connections.

## Exactly ONE native Linux CPU child

There is ONE new native child and ONE actual `UsageLedger.summary("")` call. No off arm, retry, second API call, extra controller, LocalExecutor, worker, Runtime, provider/network, model/Torch/GPU/PG, Tensor references, profiler or benchmark. All other new tests remain doubles-only as above.

Parent creates ONE fresh small SQLite fixture using stdlib sqlite3 only, not UsageLedger APIs. Use the exact current delivered schema. Populate deterministic owned rows with existing-column types and fixed observed_at values. Example complete fixture (use these values consistently):

- messages session "", id "m0", cost 1.25, tokens JSON `{"input": 2, "cache.read": 3}`, finished 1;
- messages session "", id "m1", cost NULL, tokens JSON `{"input": 5, "reasoning": 7}`, finished 0;
- messages session "other", id "m2", cost 9.5, tokens JSON `{"input": 100}`, finished 1;
- observations session "", status "observed", detail NULL;
- observations session "other", status "unavailable", detail "owned fixture".

Choose explicit fixed numeric observed_at values, not extra time probes. Inspect delivered schema for exact field names and primary keys. Parent setup transaction commits and its test-owned connection closes in its own finally. Save complete schema, all ordered rows and value types, complete database bytes/base64/SHA/size and dev/inode/nlink/mode/mtime, and owned directory inventory before launch and after child exit (exclude atime). Use read-only observation queries after setup/child, close those test-owned observers. Do not inspect an old/shared Agent database or a private usage database. If native SQLite legitimately changes a byte/stat, preserve the actual facts and explain the finite scope; do not invent immutability or alter implementation to force a desired report.

Child uses normal root-first PYTHONPATH supplied by the test environment, imports the actual revision package, constructs `UsageLedger(db_path)` ONCE over the prepared existing schema, then invokes actual `summary("")` exactly ONCE. Constructor behavior is existing setup, not the target call; record it separately. Do not call observe/unavailable/summary(None)/framework_source or substitute `_connect`, SQLite, query rows or API results. Do not touch global sys.path/sys.modules/__file__, create overlays or redirect the package root. No private configuration/provider reads.

Expected complete result has schema_version 1, mode observe_only, messages 2, reported_cost 1.25, messages_without_cost 1, unfinished_messages 1, tokens input 7/cache.read 3/reasoning 7, sessions only the empty id with observed status and None detail, and the exact existing scope string. Derive the expected result independently from these fixed fixture values, not by calling the old or new API in the parent. Preserve dictionary iteration order and all actual value types. Record the real supplied empty string, attempt increment immediately before invocation, returned object/full JSON-safe values, exception type/module/message/args if any, and actual Python/SQLite versions, sys.executable/sys.argv/PID/PPID, imported package root, usage.py byte size/SHA. Input delivery or a declared counter is not independent consumption proof; keep the actual single invocation site visible.

The child must have an enclosing partial-evidence try/finally around imports/setup/API as far as practical. Persist the initial complete outcome BEFORE semantic assertions, with immutable initial record rather than rewriting success/failure away. Report failure must stop success assertions and exit as a failure; it must not silently continue or turn into rc0. Keep primary and evidence-writing errors separate. Missing facts stay unknown. Error stringification/report serialization can themselves fail: do not claim universal guarantees.

Parent saves full child script bytes/SHA, actual launch argv, cwd, relevant safe env and FILE stdout/stderr paths. Own log handles from their first open. Immediately after real Popen returns, persist the PARENT's actual PID in a separate file INSIDE ownership try/finally; record failure must still trigger bounded cleanup of the owned child. Do not use only child self-report as launch proof. On normal completion record actual returncode/wait/reaped status; on any BaseException retain primary plus separately reported cleanup errors. All waits including post-kill waits are bounded. Terminate/kill escalation is test-owned emergency cleanup, not framework behavior proof. Do not invent launch/reap facts when acquisition failed. Keep the initial launch/result outcome intact.

Parent records parent partial report in finally before semantic assertions, closes its own logs, and persists actual FILE stdout/stderr full content/hash/size; do not report only tail or boolean success. Full input DB and source inventories must also survive normal assertion failures. Parent independently computes complete sorted imported revision package `.py`/`.md` relative-path/size/SHA inventory before and after and the established core digest: for EACH package-relative POSIX UTF-8 path append NUL, then the RAW 32-byte SHA256 file digest to the aggregate hash. Do not include a `kernel_optimizer/` prefix, hash file contents directly into the aggregate, use hex digests instead of raw bytes, or call framework_source for reporting. Child module identity is separate from full parent package inventory. Compare actual sys.argv to the script/argument portion of launch argv, not interpreter switches.

After all initial outcomes and cleanup evidence have been persisted, assert native result exactly matches the finite fixture, both unrelated-session rows were excluded, constructor/API counts and imports are actual, launch/child PID/argv match correctly, normal exit was reaped, full input and source inventories are accounted for, and no extra owned child remains. Do not infer security, native query/syscall counts, universal connection cleanup, durable accounting, multi-query isolation, platform parity, RSS/speed or whole-task improvement from this one successful API result. A retained object or GC is not cleanup proof. No measurements or positive gain threshold are requested.

The external reviewer will inspect all new commands, source/edit chains, logs/XML/assertions, full native records, actual call sites and consumed inputs before selective acceptance. Helper success and positive JSON alone are insufficient. Finish with the four requested files; do not launch or apply anything.
