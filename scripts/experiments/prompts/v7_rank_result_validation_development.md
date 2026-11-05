# Validate rank result transport before receipt merging

Implement one narrow generic framework change using supplied current supported source. You are a code developer, not a report role or workload optimizer. Use SAME ProjectAgents/model/tools. No closed workload, model, adapter, candidate, trace, failed implementation, algorithm, group or collector is supplied; do not search for any. This is new controller-side rank-result ingestion work, not repair of a closed feature.

## Current source evidence and objective

LocalExecutor.run currently reads rank-N.json with json.loads and expands the result into {rank, pid, exit_code, **result}. Its exception handler only handles OSError and ValueError during reading/parsing. A valid JSON array/scalar gets past parsing but raises at dictionary expansion and prevents the aggregate receipt. An object can overwrite the executor's rank/pid/exit_code because worker fields merge last. This is a transport boundary issue; the ordinary runtime.worker writes status/binding/framework_source/result or error fields and does not produce those three controller-owned keys. Nested task result contents are not transport metadata and must stay unrestricted.

Add an explicit opt-in validation boundary that preserves the actual worker result file, validates envelope shape before merging, keeps controller identity authoritative, and completes receipts for malformed rank results without discarding other ranks. Do not change workload math, candidate decisions, full quality, thresholds, timing, policy, or acceptance. Rejection here means malformed transport, not model quality rejection. This source-informed issue is not evidence that old successful workers forged identity; do not claim historical corruption.

Allowed outputs ONLY:

- src/kernel_optimizer/runtime/execution.py
- src/kernel_optimizer/runtime/rank_results.py (new focused pure CPU reader/validator)
- src/kernel_optimizer/runtime/rank_result_contract.md (new developer contract)
- tests/test_v7_rank_result_validation.py (new)
- change.json

No existing tests/config/agents/worker/evaluation/used MD changes. No new publisher, cleanup algorithm, scheduler, worker request option, quality schema, Agent role, collector or dependency. New developer contract is not automatically delivered to an Agent.

## Opt-in and compatibility

Owned runtime environment KERNEL_OPT_RANK_RESULT_VALIDATION: absent or exact "0" off, exact "1" on; every other string rejected before creating execution output, taking leases, launching workers or querying GPUs. Determine the effective mode once at LocalExecutor.run entry from the same environment overlay used for workers (os.environ plus request.env); do not mutate either. The flag is an implementation transport choice, not a candidate permission. Default-off path and receipt schema/values remain as before, including legacy malformed-input behavior. Do not put new metadata on off receipts. Pure reader may be called directly without environment changes.

Enabled successful well-formed result ingestion must preserve all existing nested result values, field ordering, binding/source fields, error/traceback data and return shape; do not inspect/filter task result, adapter outputs, tensors, or model-specific fields. Success, worker failure and timeout semantics retain existing priorities. Do not add required quality fields that runtime.worker never promised.

## Exact envelope validation

Each actual launched rank's result file is read once as bytes. Retain original bytes at the original path; no replacement, normalization, deletion, compression, fabricated output or retry. Record its actual byte count and SHA256 when read succeeded even if decoding/parsing/validation failed. Read failure has unknown byte count/hash, not invented zeros. Missing, unreadable, invalid UTF-8, invalid JSON, non-object JSON, invalid/missing status, duplicate JSON object keys, nonfinite JSON constants and reserved top-level controller identity collisions must have explicit stable transport reason codes. Diagnostic metadata includes safe types/codes, not raw exception text or file body. Original files remain available for authorized forensic review; no FS/security isolation claim.

Only object envelope with exact status "passed" or "failed" is valid. Reject any top-level rank, pid or exit_code key even if it agrees with the controller; do not silently drop the collision or overwrite actual data. Nested result dictionaries may contain these keys and any ordinary JSON scalar/list/dict/None; do not recurse into a task-specific schema or reject false/zero/empty result. Duplicate-key rejection must cover JSON objects, not confuse repeated values with duplicate keys. Reject nonfinite numbers instead of writing invalid aggregate JSON. No user expressions, object hooks executing user code, arbitrary extra paths or metadata inference.

For invalid input, the receipt must still contain the executor's actual rank, PID and returncode, an explicit invalid-result status/reason and a reference to the preserved raw rank file when present. Do not merge the invalid payload. Continue collecting other launched ranks; preserve existing earlier rank_failed/worker_timeout/controller exception classification. With no earlier failure, an invalid transport makes the aggregate failed with a distinct transport failure reason. A well-formed worker failed status stays failed; a nonzero actual process exit cannot become success even if body says passed. Do not erase original process failures or traceback from valid failed envelopes.

Add a versioned, detached receipt-level validation inventory only when enabled, one record per launched rank in actual rank order. Keep diagnostic payloads under a controller-owned top-level receipt field; do not allow unknown raw worker fields to collide with it by implicit promotion. Define the schema clearly. All actual reads and invalid states must be visible; no best-effort success, silent skip, partial cardinality, top-k, repeated read or fallback. Keep the new implementation small; do not build a generic transport framework.

The existing process launch/poll/timeout/termination/reaping, lease acquisition/release, worker environment, PG ownership, adapter release and receipt write_json publisher remain unchanged. No GPU query/sync/collective, model import, task re-invocation, automatic retry, new process during validation, resource callbacks, global patch, GC or empty_cache. Expected parse/read errors become explicit invalid transport records; unexpected internal errors must not be falsely classified as valid data. No universal containment, immutable filesystem, arbitrary monkeypatch safety, killed-controller receipt durability or guaranteed cleanup claim.

## Fixed isolated checks

The controller freezes two small original/revision source/test copies before generation. It executes original six unchanged test files ONCE, then same six plus new test ONCE, 600 seconds each. Original failure stops revision. No existing test edits; no post-outer-failure code/test repair or retry. Tests passing alone do not authorize application.

Six files: test_v6_execution.py, test_v6_worker_environment.py, test_v6_measurement_lifetime.py, test_v6_project_quality.py, test_v6_observation_artifacts.py, test_v7_preparation_boundary.py. Each has separate label TMP/reference cache, native per-RunStore CAS/shared artifact cache unset. This is not a retest or fix of old campaign failures.

New meaningful cases: exact flag modes and request.env precedence, invalid mode before any launch/output/GPU inventory; off path unchanged; enabled normal real worker success with nested collision-like keys allowed; real worker failure preserving original error and process exit; malformed UTF8/JSON/duplicate keys/nonfinite/object shape/status/reserved top-level fields; missing/unreadable result; all invalid results retain bytes/hash and actual controller identity; per-rank isolation and cardinality; actual nonzero exit with passed body cannot make receipt passed; timeout priority and cleanup unchanged; one read per file including failures. A narrow read counter and permission/fault doubles are allowed but labelled; no monkeypatch of package imports, sys.path/sys.modules overlays, copied source, fake framework module or private entry detour.

Include a bounded actual CPU LocalExecutor integration with fresh ordinary worker and one deliberately malformed result producer. A deliberate producer may write its OWN rank-N.json and exit via os._exit to leave exactly that transport fixture; clearly label it as a fault producer, not a workload/model or normal successful worker. It must create no child/GPU/PG and no out-of-run files. Preserve request.json, entry source, raw rank bytes, full rank log, actual PID/exit, returned and persisted receipt before assertions. Use normal LocalExecutor with devices=[] and standard package import. Cover at least one real valid result and one real non-object malformed result; use pure reader fixtures for the remaining syntax matrix rather than launching a process for every byte variant. Multi-rank merging can use a controlled subprocess/lease fixture, not GPUs or invented native GPU execution. No synthetic model optimization pipeline or performance benchmark.

Existing regression LocalExecutors may produce quality/reference artifacts; keep native full artifacts and logs. Do not replace returned quality fields with booleans. New transport integration need not manufacture model quality or tensor references: assert its own exact integer/list/dict task result. Persist actual records individually before assertions which might fail. Any expected failure exit remains actual evidence, not silently changed to zero. No test filtering/skips/xfail or repair-until-pass. No claim of runtime speedup, saved GPU time or Agent token benefit from CPU protocol tests.

## Generation discipline

During code generation only inspect supplied/current public framework source/tests and write allowed outputs statically. Do not execute pytest, target public/private API/CLI, dynamic import/probe, executor/worker, CPU model/workload, GPU/PG, profiler, nested Agent, network search/install or tests. AST/compile checks permitted without executing extracted target functions or creating/deleting pycache evidence. Controller performs the fixed tests only after final delivery.

Do not use PYTHONPATH/sys.path/sys.modules, overlays, borrowed libraries, auth-provider modules, proxy or model environment detours. Do not read provider bodies/config/history or old candidate/adapter/trace/report files. No source tree copies, baseline/production writes, artifact deletion, failed-log rewrite or repair/retest proposal. Ordinary filesystem access is not hermetic isolation; remain in scope.

Produce all five files at exact paths. change.json needs six nonempty strings: summary, reasoning, compatibility, tests, limitations, rollback. Report authored tests as unexecuted during generation. Rollback is default-off and unchanged supported runtime; generated code remains isolated until terminal semantic review. Only supported review can lead to selective application and NEW ordinary project use; never reopen a closed workload/failed feature.
