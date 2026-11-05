# Explicit worker Torch intra-op thread count

You are the one ordinary framework developer. Produce the requested generic framework code and tests using the current source and issue evidence. This is resource coordination infrastructure, not a model optimization or a report role. All historical campaigns and failed features are closed; do not inspect or reuse them. No prior implementation, workload, candidate, adapter, profile, reference tensor, private provider configuration or history is an input. The work is issue-informed, not unaided or filesystem-isolated.

## Generation boundary

Generation is static only. Read the delivered current source/tests and static installed Torch documentation; write only the six requested output files. AST parsing and compile of text without execution are allowed. Do not run/import the framework, Torch, any entry or generated code; do not run API/CLI/pytest/worker/model/GPU/PG/profiler/benchmark/thread-count probes. No network, nested Agent, Python path/import overlays, source/runtime copies, sys.path/sys.modules manipulation, provider/config/history inspection, source/production overwrite, py_compile, or evidence deletion. Do not perform your own test/repair cycle. The outer driver runs the fixed original suite once and, only if that succeeds, the fixed revised suite once. First failure is retained. Output files must be complete, not a patch or a shell command.

Allowed outputs exactly:

1. src/kernel_optimizer/runtime/execution.py
2. src/kernel_optimizer/runtime/worker.py
3. src/kernel_optimizer/runtime/torch_threads.py
4. src/kernel_optimizer/runtime/torch_threads_contract.md
5. tests/test_v7_worker_torch_threads.py
6. change.json

No existing tests, configuration schema, Agent prompts/contracts, evaluation, provider queue, lease algorithm, snapshot, codec or other modules may change. change.json contains six nonempty strings: summary, reasoning, compatibility, tests, limitations, rollback. Do not modify delivered inputs. Read complete relevant current functions before writing. Implement the smallest coherent API; do not add unrelated controls, algorithms, collectors, recovery loops or scheduler abstractions.

## Existing gap and explicit option

LocalExecutor launches fresh rank workers and binds GPU devices, but supplies no explicit worker-local Torch intra-op thread count. Inherited library defaults can differ from the caller's intended CPU resource allocation. This is a source-level control gap, not evidence of historical oversubscription, slowdown or deadlock. Library thread count is not an OS CPU mask, core reservation, exclusive ownership, NUMA placement, total thread count, fairness or a performance optimum.

Add owned runtime environment option KERNEL_OPT_WORKER_TORCH_NUM_THREADS. Absence selects the exact old worker behavior. An explicit value must be a builtin string matching canonical positive ASCII decimal integer syntax [1-9][0-9]*. Empty, 0, signs, whitespace, leading zeros, underscores, decimal points, exponents, Unicode digits and booleans/text are invalid. Do not invent a CPU-count cap or silently clamp/normalize/fallback. Python integer conversion errors remain explicit; values outside the installed Torch setter's supported native range may fail in the worker, not silently change the request.

LocalExecutor captures effective os.environ plus request.env for THIS option once at entry, request.env taking precedence. Validate before output creation, device inventory, lease acquisition or worker launch. Parent must not import Torch or get/set Torch thread counts for this option. Freeze the option's presence as well as value for every child: later ambient environment mutations must neither enable an originally absent option nor change an explicitly selected one. Do not mutate caller-owned request.env or global os.environ. Preserve all unrelated environment assembly. No new field in ExecutionRequest is required. The CPU-empty-device path still validates this explicit option.

Expose small testable parsing/application helpers in torch_threads.py without eager Torch import. A worker defensively validates the exact forwarded option inside its existing error boundary, before occupancy startup, Torch GPU proof, PG initialization and user entry import. Enabled mode imports Torch only in that fresh child, obtains the previous intra-op count, calls torch.set_num_threads(requested) ONCE, then reads torch.get_num_threads() and requires exact equality. Apply before eager user work as documented by installed Torch. Do not call set_num_interop_threads, alter OMP/MKL environment variables, call GPU APIs, create custom pools/threads, change affinity, or call setters in the parent. No setter retry, catch-and-fallback or restoring a failed child to an assumed prior state. Import/get/set/readback failures propagate into the existing failed-worker receipt and cleanup; no fake verification. Partial setter effects may exist until that worker exits; do not claim rollback.

Enabled successful evidence is additive safe detached primitives under binding["torch_threads"] with requested, previous, effective counts and an unambiguous verified status. It must survive the existing GPU binding dictionary replacement and appear in existing started/final/error records when actually available. A failure must not carry a verified success record. Preserve other binding fields and error priority; do not add a new sidecar publisher or modify result merging. Default absence adds no Torch import/getter/setter or evidence field due to this feature. It may add option parsing/control-flow overhead; do not claim byte-for-byte or zero-overhead equivalence.

## Invariants and limits

Keep device resolution, sorted leases, wait semantics, worker_timeout start, process launch/poll/terminate/reap, worker producer schema, PG cleanup, adapter lifecycle, existing GPU proof/synchronization and exception boundaries intact. No new explicit GPU query/sync, collective, profiler, model, workload/reset/warmup, quality/precision/tolerance/coverage/timing/noise/acceptance changes. The only enabled startup behavior is Torch intra-op configuration and its truthful evidence.

This setting controls the fresh process's Torch intra-op CPU pool. It does not guarantee actual OS thread cardinality, all external BLAS/OpenMP libraries, inter-op pools, arbitrary tensor subclasses, an immutable later application setting or security isolation. User code can later change its own thread count. Startup import/setter overhead is real, and fixed tests do not establish whole-task throughput benefit or Agent token/time/decision improvement. API success is not a generic resource-saving assertion.

## Fixed verification, authored but not executed by you

No existing tests may change. The outer helper runs these SIX once on the frozen original, then the SAME SIX plus your new file once on the isolated revision, each bounded by 600 seconds:

- test_v6_execution.py
- test_v6_worker_environment.py
- test_v6_measurement_lifetime.py
- test_v6_project_quality.py
- test_v6_observation_artifacts.py
- test_v7_preparation_boundary.py

Use controlled unit tests for strict parsing, request precedence, once-only effective environment capture including absence, default-off zero Torch calls, invalid option priority before output/device/lease/launch, exact setter/getter order, import/set/readback faults, and detached primitive records. Label doubles, including the GPU binding replacement path and multirank propagation; do not describe these as native GPU or multi-process evidence. Do not rely on sleeps for order proof. Tests must verify actual behavior and external effects, not merely implementation source strings or snapshots matching the same helper.

Within the new suite, exactly TWO fresh sequential real CPU LocalExecutor workers run: absent option then explicit value "2", using the SAME isolated revision. Each invokes one tiny deterministic CPU integer arithmetic entry. No GPU device, PG, model, profiler, custom benchmark or third arm. At module import and run, the entry reads get_num_threads and get_num_interop_threads; return complete small numeric results (not only a checksum or pass boolean), values and pool counts. The enabled entry must observe intra-op 2 before user computation; preserve and compare its inter-op count across import/run, without claiming this tests all external pools. The off arm demonstrates original behavior under the actual inherited environment; do not assume its count is any universal default. Existing test environment OMP_NUM_THREADS=1 is not changed for this test or production.

Record parent Torch intra/inter-op getters before and after the pair outside any measured interval and assert unchanged, if you import Torch in the test controller for that purpose. Production LocalExecutor itself still must not import/query it. Mark this as a test-only observation. Test-only monkeypatches may trap parent-side imports/sets independently of the real child pair. Do not use parent thread count changes, affinity changes, custom launchers, path overlays or extra worker runs to create desired outcomes.

Persist each endpoint separately, including actual ExecutionRequest, exact entry source/hash, LocalExecutor returned receipt, persisted receipt/raw rank bytes and complete file logs, actual worker PID/exit/core identity, full numeric output and evidence. Observe actual Popen identity at launch using a narrow delegating test wrapper if needed; do not invent a PID or replace subprocess execution with a fake. The wrapper must be scoped to this test and restore normally. Save launch evidence immediately and completion in finally BEFORE semantic assertions; keep primary errors if evidence writing also fails. Use bounded worker timeouts and file-backed logs, no PIPE deadlock or unbounded wait. Preserve failures and only clean up test-owned child processes; do not delete evidence, kill unrelated processes or reopen a historical session. Existing worker cleanup is exercised, not universally proved.

Any elapsed values are single-run startup-inclusive observations, not a benchmark or speedup proof. No positive gain threshold, repeated trial, workload search, tuning, automatic retry or additional arm. Record what actually ran and any unexecuted assertions. Existing CPU reference fixtures are new test artifacts, not permission to reload historical references. No extra reference generation is needed for the new integer arithmetic entry.

## Contract and delivery

The new standalone contract documents the option, validation/order, exact scope, opt-in evidence and limitations, including no total-thread/throughput/rollback guarantee. It is a developer contract only, not a new delivery to existing project roles and not an edit to used contracts. No automatic application. Rollback is option absence plus retaining the old supported runtime; original source and production remain unchanged. Explain design and meaningful test coverage honestly in change.json. Preserve the first outer failure; do not arrange hidden test executions or repairs.
