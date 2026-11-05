# Bound explicitly requested device-lease acquisition waits

Implement a narrow generic runtime change using the supplied supported source. This is real resource coordination, not a report role, model optimization, or repair of any closed feature. No workload/model/adapter/candidate/trace/algorithm/group/collector is supplied; do not search for any. Use the same ProjectAgents/model/tools. Deliver code and meaningful tests, not a proposal alone.

## Source evidence and scope

LocalExecutor takes sorted DeviceLease objects before worker launch. With wait_for_devices=True, POSIX flock blocks without a deadline; Windows retries without a deadline. Earlier leases remain held while a later lease is awaited. worker_timeout_s begins only after all leases are acquired, so it does not bound this wait. This is a source-level risk, not evidence of a historical deadlock. Keep sorted acquisition and existing ownership; do not add scheduling, fairness, preemption, retries of workloads, or an all-or-nothing allocation algorithm.

Add an explicit optional deadline for the entire lease-acquisition phase. If it expires, no worker starts and all leases acquired by this attempt unwind. It must be possible for another process to acquire a released earlier lease while the external owner still holds the blocked later lease. This does not promise zero time holding earlier leases; the new behavior bounds the requested wait instead of changing allocation order.

Allowed outputs ONLY:

- src/kernel_optimizer/runtime/execution.py
- src/kernel_optimizer/runtime/device_lease_deadline_contract.md (new developer contract)
- tests/test_v7_device_lease_deadline.py (new)
- change.json

No existing tests, config, agents, worker, evaluator, provider queue, transaction implementation, used MD or contract changes. No new dependency or file cleanup/publisher subsystem. No automatic Agent contract delivery. Existing request schema, ordinary successful receipt schema, quality/timing/noise/policy/acceptance remain unchanged.

## Opt-in semantics

Owned runtime environment KERNEL_OPT_DEVICE_LEASE_TIMEOUT_S is absent by default, meaning existing behavior. If present, require a nonempty whitespace-free decimal numeric string representing a finite strictly positive duration in seconds. Reject zero, negatives, NaN/infinity, blank/whitespace, booleans-as-text, hex, underscores and malformed values. Decimal fractional and scientific notation may be accepted; define the exact grammar. Reject a finite duration whose addition to the actual monotonic start would yield a nonfinite deadline. Never silently clamp, disable, or substitute a default.

LocalExecutor determines this option once from the same effective os.environ plus request.env overlay used for workers, without mutating either. Invalid syntax and an explicit timeout with wait_for_devices=False must fail before output creation, device resolution/GPU query, taking a lease or launching a process. The option applies only to this LocalExecutor device acquisition; direct DeviceLease callers in ProviderQueue and RevisionStore do not read this environment or inherit it implicitly. Existing default-off direct leases, immediate-busy errors, provider admission and transaction semantics stay unchanged.

For enabled LocalExecutor with wait_for_devices=True, create ONE absolute monotonic deadline immediately before starting the sorted lease acquisition, after the existing request/output setup. Every lease shares this deadline: never reset a full timeout for each device or each contention attempt. No device selection/inventory policy change. CPU requests with no leases remain normal CPU requests after validating the option. On successful acquisition, worker_timeout_s starts at its existing point; do not subtract lease time from worker time or move the clean measurement boundary. lease_wait_s retains its existing meaning.

Provide a clearly documented explicit optional absolute monotonic deadline argument on DeviceLease for this use and direct testing. The absent argument follows the old path. An explicit deadline requires wait=True and a finite real numeric value (not bool); validate before opening a file. An already-expired deadline raises before acquisition even when a lock is available. Pure direct calls do not parse environment. No deadline serialized across hosts/processes as a portable timestamp.

The enabled path must make bounded, nonblocking lock attempts and wait only for recognized contention. Non-contention I/O errors must remain actual errors, not be retried until timeout. Sleeps must not exceed the remaining duration. Check expiry before attempts, including after waking; if the deadline passes during an attempt that obtains a lock, release it and fail rather than silently accepting an expired acquisition. Use the existing POSIX/Windows lock primitive appropriate to the platform; no GPU calls. Existing off behavior is preserved even where it has broader legacy error classification.

Raise a distinct DeviceLeaseTimeout (a TimeoutError subtype) with safe identifying information and the declared deadline; do not convert it into an ordinary busy RuntimeError. Ensure the currently waiting file/handle is closed on timeout and exceptional unwinding, including BaseException, and earlier leases are released by existing ExitStack ownership. Do not delete lock files: inode stability matters for cooperative exclusion. Never release or terminate another owner's process or lock. If open/stat/OS scheduling or arbitrary external code blocks, this is not a hard real-time wall-clock guarantee. Do not claim fairness, deadlock freedom, universal cancellation, orphan recovery or isolation.

Lease timeout occurs before any worker exists. Preserve the already-written request and propagate the typed failure; do not fabricate rank files, PID/exit values, a passed receipt, or a new receipt publishing system. Existing worker launch/poll/terminate/reap, PG handling, raw result merging and primary worker failures are not part of this change. Do not repair the closed rank-result validator. No automatic retry after timeout. Any process cleanup in tests is limited to their own children.

## Fixed checks and actual evidence

The controller freezes two small source/test copies before generation. Original SIX unchanged test files run ONCE, then revision SAME SIX plus the new file ONCE, each with 600 seconds outer timeout. Original failure stops revision. Six files: test_v6_execution.py, test_v6_worker_environment.py, test_v6_provider_recovery.py, test_v6_recovery.py, test_v6_transactions.py, test_v6_project_quality.py. Separate label TMP/reference, native per-RunStore CAS/shared artifact cache unset. This is not a retest of a failed feature. No test edits/skips/xfail/filtering or post-outer-failure repair/retest/application.

New tests must demonstrate actual cross-process Linux file-lock ownership, not only a mocked clock or assertion about source. Use ordinary current-package imports and clearly named CPU-only lease keys in isolated temporary lease directories. Include:

- A real holder and waiting process: release before deadline lets the waiter acquire, and their ownership intervals never overlap. Coordinate readiness/release with explicit IPC/events or marker files and bounded observation waits, not a fixed sleep as sole proof of ordering.
- A real external holder keeps the later of two keys locked. The enabled LocalExecutor acquires the earlier key and then times out on the later key; after failure a third process can acquire the earlier key while the original holder still owns the later key. No worker launch or GPU query. To route CPU-only keys through LocalExecutor, a narrowly labelled device-resolution double returning those keys and a worker-launch trap is allowed; actual lock calls/ownership must remain real. Persist observer events proving the earlier key was really held before timeout, not merely free all along.
- Shared deadline, rather than per-key renewal, tested deterministically with a controlled clock/lock backend supplementary to the real contention test. Preexpired deadlines, immediate success, actual lock release after context exit, acquisition exceptions including BaseException, recognized contention versus other I/O errors, and no persistent handle leak. Windows backend may be covered with labelled doubles; do not claim native Windows verification on Linux.
- Exact option parsing and environment precedence; bad options before output/inventory/launch; default-off existing direct wait/nonwait semantics; provider/transaction direct leases do not acquire a timeout merely because the environment is set.
- A normal real CPU LocalExecutor success with enabled timeout and no devices, preserving full ordinary request/entry/raw rank/log/actual PID-exit/returned and persisted receipt. No model, GPU, PG, synthetic optimizer pipeline or quality oracle is needed. Retain the existing regression artifacts unchanged.

For each actual holder/waiter/observer/worker process, persist argv, PID, exit, full stdout/stderr or file logs, source of its test entry, and ordered monotonic event records. Save launch information as soon as available and update completion records in finally, before assertions that might fail. Use file logs or drain pipes safely; never wait for a potentially blocked child before draining its pipe. Bound test waits and terminate/reap only test-owned processes on fixture failure. Keep failure artifacts; no evidence deletion. Record whether release was normal or test cleanup. A killed holder is not proof of graceful release.

No brittle elapsed-time speedup threshold and no comparative throughput campaign. Real contention tests prove ownership/release and timeout semantics; deterministic doubles prove boundary arithmetic. Observed durations are diagnostic, not GPU/Agent/whole-task performance gains. OS scheduling and file-system assumptions must be explicit. Do not infer that a generic coordination API alone improved any closed Qwen result.

## Generation discipline

Generation is STATIC ONLY. Read supplied/current public framework source and tests and write the four allowed files. Do not run pytest, CLI, target API/dynamic import/probe, worker, CPU lock contenders or any workload/model, GPU/PG/profiler, nested Agent, network/install, copied source/overlays or path repairs. AST/compile without executing extracted functions or generating/deleting pycache is allowed. The controller runs the fixed tests after final delivery.

Do not read private provider bodies/config/history, old candidates/adapters/traces/failed implementations. No PYTHONPATH/sys.path/sys.modules manipulation, auth-provider import, LD/proxy detour, baseline/production overwrite or artifact deletion. Ordinary filesystem access is nonhermetic, not a security boundary. Report authored tests as not executed during generation.

change.json contains six nonempty strings: summary, reasoning, compatibility, tests, limitations, rollback. All four files must be complete. Default absent option and unchanged supported runtime are rollback. Generated code remains isolated until terminal code/command/test/evidence review; passing tests alone are insufficient. Supported review may lead to exact selective application and NEW ordinary use, never reopening a closed case.
