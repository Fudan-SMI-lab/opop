# Explicit worker stdin redirection

Develop ONE generic, default-off LocalExecutor control from the delivered supported source. Its Popen currently omits stdin, so the ordinary inherited input handle is used. There is no explicit per-request choice of DEVNULL. This is a source capability gap, not an observed historical hang, input leak, GPU issue or performance problem. Work is issue-informed, not unaided. All prior failed features are CLOSED; do not inspect, repair, import or repeat them.

## Exactly four output paths

1. src/kernel_optimizer/runtime/execution.py: ONLY necessary private flag parsing/capture and LocalExecutor.run integration described below. Preserve ExecutionRequest schema, DeviceLease, resolve_devices, gpu_inventory, write_json, _terminate and other definitions literally.
2. src/kernel_optimizer/runtime/worker_stdin_contract.md.
3. tests/test_v7_worker_stdin.py, new tests only.
4. change.json, six nonempty string fields summary, reasoning, compatibility, tests, limitations, rollback.

No existing tests, worker.py, config, Agent delivery, provider permissions, evaluator, store, codec, snapshots, usedMD or source/production edits. Copy current execution.py ONLY into the allowed output. No automatic application or callsite migration. No other feature implementations, unrelated /tmp or privateprovider/history/config-body reads.

Generation is STATIC ONLY. Write code and tests, never execute target API/CLI/pytest/framework imports, copied environment/process/stdio/descriptor/contextmanager/JSON probes, model/Torch/GPU/PG, benchmark/profiler, network, subprocess/childAgent or filesystem experiments. AST parse/compile without execution in memory is allowed, no py_compile or extra checker files. No sys.path/sys.modules/PYTHONPATH/LD/proxy overlays, source overwrites or evidence deletion. The outer helper performs original fixed tests once and revision fixed+new once, preserving first failure without repair or retest. Actual commands decide compliance.

## Runtime contract

Owned runtime flag: KERNEL_OPT_WORKER_STDIN_DEVNULL. Absence and exact builtin str '0' preserve legacy input behavior; exact builtin str '1' enables. Every other present value, including empty, whitespace, signs, newline, 'true', numbers and nonstrings in controlled tests, raises ValueError before device resolution, output creation, file I/O or worker launch. Do not normalize, coerce or interpolate hostile values into errors.

At LocalExecutor.run entry capture this one option's effective presence AND value ONCE from os.environ plus request.env, with request.env precedence. Parsing helpers must not reread environment. Freeze the captured presence/value into every rank's environment even if os.environ or request.env changes later during device resolution/launch; do not freeze unrelated variables or mutate caller globals/request. A missing captured key remains absent in all child envs. Existing output/device/error order otherwise stays unchanged. No new constructor/config/schema field or automatic assignment.

For enabled mode, pass stdin=subprocess.DEVNULL to the EXISTING Popen call. For absence/exact0 keep ordinary inherited input (omitting stdin or passing None both represent the original Popen default; do not manually open/close/dup parent stdin). No PIPE, input bytes, custom file, shell, preexec_fn, pass_fds, new child wrapper or post-launch fd patch. Let Popen own its DEVNULL handling. Do not catch/retry/fallback on Popen/stdio failures. stdout=rank file, stderr=STDOUT, argv/prefix/cwd/env/start_new_session and process registration remain as before. With a launcher prefix, this configures the initially launched program; a launcher or later user code may change stdin and no immutable later-state guarantee is made.

When enabled and an ordinary receipt is produced, add exactly receipt['worker_stdin'] = {'mode': 'devnull', 'status': 'configured'}. This records requested Popen configuration, NOT independent verification of the worker descriptor. Absent/exact0 adds no field and no explicit stdio operation. Original receipt/rank merging, status/exception propagation, device lease order, wait/timeout starting point, poll/terminate/reap and write_json remain unchanged. No new exception aggregation, resource lifecycle algorithm, CPU/GPU admission cap, retry, fallback or parent cleanup policy.

No worker.py changes: no worker-side import/validation/dup/read or new GPU/Torch/PG calls. No parent stdin read/close/seek, global os/subprocess mutation, interactivity detection, pipe-size tuning, FD sweeps, GC, thread, cache or default enablement. Default-off adds parsing overhead, not literal zero overhead. This controls fd0 at launch; it does not prevent /dev/tty or other files being opened, does not isolate the process, prove security or guarantee termination. Enabled input()/read behavior intentionally differs (EOF may cause exceptions); inherited stdin may already be DEVNULL, so no universal off/on difference. Popen/OS hangs, pre-return ownership, launcher mutations, permissions and platform behavior are not universally solved.

Official Python 3.12 subprocess documentation paraphrase only: the default None stream argument means no redirection; DEVNULL requests os.devnull. https://docs.python.org/3.12/library/subprocess.html#subprocess.DEVNULL . This supports the API choice, not native descriptor, cleanup, speed or security proof. No generation network or early probe.

## Fixed validation

Two isolated small src/tests/pyproject copies are frozen BEFORE generation. Original SIX once; only if all pass revision SAME six plus the new file once; each stage 600s:

- test_v6_execution
- test_v6_worker_environment
- test_v6_measurement_lifetime
- test_v6_project_quality
- test_v6_observation_artifacts
- test_v7_preparation_boundary

Original failures stop revision. Each stage owns TMP/reference cache and native per-run CAS; shared artifact cache and all new flags initially unset. Existing tests and their fixed native workers remain immutable. No repeats, after-failure corrections, alternate arm or extra suite. No GPU task budget.

All other NEW cases are IN-PROCESS doubles, not actual extra workers or children. Use actual LocalExecutor.run with narrow runtime-module-owned environment/subprocess/device/lease/file/time doubles as needed; no global stdlib patch, source hacks, AST-extracted or copied decision loops. Include absence/0/1, invalid-priority, request override, captured absence and captured value under later environment and request mutation, multiple ranks, platform branch kwargs, exact DEVNULL/None launch args, unchanged stdout/stderr/session/cwd/argv/env, no parent mutation, configured receipt only enabled, launch failures and existing cleanup/error behavior. Doubles must expose the actual subprocess attributes used (including STDOUT/DEVNULL); do not mistake an annotation for a call or count unrelated operations. These are controlled checks, not native Windows/GPU/process-group proof. Preserve full outcomes/error identities, not boolean-only success markers.

## Exactly ONE NEW native Linux CPU LocalExecutor worker

One test performs ONE actual LocalExecutor.run with devices=[], distributed_backend=None, worker_timeout_s=30, fresh owned entry/cwd/output/lease dirs, explicit request.env flag '1', normal isolated revision root-first imports. EXACTLY ONE fresh worker, no extra controller child, disabled native arm, launcher wrapper process, retry, LocalExecutor call or third party provider. New entry imports stdlib only, no Torch/model/GPU/PG. Existing worker code is unchanged.

The entry records actual PID/PPID, rank/device, captured flag, sys.argv and Python/platform. Observe fd0 via os.fstat(0), /proc/self/fd/0 readlink and os.stat(os.devnull), then perform EXACTLY ONE os.read(0,1). Persist full returned bytes (expected b'', including actual type) and fd metadata with mode/rdev before/after; assert character device and matching devnull rdev as Linux mechanism evidence. Do not label a self-maintained counter an independent syscall trace. Also return deterministic integer values [2,3,5], sum10/product30/weighted23, all persisted in the actual raw rank JSON and returned/persisted receipt. Parent test only observes its own fd0 metadata before/after; never reads, redirects or closes parent stdin. Its inherited fd may already be devnull; this is enabled-configuration/EOF evidence, not an off/on causal performance comparison.

Observe the runtime-owned Popen through a NARROW delegating facade, forwarding all actual OS operations and preserving other subprocess attributes, not replacing global subprocess.Popen or faking the process/result. Save actual argv, explicit stdin argument, returned PID immediately to a SEPARATE launch file inside protection covering that write. If observation writing fails after launch, the test wrapper owns bounded emergency cleanup before reraising; never lose the acquired process by pretending it was not returned. No additional child. Restore only the test's module binding in finally. Existing executor cleanup stays unchanged.

Full evidence: exact request, entry bytes/SHA, Popen argv/PID, CPU raw rank, returned AND persisted receipt, full rank FILE log (even empty), actual exit/reaping/absence, enabled fd0 facts/full numeric outputs, parent fd0 before/after, Python/platform/import root. CPU worker does not currently create rank-started.json; record that absence, do not invent startup receipts or add worker instrumentation. Parent independently computes full source core with sorted relative POSIX UTF8 path + NUL + 32 raw file-SHA bytes, and saves complete ordered path-size-SHA inventory before/after; compare worker's existing actual framework_source result, no extra provenance API call for reporting.

Parent test enclosing finally saves partial evidence BEFORE assertions. Entry has its own finally for its partial stdio/return facts in an explicit owned record if an error occurs. First primary error and report/cleanup errors remain separately inspectable; no false successful persistence or unknown-as-zero. All test-owned waits/terminate/kill/reap are bounded under BaseException, including post-kill; record emergency distinctly. No unrelated PID cleanup or universal all-failure guarantee. Avoid boolean-only receipts, fabricated PID identity, command-line interpreter vs sys.argv confusion, or assertions before evidence is saved. Actual terminal review decides whether these requirements were met.

No native syscall trace, performance benchmark, memory budget, stable speed/RSS gain, hang experiment, real interactive terminal, model/task/GPU whole-task claim. No tensors/new references needed for the new integer entry; any references created by frozen old tests remain ordinary artifacts. Rollback is unset KERNEL_OPT_WORKER_STDIN_DEVNULL; if later accepted remove only narrow new integration/private parsing and new contract/test. No closed-feature repair or automatic apply.
