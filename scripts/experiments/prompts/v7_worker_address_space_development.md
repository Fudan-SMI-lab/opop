# Explicit worker address-space soft ceiling

Implement one small generic resource-control feature using the delivered supported source and tests. This is one ordinary framework developer generation, not a model optimization or a report role. Historical campaigns and failed features are closed and are not inputs. The work is issue-informed, not unaided or filesystem-isolated.

## Generation rules

Static generation only: read current source/tests and supplied documentation facts, write the six declared outputs. AST parse/compile without execution is allowed. No framework/resource/Torch API probes, CLI, pytest, workers, memory allocations to test limits, model, GPU, PG, profiler, benchmark, nested Agent, network, source overlays/copies/path hacks/sys.modules changes, private provider/config/history reads, source/production overwrites, py_compile or evidence deletion. Do not execute the generated code or your tests. The outer helper runs the fixed suites once, preserves the first failure and never automatically repairs or applies your output.

Exactly six outputs:

- src/kernel_optimizer/runtime/execution.py
- src/kernel_optimizer/runtime/worker.py
- src/kernel_optimizer/runtime/address_space.py
- src/kernel_optimizer/runtime/address_space_contract.md
- tests/test_v7_worker_address_space.py
- change.json

Do not change existing tests, schemas, configuration, Agents/prompts, evaluation, leases, provider queues, snapshots, references, codecs or used contracts. change.json contains six nonempty strings: summary, reasoning, compatibility, tests, limitations, rollback. Read complete relevant current functions, then make only necessary changes. No feature repair from historical code or feedback is authorized.

## Scope and semantics

Current LocalExecutor workers have device binding but no explicit framework-owned process address-space ceiling. Add KERNEL_OPT_WORKER_ADDRESS_SPACE_BYTES. Absence selects the original path. Explicit values must be builtin strings matching canonical positive ASCII decimal [1-9][0-9]*; zero, signs, leading zeros, whitespace, Unicode digits, underscores, floats, exponents and nonstrings reject. Do not choose, round, clamp or infer a budget. Python integer conversion/native range errors are explicit. This is a byte-valued virtual address-space soft limit, NOT resident memory, GPU VRAM, disk space, aggregate job memory or a performance target.

LocalExecutor captures effective os.environ plus request.env for this option ONCE at entry, with request.env precedence, and validates before output creation, device queries, leases or launch. Capture and propagate both presence and value to every child; later ambient mutation must not enable an originally absent option or change an explicit value. Do not mutate caller env/global os.environ. Parent must not import/query/set resource limits for this feature, modify its own limits or inspect other PIDs. No new ExecutionRequest field, custom launcher or preexec_fn.

In the worker, defensively validate the forwarded option inside the existing error boundary, before occupancy/GPU proof/PG/user entry import. Enabled mode lazily imports Python's resource module and requires RLIMIT_AS. If unavailable, fail explicitly through the existing worker error path; no simulation/fallback. Read (old_soft, old_hard) using getrlimit. Accept only a requested count no greater than each finite inherited soft/hard limit; absence of a bound is resource.RLIM_INFINITY, never guessed from numeric sign alone. Reject attempts to relax an inherited finite soft limit, even if the inherited hard limit would allow it. Reject before calling setrlimit, not by silently using min(). Preserve the exact inherited hard limit. Call setrlimit(RLIMIT_AS, (requested, old_hard)) once, then getrlimit and require exact requested soft and unchanged hard. Setter/import/getter/readback errors propagate; no retry, restore, fallback, other limit changes or limit relaxation. Child exits through existing cleanup; changing a soft limit is not rollback-safe if later work fails.

Successful evidence is additive safe primitive data under binding["address_space"]: requested_bytes, previous_soft, previous_hard, effective_soft, effective_hard and verified status. Use the resource module's returned integer values, including its infinity representation; document units and that this is not measured usage. Record only actual successful application, preserve it across the existing GPU binding dictionary replacement and in final/error records when available. A failed application must never carry a verified success record. Do not invent unknown effective values or claim a process that died without a receipt succeeded. No introspection of model/resources, exception body redaction system or new sidecar publisher is requested.

Default absence introduces no resource import/get/set or new evidence because of this feature; parsing/control-flow overhead is real, not byte identity. Preserve device resolution, output-directory exclusivity, sorted leases, wait semantics, worker_timeout start, process launch/poll/terminate/reap, worker results, primary failures, PG cleanup and existing synchronization. Do not alter model/workload/reset/warmup/quality/precision/tolerance/coverage/timing/noise/policy/acceptance or add a GPU query/collective/PG/profiler. No parent or unrelated PID limit changes, affinity, Torch pools, OMP/MKL variables, automatic memory algorithm, scheduler, GC or empty_cache.

Official Python 3.12 documentation: https://docs.python.org/3.12/library/resource.html states that resource is platform-dependent, RLIMIT_AS covers process address space in bytes, and a soft limit cannot exceed its hard limit. This feature deliberately preserves hard limits and refuses to raise a finite inherited soft limit. A process with suitable permissions or later application code may change its own limits; it is not a security sandbox. Lowering RLIMIT_AS below mapped usage may make imports, allocation, error reporting or cleanup fail. Native libraries/GPU mappings can require large virtual regions unrelated to RSS; no native GPU compatibility or universal receipt/cleanup guarantee is claimed. Thread/process descendants and external allocations are not an aggregate-memory accounting system. Do not claim throughput benefit from API success.

## Fixed tests, authored now and run only by the outer helper

Original SIX unchanged files once, then SAME SIX plus your new file once, each600s:

- test_v6_execution.py
- test_v6_worker_environment.py
- test_v6_measurement_lifetime.py
- test_v6_project_quality.py
- test_v6_observation_artifacts.py
- test_v7_preparation_boundary.py

No existing-test edits, extra test command, retry or hidden dynamic probe. Keep new tests focused and small. Controlled unit doubles cover strict parsing, precedence, frozen absence/value, invalid option priority before output/device/lease/launch, default-off no resource calls, finite/infinite inherited limits, preserving hard limits, refusal to loosen inherited soft/hard ceilings, exactly one setter, import/unsupported/getter/setter/readback errors and truthful binding records. Explicitly label multirank/GPU binding/unsupported-platform doubles; they are not native GPU or Windows evidence. Avoid elaborate fake Torch implementations; mock the narrow worker integration seam as needed and do not change production GPU behavior to satisfy a fake. Do not rely on source-string tests or sleep-only ordering proof.

ONE real Linux CPU pair in the new suite: exactly two fresh sequential LocalExecutor workers on this SAME isolated revision, absent then explicit 536870912 bytes (512MiB). No GPU devices, PG, Torch/model import, profiler or performance benchmark in these entries. Each entry records its own getrlimit(RLIMIT_AS) at module import and at run plus complete tiny deterministic integer arithmetic outputs. The enabled worker must observe the declared soft limit before user work and unchanged hard limit. The absent worker records its actual inherited limits without assuming infinity. If inherited limits or platform prevent the declared experiment, retain actual failure; do not raise limits, tune the budget or add another arm.

Only in the enabled entry, after recording getrlimit and confirming the declared soft ceiling, attempt exactly one bytearray allocation of 536870912 bytes. Catch its MemoryError and persist that observed exception type along with numeric outputs; do not allocate that size in the absent arm or pre-fill/touch a large allocation if it unexpectedly succeeds. A single allocation as large as the total process address-space ceiling should be refused because the process already has mappings; retain any contrary actual outcome as failure instead of an automatic larger allocation or retry. This is a controlled resource-limit fault test, not an optimization workload, RSS benchmark or whole-job cap. No repeats/sweeps/positive timing threshold or third worker.

Test controller may read its own resource limits before and after the pair as explicitly test-only observations; it must never set them. Parent before/after and native child limits, original/requested/effective values, allocation outcome, complete numeric results, actual request/entry bytes+SHA, launch argv/PID, raw rank, returned/persisted receipts, full file logs, exit/reaping are required. Observe actual Popen identity with a narrow delegating wrapper if needed, scoped to the test; do not invent PIDs or replace the native pair with doubles. Keep production LocalExecutor free of resource queries. Tests may trap parent setters independently.

Persist launch identity immediately and EACH endpoint's completion in its own finally BEFORE semantic assertions and before starting the next endpoint. Use independent evidence locations outside the constrained worker output and keep primary failures if reporting also fails. Read any available partial request/raw/receipt/log without requiring all of them to exist; record absence honestly. Use bounded worker timeouts, file-backed logs and cleanup only test-owned child processes. Do not delete evidence or reopen old sessions. Failure to preserve a record does not imply success. No requirement for extra reference tensors in this integer test. Existing regression references are new artifacts, not permission to load historical tensors.

Elapsed values are single observations only and are optional; any recorded values must state units/method and startup-inclusive scope, without a gain claim. The deliverable is an explicit process resource control and its native enforcement evidence, not a promise of lower RSS, more GPU utilization, faster tasks or fewer Agent tokens.

## Contract and rollback

Document exact option grammar, early validation, inherited-limit restrictions, application ordering, evidence fields, platform and virtual-memory limitations, partial failure effects, no total-memory/security/throughput guarantee. New standalone developer contract only; no role delivery or used-contract edits. Default absence and retaining the original supported runtime provide rollback. No automatic application. Only a later review of actual code, fixed-suite results and native evidence may authorize exact selective application and a NEW ordinary use.
