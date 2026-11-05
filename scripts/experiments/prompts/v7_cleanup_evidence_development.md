# Generic candidate-resource cleanup execution evidence

Implement one bounded framework capability in the supplied current source. You are a code developer using the SAME existing ProjectAgents/provider/tools, not a report writer or workload optimizer. No model, workload, candidate algorithm, group choice, collector choice, old candidate, old failed implementation, private provider configuration, history or trace is supplied. Do not search for them. The generic issue is evidence missing from the currently supported callback lifecycle, not a request to repair any closed feature.

## Actual problem and scope

Current SessionResources.register accepts owner-declared cleanup callbacks. BindingSession.close attempts hook removal, restoration and registered callbacks; ResourceCleanupStack preserves primary and cleanup failures. Successful evaluation results are assembled before close. There is no structured persisted record distinguishing registrations, actual callback attempts, normal returns and raised exceptions for each binding. Worker exit or a candidate's prose does not prove any particular callback ran. Zero registrations cannot prove that the candidate allocated no resource.

Add default-off, explicit evidence for this EXISTING lifecycle. Do not add keyed acquisition, pooling, cancellation, retries, disposal discovery, mandatory registrations, resource recovery, or a new teardown algorithm. No closed feature or workload is to be repaired or rerun. This work is generic framework instrumentation usable by a later new ordinary project. It does not itself establish resource savings, whole-task performance, safe CUDA/NCCL teardown, correctness of callbacks or leak freedom.

Allowed outputs only:

- src/kernel_optimizer/project/resource_lifecycle.py
- src/kernel_optimizer/project/binding.py
- src/kernel_optimizer/project/evaluation.py
- src/kernel_optimizer/project/cleanup_evidence.py (new)
- src/kernel_optimizer/project/cleanup_evidence_contract.md (new developer contract)
- tests/test_v7_cleanup_evidence.py (new)
- change.json

Do not change config, agents, used prompts/contracts, existing tests, acceptance rules, executor/worker, model or other source. New developer contract is not automatically delivered to any Agent. Preserve the old candidate resource contract exactly.

## Explicit opt-in and compatibility

Owned runtime environment KERNEL_OPT_RESOURCE_CLEANUP_EVIDENCE: unset or exact "0" is off; exact "1" is on. All other values must fail explicitly before adapter import/prepare or candidate import/build for the corresponding evaluation. No environment mutation or source-root tricks. This flag is evidence only, not a candidate permission or quality waiver. Direct ordinary SessionResources/BindingSession callers remain compatible and default off. A small explicit public evidence API may be used by CPU tests without environment changes.

Off must preserve old return payload shapes, output files, callback order/number, registration validation, exception types/primary error chains, close behavior and existing measured workload calls. No changed used contract or new Agent. Instrumentation on adds records only; it never invents callbacks or registers an extra candidate cleanup. Register can occur in lazy workload execution, so avoid file IO, clocks, GPU queries or other substantial work on that path. Any bookkeeping overhead is real; do not claim zero perturbation or speed gain. Do not move quality, warmups, resets, clean samples or secondary collectors.

## Evidence semantics

Records must identify one real worker rank and each actual binding/session, including a partially installed binding. Do not use Python object addresses as persistent identity. Within that registry, preserve every accepted registration with a stable session-local identity and original registration order; preserve actual attempted cleanup order and distinguish normal return, raised exception and not-yet-attempted/in-progress/unknown as appropriate. Include all entries, no top-k, truncation, silent pruning or guessed outcome. Unlabelled callbacks and duplicate labels are valid and must not merge. Labels are owner-provided metadata, not resource identities or proof of cleanup. Do not inspect callback closures/resources or call repr/str of resource objects. Error records must use exception type information, not raw exception messages, tracebacks, provider bodies or resource data. Keep exception objects out of persisted detached records.

Only a callback's actual return is evidence of return; registration alone is not execution. A callback returning normally is not proof that it freed resources or waited for device work. Record raised BaseException cases without skipping later callbacks or changing the current aggregated primary/cleanup errors. If no candidate callbacks were registered, say zero explicitly with its limited meaning. If there are no bindings (ordinary original controls), preserve an explicit empty binding list, not a fictitious cleanup session.

Retain existing once-only LIFO semantics, registration during drain, reentrant close, and concurrent close's immediate return. Do not make concurrent close wait. If another close is still running, a snapshot must say incomplete/in-progress, not complete. Do not solve hangs or cross-thread dependency deadlocks. No clocks, retries, extra locks around user code, global caches or cross-session/rank sharing. Capture metadata only, with immutable detached reports that cannot mutate internal state, keep callbacks alive or make reports from unrelated sessions bleed together. Existing propagated exceptions may retain tracebacks and objects; do not claim universal release.

## Real evaluation integration and persistence

When enabled, persist a rank-owned JSON sidecar below the existing context['output'], after the existing cleanup boundary, on success and on ordinary primary/build/cleanup failures. Expose its path and schema in successful evaluation results as an additive field. No new quality or acceptance metric. The record must distinguish what actually finished from a partially observed drain and not claim all GPU/device work is complete. Include policy-neutral provenance sufficient to join the rank/bundle/session and recorded outcomes; do not load a model or inspect weights. Do not alter accepted numerical metrics or hide a worker failure.

Publish one owned file atomically without overwriting another invocation's evidence, with no evidence deletion, fixed-path races, hardlink mutation or silent persistence retry. Validate the output context without reading arbitrary paths. Disk/write failures must remain explicit. If a primary or cleanup error is already propagating, preserve that original error object/inspectability and expose the evidence-persistence failure separately; never replace it with apparent success. If otherwise successful evidence persistence fails, report an explicit failure instead of claiming saved evidence. No fake durable record after a killed/hung process, and no universal power-loss durability claim without actual directory handling. A reader must be able to distinguish a missing record from an empty completed registry. Do not require writing during clean samples to survive abrupt termination.

No call to torch.cuda, synchronize, distributed collectives/barriers/process-group destruction, empty_cache, GC, profiler, borrowed object's shutdown, model methods or global patches. No callback retries. No workload invocation, reset, warmup, tokenization, tolerance, precision, execution policy, coverage, noise or scope change. Keep all existing cleanup attempts and ordering relative to adapter-reference release and outer-worker PG cleanup. Evidence error handling must not skip those steps.

## Tests required for the outer fixed one-shot run

Do NOT run tests or target APIs yourself. Write meaningful CPU tests. The outside helper runs original eight files once, then the same eight plus the new file once, 600s each, only if originals pass. No existing tests may be changed. A first outer failure stays a failure; no automatic repair/regeneration/retest/application.

New tests must exercise default off, exact flag parsing before adapter import, empty/no-binding records, duplicate/unlabelled registrations, lazy registration, LIFO attempts, exceptions including BaseException, all callbacks attempted, nested registrations, reentrant and concurrent close with deterministic event coordination, partial build failures, primary plus cleanup failures, error-safe report detachedness and no callback retention caused by report state. Don't assert merely self-reported counters: use independent callback events/call counts and check persisted evidence against them. Don't group id() values across independent sessions. Do not assume a thread is waiting merely because it set an event before acquiring a lock. Preserve original exceptions and error order.

Exercise REAL CPU LocalExecutor/evaluation paths for a valid candidate and an expected cleanup failure, using small generic CPU fixtures, not a model. Use the ordinary package import path. Persist actual request, entry source, raw rank, receipt, complete result/quality/samples and logs, not only a valid boolean or assertion stub. Verify actual exit/reaping and compare sidecar outcomes to the fixture's independent cleanup marker/events. Include original controls and full-quality gates as the existing tests require. Clearly label controlled fault/provider doubles. Test evidence publish collision/write failure and preservation of both primary/cleanup and reporting failures, using isolated owned destinations. No huge artifacts. A regression path that uses torch CPU is allowed ONLY in the outer test run, not during generation.

Verify call counts and existing timing boundaries so instrumentation adds no workload/quality/profile/reset/cleanup execution. Do not test or promise native CUDA/NCCL safety or model speed. Inspect baseline public test signatures before writing fixtures. Avoid vacuous assertions, patched-away code paths or tests mirroring only implementation output. No fixture copies that import a different checkout.

## Generation-time restrictions

Generation is static source reasoning and code writing only. You may read supplied inputs and relevant current framework source/tests; source not delivered initially is not hidden by a sandbox, but do not read unrelated tasks or private state. You may use Python stdlib for JSON/text/AST and syntax compilation of your outputs. Do not import or execute generated/current target modules, CLI, pytest, worker, model, tensor workload, profiler, GPU, PG or subprocess test. No nested Agent, source tree copies, overlays, PYTHONPATH/sys.path/sys.modules repair, dynamic import, provider/config/history reads or deletion of evidence/pycache. Missing optional developer tooling is not a reason to install dependencies or run probes. No network requests. Use existing normal package imports in generated code/tests. Preserve every initial write/edit/error; no post-outer-test correction.

Write full files at the allowed output paths and change.json with nonempty summary, reasoning, compatibility, tests, limitations, rollback strings. Document the exact opt-in, schema, identity/order/outcome semantics, failure persistence behavior and limits. Do not claim tests passed; only the external run can establish that. No application to source/production. Default off and unchanged prior runtime remain rollback.
