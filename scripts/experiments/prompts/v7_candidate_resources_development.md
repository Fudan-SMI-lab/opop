Implement a generic candidate-owned resource lifecycle API in the real framework.
This is executable framework development, not a report, workload optimizer, or
repair of an old candidate. Read the supplied task, evidence, current source and
worker environment. Independently derive the API and implementation.

The observed generic gap: BindingSession restores replacements and drops its
references, but candidate build(context) has no explicit way to register owned
resource teardown. A native captured-collective optimization achieved full-quality
independent speedup but had earlier process-group teardown timeouts; its eventual
workaround globally wrapped destroy_process_group. That workaround is not supplied
and must not be copied. Improve the framework so future Agents can own and release
resources without monkeypatching process-global teardown, garbage collection or
guessing how to shut down borrowed objects. This is issue-informed development;
neither the cause of every hang nor universal CUDA/NCCL lifetime safety is proved.

Required behavior:
- Add an explicit, documented build(context) facility for a candidate to register
  its own cleanup callbacks/resources. It must be usable during build and later
  lazy initialization by that same session. Old build dictionaries, replacement
  mapping return values, roles and candidates remain compatible. No implicit
  resource introspection, arbitrary close/reset calls on borrowed objects, GPU
  synchronization/collectives, default-PG destruction, GC, empty_cache or global
  monkeypatch added by the framework. Resource-specific completion and cleanup
  are the registering owner's responsibility, documented truthfully.
- Bound ownership to the actual BindingSession. Cleanup occurs after the final
  invocation/observation and outside clean timed regions, before adapter state
  release and the outer worker's default process-group teardown. It must also
  execute on partial build/install failure and workload/quality failure, including
  composed bundles. Preserve the existing evaluator's ordering and failure paths.
- Specify ordering, once-only/idempotent close, registration after close,
  reentrant cleanup and reference release. All registered cleanup and existing
  patch/hook restoration must be attempted even if one cleanup fails. Do not
  silently turn cleanup failures into successful quality/worker/acceptance.
  Keep a primary execution failure and cleanup failures inspectable through
  normal exception propagation/chaining or aggregation. Do not retain callbacks
  or their resource/state closures after close merely for reporting.
- Expose the actual new API to the ordinary candidate and joint optimizer roles
  through a NEW additive candidate resource contract input; selection may receive
  it where relevant. Existing binding_contract.md and all used role MD files
  must remain byte-identical. New inputs must enter ordinary immutable generation
  snapshots; replay must use saved inputs, not inject today's API into an old
  snapshot. No new Agent/report role, extra generation, collector, GPU execution,
  noise/quality/coverage/policy/measurement change, retries or publication.
- Keep zero-registration legacy behavior and hot invocation paths unchanged as
  far as practicable. Do not introduce a new execution strategy or handwritten
  task optimizer. The API permits owners to release resources; it does not claim
  to solve asynchronous rank failures, every cycle, or arbitrary borrowed state.

Allowed outputs are complete replacement files listed in inputs/task.json:
binding.py, agents.py, resource_lifecycle.py and candidate_resource_contract.md
under src/kernel_optimizer/project, tests/test_v7_candidate_resources.py, and
change.json. Use a new focused lifecycle module if helpful; it must be nonempty.
No evaluation/worker/global config changes are authorized in this batch. The
current evaluator already registers binding.close before calling install and
closes bundles before releasing state. If these allowed boundaries cannot support
the requested contract honestly, record the concrete limitation; do not work
around it by editing other files or fabricating passing tests.

Tests must verify public behavior, not private implementation shape. Exercise
real BindingSession installation/invocation/close with tiny CPU-owned resources;
actual evaluator entry boundaries where useful; registration during build and
lazy invocation; parent/child unwind; partial install and workload exceptions;
cleanup failure plus restoration of all bindings; double/reentrant close;
late registration; strong-reference release without forced GC. Check old candidate
behavior and truthful error propagation. Test new contract delivery/snapshot/replay
with an appropriate controlled provider response, not a fake worker execution.
CPU tests are API/ordering evidence, not CUDA Graph/NCCL/performance proof. Do not
add a new benchmark or another full integration program. Existing real CPU Gloo
regression tests will run in the outer fixed suite.

The controller already copied only small source/tests into immutable original
and isolated revision BEFORE generation. After generation it checks unchanged
baseline/production/inputs, applies exactly the allowed outputs to the NEW
revision, runs the fixed existing CPU suite once on original and once plus your
new tests on revision. This new feature does not require a manufactured failure
on old code. Any outer runtime failure stops with no automatic Agent repair,
rerun or application. Implement carefully from the supplied sources.

During this role do not run pytest, worker/CLI/integration endpoints or GPU/PG
execution. Syntax-check your own output files if needed; targeted read-only
source/API inspection is allowed. Do not create package copies, overlays,
conftest injection, sys.modules or PYTHONPATH/sys.path workarounds, copy docs or
repositories, change source/production/old isolated checkouts even temporarily,
delete evidence, install anything, use nested Agents, read provider files or
old histories/candidates/workload artifacts. No credentials or private config
body belongs in output. Do not use guessed closed-case fixes. Keep work within
the supplied output directory. Standard generation syntax/output-contract repair
is allowed by the controller; no runtime repair loop is allowed.

change.json must contain nonempty strings summary, reasoning, compatibility,
tests, limitations and rollback. Describe the actual output implementation,
remaining uncertainty and how old code stays usable. Do not claim the outer
tests ran, native safety, performance gain or production application.
