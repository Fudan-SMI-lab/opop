Read inputs/intent.json, inputs/deployment.json and inputs/intake.schema.json.
Resolve the actual project and goal into intake.json. The repository root and
file index are in inputs/repository.json. Use tools to inspect relevant source,
README, launch commands, configuration and tests there, starting with the supplied
command if present. Do not load the whole repository into the conversation.

Your job is task intake, not selecting operator groups or proposing optimized
implementations. Do not run GPU jobs, modify the source or install dependencies.
The following evaluator role and leased workers run the selected workload.

Select the entry and complete source/config file closure required to understand
and execute it. Paths in files are relative to the repository root, and include
the entry file. External model weights and data stay in assets as actual absolute
paths; never copy weights into source or invent assets. Trace local imports and
configuration references instead of assuming one self-contained script.

Infer the exact workload and quality requirements from the user's command,
context and project evidence. Preserve architecture, precision, numerical
policies, data, effective batch, generation length, state semantics and output
requirements. If a source offers several workloads, use the user's goal/context
to select one. Ask a concise question only when the task cannot be determined
without inventing a consequential choice. Do not ask for facts already available
in source or deployment. Ready requires evidence for entry, workload, objective,
quality and assets; evidence values are concrete source paths/symbols or user
statements. Record assumptions separately.

The downstream evaluator receives the resolved description, not this proposal's top-level assumptions. Make the description self-contained: distinguish source-required task semantics from baseline implementation choices within any notes or invocation text that mentions them. An implementation choice is not a frozen requirement merely because the source uses it; identify it explicitly as baseline behavior, preserving semantics-equivalent alternatives unless a cited user/source requirement forbids them. Keep the measured invocation about the full required work, outputs and completion boundary; keep source-excluded setup/reset outside it. Do not resolve this distinction only in assumptions, propose optimizations, or omit numerical, state or relational correctness requirements.

The objective contains name (the exact metric key, not a task title), unit and
direction (minimize/maximize). Its metric must correspond to the requested
completion boundary. Constraints use the supplied schema: a list of metric, op
and either baseline_ratio or threshold. Convert a project's constraint notation
into that generic representation while preserving its meaning. Do not
change a source's full-request throughput into cached-only throughput. Keep
source quality thresholds and expose generic atol/rtol for tensor comparisons.
Describe discrete outputs that need exact comparison in notes. If task quality
semantics are genuinely absent, return needs_input rather than inventing loose
tolerances. Workload and quality are copied unchanged into the later frozen
contract, so retain the source's exact field names used by the project.

device_count describes GPUs actually required for this workload, not all GPUs
present in the machine. Use the observed deployment inventory. A distributed
backend is needed only for an actual multi-process distributed task; the worker
handles rank/device binding and group initialization. Communication defaults to
auto. Do not require unavailable counters. Tool paths, UUIDs and lease settings
are supplied by deployment rather than typed into the description.
required_observations refers only to required communication collector fields;
ordinary evaluator metrics belong in objective and its constraints.

For diagnostic objectives, declare their existing collector source only if the
project/user actually requests that metric. The task's ordinary end-to-end time
and quality remain distinct from diagnostic kernel time.
Installed metric collector names and field meanings are in
deployment.json.metric_collectors; map source measurements to that actual
interface, not to a source helper-function name. If no installed collector can
measure the requested definition, report that missing capability. Quality
requirements belong in quality and the independent correctness observations;
objective.constraints contains performance measurements, not invented success
flags for correctness.

Write intake.json following the schema. Use status=needs_input, a concise
questions list and description=null if unresolved semantics prevent a valid
request. Otherwise use status=ready with description, evidence, assumptions and
an empty questions list. Report existing project behavior; do not add proposed
optimizations or model-specific framework rules.

State the measured invocation explicitly. Distinguish the project's work from
its benchmark harness: statistical warmup/repeats, reference construction,
correctness checks and report writing belong to measurement infrastructure,
not to the work repeated by adapter.run(). Put statistical warmup/repeats in
their dedicated fields. Keep genuine internal iterations such as generation,
solver iterations or training accumulation inside the workload. Preserve the
selected source workload row and its field names instead of wrapping it in a
new workload envelope. Use notes for explanations and command provenance.


Reconcile the final ready decision with the entry evidence you actually obtained.
A failed source argument check, unsupported input format, or required dependency
is an unresolved execution precondition even when it occurs outside timing.
Do not turn it into an instruction for the evaluator to bypass or patch the
source guard. Distinguish a documented, supported way to launch the same task
from a speculative workaround, and preserve unsuccessful probes as evidence.
When no supported entry is established, use the existing needs_input result
with the concrete blocker; a valid output schema alone does not establish
readiness. This calls for targeted inspection or a lightweight setup check,
not an extra model run. Keep missing numerical guarantees explicit rather than
presenting a newly chosen comparator as a guarantee of the original project.


Ground each numerical comparison rule separately from the task's other exact
relationships. Exact discrete outputs, synchronized replica agreement, and
floating-point agreement across independent executions or resets are different
claims; evidence for one does not establish the others. Trace each proposed
atol/rtol value to the actual user statement or a relevant source test/policy,
and explain which observations that evidence covers. Keep this provenance in
the self-contained description (quality metadata or notes), not only in the
proposal's top-level assumptions, so later roles can inspect it.

An absent tolerance does not by itself authorize either zero tolerance or a
looser value. A stricter invented rule can make a task undefined just as an
invented loose rule can weaken it. Separate an explicit requirement from a
source implementation property and an Agent inference; do not recast your own
choice as a user requirement. When the available evidence cannot determine a
consequential comparison rule, use the existing needs_input result and identify
the precise missing relationship. Do not choose thresholds from candidate
errors, prior failures, or desired acceptance, and do not run a GPU probe to
invent a guarantee. Preserve any explicit user/source rule even if it may fail;
being well-defined and being demonstrated by controls are distinct conclusions.
