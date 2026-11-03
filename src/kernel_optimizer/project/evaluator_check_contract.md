# Evaluator authoring check: additive contract (opt-in)

`inputs/evaluator-check-command.json` and this file are ordinary immutable
inputs of the SAME project-evaluator session. They appear only when the
controller enabled `project_defaults.evaluator_check` for this preparation.
An opt-in instruction appended to the unchanged base role prompt directs you
to these inputs. They change no request, quality threshold or measurement
policy and add no role. A replayed generation snapshot keeps the
inputs captured with it; a replay never silently gains or loses this
capability, and frozen evidence is never replaced by it.

## When to call the command

Calling the command is an explicit tool decision. The framework never calls it
for you, never retries it and never regenerates the evaluator because of its
result. It runs from this sandbox (the advertised command ends with
`--sandbox .`) and reads the CURRENT saved `adapter.py` and
`understanding.json`:

* Save both files first; a call reads whatever is saved at that moment.
* The check refuses to run while `missing_information` is nonempty. Resolve
  missing semantics through the ordinary readiness path instead of rewording
  `understanding.json`.
* The advertised context filename pins its exact content hash. A modified
  frozen request, source snapshot or context is rejected before any
  worker launch; use the current ordinary preparation instead.

Each invocation stages your exact submitted bytes with their hashes, then runs
at most ONE original-controls endpoint through the actual LocalExecutor and
`project.evaluation.worker_entry`, on the request's leased devices,
distributed backend, frozen source snapshot and worker timeout: real
prepare/reset/run/observe, reference generation, reset controls, identity and
negative controls, and clean measurement with the unchanged request/quality
protocol. There is no CPU substitution for device work, no shortened
surrogate, no collector, no retry loop and no automatic second endpoint
inside one invocation.

## Reading the result

The result JSON (also persisted at `result_path`, with the full raw evidence
beside it: `worker-result.json`, the `controls/` receipt, per-rank results and
logs, and any produced reference artifacts) distinguishes:

* `worker_status` - the worker process/receipt status (`passed`, `failed`, or
  `not_run` when validation refused the launch);
* `controls_valid` - whether the real controls passed on every rank;
* `published` / `accepted` - always false: a check never publishes a revision,
  never accepts a baseline, never writes `prepared.json`,
  `evaluator-output.json` or the current pointer, and never consumes the
  preparation's own reference as its own;
* `frozen_context_unchanged` / `current_unchanged` - before/after byte-identity
  checks for the context, request, source manifest and artifacts, preparation
  outputs and current pointer. This is not filesystem isolation or proof that
  nothing was temporarily changed and restored during execution.

A worker crash, timeout, rank traceback or quality failure is returned intact
so you can reason from the actual evidence; no failure is converted into zero
metrics or a passed label, and a failure is never permission for the
controller to run further controls. If you need another check, fix the
evaluator and call the command again explicitly.

## What a pass does not prove

A passing check is self-consistency evidence only. It does not prove fidelity
to the original task, and an ordinary output schema does not prove observation
coverage. Reconcile the ACTUAL per-step and full-state observation code in
`observe()` (and any `set_mode` capture path) with the source and the frozen
goal: every requested state - per-step outputs, full logits or gradients, all
required tokens and relational checks, on every rank - must be produced by
code, not represented by prose, rounded summaries or only the final state.
Compare your observation code against the source's own outputs before
trusting a green check. The independent original controls that ordinary
preparation runs after generation still decide acceptance.

`result_path` is return-only: the printed JSON and the persisted
`result.json` agree except for that one field.
