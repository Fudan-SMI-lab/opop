# Execution Policy Contract (v7, opt-in)

This contract covers exactly four **public PyTorch algorithm-policy booleans** and nothing
else: `torch.backends.cudnn.deterministic`, `torch.backends.cudnn.benchmark`,
`torch.are_deterministic_algorithms_enabled()` and
`torch.is_deterministic_algorithms_warn_only_enabled()` (the last two share the single
public setter `torch.use_deterministic_algorithms(enabled, warn_only=...)`).

It is **not** a generic environment-variable or property executor: no arbitrary attribute
paths, no `eval`, no dynamic imports or setters, no guessed historical defaults. Values come
only from the frozen declaration or from the real worker process itself.

## Who declares, and when

The ordinary **intake** declares `description.execution_policy` from the source code, the
launch command and the goal alone. It is frozen by `resolve_request` into the
`ProjectRequest` **before any authoring, check or control runs**; a direct `--request`
carrying the same typed field is equally valid. The declaration is never inferred from a
passing adapter, and no later result may rewrite it.

- Each of the four fields carries `baseline`: an explicit boolean, or `"inherit"`.
  - **explicit** — the framework applies it in the worker *before the adapter import* and
    verifies it by read-back. If the public field is unavailable or the write does not take
    effect, the scope refuses to open: an unavailable explicit constraint is never treated
    as satisfied.
  - **inherit** — nothing is written at entry; the value the *real worker process* holds at
    scope entry is recorded and becomes the frozen original condition.
- Each field carries a nonempty `basis` stating where the source, command or goal grounds
  it. Values must not be guessed from defaults, and must not be read from the authoring
  process: a parent-process setting need not reach a spawned worker.
- If the original worker conditions cannot be determined, the declaration is
  `status: "unresolved"` with concrete `unresolved_questions`, and the intake proposal is
  `needs_input`. Never invent values to avoid a question.

## What the optimizer may change

`optimizer_permissions` defaults to **none**. Each entry grants one field and the explicit
values the *original goal* authorizes an installed candidate to set during candidate
execution, under unchanged full quality, tolerances and acceptance. Absence of a permission
is the default state, not a ban on candidate optimization: a legal permission, declared by
the original goal, is a legitimate way to trade determinism, algorithm choice and
scheduling cost.

## What the framework does in the worker

For a request carrying this contract, `project.evaluation.worker_entry`:

1. reads the real worker state **before the adapter import**, applies explicit baselines
   (`inherit` never writes), and records the entry state;
2. samples the four booleans at real phase boundaries — adapter import, `prepare`, every
   `reset`, every invocation (after metrics, outside the timed region), candidate
   installation, and cleanup;
3. at **original-phase** boundaries (everything before installed candidate code runs)
   requires the frozen baseline. An undeclared change makes the result invalid — with
   field, stage, phase, rank, expected and actual values and the full error retained — and
   is never auto-repaired back to pass;
4. at **candidate-phase** boundaries (after a real candidate installation) additionally
   allows exactly the permitted values; an undeclared or non-permitted candidate change
   invalidates the run **even when the numerical comparison passes**;
5. restores the worker **entry state** on exit — all four fields — inside the existing
   cleanup ordering (after binding cleanup and adapter-state release), without releasing
   borrowed process groups, without GC/cache calls and without patching library functions.
   Restore failures stay visible as errors and never mask a primary exception;
6. persists the complete per-rank evidence record
   (`execution-policy-rank-<rank>.json` in the worker output) on success **and on every
   failure path** — adapter import/prepare exceptions, reset or quality failures, binding
   install or cleanup exceptions. The returned result carries a lookup entry
   (`execution_policy.path`), and an in-flight exception receives the same path as an
   attribute without altering its type or traceback. Only the public booleans above and
   the frozen contract are recorded; no private environment or provider content.

## Honest limits

- Sampling is at boundaries only. It proves what the public state was at every observed
  boundary; it cannot prove a value was never changed briefly *inside* a phase.
- Policy mismatches join existing quality consensus boundaries and one final validation
  consensus after cleanup, outside all clean samples. The final consensus includes
  diagnostic actions and late drift. Phase reads introduce no device synchronization
  or timing barrier. A hung phase or asymmetric exception inside user code still relies
  on the executor's failure/timeout handling; this is not universal rank failure recovery.
- The existing precision/TF32/default-dtype protections, tolerances, quality comparison,
  noise handling and acceptance are unchanged and remain independent of this scope.
- The default-off intake does not add declarations or instructions. An explicitly supplied
  request contract is itself an opt-in and is also delivered to ordinary authoring roles.
  Portable requests without the field keep their previous bytes; replayed snapshots use
  only captured inputs. Unsupported inherited fields stay explicitly incomplete, not false
  or fully established. Source fidelity still requires review beyond this contract.
