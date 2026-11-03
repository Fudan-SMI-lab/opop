"""Frozen baseline and authorized changes for PyTorch's public algorithm-policy booleans.

One narrow, closable capability: the original worker's run-policy conditions
are fixed in a typed contract BEFORE any evaluator execution, and an optimizer
may deviate only inside the permissions that contract grants. Exactly four
public PyTorch booleans are in scope and nothing else:

  * ``torch.backends.cudnn.deterministic``
  * ``torch.backends.cudnn.benchmark``
  * ``torch.are_deterministic_algorithms_enabled()``
  * ``torch.is_deterministic_algorithms_warn_only_enabled()``

This is deliberately NOT a generic environment/property executor: no arbitrary
attribute paths, no eval, no dynamic imports or setters, no guessed historical
defaults. Baseline values come from the contract (explicit booleans, applied by
the framework before the adapter import) or from the real worker process at
scope entry (``inherit``, which never writes the flag). A field whose public
getter is absent or failing stays ``unsupported``/``read_error`` in the
evidence and is never coerced to ``False``; an explicit constraint on such a
field cannot be established and is refused rather than defaulted to satisfied.

The existing precision/TF32/default-datatype protections in the evaluator, its
tolerances, quality, noise and acceptance are untouched and remain independent
of this scope.

Boundary honesty: the framework samples these booleans at real phase
boundaries (scope entry, adapter import, prepare, reset, invocation, candidate
install, cleanup). Sampling cannot prove a value was never changed briefly
inside a phase; it records what the public state was at every observed
boundary, verbatim, on success and failure paths alike.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, StrictBool, model_validator

from kernel_optimizer.runtime.execution import write_json

SCHEMA_VERSION = "execution-policy.v1"
EVIDENCE_SCHEMA = "execution-policy-evidence.v1"
CONTRACT_NAME = "execution_policy_contract.md"

FieldName = Literal[
    "cudnn_deterministic",
    "cudnn_benchmark",
    "deterministic_algorithms",
    "deterministic_algorithms_warn_only",
]
# Fixed iteration order for every comparison and evidence record.
POLICY_FIELDS: tuple[str, ...] = (
    "cudnn_deterministic",
    "cudnn_benchmark",
    "deterministic_algorithms",
    "deterministic_algorithms_warn_only",
)
_ALGORITHMS_PAIR = ("deterministic_algorithms", "deterministic_algorithms_warn_only")

BASELINE_DESCRIPTION = (
    "Explicit public boolean baseline for one policy field, or 'inherit' to freeze whatever "
    "the real worker process holds when the execution scope opens (before the adapter import). "
    "'inherit' never writes the flag; the recorded worker entry value becomes the original condition."
)
BASIS_DESCRIPTION = (
    "Nonempty source/goal grounding for this field's baseline: where the source, launch command "
    "or goal determines the condition. Never a value guessed from defaults or read from the "
    "authoring process."
)
PERMISSION_DESCRIPTION = (
    "Values of this field the ORIGINAL goal authorizes an optimizer/candidate to set during "
    "installed-candidate execution. Default (absent) grants no change right at all."
)
EVIDENCE_SCOPE_NOTE = (
    "Public boolean algorithm-policy state sampled at framework phase boundaries only. "
    "Sampling does not prove a value was never changed briefly inside a phase; entries record "
    "exactly what the public getters returned at each observed boundary. Precision/TF32/"
    "default-dtype evidence lives in the separate, unchanged math-policy records. No private "
    "environment or provider content is collected."
)

UNRESOLVED_QUESTION = (
    "The source, launch command and goal alone did not determine the original worker "
    "conditions for every policy field; values were not guessed."
)


class ExecutionPolicyError(RuntimeError):
    """The declared original conditions could not be established at scope entry."""


class ExecutionPolicyRestoreError(RuntimeError):
    """Scope exit could not restore the worker entry state (details retained in evidence)."""


class PolicyFieldDeclaration(BaseModel):
    model_config = ConfigDict(extra="forbid")
    field: FieldName
    baseline: Union[StrictBool, Literal["inherit"]] = Field(description=BASELINE_DESCRIPTION)
    basis: str = Field(min_length=1, description=BASIS_DESCRIPTION)

    @model_validator(mode="after")
    def meaningful_basis(self):
        if not self.basis.strip():
            raise ValueError("policy basis must contain source/goal grounding")
        return self


class PolicyPermission(BaseModel):
    model_config = ConfigDict(extra="forbid")
    field: FieldName
    values: tuple[StrictBool, ...] = Field(min_length=1, description=PERMISSION_DESCRIPTION)

    @model_validator(mode="after")
    def distinct_values(self):
        if len(set(self.values)) != len(self.values):
            raise ValueError("optimizer permission values must be distinct")
        return self


class ExecutionPolicyContract(BaseModel):
    """Typed, frozen declaration; strict structure, no unknown fields, no coerced booleans."""

    model_config = ConfigDict(extra="forbid")
    schema_version: Literal["execution-policy.v1"] = SCHEMA_VERSION
    status: Literal["declared", "unresolved"]
    fields: tuple[PolicyFieldDeclaration, ...] = ()
    optimizer_permissions: tuple[PolicyPermission, ...] = ()
    unresolved_questions: tuple[str, ...] = ()

    @model_validator(mode="after")
    def consistent(self):
        if any(not question.strip() for question in self.unresolved_questions):
            raise ValueError("unresolved questions must be nonempty")
        names = [item.field for item in self.fields]
        if len(set(names)) != len(names):
            raise ValueError("duplicate policy field declarations")
        permissions = [item.field for item in self.optimizer_permissions]
        if len(set(permissions)) != len(permissions):
            raise ValueError("duplicate optimizer permissions")
        if self.status == "declared":
            if set(names) != set(POLICY_FIELDS):
                raise ValueError(
                    "a declared contract must declare exactly once each of " + str(list(POLICY_FIELDS)))
            if self.unresolved_questions:
                raise ValueError("a declared contract carries no unresolved questions")
        else:
            if not self.unresolved_questions:
                raise ValueError("an unresolved contract must state its unresolved_questions")
            if names:
                raise ValueError("an unresolved contract must not freeze field baselines")
            if self.optimizer_permissions:
                raise ValueError("optimizer permissions require a declared baseline contract")
        return self

    def explicit_baselines(self) -> dict[str, bool]:
        return {item.field: item.baseline for item in self.fields if item.baseline != "inherit"}


def contract_text() -> str:
    """The additive agent-facing contract, delivered as an ordinary input."""
    return Path(__file__).with_name(CONTRACT_NAME).read_text(encoding="utf-8")


# -- public state access -----------------------------------------------------


def read_policy_state(torch_module: Any) -> dict[str, dict[str, Any]]:
    """Read the four public booleans without initializing CUDA or writing anything.

    Each field independently reports ``ok`` (with its boolean value),
    ``unsupported`` (the public API is absent on this build) or ``read_error``
    (a supported getter failed). Read failures are recorded, never silenced and
    never coerced to ``False``.
    """
    def cudnn(name: str) -> Callable[[], bool]:
        def read():
            return getattr(torch_module.backends.cudnn, name)
        return read

    readers: dict[str, Callable[[], bool]] = {
        "cudnn_deterministic": cudnn("deterministic"),
        "cudnn_benchmark": cudnn("benchmark"),
        "deterministic_algorithms": lambda: torch_module.are_deterministic_algorithms_enabled(),
        "deterministic_algorithms_warn_only": lambda: torch_module.is_deterministic_algorithms_warn_only_enabled(),
    }
    state: dict[str, dict[str, Any]] = {}
    for field in POLICY_FIELDS:
        try:
            value = readers[field]()
        except AttributeError as exc:
            state[field] = {"status": "unsupported", "error": f"AttributeError: {exc}"}
        except Exception as exc:
            state[field] = {"status": "read_error", "error": f"{type(exc).__name__}: {exc}"}
        else:
            if isinstance(value, bool):
                state[field] = {"status": "ok", "value": value}
            else:
                state[field] = {"status": "unsupported",
                                "error": f"non-boolean public value: {type(value).__name__}"}
    return state


def _write_cudnn(torch_module: Any, name: str, value: bool) -> None:
    setattr(torch_module.backends.cudnn, name, value)


def _write_algorithms_pair(torch_module: Any, enabled: bool, warn_only: bool) -> None:
    # The only public setter for both members of the pair; one call restores both.
    torch_module.use_deterministic_algorithms(enabled, warn_only=warn_only)


# -- the worker-side scope ---------------------------------------------------


class ExecutionPolicyScope:
    """Framework-owned policy scope around one evaluator worker entry.

    Entry (before the adapter import): the real worker state is read; explicit
    baselines are applied and verified by read-back (``inherit`` never writes).
    Every phase boundary is then sampled; original-phase boundaries must equal
    the frozen baseline, candidate-phase boundaries may additionally take a
    contract-permitted value. Exit restores the entry state and persists the
    complete record, including on failure paths. The scope never touches the
    process group, never forces garbage collection or cache flushes, and never
    patches library functions; it only reads and writes the four public flags.
    """

    def __init__(self, *, context: dict, contract: ExecutionPolicyContract, torch_module: Any):
        self.contract = contract
        self.torch = torch_module
        self.rank = int(context["rank"])
        self.action = context.get("parameters", {}).get("action")
        self.evidence_path = Path(context["output"]) / f"execution-policy-rank-{self.rank}.json"
        self.permissions = {item.field: frozenset(item.values) for item in contract.optimizer_permissions}
        self.explicit = contract.explicit_baselines()
        self.entry = read_policy_state(torch_module)
        self.applied: list[dict[str, Any]] = []
        self.samples: list[dict[str, Any]] = []
        self.violations: list[dict[str, Any]] = []
        self._occurrences: dict[str, int] = {}
        self.window = False
        self.restore_record: dict[str, Any] | None = None
        self.entry_failure: str | None = None
        self._finalized = False
        self._entry_write_attempted = False
        try:
            self._apply_explicit()
        except BaseException as error:
            # Construction can fail after one setter already succeeded. Keep
            # the ORIGINAL entry snapshot and unwind this partial scope too.
            self.entry_failure = f"{type(error).__name__}: {error}"
            if not self._entry_write_attempted:
                state = read_policy_state(self.torch)
                self.restore_record = {"attempted": [], "skipped": [], "failures": [],
                    "reason": "baseline refused before any setter",
                    "state_before_restore": state, "state_after_restore": state}
            try:
                self.finalize()
            except BaseException as cleanup_error:
                cleanup_error.primary_failure = error
                raise cleanup_error from error
            raise

    # -- entry ------------------------------------------------------------
    def _apply_explicit(self) -> None:
        for field in POLICY_FIELDS:
            if field not in self.explicit:
                continue
            entry = self.entry[field]
            if entry["status"] != "ok":
                raise ExecutionPolicyError(
                    f"cannot establish the declared baseline {field}={self.explicit[field]!r}: the "
                    f"public field is {entry['status']} in this worker "
                    f"({entry.get('error', 'no further detail')}); an unavailable explicit "
                    "constraint is never treated as satisfied")
        writes: dict[str, bool] = {}
        for field in ("cudnn_deterministic", "cudnn_benchmark"):
            if field in self.explicit:
                writes[field] = self.explicit[field]
        if any(field in self.explicit for field in _ALGORITHMS_PAIR):
            # The pair shares one setter: the member not declared explicitly
            # keeps its real entry value, read above; nothing is guessed.
            for other in _ALGORITHMS_PAIR:
                if self.entry[other]["status"] != "ok":
                    raise ExecutionPolicyError(
                        f"applying an explicit deterministic-algorithms baseline requires a "
                        f"readable current value for {other}, which is "
                        f"{self.entry[other]['status']} in this worker")
            writes["deterministic_algorithms"] = self.explicit.get(
                "deterministic_algorithms", self.entry["deterministic_algorithms"]["value"])
            writes["deterministic_algorithms_warn_only"] = self.explicit.get(
                "deterministic_algorithms_warn_only", self.entry["deterministic_algorithms_warn_only"]["value"])
        try:
            self._entry_write_attempted = bool(writes)
            for field in ("cudnn_deterministic", "cudnn_benchmark"):
                if field in writes:
                    _write_cudnn(self.torch, "deterministic" if field == "cudnn_deterministic" else "benchmark",
                                 writes[field])
            if "deterministic_algorithms" in writes:
                _write_algorithms_pair(self.torch, writes["deterministic_algorithms"],
                                       writes["deterministic_algorithms_warn_only"])
        except Exception as exc:
            raise ExecutionPolicyError(
                f"applying the declared execution-policy baseline failed: {type(exc).__name__}: {exc}") from exc
        readback = read_policy_state(self.torch)
        for field, value in writes.items():
            observed = readback[field]
            if observed["status"] != "ok" or observed["value"] != value:
                raise ExecutionPolicyError(
                    f"declared baseline {field}={value!r} did not take effect (read back "
                    f"{observed.get('status')}: {observed.get('value', observed.get('error'))})")
            self.applied.append({"field": field, "value": value, "readback": "matched",
                                 "origin": "explicit" if field in self.explicit else "pair-companion"})

    # -- observation --------------------------------------------------------
    def _baseline(self, field: str) -> bool | None:
        if field in self.explicit:
            return self.explicit[field]
        entry = self.entry[field]
        return entry.get("value") if entry["status"] == "ok" else None

    def _record(self, sample: dict[str, Any], *, kind: str, field: str, stage: str, occurrence: int,
                phase: str, expected: Any, actual: Any, error: str) -> None:
        violation = {"kind": kind, "field": field, "stage": stage, "occurrence": occurrence,
                     "phase": phase, "rank": self.rank, "expected": expected, "actual": actual,
                     "error": error[:2000]}
        sample.setdefault("violations", []).append(violation)
        self.violations.append(violation)

    def observe(self, stage: str) -> None:
        """Sample the public booleans at one phase boundary (never inside a timed region)."""
        current = read_policy_state(self.torch)
        occurrence = self._occurrences.get(stage, 0)
        self._occurrences[stage] = occurrence + 1
        phase = "candidate" if self.window else "original"
        sample = {"stage": stage, "occurrence": occurrence, "phase": phase, "values": current}
        for field in POLICY_FIELDS:
            now = current[field]
            baseline = self._baseline(field)
            if now["status"] != "ok":
                if self.entry[field]["status"] == "ok" and baseline is not None:
                    self._record(sample, kind="policy_read_error", field=field, stage=stage,
                                 occurrence=occurrence, phase=phase, expected=baseline, actual=None,
                                 error=(f"public policy field {field} became unreadable at {stage} "
                                        f"({now['status']}: {now.get('error')}), so drift can no "
                                        "longer be excluded"))
                # A field unreadable since entry is recorded verbatim; nothing to compare.
                continue
            if baseline is None or now["value"] == baseline:
                continue
            if phase == "original":
                self._record(sample, kind="undeclared_baseline_change", field=field, stage=stage,
                             occurrence=occurrence, phase=phase, expected=baseline, actual=now["value"],
                             error=(f"{field} changed from the frozen original value {baseline!r} to "
                                    f"{now['value']!r} at {stage} (occurrence {occurrence}); the frozen "
                                    "contract grants no optimizer permission at an original boundary"))
                continue
            allowed = self.permissions.get(field)
            if allowed is not None and now["value"] in allowed:
                continue
            kind = "undeclared_candidate_change" if allowed is None else "candidate_value_not_permitted"
            expected: Any = baseline if allowed is None else sorted(allowed)
            self._record(sample, kind=kind, field=field, stage=stage, occurrence=occurrence,
                         phase=phase, expected=expected, actual=now["value"],
                         error=(f"{field}={now['value']!r} at {stage} (occurrence {occurrence}) is not "
                                f"an authorized candidate value (baseline {baseline!r}, permitted "
                                f"{sorted(allowed) if allowed is not None else []})"))
        self.samples.append(sample)

    def enter_candidate_window(self) -> None:
        """Installed candidate code first became reachable; later boundaries are candidate-phase."""
        self.window = True

    @property
    def ok(self) -> bool:
        return not self.violations

    def summary(self) -> dict[str, Any]:
        unknown = [field for field, state in self.entry.items() if state["status"] != "ok"]
        return {"path": str(self.evidence_path),
                "status": "violated" if self.violations else ("incomplete" if unknown else "ok"),
                "unestablished_fields": unknown,
                "violations": [dict(item) for item in self.violations],
                "scope": EVIDENCE_SCOPE_NOTE}

    # -- exit ---------------------------------------------------------------
    def _restore(self) -> None:
        attempted: list[str] = []
        skipped: list[dict[str, str]] = []
        failures: list[dict[str, Any]] = []
        state_before = read_policy_state(self.torch)
        if all(self.entry[field]["status"] == "ok" for field in _ALGORITHMS_PAIR):
            try:
                _write_algorithms_pair(self.torch, self.entry["deterministic_algorithms"]["value"],
                                       self.entry["deterministic_algorithms_warn_only"]["value"])
                attempted.extend(_ALGORITHMS_PAIR)
            except BaseException as exc:
                failures.append({"fields": list(_ALGORITHMS_PAIR),
                                 "error": f"{type(exc).__name__}: {exc}"})
        else:
            skipped.extend({"field": field, "reason": self.entry[field]["status"]}
                           for field in _ALGORITHMS_PAIR if self.entry[field]["status"] != "ok")
        for field, flag in (("cudnn_deterministic", "deterministic"), ("cudnn_benchmark", "benchmark")):
            if self.entry[field]["status"] != "ok":
                skipped.append({"field": field, "reason": self.entry[field]["status"]})
                continue
            try:
                _write_cudnn(self.torch, flag, self.entry[field]["value"])
                attempted.append(field)
            except BaseException as exc:
                failures.append({"field": field, "error": f"{type(exc).__name__}: {exc}"})
        state_after = read_policy_state(self.torch)
        for field in attempted:
            result = state_after[field]
            if result["status"] != "ok" or result["value"] != self.entry[field]["value"]:
                failures.append({"field": field,
                                 "error": (f"restore read-back mismatch: expected "
                                           f"{self.entry[field]['value']!r}, read {result.get('status')} "
                                           f"{result.get('value', result.get('error'))}")})
        self.restore_record = {"attempted": attempted, "skipped": skipped, "failures": failures,
                               "state_before_restore": state_before, "state_after_restore": state_after}

    def _persist(self) -> None:
        record = {"schema_version": EVIDENCE_SCHEMA, "rank": self.rank, "action": self.action,
                  "contract": self.contract.model_dump(mode="json"),
                  "entry_state": self.entry, "applied_baselines": self.applied,
                  "samples": self.samples, "violations": self.violations,
                  "restore": self.restore_record, "evidence_scope": EVIDENCE_SCOPE_NOTE}
        if self.entry_failure is not None:
            record["entry_failure"] = self.entry_failure
        write_json(self.evidence_path, record)

    def finalize(self) -> None:
        """Restore entry state and persist evidence; never masks a primary exception.

        Runs as a cleanup callback of the evaluator's resource stack, so every
        failure path (adapter import/prepare exceptions, reset or quality
        failure, binding install or cleanup exceptions) persists its evidence.
        A restore/persistence failure raises so it cannot become a silent
        success; the surrounding stack keeps any in-flight primary exception
        inspectable, and the in-flight exception itself is given the evidence
        path as an attribute without altering its type or traceback.
        """
        if self._finalized:
            return
        self._finalized = True
        if self.entry_failure is None:
            self.observe("cleanup")
        restore_error: BaseException | None = None
        try:
            if self.restore_record is None:
                self._restore()
        except Exception as exc:
            self.restore_record = self.restore_record or {"attempted": [], "skipped": [],
                                                          "failures": [], "unexpected": str(exc)}
            restore_error = exc
        persist_error: BaseException | None = None
        try:
            self._persist()
        except Exception as exc:
            persist_error = exc
        in_flight = sys.exc_info()[1]
        if in_flight is not None:
            try:
                in_flight.execution_policy_evidence = str(self.evidence_path)  # lookup entry
            except Exception:
                pass
        failures = (self.restore_record or {}).get("failures") or []
        if failures or restore_error is not None or persist_error is not None:
            details = "; ".join(f"{item.get('field') or item.get('fields')}: {item.get('error')}"
                                for item in failures if isinstance(item, dict))
            message = "execution-policy scope failed to restore the worker entry state"
            if details:
                message += f": {details}"
            if restore_error is not None:
                message += f"; restore raised {type(restore_error).__name__}: {restore_error}"
            if persist_error is not None:
                message += f"; evidence persistence also failed: {type(persist_error).__name__}: {persist_error}"
            raise ExecutionPolicyRestoreError(message) from (restore_error or in_flight or persist_error)


def attach(context: dict, request: dict, resources, torch_module: Any) -> ExecutionPolicyScope | None:
    """Open the scope when the frozen request carries a contract; None keeps old behaviour.

    Called by the generic evaluator entry BEFORE the adapter import. The
    contract bytes are revalidated here (strict structure, booleans and
    combinations), so a frozen request can never widen itself after intake.
    """
    data = request.get("execution_policy") if isinstance(request, dict) else None
    if data is None:
        return None
    contract = ExecutionPolicyContract.model_validate(data)
    if contract.status != "declared":
        raise ValueError("a frozen request cannot carry an unresolved execution_policy; "
                         "resolve the intake questions in a new intake instead")
    scope = ExecutionPolicyScope(context=context, contract=contract, torch_module=torch_module)
    if resources is not None:
        # Registered first => unwound last, after every binding close and the
        # adapter-state release, inside the existing cleanup ordering.
        resources.callback(scope.finalize)
    return scope


# -- additive instructions for the ordinary generations -----------------------

INTAKE_INSTRUCTION = """

This intake enables the execution policy contract. Read
inputs/execution-policy-contract.md and inputs/execution-policy.schema.json, then declare
description.execution_policy from the SOURCE CODE, the launch command and the goal alone:
- one declaration for exactly each of the four public PyTorch algorithm-policy booleans,
  each with a nonempty basis stating where the source, command or goal determines it;
- "inherit" freezes whatever the real worker process holds when the execution scope opens
  and never writes the flag; an explicit boolean is applied by the framework before the
  adapter import and verified by read-back;
- do NOT decide values by reading these flags in your own process (a parent-process setting
  need not reach a spawned worker) and do NOT guess historical defaults;
- optimizer_permissions default to none; grant a field/value pair only when the ORIGINAL
  goal itself authorizes that tradeoff under unchanged full quality;
- if the original worker conditions cannot be determined from the supplied material, use
  status "unresolved" with concrete unresolved_questions (also listed in the proposal's
  questions) and make the proposal needs_input instead of inventing values.
"""

EVALUATOR_INSTRUCTION = """

This preparation carries a frozen execution_policy contract (inputs/execution-policy.json,
also inside inputs/request.json); read inputs/execution-policy-contract.md. The framework
applies explicit baselines before importing your adapter, samples the four public booleans
at real phase boundaries (import, prepare, reset, invocation, candidate install, cleanup)
and restores the worker entry state on exit. An undeclared change at an original boundary
invalidates the run and is never auto-repaired: do not set or restore these flags in
prepare/reset as a reaction to a failed check, and only touch them inside a single
invocation when the source semantics genuinely require it. Installed candidates may change
a flag only inside the contract's optimizer_permissions. Your understanding.json must not
carry an execution_policy field; the contract is frozen in the request before authoring.
"""

NOTE_FOR_CANDIDATE_ROLES = (
    " Read inputs/execution-policy-contract.md before changing any public run-policy flag: "
    "only the frozen request's execution_policy (its optimizer_permissions) authorizes "
    "candidate changes, the framework restores worker entry state at cleanup, and an "
    "undeclared change invalidates the run even when the numerical comparison passes."
)
