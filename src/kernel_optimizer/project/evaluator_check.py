"""Agent-invoked evaluator authoring checks through the same frozen bindings and leased workers.

This is evidence during authoring, not a search loop or an acceptance
operation. Each invocation preserves the submitted bytes and its own worker
result, runs at most one original-controls endpoint, and never publishes,
never overwrites preparation outputs and never replaces the independent
original controls that ordinary preparation runs after generation. The
validation, contract, staging and execution helpers below are the same
boundaries the ordinary ProjectWorkflow path uses, so an authoring check
cannot diverge from formal preparation semantics.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import traceback
from uuid import uuid4

from kernel_optimizer.runtime.execution import write_json

CONTRACT_NAME = "evaluator_check_contract.md"
STARTED = "PROJECT_EVALUATOR_CHECK_STARTED"
FINISHED = "PROJECT_EVALUATOR_CHECK_FINISHED"
AUTHORING_INSTRUCTION = """

This preparation enables evaluator authoring checks. Read
inputs/evaluator-check-command.json and inputs/evaluator-check-contract.md.
The advertised command is the sole exception to the base prompt's prohibition
on GPU jobs during authoring: you may explicitly invoke it on your CURRENT saved
adapter.py and understanding.json using the frozen request's leased devices.
Do not substitute a CPU probe for that device evidence, change the frozen task,
launch workers outside this command, or infer source fidelity from a passed check.
The final ordinary controls remain independent; the controller does not retry or
regenerate after failure. This capability is optional, not a requirement to pass
by repeatedly changing the evaluator.
"""
# Preparation-owned outputs a check must leave byte-identical.
FROZEN_RUN_FILES = ("request.json", "source-inputs.json", "prepared.json",
                    "evaluator-output.json", "needs-input.json")


def contract_text() -> str:
    """The additive authoring contract, delivered as an ordinary input."""
    return Path(__file__).with_name(CONTRACT_NAME).read_text(encoding="utf-8")


def capability(output: Path) -> str:
    """Publish a fixed context without provider settings or credentials."""
    value = {"run": str(output),
             "request_sha256": hashlib.sha256((output / "request.json").read_bytes()).hexdigest(),
             "source_inputs_sha256": hashlib.sha256((output / "source-inputs.json").read_bytes()).hexdigest()}
    raw = json.dumps(value, indent=2).encode("utf-8")
    # The digest in the advertised, snapshotted argv pins these exact bytes.
    # Keep prior contexts intact when another generation is explicitly opened.
    digest = hashlib.sha256(raw).hexdigest()
    context = output / "evaluator-check-contexts" / (digest + ".json")
    context.parent.mkdir(parents=True, exist_ok=True)
    if context.exists():
        if context.read_bytes() != raw:
            raise ValueError("evaluator check context changed")
    else:
        with context.open("xb") as stream:
            stream.write(raw)
    # The authoring process may inherit another checkout's PYTHONPATH and runs
    # from its own sandbox. Bind the advertised command to the controller's
    # imported source tree, just as LocalExecutor does for its workers. Keep
    # cwd unchanged so --sandbox . still refers to the saved author files.
    source_root = str(Path(__file__).resolve().parents[2])
    bootstrap = ("import runpy, sys; "
                 f"sys.path.insert(0, {source_root!r}); "
                 f"runpy.run_module({__name__!r}, run_name='__main__')")
    return json.dumps({"command": [sys.executable, "-c", bootstrap, "--context", str(context.resolve()),
                                   "--sandbox", "."],
                       "parameters": "No parameters; the command reads the CURRENT saved adapter.py and understanding.json from the sandbox directory.",
                       "purpose": "Run the saved adapter.py and understanding.json through ONE original-controls endpoint (reset, identity, negative control, clean measurement) via the actual LocalExecutor and project.evaluation.worker_entry on the request's leased devices, distributed backend, frozen source snapshot and worker timeout. No publication, retry, regeneration, collector, parameter search or acceptance.",
                       "evidence": "Result retains adapter/understanding hashes, full worker files and the receipt exactly as measured: each rank's recorded samples (tails included), metric names/values and metric samples, setup timing, math-policy observations, controls checks, reference and failed-observation artifact provenance, rank binding, framework source, exit codes and process-failure tracebacks; fields the worker did not produce stay null rather than defaulted. A passing self-consistency check does not prove fidelity to the original task or completeness of observations, and CPU probes are not device evidence.",
                       "interpretation": "Unpaired authoring evidence; the independent original controls after generation remain required."}, indent=2)


# -- shared preparation boundaries -----------------------------------------


def build_contract(request, understanding: dict):
    """The frozen task contract, shared with ordinary preparation."""
    from kernel_optimizer.models.objective import AggregationSpec, ObjectiveSpec, RequiredMetric
    from kernel_optimizer.models.project import ProjectContract
    objective = ObjectiveSpec(name=request.objective["name"], unit=request.objective["unit"],
        direction=request.objective["direction"], required_metrics=(RequiredMetric(name=request.objective["name"], unit=request.objective["unit"]),),
        aggregation=AggregationSpec(kind="sum"), improvement_threshold=float(request.objective.get("improvement_threshold", 0)))
    return ProjectContract(id="task", goal=request.goal, objective=objective,
        workload=request.workload, quality=request.quality, completion=understanding["completion"],
        invariants=tuple(understanding["invariants"]), state_protocol=understanding["state_protocol"],
        frozen_files=("opop_adapter.py", "opop_evaluate.py"), world_size=len(request.devices) if request.distributed_backend else 1)


def validate_understanding(request, understanding_json: bytes) -> dict:
    """Schema, frozen request fields and contract construction in one place."""
    from kernel_optimizer.project.request import ProjectUnderstanding
    understanding = ProjectUnderstanding.model_validate_json(understanding_json).model_dump()
    for field in ("objective", "workload", "quality"):
        if understanding.get(field) != getattr(request, field):
            raise ValueError(f"Agent changed frozen {field}")
    for field in ("completion", "state_protocol", "invariants", "missing_information"):
        if field not in understanding:
            raise ValueError(f"understanding.json omitted {field}")
    build_contract(request, understanding)
    return understanding


def validate_saved_outputs(request, directory: Path) -> dict:
    """The ordinary generation validator: understanding schema/frozen fields and adapter syntax."""
    understanding = validate_understanding(request, (directory / "understanding.json").read_bytes())
    compile((directory / "adapter.py").read_bytes(), "adapter.py", "exec")
    return understanding


def stage_source_snapshot(sources: dict, adapter_bytes: bytes, source: Path) -> None:
    """Write the immutable execution snapshot the original controls run from."""
    source.mkdir(parents=True)
    for name, content in sources.items():
        path = source / name
        if not path.resolve().is_relative_to(source.resolve()):
            raise ValueError(f"source path escapes snapshot: {name}")
        if name in {"opop_adapter.py", "opop_evaluate.py"}:
            raise ValueError(f"source path collides with evaluator: {name}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    (source / "opop_adapter.py").write_bytes(adapter_bytes)
    (source / "opop_evaluate.py").write_text("from kernel_optimizer.project.evaluation import worker_entry as run\n")


def controls_files(sources: dict) -> list[str]:
    return [*sources, "opop_adapter.py", "opop_evaluate.py"]


def controls_execution(request, materialized: Path, output: Path):
    """The one original-controls ExecutionRequest formal preparation also runs."""
    from kernel_optimizer.runtime.execution import ExecutionRequest
    return ExecutionRequest(entry=materialized / "opop_evaluate.py", cwd=materialized,
        devices=request.devices, distributed_backend=request.distributed_backend, output=output,
        lease_dir=request.lease_dir, worker_timeout_s=request.worker_timeout_s,
        wait_for_devices=True,
        parameters={"adapter": str(materialized / "opop_adapter.py"), "request": request.portable(), "action": "controls"})


# -- one authoring check ----------------------------------------------------


def _rank_evidence(rank):
    """Project one already-measured rank verbatim; absent stays null, never a default."""
    result = rank.get("result") if isinstance(rank.get("result"), dict) else {}
    return {"rank": rank.get("rank"), "status": rank.get("status"),
            "checks": result.get("checks"),
            "controls": result.get("controls"),
            "coverage": result.get("coverage"),
            "identity": result.get("identity"),
            "wrong_output": result.get("wrong_output"),
            "failure": result.get("failure"),
            "error": rank.get("error"),
            "error_type": rank.get("error_type"),
            "traceback": rank.get("traceback"),
            "valid": result.get("valid"),
            "metrics": result.get("metrics"),
            "samples": result.get("samples"),
            "metric_samples": result.get("metric_samples"),
            "setup": result.get("setup"),
            "math_policy_initial": result.get("math_policy_initial"),
            "math_policy_final": result.get("math_policy_final"),
            "math_policy_unchanged": result.get("math_policy_unchanged"),
            "reference": result.get("reference"),
            "models": result.get("models"),
            "failed_observation_evidence": result.get("failed_observation_evidence"),
            "framework_source": rank.get("framework_source"),
            "binding": rank.get("binding"),
            "exit_code": rank.get("exit_code")}


def _frozen_state(run: Path, pointer: Path, context: Path, store, refs: dict) -> dict:
    """Identity of every preparation-owned output a check must leave untouched."""
    files = {}
    for name in FROZEN_RUN_FILES:
        path = run / name
        files[name] = hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None
    artifacts = {}
    for name, ref in refs.items():
        try:
            artifacts[name] = hashlib.sha256(store.get_artifact(ref)).hexdigest()
        except Exception as exc:
            artifacts[name] = {"unavailable": type(exc).__name__}
    return {"files": files, "source_artifacts": artifacts,
            "context": hashlib.sha256(context.read_bytes()).hexdigest() if context.exists() else None,
            "current_pointer": hashlib.sha256(pointer.read_bytes()).hexdigest() if pointer.exists() else None}


def _receipt_errors(evaluation: dict, world_size: int) -> list[str]:
    ranks = evaluation.get("ranks")
    if not isinstance(ranks, list) or any(not isinstance(r, dict) for r in ranks):
        return ["worker receipt lacks a rank-record list"]
    ids = [r.get("rank") for r in ranks]
    if any(type(rank) is not int for rank in ids) or sorted(ids) != list(range(world_size)):
        return ["worker receipt rank membership is incomplete, duplicated or invalid"]
    if evaluation.get("status") == "passed" and any(
        r.get("status") != "passed" or r.get("exit_code") != 0 or
        not isinstance(r.get("result"), dict) or type(r["result"].get("valid")) is not bool
        for r in ranks
    ):
        return ["passed worker receipt lacks complete successful rank records"]
    return []


def check(context_path: Path, sandbox: Path) -> dict:
    """One explicit authoring check; evidence only, never publication."""
    from kernel_optimizer.models.project import ExecutionPlan, GroupRegistry
    from kernel_optimizer.project.request import ProjectRequest
    from kernel_optimizer.project.transactions import RevisionStore
    from kernel_optimizer.runtime.distributed_contract import validate_process_group_backend
    from kernel_optimizer.runtime.execution import LocalExecutor
    from kernel_optimizer.store.run_store import RunStore

    context_path = Path(context_path)
    context_bytes = context_path.read_bytes()
    if context_path.stem != hashlib.sha256(context_bytes).hexdigest():
        raise ValueError("evaluator check frozen context changed")
    context = json.loads(context_bytes)
    run = Path(context["run"])
    store = RunStore.open(run)
    # Freeze and verify request and source identities before this invocation.
    for name, key in (("request.json", "request_sha256"), ("source-inputs.json", "source_inputs_sha256")):
        if hashlib.sha256((run / name).read_bytes()).hexdigest() != context[key]:
            raise ValueError(f"evaluator check frozen {name} changed; use the current ordinary preparation")
    request = ProjectRequest.model_validate_json((run / "request.json").read_bytes())
    validate_process_group_backend(request.distributed_backend)
    sources = {}
    refs = json.loads((run / "source-inputs.json").read_bytes())
    for name, ref in refs.items():
        raw = store.get_artifact(ref)
        if ref != "sha256:" + hashlib.sha256(raw).hexdigest():
            raise ValueError(f"evaluator check frozen source changed: {name}")
        sources[name] = raw
    ident = "check-" + uuid4().hex[:12]
    root = run / "evaluator-checks" / ident
    root.mkdir(parents=True)
    sandbox = Path(sandbox)
    write_json(root / "inputs" / "request.json", request.portable())
    write_json(root / "inputs" / "source-inputs.json", refs)
    (root / "inputs" / "context.json").write_bytes(context_bytes)
    hashes = {}
    revisions = RevisionStore(store)
    before = _frozen_state(run, revisions.pointer, context_path, store, refs)
    record = {"kind": "evaluator_authoring_check", "id": ident,
              "artifacts": hashes,
              "sources": {name: hashlib.sha256(content).hexdigest() for name, content in sorted(sources.items())},
              "published": False, "accepted": False, "controls_valid": False, "worker_status": "not_run",
              "interpretation": "Unpaired authoring evidence; the independent original controls after "
                                "generation remain required. A passing self-consistency check does not "
                                "prove fidelity to the original task or completeness of observations."}
    store.append(STARTED, record)
    try:
        # Preserve every available submitted file, including incomplete drafts.
        for name in ("adapter.py", "understanding.json"):
            if (sandbox / name).is_file():
                raw = (sandbox / name).read_bytes()
                (root / name).write_bytes(raw)
                hashes[name] = hashlib.sha256(raw).hexdigest()
        understanding = validate_understanding(request, (root / "understanding.json").read_bytes())
        compile((root / "adapter.py").read_bytes(), "adapter.py", "exec")
        if understanding["missing_information"]:
            raise ValueError("evaluator check cannot run with unresolved missing_information; "
                             "resolve it through the ordinary readiness path")
        contract = build_contract(request, understanding)
        source = root / "source"
        stage_source_snapshot(sources, (root / "adapter.py").read_bytes(), source)
        # An unpublished reference revision, exactly like formal preparation;
        # the current pointer is never written or consumed here.
        revision = revisions.initialize(source, controls_files(sources), contract,
            ExecutionPlan(id="undiscovered"), GroupRegistry(id="undiscovered", plan_id="undiscovered"), publish=False)
        materialized = revisions.materialize(revision, root / "reference-source")
        evaluation = LocalExecutor().run(controls_execution(request, materialized, root / "controls"))
        write_json(root / "worker-result.json", evaluation)
        record.update(status=evaluation.get("status"), worker_status=evaluation.get("status"),
                      revision=revision.id, worker_result=str(root / "worker-result.json"),
                      controls_path=str(root / "controls"),
                      execution={"failure": evaluation.get("failure"), "wall_s": evaluation.get("wall_s"),
                                 "lease_wait_s": evaluation.get("lease_wait_s")})
        errors = _receipt_errors(evaluation, contract.world_size)
        record["receipt_errors"] = errors
        ranks = evaluation.get("ranks")
        record["ranks"] = [_rank_evidence(r) for r in ranks if isinstance(r, dict)] if isinstance(ranks, list) else []
        record["controls_valid"] = not errors and evaluation.get("status") == "passed" and all(
            r["result"]["valid"] is True for r in ranks)
        if errors:
            record["status"] = "failed"
    except Exception as exc:
        record.update(status="failed", error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
    finally:
        after = _frozen_state(run, revisions.pointer, context_path, store, refs)
        record["frozen_context_unchanged"] = before == after
        record["current_unchanged"] = before["current_pointer"] == after["current_pointer"]
        record["published"] = False
        write_json(root / "frozen-before.json", before)
        write_json(root / "frozen-after.json", after)
        write_json(root / "result.json", record)
        store.append(FINISHED, record)
    # result_path is return-only; the persisted result and the FINISHED event
    # agree with everything else returned here.
    return {**record, "result_path": str(root / "result.json")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", type=Path, required=True)
    parser.add_argument("--sandbox", type=Path, required=True)
    args = parser.parse_args()
    result = check(args.context, args.sandbox)
    print(json.dumps(result, indent=2))
    return 0 if result["controls_valid"] and result["current_unchanged"] and result["frozen_context_unchanged"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
