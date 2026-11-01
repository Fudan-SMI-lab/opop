"""Run original controls once on an already generated evaluator, without a role retry."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from kernel_optimizer.models.objective import AggregationSpec, ObjectiveSpec, RequiredMetric
from kernel_optimizer.models.project import ExecutionPlan, GroupRegistry, ProjectContract
from kernel_optimizer.project.generation_snapshot import load
from kernel_optimizer.project.request import ProjectRequest, ProjectUnderstanding
from kernel_optimizer.project.transactions import RevisionStore
from kernel_optimizer.runtime.execution import ExecutionRequest, LocalExecutor, write_json
from kernel_optimizer.runtime.provenance import framework_source
from kernel_optimizer.store.run_store import RunStore


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--generated-result", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a fresh output; controls are never retried here")
    generated = json.loads(args.generated_result.read_text())
    if generated["status"] != "generated":
        raise ValueError("Requires a completed evaluator generation")
    receipt = generated["agent"]
    snapshot = Path(receipt["generation_snapshots"][0])
    saved, _, files = load(snapshot)
    if saved["role"] != "project-evaluator" or not saved["fresh_session"]:
        raise ValueError("Requires the initial evaluator snapshot")
    sandbox = Path(generated["sandbox"])
    request_bytes = files["inputs/request.json"]
    request = ProjectRequest.model_validate_json(request_bytes)
    understanding = ProjectUnderstanding.model_validate_json(
        (sandbox / "understanding.json").read_bytes()).model_dump()
    for field in ("objective", "workload", "quality"):
        if understanding[field] != getattr(request, field):
            raise ValueError(f"Agent changed frozen {field}")
    if understanding["missing_information"]:
        raise ValueError("Evaluator has unresolved semantics")
    adapter_bytes = (sandbox / "adapter.py").read_bytes()
    compile(adapter_bytes, "adapter.py", "exec")
    sources = {name: files["inputs/source/" + name] for name in request.files}
    objective = request.objective
    contract = ProjectContract(
        id="task", goal=request.goal,
        objective=ObjectiveSpec(name=objective["name"], unit=objective["unit"],
            direction=objective["direction"],
            required_metrics=(RequiredMetric(name=objective["name"], unit=objective["unit"]),),
            aggregation=AggregationSpec(kind="sum"),
            improvement_threshold=float(objective.get("improvement_threshold", 0))),
        workload=request.workload, quality=request.quality,
        completion=understanding["completion"], invariants=tuple(understanding["invariants"]),
        state_protocol=understanding["state_protocol"],
        frozen_files=("opop_adapter.py", "opop_evaluate.py"),
        world_size=len(request.devices) if request.distributed_backend else 1)
    protected = {str(p): digest(p) for p in [args.generated_result, snapshot,
        sandbox / "adapter.py", sandbox / "understanding.json"]}
    store = RunStore.create(args.output.parent, args.output.name,
                            {"kind": "project", "request": request.portable()})
    (args.output / "request.json").write_bytes(request_bytes)
    write_json(args.output / "source-inputs.json",
               {name: store.put_artifact(content) for name, content in sources.items()})
    write_json(args.output / "preparation-protocol.json", {
        "kind": "one-original-controls-for-fixed-generated-evaluator",
        "generated_result": str(args.generated_result), "snapshot": str(snapshot),
        "generation": saved["id"], "adapter_sha256": hashlib.sha256(adapter_bytes).hexdigest(),
        "framework_source": framework_source(), "protected": protected,
        "scope": "Ordinary ProjectWorkflow contract/revision/materialization/controls mechanics "
                 "on exact generated outputs and frozen snapshot inputs. No Agent, optimizer, "
                 "discovery, existing reference copy or retry. Initial EMPTY is published only "
                 "if original controls pass; failures remain invalid_evaluator. "
                 "This is preparation, not optimization acceptance."})
    try:
        revisions = RevisionStore(store)
        attempt = args.output / "preparation" / "generated"
        source = attempt / "source"
        source.mkdir(parents=True)
        for name, content in sources.items():
            path = source / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        adapter = source / "opop_adapter.py"
        adapter.write_bytes(adapter_bytes)
        (source / "opop_evaluate.py").write_text(
            "from kernel_optimizer.project.evaluation import worker_entry as run\n")
        revision = revisions.initialize(source, [*sources, "opop_adapter.py", "opop_evaluate.py"],
            contract, ExecutionPlan(id="undiscovered"),
            GroupRegistry(id="undiscovered", plan_id="undiscovered"), publish=False)
        materialized = revisions.materialize(revision, attempt / "reference-source")
        evaluation = LocalExecutor().run(ExecutionRequest(
            entry=materialized / "opop_evaluate.py", cwd=materialized,
            devices=request.devices, distributed_backend=request.distributed_backend,
            output=attempt / "controls", lease_dir=request.lease_dir,
            worker_timeout_s=request.worker_timeout_s, wait_for_devices=True,
            parameters={"adapter": str(materialized / "opop_adapter.py"),
                        "request": request.portable(), "action": "controls"}))
        valid = evaluation["status"] == "passed" and all(
            rank["result"]["valid"] for rank in evaluation["ranks"])
        prepared = {"schema_version": "project-prepared.v2",
            "status": "prepared" if valid else "invalid_evaluator",
            "revision": revision.id, "contract_ref": revision.contract_ref,
            "agent": receipt, "adapter_sha256": digest(adapter), "evaluation": evaluation,
            "request_sha256": digest(args.output / "request.json"),
            "controls_path": str(attempt / "controls"), "attempt": str(attempt)}
        write_json(attempt / "prepared.json", prepared)
        write_json(args.output / "prepared.json", prepared)
        store.append("PROJECT_PREPARED" if valid else "PROJECT_EVALUATOR_REJECTED", prepared)
        if valid:
            revisions.publish_initial(revision)
        print(json.dumps({k: prepared[k] for k in ["status", "revision", "adapter_sha256"]}), flush=True)
    finally:
        same = {path: digest(Path(path)) == value for path, value in protected.items()}
        write_json(args.output / "preservation.json", {"files": same, "all_unchanged": all(same.values())})


if __name__ == "__main__":
    main()
