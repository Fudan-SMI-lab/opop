"""One evaluator generation from a retained initial snapshot and prompt version."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from kernel_optimizer.config import load_config
from kernel_optimizer.models.objective import AggregationSpec, ObjectiveSpec, RequiredMetric
from kernel_optimizer.models.project import ProjectContract
from kernel_optimizer.project.agents import ProjectAgents
from kernel_optimizer.project.generation_snapshot import load
from kernel_optimizer.project.prompt_versions import load_prompt
from kernel_optimizer.project.request import ProjectRequest, ProjectUnderstanding
from kernel_optimizer.project.runtime_config import project_agent_config
from kernel_optimizer.runtime.execution import write_json
from kernel_optimizer.runtime.provenance import framework_source
from kernel_optimizer.store.run_store import RunStore
from kernel_optimizer.wiring import Runtime


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(__doc__)
    for name in ("config", "snapshot", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--from-version", default="v6")
    parser.add_argument("--to-version", required=True)
    args = parser.parse_args()
    saved, original, files = load(args.snapshot)
    role = "project-evaluator"
    if saved["role"] != role or not saved["fresh_session"]:
        raise ValueError("Requires an initial evaluator snapshot")
    config = project_agent_config(load_config(args.config, []))
    config.usage.mode = "observe_only"
    config.project_defaults.prompt_versions[role] = args.from_version
    previous = load_prompt(config, role)
    config.project_defaults.prompt_versions[role] = args.to_version
    selected = load_prompt(config, role)
    if previous == selected or original.count(previous) != 1:
        raise ValueError("Must replace exactly one complete prompt with a different version")
    request = ProjectRequest.model_validate_json(files["inputs/request.json"])

    def validate_outputs(directory):
        # The ordinary ProjectWorkflow validator: schema, frozen fields,
        # contract construction and syntax. No adapter execution or new gate.
        understanding = ProjectUnderstanding.model_validate_json(
            (directory / "understanding.json").read_bytes()).model_dump()
        for field in ("objective", "workload", "quality"):
            if understanding[field] != getattr(request, field):
                raise ValueError(f"Agent changed frozen {field}")
        objective = request.objective
        ProjectContract(id="task", goal=request.goal,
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
        compile((directory / "adapter.py").read_bytes(), "adapter.py", "exec")

    protocol = {
        "kind": "one-evaluator-prompt-version-comparison", "snapshot": str(args.snapshot),
        "original_session": saved["session"], "from_version": args.from_version,
        "to_version": args.to_version, "previous_prompt_sha256": digest(previous),
        "selected_prompt_sha256": digest(selected),
        "full_prompt_sha256": digest(original.replace(previous, selected)),
        "inputs": len(files), "input_bytes": sum(len(raw) for raw in files.values()),
        "original_framework": saved["framework_source"], "framework": framework_source(),
        "scope": "One fresh initial evaluator replay, same input bytes/model/tools and "
            "ordinary schema/frozen-field/syntax validator, normal contract repairs. Only "
            "explicit role prompt body replacement; no failed adapter, terminal audit, "
            "case answer or new feedback supplied. Controller does not run adapter, "
            "CPU fixture, GPU, controls, optimizer, search or acceptance. Actual role "
            "tool behavior must be reviewed. Historical result is not replicated causal "
            "AB evidence; filesystem remains nonhermetic. No repeated prompt experiment.",
    }
    store = RunStore.create(args.output.parent, args.output.name, protocol)
    write_json(args.output / "protocol.json", protocol)
    try:
        with Runtime(config, log_dir=args.output) as runtime:
            directory, receipt = ProjectAgents(runtime, store).replay_snapshot(
                args.snapshot, edit={"path": "prompt", "old": previous, "new": selected},
                validator=validate_outputs, allow_source_change=True)
        understanding = json.loads((directory / "understanding.json").read_text())
        result = {"status": "needs_input" if understanding["missing_information"] else "generated",
                  "sandbox": str(directory), "agent": receipt}
        write_json(args.output / "result.json", result)
        print(json.dumps({"status": result["status"], "sandbox": str(directory),
                          "session": receipt["session"]}), flush=True)
    except Exception as exc:
        write_json(args.output / "result.json", {"status": "failed", "error": f"{type(exc).__name__}: {exc}"})
        raise


if __name__ == "__main__":
    main()
