"""One real Agent native regression and one current-core two-rank endpoint."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from kernel_optimizer.config import load_config
from kernel_optimizer.project.agents import ProjectAgents
from kernel_optimizer.project.runtime_config import project_agent_config
from kernel_optimizer.runtime.execution import ExecutionRequest, LocalExecutor, write_json
from kernel_optimizer.runtime.provenance import framework_source
from kernel_optimizer.store.run_store import RunStore
from kernel_optimizer.wiring import Runtime
from scripts.experiments.v7_validate_binding_dispatch_native import digest, manifest

OUTPUTS = ("binding_collective_graph_validation.py", "validation.json")


def validate(directory):
    compile((directory / OUTPUTS[0]).read_bytes(), OUTPUTS[0], "exec")
    notes = json.loads((directory / OUTPUTS[1]).read_bytes())
    if not isinstance(notes, dict) or not all(
        isinstance(notes.get(key), str) and notes[key]
        for key in ("summary", "coverage", "limitations")
    ):
        raise ValueError("validation.json requires nonempty summary/coverage/limitations")


def main():
    parser = argparse.ArgumentParser(__doc__)
    for name in ("source", "config", "prompt", "output", "worker-python", "lease-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--devices", nargs=2, required=True)
    parser.add_argument("--override", action="append", default=[])
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Fresh output required; no retry in place")
    before = manifest(args.source)
    core = framework_source()
    config = project_agent_config(load_config(args.config, args.override))
    if config.usage.mode == "disabled":
        config.usage.mode = "observe_only"
    project = args.source / "src/kernel_optimizer/project"
    inputs = {name: (project / name).read_bytes() for name in ("binding.py", "binding_contract.md", "discovery.py")}
    for name in ("worker.py", "execution.py"):
        inputs[name] = (args.source / "src/kernel_optimizer/runtime" / name).read_bytes()
    inputs["test_binding_dispatch_revision.py"] = (args.source / "tests/test_v7_binding_dispatch_revision.py").read_bytes()
    parameters = {"seed": 20261103, "warmups": 2, "repeats": 3}
    inputs["task.json"] = json.dumps({"kind": "bound captured NCCL current-input native regression",
        "parameters": parameters, "endpoints": ["current production once"], "world_size": 2,
        "worker_timeout_s": 300, "collective_timeout_s": 120,
        "scope": "Missing combined path only; no model, performance campaign, production edits or runtime retry"})
    store = RunStore.create(args.output.parent, args.output.name, {"kind": "binding-collective-graph-validation"})
    write_json(args.output / "native-protocol.json", {"core": core, "source_before": before,
        "parameters": parameters, "prompt_sha256": digest(args.prompt), "endpoints": 1})
    result = {"status": "started"}
    try:
        with Runtime(config, log_dir=args.output) as runtime:
            output, receipt = ProjectAgents(runtime, store).generate("framework-binding-collective-graph-validator",
                inputs, args.prompt.read_text(encoding="utf-8"), OUTPUTS, validator=validate)
        result.update(status="generated", agent=receipt, artifacts={name: digest(output / name) for name in OUTPUTS})
        write_json(args.output / "native-result.json", result)
        for name, raw in inputs.items():
            raw = raw.encode() if isinstance(raw, str) else raw
            if (output / "inputs" / name).read_bytes() != raw:
                raise ValueError("Changed frozen input: " + name)
        if manifest(args.source) != before or framework_source() != core:
            raise ValueError("Framework source changed before native execution")
        env = {"PYTHONPATH": str(args.source / "src") + os.pathsep + str(args.source),
               "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1"}
        request = ExecutionRequest(entry=output / OUTPUTS[0], cwd=args.source, output=args.output / "job",
            lease_dir=args.lease_dir, devices=args.devices, python=str(args.worker_python),
            distributed_backend="nccl", worker_timeout_s=300, collective_timeout_s=120,
            parameters=parameters, env=env)
        write_json(args.output / "execution-plan.json", {"core": core, "request": request.model_dump(mode="json")})
        native = LocalExecutor().run(request)
        result.update(receipt=str(args.output / "job/receipt.json"), native_status=native["status"])
        passed = native["status"] == "passed" and len(native.get("ranks", [])) == 2
        for rank in native.get("ranks", []):
            value = rank.get("result", {})
            passed = passed and rank.get("framework_source") == core and rank.get("exit_code") == 0 and (
                value.get("status") == "passed" and isinstance(value.get("tests"), list) and bool(value["tests"])
                and isinstance(value.get("coverage"), dict) and bool(value["coverage"])
                and isinstance(value.get("limitations"), list))
        result["status"] = "native_combined_validation_recorded" if passed else "native_failed_no_retry"
        write_json(args.output / "native-result.json", result)
        print(json.dumps({"status": result["status"], "session": receipt["session"], "model": receipt["model"]}), flush=True)
        return 0 if passed else 2
    except Exception as exc:
        result.update(status="generation_or_native_exception_no_retry", error_type=type(exc).__name__)
        write_json(args.output / "native-result.json", result)
        raise
    finally:
        unchanged = manifest(args.source) == before
        write_json(args.output / "preservation.json", {"source_unchanged": unchanged})
        if not unchanged:
            raise ValueError("Frozen source changed")


if __name__ == "__main__":
    raise SystemExit(main())
