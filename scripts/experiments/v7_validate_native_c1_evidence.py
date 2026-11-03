"""One generated executable C1 integration and one native two-rank endpoint."""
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

OUTPUTS = ("native_c1_validation.py", "adapter.py", "validation.json")


def validate(directory):
    for name in OUTPUTS[:-1]:
        compile((directory / name).read_bytes(), name, "exec")
    notes = json.loads((directory / OUTPUTS[-1]).read_bytes())
    if not isinstance(notes, dict) or not all(
        isinstance(notes.get(key), str) and notes[key]
        for key in ("summary", "coverage", "limitations")
    ):
        raise ValueError("validation.json requires nonempty summary/coverage/limitations strings")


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
    inputs = {name: (project / name).read_bytes() for name in (
        "evaluation.py", "discovery.py", "trace.py", "communication.py", "reference_store.py", "request.py")}
    for name in ("worker.py", "execution.py"):
        inputs[name] = (args.source / "src/kernel_optimizer/runtime" / name).read_bytes()
    inputs["test_v6_communication_observations.py"] = (args.source / "tests/test_v6_communication_observations.py").read_bytes()
    parameters = {"seed": 20261103, "warmups": 1, "repeats": 2, "continuous_steps": 2}
    inputs["task.json"] = json.dumps({
        "kind": "ordinary native C1 communication evidence integration",
        "parameters": parameters, "endpoints": ["current production once"], "world_size": 2,
        "worker_timeout_s": 300, "collective_timeout_s": 120,
        "scope": "Actual evaluator controls then profile once each; tiny current-input CUDA/NCCL fixture; existing discovery, normalization and rank matching only. Preserve full original traces, unknown metadata and complete outputs. No custom collector, source change, candidate, model, Graph requirement, performance acceptance or runtime retry."})
    store = RunStore.create(args.output.parent, args.output.name, {"kind": "native-c1-evidence-integration"})
    write_json(args.output / "native-protocol.json", {"core": core, "source_before": before,
        "parameters": parameters, "prompt_sha256": digest(args.prompt), "endpoints": 1})
    result = {"status": "started"}
    try:
        with Runtime(config, log_dir=args.output) as runtime:
            output, receipt = ProjectAgents(runtime, store).generate("framework-native-c1-integration-developer",
                inputs, args.prompt.read_text(encoding="utf-8"), OUTPUTS, validator=validate)
        result.update(status="generated", agent=receipt, artifacts={name: digest(output / name) for name in OUTPUTS})
        write_json(args.output / "native-result.json", result)
        for name, raw in inputs.items():
            raw = raw.encode() if isinstance(raw, str) else raw
            if (output / "inputs" / name).read_bytes() != raw:
                raise ValueError("Changed frozen input: " + name)
        if manifest(args.source) != before or framework_source() != core:
            raise ValueError("Framework source changed before execution")
        env = {"PYTHONPATH": str(args.source / "src") + os.pathsep + str(args.source),
               "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1"}
        request = ExecutionRequest(entry=output / OUTPUTS[0], cwd=args.source, output=args.output / "job",
            lease_dir=args.lease_dir, devices=args.devices, python=str(args.worker_python),
            distributed_backend="nccl", worker_timeout_s=300, collective_timeout_s=120,
            parameters=parameters, env=env)
        write_json(args.output / "execution-plan.json", {"core": core, "request": request.model_dump(mode="json")})
        native = LocalExecutor().run(request)
        result.update(receipt=str(args.output / "job/receipt.json"), native_status=native["status"])
        passed = native["status"] == "passed" and native.get("worker_pids_reaped") and len(native.get("ranks", [])) == 2
        for rank in native.get("ranks", []):
            value = rank.get("result", {})
            tests = value.get("tests", [])
            rank_ok = (rank.get("framework_source") == core and rank.get("exit_code") == 0
                and value.get("status") == "passed" and isinstance(tests, list) and bool(tests)
                and all(isinstance(t, dict) and t.get("passed") is True for t in tests)
                and isinstance(value.get("coverage"), dict) and bool(value["coverage"])
                and isinstance(value.get("limitations"), list))
            records = value.get("records", {})
            if rank_ok:
                paths = {}
                for name in ("controls_result", "profile_result", "controls_request", "profile_request",
                             "discovery", "trace", "cross_rank", "observations"):
                    path = Path(records.get(name, "")).resolve()
                    if not path.is_relative_to((args.output / "job").resolve()) or not path.is_file():
                        rank_ok = False
                        break
                    paths[name] = path
                if rank_ok:
                    for name in ("controls_result", "profile_result"):
                        rank_ok = rank_ok and json.loads(paths[name].read_bytes()).get("valid") is True
                    for name in ("controls_request", "profile_request"):
                        inner = json.loads(paths[name].read_bytes())
                        rank_ok = rank_ok and all(inner.get(k) == v for k, v in {
                            "seed": parameters["seed"],
                            "warmup": parameters["warmups"], "repeats": parameters["repeats"],
                            "continuous_steps": parameters["continuous_steps"], "communication": "auto"}.items())
                        rank_ok = rank_ok and inner.get("required_observations") == []
                        rank_ok = rank_ok and inner.get("quality", {}).get("atol") == 0
                        rank_ok = rank_ok and inner.get("quality", {}).get("rtol") == 0
                    discovered = json.loads(paths["discovery"].read_bytes())
                    profile = json.loads(paths["profile_result"].read_bytes())
                    rank_ok = rank_ok and profile.get("discovery") == str(paths["discovery"])
                    rank_ok = rank_ok and discovered.get("trace") == str(paths["trace"])
                    rank_ok = rank_ok and discovered.get("trace_sha256") == digest(paths["trace"])
                    rank_ok = rank_ok and bool(discovered.get("calls")) and bool(discovered.get("groups"))
                    rank_ok = rank_ok and isinstance(discovered.get("communication"), dict)
            passed = passed and rank_ok
        result["status"] = "native_c1_evidence_recorded" if passed else "native_failed_no_retry"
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
