"""Generate one native C1-to-authoring-check integration and execute it once."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

from kernel_optimizer.config import load_config
from kernel_optimizer.project.agents import ProjectAgents
from kernel_optimizer.project.runtime_config import project_agent_config
from kernel_optimizer.runtime.execution import write_json
from kernel_optimizer.runtime.provenance import framework_source
from kernel_optimizer.store.run_store import RunStore
from kernel_optimizer.wiring import Runtime
from scripts.experiments.v7_develop_binding_dispatch import digest, execute
from scripts.experiments.v7_validate_binding_dispatch_native import manifest

OUTPUTS = ("native_candidate_check.py", "adapter.py", "candidate.py", "validation.json")


def validate(directory):
    for name in OUTPUTS[:3]:
        compile((directory / name).read_bytes(), name, "exec")
    value = json.loads((directory / OUTPUTS[3]).read_bytes())
    if not all(isinstance(value.get(k), str) and value[k] for k in ("design", "limitations")):
        raise ValueError("validation.json needs nonempty design and limitations strings")


def check_records(value, directory, core, devices):
    if (value.get("status") != "passed" or value.get("framework_source") != core
            or not isinstance(value.get("limitations"), list)):
        return False
    checks = value.get("checks")
    if not isinstance(checks, list) or not checks or not all(isinstance(c, dict) and c.get("passed") is True for c in checks):
        return False
    records = value.get("records", {})
    names = ("controls_receipt", "discovery_receipt", "candidate_receipt", "check_result", "check_worker_result")
    paths = {}
    for name in names:
        path = Path(records.get(name, "")).resolve()
        if not path.is_relative_to(directory.resolve()) or not path.is_file():
            return False
        paths[name] = path
    receipts = [json.loads(paths[n].read_bytes()) for n in names[:3]]
    if len({paths[n] for n in names[:3]}) != 3:
        return False
    for name, receipt, action in zip(names[:3], receipts, ("controls", "profile", "evaluate")):
        request = json.loads((paths[name].parent / "request.json").read_bytes())
        inner = request["parameters"]["request"]
        if (request["parameters"]["action"] != action or request.get("devices") != devices
                or request.get("distributed_backend") != "nccl"
                or inner.get("warmup") != 1 or inner.get("repeats") != 3
                or inner.get("continuous_steps") != 2 or inner.get("communication") != "auto"
                or inner.get("required_observations") != []
                or inner.get("workload", {}).get("seed") != 20261103
                or inner.get("quality", {}).get("atol") != 0
                or inner.get("quality", {}).get("rtol") != 0):
            return False
        ranks = receipt.get("ranks", [])
        if receipt.get("status") != "passed" or not receipt.get("worker_pids_reaped") or len(ranks) != 2:
            return False
        for index, rank in enumerate(ranks):
            if (rank.get("rank") != index or rank.get("exit_code") != 0
                    or rank.get("framework_source") != core
                    or rank.get("binding", {}).get("torch_uuid") != devices[index]
                    or rank.get("result", {}).get("valid") is not True):
                return False
    check = json.loads(paths["check_result"].read_bytes())
    return (value.get("candidate_cli_returncode") == 0 and check.get("quality_valid") is True
            and check.get("accepted") is False and check.get("current_unchanged") is True
            and check.get("status") == "passed"
            and receipts[-1] == json.loads(paths["check_worker_result"].read_bytes()))


def main():
    parser = argparse.ArgumentParser(__doc__)
    for name in ("source", "config", "prompt", "output", "worker-python", "lease-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--devices", nargs=2, required=True)
    parser.add_argument("--override", action="append", default=[])
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Fresh output required; no restart in place")
    config = project_agent_config(load_config(args.config, args.override))
    if config.usage.mode == "disabled":
        config.usage.mode = "observe_only"
    core, before = framework_source(), manifest(args.source)
    project = args.source / "src/kernel_optimizer/project"
    inputs = {n: (project / n).read_bytes() for n in (
        "candidate_check.py", "workflow.py", "search.py", "request.py", "transactions.py",
        "evaluation.py", "aggregation.py", "communication.py", "reference_store.py",
        "binding_contract.md", "generated.py")}
    inputs["execution.py"] = (args.source / "src/kernel_optimizer/runtime/execution.py").read_bytes()
    inputs["models_project.py"] = (args.source / "src/kernel_optimizer/models/project.py").read_bytes()
    inputs["task.json"] = json.dumps({
        "scope": "Fresh native C1 records into one ordinary advertised candidate-check CLI, identity semantics only",
        "seed": 20261103, "warmup": 1, "repeats": 3, "continuous_steps": 2,
        "devices": args.devices, "distributed_backend": "nccl", "worker_python": str(args.worker_python),
        "lease_dir": str(args.lease_dir), "worker_timeout_s": 300, "collective_timeout_s": 120,
        "endpoint_order": ["controls", "profile", "evaluate through advertised candidate-check CLI"],
        "exact_endpoints": 3, "no_nested_model_calls": True,
        "scope_limits": "No optimization/performance acceptance; no extra collectors, rerun, source change, old fixture or model case."})
    store = RunStore.create(args.output.parent, args.output.name, {"kind": "native-candidate-handoff"})
    write_json(args.output / "validation-protocol.json", {"core": core, "source_before": before,
        "prompt_sha256": digest(args.prompt), "scope": "One generation then one program; three sequential native endpoints only"})
    result = {"status": "started"}
    try:
        with Runtime(config, log_dir=args.output) as runtime:
            output, receipt = ProjectAgents(runtime, store).generate("framework-native-candidate-handoff-developer", inputs,
                args.prompt.read_text(encoding="utf-8"), OUTPUTS, validator=validate)
        result.update(agent=receipt, artifacts={n: digest(output / n) for n in OUTPUTS})
        for name, raw in inputs.items():
            raw = raw.encode() if isinstance(raw, str) else raw
            if (output / "inputs" / name).read_bytes() != raw:
                raise ValueError("Frozen input changed: " + name)
        if manifest(args.source) != before or framework_source() != core:
            raise ValueError("Framework source changed before execution")
        cwd = args.output / "execution-cwd"
        cwd.mkdir()
        endpoint = args.output / "execution"
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1"}
        result["endpoint"] = execute([sys.executable, "-B", str(output / OUTPUTS[0]), "--output", str(endpoint)],
                                     cwd, env, args.output / "execution.log", 960)
        target = endpoint / "integration-result.json"
        value = json.loads(target.read_bytes()) if target.is_file() else {}
        result["integration_result"] = value
        result["status"] = ("native_candidate_handoff_recorded" if result["endpoint"]["returncode"] == 0
            and check_records(value, endpoint, core, args.devices) else "integration_failed_no_retry")
        write_json(args.output / "validation-result.json", result)
        print(json.dumps({"status": result["status"], "session": receipt["session"], "model": receipt["model"]}), flush=True)
        return 0 if result["status"] == "native_candidate_handoff_recorded" else 2
    except Exception as exc:
        result.update(status="generation_or_integration_exception_no_retry", error_type=type(exc).__name__)
        write_json(args.output / "validation-result.json", result)
        raise
    finally:
        unchanged = manifest(args.source) == before
        write_json(args.output / "preservation.json", {"source_unchanged": unchanged})
        if not unchanged:
            raise ValueError("Frozen source changed")


if __name__ == "__main__":
    raise SystemExit(main())
