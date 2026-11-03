"""One Agent-generated ordinary candidate-check failure-evidence integration, executed once on CPU."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import sys

from kernel_optimizer.config import load_config
from kernel_optimizer.project.agents import ProjectAgents
from kernel_optimizer.project.runtime_config import project_agent_config
from kernel_optimizer.runtime.provenance import framework_source
from kernel_optimizer.runtime.execution import write_json
from kernel_optimizer.store.run_store import RunStore
from kernel_optimizer.wiring import Runtime
from scripts.experiments.v7_develop_binding_dispatch import digest, execute

OUTPUTS = ("candidate_failure_evidence.py", "adapter.py", "candidate.py", "validation.json")


def validate(directory):
    for name in OUTPUTS[:3]:
        compile((directory / name).read_bytes(), name, "exec")
    value = json.loads((directory / OUTPUTS[3]).read_bytes())
    if not all(isinstance(value.get(k), str) and value[k] for k in ("design", "limitations")):
        raise ValueError("validation.json needs nonempty design and limitations strings")


def check_records(value, directory, core):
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
        if request["parameters"]["action"] != action or request.get("devices") or request.get("distributed_backend"):
            return False
        ranks = receipt.get("ranks", [])
        if receipt.get("status") != "passed" or not receipt.get("worker_pids_reaped") or len(ranks) != 1:
            return False
        rank = ranks[0]
        if rank.get("exit_code") != 0 or rank.get("framework_source") != core or rank.get("binding", {}).get("status") != "cpu":
            return False
    check = json.loads(paths["check_result"].read_bytes())
    controls = receipts[0]["ranks"][0].get("result", {})
    failure = receipts[-1]["ranks"][0].get("result", {})
    if controls.get("valid") is not True or failure.get("valid") is not False:
        return False
    quality = failure.get("checks", [])
    if not quality or not any(item.get("passed") is False for item in quality):
        return False
    evidence = failure.get("failed_observation_evidence", {})
    artifact = Path(evidence.get("artifact", "")).resolve()
    current_output = paths["candidate_receipt"].parent.resolve()
    borrowed_output = paths["controls_receipt"].parent.resolve()
    if (evidence.get("saved") is not True or not artifact.is_file()
            or artifact.parent != current_output or current_output == borrowed_output
            or Path(evidence.get("expected_reference", "")).resolve().parent != borrowed_output
            or value.get("candidate_cli_returncode") != 1):
        return False
    return (check.get("quality_valid") is False and check.get("accepted") is False
            and check.get("current_unchanged") is True and check.get("status") == "passed"
            and receipts[-1] == json.loads(paths["check_worker_result"].read_bytes()))


def main():
    parser = argparse.ArgumentParser(__doc__)
    for name in ("source", "config", "prompt", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--override", action="append", default=[])
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Fresh output required, no restart in place")
    config = project_agent_config(load_config(args.config, args.override))
    if config.usage.mode == "disabled":
        config.usage.mode = "observe_only"
    core = framework_source()
    before = {str(p): digest(p) for p in (args.source / "src").rglob("*") if p.is_file() and p.suffix in {".py", ".md"}}
    project = args.source / "src/kernel_optimizer/project"
    inputs = {n: (project / n).read_bytes() for n in
              ("candidate_check.py", "workflow.py", "search.py", "request.py", "transactions.py",
               "evaluation.py", "reference_store.py", "binding_contract.md", "generated.py")}
    inputs["execution.py"] = (args.source / "src/kernel_optimizer/runtime/execution.py").read_bytes()
    inputs["models_project.py"] = (args.source / "src/kernel_optimizer/models/project.py").read_bytes()
    inputs["test_failed_quality_ownership.py"] = (args.source / "tests/test_failed_quality_ownership.py").read_bytes()
    inputs["task.json"] = json.dumps({"scope": "One ordinary candidate-check failure path with complete failed observations through real CLI and fresh CPU workers",
        "seed": 20261103, "warmups": 1, "repeats": 2, "continuous_steps": 2,
        "worker_timeout_s": 120, "endpoint_order": ["controls", "profile", "deliberate failed-quality evaluate via advertised candidate-check CLI"],
        "no_runtime_retry_or_production_changes": True, "no_nested_model_calls": True})
    store = RunStore.create(args.output.parent, args.output.name, {"kind": "candidate-failure-evidence-validation"})
    write_json(args.output / "validation-protocol.json", {"core": core, "critical_before": before,
        "prompt_sha256": digest(args.prompt), "scope": "One generation then one CPU integration; three real worker endpoints; no retries"})
    result = {"status": "started"}
    try:
        with Runtime(config, log_dir=args.output) as runtime:
            output, receipt = ProjectAgents(runtime, store).generate("framework-candidate-failure-evidence-developer", inputs,
                args.prompt.read_text(encoding="utf-8"), OUTPUTS, validator=validate)
        result.update(agent=receipt, artifacts={n: digest(output / n) for n in OUTPUTS})
        for name, raw in inputs.items():
            raw = raw.encode() if isinstance(raw, str) else raw
            if (output / "inputs" / name).read_bytes() != raw:
                raise ValueError("Frozen input changed: " + name)
        if any(digest(name) != h for name, h in before.items()):
            raise ValueError("Production source changed before execution")
        cwd = args.output / "execution-cwd"; cwd.mkdir()
        endpoint = args.output / "execution"
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1"}
        result["endpoint"] = execute([sys.executable, "-B", str(output / OUTPUTS[0]), "--output", str(endpoint)],
                                     cwd, env, args.output / "execution.log", 480)
        target = endpoint / "integration-result.json"
        value = json.loads(target.read_bytes()) if target.is_file() else {}
        result["integration_result"] = value
        result["status"] = "candidate_failure_evidence_recorded" if result["endpoint"]["returncode"] == 0 and check_records(value, endpoint, core) else "integration_failed_no_retry"
        write_json(args.output / "validation-result.json", result)
        print(json.dumps({"status": result["status"], "session": receipt["session"], "model": receipt["model"]}), flush=True)
        return 0 if result["status"] == "candidate_failure_evidence_recorded" else 2
    except Exception as exc:
        result.update(status="generation_or_integration_exception_no_retry", error_type=type(exc).__name__)
        write_json(args.output / "validation-result.json", result)
        raise
    finally:
        unchanged = {name: digest(name) == h for name, h in before.items()}
        write_json(args.output / "preservation.json", {"files": unchanged, "all_unchanged": all(unchanged.values())})
        if not all(unchanged.values()):
            raise ValueError("Framework source changed during integration generation/execution")


if __name__ == "__main__":
    raise SystemExit(main())
