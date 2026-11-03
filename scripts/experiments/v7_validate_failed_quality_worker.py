"""One generated integration against an unchanged isolated evaluation revision."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from kernel_optimizer.config import load_config
from kernel_optimizer.project.agents import ProjectAgents
from kernel_optimizer.project.runtime_config import project_agent_config
from kernel_optimizer.runtime.execution import write_json
from kernel_optimizer.runtime.provenance import framework_source
from kernel_optimizer.store.run_store import RunStore
from kernel_optimizer.wiring import Runtime
from scripts.experiments.v7_develop_binding_dispatch import digest, execute

OUTPUTS = ("evidence_worker_validation.py", "adapter.py", "entry.py", "validation.json")


def validate(directory):
    for name in OUTPUTS[:3]:
        compile((directory / name).read_bytes(), name, "exec")
    notes = json.loads((directory / OUTPUTS[3]).read_bytes())
    if not all(isinstance(notes.get(k), str) and notes[k] for k in ("design", "limitations")):
        raise ValueError("validation.json requires design and limitations strings")


def check_records(value, directory, core):
    checks = value.get("checks")
    if (value.get("status") != "passed" or value.get("framework_source") != core
            or not isinstance(value.get("limitations"), list) or not isinstance(checks, list)
            or not checks or not all(isinstance(c, dict) and c.get("passed") is True for c in checks)):
        return False
    names = ("failed_controls_receipt", "valid_controls_receipt", "failed_evaluate_receipt")
    paths = [Path(value.get("records", {}).get(n, "")).resolve() for n in names]
    if len(set(paths)) != 3 or not all(p.is_file() and p.is_relative_to(directory.resolve()) for p in paths):
        return False
    for path, action, valid in zip(paths, ("controls", "controls", "evaluate"), (False, True, False)):
        request = json.loads((path.parent / "request.json").read_bytes())
        receipt = json.loads(path.read_bytes())
        ranks = receipt.get("ranks", [])
        if (request.get("devices") or request.get("distributed_backend") or request["parameters"]["action"] != action
                or receipt.get("status") != "passed" or not receipt.get("worker_pids_reaped") or len(ranks) != 1):
            return False
        rank = ranks[0]
        if (rank.get("exit_code") != 0 or rank.get("framework_source") != core
                or rank.get("binding", {}).get("status") != "cpu" or rank.get("result", {}).get("valid") is not valid):
            return False
    return True


def main():
    parser = argparse.ArgumentParser(__doc__)
    for name in ("source", "revision", "config", "prompt", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--override", action="append", default=[])
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Fresh output only; no restart or repair in place")
    config = project_agent_config(load_config(args.config, args.override))
    if config.usage.mode == "disabled":
        config.usage.mode = "observe_only"
    before = {str(p): digest(p) for root in (args.source, args.revision)
              for p in (root / "src").rglob("*") if p.is_file() and p.suffix in {".py", ".md"}}
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1",
           "OMP_NUM_THREADS": "1", "PYTHONPATH": str(args.revision / "src") + os.pathsep + str(args.revision)}
    probe = subprocess.run([sys.executable, "-B", "-c",
                            "import json; from kernel_optimizer.runtime.provenance import framework_source; print(json.dumps(framework_source()))"],
                           cwd=args.revision, env=env, capture_output=True, text=True, timeout=30, check=True)
    revision_core = json.loads(probe.stdout)
    project = args.revision / "src/kernel_optimizer/project"
    inputs = {n: (project / n).read_bytes() for n in ("evaluation.py", "reference_store.py", "request.py", "search.py")}
    inputs["execution.py"] = (args.revision / "src/kernel_optimizer/runtime/execution.py").read_bytes()
    inputs["worker.py"] = (args.revision / "src/kernel_optimizer/runtime/worker.py").read_bytes()
    inputs["task.json"] = json.dumps({"scope": "Fixed fresh CPU workers, frozen isolated revision, separate borrowed references and job outputs",
        "revision_core": revision_core, "seed": 20261103, "warmups": 1, "repeats": 2, "continuous_steps": 2,
        "worker_timeout_s": 120, "endpoint_order": ["failed reset controls", "valid controls", "failed evaluate with separate reference_dir"],
        "no_source_changes_or_runtime_retry": True, "no_nested_model_calls": True})
    store = RunStore.create(args.output.parent, args.output.name, {"kind": "failed-quality-worker-validation"})
    write_json(args.output / "validation-protocol.json", {"production_core": framework_source(), "revision_core": revision_core,
        "critical_before": before, "prompt_sha256": digest(args.prompt), "scope": "One generation, one CPU program, up to three sequential workers; no repair/application"})
    result = {"status": "started"}
    try:
        with Runtime(config, log_dir=args.output) as runtime:
            output, receipt = ProjectAgents(runtime, store).generate("framework-failed-quality-worker-validator", inputs,
                args.prompt.read_text(encoding="utf-8"), OUTPUTS, validator=validate)
        result.update(agent=receipt, artifacts={n: digest(output / n) for n in OUTPUTS})
        for name, raw in inputs.items():
            raw = raw.encode() if isinstance(raw, str) else raw
            if (output / "inputs" / name).read_bytes() != raw:
                raise ValueError("Frozen input changed: " + name)
        if any(digest(n) != h for n, h in before.items()):
            raise ValueError("Frozen production or isolated revision changed before execution")
        cwd = args.output / "execution-cwd"; cwd.mkdir()
        endpoint = args.output / "execution"
        result["endpoint"] = execute([sys.executable, "-B", str(output / OUTPUTS[0]), "--output", str(endpoint)],
                                     cwd, env, args.output / "execution.log", 480)
        target = endpoint / "integration-result.json"
        value = json.loads(target.read_bytes()) if target.is_file() else {}
        result["integration_result"] = value
        result["status"] = "isolated_worker_integration_recorded_not_applied" if (
            result["endpoint"]["returncode"] == 0 and check_records(value, endpoint, revision_core)
        ) else "integration_failed_no_retry_no_application"
        write_json(args.output / "validation-result.json", result)
        print(json.dumps({"status": result["status"], "session": receipt["session"], "model": receipt["model"]}), flush=True)
        return 0 if result["status"] == "isolated_worker_integration_recorded_not_applied" else 2
    except Exception as exc:
        result.update(status="generation_or_integration_exception_no_retry", error_type=type(exc).__name__)
        write_json(args.output / "validation-result.json", result)
        raise
    finally:
        unchanged = {n: digest(n) == h for n, h in before.items()}
        write_json(args.output / "preservation.json", {"files": unchanged, "all_unchanged": all(unchanged.values())})
        if not all(unchanged.values()):
            raise ValueError("Frozen source changed during generation/execution")


if __name__ == "__main__":
    raise SystemExit(main())
