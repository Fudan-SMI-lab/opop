"""One real Agent native test generation, then two fixed leased GPU jobs."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from kernel_optimizer.config import load_config
from kernel_optimizer.project.agents import ProjectAgents
from kernel_optimizer.project.runtime_config import project_agent_config
from kernel_optimizer.runtime.execution import ExecutionRequest, LocalExecutor, write_json
from kernel_optimizer.runtime.provenance import framework_source
from kernel_optimizer.store.run_store import RunStore
from kernel_optimizer.wiring import Runtime

OUTPUTS = ("native_binding_validation.py", "validation.json")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def manifest(tree):
    return {str(p.relative_to(tree)): digest(p) for p in sorted((tree / "src").rglob("*"))
            if p.is_file() and p.suffix in {".py", ".md"}}


def validate(directory):
    compile((directory / OUTPUTS[0]).read_bytes(), OUTPUTS[0], "exec")
    value = json.loads((directory / OUTPUTS[1]).read_bytes())
    if not isinstance(value, dict) or not all(isinstance(value.get(k), str) and value[k]
                                             for k in ("summary", "coverage", "limitations")):
        raise ValueError("validation.json requires nonempty summary/coverage/limitations")


def execute_plan(path):
    plan = json.loads(path.read_bytes())
    if framework_source() != plan["core"]:
        raise ValueError("Selected checkout does not match declared worker core")
    receipt = LocalExecutor().run(ExecutionRequest.model_validate(plan["request"]))
    return 0 if receipt["status"] == "passed" else 2


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--execute-plan", type=Path)
    for name in ("source", "original", "revision", "config", "prompt", "output", "worker-python", "lease-dir"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--devices", nargs="+")
    parser.add_argument("--override", action="append", default=[])
    args = parser.parse_args()
    if args.execute_plan:
        return execute_plan(args.execute_plan)
    if any(getattr(args, n) is None for n in
           ("source", "original", "revision", "config", "prompt", "output", "worker_python", "lease_dir", "devices")):
        parser.error("all generation/execution arguments are required")
    if len(args.devices) != 2 or args.output.exists():
        raise ValueError("Exactly two devices and a fresh output are required")
    trees = {"production": args.source, "original": args.original, "revision": args.revision}
    before = {label: manifest(tree) for label, tree in trees.items()}
    config = project_agent_config(load_config(args.config, args.override))
    if config.usage.mode == "disabled":
        config.usage.mode = "observe_only"
    inputs = {label + "-binding.py": (tree / "src/kernel_optimizer/project/binding.py").read_bytes()
              for label, tree in (("original", args.original), ("revision", args.revision))}
    for name in ("binding_contract.md", "discovery.py"):
        inputs[name] = (args.source / "src/kernel_optimizer/project" / name).read_bytes()
    for name in ("worker.py", "execution.py"):
        inputs[name] = (args.source / "src/kernel_optimizer/runtime" / name).read_bytes()
    for name in ("test_binding_dispatch_revision.py", "test_v7_binding_dispatch_compatibility.py", "test_v7_binding_lifecycle.py"):
        inputs[name] = (args.revision / "tests" / name).read_bytes()
    parameters = {"seed": 20261103, "warmups": 2, "repeats": 3}
    inputs["task.json"] = json.dumps({"kind": "generic native BindingSession compatibility validation",
        "parameters": parameters, "endpoints": ["original", "revision"],
        "devices": "two leased CUDA devices with existing NCCL group",
        "worker_timeout_s": 300, "collective_timeout_s": 120,
        "application": "No production application, performance campaign, retry or benchmark winner"})
    store = RunStore.create(args.output.parent, args.output.name, {"kind": "binding-native-validation"})
    result = {"status": "started", "prompt_sha256": digest(args.prompt), "endpoints": []}
    write_json(args.output / "native-protocol.json", {**result, "source_before": before, "parameters": parameters})
    try:
        with Runtime(config, log_dir=args.output) as runtime:
            output, receipt = ProjectAgents(runtime, store).generate("framework-binding-native-validator", inputs,
                args.prompt.read_text(encoding="utf-8"), OUTPUTS, validator=validate)
        result.update(status="generated", agent=receipt, artifacts={n: digest(output / n) for n in OUTPUTS})
        write_json(args.output / "native-result.json", result)
        for name, raw in inputs.items():
            raw = raw.encode() if isinstance(raw, str) else raw
            if (output / "inputs" / name).read_bytes() != raw:
                raise ValueError("Changed frozen input: " + name)
        if any(manifest(tree) != before[label] for label, tree in trees.items()):
            raise ValueError("Source changed before native execution")
        for index, label in enumerate(("original", "revision")):
            tree = trees[label]
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": str(tree / "src") + os.pathsep + str(tree),
                   "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1"}
            core = json.loads(subprocess.check_output([str(args.worker_python), "-B", "-c",
                "import json;from kernel_optimizer.runtime.provenance import framework_source;print(json.dumps(framework_source()))"],
                cwd=tree, env=env, text=True))
            job = args.output / "jobs" / f"{index}-{label}"
            request = ExecutionRequest(entry=output / OUTPUTS[0], cwd=tree, output=job,
                lease_dir=args.lease_dir, devices=args.devices, python=str(args.worker_python),
                distributed_backend="nccl", worker_timeout_s=300, collective_timeout_s=120,
                parameters=parameters, env={k: env[k] for k in ("PYTHONPATH", "PYTHONNOUSERSITE", "PYTHONDONTWRITEBYTECODE", "OMP_NUM_THREADS")})
            plan = args.output / (label + "-execution-plan.json")
            write_json(plan, {"core": core, "request": request.model_dump(mode="json")})
            log = args.output / (label + "-controller.log")
            with log.open("xb") as stream:
                done = subprocess.run([str(args.worker_python), "-B", str(Path(__file__).resolve()), "--execute-plan", str(plan)],
                                      cwd=tree, env=env, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT)
            native = json.loads((job / "receipt.json").read_bytes()) if (job / "receipt.json").exists() else None
            row = {"checkout": label, "returncode": done.returncode, "core": core, "log_sha256": digest(log),
                   "receipt": str(job / "receipt.json"), "status": native["status"] if native else "missing_receipt"}
            result["endpoints"].append(row)
            write_json(args.output / "native-result.json", result)
            if done.returncode or native is None or native["status"] != "passed":
                result["status"] = "native_failed_no_retry_no_application"
                break
            if len(native["ranks"]) != 2:
                raise ValueError("Expected two actual ranks")
            for rank in native["ranks"]:
                value = rank.get("result", {})
                if rank.get("framework_source") != core or rank.get("exit_code") != 0 or not (
                    value.get("status") == "passed" and isinstance(value.get("tests"), list) and value["tests"]
                    and isinstance(value.get("coverage"), dict) and value["coverage"]
                    and isinstance(value.get("limitations"), list)):
                    raise ValueError("Native rank evidence contract failed")
        else:
            result["status"] = "native_validation_recorded_not_applied"
        write_json(args.output / "native-result.json", result)
        print(json.dumps({"status": result["status"], "session": receipt["session"], "model": receipt["model"]}), flush=True)
        return 0 if result["status"] == "native_validation_recorded_not_applied" else 2
    except Exception as exc:
        result.update(status="generation_or_native_exception_no_retry", error_type=type(exc).__name__)
        write_json(args.output / "native-result.json", result)
        raise
    finally:
        unchanged = {label: manifest(tree) == before[label] for label, tree in trees.items()}
        write_json(args.output / "preservation.json", {"sources": unchanged, "all_unchanged": all(unchanged.values())})
        if not all(unchanged.values()):
            raise ValueError("Frozen framework source changed")


if __name__ == "__main__":
    raise SystemExit(main())
