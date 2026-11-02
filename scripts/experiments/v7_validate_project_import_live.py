"""One real Agent client execution, followed by one fixed independent CPU endpoint."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

from kernel_optimizer.config import load_config
from kernel_optimizer.project.agents import ProjectAgents
from kernel_optimizer.project.runtime_config import project_agent_config, worker_environment
from kernel_optimizer.runtime.provenance import framework_source
from kernel_optimizer.runtime.execution import write_json
from kernel_optimizer.store.run_store import RunStore
from kernel_optimizer.wiring import Runtime
from scripts.experiments.v7_develop_binding_dispatch import execute

OUTPUTS = ("verify_import_environment.py", "agent-execution.json")
MODULES = ("kernel_optimizer.project.runtime_config", "kernel_optimizer.project.binding",
           "kernel_optimizer.project.candidate_check")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate(directory):
    compile((directory/OUTPUTS[0]).read_bytes(), OUTPUTS[0], "exec")
    value = json.loads((directory/OUTPUTS[1]).read_bytes())
    if value.get("status") not in {"passed", "failed"} or not isinstance(value.get("checks"), list):
        raise ValueError("Retain execution status passed/failed and checks list")


def check_execution(value, source, expected_core):
    # The prompt permits Python provenance without specifying its JSON shape.
    # Accept a literal executable or a descriptor; both must identify this Python.
    if not isinstance(value, dict):
        return False
    python = value.get("python")
    executable = python.get("executable") if isinstance(python, dict) else python
    if value.get("status") != "passed" or executable != sys.executable or value.get("framework_source") != expected_core:
        return False
    checks = value.get("checks")
    if not isinstance(checks, list) or not checks or not all(
        isinstance(check, dict) and check.get("passed") is True for check in checks
    ) or not isinstance(value.get("limitations"), list):
        return False
    modules = value.get("modules")
    if not isinstance(modules, dict):
        return False
    for module in MODULES:
        path = source/"src"/Path(*module.split(".")).with_suffix(".py")
        actual = modules.get(module, {})
        if not isinstance(actual, dict) or actual.get("path") != str(path.resolve()) or actual.get("sha256") != digest(path):
            return False
    return True


def main():
    parser = argparse.ArgumentParser(__doc__)
    for name in ("source", "config", "prompt", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--override", action="append", default=[])
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Fresh declared output required; no retry in place")
    config = project_agent_config(load_config(args.config, args.override))
    if config.opencode.server_url:
        raise ValueError("This declared validation requires an owned server")
    if config.usage.mode == "disabled":
        config.usage.mode = "observe_only"
    core = framework_source()
    before = {str(p): digest(p) for p in (args.source/"src").rglob("*") if p.is_file() and p.suffix in {".py", ".md"}}
    project = args.source/"src/kernel_optimizer/project"
    inputs = {"runtime_config.py": (project/"runtime_config.py").read_bytes(),
              "binding.py": (project/"binding.py").read_bytes(),
              "binding-contract.md": (project/"binding_contract.md").read_bytes(),
              "task.json": json.dumps({"scope": "Normal live Agent imports and small CPU framework-client execution",
                   "modules": MODULES, "execution_order": ["Agent tool once", "independent fresh-process endpoint once"],
                   "no_environment_repair": True, "no_gpu_model_source_copy": True}, indent=2)}
    store = RunStore.create(args.output.parent, args.output.name, {"kind": "project-import-live-validation"})
    write_json(args.output/"validation-protocol.json", {"core": core, "critical_before": before,
        "prompt_sha256": digest(args.prompt), "worker_environment": worker_environment(),
        "scope": "One real Agent executable normal-import client; one independent CPU endpoint; no GPU, edits or retry"})
    result = {"status": "started"}
    try:
        with Runtime(config, log_dir=args.output) as runtime:
            output, receipt = ProjectAgents(runtime, store).generate("framework-project-import-client", inputs,
                args.prompt.read_text(encoding="utf-8"), OUTPUTS, validator=validate)
        result.update(agent=receipt, artifacts={name: digest(output/name) for name in OUTPUTS})
        for name, raw in inputs.items():
            raw = raw.encode() if isinstance(raw, str) else raw
            if (output/"inputs"/name).read_bytes() != raw:
                raise ValueError("Frozen input changed: "+name)
        agent_result = json.loads((output/OUTPUTS[1]).read_bytes())
        result["agent_execution"] = agent_result
        if not check_execution(agent_result, args.source, core):
            result["status"] = "agent_execution_failed_no_retry"
        else:
            cwd = args.output/"independent-cwd"
            cwd.mkdir()
            env = {**os.environ, **{k: str(v) for k, v in config.opencode.server_env.items()}}
            target = args.output/"independent-execution.json"
            result["independent_endpoint"] = execute([sys.executable, "-B", str(output/OUTPUTS[0]), "--output", str(target)],
                cwd, env, args.output/"independent-execution.log", 120)
            value = json.loads(target.read_bytes()) if target.is_file() else {}
            result["independent_execution"] = value
            result["status"] = "live_execution_recorded" if result["independent_endpoint"]["returncode"] == 0 and check_execution(value, args.source, core) else "independent_execution_failed_no_retry"
        write_json(args.output/"validation-result.json", result)
        print(json.dumps({"status": result["status"], "session": receipt["session"], "model": receipt["model"]}), flush=True)
        return 0 if result["status"] == "live_execution_recorded" else 2
    except Exception as exc:
        result.update(status="generation_or_execution_exception_no_retry", error_type=type(exc).__name__)
        write_json(args.output/"validation-result.json", result)
        raise
    finally:
        unchanged = {name: digest(name) == old for name, old in before.items()}
        write_json(args.output/"preservation.json", {"files": unchanged, "all_unchanged": all(unchanged.values())})
        if not all(unchanged.values()):
            raise ValueError("Framework source changed during live validation")


if __name__ == "__main__":
    raise SystemExit(main())
