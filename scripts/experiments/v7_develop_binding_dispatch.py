"""One configured Agent code generation, then fixed isolated CPU validation."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

from kernel_optimizer.config import load_config
from kernel_optimizer.project.agents import ProjectAgents
from kernel_optimizer.project.runtime_config import project_agent_config
from kernel_optimizer.runtime.execution import write_json
from kernel_optimizer.store.run_store import RunStore
from kernel_optimizer.wiring import Runtime

TESTS = (
    "test_v6_functional_binding.py", "test_v6_scoped_binding.py",
    "test_v6_binding_cost.py", "test_v7_binding_lifecycle.py",
)
OUTPUTS = ("binding.py", "test_binding_dispatch_revision.py",
           "benchmark_binding_dispatch.py", "change.json")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate(directory):
    for name in OUTPUTS[:-1]:
        compile((directory / name).read_bytes(), name, "exec")
    value = json.loads((directory / "change.json").read_bytes())
    if not isinstance(value, dict) or not {"summary", "reasoning", "compatibility", "tests", "limitations"} <= value.keys():
        raise ValueError("change.json requires summary/reasoning/compatibility/tests/limitations")


def checkout(source, target):
    target.mkdir()
    for folder, suffixes in (("src", {".py", ".md"}), ("tests", {".py"})):
        for path in (source / folder).rglob("*"):
            if path.is_file() and path.suffix in suffixes and "__pycache__" not in path.parts:
                dest = target / path.relative_to(source)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, dest)
    shutil.copyfile(source / "pyproject.toml", target / "pyproject.toml")


def execute(argv, cwd, env, log, timeout):
    start = time.monotonic()
    try:
        with log.open("xb") as stream:
            done = subprocess.run(argv, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                                  stdout=stream, stderr=subprocess.STDOUT, timeout=timeout)
        return {"argv": argv, "returncode": done.returncode, "wall_s": time.monotonic()-start,
                "log": str(log), "bytes": log.stat().st_size, "sha256": digest(log)}
    except subprocess.TimeoutExpired:
        return {"argv": argv, "returncode": None, "status": "timeout", "wall_s": time.monotonic()-start,
                "log": str(log), "bytes": log.stat().st_size, "sha256": digest(log)}


def main():
    parser = argparse.ArgumentParser(__doc__)
    for name in ("source", "config", "evidence", "prompt", "output", "test-python"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--override", action="append", default=[])
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a fresh declared output, no retry in place")
    config = project_agent_config(load_config(args.config, args.override))
    if config.usage.mode == "disabled":
        config.usage.mode = "observe_only"
    fixed = [p for p in (args.source / "src").rglob("*") if p.is_file() and p.suffix in {".py", ".md"}]
    fixed += [args.source / "tests" / name for name in TESTS]
    before = {str(p): digest(p) for p in fixed}
    project = args.source / "src/kernel_optimizer/project"
    inputs = {name: (project/name).read_bytes() for name in
              ("binding.py", "discovery.py", "evaluation.py")}
    inputs["binding-contract.md"] = (project/"binding_contract.md").read_bytes()
    inputs.update({"tests/"+name: (args.source/"tests"/name).read_bytes() for name in TESTS})
    inputs["evidence.json"] = args.evidence.read_bytes()
    inputs["task.json"] = json.dumps({"scope": "Generic BindingSession overhead code change only; preserve all existing semantics",
        "test_python": str(args.test_python), "regressions": list(TESTS),
        "original_and_revision_benchmark_order": ["original", "revision", "revision", "original"],
        "application": "Isolated output only; no production application, GPU or originating experiment rerun"}, indent=2)
    store = RunStore.create(args.output.parent, args.output.name, {"kind": "framework-binding-code-generation"})
    result = {"status": "started", "prompt_sha256": digest(args.prompt), "evidence_sha256": digest(args.evidence)}
    write_json(args.output/"development-protocol.json", {**result, "critical_before": before})
    try:
        with Runtime(config, log_dir=args.output) as runtime:
            output, receipt = ProjectAgents(runtime, store).generate("framework-binding-developer", inputs,
                args.prompt.read_text(encoding="utf-8"), OUTPUTS, validator=validate)
        result.update(status="generated", agent=receipt, artifacts={name: digest(output/name) for name in OUTPUTS})
        write_json(args.output/"development-result.json", result)
        for name, raw in inputs.items():
            raw = raw.encode() if isinstance(raw, str) else raw
            if (output/"inputs"/name).read_bytes() != raw:
                raise ValueError("Agent changed frozen input: "+name)
        if any(digest(name) != old for name, old in before.items()):
            raise ValueError("Production input changed before isolated validation")
        original, revision = args.output/"original", args.output/"revision"
        checkout(args.source, original)
        checkout(args.source, revision)
        shutil.copyfile(output/"binding.py", revision/"src/kernel_optimizer/project/binding.py")
        shutil.copyfile(output/"test_binding_dispatch_revision.py", revision/"tests/test_binding_dispatch_revision.py")
        result["checks"] = []
        for label, tree in (("original", original), ("revision", revision)):
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": str(tree/"src")+os.pathsep+str(tree),
                   "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1"}
            tests = ["tests/"+name for name in TESTS]
            if label == "revision":
                tests.append("tests/test_binding_dispatch_revision.py")
            row = execute([str(args.test_python), "-B", "-m", "pytest", "-q", *tests], tree, env,
                          args.output/(label+"-tests.log"), 600)
            result["checks"].append({"checkout": label, **row})
            write_json(args.output/"development-result.json", result)
        if any(r["returncode"] != 0 for r in result["checks"]):
            result["status"] = "regression_failed_no_repair_no_application"
        else:
            result["benchmarks"] = []
            for index, label in enumerate(("original", "revision", "revision", "original")):
                tree = original if label == "original" else revision
                env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": str(tree/"src")+os.pathsep+str(tree),
                       "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1"}
                row = execute([str(args.test_python), "-B", str(output/"benchmark_binding_dispatch.py")], tree, env,
                              args.output/f"benchmark-{index}-{label}.log", 120)
                result["benchmarks"].append({"checkout": label, **row})
                write_json(args.output/"development-result.json", result)
                if row["returncode"] != 0:
                    break
            result["status"] = "isolated_validation_recorded_not_applied" if len(result["benchmarks"]) == 4 and all(r["returncode"] == 0 for r in result["benchmarks"]) else "benchmark_failed_no_repair_no_application"
        write_json(args.output/"development-result.json", result)
        print(json.dumps({"status": result["status"], "session": receipt["session"], "model": receipt["model"]}), flush=True)
        return 0 if result["status"] == "isolated_validation_recorded_not_applied" else 2
    except Exception as exc:
        result.update(status="generation_or_validation_exception_no_retry", error_type=type(exc).__name__)
        write_json(args.output/"development-result.json", result)
        raise
    finally:
        unchanged = {name: digest(name) == old for name, old in before.items()}
        write_json(args.output/"preservation.json", {"files": unchanged, "all_unchanged": all(unchanged.values())})
        if not all(unchanged.values()):
            raise ValueError("Production input changed during isolated development")


if __name__ == "__main__":
    raise SystemExit(main())
