"""One real project-Agent runtime fix generation and isolated regression execution."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil

from kernel_optimizer.config import load_config
from kernel_optimizer.project.agents import ProjectAgents
from kernel_optimizer.project.runtime_config import project_agent_config
from kernel_optimizer.runtime.execution import write_json
from kernel_optimizer.store.run_store import RunStore
from kernel_optimizer.wiring import Runtime
from scripts.experiments.v7_develop_binding_dispatch import checkout, digest, execute

TESTS = ("test_v6_worker_environment.py", "test_v7_prompt_versions.py",
         "test_v7_candidate_check.py", "test_v6_generation_snapshot.py")
OUTPUTS = ("runtime_config.py", "test_project_import_environment.py", "change.json")


def validate(directory):
    for name in OUTPUTS[:2]:
        compile((directory/name).read_bytes(), name, "exec")
    value = json.loads((directory/"change.json").read_bytes())
    if not isinstance(value, dict) or not {"summary", "reasoning", "compatibility", "tests", "limitations"} <= value.keys():
        raise ValueError("change.json requires summary/reasoning/compatibility/tests/limitations")


def main():
    parser = argparse.ArgumentParser(__doc__)
    for name in ("source", "config", "evidence", "prompt", "output", "test-python"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--override", action="append", default=[])
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a fresh declared output; no retry in place")
    config = project_agent_config(load_config(args.config, args.override))
    if config.usage.mode == "disabled":
        config.usage.mode = "observe_only"
    fixed = [p for p in (args.source/"src").rglob("*") if p.is_file() and p.suffix in {".py", ".md"}]
    fixed += [args.source/"tests"/name for name in TESTS]
    before = {str(p): digest(p) for p in fixed}
    inputs = {"runtime_config.py": (args.source/"src/kernel_optimizer/project/runtime_config.py").read_bytes(),
              "config.py": (args.source/"src/kernel_optimizer/config.py").read_bytes(),
              "server-runtime.py": (args.source/"src/kernel_optimizer/agents/runtime.py").read_bytes(),
              "project-agents.py": (args.source/"src/kernel_optimizer/project/agents.py").read_bytes(),
              "evidence.json": args.evidence.read_bytes()}
    inputs.update({"tests/"+name: (args.source/"tests"/name).read_bytes() for name in TESTS})
    store = RunStore.create(args.output.parent, args.output.name, {"kind": "project-import-environment-development"})
    original, revision = args.output/"original", args.output/"revision"
    checkout(args.source, original)
    checkout(args.source, revision)
    inputs["task.json"] = json.dumps({"scope": "Project Agent framework import identity, no workload/model/worker policy change",
        "source_checkout": str(args.source), "fixed_original_checkout": str(original),
        "test_python": str(args.test_python), "regressions": list(TESTS),
        "application": "Isolated generated runtime_config.py only; no automatic application or GPU work"}, indent=2)
    result = {"status": "started", "prompt_sha256": digest(args.prompt), "evidence_sha256": digest(args.evidence)}
    write_json(args.output/"development-protocol.json", {**result, "critical_before": before})
    try:
        with Runtime(config, log_dir=args.output) as runtime:
            output, receipt = ProjectAgents(runtime, store).generate("framework-project-environment-developer", inputs,
                args.prompt.read_text(encoding="utf-8"), OUTPUTS, validator=validate)
        result.update(status="generated", agent=receipt, artifacts={name: digest(output/name) for name in OUTPUTS})
        write_json(args.output/"development-result.json", result)
        for name, raw in inputs.items():
            raw = raw.encode() if isinstance(raw, str) else raw
            if (output/"inputs"/name).read_bytes() != raw:
                raise ValueError("Agent changed frozen input: "+name)
        if any(digest(name) != old for name, old in before.items()):
            raise ValueError("Production input changed before isolated validation")
        for tree in (original, revision):
            for src in (args.source/"src").rglob("*"):
                if src.is_file() and src.suffix in {".py", ".md"}:
                    if digest(tree/src.relative_to(args.source)) != digest(src):
                        raise ValueError("Fixed isolated source changed before validation")
        shutil.copyfile(output/"runtime_config.py", revision/"src/kernel_optimizer/project/runtime_config.py")
        shutil.copyfile(output/"test_project_import_environment.py", revision/"tests/test_project_import_environment.py")
        result["checks"] = []
        for label, tree in (("original", original), ("revision", revision)):
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": str(tree/"src")+os.pathsep+str(tree),
                   "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1"}
            tests = ["tests/"+name for name in TESTS]
            if label == "revision":
                tests.append("tests/test_project_import_environment.py")
            row = execute([str(args.test_python), "-B", "-m", "pytest", "-q", *tests], tree, env,
                          args.output/(label+"-tests.log"), 600)
            result["checks"].append({"checkout": label, **row})
            write_json(args.output/"development-result.json", result)
            if row["returncode"] != 0:
                break
        result["status"] = "isolated_validation_recorded_not_applied" if len(result["checks"]) == 2 and all(r["returncode"] == 0 for r in result["checks"]) else "regression_failed_no_repair_no_application"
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
