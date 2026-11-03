"""One generic Agent revision, then fixed CPU reproduction and regression endpoints."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

from kernel_optimizer.config import load_config
from kernel_optimizer.project.agents import ProjectAgents
from kernel_optimizer.project.runtime_config import project_agent_config
from kernel_optimizer.runtime.execution import write_json
from kernel_optimizer.runtime.provenance import framework_source
from kernel_optimizer.store.run_store import RunStore
from kernel_optimizer.wiring import Runtime
from scripts.experiments.v7_develop_binding_dispatch import checkout, digest, execute

TESTS = ("test_v6_project_quality.py", "test_v6_measurement_lifetime.py", "test_v7_reference_store.py", "test_v7_binding_lifecycle.py", "test_v6_project_measurement.py", "test_failed_quality_evidence.py")
OUTPUTS = ("evaluation.py", "test_failed_quality_ownership.py", "change.json")


def validate(directory):
    for name in OUTPUTS[:2]:
        compile((directory / name).read_bytes(), name, "exec")
    change = json.loads((directory / OUTPUTS[2]).read_bytes())
    if change.get("status") not in {"revision", "not_reproduced"} or not all(
        isinstance(change.get(k), str) and change[k]
        for k in ("summary", "reasoning", "compatibility", "tests", "limitations")
    ):
        raise ValueError("change.json requires status revision/not_reproduced and nonempty descriptive fields")


def junit_counts(path):
    if not path.is_file():
        return None
    suites = ET.parse(path).getroot()
    cases = list(suites.iter("testcase"))
    return {"tests": len(cases), "failures": sum(c.find("failure") is not None for c in cases),
            "errors": sum(c.find("error") is not None for c in cases),
            "skipped": sum(c.find("skipped") is not None for c in cases)}


def main():
    parser = argparse.ArgumentParser(__doc__)
    for name in ("source", "baseline", "config", "prompt", "evidence", "output", "test-python"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--override", action="append", default=[])
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Fresh declared output required; no retry in place")
    before = {str(p): digest(p) for p in (args.baseline / "src").rglob("*") if p.is_file() and p.suffix in {".py", ".md"}}
    before.update({str(args.baseline / "tests" / n): digest(args.baseline / "tests" / n) for n in TESTS})
    production_before = {str(p): digest(p) for p in (args.source / "src").rglob("*") if p.is_file() and p.suffix in {".py", ".md"}}
    config = project_agent_config(load_config(args.config, args.override))
    if config.usage.mode == "disabled":
        config.usage.mode = "observe_only"
    project = args.baseline / "src/kernel_optimizer/project"
    inputs = {name: (project / name).read_bytes() for name in ("evaluation.py", "reference_store.py", "request.py")}
    inputs.update({"tests/" + name: (args.baseline / "tests" / name).read_bytes() for name in TESTS})
    inputs["execution.py"] = (args.baseline / "src/kernel_optimizer/runtime/execution.py").read_bytes()
    inputs["search.py"] = (project / "search.py").read_bytes()
    inputs["evidence.json"] = args.evidence.read_bytes()
    inputs["task.json"] = json.dumps({"scope": "Generic failed-observation artifact ownership with a separate borrowed reference directory; isolated baseline evaluation.py change only",
        "test_python": str(args.test_python), "regressions": TESTS,
        "order": ["original existing tests", "original new reproduction tests", "revision existing and new tests"],
        "no_gpu_or_closed_campaign_retry": True})
    store = RunStore.create(args.output.parent, args.output.name, {"kind": "failed-quality-ownership-development"})
    original, revision = args.output / "original", args.output / "revision"
    checkout(args.baseline, original)
    checkout(args.baseline, revision)
    write_json(args.output / "development-protocol.json", {"core": framework_source(), "critical_before": before, "production_before": production_before, "baseline": str(args.baseline),
        "prompt_sha256": digest(args.prompt), "evidence_sha256": digest(args.evidence), "tests": TESTS,
        "scope": "One generation; fixed CPU original baseline/reproduction then revision. No GPU/runtime repair/application."})
    result = {"status": "started", "checks": []}
    try:
        with Runtime(config, log_dir=args.output) as runtime:
            output, receipt = ProjectAgents(runtime, store).generate("framework-failed-quality-ownership-developer", inputs,
                args.prompt.read_text(encoding="utf-8"), OUTPUTS, validator=validate)
        result.update(agent=receipt, artifacts={n: digest(output / n) for n in OUTPUTS})
        for name, raw in inputs.items():
            raw = raw.encode() if isinstance(raw, str) else raw
            if (output / "inputs" / name).read_bytes() != raw:
                raise ValueError("Frozen input changed: " + name)
        if any(digest(name) != h for name, h in {**before, **production_before}.items()):
            raise ValueError("Frozen production or baseline input changed before tests")
        for tree in (original, revision):
            if any(digest(tree / Path(name).relative_to(args.baseline)) != h for name, h in before.items()):
                raise ValueError("Frozen isolated input changed before generated revision application")
        shutil.copyfile(output / "evaluation.py", revision / "src/kernel_optimizer/project/evaluation.py")
        for tree in (original, revision):
            shutil.copyfile(output / OUTPUTS[1], tree / "tests" / OUTPUTS[1])
        def run_check(label, tree, tests):
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": str(tree / "src") + os.pathsep + str(tree),
                   "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1"}
            xml = args.output / (label + ".xml")
            row = execute([str(args.test_python), "-B", "-m", "pytest", "-q", *tests, "--junitxml", str(xml)],
                          tree, env, args.output / (label + ".log"), 600)
            row.update(label=label, junit=junit_counts(xml))
            result["checks"].append(row)
            write_json(args.output / "development-result.json", result)
            return row
        baseline = run_check("original-regressions", original, ["tests/" + n for n in TESTS])
        if baseline["returncode"] != 0:
            result["status"] = "baseline_failed_no_repair_no_application"
        else:
            reproduction = run_check("original-reproduction", original, ["tests/" + OUTPUTS[1]])
            counts = reproduction["junit"] or {}
            change = json.loads((output / "change.json").read_bytes())
            if reproduction["returncode"] == 0:
                result["status"] = "not_reproduced_no_application"
            elif not (reproduction["returncode"] == 1 and counts.get("tests", 0) > 0
                      and counts.get("failures", 0) > 0 and counts.get("errors") == 0 and counts.get("skipped") == 0):
                result["status"] = "reproduction_error_no_repair_no_application"
            elif change["status"] != "revision" or digest(output / "evaluation.py") == digest(project / "evaluation.py"):
                result["status"] = "no_revision_no_application"
            else:
                revised = run_check("revision-regressions", revision, ["tests/" + n for n in (*TESTS, OUTPUTS[1])])
                counts = revised["junit"] or {}
                result["status"] = "isolated_validation_recorded_not_applied" if (
                    revised["returncode"] == 0 and counts.get("tests", 0) > 0 and counts.get("skipped") == 0
                ) else "revision_failed_no_repair_no_application"
        write_json(args.output / "development-result.json", result)
        print(json.dumps({"status": result["status"], "session": receipt["session"], "model": receipt["model"]}), flush=True)
        return 0 if result["status"] in {"isolated_validation_recorded_not_applied", "not_reproduced_no_application"} else 2
    except Exception as exc:
        result.update(status="generation_or_validation_exception_no_retry", error_type=type(exc).__name__)
        write_json(args.output / "development-result.json", result)
        raise
    finally:
        unchanged = {name: digest(name) == h for name, h in {**before, **production_before}.items()}
        write_json(args.output / "preservation.json", {"files": unchanged, "all_unchanged": all(unchanged.values())})
        if not all(unchanged.values()):
            raise ValueError("Frozen production or baseline input changed during development")


if __name__ == "__main__":
    raise SystemExit(main())
