"""One default-off trace-window boundary evidence implementation and fixed isolated CPU checks."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import xml.etree.ElementTree as ET

from kernel_optimizer.config import load_config
from kernel_optimizer.project.agents import ProjectAgents
from kernel_optimizer.project.runtime_config import project_agent_config
from kernel_optimizer.runtime.execution import write_json
from kernel_optimizer.runtime.provenance import framework_source
from kernel_optimizer.store.run_store import RunStore
from kernel_optimizer.wiring import Runtime

PROJECT = "src/kernel_optimizer/project/"
CHANGES = tuple(PROJECT + n for n in (
    "trace_boundary.py", "communication.py", "timeline.py", "trace_boundary_contract.md"))
NEW_TEST = "tests/test_v7_trace_boundary.py"
TESTS = ("test_v6_timeline.py", "test_v6_communication_observations.py",
         "test_v6_replacement_trace.py", "test_v6_measurement_lifetime.py",
         "test_v6_project_quality.py", "test_v6_observation_artifacts.py")
READS = tuple(PROJECT + n for n in (
    "trace.py", "metric_diagnostics.py", "collectors.py", "evaluation.py", "request.py", "execution_policy.py",
    "resource_lifecycle.py", "observation_artifacts.py", "runtime_config.py")) + (
    "src/kernel_optimizer/runtime/execution.py", "src/kernel_optimizer/runtime/worker.py",
    "src/kernel_optimizer/store/run_store.py", "src/kernel_optimizer/store/materialization.py")
OUTPUTS = (*CHANGES, NEW_TEST, "change.json")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def inventory(root):
    return {p.relative_to(root).as_posix(): digest(p) for p in root.rglob("*") if p.is_file()}


def checkout(source, target):
    target.mkdir()
    for folder, suffixes in (("src", {".py", ".md"}), ("tests", {".py"})):
        for p in (source / folder).rglob("*"):
            if p.is_file() and p.suffix in suffixes and "__pycache__" not in p.parts:
                dest = target / p.relative_to(source)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(p, dest)
    shutil.copyfile(source / "pyproject.toml", target / "pyproject.toml")


def validate(directory):
    for name in (*CHANGES, NEW_TEST):
        data = (directory / name).read_bytes()
        if not data:
            raise ValueError("Empty requested output: " + name)
        if name.endswith(".py"):
            compile(data, name, "exec")
    d = json.loads((directory / "change.json").read_bytes())
    if not all(isinstance(d.get(k), str) and d[k].strip() for k in
               ("summary", "reasoning", "compatibility", "tests", "limitations", "rollback")):
        raise ValueError("change.json requires six nonempty descriptive strings")


def main():
    parser = argparse.ArgumentParser(__doc__)
    for name in ("source", "production", "config", "prompt", "evidence", "output", "test-python"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Fresh declared output required; no retry in place")
    before = {str(p): digest(p) for root in (args.source, args.production)
              for p in (root / "src").rglob("*") if p.is_file() and p.suffix in {".py", ".md"}}
    before.update({str(args.source / "tests" / n): digest(args.source / "tests" / n) for n in TESTS})
    cfg = project_agent_config(load_config(args.config, []))
    if cfg.usage.mode != "observe_only":
        raise ValueError("Declared observe-only usage configuration required")
    store = RunStore.create(args.output.parent, args.output.name, {"kind": "trace-boundary-development"})
    original, revision = args.output / "original", args.output / "revision"
    checkout(args.source, original)
    checkout(args.source, revision)
    frozen = inventory(original)
    if inventory(revision) != frozen:
        raise ValueError("Pre-generation isolated copies differ")
    inputs = {"current/" + n: (args.source / n).read_bytes()
              for n in dict.fromkeys((*CHANGES, *READS)) if (args.source / n).is_file()}
    inputs.update({"current/tests/" + n: (args.source / "tests" / n).read_bytes() for n in TESTS})
    import importlib.util
    spec = importlib.util.find_spec("torch")
    if spec is None or not spec.submodule_search_locations:
        raise ValueError("Installed worker PyTorch source unavailable")
    torch_profiler = Path(next(iter(spec.submodule_search_locations))) / "profiler" / "profiler.py"
    inputs["library/torch-profiler.py"] = torch_profiler.read_bytes()
    before[str(torch_profiler)] = digest(torch_profiler)
    inputs["evidence.json"] = args.evidence.read_bytes()
    inputs["task.json"] = json.dumps({
        "scope": "Default-off read-only trace-window boundary evidence; preserve original raw events, filtered metrics, operation counts, timing and acceptance",
        "allowed_outputs": OUTPUTS, "test_python": str(args.test_python),
        "fixed_checks": ["original existing six files once", "revision same six plus new tests once"],
        "prohibited_generation_execution": "No pytest/worker/GPU/PG/integration or copies/overlays/path repairs",
        "rollback": "Frozen baseline and production remain unchanged; generated revision is isolated",
        "next": "Actual code/test review then bounded NEW ordinary real-project use if supported; no closed trace/workload/candidate correction or report/integration role",
    }, indent=2)
    write_json(args.output / "development-protocol.json", {
        "core": framework_source(), "source": str(args.source), "production": str(args.production),
        "critical_before": before, "isolated_before": frozen, "prompt_sha256": digest(args.prompt),
        "evidence_sha256": digest(args.evidence), "allowed_outputs": OUTPUTS, "tests": TESTS,
        "scope": "One generation; original/revised CPU suite once each,600s; no runtime repair/GPU/application",
    })
    result = {"status": "started", "checks": []}
    try:
        with Runtime(cfg, log_dir=args.output) as runtime:
            output, receipt = ProjectAgents(runtime, store).generate(
                "framework-trace-boundary-developer", inputs,
                args.prompt.read_text(encoding="utf-8"), OUTPUTS, validator=validate)
        result.update(agent=receipt, artifacts={n: digest(output / n) for n in OUTPUTS})
        for n, raw in inputs.items():
            raw = raw.encode() if isinstance(raw, str) else raw
            if (output / "inputs" / n).read_bytes() != raw:
                raise ValueError("Frozen delivered input changed: " + n)
        if any(digest(n) != h for n, h in before.items()):
            raise ValueError("Baseline or production changed during generation")
        if any(inventory(tree) != frozen for tree in (original, revision)):
            raise ValueError("Pre-generation isolated checkout changed")
        for n in (*CHANGES, NEW_TEST):
            dest = revision / n
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(output / n, dest)

        def run_check(label, tree, names):
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": str(tree / "src") + os.pathsep + str(tree),
                   "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1",
                   "TMPDIR": str(args.output / label / "tmp"),
                   "KERNEL_OPT_REFERENCE_CACHE": str(args.output / label / "references")}
            env.pop("KERNEL_OPT_ARTIFACT_CACHE", None)
            env.pop("KERNEL_OPT_TRACE_COMPRESSION", None)
            env.pop("KERNEL_OPT_TRACE_SPOOL_DIR", None)
            env.pop("KERNEL_OPT_TRACE_BOUNDARY_EVIDENCE", None)
            for key in ("TMPDIR", "KERNEL_OPT_REFERENCE_CACHE"):
                Path(env[key]).mkdir(parents=True, exist_ok=False)
            xml, log = args.output / (label + ".xml"), args.output / (label + ".log")
            argv = [str(args.test_python), "-B", "-m", "pytest", "-q", *names, "--junitxml", str(xml)]
            start = time.monotonic()
            with log.open("xb") as stream:
                try:
                    done = subprocess.run(argv, cwd=tree, env=env, stdin=subprocess.DEVNULL,
                                          stdout=stream, stderr=subprocess.STDOUT, timeout=600)
                    code, status = done.returncode, "completed"
                except subprocess.TimeoutExpired:
                    code, status = None, "timeout"
            counts = None
            if xml.is_file():
                cases = list(ET.parse(xml).getroot().iter("testcase"))
                counts = {"tests": len(cases), **{k: sum(c.find(tag) is not None for c in cases)
                          for k, tag in (("failures", "failure"), ("errors", "error"), ("skipped", "skipped"))}}
            row = {"label": label, "argv": argv, "returncode": code, "status": status,
                   "wall_s": time.monotonic()-start, "log": str(log), "bytes": log.stat().st_size,
                   "sha256": digest(log), "junit": counts}
            result["checks"].append(row)
            write_json(args.output / "development-result.json", result)
            return row

        def passed(row):
            c = row["junit"] or {}
            return row["returncode"] == 0 and c.get("tests", 0) > 0 and all(c.get(n) == 0 for n in ("failures", "errors", "skipped"))

        original_check = run_check("original-regressions", original, ["tests/" + n for n in TESTS])
        if not passed(original_check):
            result["status"] = "baseline_failed_no_repair_no_application"
        else:
            revised = run_check("revision-regressions", revision, [*["tests/" + n for n in TESTS], NEW_TEST])
            result["status"] = "isolated_revision_validated_not_applied" if passed(revised) else "revision_failed_no_repair_no_application"
        write_json(args.output / "development-result.json", result)
        print(json.dumps({"status": result["status"], "session": receipt["session"], "model": receipt["model"]}), flush=True)
        return 0 if result["status"] == "isolated_revision_validated_not_applied" else 2
    except Exception as exc:
        result.update(status="generation_or_validation_exception_no_retry", error_type=type(exc).__name__)
        write_json(args.output / "development-result.json", result)
        raise
    finally:
        unchanged = {n: Path(n).is_file() and digest(n) == h for n, h in before.items()}
        write_json(args.output / "preservation.json", {"files": unchanged, "all_unchanged": all(unchanged.values())})
        if not all(unchanged.values()):
            raise ValueError("Frozen source changed during development")


if __name__ == "__main__":
    raise SystemExit(main())
