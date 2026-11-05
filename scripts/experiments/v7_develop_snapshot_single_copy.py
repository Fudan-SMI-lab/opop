"""One explicit CUDA snapshot host-copy capability, fixed CPU checks and one leased native pair."""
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

CHANGES = ("src/kernel_optimizer/project/evaluation.py",
           "src/kernel_optimizer/project/snapshot_copy.py",
           "src/kernel_optimizer/project/snapshot_copy_contract.md")
NEW_TEST = "tests/test_v7_snapshot_single_copy.py"
TESTS = ("test_v6_project_quality.py", "test_v6_measurement_lifetime.py",
         "test_v6_observation_artifacts.py", "test_v7_reference_store.py",
         "test_v6_replacement_trace.py", "test_v7_preparation_boundary.py")
READS = ("src/kernel_optimizer/runtime/execution.py",
         "src/kernel_optimizer/runtime/worker.py",
         "src/kernel_optimizer/runtime/provenance.py",
         "src/kernel_optimizer/project/reference_store.py",
         "tests/test_v6_execution.py")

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
    parser.add_argument("--test-gpu-uuid", required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Fresh declared output required; no retry in place")
    before = {str(p): digest(p) for root in (args.source, args.production)
              for p in (root / "src").rglob("*") if p.is_file() and p.suffix in {".py", ".md"}}
    before.update({str(args.source / "tests" / n): digest(args.source / "tests" / n) for n in TESTS})
    cfg = project_agent_config(load_config(args.config, []))
    if cfg.usage.mode != "observe_only":
        raise ValueError("Declared observe-only usage configuration required")
    store = RunStore.create(args.output.parent, args.output.name, {"kind": "snapshot-single-copy-development"})
    original, revision = args.output / "original", args.output / "revision"
    checkout(args.source, original)
    checkout(args.source, revision)
    frozen = inventory(original)
    if inventory(revision) != frozen:
        raise ValueError("Pre-generation isolated copies differ")
    inputs = {"current/" + n: (args.source / n).read_bytes()
              for n in dict.fromkeys((*CHANGES, *READS)) if (args.source / n).is_file()}
    inputs.update({"current/tests/" + n: (args.source / "tests" / n).read_bytes() for n in TESTS})
    inputs["evidence.json"] = args.evidence.read_bytes()
    inputs["task.json"] = json.dumps({
        "scope": "Default-off single host copy for narrowly eligible CUDA snapshot tensors; exact complete observation semantics preserved",
        "allowed_outputs": OUTPUTS, "test_python": str(args.test_python),
        "test_gpu_uuid": args.test_gpu_uuid, "worker_python": "/root/autodl-tmp/dev/venvs/v7-vllm/bin/python",
        "fixed_checks": ["original existing six files once", "revision same six plus new CPU tests once", "only after both pass: one native off/on pair through two fresh sequential leased workers"],
        "prohibited_generation_execution": "No pytest/CLI/worker/model/GPU/PG/profiler/dynamic import or copies/overlays/path repairs",
        "rollback": "Owned snapshot option absent or0 keeps old detach/cpu/clone; source and production unchanged; generated revision isolated",
        "next": "Actual code/test review then bounded NEW ordinary real-project use if supported; no closed task or report/integration role",
    }, indent=2)
    write_json(args.output / "development-protocol.json", {
        "core": framework_source(), "source": str(args.source), "production": str(args.production),
        "critical_before": before, "isolated_before": frozen, "prompt_sha256": digest(args.prompt),
        "evidence_sha256": digest(args.evidence), "allowed_outputs": OUTPUTS, "tests": TESTS,
        "scope": "One generation; original/revised CPU suite once each600s; native pair once600s only if both pass; no runtime repair/model/application",
    })
    result = {"status": "started", "checks": []}
    try:
        with Runtime(cfg, log_dir=args.output) as runtime:
            output, receipt = ProjectAgents(runtime, store).generate(
                "framework-snapshot-single-copy-developer", inputs,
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

        def run_check(label, tree, names, *, native=False):
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": str(tree / "src") + os.pathsep + str(tree),
                   "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1",
                   "TMPDIR": str(args.output / label / "tmp"),
                   "KERNEL_OPT_REFERENCE_CACHE": str(args.output / label / "references")}
            for key in ("KERNEL_OPT_ARTIFACT_CACHE", "KERNEL_OPT_TRACE_COMPRESSION",
                        "KERNEL_OPT_TRACE_SPOOL_DIR", "KERNEL_OPT_TRACE_BOUNDARY_EVIDENCE",
                        "KERNEL_OPT_RESOURCE_CLEANUP_EVIDENCE", "KERNEL_OPT_EVIDENCE_STREAM_EXPORT",
                        "KERNEL_OPT_RANK_RESULT_VALIDATION", "KERNEL_OPT_DEVICE_LEASE_TIMEOUT_S",
                        "KERNEL_OPT_RECOVERY_EVENT_SCAN", "KERNEL_OPT_WORKER_CPU_AFFINITY", "KERNEL_OPT_REFERENCE_DECODE_CACHE_BYTES",
                        "KERNEL_OPT_SNAPSHOT_SINGLE_HOST_COPY", "KERNEL_OPT_SNAPSHOT_TEST_UUID",
                        "KERNEL_OPT_SNAPSHOT_TEST_WORKER_PYTHON"):
                env.pop(key, None)
            if native:
                env["KERNEL_OPT_SNAPSHOT_TEST_UUID"] = args.test_gpu_uuid
                env["KERNEL_OPT_SNAPSHOT_TEST_WORKER_PYTHON"] = "/root/autodl-tmp/dev/venvs/v7-vllm/bin/python"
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
            revised = run_check("revision-regressions", revision,
                                [*["tests/" + n for n in TESTS], NEW_TEST,
                                 "-k", "not test_real_cuda_snapshot_pair"])
            if not passed(revised):
                result["status"] = "revision_failed_no_repair_no_application"
            else:
                native = run_check("native-copy-validation", revision,
                                   [NEW_TEST + "::test_real_cuda_snapshot_pair"], native=True)
                result["status"] = "isolated_revision_validated_not_applied" if passed(native) else "revision_failed_no_repair_no_application"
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
