"""One real framework-development generation and fixed isolated CPU checks."""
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
from kernel_optimizer.runtime.provenance import framework_source
from kernel_optimizer.store.run_store import RunStore
from kernel_optimizer.wiring import Runtime
from scripts.experiments.v7_develop_binding_dispatch import checkout, digest, execute
from scripts.experiments.v7_develop_failed_quality_ownership import junit_counts

PROJECT = "src/kernel_optimizer/project/"
CHANGES = (
    "src/kernel_optimizer/config.py", PROJECT + "search.py",
    PROJECT + "joint_optimizer.py", PROJECT + "optimizer_check.py",
    PROJECT + "agents.py", PROJECT + "prompt_versions.py",
    PROJECT + "evidence_view.py", PROJECT + "recovery.py",
    PROJECT + "prompts/optimizer/v7_joint.md",
)
NEW_TEST = "tests/test_v7_joint_optimizer.py"
TESTS = (
    "test_v7_candidate_check.py", "test_v7_candidate_check_evidence.py",
    "test_v7_prompt_versions.py", "test_v7_evidence_view.py",
    "test_v6_recovery.py", "test_v6_generation_snapshot.py",
    "test_v6_project_measurement.py",
)
READS = (
    PROJECT + "candidate_check.py", PROJECT + "generated.py",
    PROJECT + "experiment_policy.py", PROJECT + "measurement.py",
    PROJECT + "transactions.py", PROJECT + "feedback.py",
    PROJECT + "runtime_config.py", PROJECT + "binding_contract.md",
    PROJECT + "prompts/candidate/v7_bound_check.md",
    PROJECT + "prompts/selection/v7_cost_evidence.md",
    "src/kernel_optimizer/models/project.py",
    "src/kernel_optimizer/runtime/execution.py",
)
OUTPUTS = (*CHANGES, NEW_TEST, "change.json")


def validate(directory):
    for name in (*CHANGES, NEW_TEST):
        data = (directory / name).read_bytes()
        if not data:
            raise ValueError("Empty requested output: " + name)
        if name.endswith(".py"):
            compile(data, name, "exec")
    change = json.loads((directory / "change.json").read_bytes())
    if not all(isinstance(change.get(k), str) and change[k].strip() for k in
               ("summary", "reasoning", "compatibility", "tests", "limitations", "rollback")):
        raise ValueError("change.json requires six nonempty descriptive strings")


def main():
    parser = argparse.ArgumentParser(__doc__)
    for name in ("source", "config", "prompt", "output", "test-python"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--override", action="append", default=[])
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Fresh declared output required")
    before = {str(p): digest(p) for p in (args.source / "src").rglob("*")
              if p.is_file() and p.suffix in {".py", ".md"}}
    before.update({str(args.source / "tests" / n): digest(args.source / "tests" / n) for n in TESTS})
    config = project_agent_config(load_config(args.config, args.override))
    if config.usage.mode == "disabled":
        config.usage.mode = "observe_only"
    store = RunStore.create(args.output.parent, args.output.name, {"kind": "joint-optimizer-development"})
    original, revision = args.output / "original", args.output / "revision"
    checkout(args.source, original)
    checkout(args.source, revision)
    frozen = {str(p.relative_to(original)): digest(p) for p in original.rglob("*") if p.is_file()}
    inputs = {"current/" + n: (args.source / n).read_bytes()
              for n in dict.fromkeys((*CHANGES, *READS)) if (args.source / n).is_file()}
    inputs.update({"current/tests/" + n: (args.source / "tests" / n).read_bytes() for n in TESTS})
    inputs["task.json"] = json.dumps({
        "scope": "Opt-in joint optimizer with dynamic-scope leased checks; executable generic framework improvement",
        "allowed_outputs": OUTPUTS, "test_python": str(args.test_python),
        "fixed_checks": ["original existing tests once", "revision existing+new tests once"],
        "rollback": "Default staged plus frozen original source and isolated revision; no automatic production apply",
        "next": "Review actual code/tests/tool behavior then execute real joint GLM optimization on a fresh communication task; no additional report-only role",
    }, indent=2)
    write_json(args.output / "development-protocol.json", {
        "core": framework_source(), "production_before": before, "isolated_before": frozen,
        "prompt_sha256": digest(args.prompt), "allowed_outputs": OUTPUTS, "tests": TESTS,
        "scope": "One generation, two fixed CPU suites; no outer runtime repair, GPU or production application",
    })
    result = {"status": "started", "checks": []}
    try:
        with Runtime(config, log_dir=args.output) as runtime:
            output, receipt = ProjectAgents(runtime, store).generate(
                "framework-joint-optimizer-developer", inputs,
                args.prompt.read_text(encoding="utf-8"), OUTPUTS, validator=validate)
        result.update(agent=receipt, artifacts={n: digest(output / n) for n in OUTPUTS})
        for n, raw in inputs.items():
            raw = raw.encode() if isinstance(raw, str) else raw
            if (output / "inputs" / n).read_bytes() != raw:
                raise ValueError("Frozen delivered input changed: " + n)
        if any(digest(n) != h for n, h in before.items()):
            raise ValueError("Production changed during generation")
        for tree in (original, revision):
            if any(digest(tree / n) != h for n, h in frozen.items()):
                raise ValueError("Pre-generation isolated checkout changed")
        for n in (*CHANGES, NEW_TEST):
            dest = revision / n
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(output / n, dest)

        def run_check(label, tree, names):
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": str(tree / "src") + os.pathsep + str(tree),
                   "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1"}
            xml = args.output / (label + ".xml")
            row = execute([str(args.test_python), "-B", "-m", "pytest", "-q", *names, "--junitxml", str(xml)],
                          tree, env, args.output / (label + ".log"), 600)
            row.update(label=label, junit=junit_counts(xml))
            result["checks"].append(row)
            write_json(args.output / "development-result.json", result)
            return row

        base = run_check("original-regressions", original, ["tests/" + n for n in TESTS])
        if base["returncode"] != 0:
            result["status"] = "baseline_failed_no_repair_no_application"
        else:
            new = run_check("revision-regressions", revision, [*["tests/" + n for n in TESTS], NEW_TEST])
            counts = new["junit"] or {}
            result["status"] = "isolated_revision_validated_not_applied" if (
                new["returncode"] == 0 and counts.get("tests", 0) > 0 and counts.get("skipped") == 0
            ) else "revision_failed_no_repair_no_application"
        write_json(args.output / "development-result.json", result)
        print(json.dumps({"status": result["status"], "session": receipt["session"], "model": receipt["model"]}), flush=True)
        return 0 if result["status"] == "isolated_revision_validated_not_applied" else 2
    except Exception as exc:
        result.update(status="generation_or_validation_exception_no_retry", error_type=type(exc).__name__)
        write_json(args.output / "development-result.json", result)
        raise
    finally:
        unchanged = {n: digest(n) == h for n, h in before.items()}
        write_json(args.output / "preservation.json", {"files": unchanged, "all_unchanged": all(unchanged.values())})
        if not all(unchanged.values()):
            raise ValueError("Production changed during development")


if __name__ == "__main__":
    raise SystemExit(main())
