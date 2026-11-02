"""One ordinary evaluator revision and original controls from retained source feedback.

Uses the existing ProjectWorkflow feedback interface and a fresh run. This does
not edit an adapter, replace a prepared status, trust a positive report, or loop.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from kernel_optimizer.config import load_config
from kernel_optimizer.project.generation_snapshot import load
from kernel_optimizer.project.request import ProjectRequest
from kernel_optimizer.project.workflow import ProjectWorkflow
from kernel_optimizer.runtime.execution import write_json
from scripts.experiments.v7_review_prepared_fidelity import validate


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def plan(source, assessment, intent):
    prepared = json.loads((source / "prepared.json").read_bytes())
    if prepared["status"] != "prepared":
        raise ValueError("Use the normal failed-controls path for an invalid evaluator")
    request_bytes = (source / "request.json").read_bytes()
    request = ProjectRequest.model_validate_json(request_bytes)
    prior = Path(prepared["agent"]["sandbox"]) / "adapter.py"
    if digest(prior) != prepared["adapter_sha256"]:
        raise ValueError("Prior evaluator differs from retained preparation")
    result = json.loads((assessment / "fidelity-result.json").read_bytes())
    report_dir = Path(result["agent"]["sandbox"])
    report = report_dir / "fidelity.json"
    decision = validate(report)
    if decision.verdict != "mismatch" or decision.model_dump() != result["decision"]:
        raise ValueError("Requires a retained negative source-fidelity report")
    snapshots = result["agent"]["generation_snapshots"]
    if not snapshots:
        raise ValueError("Report has no generation provenance")
    saved, _, inputs = load(Path(snapshots[0]))
    if saved["role"] != "project-fidelity" or saved["session"] != result["agent"]["session"]:
        raise ValueError("Report session provenance differs")
    originals = {"request.json": request_bytes, "adapter.py": prior.read_bytes(),
                 "original-intent.json": intent.read_bytes()}
    originals.update({"source/" + name: (request.source_root / name).read_bytes() for name in request.files})
    for name, content in originals.items():
        if inputs.get("inputs/" + name) != content or (report_dir / "inputs" / name).read_bytes() != content:
            raise ValueError("Report was not produced from these exact frozen inputs: " + name)
    if not json.loads((assessment / "preservation.json").read_bytes())["all_unchanged"]:
        raise ValueError("Report preservation check failed")
    # Supply the ordinary Agent's full unedited report, including its limitations
    # and mistakes. No reviewer-authored corrective values or replacement code.
    feedback = (
        "Revise the prior evaluator once using the retained source-fidelity assessment below. "
        "The assessment is fallible evidence, not authority to change the original user intent, "
        "source task, frozen workload or quality. Verify its claims against the original entry "
        "and installed worker environment. Preserve valid work and report unresolved semantics. "
        "The framework will run original controls only after the normal output contract is defined.\n\n"
        "ORIGINAL USER INTENT (unchanged bytes):\n" + intent.read_bytes().decode("utf-8") +
        "\n\nPRIOR GENERATED ADAPTER (unchanged bytes):\n" + prior.read_bytes().decode("utf-8") +
        "\n\nORDINARY SOURCE-FIDELITY REPORT (unchanged bytes):\n" + report.read_bytes().decode("utf-8"))
    frozen = [source / name for name in ("request.json", "prepared.json", "evaluator-output.json", "project/current.json")]
    frozen += [prior, prior.with_name("understanding.json"), intent, report,
               assessment / "fidelity-result.json", assessment / "preservation.json"]
    frozen += [request.source_root / name for name in request.files]
    before = {str(path): digest(path) for path in frozen}
    return request, feedback, before


def main():
    parser = argparse.ArgumentParser(__doc__)
    for name in ("source", "assessment", "intent", "config", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--override", action="append", default=[])
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Feedback preparation requires a fresh run; never overwrite the old baseline")
    request, feedback, before = plan(args.source, args.assessment, args.intent)
    config = load_config(args.config, args.override)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output.parent / "feedback-protocol.json", {
        "at": datetime.now(timezone.utc).isoformat(), "source": str(args.source),
        "assessment": str(args.assessment), "output": str(args.output),
        "feedback_sha256": hashlib.sha256(feedback.encode()).hexdigest(),
        "feedback_bytes": len(feedback.encode()), "critical_before": before,
        "scope": "One existing ProjectWorkflow.prepare(feedback=...) on a fresh run; same request/prompt/model/tools/quality. One original controls if defined. No hand adapter or implicit second generation after controls failure.",
    })
    try:
        result = ProjectWorkflow(config, request, args.output).prepare(feedback=feedback)
        write_json(args.output.parent / "feedback-result.json", result)
        print(json.dumps({"status": result["status"], "run": str(args.output)}))
        return 0 if result["status"] == "prepared" else 2
    finally:
        unchanged = {path: digest(Path(path)) == sha for path, sha in before.items()}
        write_json(args.output.parent / "feedback-preservation.json", {
            "files": unchanged, "all_unchanged": all(unchanged.values())})
        if not all(unchanged.values()):
            raise ValueError("Feedback preparation modified retained source evidence")


if __name__ == "__main__":
    raise SystemExit(main())
