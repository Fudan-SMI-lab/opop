"""One ordinary source-fidelity assessment; immutable prepared run, no GPU execution."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from kernel_optimizer.config import load_config
from kernel_optimizer.project.agents import ProjectAgents
from kernel_optimizer.project.runtime_config import project_agent_config
from kernel_optimizer.runtime.execution import write_json
from kernel_optimizer.store.run_store import RunStore
from kernel_optimizer.wiring import Runtime

DIMENSIONS = {"entry_configuration", "measured_boundary", "inputs_and_state",
              "observations_and_quality", "declared_constraints"}


class Finding(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dimension: Literal["entry_configuration", "measured_boundary", "inputs_and_state",
                       "observations_and_quality", "declared_constraints"]
    status: Literal["equivalent", "mismatch", "unresolved"]
    evidence: list[str] = Field(min_length=1)
    rationale: str = Field(min_length=1)


class Fidelity(BaseModel):
    model_config = ConfigDict(extra="forbid")
    verdict: Literal["equivalent", "mismatch", "unresolved"]
    findings: list[Finding]
    limitations: list[str] = Field(min_length=1)


def validate(path: Path) -> Fidelity:
    value = Fidelity.model_validate_json(path.read_bytes())
    dimensions = [item.dimension for item in value.findings]
    if len(dimensions) != len(DIMENSIONS) or set(dimensions) != DIMENSIONS:
        raise ValueError("Assess every source-fidelity dimension exactly once")
    statuses = {item.status for item in value.findings}
    expected = "mismatch" if "mismatch" in statuses else "unresolved" if "unresolved" in statuses else "equivalent"
    if value.verdict != expected:
        raise ValueError("Overall verdict must retain mismatches and unresolved findings")
    return value


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(__doc__)
    for name in ("config", "source", "intent", "prompt", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--override", action="append", default=[])
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Use a fresh fidelity assessment output; never retry in place")
    config = project_agent_config(load_config(args.config, args.override))
    if config.usage.mode == "disabled":
        config.usage.mode = "observe_only"
    prepared = json.loads((args.source / "prepared.json").read_bytes())
    if prepared["status"] != "prepared":
        raise ValueError("This assessment requires an existing prepared baseline")
    sandbox = Path(prepared["agent"]["sandbox"])
    request = json.loads((args.source / "request.json").read_bytes())
    frozen = [args.source / name for name in ("request.json", "prepared.json", "evaluator-output.json", "project/current.json")]
    frozen += [sandbox / "adapter.py", sandbox / "understanding.json", args.intent, args.prompt]
    frozen += [Path(request["source_root"]) / name for name in request["files"]]
    before = {str(path): digest(path) for path in frozen}
    assert digest(sandbox / "adapter.py") == prepared["adapter_sha256"]
    inputs = {"request.json": (args.source / "request.json").read_bytes(),
              "original-intent.json": args.intent.read_bytes(),
              "adapter.py": (sandbox / "adapter.py").read_bytes(),
              "understanding.json": (sandbox / "understanding.json").read_bytes(),
              "fidelity.schema.json": json.dumps(Fidelity.model_json_schema(), indent=2)}
    inputs.update({"source/" + name: (Path(request["source_root"]) / name).read_bytes()
                   for name in request["files"]})
    store = RunStore.create(args.output.parent, args.output.name, {"kind": "source-fidelity-assessment"})
    write_json(args.output / "fidelity-protocol.json", {"source": str(args.source),
        "prompt_sha256": digest(args.prompt), "critical_before": before,
        "scope": "One ordinary report-only Agent. No reviewer findings/fix hints, GPU, adapter rewrite, evaluation or acceptance-policy change. Source and prepared status remain immutable."})
    try:
        with Runtime(config, log_dir=args.output) as runtime:
            agents = ProjectAgents(runtime, store)
            output, receipt = agents.generate("project-fidelity", inputs, args.prompt.read_text(encoding="utf-8"),
                ("fidelity.json",), validator=lambda directory: validate(directory / "fidelity.json"))
        decision = validate(output / "fidelity.json")
        for name, content in inputs.items():
            raw = content.encode() if isinstance(content, str) else content
            if (output / "inputs" / name).read_bytes() != raw:
                raise ValueError("Fidelity Agent modified frozen input: " + name)
        write_json(args.output / "fidelity-result.json", {"decision": decision.model_dump(), "agent": receipt})
        print(json.dumps({"status": "assessment_recorded", "verdict": decision.verdict}), flush=True)
    finally:
        unchanged = {path: digest(Path(path)) == old for path, old in before.items()}
        write_json(args.output / "preservation.json", {"files": unchanged, "all_unchanged": all(unchanged.values())})
        if not all(unchanged.values()):
            raise ValueError("Source fidelity assessment changed protected inputs")


if __name__ == "__main__":
    main()
