"""Resolve semantic blockers against frozen evidence without rewriting the task."""
from __future__ import annotations

import hashlib
import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from kernel_optimizer.models.contract_common import Name
from kernel_optimizer.project.prompt_versions import load_prompt
from kernel_optimizer.runtime.execution import write_json


class Finding(BaseModel):
    model_config = ConfigDict(extra="forbid")
    issue: int = Field(ge=0)
    disposition: Literal["defined", "unresolved"]
    evidence: list[Name] = Field(min_length=1)
    rationale: Name


class ReadinessDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    findings: list[Finding] = Field(min_length=1)
    limitations: list[Name] = Field(default_factory=list)


def resolve_readiness(config, agents, store, request, understanding, adapter, sources):
    """One retained decision per exact evaluator; unresolved stays unresolved."""
    prompt = load_prompt(config, "project-readiness")
    inputs = {"request.json": json.dumps(request.portable(), indent=2),
              "understanding.json": json.dumps(understanding, indent=2), "adapter.py": adapter,
              "readiness.schema.json": json.dumps(ReadinessDecision.model_json_schema(), indent=2)}
    inputs.update({"source/" + name: value for name, value in sources.items()})
    fingerprints = {name: hashlib.sha256(value.encode() if isinstance(value, str) else value).hexdigest()
                    for name, value in inputs.items()}
    fingerprints["prompt"] = hashlib.sha256(prompt.encode()).hexdigest()
    path = store.run_dir / "readiness.json"

    def validate(value):
        decision = ReadinessDecision.model_validate(value)
        actual = [item.issue for item in decision.findings]
        if sorted(actual) != list(range(len(understanding["missing_information"]))):
            raise ValueError("classify every original missing-information item exactly once")
        return decision

    if path.exists():
        record = json.loads(path.read_text())
        if record["fingerprints"] != fingerprints:
            raise ValueError("readiness evidence changed; retain the original decision instead of retrying it")
        decision = validate(record["decision"])
    else:
        sandbox, receipt = agents.generate("project-readiness", inputs, prompt, ("readiness.json",),
            validator=lambda directory: validate(json.loads((directory / "readiness.json").read_text())))
        decision = validate(json.loads((sandbox / "readiness.json").read_text()))
        # The role may classify issues, never replace any frozen input.
        for name, expected in fingerprints.items():
            if name != "prompt" and hashlib.sha256((sandbox / "inputs" / name).read_bytes()).hexdigest() != expected:
                raise ValueError(f"readiness role modified frozen input {name}")
        record = {"fingerprints": fingerprints, "decision": decision.model_dump(), "agent": receipt}
        write_json(path, record)
        store.append("PROJECT_READINESS_RECORDED", record)
    return all(item.disposition == "defined" for item in decision.findings), record
