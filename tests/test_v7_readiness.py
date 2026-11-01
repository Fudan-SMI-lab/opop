"""Semantic decisions cannot edit frozen policy or regenerate blocked code."""
from contextlib import nullcontext
import json

import pytest
from pydantic import ValidationError

from kernel_optimizer.config import AppConfig
from kernel_optimizer.project import workflow
from kernel_optimizer.project.readiness import ReadinessDecision, resolve_readiness
from kernel_optimizer.project.request import ProjectRequest
from kernel_optimizer.project.transactions import RevisionStore
from kernel_optimizer.store.run_store import RunStore


@pytest.fixture
def blocked(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    (source / "run.py").write_text("def run(): return 1\n")
    request = ProjectRequest(source_root=source, entry="run.py", files=["run.py"], goal="Time complete call",
        objective={"name": "ms", "unit": "ms", "direction": "minimize"}, workload={"count": 2},
        quality={"atol": 0, "rtol": 0}, devices=["cpu"], lease_dir=tmp_path / "leases")
    understanding = dict(goal=request.goal, entrypoint=request.entry, completion="Return output",
        state_protocol="Keep state across calls", invariants=["Retain full output"], objective=request.objective,
        workload=request.workload, quality=request.quality, missing_information=["Source has no success guarantee"], assumptions=[])
    output = tmp_path / "run"
    store = RunStore.create(tmp_path, "run", {})
    (output / "request.json").write_text(json.dumps(request.portable()))
    (output / "needs-input.json").write_text(json.dumps(understanding))
    sandbox = output / "sandboxes" / "retained"
    (sandbox / "inputs").mkdir(parents=True)
    (sandbox / "inputs/request.json").write_text(json.dumps(request.portable()))
    (sandbox / "adapter.py").write_text("# exact retained adapter\n")
    (sandbox / "understanding.json").write_text(json.dumps(understanding))
    store.append("PROJECT_AGENT_FINISHED", {"role": "project-evaluator", "sandbox": str(sandbox)})
    state = {"disposition": "unresolved", "calls": [], "controls": [], "control_valid": True}

    class Agents:
        def __init__(self, *args): pass
        def generate(self, role, inputs, prompt, outputs, *, validator):
            assert role == "project-readiness", "must not regenerate evaluator"
            state["calls"].append(role)
            dest = output / "sandboxes" / f'readiness-{len(state["calls"])}'
            for name, value in inputs.items():
                target = dest / "inputs" / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(value.encode() if isinstance(value, str) else value)
            value = {"findings": [{"issue": 0, "disposition": state["disposition"],
                "evidence": ["request.json quality"], "rationale": "Existing task rule inspected"}],
                "limitations": ["No numerical outcome claimed"]}
            (dest / "readiness.json").write_text(json.dumps(value))
            if state.get("tamper"):
                (dest / "inputs/request.json").write_text('{}')
            validator(dest)
            return dest, {"role": role}

    class Executor:
        def run(self, execution):
            state["controls"].append(execution)
            assert execution.parameters["request"] == request.portable()
            assert execution.parameters["action"] == "controls"
            from pathlib import Path
            assert Path(execution.parameters["adapter"]).read_bytes() == b"# exact retained adapter\n"
            return {"status": "passed", "ranks": [{"result": {"valid": state["control_valid"]}}]}

    monkeypatch.setattr(workflow, "Runtime", lambda *a, **k: nullcontext(None))
    monkeypatch.setattr(workflow, "ProjectAgents", Agents)
    monkeypatch.setattr(workflow, "LocalExecutor", Executor)
    return workflow.ProjectWorkflow(AppConfig(), request, output), state, sandbox


def test_unresolved_cached_without_controls_or_repeat_agent(blocked):
    flow, state, sandbox = blocked
    original = (sandbox / "understanding.json").read_bytes()
    assert flow.prepare(resume=True)["status"] == "needs_input"
    assert flow.prepare(resume=True)["status"] == "needs_input"
    assert state["calls"] == ["project-readiness"] and not state["controls"]
    assert not RevisionStore(RunStore.open(flow.output)).pointer.exists()
    assert (sandbox / "understanding.json").read_bytes() == original
    assert (flow.output / "needs-input.json").exists()


@pytest.mark.parametrize("valid", [True, False])
def test_defined_issue_still_requires_original_controls(blocked, valid):
    flow, state, sandbox = blocked
    state.update(disposition="defined", control_valid=valid)
    result = flow.prepare(resume=True)
    assert result["status"] == ("prepared" if valid else "invalid_evaluator")
    assert len(state["controls"]) == 1 and state["calls"] == ["project-readiness"]
    assert RevisionStore(RunStore.open(flow.output)).pointer.exists() == valid
    assert result["readiness"]["decision"]["limitations"]
    assert json.loads((sandbox / "understanding.json").read_text())["missing_information"]


def test_readiness_cannot_edit_frozen_inputs(blocked):
    flow, state, _ = blocked
    state.update(disposition="defined", tamper=True)
    with pytest.raises(ValueError, match="modified frozen input"):
        flow.prepare(resume=True)
    assert not state["controls"]


def test_controls_recheck_reuses_original_readiness_decision(blocked):
    flow, state, _ = blocked
    state.update(disposition="defined", control_valid=False)
    rejected = flow.prepare(resume=True)
    assert rejected["status"] == "invalid_evaluator"
    decision = (flow.output / "readiness.json").read_bytes()
    state["control_valid"] = True
    accepted = flow.prepare(resume=True, recheck=True)
    assert accepted["status"] == "prepared"
    assert state["calls"] == ["project-readiness"] and len(state["controls"]) == 2
    assert (flow.output / "readiness.json").read_bytes() == decision


def test_readiness_cannot_supply_quality_or_omit_an_issue(blocked):
    payload = {"findings": [{"issue": 0, "disposition": "defined", "evidence": ["request"], "rationale": "Existing"}]}
    with pytest.raises(ValidationError):
        ReadinessDecision.model_validate({**payload, "quality": {"atol": 1}})
    with pytest.raises(ValidationError):
        ReadinessDecision.model_validate({"findings": []})
    flow, state, _ = blocked
    flow.prepare(resume=True)
    path = flow.output / "readiness.json"
    record = json.loads(path.read_text())
    record["decision"]["findings"][0]["issue"] = 1
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="every original"):
        flow.prepare(resume=True)
    assert not state["controls"]
