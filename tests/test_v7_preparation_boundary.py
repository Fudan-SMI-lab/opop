"""Failed original controls are a durable result, not an implicit new trial."""
from contextlib import nullcontext
import argparse
import json

import pytest

from kernel_optimizer.config import AppConfig
from kernel_optimizer.project import workflow
from kernel_optimizer.project.request import ProjectRequest
from kernel_optimizer.project.transactions import RevisionStore
from kernel_optimizer.store.run_store import RunStore


@pytest.fixture
def preparation(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    (source / "entry.py").write_text("def run(): return 1\n")
    request = ProjectRequest(source_root=source, entry="entry.py", files=["entry.py"],
        goal="Reduce full invocation latency", objective={"name": "latency", "unit": "ms", "direction": "minimize"},
        workload={"items": 3}, quality={"atol": 0, "rtol": 0}, devices=["cpu"], lease_dir=tmp_path / "leases")
    calls = []
    outcome = {"valid": False}

    class Agents:
        def __init__(self, runtime, store):
            self.store = store

        def generate(self, role, inputs, prompt, outputs, feedback, *, validator):
            # A regression to implicit regeneration fails immediately, not in a loop.
            assert len([c for c in calls if c[0] == "generate"]) < outcome.get("allowed_generations", 1)
            calls.append(("generate", dict(inputs), feedback))
            sandbox = tmp_path / f"generated-{len(calls)}"
            sandbox.mkdir()
            (sandbox / "inputs").mkdir()
            (sandbox / "inputs/request.json").write_text(json.dumps(request.portable()))
            (sandbox / "adapter.py").write_text("# generated evaluator\n")
            understanding = dict(goal=request.goal, entrypoint=request.entry,
                completion="Return complete output", state_protocol="Reset inputs outside the invocation",
                invariants=["Retain all input owners"], objective=request.objective,
                workload=request.workload, quality=request.quality, missing_information=outcome.get("missing", []), assumptions=[])
            (sandbox / "understanding.json").write_text(json.dumps(understanding))
            validator(sandbox)
            self.store.append("PROJECT_AGENT_FINISHED", {"role": role, "sandbox": str(sandbox)})
            return sandbox, {"role": role}

    class Executor:
        def run(self, execution):
            calls.append(("controls", execution.parameters))
            assert execution.parameters["request"] == request.portable()
            return {"status": "passed", "ranks": [{"result": {"valid": outcome["valid"]}}]}

    monkeypatch.setattr(workflow, "Runtime", lambda *a, **k: nullcontext(None))
    monkeypatch.setattr(workflow, "ProjectAgents", Agents)
    monkeypatch.setattr(workflow, "LocalExecutor", Executor)
    return workflow.ProjectWorkflow(AppConfig(), request, tmp_path / "run"), calls, outcome


def test_controls_rejection_is_durable_and_never_published(preparation):
    flow, calls, _ = preparation
    result = flow.prepare()
    assert result["status"] == "invalid_evaluator"
    assert [c[0] for c in calls] == ["generate", "controls"]
    store = RunStore.open(flow.output)
    assert not RevisionStore(store).pointer.exists()
    assert json.loads((flow.output / "prepared.json").read_text()) == result
    assert json.loads((flow.output / "preparation").glob("*/prepared.json").__next__().read_text()) == result
    assert any(e.type == "PROJECT_EVALUATOR_REJECTED" for e in store.iter_events())


def test_explicit_resume_consumes_saved_failure_without_overwriting_attempt(preparation):
    flow, calls, outcome = preparation
    rejected = flow.prepare()
    saved = (flow.output / "prepared.json").read_bytes()
    outcome.update(valid=True, allowed_generations=2)
    accepted = flow.prepare(resume=True)
    assert [c[0] for c in calls] == ["generate", "controls", "generate", "controls"]
    assert json.loads(calls[2][2]) == rejected
    assert calls[2][1]["prior_adapter.py"] == b"# generated evaluator\n"
    from pathlib import Path
    assert (Path(rejected["attempt"]) / "prepared.json").read_bytes() == saved
    assert accepted["status"] == "prepared"
    assert RevisionStore(RunStore.open(flow.output)).current().id == accepted["revision"]
    count = len(calls)
    assert flow.prepare(resume=True) == accepted
    assert len(calls) == count


def test_explicit_recheck_reuses_failed_output_without_an_agent(preparation):
    from pathlib import Path
    flow, calls, outcome = preparation
    rejected = flow.prepare()
    original = (Path(rejected["attempt"]) / "prepared.json").read_bytes()
    outcome["valid"] = True
    accepted = flow.prepare(resume=True, recheck=True)
    assert [c[0] for c in calls] == ["generate", "controls", "controls"]
    assert accepted["status"] == "prepared"
    assert accepted["adapter_sha256"] == rejected["adapter_sha256"]
    assert accepted["attempt"] != rejected["attempt"]
    assert (Path(rejected["attempt"]) / "prepared.json").read_bytes() == original
    with pytest.raises(ValueError, match="failed preparation"):
        flow.prepare(resume=True, recheck=True)


def test_recheck_rejects_changed_generated_bytes(preparation):
    flow, calls, _ = preparation
    flow.prepare()
    sandbox = next(flow.output.parent.glob('generated-*'))
    (sandbox / 'adapter.py').write_text('# modified implementation\n')
    with pytest.raises(ValueError, match="outputs changed"):
        flow.prepare(resume=True, recheck=True)
    assert [c[0] for c in calls] == ["generate", "controls"]


@pytest.mark.parametrize("prepare_only", [False, True])
def test_cli_rejection_returns_nonzero_before_discovery(preparation, monkeypatch, prepare_only):
    from kernel_optimizer import project_cli
    from kernel_optimizer.project import search
    flow, calls, _ = preparation
    request_path = flow.output.parent / "request.json"
    request_path.write_text(json.dumps(flow.request.portable()))
    monkeypatch.setattr(project_cli, "load_config", lambda *a: AppConfig())
    monkeypatch.setattr(project_cli, "ProjectWorkflow", lambda *a: flow)
    monkeypatch.setattr(search, "ProjectSearch", lambda *a: pytest.fail("rejected evaluator entered search"))
    parser = argparse.ArgumentParser()
    parser.add_argument("--config")
    parser.add_argument("--override", action="append", default=[])
    project_cli.add_project_parser(parser)
    argv = ["--request", str(request_path), "--output", str(flow.output)]
    if prepare_only:
        argv.append("--prepare-only")
    assert project_cli.cmd_optimize_project(parser.parse_args(argv)) == 2
    assert [c[0] for c in calls] == ["generate", "controls"]
