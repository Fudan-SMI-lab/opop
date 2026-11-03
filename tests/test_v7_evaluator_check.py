"""Evaluator authoring checks: same-session evidence without publication.

Orchestration doubles cover only the LocalExecutor launch boundary and are
named as such; the check's validation, staging, records and events run for
real against a real RunStore. One test executes the advertised public CLI
through an actual fresh LocalExecutor CPU worker with a tiny
independently understandable fixture (no GPU, no model); they are not CUDA,
process-group or performance evidence. A separate CLI help probe checks
checkout binding without launching a worker.
"""
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from kernel_optimizer.config import AppConfig
from kernel_optimizer.project import evaluator_check
from kernel_optimizer.project import workflow
from kernel_optimizer.project.request import ProjectRequest
from kernel_optimizer.project.transactions import RevisionStore
from kernel_optimizer.store.run_store import RunStore


# -- configuration and delivered contract ----------------------------------


def test_evaluator_check_flag_is_opt_in_and_strictly_loaded():
    assert AppConfig().project_defaults.evaluator_check is False
    enabled = AppConfig.model_validate({"project_defaults": {"evaluator_check": True}})
    assert enabled.project_defaults.evaluator_check is True
    with pytest.raises(ValidationError):
        AppConfig.model_validate({"project_defaults": {"evaluator_chek": True}})


def test_delivered_contract_file_exists_and_demands_observation_reconciliation():
    path = Path(evaluator_check.__file__).with_name("evaluator_check_contract.md")
    text = path.read_text(encoding="utf-8")
    assert evaluator_check.contract_text() == text
    for phrase in ("per-step", "final state", "does not prove", "missing_information"):
        assert phrase in text


# -- check orchestration under a controlled executor ------------------------


def _understanding_for(request, *, missing=None, objective=None):
    return {"goal": request.goal, "entrypoint": request.entry,
            "completion": "Return the complete output",
            "state_protocol": "Reset inputs outside the invocation",
            "invariants": ["Retain all input owners"],
            "objective": objective or request.objective,
            "workload": request.workload, "quality": request.quality,
            "missing_information": list(missing or []), "assumptions": []}


def _write_saved_outputs(sandbox, request, *, missing=None, objective=None, adapter=None):
    (sandbox / "understanding.json").write_text(json.dumps(
        _understanding_for(request, missing=missing, objective=objective)))
    (sandbox / "adapter.py").write_text(adapter or "def prepare(c, r):\n    return {}\n")


def _process_failure_receipt():
    return {"schema_version": 1, "status": "failed", "failure": "rank_failed", "wall_s": 1.25,
            "lease_wait_s": 0.0, "device_selectors": ["cpu"], "devices": [],
            "entry_sha256": "0" * 64, "worker_pids_reaped": True,
            "ranks": [{"rank": 0, "pid": 4242, "exit_code": 1, "status": "failed",
                       "error_type": "RuntimeError", "error": "device reset failed before training",
                       "traceback": "Traceback (most recent call last):\nRuntimeError: device reset failed before training",
                       "framework_source": {"sha256": "f" * 64}, "binding": {"pid": 4242, "status": "cpu"}}]}


def _quality_failure_receipt():
    rank = {"rank": 0, "pid": 99, "exit_code": 0, "status": "passed",
            "framework_source": {"sha256": "f" * 64}, "binding": {"pid": 99, "status": "cpu"},
            "result": {"valid": False, "failure": "state_reset_or_reference_instability",
                       "checks": [{"continuous_step": 0, "passed": False, "compared_elements": 4,
                                   "max_abs_error": 3.0, "observation_path": "output",
                                   "error": "output differs"}],
                       "failed_observation_evidence": {"artifact": "failed-observations-rank-0.pt", "saved": True}}}
    return {"schema_version": 1, "status": "passed", "failure": None, "wall_s": 2.0,
            "lease_wait_s": 0.0, "device_selectors": ["cpu"], "devices": [],
            "entry_sha256": "0" * 64, "worker_pids_reaped": True, "ranks": [rank]}


def _passed_receipt():
    rank = {"rank": 0, "pid": 7, "exit_code": 0, "status": "passed",
            "framework_source": {"sha256": "f" * 64}, "binding": {"pid": 7, "status": "verified"},
            "result": {"valid": True,
                       "controls": {"identity_covered": True, "wrong_output_rejected": True,
                                    "missing_coverage_rejected": True},
                       "samples": [{"elapsed_ms": 1.5, "framework.elapsed_ms": 1.5},
                                   {"elapsed_ms": 1.6, "framework.elapsed_ms": 1.6},
                                   {"elapsed_ms": 1.7, "framework.elapsed_ms": 1.7}],
                       "metrics": {"elapsed_ms": 1.6}, "setup": [],
                       "math_policy_initial": {"api": "fp32_precision"},
                       "reference": "reference-rank-0.pt", "models": ["model"]}}
    return {"schema_version": 1, "status": "passed", "failure": None, "wall_s": 3.0,
            "lease_wait_s": 0.0, "device_selectors": ["cpu"], "devices": [],
            "entry_sha256": "0" * 64, "worker_pids_reaped": True, "ranks": [rank]}


@pytest.fixture
def check_harness(tmp_path, monkeypatch):
    """Real check boundaries with an orchestration double at the executor."""
    from kernel_optimizer.runtime import execution
    source_root = tmp_path / "source"
    source_root.mkdir()
    (source_root / "entry.py").write_text("def run(): return 1\n")
    request = ProjectRequest(source_root=source_root, entry="entry.py", files=["entry.py"],
        goal="Reduce full invocation latency",
        objective={"name": "elapsed_ms", "unit": "ms", "direction": "minimize"},
        workload={"items": 3}, quality={"atol": 0, "rtol": 0}, devices=["cpu"],
        lease_dir=tmp_path / "leases", worker_timeout_s=30)
    run = tmp_path / "run"
    store = RunStore.create(tmp_path, "run", {"kind": "project"})
    (run / "request.json").write_text(json.dumps(request.portable()))
    sources = {"entry.py": (source_root / "entry.py").read_bytes()}
    (run / "source-inputs.json").write_text(json.dumps(
        {name: store.put_artifact(content) for name, content in sources.items()}))
    sandbox = tmp_path / "agent-sandbox"
    sandbox.mkdir()
    _write_saved_outputs(sandbox, request)
    advertised = json.loads(evaluator_check.capability(run))
    context = Path(advertised["command"][-3])
    calls = []
    outcome = {"receipt": _process_failure_receipt()}

    class ExecutorDouble:
        """Orchestration double for the leased-worker launch boundary."""

        def run(self, execution_request):
            calls.append(execution_request)
            assert execution_request.parameters["action"] == "controls"
            assert execution_request.parameters["request"] == request.portable()
            return outcome["receipt"]

    monkeypatch.setattr(execution, "LocalExecutor", ExecutorDouble)
    return SimpleNamespace(request=request, run=run, store=store, sandbox=sandbox,
                           context=context, calls=calls, outcome=outcome)


def _events(store):
    return [(event.type, event.payload) for event in store.iter_events()]


def test_process_failure_is_returned_intact_without_publication(check_harness):
    harness = check_harness
    prior = {"prepared.json": b'{"status": "invalid_evaluator"}',
             "evaluator-output.json": b'{"artifacts": {}}'}
    for name, raw in prior.items():
        (harness.run / name).write_bytes(raw)
    result = evaluator_check.check(harness.context, harness.sandbox)
    assert result["status"] == "failed" and result["worker_status"] == "failed"
    assert result["controls_valid"] is False and result["published"] is False and result["accepted"] is False
    assert result["execution"]["failure"] == "rank_failed"
    assert len(harness.calls) == 1  # exactly one endpoint per explicit invocation
    rank = result["ranks"][0]
    assert rank["traceback"].startswith("Traceback")
    assert "device reset failed" in rank["error"] and rank["error_type"] == "RuntimeError"
    assert rank["valid"] is None and rank["samples"] is None and rank["metrics"] is None  # missing stays null
    worker_result = json.loads(Path(result["worker_result"]).read_text())
    assert worker_result["ranks"][0]["traceback"] == rank["traceback"]  # full raw evidence retained
    # prior preparation outputs, frozen context and pointers untouched
    assert (harness.run / "prepared.json").read_bytes() == prior["prepared.json"]
    assert (harness.run / "evaluator-output.json").read_bytes() == prior["evaluator-output.json"]
    assert not (harness.run / "project" / "current.json").exists()
    assert result["frozen_context_unchanged"] and result["current_unchanged"]
    # persisted result and serialized events agree with the returned record
    persisted = json.loads(Path(result["result_path"]).read_text())
    assert persisted == {key: value for key, value in result.items() if key != "result_path"}
    kinds = [kind for kind, _ in _events(harness.store)]
    assert kinds[-2:] == ["PROJECT_EVALUATOR_CHECK_STARTED", "PROJECT_EVALUATOR_CHECK_FINISHED"]
    assert _events(harness.store)[-1][1] == persisted
    assert "error" not in result  # a worker failure is not relabelled as an exception


def test_quality_failure_is_distinct_from_process_failure(check_harness):
    harness = check_harness
    harness.outcome["receipt"] = _quality_failure_receipt()
    result = evaluator_check.check(harness.context, harness.sandbox)
    assert result["worker_status"] == "passed"  # the worker process completed
    assert result["controls_valid"] is False    # the real controls failed
    assert result["status"] == "passed" and "error" not in result
    rank = result["ranks"][0]
    assert rank["failure"] == "state_reset_or_reference_instability"
    assert rank["checks"][0]["observation_path"] == "output"
    assert rank["failed_observation_evidence"]["saved"] is True
    assert len(harness.calls) == 1


def test_passing_check_is_evidence_not_acceptance_or_publication(check_harness):
    harness = check_harness
    harness.outcome["receipt"] = _passed_receipt()
    result = evaluator_check.check(harness.context, harness.sandbox)
    assert result["worker_status"] == "passed" and result["controls_valid"] is True
    assert result["published"] is False and result["accepted"] is False
    assert result["interpretation"]
    assert [s["elapsed_ms"] for s in result["ranks"][0]["samples"]] == [1.5, 1.6, 1.7]  # ordered samples, tails included
    assert result["ranks"][0]["math_policy_initial"] == {"api": "fp32_precision"}
    assert not (harness.run / "project" / "current.json").exists()
    assert not (harness.run / "prepared.json").exists() and not (harness.run / "evaluator-output.json").exists()


def test_each_invocation_owns_a_fresh_directory_with_exact_submitted_bytes(check_harness):
    harness = check_harness
    harness.outcome["receipt"] = _passed_receipt()
    first = evaluator_check.check(harness.context, harness.sandbox)
    (harness.sandbox / "adapter.py").write_text("def prepare(c, r):\n    return {'changed': True}\n")
    second = evaluator_check.check(harness.context, harness.sandbox)
    assert len(harness.calls) == 2  # one endpoint per call, no automatic second run
    first_root = Path(first["result_path"]).parent
    second_root = Path(second["result_path"]).parent
    assert first["id"] != second["id"] and first_root != second_root
    for result, root in ((first, first_root), (second, second_root)):
        assert result["artifacts"]["adapter.py"] == hashlib.sha256((root / "adapter.py").read_bytes()).hexdigest()
        assert json.loads((root / "inputs" / "request.json").read_text()) == harness.request.portable()
        assert json.loads((root / "worker-result.json").read_text())["status"] == "passed"
    assert (first_root / "adapter.py").read_bytes() != (second_root / "adapter.py").read_bytes()
    assert first["controls_path"] != second["controls_path"]
    assert first["sources"] == second["sources"]  # frozen source identities recorded per invocation


def test_frozen_request_change_is_rejected_before_any_launch(check_harness):
    harness = check_harness
    changed = json.loads((harness.run / "request.json").read_text())
    changed["warmup"] = 9
    (harness.run / "request.json").write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="frozen request.json changed"):
        evaluator_check.check(harness.context, harness.sandbox)
    assert not harness.calls and not (harness.run / "evaluator-checks").exists()


def test_frozen_source_manifest_change_is_rejected_before_any_launch(check_harness):
    harness = check_harness
    (harness.run / "source-inputs.json").write_text(json.dumps({"other.py": "sha256:" + "0" * 64}))
    with pytest.raises(ValueError, match="frozen source-inputs.json changed"):
        evaluator_check.check(harness.context, harness.sandbox)
    assert not harness.calls and not (harness.run / "evaluator-checks").exists()


def test_tampered_source_artifact_is_rejected_before_any_launch(check_harness):
    harness = check_harness
    ref = json.loads((harness.run / "source-inputs.json").read_text())["entry.py"]
    (harness.run / "artifacts" / ref.removeprefix("sha256:")).write_bytes(b"def run(): return 2\n")
    with pytest.raises(ValueError, match="frozen source changed"):
        evaluator_check.check(harness.context, harness.sandbox)
    assert not harness.calls and not (harness.run / "evaluator-checks").exists()


@pytest.mark.parametrize("case", ["missing_information", "frozen_objective", "syntax", "schema"])
def test_invalid_author_outputs_are_rejected_before_worker_launch(check_harness, case):
    harness = check_harness
    if case == "missing_information":
        _write_saved_outputs(harness.sandbox, harness.request, missing=["Source success criterion"])
        expected = "missing_information"
    elif case == "frozen_objective":
        _write_saved_outputs(harness.sandbox, harness.request,
                             objective={"name": "other", "unit": "ms", "direction": "minimize"})
        expected = "Agent changed frozen objective"
    elif case == "syntax":
        _write_saved_outputs(harness.sandbox, harness.request, adapter="def prepare(c, r)\n")
        expected = "SyntaxError"
    else:
        (harness.sandbox / "understanding.json").write_text('{"goal": "incomplete"}')
        expected = "ValidationError"
    result = evaluator_check.check(harness.context, harness.sandbox)
    assert result["status"] == "failed" and result["worker_status"] == "not_run"
    assert result["controls_valid"] is False and expected in result["error"]
    assert not harness.calls  # nothing launched
    root = Path(result["result_path"]).parent
    assert (root / "adapter.py").exists() and (root / "understanding.json").exists()  # evidence retained
    kinds = [kind for kind, _ in _events(harness.store)]
    assert kinds[-2:] == ["PROJECT_EVALUATOR_CHECK_STARTED", "PROJECT_EVALUATOR_CHECK_FINISHED"]


# -- workflow delivery: default-off and opt-in ------------------------------


@pytest.fixture
def make_preparation(tmp_path, monkeypatch):
    from kernel_optimizer.runtime import execution

    def build(*, enabled):
        source = tmp_path / "source"
        source.mkdir()
        (source / "entry.py").write_text("def run(): return 1\n")
        config = AppConfig.model_validate(
            {"project_defaults": {"evaluator_check": enabled}}) if enabled else AppConfig()
        request = ProjectRequest(source_root=source, entry="entry.py", files=["entry.py"],
            goal="Reduce full invocation latency",
            objective={"name": "latency", "unit": "ms", "direction": "minimize"},
            workload={"items": 3}, quality={"atol": 0, "rtol": 0}, devices=["cpu"],
            lease_dir=tmp_path / "leases")
        calls = []
        outcome = {"valid": True}

        class Agents:
            def __init__(self, runtime, store):
                self.store = store

            def generate(self, role, inputs, prompt, outputs, feedback, *, validator):
                # A regression to implicit regeneration fails immediately.
                assert len([c for c in calls if c[0] == "generate"]) < 2
                calls.append(("generate", dict(inputs), prompt))
                sandbox = tmp_path / f"generated-{len(calls)}"
                sandbox.mkdir()
                (sandbox / "inputs").mkdir()
                for name, raw in inputs.items():
                    dest = sandbox / "inputs" / name
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(raw.encode() if isinstance(raw, str) else raw)
                (sandbox / "adapter.py").write_text("# generated evaluator\n")
                (sandbox / "understanding.json").write_text(json.dumps(_understanding_for(request)))
                validator(sandbox)
                self.store.append("PROJECT_AGENT_FINISHED", {"role": role, "sandbox": str(sandbox)})
                outcome["sandbox"] = sandbox
                # The advertised authoring check is an explicit same-session
                # tool decision; exercise it once against this run when the
                # controller delivered it.
                if "evaluator-check-command.json" in inputs:
                    command = json.loads(inputs["evaluator-check-command.json"])["command"]
                    outcome["check"] = evaluator_check.check(Path(command[-3]), sandbox)
                return sandbox, {"role": role}

        class Executor:
            def run(self, execution_request):
                calls.append(("controls", dict(execution_request.parameters), execution_request.output))
                assert execution_request.parameters["request"] == request.portable()
                assert execution_request.parameters["action"] == "controls"
                return {"status": "passed", "ranks": [{"rank": 0, "status": "passed", "exit_code": 0,
                                                        "result": {"valid": outcome["valid"]}}]}

        monkeypatch.setattr(workflow, "Runtime", lambda *a, **k: nullcontext(None))
        monkeypatch.setattr(workflow, "ProjectAgents", Agents)
        monkeypatch.setattr(workflow, "LocalExecutor", Executor)
        monkeypatch.setattr(execution, "LocalExecutor", Executor)
        return workflow.ProjectWorkflow(config, request, tmp_path / "run"), calls, outcome

    return build


def test_disabled_preparation_keeps_the_previous_inputs_and_controls(make_preparation):
    flow, calls, _ = make_preparation(enabled=False)
    result = flow.prepare()
    assert result["status"] == "prepared"
    assert [c[0] for c in calls] == ["generate", "controls"]
    assert set(calls[0][1]) == {"request.json", "understanding.schema.json", "source/entry.py"}
    assert not (flow.output / "evaluator-check-contexts").exists()
    assert not (flow.output / "evaluator-checks").exists()
    assert RevisionStore(RunStore.open(flow.output)).current().id == result["revision"]


def test_enabled_preparation_delivers_command_and_contract_as_plain_inputs(make_preparation):
    flow, calls, outcome = make_preparation(enabled=True)
    result = flow.prepare()
    inputs = calls[0][1]
    assert set(inputs) == {"request.json", "understanding.schema.json", "source/entry.py",
                           "evaluator-check-command.json", "evaluator-check-contract.md"}
    advertised = json.loads(inputs["evaluator-check-command.json"])
    assert advertised["command"][-2:] == ["--sandbox", "."]
    context = json.loads(Path(advertised["command"][-3]).read_text())
    assert context["request_sha256"] == hashlib.sha256((flow.output / "request.json").read_bytes()).hexdigest()
    assert context["source_inputs_sha256"] == hashlib.sha256(
        (flow.output / "source-inputs.json").read_bytes()).hexdigest()
    assert inputs["evaluator-check-contract.md"] == evaluator_check.contract_text()
    assert calls[0][2] == workflow.load_prompt(flow.config, "project-evaluator") + evaluator_check.AUTHORING_INSTRUCTION
    # The same-session authoring check ran its ONE endpoint, then ordinary
    # preparation ran its own independent formal controls; both are separate.
    assert [c[0] for c in calls] == ["generate", "controls", "controls"]
    assert calls[1][2] != calls[2][2]
    assert outcome["check"]["controls_valid"] is True and outcome["check"]["published"] is False
    assert "evaluator-checks" in outcome["check"]["controls_path"]
    assert "preparation" in result["controls_path"]
    assert result["status"] == "prepared"
    assert RevisionStore(RunStore.open(flow.output)).current().id == result["revision"]


def test_failed_authoring_check_neither_repairs_nor_replaces_formal_controls(make_preparation):
    flow, calls, outcome = make_preparation(enabled=True)
    outcome["valid"] = False
    result = flow.prepare()
    assert outcome["check"]["controls_valid"] is False  # failure returned intact to the session
    assert result["status"] == "invalid_evaluator"
    assert [c[0] for c in calls] == ["generate", "controls", "controls"]  # no repair regeneration loop
    assert not RevisionStore(RunStore.open(flow.output)).pointer.exists()
    assert json.loads((flow.output / "prepared.json").read_text()) == result


def test_authoring_check_after_publication_refuses_instead_of_mutating(make_preparation):
    flow, calls, outcome = make_preparation(enabled=True)
    prepared = flow.prepare()
    command = json.loads(calls[0][1]["evaluator-check-command.json"])["command"]
    late = evaluator_check.check(Path(command[-3]), outcome["sandbox"])
    assert late["status"] == "failed" and late["worker_status"] == "not_run"
    assert "already initialized" in late["error"]
    assert late["frozen_context_unchanged"] and late["current_unchanged"] and late["published"] is False
    assert [c[0] for c in calls] == ["generate", "controls", "controls"]  # no second endpoint was launched
    assert json.loads((flow.output / "prepared.json").read_text()) == prepared
    assert RevisionStore(RunStore.open(flow.output)).current().id == prepared["revision"]


# -- the advertised public CLI on a real CPU worker -------------------------

REAL_SOURCE = "def workload(items):\n    return [i + 1 for i in range(items)]\n"

REAL_ADAPTER = '''import torch

def prepare(context, request):
    state = {"model": torch.nn.Identity(), "items": int(request["workload"]["items"])}
    torch.manual_seed(0)
    state["x"] = torch.arange(state["items"], dtype=torch.float32)
    return state

def reset(state):
    torch.manual_seed(0)
    state["x"] = torch.arange(state["items"], dtype=torch.float32)

def run(state):
    return state["model"](state["x"]) + 1.0

def observe(state, result):
    return result

def metrics(state, result, elapsed_ms):
    return {"elapsed_ms": elapsed_ms}

def models(state):
    return {"model": state["model"]}
'''


def test_advertised_cli_runs_one_real_cpu_controls_endpoint(tmp_path):
    run = tmp_path / "run"
    store = RunStore.create(tmp_path, "run", {"kind": "project"})
    source_root = tmp_path / "source"
    source_root.mkdir()
    (source_root / "entry.py").write_text(REAL_SOURCE)
    request = ProjectRequest(source_root=source_root, entry="entry.py", files=["entry.py"],
        goal="Time one complete invocation",
        objective={"name": "elapsed_ms", "unit": "ms", "direction": "minimize"},
        workload={"items": 4}, quality={"atol": 0, "rtol": 0}, devices=["cpu"],
        lease_dir=tmp_path / "leases", warmup=0, repeats=3, worker_timeout_s=240)
    (run / "request.json").write_text(json.dumps(request.portable()))
    (run / "source-inputs.json").write_text(json.dumps(
        {"entry.py": store.put_artifact((source_root / "entry.py").read_bytes())}))
    sandbox = tmp_path / "agent-sandbox"
    sandbox.mkdir()
    (sandbox / "adapter.py").write_text(REAL_ADAPTER)
    (sandbox / "understanding.json").write_text(json.dumps(_understanding_for(request)))
    advertised = json.loads(evaluator_check.capability(run))
    completed = subprocess.run(advertised["command"], cwd=sandbox, capture_output=True,
                               text=True, timeout=300)
    (tmp_path / "cli-stdout.json").write_text(completed.stdout)
    (tmp_path / "cli-stderr.log").write_text(completed.stderr)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    delivered = json.loads(completed.stdout)
    assert delivered["worker_status"] == "passed" and delivered["controls_valid"] is True
    assert delivered["published"] is False and delivered["accepted"] is False
    assert delivered["current_unchanged"] and delivered["frozen_context_unchanged"]
    persisted = json.loads(Path(delivered["result_path"]).read_text())
    assert persisted == {key: value for key, value in delivered.items() if key != "result_path"}
    root = Path(delivered["result_path"]).parent
    assert (root / "adapter.py").read_text() == REAL_ADAPTER  # exact submitted bytes staged
    assert json.loads((root / "inputs" / "request.json").read_text()) == request.portable()
    receipt = json.loads((root / "controls" / "receipt.json").read_text())
    assert receipt["status"] == "passed" and receipt["failure"] is None
    rank = json.loads((root / "controls" / "rank-0.json").read_text())
    assert rank["status"] == "passed" and rank["result"]["valid"] is True
    assert rank["result"]["controls"]["wrong_output_rejected"] is True
    assert rank["result"]["controls"]["missing_coverage_rejected"] is True
    assert len(rank["result"]["samples"]) == 3 and rank["result"]["metrics"]["elapsed_ms"] > 0
    assert (root / "controls" / "reference-rank-0.pt").exists()  # complete produced reference artifact
    assert (root / "controls" / "rank-0.log").exists()
    kinds = [event.type for event in store.iter_events()]
    assert kinds[-2:] == ["PROJECT_EVALUATOR_CHECK_STARTED", "PROJECT_EVALUATOR_CHECK_FINISHED"]
    assert store.iter_events()[-1].payload == persisted  # events agree with the persisted result
    assert not (run / "project" / "current.json").exists()  # never published
    assert not (run / "prepared.json").exists() and not (run / "evaluator-output.json").exists()
    assert len(list((run / "evaluator-checks").iterdir())) == 1  # exactly one endpoint, one directory


def test_advertised_command_binds_controller_checkout_from_foreign_sandbox(tmp_path):
    output = tmp_path / "run with spaces"
    output.mkdir()
    for name in ("request.json", "source-inputs.json"):
        (output / name).write_text("{}")
    foreign = tmp_path / "old checkout"
    package = foreign / "kernel_optimizer"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("raise RuntimeError('wrong checkout imported')\n")
    advertised = json.loads(evaluator_check.capability(output))
    command = advertised["command"]
    env = {**os.environ, "PYTHONPATH": str(foreign), "PYTHONNOUSERSITE": "1"}
    failed = subprocess.run([sys.executable, "-m", "kernel_optimizer.project.evaluator_check", "--help"],
                            cwd=foreign, env=env, capture_output=True, text=True)
    assert failed.returncode != 0 and "wrong checkout imported" in failed.stderr
    actual = subprocess.run([*command, "--help"], cwd=foreign, env=env,
                            capture_output=True, text=True)
    assert actual.returncode == 0, actual.stderr
    assert "--context" in actual.stdout and "--sandbox" in actual.stdout
    # There is no shell interpretation; the saved-output cwd and argv survive.
    assert command[-2:] == ["--sandbox", "."]
    assert not (output / "evaluator-checks").exists()


def test_context_and_request_cannot_be_changed_together(check_harness):
    h = check_harness
    changed = json.loads((h.run / "request.json").read_bytes())
    changed["warmup"] = 9
    (h.run / "request.json").write_text(json.dumps(changed))
    context = json.loads(h.context.read_bytes())
    context["request_sha256"] = hashlib.sha256((h.run / "request.json").read_bytes()).hexdigest()
    h.context.write_text(json.dumps(context))
    with pytest.raises(ValueError, match="frozen context changed"):
        evaluator_check.check(h.context, h.sandbox)
    assert not h.calls


def test_new_capability_preserves_old_context_and_generation_inputs(make_preparation):
    from kernel_optimizer.project import generation_snapshot
    flow, calls, outcome = make_preparation(enabled=True)
    flow.prepare()
    sandbox = outcome["sandbox"]
    (sandbox / "opencode.json").write_text("{}")
    store = RunStore.open(flow.output)
    path = generation_snapshot.capture(store, sandbox, role="project-evaluator", session="controlled",
        prompt=calls[0][2], outputs=(), config=flow.config, fresh=True)
    command = json.loads(calls[0][1]["evaluator-check-command.json"])["command"]
    old_context = Path(command[-3])
    original = old_context.read_bytes()
    changed = json.loads((flow.output / "request.json").read_bytes())
    changed["warmup"] += 1
    (flow.output / "request.json").write_text(json.dumps(changed))
    new_command = json.loads(evaluator_check.capability(flow.output))["command"]
    assert new_command != command and old_context.read_bytes() == original
    (sandbox / "inputs/evaluator-check-command.json").write_text("changed after capture")
    _, prompt, saved = generation_snapshot.load(path)
    assert prompt == calls[0][2]
    assert saved["inputs/evaluator-check-command.json"] == calls[0][1]["evaluator-check-command.json"].encode()
    assert saved["inputs/evaluator-check-contract.md"] == evaluator_check.contract_text().encode()


def test_missing_saved_file_has_durable_failed_record(check_harness):
    h = check_harness
    (h.sandbox / "adapter.py").unlink()
    result = evaluator_check.check(h.context, h.sandbox)
    assert result["status"] == "failed" and result["worker_status"] == "not_run"
    assert "FileNotFoundError" in result["traceback"] and not h.calls
    root = Path(result["result_path"]).parent
    assert (root / "understanding.json").exists()
    assert _events(h.store)[-1][1] == json.loads((root / "result.json").read_bytes())


@pytest.mark.parametrize("kind", ["empty", "missing_rank", "duplicate", "missing_exit", "missing_result"])
def test_incomplete_rank_receipts_never_claim_pass(check_harness, kind):
    h = check_harness
    receipt = _passed_receipt()
    if kind == "empty":
        receipt["ranks"] = []
    elif kind == "duplicate":
        receipt["ranks"] *= 2
    else:
        key = {"missing_rank": "rank", "missing_exit": "exit_code", "missing_result": "result"}[kind]
        receipt["ranks"][0].pop(key)
    h.outcome["receipt"] = receipt
    result = evaluator_check.check(h.context, h.sandbox)
    assert result["worker_status"] == "passed" and result["status"] == "failed"
    assert not result["controls_valid"] and result["receipt_errors"]
    assert json.loads(Path(result["worker_result"]).read_bytes()) == receipt
    assert len(h.calls) == 1


@pytest.mark.parametrize("target", ["artifact", "context"])
def test_mutation_during_execution_remains_visible(check_harness, monkeypatch, target):
    from kernel_optimizer.runtime import execution
    h = check_harness

    class MutatingExecutor:
        def run(self, request):
            h.calls.append(request)
            if target == "context":
                h.context.write_text("{}")
            else:
                ref = json.loads((h.run / "source-inputs.json").read_bytes())["entry.py"]
                (h.run / "artifacts" / ref.removeprefix("sha256:")).write_bytes(b"changed")
            return _passed_receipt()

    monkeypatch.setattr(execution, "LocalExecutor", MutatingExecutor)
    result = evaluator_check.check(h.context, h.sandbox)
    assert result["controls_valid"] and not result["frozen_context_unchanged"]
    root = Path(result["result_path"]).parent
    assert json.loads((root / "frozen-before.json").read_bytes()) != json.loads((root / "frozen-after.json").read_bytes())
    assert result["current_unchanged"] and len(h.calls) == 1
