"""Frozen-workload adaptation must update all current narrative fields together."""
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from kernel_optimizer.config import AppConfig
from kernel_optimizer.models.objective import AggregationSpec, ObjectiveSpec, RequiredMetric
from kernel_optimizer.models.project import ExecutionPlan, GroupRegistry, ProjectContract
from kernel_optimizer.project.request import ProjectRequest
from kernel_optimizer.project.transactions import RevisionStore
from kernel_optimizer.project.variants import ContractNarrative, prepare_variant
from kernel_optimizer.store.run_store import RunStore


@pytest.fixture
def frozen_project(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "opop_adapter.py").write_text("# frozen evaluator\n", encoding="utf-8")
    (source / "opop_evaluate.py").write_text("# existing worker entry\n", encoding="utf-8")
    request = ProjectRequest(source_root=source, entry="run.py", files=["run.py"],
        goal="Measure a complete operation", objective={"name": "latency", "unit": "ms", "direction": "minimize"},
        workload={"items": 3}, quality={"atol": 0.001, "rtol": 0.002},
        devices=["0"], lease_dir=tmp_path / "leases", notes=["Original input context"])
    contract = ProjectContract(id="task", goal=request.goal,
        objective=ObjectiveSpec(name="latency", unit="ms", direction="minimize",
            required_metrics=(RequiredMetric(name="latency", unit="ms"),), aggregation=AggregationSpec(kind="sum")),
        workload=request.workload, quality=request.quality,
        completion="Produce 3 results and synchronize", state_protocol="Reset a state of length 3 each invocation",
        invariants=("Preserve all 3 results",), frozen_files=("opop_adapter.py",), allowed_scopes=("region",))
    store = RunStore.create(tmp_path, "parent", {})
    revisions = RevisionStore(store)
    revision = revisions.initialize(source, ["opop_adapter.py", "opop_evaluate.py"], contract,
        ExecutionPlan(id="plan"), GroupRegistry(id="groups", plan_id="plan"), publish=False)
    revisions.publish_initial(revision)
    parent = tmp_path / "parent"
    (parent / "request.json").write_text(json.dumps(request.portable()), encoding="utf-8")
    adapter_sha = hashlib.sha256((source / "opop_adapter.py").read_bytes()).hexdigest()
    (parent / "prepared.json").write_text(json.dumps({"status": "prepared", "revision": revision.id,
        "adapter_sha256": adapter_sha}), encoding="utf-8")
    return parent, request, contract, revision, adapter_sha


def role_and_controls(monkeypatch, tmp_path, payload):
    from kernel_optimizer.project import agents, variants
    from kernel_optimizer import wiring
    calls = []

    class Agent:
        def __init__(self, *args):
            pass

        def generate(self, role, inputs, prompt, outputs, *, validator):
            assert role == "variant_contract"
            schema = json.loads(inputs["invariants.schema.json"])
            assert set(schema["required"]) == {"completion", "state_protocol", "invariants"}
            directory = tmp_path / "generated"
            directory.mkdir()
            (directory / "invariants.json").write_text(json.dumps(payload), encoding="utf-8")
            validator(directory)
            return directory, {"role": role}

    class Executor:
        def run(self, request):
            calls.append(request)
            return {"status": "passed", "mock_controls": True}

    monkeypatch.setattr(agents, "ProjectAgents", Agent)
    monkeypatch.setattr(wiring, "Runtime", lambda *args, **kwargs: nullcontext(None))
    monkeypatch.setattr(variants, "LocalExecutor", Executor)
    monkeypatch.setattr(variants, "valid_run", lambda result: result == {"status": "passed", "mock_controls": True})
    return calls


def test_changed_workload_persists_all_narrative_and_freezes_policy(frozen_project, tmp_path, monkeypatch):
    parent, original, contract, old_revision, adapter_sha = frozen_project
    narrative = {"completion": "Produce 11 results and synchronize",
        "state_protocol": "Reset a state of length 11 each invocation", "invariants": ["Preserve all 11 results"]}
    calls = role_and_controls(monkeypatch, tmp_path, narrative)
    request = original.model_copy(update={"workload": {"items": 11}})
    output = tmp_path / "variant"
    prepared = prepare_variant(parent, request, output, config=AppConfig())
    revisions = RevisionStore(RunStore.open(output))
    actual = revisions.load(prepared["contract_ref"], ProjectContract)
    assert actual.completion == narrative["completion"]
    assert actual.state_protocol == narrative["state_protocol"]
    assert actual.invariants == tuple(narrative["invariants"])
    assert actual.workload == request.workload
    for field in ("quality", "frozen_files", "task_definition", "world_size", "allowed_scopes"):
        assert getattr(actual, field) == getattr(contract, field)
    assert prepared["adapter_sha256"] == adapter_sha
    assert len(calls) == 1 and calls[0].parameters["action"] == "controls"
    assert calls[0].parameters["request"] == request.portable()
    assert hashlib.sha256(Path(calls[0].parameters["adapter"]).read_bytes()).hexdigest() == adapter_sha
    assert RevisionStore(RunStore.open(parent)).current().id == old_revision.id


def test_legacy_partial_output_cannot_reach_controls(frozen_project, tmp_path, monkeypatch):
    parent, original, *_ = frozen_project
    calls = role_and_controls(monkeypatch, tmp_path, {"invariants": ["Preserve all 11 results"]})
    with pytest.raises(ValidationError):
        prepare_variant(parent, original.model_copy(update={"workload": {"items": 11}}),
            tmp_path / "variant", config=AppConfig())
    assert not calls
    assert not (tmp_path / "variant" / "prepared.json").exists()


def test_adaptation_cannot_submit_executable_quality_or_blank_state():
    valid = {"completion": "Synchronize output", "state_protocol": "Reset every invocation", "invariants": ["Keep precision"]}
    with pytest.raises(ValidationError):
        ContractNarrative.model_validate({**valid, "quality": {"atol": 1}})
    with pytest.raises(ValidationError):
        ContractNarrative.model_validate({**valid, "state_protocol": ""})


def test_unchanged_contract_keeps_narrative_without_role(frozen_project, tmp_path, monkeypatch):
    from kernel_optimizer.project import variants
    parent, request, contract, *_ = frozen_project
    calls = []
    class Executor:
        def run(self, execution):
            calls.append(execution)
            return {"status": "passed"}
    monkeypatch.setattr(variants, "LocalExecutor", Executor)
    monkeypatch.setattr(variants, "valid_run", lambda result: True)
    prepared = prepare_variant(parent, request, tmp_path / "unchanged")
    revisions = RevisionStore(RunStore.open(tmp_path / "unchanged"))
    actual = revisions.load(prepared["contract_ref"], ProjectContract)
    assert (actual.completion, actual.state_protocol, actual.invariants) == (contract.completion, contract.state_protocol, contract.invariants)
    assert len(calls) == 1 and prepared["reuse"]["contract_adaptation"] is None
