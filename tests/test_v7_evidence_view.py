import copy
import hashlib
import json
from types import SimpleNamespace

import pytest

from kernel_optimizer.config import load_config
from kernel_optimizer.project.evidence_view import collector_names, role_inputs
from kernel_optimizer.project.observation_artifacts import artifacts, feedback_artifacts


def config(value=None):
    return load_config(overrides=[] if value is None else [
        "project_defaults.communication_evidence=" + value])


@pytest.mark.parametrize("value", ["structured", "raw"])
def test_yaml_and_cli_config_reach_the_real_evidence_boundary(tmp_path, value):
    from kernel_optimizer.cli import _cfg
    path = tmp_path / "config.yaml"
    path.write_text("project_defaults:\n  communication_evidence: " + value + "\n",
                    encoding="utf-8")
    from_yaml = load_config(path)
    from_cli = _cfg(SimpleNamespace(config=None, override=[
        "project_defaults.communication_evidence=" + value]))
    assert from_yaml == from_cli
    inputs, feedback = fixture()
    actual, _ = role_inputs(from_cli, "collection-planner", inputs, feedback)
    assert ("communication-ownership.json" in actual) == (value == "structured")


def test_evidence_override_changes_no_other_configuration():
    raw, structured = config("raw").model_dump(), config().model_dump()
    raw["project_defaults"]["communication_evidence"] = "structured"
    assert raw == structured


def fixture():
    observations = {
        "nccl_tuning": {"status": "observed", "protocol": "LL"},
        "execution_timeline": {"ranks": [{"communication": {"collectives": [1]},
            "gradient_readiness": {"buckets": [1]}, "devices": {"0": {
                "kernel_count": 4, "kernel_active_union_us": 12,
                "communication_intervals_us": [[1, 2]], "compute_overlap_us": 1}},
            "kernels": [{"name": "ncclAllReduce", "duration": 1}],
            "copies_and_memsets": [1], "clock": {"status": "observed"}}]},
        "python_runtime": {"status": "failed", "error": "diagnostic failure retained"},
    }
    files, index = artifacts(observations, "observations/current")
    inputs = {"request.json": b'{"quality":{"atol":0},"communication":"required"}',
              "source/project.py": b"all_reduce(x)", "adapter.py": b"original adapter",
              "calls.json": '[{"id":"original-call"}]',
              "observations.json": json.dumps({"ranks": [{"collectives": [1]}]}),
              "communication-ownership.json": '{"buckets":[1]}',
              "resources.json": json.dumps({"communication": {"ranks": [1]},
                  "coverage": [{"complete": True}], "extra_collectors": index,
                  "ownership_input": "communication-ownership.json"}),
              "available-collectors.json": json.dumps(list(observations)), **files}
    raw_feedback = json.dumps({"accepted": False, "quality": {"max_error": 0},
        "measurement": {"noise": 0.12, "all_samples": [1, 2, 99]},
        "error": "original failure", "resources": {"communication": {"after": [1]},
            "extra_collectors": {"candidate": observations}}})
    prior, feedback = feedback_artifacts(raw_feedback); inputs.update(prior)
    return inputs, feedback


def test_structured_default_retains_exact_input_and_feedback_bytes():
    inputs, feedback = fixture()
    actual, previous = role_inputs(config(), "candidate", inputs, feedback)
    assert actual is inputs and previous is feedback
    names = ["nccl_tuning", "python_runtime"]
    assert collector_names(config(), names) is names


@pytest.mark.parametrize("role", ["collection-planner", "selection", "candidate"])
def test_raw_delivery_preserves_task_raw_compute_decisions_and_actual_index_hashes(role):
    inputs, feedback = fixture(); original = copy.deepcopy(inputs)
    actual, previous = role_inputs(config("raw"), role, inputs, feedback)
    assert inputs == original
    for name in ("request.json", "source/project.py", "adapter.py", "calls.json"):
        assert actual[name] == inputs[name]
    assert "communication-ownership.json" not in actual
    assert all("nccl_tuning" not in p for p in actual)
    resources = json.loads(actual["resources.json"])
    assert "communication" not in resources and resources["coverage"] == [{"complete": True}]
    indexes = [resources["extra_collectors"],
               json.loads(previous)["resources"]["extra_collectors"]["candidate"]]
    for index in indexes:
        assert "nccl_tuning" not in index
        for entry in index.values():
            raw = actual[entry["input"]].encode()
            assert hashlib.sha256(raw).hexdigest() == entry["sha256"]
            assert len(raw) == entry["bytes"]
        timeline = json.loads(actual[index["execution_timeline"]["input"]])["ranks"][0]
        assert "communication" not in timeline and "gradient_readiness" not in timeline
        assert timeline["kernels"][0]["name"] == "ncclAllReduce"
        assert timeline["devices"]["0"] == {"kernel_count": 4, "kernel_active_union_us": 12}
    old, new = json.loads(feedback), json.loads(previous)
    for key in ("accepted", "quality", "measurement", "error"):
        assert new[key] == old[key]
    assert collector_names(config("raw"), ["nccl_tuning", "nsys", "python_runtime"]) == ["nsys", "python_runtime"]


def test_non_search_roles_and_non_json_failures_are_unchanged():
    inputs, _ = fixture()
    actual, feedback = role_inputs(config("raw"), "project-evaluator", inputs, "failure")
    assert actual is inputs and feedback == "failure"
    _, feedback = role_inputs(config("raw"), "candidate", inputs, "original traceback")
    assert feedback == "original traceback"


def test_unknown_view_is_rejected_instead_of_silently_changing_the_condition():
    with pytest.raises(ValueError, match="communication_evidence"):
        collector_names(config("unknown"), ["nsys"])


def test_evidence_condition_does_not_change_actual_worker_execution(tmp_path, monkeypatch):
    from kernel_optimizer.project.request import ProjectRequest
    from kernel_optimizer.project.search import ProjectSearch
    import kernel_optimizer.project.search as search_module
    request = ProjectRequest(source_root=tmp_path, entry="train.py", files=["train.py"],
        goal="full training step", objective={"metric": "elapsed_ms", "direction": "minimize"},
        workload={"batch": 2}, quality={"atol": 0, "rtol": 0}, devices=["0", "1"],
        distributed_backend="nccl", communication="required", lease_dir=tmp_path/"leases")
    captures = []
    monkeypatch.setattr(search_module, "LocalExecutor", lambda: SimpleNamespace(
        run=lambda value: captures.append(value)))
    search = ProjectSearch.__new__(ProjectSearch)
    search.output = tmp_path; search.request = request; search.prepared = {"controls_path": "original-controls"}
    search.revisions = SimpleNamespace(materialize=lambda *a: tmp_path/"source",
                                       load=lambda *a: SimpleNamespace(world_size=2))
    revision = SimpleNamespace(contract_ref="original-contract", bundles=[])
    for value in ("structured", "raw"):
        search.config = config(value)
        search.execute(revision, "same-profile", "profile")
    a, b = captures
    assert a.parameters == b.parameters
    assert a.parameters["request"] == request.portable()
    assert a.parameters["reference_dir"] == "original-controls"
    assert a.env == b.env and a.devices == b.devices == ["0", "1"]
    assert a.distributed_backend == b.distributed_backend == "nccl"
