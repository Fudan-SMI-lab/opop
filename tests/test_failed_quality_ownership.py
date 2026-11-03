"""Failed-observation evidence belongs to the execution that produced it.

Ownership tests through the real ``worker_entry`` and the actual
``reference_store`` loader when an evaluation borrows an expected reference
from another job's completed controls directory (``reference_dir``): the
borrowed directory stays an input, the newly retained failed observations
and their local supporting artifacts belong to the current job's own
output, and both returned provenance paths stay truthful. No comparison,
invocation, persistence or returned-result logic is mocked; evidence
artifacts are loaded in full and compared against independently known
fixture values. One test drives real sequential LocalExecutor workers.
"""
import hashlib
import json
from pathlib import Path

import torch

from kernel_optimizer.project.evaluation import worker_entry
from kernel_optimizer.project.reference_store import load_reference
from kernel_optimizer.runtime.execution import ExecutionRequest, LocalExecutor


EVIDENCE_KEY = "failed_observation_evidence"
REQUEST = {"quality": {"atol": 0, "rtol": 0}, "objective": {"name": "elapsed_ms"},
           "continuous_steps": 2, "warmup": 1, "repeats": 3}

CALLS = '''
import json
from pathlib import Path
_CALLS_PATH = Path(__file__).with_suffix(".calls.json")
def _log(event):
    events = json.loads(_CALLS_PATH.read_text()) if _CALLS_PATH.exists() else []
    events.append(event)
    _CALLS_PATH.write_text(json.dumps(events))
'''

BASE = CALLS + '''
import torch
def prepare(context, request):
    return {"step": 0}
def reset(state):
    _log("reset")
    state["step"] = 0
def run(state):
    state["step"] += 1
    _log({"run": state["step"]})
    return state["step"]
def observe(state, result):
    _log("observe")
    return {"value": torch.arange(4.0) + result, "label": f"base-{result}"}
def metrics(state, result, elapsed_ms):
    return {"elapsed_ms": elapsed_ms}
def models(state):
    return {}
'''

VARIANT = CALLS + '''
import torch
def prepare(context, request):
    return {"step": 0}
def reset(state):
    _log("reset")
    state["step"] = 0
def run(state):
    state["step"] += 1
    _log({"run": state["step"]})
    return state["step"]
def observe(state, result):
    _log("observe")
    return {"value": torch.arange(4.0) + result + 0.5, "label": f"variant-{result}"}
def metrics(state, result, elapsed_ms):
    return {"elapsed_ms": elapsed_ms}
def models(state):
    return {}
'''


def base_tree(step: int):
    return {"value": torch.arange(4.0) + step, "label": f"base-{step}"}


def variant_tree(step: int):
    return {"value": torch.arange(4.0) + step + 0.5, "label": f"variant-{step}"}


def write_adapter(path: Path, body: str) -> Path:
    path.write_text(body)
    return path


def run_values(adapter: Path):
    log = json.loads(adapter.with_suffix(".calls.json").read_text())
    return [entry["run"] for entry in log if isinstance(entry, dict) and "run" in entry]


def event_count(adapter: Path, event: str) -> int:
    log = json.loads(adapter.with_suffix(".calls.json").read_text())
    return sum(1 for entry in log if entry == event)


def controls_context(adapter: Path, output: Path, *, request=REQUEST, rank=0):
    output.mkdir(exist_ok=True)
    return {"device": "cpu", "rank": rank, "world_size": 1, "output": str(output),
            "parameters": {"adapter": str(adapter), "request": request, "action": "controls"}}


def evaluate_context(adapter: Path, output: Path, *, reference_dir=None, request=REQUEST, rank=0):
    output.mkdir(exist_ok=True)
    parameters = {"adapter": str(adapter), "request": request, "action": "evaluate"}
    if reference_dir is not None:
        parameters["reference_dir"] = str(reference_dir)
    return {"device": "cpu", "rank": rank, "world_size": 1, "output": str(output),
            "parameters": parameters}


def directory_inventory(root: Path):
    """Full recursive inventory with content bytes: names alone are not enough."""
    return sorted((str(item.relative_to(root)), item.is_dir(),
                   None if item.is_dir() else hashlib.sha256(item.read_bytes()).hexdigest())
                  for item in root.rglob("*"))


def evidence_artifact(result: dict):
    """Assert evidence presence before indexing it so absence is a test failure."""
    assert EVIDENCE_KEY in result, "failed quality comparison retained no observation evidence"
    evidence = result[EVIDENCE_KEY]
    assert isinstance(evidence, dict)
    assert evidence.get("saved") is True, evidence
    assert isinstance(evidence.get("artifact"), str)
    artifact = load_reference(Path(evidence["artifact"]))
    assert isinstance(artifact, dict)
    assert artifact.get("schema") == "opop.failed-observation-evidence.v1"
    assert isinstance(artifact.get("records"), list) and artifact["records"]
    return evidence, artifact


def assert_equal_tree(actual, expected):
    """Whole-value comparison: order, values, dtype/shape and nested structure."""
    if isinstance(expected, torch.Tensor):
        assert isinstance(actual, torch.Tensor)
        assert actual.dtype == expected.dtype, (actual.dtype, expected.dtype)
        assert actual.shape == expected.shape, (actual.shape, expected.shape)
        assert torch.equal(actual, expected)
    elif isinstance(expected, dict):
        assert type(actual) is dict
        assert list(actual) == list(expected), (list(actual), list(expected))
        for key in expected:
            assert_equal_tree(actual[key], expected[key])
    elif isinstance(expected, tuple):
        assert type(actual) is tuple and len(actual) == len(expected)
        for item, reference in zip(actual, expected):
            assert_equal_tree(item, reference)
    elif isinstance(expected, list):
        assert type(actual) is list and len(actual) == len(expected)
        for item, reference in zip(actual, expected):
            assert_equal_tree(item, reference)
    else:
        assert type(actual) is type(expected)
        assert actual == expected


def observation(record: dict):
    assert record["actual_observation"]["retained"] is True, record["actual_observation"]
    return record["actual_observation"]["observation"]


def expected(record: dict):
    assert record["expected_reference"]["retained"] is True, record["expected_reference"]
    return record["expected_reference"]["observation"]


def assert_borrowed_reference_failure(result: dict, *, rank=0):
    """The expected quality failure itself, before any evidence indexing."""
    assert result["valid"] is False
    assert [check["passed"] for check in result["checks"]] == [False, False]
    assert [check["continuous_step"] for check in result["checks"]] == [0, 1]
    assert result["checks"][0]["observation_path"] == "output.value"
    assert result["samples"] == [] and result["metrics"] == {}


def assert_borrowed_reference_records(result: dict, artifact: dict, evidence: dict,
                                      reference: list, *, rank=0, output: Path, borrowed: Path):
    """Truthful paths, current-job ownership and complete paired saved trees."""
    assert evidence["rank"] == rank
    assert evidence["expected_reference"] == str(borrowed / f"reference-rank-{rank}.pt")
    artifact_path = Path(evidence["artifact"])
    assert artifact_path.parent == output, (
        f"newly retained failed observations belong to the current job output {output}, "
        f"got {artifact_path}")
    assert [(r["phase"], r["kind"], r["continuous_step"], r["actual_retained"])
            for r in evidence["records"]] == [
        ("evaluate", "failed_quality_comparison", 0, True),
        ("evaluate", "failed_quality_comparison", 1, True)]
    records = artifact["records"]
    assert len(records) == 2
    for index, record in enumerate(records):
        assert record["rank"] == rank and record["phase"] == "evaluate"
        assert record["continuous_step"] == index
        summary = {key: value for key, value in result["checks"][index].items()
                   if key != "continuous_step"}
        assert record["comparison"] == summary
        assert_equal_tree(observation(record), variant_tree(index + 1))
        assert_equal_tree(expected(record), base_tree(index + 1))
        assert_equal_tree(expected(record), reference[index])
    # The borrowed reference is not copied into the current output, and the
    # evidence artifact's local tensor-objects support belongs to this job.
    assert not (output / f"reference-rank-{rank}.pt").exists()
    assert (output / "tensor-objects").is_dir()


CONTROLS_ENTRY = '''
from pathlib import Path
from kernel_optimizer.project.evaluation import worker_entry

def run(context):
    output = Path(context["output"])
    adapter = output / "adapter-base.py"
    adapter.write_text({adapter!r})
    context["parameters"] = {{"adapter": str(adapter), "request": {request!r}, "action": "controls"}}
    return worker_entry(context)
'''

EVALUATE_ENTRY = '''
from pathlib import Path
from kernel_optimizer.project.evaluation import worker_entry

def run(context):
    output = Path(context["output"])
    adapter = output / "adapter-variant.py"
    adapter.write_text({adapter!r})
    context["parameters"] = {{"adapter": str(adapter), "request": {request!r}, "action": "evaluate",
                             "reference_dir": context["parameters"]["reference_dir"]}}
    return worker_entry(context)
'''


def test_borrowed_reference_failed_evidence_belongs_to_the_current_job(tmp_path, monkeypatch):
    monkeypatch.setenv("KERNEL_OPT_REFERENCE_CACHE", str(tmp_path / "cache"))
    base = write_adapter(tmp_path / "base.py", BASE)
    borrowed = tmp_path / "controls"
    setup = worker_entry(controls_context(base, borrowed))
    assert setup["valid"] is True, "borrowed reference requires valid controls first"
    assert (borrowed / "reference-rank-0.pt").is_file()
    before = directory_inventory(borrowed)

    variant = write_adapter(tmp_path / "variant.py", VARIANT)
    output = tmp_path / "job-run"
    result = worker_entry(evaluate_context(variant, output, reference_dir=borrowed))

    assert_borrowed_reference_failure(result)
    # Failed quality adds no workload execution beyond the continuous steps.
    assert run_values(variant) == [1, 2]
    assert event_count(variant, "reset") == 1 and event_count(variant, "observe") == 2

    evidence, artifact = evidence_artifact(result)
    reference = load_reference(borrowed / "reference-rank-0.pt")
    assert_borrowed_reference_records(result, artifact, evidence, reference, output=output,
                                      borrowed=borrowed)
    # The borrowed controls directory is unchanged: same inventory, same bytes.
    assert directory_inventory(borrowed) == before

    # A second failing job with another distinct fresh output owns its own
    # first-name artifact; no ordinal accumulates inside the borrowed input.
    second_output = tmp_path / "job-run-2"
    second = worker_entry(evaluate_context(variant, second_output, reference_dir=borrowed))
    assert_borrowed_reference_failure(second)
    second_evidence, _ = evidence_artifact(second)
    assert Path(second_evidence["artifact"]) == second_output / "failed-observations-rank-0.pt"
    assert second_evidence["expected_reference"] == str(borrowed / "reference-rank-0.pt")
    assert directory_inventory(borrowed) == before


def test_local_executor_workers_own_failed_evidence_with_a_borrowed_reference(tmp_path, monkeypatch):
    monkeypatch.setenv("KERNEL_OPT_REFERENCE_CACHE", str(tmp_path / "cache"))
    controls_entry = tmp_path / "entry-controls.py"
    controls_entry.write_text(CONTROLS_ENTRY.format(adapter=BASE, request=REQUEST))
    evaluate_entry = tmp_path / "entry-evaluate.py"
    evaluate_entry.write_text(EVALUATE_ENTRY.format(adapter=VARIANT, request=REQUEST))
    borrowed = tmp_path / "controls-run"
    output = tmp_path / "evaluate-run"

    controls_receipt = LocalExecutor().run(ExecutionRequest(
        entry=controls_entry, cwd=tmp_path, output=borrowed, lease_dir=tmp_path / "leases",
        worker_timeout_s=300))
    assert controls_receipt["status"] == "passed", controls_receipt
    rank_row = controls_receipt["ranks"][0]
    assert rank_row["status"] == "passed" and rank_row["exit_code"] == 0
    assert rank_row["result"]["valid"] is True, "valid controls prerequisite"
    reference = load_reference(borrowed / "reference-rank-0.pt")
    assert_equal_tree(reference[0], base_tree(1))
    assert_equal_tree(reference[1], base_tree(2))
    before = directory_inventory(borrowed)

    receipt = LocalExecutor().run(ExecutionRequest(
        entry=evaluate_entry, cwd=tmp_path, output=output, lease_dir=tmp_path / "leases",
        worker_timeout_s=300, parameters={"reference_dir": str(borrowed)}))
    # Actual receipt, raw rank record and process status: the worker process
    # completes even though the quality evaluation itself fails.
    assert receipt["status"] == "passed", receipt
    rank_row = receipt["ranks"][0]
    assert rank_row["status"] == "passed" and rank_row["exit_code"] == 0
    raw_rank = json.loads((output / "rank-0.json").read_text())
    assert raw_rank["status"] == "passed"
    result = raw_rank["result"]
    assert_borrowed_reference_failure(result)

    evidence, artifact = evidence_artifact(result)
    assert_borrowed_reference_records(result, artifact, evidence, reference, output=output,
                                      borrowed=borrowed)
    log = json.loads((output / "adapter-variant.calls.json").read_text())
    assert [entry["run"] for entry in log if isinstance(entry, dict) and "run" in entry] == [1, 2]
    assert sum(1 for entry in log if entry == "reset") == 1
    assert sum(1 for entry in log if entry == "observe") == 2
    # The borrowed controls directory is unchanged: same inventory, same bytes.
    assert directory_inventory(borrowed) == before


def test_same_output_default_reference_behavior_is_unchanged(tmp_path):
    base = write_adapter(tmp_path / "base.py", BASE)
    output = tmp_path / "out"
    assert worker_entry(controls_context(base, output))["valid"] is True
    reference_digest = hashlib.sha256((output / "reference-rank-0.pt").read_bytes()).hexdigest()

    variant = write_adapter(tmp_path / "variant.py", VARIANT)
    first = worker_entry(evaluate_context(variant, output))
    evidence, artifact = evidence_artifact(first)
    assert Path(evidence["artifact"]) == output / "failed-observations-rank-0.pt"
    assert evidence["expected_reference"] == str(output / "reference-rank-0.pt")
    assert_equal_tree(observation(artifact["records"][0]), variant_tree(1))

    # Existing no-overwrite behavior: a second failure in the same output
    # takes the next name instead of replacing the first artifact.
    second = worker_entry(evaluate_context(variant, output))
    second_evidence, _ = evidence_artifact(second)
    assert Path(second_evidence["artifact"]) == output / "failed-observations-rank-0-1.pt"
    assert second_evidence["expected_reference"] == str(output / "reference-rank-0.pt")
    assert hashlib.sha256((output / "reference-rank-0.pt").read_bytes()).hexdigest() == reference_digest
