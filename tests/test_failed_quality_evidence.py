"""A failed quality comparison must preserve the observations that failed.

Behavior tests through the real ``worker_entry`` with small generated adapters
and the actual reference-store loader: failed reset/identity controls, expected
negative-control mismatches and failed evaluate quality must retain complete
already-produced actual observations paired with their expected references,
rank, phase and continuous-step index. No comparison, snapshot, invocation or
persistence logic is mocked; evidence artifacts are loaded and compared in full
against independently known fixture values.
"""
import hashlib
import json
from pathlib import Path

import torch

from kernel_optimizer.project.evaluation import worker_entry
from kernel_optimizer.project.reference_store import load_reference


EVIDENCE_KEY = "failed_observation_evidence"
CALLS = '''
import json
from pathlib import Path
_CALLS_PATH = Path(__file__).with_suffix(".calls.json")
def _log(event):
    events = json.loads(_CALLS_PATH.read_text()) if _CALLS_PATH.exists() else []
    events.append(event)
    _CALLS_PATH.write_text(json.dumps(events))
'''


def write_adapter(path: Path, body: str) -> Path:
    path.write_text(CALLS + body)
    return path


def calls(adapter: Path):
    log = adapter.with_suffix(".calls.json")
    return json.loads(log.read_text()) if log.exists() else []


def run_values(adapter: Path):
    return [entry["run"] for entry in calls(adapter) if isinstance(entry, dict) and "run" in entry]


def event_count(adapter: Path, event: str) -> int:
    return sum(1 for entry in calls(adapter) if entry == event)


def controls_context(adapter: Path, output: Path, *, request=None, rank=0):
    output.mkdir(exist_ok=True)
    request = request or {"quality": {"atol": 0, "rtol": 0}, "objective": {"name": "elapsed_ms"},
                          "continuous_steps": 2, "warmup": 1, "repeats": 3}
    return {"device": "cpu", "rank": rank, "world_size": 1, "output": str(output),
            "parameters": {"adapter": str(adapter), "request": request, "action": "controls"}}


def evaluate_context(adapter: Path, output: Path, *, request=None, rank=0):
    request = request or {"quality": {"atol": 0, "rtol": 0}, "objective": {"name": "elapsed_ms"},
                          "continuous_steps": 2, "warmup": 1, "repeats": 3}
    return {"device": "cpu", "rank": rank, "world_size": 1, "output": str(output),
            "parameters": {"adapter": str(adapter), "request": request, "action": "evaluate"}}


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


def rich_tree(step: int):
    return {"logits": torch.arange(24.0).reshape(4, 6)[:, ::2],
            "tokens": torch.tensor([10, 20, 30], dtype=torch.int64),
            "flags": torch.tensor([True, False, True]),
            "bits": torch.tensor([1.5, -0.0, 2.25], dtype=torch.bfloat16),
            "meta": {"name": f"run-{step}", "index": step - 1, "count": step * 1.5,
                     "ok": step != 3, "missing": None,
                     "chain": ("alpha", step + 1, [3.5, 4.5],
                               {"deep": torch.tensor([step, step + 1], dtype=torch.int32)})},
            "text": "fixed-" + "x" * 300}


RICH_BROKEN_RESET = '''
import torch
def prepare(context, request):
    return {"calls": 0}
def reset(state):
    _log("reset")
    # Deliberately fails to restore the executed-step count.
def run(state):
    state["calls"] += 1
    _log({"run": state["calls"]})
    return state["calls"]
def observe(state, result):
    _log("observe")
    return {"logits": torch.arange(24.0).reshape(4, 6)[:, ::2],
            "tokens": torch.tensor([10, 20, 30], dtype=torch.int64),
            "flags": torch.tensor([True, False, True]),
            "bits": torch.tensor([1.5, -0.0, 2.25], dtype=torch.bfloat16),
            "meta": {"name": f"run-{result}", "index": result - 1, "count": result * 1.5,
                     "ok": result != 3, "missing": None,
                     "chain": ("alpha", result + 1, [3.5, 4.5],
                               {"deep": torch.tensor([result, result + 1], dtype=torch.int32)})},
            "text": "fixed-" + "x" * 300}
def metrics(state, result, elapsed_ms):
    return {"elapsed_ms": elapsed_ms}
def models(state):
    return {}
'''


def test_failed_reset_controls_retain_complete_actual_observations(tmp_path, monkeypatch):
    monkeypatch.setenv("KERNEL_OPT_REFERENCE_CACHE", str(tmp_path / "cache"))
    adapter = write_adapter(tmp_path / "rich-reset.py", RICH_BROKEN_RESET)
    request = {"quality": {"atol": 1e-6, "rtol": 1e-6}, "objective": {"name": "elapsed_ms"},
               "continuous_steps": 2, "warmup": 1, "repeats": 3}
    output = tmp_path / "out"
    result = worker_entry(controls_context(adapter, output, request=request))

    assert result["valid"] is False
    assert result["failure"] == "state_reset_or_reference_instability"
    assert [check["passed"] for check in result["checks"]] == [False, False]
    assert result["checks"][0]["observation_path"] == "output.meta.name"
    # Unchanged workload execution: reference 2 runs, reset comparison 2 runs.
    assert run_values(adapter) == [1, 2, 3, 4]
    assert event_count(adapter, "reset") == 2 and event_count(adapter, "observe") == 4

    evidence, artifact = evidence_artifact(result)
    assert evidence["rank"] == 0
    assert evidence["expected_reference"] == str(output / "reference-rank-0.pt")
    assert Path(evidence["artifact"]) == output / "failed-observations-rank-0.pt"
    assert [(r["phase"], r["kind"], r["continuous_step"], r["actual_retained"])
            for r in evidence["records"]] == [("reset", "failed_control_comparison", 0, True),
                                              ("reset", "failed_control_comparison", 1, True)]
    records = artifact["records"]
    assert len(records) == 2
    for index, record in enumerate(records):
        assert record["rank"] == 0 and record["phase"] == "reset"
        assert record["continuous_step"] == index
        assert record["comparison"] == result["checks"][index]
        assert_equal_tree(observation(record), rich_tree(3 + index))
        assert_equal_tree(expected(record), rich_tree(1 + index))
    # The original reference stays available, unmodified and complete.
    reference = load_reference(output / "reference-rank-0.pt")
    assert_equal_tree(reference[0], rich_tree(1))
    assert_equal_tree(reference[1], rich_tree(2))


LIVE_BUFFER = '''
import torch
def prepare(context, request):
    return {"buffer": torch.zeros(3)}
def reset(state):
    _log("reset")
    # Deliberately fails to clear the shared buffer.
def run(state):
    state["buffer"].add_(1.0)
    _log("run")
    return state["buffer"]
def observe(state, result):
    # The same live adapter-owned buffer object on every invocation.
    _log("observe")
    return {"buffer": state["buffer"]}
def metrics(state, result, elapsed_ms):
    return {"elapsed_ms": elapsed_ms}
def models(state):
    return {}
'''


def test_failed_reset_evidence_keeps_each_step_of_a_mutated_shared_buffer(tmp_path):
    adapter = write_adapter(tmp_path / "live-buffer.py", LIVE_BUFFER)
    output = tmp_path / "out"
    result = worker_entry(controls_context(adapter, output))

    assert result["valid"] is False
    assert result["failure"] == "state_reset_or_reference_instability"
    assert result["checks"][0]["observation_path"] == "output.buffer"
    assert event_count(adapter, "run") == 4
    assert event_count(adapter, "observe") == 4

    evidence, artifact = evidence_artifact(result)
    assert len(artifact["records"]) == 2
    # Reference phase ran the buffer to 1 then 2; the reset comparison observed
    # 3 then 4. Each record keeps its own step, not the final buffer contents.
    assert_equal_tree(observation(artifact["records"][0]), {"buffer": torch.full((3,), 3.0)})
    assert_equal_tree(observation(artifact["records"][1]), {"buffer": torch.full((3,), 4.0)})
    assert_equal_tree(expected(artifact["records"][0]), {"buffer": torch.full((3,), 1.0)})
    assert_equal_tree(expected(artifact["records"][1]), {"buffer": torch.full((3,), 2.0)})
    reference = load_reference(output / "reference-rank-0.pt")
    assert_equal_tree(reference[0], {"buffer": torch.full((3,), 1.0)})
    assert_equal_tree(reference[1], {"buffer": torch.full((3,), 2.0)})


SEQUENCE = '''
import torch
SEQUENCE = [1.0, 2.0, 1.0, 2.0, 3.0, 1.0]
_counter = 0
def prepare(context, request):
    return {}
def reset(state):
    _log("reset")
def run(state):
    global _counter
    _counter += 1
    value = SEQUENCE[min(_counter, len(SEQUENCE)) - 1]
    _log({"run": value})
    return value
def observe(state, result):
    _log("observe")
    return {"value": torch.tensor([float(result)])}
def metrics(state, result, elapsed_ms):
    return {"elapsed_ms": elapsed_ms}
def models(state):
    return {}
'''


def test_failed_identity_control_retains_observation_paired_with_reference(tmp_path):
    adapter = write_adapter(tmp_path / "sequence.py", SEQUENCE)
    output = tmp_path / "out"
    result = worker_entry(controls_context(adapter, output))

    assert result["valid"] is False
    assert result["failure"] == "identity_or_negative_control_failed_on_a_rank"
    assert result["identity"]["passed"] is False
    assert result["identity"]["observation_path"] == "output.value"
    assert result["wrong_output"]["passed"] is False and result["coverage"] is True
    # Reference 1,2; reset comparison 1,2; identity 3; uncovered 1. No extra runs.
    assert run_values(adapter) == [1.0, 2.0, 1.0, 2.0, 3.0, 1.0]
    assert event_count(adapter, "reset") == 4 and event_count(adapter, "observe") == 6

    evidence, artifact = evidence_artifact(result)
    assert [(r["phase"], r["kind"], r["continuous_step"]) for r in evidence["records"]] == [
        ("identity", "failed_control_comparison", 0)]
    record = artifact["records"][0]
    assert record["rank"] == 0 and record["continuous_step"] == 0
    assert record["comparison"] == result["identity"]
    assert_equal_tree(observation(record), {"value": torch.tensor([3.0])})
    assert_equal_tree(expected(record), {"value": torch.tensor([1.0])})
    assert_equal_tree(load_reference(output / "reference-rank-0.pt")[0], {"value": torch.tensor([1.0])})


CONSTANT = '''
import torch
def prepare(context, request):
    return {}
def reset(state):
    _log("reset")
def run(state):
    _log({"run": 1.0})
    return 1
def observe(state, result):
    _log("observe")
    return {"value": torch.tensor([1.0])}
def metrics(state, result, elapsed_ms):
    return {"elapsed_ms": elapsed_ms}
def models(state):
    return {}
'''


def test_expected_negative_control_mismatch_is_distinct_from_failed_control(tmp_path):
    adapter = write_adapter(tmp_path / "constant.py", CONSTANT)
    output = tmp_path / "out"
    # A tolerance wide enough that even the corrupted output is accepted.
    request = {"quality": {"atol": 1e9, "rtol": 0}, "objective": {"name": "elapsed_ms"},
               "continuous_steps": 2, "warmup": 1, "repeats": 3}
    result = worker_entry(controls_context(adapter, output, request=request))

    assert result["valid"] is False
    assert result["failure"] == "identity_or_negative_control_failed_on_a_rank"
    assert result["identity"]["passed"] is True
    assert result["wrong_output"]["passed"] is True
    assert run_values(adapter) == [1.0] * 6
    assert event_count(adapter, "observe") == 6

    evidence, artifact = evidence_artifact(result)
    assert [(r["phase"], r["kind"], r["continuous_step"]) for r in evidence["records"]] == [
        ("negative_control", "expected_negative_control_mismatch", 0)]
    record = artifact["records"][0]
    assert record["kind"] != "failed_control_comparison"
    assert record["comparison"] == result["wrong_output"]
    # The corrupted observation actually compared: 1 -> 1 + 1*10 + 1.
    assert_equal_tree(observation(record), {"value": torch.tensor([12.0])})
    assert_equal_tree(expected(record), {"value": torch.tensor([1.0])})


def base_tree(step: int):
    return {"logits": torch.arange(6.0).reshape(2, 3) + step, "tag": f"base-{step}",
            "nested": {"numbers": (0.5, 1.5), "ids": torch.tensor([step, step * 10], dtype=torch.int64),
                       "labels": ["one", "two"]}}


def variant_tree(step: int):
    return {"logits": torch.arange(6.0).reshape(2, 3) + step + 0.5, "tag": f"variant-{step}",
            "nested": {"numbers": (0.5, 1.5), "ids": torch.tensor([step, step * 10], dtype=torch.int64),
                       "labels": ["one", "two"]}}


BASE = '''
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
    return {"logits": torch.arange(6.0).reshape(2, 3) + result, "tag": f"base-{result}",
            "nested": {"numbers": (0.5, 1.5), "ids": torch.tensor([result, result * 10], dtype=torch.int64),
                       "labels": ["one", "two"]}}
def metrics(state, result, elapsed_ms):
    return {"elapsed_ms": elapsed_ms}
def models(state):
    return {}
'''

VARIANT = '''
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
    return {"logits": torch.arange(6.0).reshape(2, 3) + result + 0.5, "tag": f"variant-{result}",
            "nested": {"numbers": (0.5, 1.5), "ids": torch.tensor([result, result * 10], dtype=torch.int64),
                       "labels": ["one", "two"]}}
def metrics(state, result, elapsed_ms):
    return {"elapsed_ms": elapsed_ms}
def models(state):
    return {}
'''


def test_failed_evaluate_quality_retains_paired_observations_without_touching_the_reference(tmp_path, monkeypatch):
    monkeypatch.setenv("KERNEL_OPT_REFERENCE_CACHE", str(tmp_path / "cache"))
    base = write_adapter(tmp_path / "base.py", BASE)
    variant = write_adapter(tmp_path / "variant.py", VARIANT)
    output = tmp_path / "out"
    reference_path = output / "reference-rank-1.pt"
    request = {"quality": {"atol": 1e-6, "rtol": 1e-6}, "objective": {"name": "elapsed_ms"},
               "continuous_steps": 2, "warmup": 1, "repeats": 3}
    setup = worker_entry(controls_context(base, output, request=request, rank=1))
    assert setup["valid"] is True
    assert run_values(base) == [1, 2, 1, 2, 1, 1, 1, 1, 1, 1]
    before = hashlib.sha256(reference_path.read_bytes()).hexdigest()

    result = worker_entry(evaluate_context(variant, output, request=request, rank=1))

    assert result["valid"] is False
    assert [check["passed"] for check in result["checks"]] == [False, False]
    assert [check["continuous_step"] for check in result["checks"]] == [0, 1]
    assert result["samples"] == [] and result["metrics"] == {}
    # Failed quality adds no workload execution beyond the continuous steps.
    assert run_values(variant) == [1, 2]
    assert event_count(variant, "reset") == 1 and event_count(variant, "observe") == 2

    evidence, artifact = evidence_artifact(result)
    assert evidence["rank"] == 1
    assert evidence["expected_reference"] == str(reference_path)
    assert Path(evidence["artifact"]) == output / "failed-observations-rank-1.pt"
    assert [(r["phase"], r["kind"], r["continuous_step"]) for r in evidence["records"]] == [
        ("evaluate", "failed_quality_comparison", 0), ("evaluate", "failed_quality_comparison", 1)]
    reference = load_reference(reference_path)
    for index, record in enumerate(artifact["records"]):
        assert record["rank"] == 1 and record["phase"] == "evaluate"
        assert record["continuous_step"] == index
        summary = {key: value for key, value in result["checks"][index].items()
                   if key != "continuous_step"}
        assert record["comparison"] == summary
        assert_equal_tree(observation(record), variant_tree(index + 1))
        assert_equal_tree(expected(record), base_tree(index + 1))
        assert_equal_tree(expected(record), reference[index])
    # The original reference is unchanged and still complete.
    assert hashlib.sha256(reference_path.read_bytes()).hexdigest() == before
    assert_equal_tree(reference[0], base_tree(1))
    assert_equal_tree(reference[1], base_tree(2))


LIFETIME = '''
import torch
import weakref
def prepare(context, request):
    return {"references": [], "mode": "quality", "step": 0}
def reset(state):
    _log("reset")
    state["step"] = 0
def run(state):
    state["step"] += 1
    state["live_previous"] = sum(ref() is not None for ref in state["references"])
    result = torch.ones(4) + state["step"]
    state["references"].append(weakref.ref(result))
    _log("run")
    return result
def observe(state, result):
    _log("observe")
    return result
def metrics(state, result, elapsed_ms):
    return {"elapsed_ms": elapsed_ms, "live_previous": state["live_previous"]}
def models(state):
    return {}
def set_mode(state, mode):
    state["mode"] = mode
'''

OFFSET = '''
import torch
def prepare(context, request):
    return {"step": 0}
def reset(state):
    _log("reset")
    state["step"] = 0
def run(state):
    state["step"] += 1
    _log("run")
    return state["step"]
def observe(state, result):
    _log("observe")
    return {"value": torch.full((4,), 1.0 + 0.25 * result)}
def metrics(state, result, elapsed_ms):
    return {"elapsed_ms": elapsed_ms}
def models(state):
    return {}
'''


def test_successful_controls_add_no_evidence_and_no_extra_execution(tmp_path):
    adapter = write_adapter(tmp_path / "lifetime.py", LIFETIME)
    output = tmp_path / "out"
    request = {"quality": {"atol": 0, "rtol": 0}, "objective": {"name": "elapsed_ms"},
               "continuous_steps": 2, "warmup": 1, "repeats": 3,
               "measurement_lifetime": "invocation"}
    result = worker_entry(controls_context(adapter, output, request=request))

    assert result["valid"] is True
    assert len(result["samples"]) == 3
    assert [sample["live_previous"] for sample in result["samples"]] == [0, 0, 0]
    assert all(check["passed"] for check in result["controls"]["reset"])
    assert result["controls"]["identity"]["passed"] is True
    assert result["controls"]["wrong_output_rejected"] is True
    # Reference 2 + reset 2 + identity 1 + uncovered 1 + warmup 1 + repeats 3.
    assert event_count(adapter, "run") == 10
    assert event_count(adapter, "observe") == 6
    assert EVIDENCE_KEY not in result
    assert not list(output.glob("failed-observations-*"))

    # The same successful reference then backs a failing evaluation.
    variant = write_adapter(tmp_path / "offset.py", OFFSET)
    failed = worker_entry(evaluate_context(variant, output, request=request))
    assert failed["valid"] is False
    assert event_count(variant, "run") == 2
    evidence, artifact = evidence_artifact(failed)
    assert [r["phase"] for r in evidence["records"]] == ["evaluate", "evaluate"]
    assert_equal_tree(observation(artifact["records"][0]), {"value": torch.full((4,), 1.25)})
    assert_equal_tree(observation(artifact["records"][1]), {"value": torch.full((4,), 1.5)})
    assert_equal_tree(expected(artifact["records"][0]), torch.ones(4) + 1)
    assert_equal_tree(expected(artifact["records"][1]), torch.ones(4) + 2)


STRING_BASE = '''
import torch
def prepare(context, request):
    return {}
def reset(state):
    _log("reset")
def run(state):
    _log("run")
    return 1
def observe(state, result):
    _log("observe")
    return {"label": "alpha", "value": torch.tensor([1.0])}
def metrics(state, result, elapsed_ms):
    return {"elapsed_ms": elapsed_ms}
def models(state):
    return {}
'''

BYTES_ACTUAL = '''
import torch
def prepare(context, request):
    return {}
def reset(state):
    _log("reset")
def run(state):
    _log("run")
    return 1
def observe(state, result):
    _log("observe")
    return {"label": b"alpha", "value": torch.tensor([1.0])}
def metrics(state, result, elapsed_ms):
    return {"elapsed_ms": elapsed_ms}
def models(state):
    return {}
'''


def test_unsupported_observation_stays_honestly_described(tmp_path):
    base = write_adapter(tmp_path / "string.py", STRING_BASE)
    output = tmp_path / "out"
    assert worker_entry(controls_context(base, output))["valid"] is True

    variant = write_adapter(tmp_path / "bytes.py", BYTES_ACTUAL)
    result = worker_entry(evaluate_context(variant, output))

    assert result["valid"] is False
    assert [check["passed"] for check in result["checks"]] == [False, False]
    evidence, artifact = evidence_artifact(result)
    assert all(record["actual_observation"]["retained"] is False for record in artifact["records"])
    for record in artifact["records"]:
        description = record["actual_observation"]
        assert set(description) == {"retained", "reason"}
        assert isinstance(description["reason"], str) and "bytes" in description["reason"]
        assert_equal_tree(record["expected_reference"]["observation"],
                          {"label": "alpha", "value": torch.tensor([1.0])})


CONSTANT_VALUE = '''
import torch
def prepare(context, request):
    return {}
def reset(state):
    _log("reset")
def run(state):
    _log("run")
    return 1
def observe(state, result):
    _log("observe")
    return {"value": torch.tensor([1.0])}
def metrics(state, result, elapsed_ms):
    return {"elapsed_ms": elapsed_ms}
def models(state):
    return {}
'''


def test_evidence_persistence_failure_stays_visible_and_keeps_the_failure(tmp_path, monkeypatch):
    base = write_adapter(tmp_path / "constant-value.py", CONSTANT_VALUE)
    output = tmp_path / "out"
    assert worker_entry(controls_context(base, output))["valid"] is True

    variant = write_adapter(tmp_path / "offset-value.py", OFFSET)
    blocker = tmp_path / "blocker"
    blocker.write_text("occupied; not a cache directory")
    monkeypatch.setenv("KERNEL_OPT_REFERENCE_CACHE", str(blocker))
    result = worker_entry(evaluate_context(variant, output))

    assert result["valid"] is False
    assert [check["passed"] for check in result["checks"]] == [False, False]
    assert EVIDENCE_KEY in result, "a persistence fault hid the evidence provenance entirely"
    evidence = result[EVIDENCE_KEY]
    assert evidence["saved"] is False
    assert isinstance(evidence.get("persistence_error"), str) and evidence["persistence_error"]
    assert [record["phase"] for record in evidence["records"]] == ["evaluate", "evaluate"]
    assert not Path(evidence["artifact"]).exists()
