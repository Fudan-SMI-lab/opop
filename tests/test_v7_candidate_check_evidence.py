"""Authoring-check evidence delivery must expose each rank's already-measured data.

These CPU tests drive the public check()/serialization boundary with controlled
worker responses. They verify faithful delivery of recorded evidence, not native
timing accuracy, engagement or performance improvement.
"""
import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from kernel_optimizer.project.candidate_check import capability, check


SOURCE = {"sha256": "f" * 64, "files": 210,
          "scope": "kernel_optimizer Python sources and role prompts at worker entry"}


def measured_rank(rank, base, tail):
    """A completed rank whose evaluator recorded full measurement evidence."""
    return {"rank": rank, "pid": 100 + rank, "exit_code": 0, "status": "passed",
            "binding": {"pid": 100 + rank, "status": "verified", "torch_uuid": f"GPU-{rank}",
                        "requested_uuid": f"GPU-{rank}", "logical_device": rank,
                        "pid_query_status": "observed"},
            "framework_source": {**SOURCE, "files": 200 + rank},
            "result": {"valid": True,
                       "checks": [{"continuous_step": 0, "passed": True, "compared_elements": 8, "max_abs_error": 0.0},
                                  {"continuous_step": 1, "passed": True, "compared_elements": 8, "max_abs_error": 1e-06}],
                       "coverage": {f"bundle-{rank}": {"counts": {"declared_route_a": 6, "declared_route_b": 2},
                                                       "fallbacks": {"framework_reference": 1},
                                                       "required": ["declared_route_a", "declared_route_b"]}},
                       "math_policy_initial": {"api": "fp32_precision", "matmul": "ieee", "cudnn": "ieee",
                                                "default_dtype": "torch.float32"},
                       "math_policy_unchanged": True,
                       "setup": [{"bundle": f"bundle-{rank}", "binding": {"installed": 2},
                                  "elapsed_ms": 12.5 + rank, "allocated_bytes": None, "reserved_bytes": None,
                                  "peak_allocated_bytes": None,
                                  "scope": "installation after model prepare; separate from the declared warm-model score"}],
                       "samples": [{"latency_ms": base, "framework.elapsed_ms": base + 0.2},
                                   {"latency_ms": tail, "framework.elapsed_ms": tail + 0.2},
                                   {"latency_ms": base + 0.1, "framework.elapsed_ms": base + 0.3},
                                   {"latency_ms": base + 0.2, "framework.elapsed_ms": base + 0.4}],
                       "metrics": {"latency_ms": base + 0.15, "framework.elapsed_ms": base + 0.35},
                       "metric_samples": {"latency_ms": [base, tail, base + 0.1, base + 0.2]}}}


def two_rank_run():
    return {"schema_version": 1, "status": "passed", "failure": None, "wall_s": 41.5,
            "lease_wait_s": 0.02, "ranks": [measured_rank(0, 10.0, 57.5), measured_rank(1, 10.4, 48.25)]}


@pytest.fixture
def harness(tmp_path, monkeypatch):
    from kernel_optimizer.project import search
    output = tmp_path / "run"; output.mkdir()
    (output / "request.json").write_text('{"frozen": true}')
    (output / "discovery.json").write_text('{"revision": "parent"}')
    generated = tmp_path / "candidate"; generated.mkdir()
    (generated / "candidate.py").write_text('def build(context):\n    return {}\n')
    (generated / "proposal.json").write_text(json.dumps({
        "implementation": "library", "replacement_calls": ["call"], "rationale": "actual implementation",
        "setup_work": "none", "quality_risks": [], "parameter_space": {}}))
    parent = SimpleNamespace(id="parent")
    state = {"run": None, "calls": [], "events": []}
    class Revisions:
        def current(self): return parent
        def stage(self, bundle):
            state["calls"].append("stage"); return SimpleNamespace(id="staged")
    class Search:
        def __init__(self, config, path):
            assert path == output
            self.output = output; self.revisions = Revisions()
            self.store = SimpleNamespace(append=lambda *a: state["events"].append(a))
        def bundle_from_outputs(self, directory, selection, selected_parent, discovery, ident):
            state["calls"].append("bundle"); return SimpleNamespace(model_copy=lambda update: self), {}
        def execute(self, revision, name, action):
            state["calls"].append("execute"); return state["run"]
    monkeypatch.setattr(search, "ProjectSearch", Search)
    selection = {"scope": "region", "groups": ["g"], "affected_calls": ["call"]}
    advertised = json.loads(capability(Search(None, output), parent, selection, output / "trials" / "t"))
    context = Path(advertised["command"][-3])

    def run_check(run):
        state["run"] = run
        before = copy.deepcopy(run)
        result = check(context, generated, {})
        return SimpleNamespace(result=result, run=run, before=before, calls=state["calls"],
                               events=state["events"], generated=generated)
    return run_check


def test_complete_multi_rank_measurements_are_delivered_unchanged(harness):
    run = two_rank_run()
    result = harness(run).result
    rows = result["ranks"]
    assert [row["rank"] for row in rows] == [0, 1]
    for row, rank in zip(rows, run["ranks"]):
        measured = rank["result"]
        assert row["status"] == "passed" and row.get("valid") is True
        assert row.get("samples") == measured["samples"]
        assert row.get("metric_samples") == measured["metric_samples"]
        assert row.get("metrics") == measured["metrics"]
        assert row.get("setup") == measured["setup"]
        assert row.get("math_policy_initial") == measured["math_policy_initial"]
        assert row.get("math_policy_unchanged") is True
        assert row.get("framework_source") == rank["framework_source"]
        assert row.get("binding") == rank["binding"]
        assert row.get("exit_code") == 0
    # Complete ordered samples keep each rank's distinct slow tail in place.
    assert rows[0].get("samples") == [{"latency_ms": 10.0, "framework.elapsed_ms": 10.2},
                                      {"latency_ms": 57.5, "framework.elapsed_ms": 57.7},
                                      {"latency_ms": 10.1, "framework.elapsed_ms": 10.3},
                                      {"latency_ms": 10.2, "framework.elapsed_ms": 10.4}]
    assert [row.get("metric_samples", {}).get("latency_ms", [None, None])[1] for row in rows] == [57.5, 48.25]
    assert rows[1].get("metric_samples") == {"latency_ms": [10.4, 48.25, 10.5, 10.6]}
    # Rank-level provenance stays distinct per rank.
    assert [row.get("framework_source", {}).get("files") for row in rows] == [200, 201]
    assert rows[1].get("binding", {}).get("torch_uuid") == "GPU-1"
    assert result["status"] == "passed" and result["quality_valid"] is True and result["accepted"] is False
    assert result.get("execution") == {"failure": None, "wall_s": 41.5, "lease_wait_s": 0.02}


def test_math_policy_final_is_delivered_when_present_and_unknown_otherwise(harness):
    run = two_rank_run()
    run["ranks"][1]["result"]["math_policy_final"] = {"api": "allow_tf32", "matmul": True,
                                                       "cudnn": True, "default_dtype": "torch.float32"}
    run["ranks"][1]["result"]["math_policy_unchanged"] = False
    rows = harness(run).result["ranks"]
    assert rows[0].get("math_policy_final") is None
    assert rows[1].get("math_policy_final") == {"api": "allow_tf32", "matmul": True,
                                                 "cudnn": True, "default_dtype": "torch.float32"}
    assert rows[1].get("math_policy_unchanged") is False


def test_worker_completion_stays_distinct_from_quality_validity(harness):
    run = two_rank_run()
    del run["ranks"][1]
    broken = run["ranks"][0]
    broken["result"]["valid"] = False
    broken["result"]["checks"][1] = {"continuous_step": 1, "passed": False, "compared_elements": 8,
                                     "max_abs_error": 0.5, "observation_path": "output.y",
                                     "error": "output.y: scalar differs"}
    broken["result"]["samples"] = []
    broken["result"]["metrics"] = {}
    broken["result"].pop("metric_samples")
    result = harness(run).result
    row = result["ranks"][0]
    # The worker completed, but full quality validity is delivered as its own fact.
    assert result["status"] == "passed" and row["status"] == "passed"
    assert row.get("valid") is False and result["quality_valid"] is False
    assert row.get("samples") == [] and row.get("metrics") == {}
    assert "metric_samples" in row and row["metric_samples"] is None
    assert row.get("checks")[1]["passed"] is False
    # Candidate-declared route counts and framework fallback counts survive unchanged.
    assert row.get("coverage") == {"bundle-0": {"counts": {"declared_route_a": 6, "declared_route_b": 2},
                                                "fallbacks": {"framework_reference": 1},
                                                "required": ["declared_route_a", "declared_route_b"]}}
    assert row.get("setup") == broken["result"]["setup"]
    assert result["accepted"] is False


def test_partial_failure_keeps_measured_evidence_without_inventing_success(harness):
    run = two_rank_run()
    run["status"] = "failed"; run["failure"] = "rank_failed"; run["wall_s"] = 12.25
    run["ranks"][1] = {"rank": 1, "pid": 222, "exit_code": 1, "status": "failed",
                       "binding": {"pid": 222, "status": "cpu"}, "framework_source": SOURCE,
                       "error_type": "RuntimeError", "error": "collective timed out",
                       "traceback": "Traceback (most recent call last): runtime"}
    result = harness(run).result
    measured, failed = result["ranks"]
    assert result["status"] == "failed" and result["quality_valid"] is False and result["accepted"] is False
    assert result.get("execution") == {"failure": "rank_failed", "wall_s": 12.25, "lease_wait_s": 0.02}
    # A failed run still carries the completed rank's already-measured evidence.
    assert measured["status"] == "passed"
    assert measured.get("samples") == run["ranks"][0]["result"]["samples"]
    assert measured.get("metrics") == run["ranks"][0]["result"]["metrics"]
    assert measured.get("metric_samples") == run["ranks"][0]["result"]["metric_samples"]
    # The failed rank keeps its failure and provenance; it gains no measured facts.
    assert failed["status"] == "failed" and failed["error"] == "collective timed out"
    assert failed.get("exit_code") == 1 and failed.get("binding") == {"pid": 222, "status": "cpu"}
    assert failed.get("framework_source") == SOURCE
    for name in ("valid", "checks", "coverage", "metrics", "samples", "metric_samples", "setup",
                 "math_policy_initial", "math_policy_final", "math_policy_unchanged"):
        assert name in failed and failed[name] is None


def test_unmeasured_fields_remain_explicitly_unknown(harness):
    lean = {"rank": 0, "status": "passed",
            "result": {"valid": True,
                       "checks": [{"continuous_step": 0, "passed": True, "compared_elements": 3, "max_abs_error": 0.0}],
                       "coverage": {"bundle-0": {"counts": {"declared_route_a": 4}, "fallbacks": {},
                                                  "required": ["declared_route_a"]}}}}
    run = {"status": "failed", "ranks": [lean, {"rank": 1, "status": "missing_result"}]}
    result = harness(run).result
    rows = result["ranks"]
    for name in ("samples", "metrics", "metric_samples", "setup", "math_policy_initial",
                 "math_policy_final", "math_policy_unchanged", "framework_source", "binding", "exit_code"):
        assert name in rows[0] and rows[0][name] is None
    assert rows[0]["checks"] == lean["result"]["checks"]
    assert rows[0]["coverage"] == lean["result"]["coverage"]
    for name in ("valid", "checks", "coverage", "samples", "metrics", "error",
                 "framework_source", "binding", "exit_code"):
        assert name in rows[1] and rows[1][name] is None
    assert rows[1]["status"] == "missing_result"
    assert result.get("execution") == {"failure": None, "wall_s": None, "lease_wait_s": None}
    assert result["quality_valid"] is False


def test_delivery_never_rewrites_the_worker_record_or_adds_execution(harness):
    run = two_rank_run()
    done = harness(run)
    result = done.result
    assert done.run == done.before
    assert done.calls.count("execute") == 1 and done.calls.count("stage") == 1 and done.calls.count("bundle") == 1
    assert json.loads(Path(result["worker_result"]).read_text()) == done.before
    assert [event[0] for event in done.events] == ["PROJECT_CANDIDATE_CHECK_STARTED", "PROJECT_CANDIDATE_CHECK_FINISHED"]
    assert result["kind"] == "candidate_authoring_check" and result["parent"] == "parent"
    assert result["revision"] == "staged" and result["accepted"] is False and result["current_unchanged"] is True
    assert result["interpretation"] == ("Unpaired authoring evidence; final ordinary screening "
                                        "and paired acceptance remain required.")
    assert result["artifacts"]["candidate.py"] == hashlib.sha256((done.generated / "candidate.py").read_bytes()).hexdigest()


def test_returned_persisted_and_emitted_evidence_agree(harness):
    run = two_rank_run()
    done = harness(run)
    result = done.result
    persisted = json.loads(Path(result["result_path"]).read_text())
    assert persisted == {key: value for key, value in result.items() if key != "result_path"}
    assert [event[0] for event in done.events] == ["PROJECT_CANDIDATE_CHECK_STARTED", "PROJECT_CANDIDATE_CHECK_FINISHED"]
    emitted = done.events[-1][1]
    assert emitted == persisted
    for view in (result["ranks"], persisted["ranks"], emitted["ranks"]):
        assert view[0].get("samples") == run["ranks"][0]["result"]["samples"]
        assert view[0].get("metric_samples") == run["ranks"][0]["result"]["metric_samples"]
        assert view[0].get("metrics") == run["ranks"][0]["result"]["metrics"]
        assert view[1].get("setup") == run["ranks"][1]["result"]["setup"]
        assert view[1].get("framework_source") == run["ranks"][1]["framework_source"]
    assert json.loads(Path(result["worker_result"]).read_text()) == run
