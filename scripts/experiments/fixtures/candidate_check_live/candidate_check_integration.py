#!/usr/bin/env python3
"""Executable CPU integration fixture for the real candidate authoring check.

Three sequential real framework endpoints run exactly once each, on CPU with
fresh workers through LocalExecutor:

  1. original evaluator controls    (kernel_optimizer.project.evaluation
                                     worker_entry, action "controls")
  2. original discovery/profile     (real ProjectSearch.discover(), action
                                     "profile", ordinary no-collector path)
  3. one identity candidate         (real candidate_check.capability(), then
     authoring check                 the exact advertised CLI command from a
                                     fresh working directory)

Preparation metadata is assembled from the actual successful controls receipt
following the current workflow's contract; no model role is invoked and no
control result is invented. The identity binding target is derived from the
actual fresh discovery. Any failure stops the run, keeps partial records and
exits nonzero; nothing is retried, repaired or rerun.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import subprocess
import sys
import traceback
from pathlib import Path
from uuid import uuid4

from kernel_optimizer.config import AppConfig
from kernel_optimizer.models.objective import AggregationSpec, ObjectiveSpec, RequiredMetric
from kernel_optimizer.models.project import ExecutionPlan, GroupRegistry, ProjectContract
from kernel_optimizer.project.candidate_check import capability
from kernel_optimizer.project.reference_store import load_reference
from kernel_optimizer.project.request import ProjectRequest
from kernel_optimizer.project.search import ProjectSearch
from kernel_optimizer.project.transactions import RevisionStore
from kernel_optimizer.runtime.distributed_contract import validate_process_group_backend
from kernel_optimizer.runtime.execution import ExecutionRequest, LocalExecutor, write_json
from kernel_optimizer.runtime.provenance import framework_source
from kernel_optimizer.store.run_store import RunStore

SEED = 20261103
WARMUPS = 2
REPEATS = 3
CONTINUOUS_STEPS = 2
WORKER_TIMEOUT_S = 120.0
WIDTH = 8
BATCH = 16
TENSOR_BUDGET_BYTES = 1 << 20
EXPECTED_ELEMENTS = WIDTH * BATCH + WIDTH + 2
CHECK_INTERPRETATION = ("Unpaired authoring evidence; final ordinary screening "
                        "and paired acceptance remain required.")
SAMPLE_KEYS = {"workload_ms", "elements", "framework.elapsed_ms"}

PROJECT_SOURCE = {
    "tiny_workload.py": '''"""Original project source: tiny seeded CPU projection workload."""\nimport torch\n\nWORKLOAD_SEED = 20261103\n\n\ndef initial_state(seed, width, batch, steps):\n    """Deterministic task data: one weight, one bias and per-step inputs."""\n    generator = torch.Generator().manual_seed(seed)\n    weight = torch.randn(width, width, generator=generator)\n    bias = torch.randn(width, generator=generator)\n    inputs = [torch.randn(batch, width, generator=generator) for _ in range(steps)]\n    return weight, bias, inputs, torch.zeros(width)\n\n\ndef project(weight, bias, value):\n    return torch.nn.functional.linear(value, weight, bias)\n\n\ndef accumulate(buffer, projection, step):\n    return buffer + projection.sum(dim=0) * (1.0 / (float(step) + 1.0))\n\n\ndef scale(projection, step):\n    return projection * (float(step) + 2.0)\n'''
}

LIMITATIONS = [
    "One CPU-only integration fixture on a tiny seeded workload; it is not native GPU, NCCL, CUDA Graph or kernel compatibility evidence.",
    "The candidate check is a single unpaired identity authoring run: no speedup, acceptance, paired AB/BA decision or publication is claimed or established.",
    "Quality validity, worker exit status, coverage counters, reference invocation counts and author-declared route labels are distinct facts; an identity reference route is not an optimization result.",
    "Exact zero-tolerance comparisons rely on deterministic CPU execution of identical op sequences on this host.",
    "No claim about universal quality, alias, state-lifetime or parameter safety on other workloads, and none about future Agent or search decisions.",
]


def sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def add(checks, name, ok, detail=None):
    row = {"name": name, "passed": bool(ok)}
    if detail is not None:
        row["detail"] = detail
    checks.append(row)
    print(("PASS " if row["passed"] else "FAIL ") + name + (f" :: {detail}" if detail and not ok else ""))
    return row["passed"]


def expected_observations():
    """Independently calculate the complete expected observations for both steps."""
    import torch
    generator = torch.Generator().manual_seed(SEED)
    weight = torch.randn(WIDTH, WIDTH, generator=generator)
    bias = torch.randn(WIDTH, generator=generator)
    inputs = [torch.randn(BATCH, WIDTH, generator=generator) for _ in range(CONTINUOUS_STEPS)]
    buffer = torch.zeros(WIDTH)
    rows = []
    for step in range(CONTINUOUS_STEPS):
        projection = torch.nn.functional.linear(inputs[step], weight, bias)
        buffer = buffer + projection.sum(dim=0) * (1.0 / (float(step) + 1.0))
        rows.append({"projection": projection * (float(step) + 2.0),
                     "accumulator": buffer.clone(),
                     "step": step + 1,
                     "accumulator_sum": float(buffer.sum())})
    return rows


def observation_matches(actual, expected) -> bool:
    import torch
    if not isinstance(actual, dict) or set(actual) != set(expected):
        return False
    for key, want in expected.items():
        got = actual[key]
        if isinstance(want, torch.Tensor):
            if not isinstance(got, torch.Tensor) or got.shape != want.shape or got.dtype != want.dtype:
                return False
            if not torch.equal(got.detach().cpu(), want):
                return False
        elif isinstance(want, float):
            if not isinstance(got, (int, float)) or float(got) != want:
                return False
        elif got != want or type(got) is not type(want):
            return False
    return True


def tensor_bytes(value) -> int:
    import torch
    if isinstance(value, torch.Tensor):
        return value.numel() * value.element_size()
    if isinstance(value, dict):
        return max((tensor_bytes(item) for item in value.values()), default=0)
    if isinstance(value, (list, tuple)):
        return max((tensor_bytes(item) for item in value), default=0)
    return 0


def endpoint_action(run_output: Path) -> str:
    return json.loads((run_output / "request.json").read_text())["parameters"]["action"]


def controls_checks(checks, controls) -> dict:
    rank = controls["ranks"][0]
    result = rank.get("result") or {}
    ctl = result.get("controls") or {}
    identity = ctl.get("identity") or {}
    samples = result.get("samples")
    endpoint_ok = (controls.get("status") == "passed" and len(controls.get("ranks", [])) == 1
                   and rank.get("status") == "passed" and rank.get("exit_code") == 0
                   and result.get("valid") is True and controls.get("failure") is None)
    add(checks, "controls_endpoint_valid", endpoint_ok,
        f"status={controls.get('status')} failure={controls.get('failure')} exit={rank.get('exit_code')} valid={result.get('valid')}")
    reset_ok = [c.get("passed") for c in ctl.get("reset", [])] == [True] * CONTINUOUS_STEPS
    add(checks, "controls_reset_protocol_reproduces_reference", reset_ok,
        f"reset={[c.get('passed') for c in ctl.get('reset', [])]}")
    identity_ok = (identity.get("passed") is True and identity.get("compared_elements") == EXPECTED_ELEMENTS
                   and identity.get("max_abs_error") == 0.0 and ctl.get("identity_covered") is True)
    add(checks, "controls_identity_wraps_real_run", identity_ok,
        f"identity={ {k: identity.get(k) for k in ('passed', 'compared_elements', 'max_abs_error')} } covered={ctl.get('identity_covered')}")
    negatives_ok = ctl.get("wrong_output_rejected") is True and ctl.get("missing_coverage_rejected") is True
    add(checks, "controls_negative_controls_reject", negatives_ok,
        f"wrong_output_rejected={ctl.get('wrong_output_rejected')} missing_coverage_rejected={ctl.get('missing_coverage_rejected')}")
    samples_ok = (isinstance(samples, list) and len(samples) == REPEATS
                  and all(set(s) == SAMPLE_KEYS and all(math.isfinite(float(v)) for v in s.values()) for s in samples)
                  and isinstance(result.get("metrics"), dict)
                  and math.isfinite(float(result["metrics"].get("workload_ms", float("nan"))))
                  and result.get("models") == ["net"])
    add(checks, "controls_clean_samples_complete", samples_ok,
        f"samples={len(samples or [])} metrics={sorted((result.get('metrics') or {}).keys())}")
    return result


def reference_checks(checks, reference_path) -> None:
    observations = load_reference(reference_path)
    expected = expected_observations()
    match = (isinstance(observations, list) and len(observations) == CONTINUOUS_STEPS
             and all(observation_matches(actual, want) for actual, want in zip(observations, expected)))
    add(checks, "controls_reference_matches_independent_expectation", match,
        f"reference={reference_path} steps={len(observations) if isinstance(observations, list) else None}")
    budget = max((tensor_bytes(item) for item in (observations if isinstance(observations, list) else [])), default=0)
    add(checks, "fixture_tensors_below_1mib", 0 < budget < TENSOR_BUDGET_BYTES, f"largest_tensor_bytes={budget}")


def discovery_checks(checks, search, receipt: Path, discovery: dict):
    run = json.loads(receipt.read_text())
    parent = search.revisions.current()
    project_calls = [c for c in discovery["calls"]
                     if c.get("kind") == "project" and c.get("target") == "project.invoke" and c.get("phase") == "run"]
    endpoint_ok = (run.get("status") == "passed" and all(r.get("status") == "passed" and r.get("exit_code") == 0
                                                         for r in run.get("ranks", [])))
    add(checks, "discovery_endpoint_valid", endpoint_ok and endpoint_action(receipt.parent) == "profile",
        f"status={run.get('status')} action={endpoint_action(receipt.parent)}")
    ok = (discovery.get("revision") == parent.id and len(project_calls) == 1
          and endpoint_action(receipt.parent) == "profile")
    add(checks, "identity_target_derived_from_fresh_discovery", ok,
        f"revision={discovery.get('revision')} current={parent.id} project_calls={len(project_calls)}")
    if len(project_calls) != 1:
        raise RuntimeError(f"expected exactly one whole-project call, found {len(project_calls)}")
    target = project_calls[0]["id"]
    plan = search.revisions.load(parent.plan_ref, ExecutionPlan)
    registry = search.revisions.load(parent.registry_ref, GroupRegistry)
    groups = [g["id"] for g in discovery["groups"] if target in g["calls"]]
    legal = (target in {c.id for c in plan.calls} and len(groups) == 1 and groups[0] in {g.id for g in registry.groups})
    add(checks, "selected_target_legal_group_binding", legal, f"target={target} groups={groups}")
    if not legal:
        raise RuntimeError(f"discovered whole-project site {target} has no unique legal group binding: {groups}")
    return parent, target, groups[0]


def main() -> int:
    parser = argparse.ArgumentParser(description="CPU candidate authoring check CLI/fresh-worker integration fixture")
    parser.add_argument("--output", type=Path, required=True, help="fresh directory for this integration run")
    args = parser.parse_args()
    output = args.output
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        print(f"refusing non-fresh output directory: {output}", file=sys.stderr)
        return 2
    output.mkdir(parents=True)
    records: dict[str, str] = {}
    checks: list[dict] = []
    extra: dict = {}
    failure = None
    try:
        extra = execute(output, records, checks)
    except BaseException as exc:
        failure = f"{type(exc).__name__}: {exc}"
        print(traceback.format_exc(), file=sys.stderr)
    passed = failure is None and all(row["passed"] for row in checks) and bool(checks)
    result = {"status": "passed" if passed else "failed",
              "framework_source": framework_source(),
              "checks": checks,
              "limitations": LIMITATIONS,
              "records": records}
    if extra:
        result.update(extra)
    if failure:
        result["failure"] = failure
    write_json(output / "integration-result.json", result)
    print(f"integration {result['status']} -> {output/'integration-result.json'}")
    return 0 if passed else 1


def execute(output: Path, records: dict, checks: list) -> dict:
    here = Path(__file__).resolve().parent
    adapter_bytes = (here / "adapter.py").read_bytes()
    candidate_bytes = (here / "candidate.py").read_bytes()
    source_identity = framework_source()

    project_source = output / "project-source"
    project_source.mkdir()
    for name, content in PROJECT_SOURCE.items():
        (project_source / name).write_text(content, encoding="utf-8")

    request = ProjectRequest(
        schema_version="project-request.v1",
        source_root=project_source,
        entry="tiny_workload.py",
        files=list(PROJECT_SOURCE),
        goal="Minimize the wall time of the tiny seeded CPU projection workload while reproducing its observations exactly",
        objective={"name": "workload_ms", "unit": "ms", "direction": "minimize", "improvement_threshold": 0},
        workload={"seed": SEED, "feature_width": WIDTH, "batch": BATCH, "stateful_steps": CONTINUOUS_STEPS},
        quality={"atol": 0, "rtol": 0},
        devices=[],
        distributed_backend=None,
        warmup=WARMUPS,
        repeats=REPEATS,
        continuous_steps=CONTINUOUS_STEPS,
        worker_timeout_s=WORKER_TIMEOUT_S,
        lease_dir=output / "device-leases",
        notes=["candidate authoring check CLI integration fixture"])
    validate_process_group_backend(request.distributed_backend)

    store = RunStore.create(output, "run", {"kind": "project", "request": request.portable()})
    run_dir = store.run_dir
    write_json(run_dir / "request.json", request.portable())

    objective_spec = ObjectiveSpec(
        name=request.objective["name"], unit=request.objective["unit"], direction=request.objective["direction"],
        required_metrics=(RequiredMetric(name=request.objective["name"], unit=request.objective["unit"]),),
        aggregation=AggregationSpec(kind="sum"),
        improvement_threshold=float(request.objective.get("improvement_threshold", 0)))
    contract = ProjectContract(
        id="task", goal=request.goal, objective=objective_spec,
        workload=request.workload, quality=request.quality,
        completion="one stateful projection step per run() call; the workload completes when the step observation set is produced",
        invariants=("seeded generator weights and inputs are frozen task data",
                    "reset() restores the step index and accumulator to their prepare() values",
                    "run() executes the actual workload on every invocation"),
        state_protocol="prepare() materializes seeded task data once; reset() zeroes step and accumulator; two consecutive run() calls advance steps 0 and 1 deterministically",
        frozen_files=("opop_adapter.py", "opop_evaluate.py"), world_size=1)

    attempt = run_dir / "preparation" / uuid4().hex[:12]
    source = attempt / "source"
    source.mkdir(parents=True)
    for name in request.files:
        (source / name).write_bytes((request.source_root / name).read_bytes())
    (source / "opop_adapter.py").write_bytes(adapter_bytes)
    (source / "opop_evaluate.py").write_text("from kernel_optimizer.project.evaluation import worker_entry as run\n")

    revisions = RevisionStore(store)
    revision = revisions.initialize(source, [*request.files, "opop_adapter.py", "opop_evaluate.py"], contract,
                                    ExecutionPlan(id="undiscovered"),
                                    GroupRegistry(id="undiscovered", plan_id="undiscovered"), publish=False)
    materialized = revisions.materialize(revision, attempt / "reference-source")

    print("endpoint 1/3: original evaluator controls")
    controls = LocalExecutor().run(ExecutionRequest(
        entry=materialized / "opop_evaluate.py", cwd=materialized, devices=request.devices,
        distributed_backend=request.distributed_backend, output=attempt / "controls",
        lease_dir=request.lease_dir, worker_timeout_s=request.worker_timeout_s, wait_for_devices=True,
        parameters={"adapter": str(materialized / "opop_adapter.py"), "request": request.portable(),
                    "action": "controls"}))
    records["controls_receipt"] = str(attempt / "controls" / "receipt.json")
    add(checks, "controls_endpoint_is_action_controls", endpoint_action(attempt / "controls") == "controls",
        f"action={endpoint_action(attempt / 'controls')}")
    controls_result = controls_checks(checks, controls)
    reference_checks(checks, Path(controls_result["reference"]))

    valid = controls["status"] == "passed" and all(r["result"]["valid"] for r in controls["ranks"])
    if not valid:
        raise RuntimeError("original evaluator controls failed; refusing to assemble a prepared project")
    prepared = {"schema_version": "project-prepared.v2", "status": "prepared", "revision": revision.id,
                "contract_ref": revision.contract_ref,
                "agent": {"role": "project-evaluator", "supplied_by": "integration fixture",
                          "detail": "original evaluator bytes supplied by the fixture; no model role was invoked"},
                "adapter_sha256": hashlib.sha256((source / "opop_adapter.py").read_bytes()).hexdigest(),
                "evaluation": controls,
                "request_sha256": sha(run_dir / "request.json"),
                "controls_path": str(attempt / "controls"), "attempt": str(attempt)}
    write_json(attempt / "prepared.json", prepared)
    write_json(run_dir / "prepared.json", prepared)
    store.append("PROJECT_PREPARED", prepared)
    revisions.publish_initial(revision)

    print("endpoint 2/3: original discovery/profile")
    search = ProjectSearch(AppConfig(), run_dir)
    jobs_dir = run_dir / "jobs"
    jobs_before = {p.name for p in jobs_dir.iterdir()}
    discovery = search.discover()
    discovery_jobs = {p.name for p in jobs_dir.iterdir()} - jobs_before
    if len(discovery_jobs) != 1:
        raise RuntimeError(f"expected exactly one discovery job, found {sorted(discovery_jobs)}")
    records["discovery_receipt"] = str(jobs_dir / next(iter(discovery_jobs)) / "run" / "receipt.json")
    parent, target, group = discovery_checks(checks, search, Path(records["discovery_receipt"]), discovery)

    selection = {"scope": "group", "groups": [group], "affected_calls": [target],
                 "rationale": "Identity authoring-check fixture: the observed whole-project site is bound to its supplied original reference.",
                 "hypothesis": "An identity replacement through context.references reproduces the original observations exactly; this is not an optimization claim."}
    proposal = {"implementation": "strategy", "replacement_calls": [target],
                "rationale": "Identity passthrough for the candidate authoring check integration fixture: every invocation calls the current original reference at the declared whole-project site.",
                "setup_work": "build() only resolves the supplied original reference; no weights, caches or captured graphs are constructed",
                "quality_risks": ["any observation difference fails the exact zero-tolerance comparison",
                                  "route labels are candidate self-reports, not optimization evidence"],
                "eliminated_calls": [], "requires": [], "replaces": [], "parameter_space": {}}
    authoring = output / "authoring"
    authoring.mkdir()
    (authoring / "candidate.py").write_bytes(candidate_bytes)
    write_json(authoring / "proposal.json", proposal)

    trial_root = run_dir / "trials" / "integration-authoring"
    advertised = json.loads(capability(search, parent, selection, trial_root))
    frozen = {"request": sha(run_dir / "request.json"), "discovery": sha(run_dir / "discovery.json"),
              "prepared": sha(run_dir / "prepared.json")}

    print("endpoint 3/3: advertised candidate-check CLI (one invocation)")
    cli = subprocess.run(advertised["command"], cwd=authoring, capture_output=True, text=True, timeout=900)
    stdout_path = output / "cli-stdout.txt"
    stderr_path = output / "cli-stderr.txt"
    stdout_path.write_text(cli.stdout, encoding="utf-8")
    stderr_path.write_text(cli.stderr, encoding="utf-8")
    same_interpreter = Path(advertised["command"][0]).resolve() == Path(sys.executable).resolve()
    parsed = None
    try:
        parsed = json.loads(cli.stdout)
    except ValueError:
        pass
    add(checks, "candidate_check_cli_invoked_once_cleanly",
        cli.returncode == 0 and parsed is not None and same_interpreter,
        f"exit={cli.returncode} stdout_json={parsed is not None} same_interpreter={same_interpreter}")
    if parsed is None:
        raise RuntimeError("candidate check CLI printed no parsable result; "
                           f"exit={cli.returncode} stderr retained at {stderr_path}")
    returned = parsed
    if returned.get("status") != "passed" or "worker_result" not in returned:
        raise RuntimeError(f"candidate check did not complete an evaluate endpoint: "
                           f"status={returned.get('status')} error={returned.get('error')} "
                           f"(stdout retained at {stdout_path}, stderr at {stderr_path})")
    ident = returned["id"]
    records["candidate_receipt"] = str(run_dir / "jobs" / ident / "run" / "receipt.json")
    records["check_result"] = str(Path(returned["result_path"]))
    records["check_worker_result"] = str(Path(returned["worker_result"]))

    persisted = json.loads(Path(records["check_result"]).read_text())
    events = RunStore.open(run_dir).iter_events()
    started = [e for e in events if e.type == "PROJECT_CANDIDATE_CHECK_STARTED"]
    finished = [e for e in events if e.type == "PROJECT_CANDIDATE_CHECK_FINISHED"]
    agree = ({k: v for k, v in returned.items() if k != "result_path"} == persisted
             and len(finished) == 1 and finished[0].payload == persisted
             and returned["result_path"] == records["check_result"])
    add(checks, "cli_persisted_and_emitted_records_agree", agree,
        f"started={len(started)} finished={len(finished)}")

    worker_result = json.loads(Path(records["check_worker_result"]).read_text())
    candidate_receipt = json.loads(Path(records["candidate_receipt"]).read_text())
    add(checks, "candidate_receipt_matches_worker_result", candidate_receipt == worker_result,
        f"receipt={records['candidate_receipt']}")
    add(checks, "evaluate_endpoint_is_action_evaluate", endpoint_action(Path(records["candidate_receipt"]).parent) == "evaluate",
        f"action={endpoint_action(Path(records['candidate_receipt']).parent)}")

    row, worker_row = returned["ranks"][0], worker_result["ranks"][0]
    worker_result_body = worker_row.get("result") or {}
    rank_fields = ("rank", "status", "error", "exit_code", "framework_source", "binding")
    result_fields = ("valid", "checks", "coverage", "metrics", "samples", "metric_samples", "setup",
                     "math_policy_initial", "math_policy_final", "math_policy_unchanged")
    delivered_ok = (len(returned["ranks"]) == 1 and len(worker_result["ranks"]) == 1
                    and all(row.get(f) == worker_row.get(f) for f in rank_fields)
                    and all(row.get(f) == worker_result_body.get(f) for f in result_fields)
                    and "math_policy_final" in row and row["math_policy_final"] is None)
    add(checks, "rank_evidence_complete_and_unmodified", delivered_ok,
        f"rank_status={row.get('status')} exit={row.get('exit_code')} valid={row.get('valid')}")

    samples = worker_result_body.get("samples") or []
    metrics = worker_result_body.get("metrics") or {}
    samples_ok = (len(samples) == REPEATS and all(set(s) == SAMPLE_KEYS for s in samples)
                  and all(math.isfinite(float(v)) for s in samples for v in s.values())
                  and metrics.get("workload_ms") == statistics.median(s["workload_ms"] for s in samples)
                  and set(metrics) == SAMPLE_KEYS and worker_result_body.get("metric_samples") == {})
    add(checks, "clean_samples_and_median_metrics_complete", samples_ok,
        f"samples={len(samples)} metrics={sorted(metrics)}")

    checks_rows = worker_result_body.get("checks") or []
    quality_ok = ([c.get("continuous_step") for c in checks_rows] == list(range(CONTINUOUS_STEPS))
                  and all(c.get("passed") is True and c.get("compared_elements") == EXPECTED_ELEMENTS
                          and c.get("max_abs_error") == 0.0 for c in checks_rows)
                  and worker_result_body.get("math_policy_unchanged") is True
                  and isinstance(worker_result_body.get("math_policy_initial"), dict))
    add(checks, "quality_checks_exact_against_original_reference", quality_ok,
        f"checks={[c.get('passed') for c in checks_rows]}")

    coverage = (worker_result_body.get("coverage") or {}).get(ident) or {}
    counts = coverage.get("counts") or {}
    routes = coverage.get("candidate_declared_routes") or []
    route_ok = any(r.get("call") == target and r.get("route") == "identity.original_reference_passthrough"
                   and r.get("count") == CONTINUOUS_STEPS for r in routes)
    coverage_ok = (counts == {target: CONTINUOUS_STEPS} and coverage.get("fallbacks") == {}
                   and coverage.get("required") == [target]
                   and coverage.get("reference_invocations") == {target: CONTINUOUS_STEPS} and route_ok)
    add(checks, "reference_invocation_and_route_coverage", coverage_ok,
        f"counts={counts} reference_invocations={coverage.get('reference_invocations')} routes={routes}")

    setup = worker_result_body.get("setup") or []
    setup_ok = (len(setup) == 1 and setup[0].get("bundle") == ident
                and isinstance(setup[0].get("elapsed_ms"), (int, float)) and math.isfinite(setup[0]["elapsed_ms"])
                and setup[0].get("binding", {}).get("effective") == "direct"
                and setup[0].get("binding", {}).get("reason") == "no functional replacements")
    add(checks, "setup_math_policy_provenance_delivered", setup_ok and delivered_ok,
        f"setup_binding={setup[0].get('binding') if setup else None}")

    staged_ok = (returned.get("revision") and parent.id == returned.get("parent")
                 and json.loads((run_dir / "project" / "transactions" / f"{returned['revision']}.json").read_text())
                 .get("state") == "staged")
    frozen_ok = (frozen["request"] == sha(run_dir / "request.json")
                 and frozen["discovery"] == sha(run_dir / "discovery.json")
                 and frozen["prepared"] == sha(run_dir / "prepared.json")
                 and RevisionStore(RunStore.open(run_dir)).current().id == parent.id
                 and returned.get("artifacts", {}).get("candidate.py") == hashlib.sha256(candidate_bytes).hexdigest()
                 and returned.get("artifacts", {}).get("proposal.json") == sha(authoring / "proposal.json")
                 and Path(records["check_result"]).parent.joinpath("candidate.py").read_bytes() == candidate_bytes)
    add(checks, "frozen_state_unchanged_through_check", bool(staged_ok) and frozen_ok,
        f"current_unchanged={returned.get('current_unchanged')} staged={bool(staged_ok)}")

    staged_events = [e for e in events if e.type == "PROJECT_STAGED"]
    check_jobs = [p.name for p in jobs_dir.iterdir() if p.name.startswith("check-")]
    once_ok = (len(started) == 1 and len(finished) == 1 and len(staged_events) == 1
               and check_jobs == [ident] and started[0].payload.get("id") == ident)
    add(checks, "exactly_one_check_execute", once_ok, f"started={len(started)} staged={len(staged_events)} jobs={check_jobs}")

    record_ok = (returned.get("accepted") is False and returned.get("current_unchanged") is True
                 and returned.get("quality_valid") is True and returned.get("status") == "passed"
                 and returned.get("kind") == "candidate_authoring_check"
                 and returned.get("interpretation") == CHECK_INTERPRETATION
                 and returned.get("parameters") == {} and returned.get("execution", {}).get("failure") is None)
    add(checks, "accepted_stays_false_unpaired_evidence", record_ok,
        f"accepted={returned.get('accepted')} quality_valid={returned.get('quality_valid')} status={returned.get('status')}")

    sources = {source_identity["sha256"], controls["ranks"][0].get("framework_source", {}).get("sha256"),
               json.loads(Path(records["discovery_receipt"]).read_text())["ranks"][0].get("framework_source", {}).get("sha256"),
               worker_row.get("framework_source", {}).get("sha256")}
    add(checks, "single_framework_source_across_endpoints", sources == {source_identity["sha256"]},
        f"distinct_sources={len(sources)}")

    records_ok = all(Path(path).is_file() and Path(path).resolve().is_relative_to(output.resolve())
                     for path in records.values()) and len(records) == 5
    add(checks, "records_are_five_actual_files_in_output", records_ok, f"records={sorted(records)}")

    return {"cli": {"command": advertised["command"], "cwd": str(authoring), "exit_code": cli.returncode,
                    "stdout_path": str(stdout_path), "stderr_path": str(stderr_path),
                    "stdout_bytes": len(cli.stdout.encode()), "stderr_bytes": len(cli.stderr.encode())},
            "fixture": {"seed": SEED, "warmups": WARMUPS, "repeats": REPEATS, "continuous_steps": CONTINUOUS_STEPS,
                        "worker_timeout_s": WORKER_TIMEOUT_S, "devices": [], "distributed_backend": None,
                        "endpoint_order": ["controls", "profile", "evaluate via advertised candidate-check CLI"],
                        "identity_target": target, "parent_revision": parent.id, "check_id": ident}}


if __name__ == "__main__":
    raise SystemExit(main())
