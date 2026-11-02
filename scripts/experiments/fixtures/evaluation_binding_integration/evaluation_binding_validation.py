"""Focused integration regression of the real project evaluator (ordinary C3 path).

Runs inside the framework's leased two-rank NCCL worker job. The entry calls the
real kernel_optimizer.project.evaluation.worker_entry, with its unmodified
mechanics, once per stage for original controls and then for identity-bound
evaluate: stage "legacy" and stage "scoped", each with its own output/reference
directory and the same full semantic task. The worker keeps ownership of the
default process group, the current device and its final destruction; this entry
only verifies the group is still usable after the evaluator returns.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
WIDTH = 6
RANDINT_HIGH = 50
ATOL = 0.0
RTOL = 0.0
STAGES = ("legacy", "scoped")


def _elements_per_step(world: int) -> int:
    return WIDTH * (3 + world) + 3
STATE_LIMIT_BYTES = 64 * 1024 * 1024


def _expected_observation(seed: int, rank: int, world: int, step: int) -> dict:
    import torch

    def draw(key: int):
        generator = torch.Generator("cpu").manual_seed(key)
        return torch.randint(0, RANDINT_HIGH, (WIDTH,), generator=generator).to(torch.float32)

    local = draw(seed * 1000 + step * 10 + rank)
    partner = draw(seed + 7919 * (rank + 1))
    shifted = local + partner
    reduced = torch.zeros(WIDTH, dtype=torch.float32)
    gathered = []
    for peer in range(world):
        peer_local = draw(seed * 1000 + step * 10 + peer)
        peer_partner = draw(seed + 7919 * (peer + 1))
        reduced = reduced + (peer_local + peer_partner)
        gathered.append(peer_local.tolist())
    return {"step": step, "rank": rank, "local": local.tolist(), "shifted": shifted.tolist(),
            "reduced": reduced.tolist(), "gathered": gathered, "checksum": float(reduced.sum())}


def _values(value):
    import torch

    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    return value


def _compare_observation(actual: dict, expected: dict) -> dict:
    compared, mismatches, worst = 0, 0, 0.0

    def walk(a, b):
        nonlocal compared, mismatches, worst
        if isinstance(b, list):
            if not isinstance(a, list) or len(a) != len(b):
                mismatches += 1
                return
            for x, y in zip(a, b):
                walk(x, y)
            return
        if isinstance(b, bool) or not isinstance(b, (int, float)):
            compared += 1
            if a != b:
                mismatches += 1
            return
        compared += 1
        if isinstance(a, bool) or not isinstance(a, (int, float)):
            mismatches += 1
            return
        difference = abs(float(a) - float(b))
        worst = max(worst, difference)
        if difference != 0.0:
            mismatches += 1

    for key in ("local", "shifted", "reduced", "gathered"):
        walk(_values(actual[key]), expected[key])
    walk(float(_values(actual["checksum"])), expected["checksum"])
    walk(int(actual["step"]), expected["step"])
    walk(int(actual["rank"]), expected["rank"])
    return {"compared": compared, "mismatches": mismatches, "max_abs_error": worst}


def run(context: dict) -> dict:
    import torch
    import torch.distributed as dist
    from kernel_optimizer.project.discovery import tensor_description
    from kernel_optimizer.project.evaluation import worker_entry
    from kernel_optimizer.project.reference_store import load_reference
    from kernel_optimizer.runtime.execution import write_json

    parameters = context["parameters"]
    seed = int(parameters["seed"])
    warmups = int(parameters["warmups"])
    repeats = int(parameters["repeats"])
    continuous = int(parameters["continuous_steps"])
    rank = int(context["rank"])
    world = int(context["world_size"])
    device = context["device"]
    elements_per_step = _elements_per_step(world)
    backend_before = dist.get_backend() if dist.is_initialized() else None
    if backend_before is None:
        raise RuntimeError("entry requires the worker's initialized default process group")

    root = Path(context["output"]) / "evaluation-binding-validation"
    root.mkdir(parents=True, exist_ok=True)
    adapter_path = HERE / "adapter.py"
    identity_path = HERE / "identity.py"

    probe = torch.zeros(WIDTH, device=device)
    functional_signature = {"args": tensor_description((probe, probe)), "kwargs": tensor_description({})}
    module_signature = {"args": tensor_description((probe,)), "kwargs": tensor_description({})}
    site_parent = hashlib.sha256(b"net|run").hexdigest()[:24]
    specs = [
        {"id": "project.invoke", "kind": "project", "target": "project.invoke", "phase": "run"},
        {"id": "net.forward", "kind": "module", "target": "net", "phase": "run",
         "signatures": [module_signature]},
        {"id": "aten.add.local_partner", "kind": "functional", "target": "aten.add.Tensor",
         "phase": "run", "site_parent": site_parent, "signatures": [functional_signature]},
    ]
    expected_calls = [spec["id"] for spec in specs]

    tests: list[dict] = []

    def check(name: str, condition, assertion: str, observed) -> None:
        entry = {"name": name, "passed": bool(condition), "assertion": assertion, "observed": observed}
        tests.append(entry)
        if not entry["passed"]:
            raise AssertionError(f"{name}: {assertion} (observed: {observed})")

    coverage = {"fixture": {"adapter": str(adapter_path), "identity_bundle": str(identity_path),
                            "stages": list(STAGES), "seed": seed, "warmups": warmups,
                            "repeats": repeats, "continuous_steps": continuous,
                            "expected_calls": expected_calls, "world_size": world,
                            "elements_per_step": elements_per_step,
                            "quality": {"atol": ATOL, "rtol": RTOL}}}

    stage_reports: dict[str, dict] = {}
    for stage in STAGES:
        stage_dir = root / f"stage-{stage}"
        stage_dir.mkdir(parents=True, exist_ok=True)
        request = {"quality": {"atol": ATOL, "rtol": RTOL},
                   "objective": {"name": "framework.elapsed_ms"},
                   "continuous_steps": continuous, "warmup": warmups, "repeats": repeats,
                   "measurement_lifetime": "invocation"}

        controls_context = dict(context, output=str(stage_dir), parameters={
            "action": "controls", "adapter": str(adapter_path), "reference_dir": str(stage_dir),
            "request": {**request, "fixture": {
                "seed": seed,
                "record_path": str(stage_dir / f"observations-controls-rank-{rank}.jsonl")}}})
        controls = worker_entry(controls_context)
        write_json(stage_dir / f"controls-result-rank-{rank}.json", controls)

        check(f"{stage}.controls.valid", controls.get("valid") is True,
              "real evaluator controls action reports valid on this rank",
              {"failure": controls.get("failure"), "reference": controls.get("reference"),
               "models": controls.get("models"), "math_policy_initial": controls.get("math_policy_initial")})
        reset_checks = controls["controls"]["reset"]
        check(f"{stage}.controls.reset_replay",
              len(reset_checks) == continuous and all(item["passed"] for item in reset_checks),
              "every continuous step replays identically from the saved reference after reset",
              [{"continuous_entry": index, **item} for index, item in enumerate(reset_checks)])
        check(f"{stage}.controls.identity_forwarding",
              controls["controls"]["identity"]["passed"] and controls["controls"]["identity_covered"],
              "evaluator identity wrapper forwards adapter.run and matches the reference",
              {"identity": controls["controls"]["identity"],
               "identity_covered": controls["controls"]["identity_covered"]})
        check(f"{stage}.controls.corrupted_output_rejected",
              controls["controls"]["wrong_output_rejected"] is True,
              "evaluator negative control rejects a corrupted observation",
              {"wrong_output_rejected": controls["controls"]["wrong_output_rejected"]})
        check(f"{stage}.controls.missing_coverage_rejected",
              controls["controls"]["missing_coverage_rejected"] is True,
              "evaluator negative control rejects an uncovered substitution",
              {"missing_coverage_rejected": controls["controls"]["missing_coverage_rejected"]})
        check(f"{stage}.controls.timing_samples",
              len(controls["samples"]) == repeats and all(
                  set(sample) == set(controls["samples"][0]) for sample in controls["samples"]),
              "controls retain the full schema-stable timing sample set from the real evaluator",
              {"samples": controls["samples"], "metrics": controls["metrics"],
               "metric_samples": controls["metric_samples"], "diagnostics": controls["diagnostics"]})

        bundle = {"id": f"identity-{stage}", "file": str(identity_path), "parameters": {},
                  "expected_calls": list(expected_calls), "specs": [dict(spec) for spec in specs]}
        evaluate_context = dict(context, output=str(stage_dir), parameters={
            "action": "evaluate", "adapter": str(adapter_path), "reference_dir": str(stage_dir),
            "bundles": [bundle],
            "request": {**request, "binding_backend": stage, "fixture": {
                "seed": seed,
                "record_path": str(stage_dir / f"observations-evaluate-rank-{rank}.jsonl")}}})
        evaluation = worker_entry(evaluate_context)
        write_json(stage_dir / f"evaluate-result-rank-{rank}.json", evaluation)

        check(f"{stage}.evaluate.valid", evaluation.get("valid") is True,
              "real evaluator identity-bound evaluate action reports valid on this rank",
              {"failure": evaluation.get("failure"),
               "bundle_hashes": evaluation.get("bundle_hashes")})
        quality_checks = evaluation["checks"]
        check(f"{stage}.evaluate.quality",
              len(quality_checks) == continuous and all(
                  item["passed"] and item["compared_elements"] == elements_per_step
                  and item["max_abs_error"] == 0.0 for item in quality_checks),
              "every continuous step of the bound evaluation passes the evaluator quality "
              "comparator over the complete observation",
              list(quality_checks))
        bundle_coverage = evaluation["coverage"][f"identity-{stage}"]
        counts = bundle_coverage["counts"]
        routes = bundle_coverage["candidate_declared_routes"]
        check(f"{stage}.evaluate.coverage",
              set(expected_calls) <= set(counts) and all(counts[site] > 0 for site in expected_calls)
              and not bundle_coverage["fallbacks"]
              and any(item["count"] > 0 for item in routes),
              "all declared identity sites are actually invoked with no fallbacks and declared "
              "route telemetry is recorded",
              {"counts": dict(counts), "fallbacks": dict(bundle_coverage["fallbacks"]),
               "required": bundle_coverage["required"], "routes": routes,
               "reference_invocations": bundle_coverage["reference_invocations"],
               "interpretation": bundle_coverage["interpretation"]})
        plan = evaluation["setup"][0]["binding"]
        check(f"{stage}.evaluate.backend_effective",
              plan["requested"] == stage and plan["effective"] == stage
              and (stage == "legacy" or plan["functional_sites"] >= 1),
              "the evaluator-reported effective binding backend equals the requested backend "
              "(scoped coverage uses the scoped path) and is reported verbatim, not relabeled",
              dict(plan))
        check(f"{stage}.evaluate.math_policy",
              evaluation["math_policy_unchanged"] is True,
              "the evaluator observes the math precision policy unchanged across the bound run",
              {"initial": evaluation["math_policy_initial"],
               "unchanged": evaluation["math_policy_unchanged"]})
        check(f"{stage}.evaluate.setup_records",
              len(evaluation["setup"]) == 1 and evaluation["setup"][0]["bundle"] == f"identity-{stage}",
              "the evaluator's binding setup record for this stage is retained",
              evaluation["setup"])
        check(f"{stage}.evaluate.timing_samples",
              len(evaluation["samples"]) == repeats,
              "bound evaluation retains the full timing sample set and metric medians "
              "(fixture execution records only, no performance acceptance)",
              {"samples": evaluation["samples"], "metrics": evaluation["metrics"],
               "metric_samples": evaluation["metric_samples"], "diagnostics": evaluation["diagnostics"]})

        reference_path = stage_dir / f"reference-rank-{rank}.pt"
        reference = load_reference(reference_path)
        reference_rows, worst_reference, reference_elements, reference_mismatches = [], 0.0, 0, 0
        for step in range(1, continuous + 1):
            expected = _expected_observation(seed, rank, world, step)
            actual = reference[step - 1]
            outcome = _compare_observation(actual, expected)
            reference_elements += outcome["compared"]
            reference_mismatches += outcome["mismatches"]
            worst_reference = max(worst_reference, outcome["max_abs_error"])
            reference_rows.append({"step": step, "expected": expected,
                                   "actual": {key: _values(actual[key]) for key in actual},
                                   **outcome})
        check(f"{stage}.reference_matches_math_expectation",
              reference_mismatches == 0 and worst_reference == 0.0
              and reference_elements == elements_per_step * continuous,
              "the independently calculated mathematical expectation (both ranks) matches the "
              "evaluator-recorded reference exactly on every element of every continuous step",
              {"path": str(reference_path), "rows": reference_rows,
               "max_abs_error": worst_reference, "compared_elements": reference_elements})

        record_path = stage_dir / f"observations-evaluate-rank-{rank}.jsonl"
        entries = [json.loads(line) for line in record_path.read_text(
            encoding="utf-8").splitlines() if line.strip()]
        observation_rows, worst_observation, observation_elements, observation_mismatches = [], 0.0, 0, 0
        tensor_state_bytes = 0
        for index, entry in enumerate(entries, start=1):
            expected = _expected_observation(seed, rank, world, int(entry["step"]))
            outcome = _compare_observation(entry, expected)
            observation_elements += outcome["compared"]
            observation_mismatches += outcome["mismatches"]
            worst_observation = max(worst_observation, outcome["max_abs_error"])
            tensor_state_bytes = max(tensor_state_bytes, int(entry["tensor_state_bytes"]))
            observation_rows.append({"step": int(entry["step"]), "phase": entry["phase"],
                                     "expected": expected,
                                     "actual": {key: entry[key] for key in
                                                ("step", "rank", "local", "shifted", "reduced",
                                                 "gathered", "checksum")},
                                     **outcome})
        check(f"{stage}.evaluate_observations_match_math_expectation",
              len(entries) == continuous and observation_mismatches == 0
              and worst_observation == 0.0
              and observation_elements == elements_per_step * continuous,
              "the live observations of the identity-bound evaluation across both continuous "
              "steps match the independently calculated expectation on every element",
              {"path": str(record_path), "rows": observation_rows,
               "max_abs_error": worst_observation, "compared_elements": observation_elements})

        stage_reports[stage] = {
            "controls": {"valid": controls.get("valid"),
                         "reset_checks": [{"passed": item["passed"],
                                           "compared_elements": item["compared_elements"],
                                           "max_abs_error": item["max_abs_error"]}
                                          for item in reset_checks],
                         "identity": controls["controls"]["identity"],
                         "identity_covered": controls["controls"]["identity_covered"],
                         "wrong_output_rejected": controls["controls"]["wrong_output_rejected"],
                         "missing_coverage_rejected": controls["controls"]["missing_coverage_rejected"],
                         "samples": len(controls["samples"])},
            "evaluate": {"valid": evaluation.get("valid"),
                         "backend_execution_plan": plan,
                         "coverage": {"counts": dict(counts),
                                      "fallbacks": dict(bundle_coverage["fallbacks"]),
                                      "required": bundle_coverage["required"],
                                      "routes": routes,
                                      "reference_invocations": bundle_coverage["reference_invocations"]},
                         "checks": [{"continuous_step": item["continuous_step"], "passed": item["passed"],
                                     "compared_elements": item["compared_elements"],
                                     "max_abs_error": item["max_abs_error"]} for item in quality_checks],
                         "math_policy_unchanged": evaluation["math_policy_unchanged"],
                         "samples": len(evaluation["samples"]),
                         "setup_ms": evaluation["setup"][0]["elapsed_ms"]},
            "reference_expectation": {"path": str(reference_path),
                                      "max_abs_error": worst_reference,
                                      "compared_elements": reference_elements},
            "evaluate_observation_expectation": {"path": str(record_path),
                                                 "max_abs_error": worst_observation,
                                                 "compared_elements": observation_elements},
            "tensor_state_bytes": tensor_state_bytes,
            "directories": {"stage": str(stage_dir),
                            "reference": str(reference_path),
                            "evaluate_observations": str(record_path),
                            "controls_result": str(stage_dir / f"controls-result-rank-{rank}.json"),
                            "evaluate_result": str(stage_dir / f"evaluate-result-rank-{rank}.json")}}

    check("stage_directories_distinct",
          stage_reports["legacy"]["directories"]["stage"] != stage_reports["scoped"]["directories"]["stage"]
          and stage_reports["legacy"]["directories"]["reference"] != stage_reports["scoped"]["directories"]["reference"],
          "legacy and scoped integration stages use distinct output/reference directories",
          {"legacy": stage_reports["legacy"]["directories"], "scoped": stage_reports["scoped"]["directories"]})

    check("adapter.tensor_state_small",
          0 < tensor_state_bytes < STATE_LIMIT_BYTES,
          "fixture tensor state per rank stays well below 64 MiB",
          {"tensor_state_bytes": tensor_state_bytes, "limit_bytes": STATE_LIMIT_BYTES,
           "per_stage_bytes": {stage: stage_reports[stage]["tensor_state_bytes"] for stage in STAGES}})

    probe_value = torch.full((1,), float(world), dtype=torch.float32, device=device)
    dist.all_reduce(probe_value, op=dist.ReduceOp.SUM)
    dist.barrier()
    group_usable = (dist.is_initialized() and dist.get_world_size() == world
                    and dist.get_backend() == backend_before
                    and float(probe_value.item()) == float(world * world))
    check("distributed.group_usable_after_evaluator", group_usable,
          "the worker's default process group still accepts collectives after evaluator return, "
          "with its backend unchanged and without this entry destroying it",
          {"backend_before": backend_before, "backend_after": dist.get_backend(),
           "world_size": dist.get_world_size(), "all_reduce_result": float(probe_value.item()),
           "barrier_completed": True})

    coverage["legacy"] = stage_reports["legacy"]
    coverage["scoped"] = stage_reports["scoped"]
    coverage["distributed"] = {"backend": dist.get_backend(), "world_size": dist.get_world_size(),
                               "post_evaluator_collective": float(probe_value.item()),
                               "post_evaluator_barrier": True}

    limitations = [
        "Fixture execution records only: every timing, memory and route metric from the real "
        "evaluator is diagnostic evidence of this integration run, not performance acceptance.",
        "One synthetic generic Torch fixture (integer-valued float32 tensors) on two ranks; no "
        "real workload, optimizer, pretrained model or output cache is involved.",
        "No CUDA Graph capture was executed or required; nothing here settles any combined "
        "CUDA Graph and collective behavior.",
        "Scoped-backend evidence covers exactly this module-bounded aten.add.Tensor site; other "
        "operators, signatures and unscoped sites were not enumerated.",
        "No fault injection, multi-threading, stream/event, concurrency or model-lifetime "
        "behavior is claimed.",
        "Exact element equality relies on small integer-valued float32 arithmetic; this is not a "
        "general numerical-accuracy statement.",
    ]

    payload = {"rank": rank, "tests": tests}
    gathered = [None] * world
    dist.all_gather_object(gathered, payload)

    if rank == 0:
        summary = (
            f"Executable integration regression of the real kernel_optimizer.project.evaluation."
            f"worker_entry on a leased two-rank {dist.get_backend()} worker: for each of the "
            f"{' and '.join(STAGES)} stages, original controls (reset replay, identity forwarding, "
            f"corrupted-output and missing-coverage negative controls) ran before an identity-bound "
            f"evaluate action over the same semantic task, with quality, expected-site coverage, "
            f"route telemetry, math policy, setup records and timing samples retained. "
            f"{len(tests)} named assertions passed on rank {rank}; every observation element "
            f"matched an independently calculated two-rank expectation exactly.")
        coverage_text = (
            f"Measured evidence: legacy and scoped evaluate actions both valid with effective "
            f"backends {stage_reports['legacy']['evaluate']['backend_execution_plan']['effective']} "
            f"and {stage_reports['scoped']['evaluate']['backend_execution_plan']['effective']} as "
            f"reported by the evaluator; identity site counts "
            f"{stage_reports['scoped']['evaluate']['coverage']['counts']}; quality compared "
            f"{stage_reports['scoped']['reference_expectation']['compared_elements']} elements per "
            f"stage across {continuous} continuous steps with max_abs_error 0.0; the worker "
            f"process group remained usable after evaluator return.")
        limitations_text = " ".join(limitations)
        write_json(Path(context.get("validation_path", HERE / "validation.json")), {
            "status": "passed", "summary": summary, "coverage": coverage_text,
            "limitations": limitations_text,
            "rationale": {"contract_note": "summary, coverage and limitations are nonempty "
                                          "strings per the output contract; itemized detail "
                                          "lives here and in the per-rank result files.",
                          "limitations": limitations},
            "stages": stage_reports,
            "coverage_detail": coverage, "ranks": gathered})

    return {"status": "passed", "tests": tests, "coverage": coverage, "limitations": limitations}
