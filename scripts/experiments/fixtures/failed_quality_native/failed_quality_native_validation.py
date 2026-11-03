"""Native two-rank fixture: cross-rank failed-quality evidence retention.

Inside the framework's single two-rank NCCL endpoint (default process group
owned by the worker), this entry calls the real production
``kernel_optimizer.project.evaluation.worker_entry`` exactly twice per rank:
the full original controls action first, then a deliberately failed evaluate
action in a different output directory that borrows the fresh controls
reference. It then asserts, from real artifacts only: complete CUDA
failed-observation retention per continuous step, exact pairing of production
comparison payloads with artifact records, one-rank local failure plus
both-rank invalid consensus, byte-immutability of the borrowed controls
directory, and rank-owned placement of every new failure artifact.
"""
from __future__ import annotations

import copy
from collections import Counter
import hashlib
import json
from pathlib import Path

import torch
import torch.distributed as dist

from kernel_optimizer.project.evaluation import FAILED_OBSERVATION_FORMAT, worker_entry
from kernel_optimizer.project.reference_store import load_reference
from kernel_optimizer.runtime.execution import write_json

ENTRY_DIR = Path(__file__).resolve().parent
ADAPTER_PATH = ENTRY_DIR / "adapter.py"
TASK_PATH = ENTRY_DIR / "inputs" / "task.json"
DEVIATION = 0.5
DEVIATION_FIELD = "output.derived.quarters"
MIB = 1024 * 1024


def local_contribution(rank: int, step: int) -> int:
    return 3 * (rank + 1) + 2 * step


def reduced_total(step: int, world_size: int) -> int:
    return sum(local_contribution(rank, step) for rank in range(world_size))


def gathered_values(step: int, world_size: int) -> list:
    return [local_contribution(rank, step) for rank in range(world_size)]


def buffer_value(step: int, world_size: int) -> float:
    return float(sum(reduced_total(index, world_size) for index in range(1, step + 1)))


def expected_tree(rank: int, step: int, bias: float, world_size: int) -> dict:
    total = reduced_total(step, world_size)
    return {
        "rank": rank,
        "step": step,
        "reduced": torch.tensor([total], dtype=torch.int64),
        "gathered": torch.tensor(gathered_values(step, world_size), dtype=torch.int64),
        "buffer": torch.full((4,), buffer_value(step, world_size), dtype=torch.float32),
        "derived": {
            "quarters": torch.tensor([total * 0.25 + bias, step * 0.5], dtype=torch.float32),
            "tokens": torch.tensor([step, rank + step, total], dtype=torch.int64),
            "mask": torch.tensor([step % 2 == 1, rank == world_size - 1], dtype=torch.bool),
            "label": f"rank-{rank}-step-{step}",
            "cycle": ("pair", 2 * step, [0.5, -1.5], None),
        },
    }


def tree_mismatch(actual, expected, path: str = "output"):
    if isinstance(expected, torch.Tensor):
        if not isinstance(actual, torch.Tensor):
            return f"{path}: expected tensor, got {type(actual).__name__}"
        if actual.dtype != expected.dtype:
            return f"{path}: dtype {actual.dtype} != {expected.dtype}"
        if tuple(actual.shape) != tuple(expected.shape):
            return f"{path}: shape {tuple(actual.shape)} != {tuple(expected.shape)}"
        if not torch.equal(actual, expected):
            return f"{path}: elements differ"
        return None
    if isinstance(expected, dict):
        if type(actual) is not dict:
            return f"{path}: expected dict, got {type(actual).__name__}"
        if list(actual) != list(expected):
            return f"{path}: keys {list(actual)} != {list(expected)}"
        for key in expected:
            found = tree_mismatch(actual[key], expected[key], f"{path}.{key}")
            if found:
                return found
        return None
    if isinstance(expected, tuple):
        if type(actual) is not tuple or len(actual) != len(expected):
            return f"{path}: tuple structure differs"
        for index, (item, reference) in enumerate(zip(actual, expected)):
            found = tree_mismatch(item, reference, f"{path}[{index}]")
            if found:
                return found
        return None
    if isinstance(expected, list):
        if type(actual) is not list or len(actual) != len(expected):
            return f"{path}: list structure differs"
        for index, (item, reference) in enumerate(zip(actual, expected)):
            found = tree_mismatch(item, reference, f"{path}[{index}]")
            if found:
                return found
        return None
    if type(actual) is not type(expected) or actual != expected:
        return f"{path}: scalar {actual!r} != {expected!r}"
    return None


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def dir_snapshot(root: Path) -> dict:
    snapshot = {}
    if not root.exists():
        return snapshot
    for item in sorted(root.rglob("*")):
        relative = str(item.relative_to(root))
        if item.is_dir():
            snapshot[relative] = {"directory": True}
        elif item.is_file():
            snapshot[relative] = {"bytes": item.stat().st_size, "sha256": file_sha256(item)}
    return snapshot


def dir_names(root: Path) -> list:
    return sorted(str(item.relative_to(root)) for item in root.iterdir()) if root.exists() else []


def read_adapter_log(directory: Path, rank: int):
    try:
        return json.loads((directory / f"adapter-log-rank-{rank}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def run(context: dict) -> dict:
    rank = int(context["rank"])
    world = int(context["world_size"])
    device = context["device"]
    outer = Path(context["output"])
    tests: list = []

    def record(name, passed, detail):
        tests.append({"name": name, "passed": bool(passed), "detail": str(detail)})
        return bool(passed)

    task = json.loads(TASK_PATH.read_text(encoding="utf-8"))
    facts = task["parameters"]
    seed, warmups, repeats, steps = facts["seed"], facts["warmups"], facts["repeats"], facts["continuous_steps"]
    deviate_rank = world - 1
    record("task_facts_match_endpoint",
           task.get("world_size") == world and context["parameters"] == facts and str(device).startswith("cuda"),
           f"task world_size={task.get('world_size')} endpoint world_size={world}, "
           f"parameters_equal={context['parameters'] == facts}, device={device}, seed={seed}, "
           f"warmup={warmups}, repeats={repeats}, continuous_steps={steps}")
    torch.manual_seed(seed)

    request = {"quality": {"atol": 0, "rtol": 0}, "objective": {"name": "elapsed_ms"}, "seed": seed,
               "warmup": warmups, "repeats": repeats, "continuous_steps": steps}
    controls_dir = outer / f"controls-rank-{rank}"
    evaluate_dir = outer / f"evaluate-rank-{rank}"
    controls_dir.mkdir(parents=True, exist_ok=True)
    evaluate_dir.mkdir(parents=True, exist_ok=True)
    controls_reference_path = controls_dir / f"reference-rank-{rank}.pt"

    outer_before = dir_names(outer)
    controls_before = dir_snapshot(controls_dir)
    evaluate_before = dir_snapshot(evaluate_dir)

    controls_context = {"rank": rank, "world_size": world, "device": device, "output": str(controls_dir),
                        "parameters": {"adapter": str(ADAPTER_PATH), "request": copy.deepcopy(request),
                                       "action": "controls"}}
    controls_frozen = copy.deepcopy(controls_context)
    controls_result = worker_entry(controls_context)
    controls_context_intact = controls_context == controls_frozen
    write_json(outer / f"controls-result-rank-{rank}.json", controls_result)
    write_json(outer / f"controls-request-rank-{rank}.json", controls_context["parameters"]["request"])
    write_json(outer / f"controls-context-rank-{rank}.json", controls_context)
    controls_after_a = dir_snapshot(controls_dir)
    outer_after_controls = dir_names(outer)

    controls_valid = isinstance(controls_result, dict) and controls_result.get("valid") is True
    record("controls_result_valid", controls_valid,
           f"production controls worker_entry valid={controls_result.get('valid') if isinstance(controls_result, dict) else 'unknown'}, "
           f"failure={controls_result.get('failure') if isinstance(controls_result, dict) else 'unknown'}")
    gates = controls_result.get("controls", {}) if isinstance(controls_result, dict) else {}
    reset_ok = bool(gates.get("reset")) and all(check.get("passed") for check in gates.get("reset", []))
    identity_ok = isinstance(gates.get("identity"), dict) and gates["identity"].get("passed") is True
    gates_ok = (reset_ok and identity_ok and gates.get("identity_covered") is True
                and gates.get("wrong_output_rejected") is True and gates.get("missing_coverage_rejected") is True)
    record("controls_original_gates_pass", gates_ok,
           f"reset={reset_ok} identity={identity_ok} identity_covered={gates.get('identity_covered')} "
           f"wrong_output_rejected={gates.get('wrong_output_rejected')} "
           f"missing_coverage_rejected={gates.get('missing_coverage_rejected')} tolerance=0/0")

    reference = None
    reference_load_error = None
    if controls_reference_path.is_file():
        try:
            reference = load_reference(controls_reference_path)
        except Exception as exc:
            reference_load_error = f"load_reference failed: {type(exc).__name__}: {exc}"
    else:
        reference_load_error = "reference artifact missing after controls"
    reference_ok = isinstance(reference, list) and len(reference) == steps
    if reference_ok:
        mismatches = [tree_mismatch(reference[index], expected_tree(rank, index + 1, 0.0, world))
                      for index in range(steps)]
        buffers_distinct = len({float(reference[index]["buffer"][0]) for index in range(steps)}) == steps
        record("controls_reference_matches_independent_math", all(m is None for m in mismatches) and buffers_distinct,
               f"steps verified against closed-form math={[m is None for m in mismatches]}, "
               f"per-step buffer values={[float(reference[index]['buffer'][0]) for index in range(steps)]}, "
               f"distinct_per_step={buffers_distinct}")
    else:
        record("controls_reference_complete", False,
               reference_load_error
               or f"reference artifact list length={len(reference) if isinstance(reference, list) else 'unknown'}")

    gate = torch.tensor([int(controls_valid)], dtype=torch.int64, device=device)
    dist.all_reduce(gate, op=dist.ReduceOp.MIN)
    controls_gate = bool(gate.item())
    record("controls_consensus_gate", controls_gate,
           f"all_reduce MIN of per-rank controls validity={controls_gate}; evaluate proceeds only when every rank's controls were valid")

    evaluate_result = None
    evaluate_context = {"rank": rank, "world_size": world, "device": device, "output": str(evaluate_dir),
                        "parameters": {"adapter": str(ADAPTER_PATH), "request": copy.deepcopy(request),
                                       "action": "evaluate", "reference_dir": str(controls_dir),
                                       "deviate_rank": deviate_rank, "deviation": DEVIATION}}
    if controls_gate:
        evaluate_frozen = copy.deepcopy(evaluate_context)
        evaluate_result = worker_entry(evaluate_context)
        record("call_contexts_unchanged_by_worker_entry",
               controls_context_intact and evaluate_context == evaluate_frozen,
               f"controls context mutated={not controls_context_intact}, "
               f"evaluate context mutated={evaluate_context != evaluate_frozen}")
        write_json(outer / f"evaluate-result-rank-{rank}.json", evaluate_result)
        write_json(outer / f"evaluate-request-rank-{rank}.json", evaluate_context["parameters"]["request"])
        write_json(outer / f"evaluate-context-rank-{rank}.json", evaluate_context)
    evaluate_after = dir_snapshot(evaluate_dir)
    controls_after_b = dir_snapshot(controls_dir)

    exchange = None
    backend = dist.get_backend() if dist.is_initialized() else "uninitialized"
    if evaluate_result is not None:
        checks = evaluate_result.get("checks", [])
        local_pass = int(bool(checks) and all(check.get("passed") for check in checks))
        flags = torch.tensor([local_pass, int(evaluate_result.get("valid") is True)], dtype=torch.int64, device=device)
        dist.all_reduce(flags, op=dist.ReduceOp.SUM)
        exchange = {"sum_local_checks_passed": int(flags[0].item()), "sum_overall_valid": int(flags[1].item())}
    dist.barrier()
    outer_after = dir_names(outer)

    controls_log = read_adapter_log(controls_dir, rank)
    evaluate_log = read_adapter_log(evaluate_dir, rank)
    controls_counts = Counter(event["event"] for event in controls_log) if controls_log is not None else {}
    evaluate_counts = Counter(event["event"] for event in evaluate_log) if evaluate_log is not None else {}
    expected_controls_counts = {"prepare": 1, "reset": 4 + warmups + repeats,
                                "run": 2 * steps + 2 + warmups + repeats, "observe": 2 * steps + 2,
                                "set_mode": 2, "metrics": 2 * steps + 2 + warmups + repeats}
    expected_evaluate_counts = {"prepare": 1, "reset": 1, "run": steps, "observe": steps,
                                "set_mode": 1, "metrics": steps}
    record("adapter_call_counts_match_real_phase_flow",
           dict(controls_counts) == expected_controls_counts and dict(evaluate_counts) == expected_evaluate_counts,
           f"controls counts={dict(controls_counts)} expected={expected_controls_counts}; "
           f"evaluate counts={dict(evaluate_counts)} expected={expected_evaluate_counts}")

    controls_runs = [event for event in (controls_log or []) if event.get("event") == "run"]
    evaluate_runs = [event for event in (evaluate_log or []) if event.get("event") == "run"]
    controls_math_ok = all(event.get("reduced") == reduced_total(event["step"], world)
                           and event.get("gathered") == gathered_values(event["step"], world)
                           and event.get("local") == local_contribution(rank, event["step"])
                           for event in controls_runs)
    evaluate_math_ok = all(event.get("reduced") == reduced_total(event["step"], world)
                           and event.get("gathered") == gathered_values(event["step"], world)
                           and event.get("local") == local_contribution(rank, event["step"])
                           and event.get("bias") == (DEVIATION if rank == deviate_rank else 0.0)
                           for event in evaluate_runs)
    quality_runs = sum(1 for event in controls_runs if event.get("mode") == "quality")
    measure_runs = sum(1 for event in controls_runs if event.get("mode") == "measure")
    record("collectives_real_rank_and_step_dependent",
           controls_math_ok and evaluate_math_ok and quality_runs == 2 * steps + 2
           and measure_runs == warmups + repeats and len(evaluate_runs) == steps,
           f"collective results match closed-form math for every run event "
           f"(controls {len(controls_runs)} runs: quality={quality_runs}, measure={measure_runs}; "
           f"evaluate {len(evaluate_runs)} runs); per-step reduced="
           f"{[reduced_total(step, world) for step in range(1, steps + 1)]}, "
           f"gathered={[gathered_values(step, world) for step in range(1, steps + 1)]}")

    observe_events = ([event for event in (controls_log or []) if event.get("event") == "observe"]
                      + [event for event in (evaluate_log or []) if event.get("event") == "observe"])
    controls_observes = [event for event in (controls_log or []) if event.get("event") == "observe"]
    evaluate_observes = [event for event in (evaluate_log or []) if event.get("event") == "observe"]
    record("quality_observes_returned_cuda_tensors_with_reused_persistent_buffer",
           bool(observe_events) and all(event.get("all_cuda") for event in observe_events)
           and len({event.get("buffer_ptr") for event in controls_observes}) == 1
           and len({event.get("buffer_ptr") for event in evaluate_observes}) == 1
           and len(controls_observes) == 2 * steps + 2 and len(evaluate_observes) == steps,
           f"observe events={len(observe_events)} all_cuda="
           f"{all(event.get('all_cuda') for event in observe_events)}, persistent buffer storage ids: "
           f"controls={ {event.get('buffer_ptr') for event in controls_observes} }, "
           f"evaluate={ {event.get('buffer_ptr') for event in evaluate_observes} }")

    if evaluate_result is not None:
        checks = evaluate_result.get("checks", [])
        checks_passed = [bool(check.get("passed")) for check in checks]
        record("evaluate_overall_invalid_through_real_consensus",
               evaluate_result.get("valid") is False and len(checks) == steps,
               f"production evaluate valid={evaluate_result.get('valid')}, local checks passed={checks_passed}, "
               f"math_policy_unchanged={evaluate_result.get('math_policy_unchanged')}")
        record("evaluate_failure_added_no_extra_execution",
               evaluate_result.get("samples") == [] and evaluate_result.get("metrics") == {}
               and dict(evaluate_counts).get("run", 0) == steps,
               f"samples={evaluate_result.get('samples')}, metrics={evaluate_result.get('metrics')}, "
               f"run events after reset={dict(evaluate_counts).get('run', 0)}")
        if rank == deviate_rank:
            evidence = evaluate_result.get("failed_observation_evidence")
            evidence_ok = (isinstance(evidence, dict) and evidence.get("saved") is True
                           and evidence.get("rank") == rank
                           and evidence.get("expected_reference") == str(controls_reference_path))
            artifact_path = Path(evidence["artifact"]) if isinstance(evidence, dict) and evidence.get("artifact") else None
            placement_ok = (artifact_path is not None and artifact_path.parent == evaluate_dir
                            and artifact_path.name == f"failed-observations-rank-{rank}.pt"
                            and artifact_path.is_file())
            meta = (evidence.get("records") if isinstance(evidence, dict) else None) or []
            meta_ok = meta == [{"phase": "evaluate", "kind": "failed_quality_comparison",
                                "continuous_step": index, "actual_retained": True} for index in range(steps)]
            record("evaluate_evidence_provenance_and_artifact_ownership",
                   evidence_ok and placement_ok and meta_ok,
                   f"saved={evidence.get('saved') if isinstance(evidence, dict) else 'unknown'}, "
                   f"artifact={artifact_path}, inside evaluate dir={placement_ok}, "
                   f"expected_reference={evidence.get('expected_reference') if isinstance(evidence, dict) else 'unknown'}, "
                   f"records meta={meta}")
            artifact = None
            pairing_ok = trees_ok = per_step_ok = False
            buffer_values = []
            max_errors = []
            if placement_ok:
                try:
                    artifact = load_reference(artifact_path)
                except Exception as exc:
                    record("evidence_artifact_readable", False,
                           f"load_reference failed: {type(exc).__name__}: {exc}")
            if isinstance(artifact, dict):
                artifact_records = artifact.get("records")
                pairing_ok = (artifact.get("schema") == FAILED_OBSERVATION_FORMAT
                              and isinstance(artifact_records, list) and len(artifact_records) == steps)
                trees_ok = pairing_ok
                per_step_buffers = []
                for index, artifact_record in enumerate(artifact_records or []):
                    if index >= len(checks):
                        pairing_ok = False
                        break
                    summary = {key: value for key, value in checks[index].items() if key != "continuous_step"}
                    pairing_ok = pairing_ok and artifact_record.get("rank") == rank \
                        and artifact_record.get("phase") == "evaluate" \
                        and artifact_record.get("kind") == "failed_quality_comparison" \
                        and artifact_record.get("continuous_step") == index \
                        and artifact_record.get("comparison") == summary
                    expected_part = artifact_record.get("expected_reference", {})
                    actual_part = artifact_record.get("actual_observation", {})
                    expected_ok = (expected_part.get("retained") is True
                                   and tree_mismatch(expected_part.get("observation"),
                                                     expected_tree(rank, index + 1, 0.0, world)) is None
                                   and tree_mismatch(expected_part.get("observation"),
                                                     reference[index] if isinstance(reference, list)
                                                     and len(reference) > index else None) is None)
                    actual_ok = (actual_part.get("retained") is True
                                 and tree_mismatch(actual_part.get("observation"),
                                                   expected_tree(rank, index + 1, DEVIATION, world)) is None)
                    trees_ok = trees_ok and expected_ok and actual_ok
                    per_step_buffers.append(float(actual_part["observation"]["buffer"][0])
                                            if actual_part.get("retained") is True else None)
                final_buffer = buffer_value(steps, world)
                per_step_ok = (steps >= 2
                               and len(per_step_buffers) == steps
                               and all(value == buffer_value(index + 1, world)
                                       for index, value in enumerate(per_step_buffers))
                               and len(set(per_step_buffers)) == steps
                               and per_step_buffers[0] != final_buffer)
                buffer_values = per_step_buffers
                max_errors = [check.get("max_abs_error") for check in checks]
                record("evidence_pairs_production_comparisons_with_complete_trees",
                       pairing_ok and trees_ok,
                       f"records={len(artifact_records or [])}, comparison payloads equal production checks minus the "
                       f"continuous_step augmentation for every step, expected trees equal both closed-form math and "
                       f"the borrowed reference, actual trees equal the declared +{DEVIATION} deviation")
                record("evidence_retains_per_step_data_not_final_buffer",
                       per_step_ok,
                       f"per-step actual buffer values={per_step_buffers}, final buffer value={final_buffer}, "
                       f"max_abs_error per step={max_errors}")
                deviation_paths_ok = all(check.get("observation_path") == DEVIATION_FIELD
                                         and check.get("passed") is False for check in checks)
                record("declared_deviation_is_the_only_local_failure",
                       deviation_paths_ok and not all(checks_passed),
                       f"first failing observation paths={[check.get('observation_path') for check in checks]}, "
                       f"declared field={DEVIATION_FIELD} with bias +{DEVIATION} on rank {deviate_rank}")
            else:
                record("evidence_pairs_production_comparisons_with_complete_trees", False,
                       "artifact not loadable as a failed-observation record")
        else:
            record("locally_passing_rank_keeps_no_failure_artifact_by_design",
                   "failed_observation_evidence" not in evaluate_result and all(checks_passed)
                   and not [name for name in evaluate_after if name.startswith("failed-observations")],
                   f"local checks passed={checks_passed} while overall valid="
                   f"{evaluate_result.get('valid')}; no failure artifact is produced for a locally passing rank, "
                   f"its actual observation tree stays unknown and is not fabricated")
            record("local_good_comparison_vs_global_invalid_consensus",
                   all(checks_passed) and evaluate_result.get("valid") is False
                   and exchange is not None and exchange["sum_local_checks_passed"] == world - 1,
                   f"this rank local checks passed={all(checks_passed)}, overall valid="
                   f"{evaluate_result.get('valid')}, consensus exchange={exchange}")

    record("default_process_group_usable_after_both_evaluations",
           dist.is_initialized() and backend == "nccl" and exchange is not None
           and exchange["sum_overall_valid"] == 0 and exchange["sum_local_checks_passed"] == world - 1
           and dist.get_rank() == rank and dist.get_world_size() == world,
           f"initialized={dist.is_initialized()}, backend={backend}, rank={dist.get_rank()}, "
           f"world_size={dist.get_world_size()}, consensus exchange={exchange}")

    record("borrowed_controls_directory_bytes_unchanged",
           controls_after_a == controls_after_b and controls_before == {},
           f"controls directory snapshot after controls equals snapshot after evaluate="
           f"{controls_after_a == controls_after_b}, entries={sorted(controls_after_b)}")

    new_evaluate_files = sorted(set(evaluate_after) - set(evaluate_before))
    expected_new = [f"adapter-log-rank-{rank}.json"]
    if evaluate_result is not None and rank == deviate_rank:
        expected_new.append(f"failed-observations-rank-{rank}.pt")
    attribution_ok = all(name in evaluate_after for name in expected_new) and set(new_evaluate_files) <= set(evaluate_after)
    if evaluate_result is not None and rank == deviate_rank:
        attribution_ok = attribution_ok and f"failed-observations-rank-{rank}.pt" in new_evaluate_files
    record("failure_artifacts_owned_by_evaluate_directory",
           attribution_ok and controls_after_a == controls_after_b,
           f"evaluate dir={evaluate_dir}, new files={new_evaluate_files}, "
           f"no new files in borrowed controls dir={controls_after_a == controls_after_b}")

    records = {"controls_result": str(outer / f"controls-result-rank-{rank}.json"),
               "controls_request": str(outer / f"controls-request-rank-{rank}.json")}
    if evaluate_result is not None:
        records["evaluate_result"] = str(outer / f"evaluate-result-rank-{rank}.json")
        records["evaluate_request"] = str(outer / f"evaluate-request-rank-{rank}.json")
    supplementary = {"controls_context": str(outer / f"controls-context-rank-{rank}.json"),
                     "evaluate_context": str(outer / f"evaluate-context-rank-{rank}.json") if evaluate_result is not None else None,
                     "directories": str(outer / f"directories-rank-{rank}.json")}
    write_json(outer / f"directories-rank-{rank}.json",
               {"outer": str(outer), "outer_before": outer_before, "outer_after_controls": outer_after_controls,
                "outer_after": outer_after,
                "controls": {"path": str(controls_dir), "before": controls_before,
                             "after_controls": controls_after_a, "after_evaluate": controls_after_b},
                "evaluate": {"path": str(evaluate_dir), "before": evaluate_before, "after": evaluate_after}})
    record("rank_named_records_present_in_outer_output",
           all(Path(path).is_file() and outer in Path(path).parents for path in records.values()),
           f"records={records}")

    saved_requests_ok = False
    try:
        controls_saved = json.loads(Path(records["controls_request"]).read_text(encoding="utf-8"))
        evaluate_saved = (json.loads(Path(records["evaluate_request"]).read_text(encoding="utf-8"))
                          if "evaluate_request" in records else None)
        saved_requests_ok = (controls_saved == request
                             and controls_saved.get("warmup") == warmups
                             and controls_saved.get("repeats") == repeats
                             and controls_saved.get("continuous_steps") == steps
                             and (evaluate_saved is None or evaluate_saved == request))
    except (OSError, ValueError):
        saved_requests_ok = False
    record("saved_requests_are_the_actual_task_requests", saved_requests_ok,
           f"warmup={warmups}, repeats={repeats}, continuous_steps={steps}, quality atol/rtol=0/0")

    samples = controls_result.get("samples", []) if isinstance(controls_result, dict) else []
    allocated = [sample.get("framework.allocated_bytes") for sample in samples
                 if isinstance(sample.get("framework.allocated_bytes"), (int, float))]
    record("tensor_state_below_1mib_per_rank",
           bool(allocated) and max(allocated) < MIB,
           f"framework.allocated_bytes across {len(allocated)} controls samples: "
           f"max={max(allocated) if allocated else 'unknown'} bytes, limit={MIB}")

    evaluate_summary = {"ran": evaluate_result is not None}
    if evaluate_result is not None:
        evaluate_summary = {"ran": True, "valid": evaluate_result.get("valid"),
                            "local_checks_passed": [bool(check.get("passed")) for check in evaluate_result.get("checks", [])],
                            "observation_paths": [check.get("observation_path") for check in evaluate_result.get("checks", [])],
                            "max_abs_error": [check.get("max_abs_error") for check in evaluate_result.get("checks", [])],
                            "samples": len(evaluate_result.get("samples", [])),
                            "failed_observation_evidence": bool(evaluate_result.get("failed_observation_evidence"))}
    coverage = {
        "endpoint": {"rank": rank, "world_size": world, "device": str(device), "output": str(outer),
                     "distributed_backend": backend, "collectives": "synchronized NCCL all_reduce and all_gather in identical order on both ranks"},
        "task": {"seed": seed, "warmup": warmups, "repeats": repeats, "continuous_steps": steps,
                 "quality": {"atol": 0, "rtol": 0},
                 "declared_deviation": {"rank": deviate_rank, "bias": DEVIATION, "field": DEVIATION_FIELD,
                                        "explanation": f"rank {deviate_rank} offsets derived.quarters[0] by exactly +{DEVIATION} after the symmetric collectives"}},
        "controls": {"valid": controls_result.get("valid") if isinstance(controls_result, dict) else "unknown",
                     "gates": {"reset": reset_ok, "identity": identity_ok,
                               "identity_covered": gates.get("identity_covered"),
                               "wrong_output_rejected": gates.get("wrong_output_rejected"),
                               "missing_coverage_rejected": gates.get("missing_coverage_rejected")},
                     "reference": str(controls_reference_path),
                     "reference_per_step_buffer": ([float(reference[i]["buffer"][0]) for i in range(steps)]
                                                   if isinstance(reference, list) and len(reference) == steps else "unknown"),
                     "run_events": dict(controls_counts), "samples": len(samples)},
        "evaluate": evaluate_summary,
        "evidence": ({"rank": rank, "artifact": str(artifact_path),
                      "schema": FAILED_OBSERVATION_FORMAT,
                      "expected_reference": str(controls_reference_path),
                      "records": steps, "per_step_buffer_values": buffer_values,
                      "declared_difference": DEVIATION}
                     if evaluate_result is not None and rank == deviate_rank
                     else {"rank": rank, "artifact": None,
                           "reason": "locally passing rank produces no failure artifact by design; its actual observation tree remains unknown"}),
        "collectives": {"per_step": [{"step": step, "local_input": local_contribution(rank, step),
                                      "reduced": reduced_total(step, world),
                                      "gathered": gathered_values(step, world)} for step in range(1, steps + 1)],
                        "buffer_accumulation": [buffer_value(step, world) for step in range(1, steps + 1)]},
        "process_group": {"initialized_after_evaluations": dist.is_initialized(), "backend": backend,
                          "consensus_exchange": exchange},
        "directories": {"outer": {"before": len(outer_before), "after": len(outer_after)},
                        "controls_files": sorted(controls_after_b),
                        "evaluate_new_files": new_evaluate_files,
                        "controls_unchanged_after_evaluate": controls_after_a == controls_after_b},
    }
    limitations = [
        f"Single two-rank NCCL endpoint with tolerance 0/0 and tiny exact tensors; other world sizes, tolerances and dtypes are not covered.",
        "No CUDA Graph, captured-collective, binding-backend, optimization-candidate or search coverage; none is claimed.",
        "The clean controls result yields no performance conclusion; timing samples are retained only as records.",
        "The locally passing rank keeps no failure artifact by design; its actual observation tree stays unknown instead of being reconstructed.",
        "Evidence artifacts are review evidence for already-failed comparisons, not new executions, quality passes or causal diagnoses.",
    ]
    passed = bool(tests) and all(test["passed"] for test in tests)
    return {"status": "passed" if passed else "failed", "rank": rank, "world_size": world,
            "tests": tests, "coverage": coverage, "limitations": limitations,
            "records": records, "records_supplementary": supplementary}
