"""Optimizer-session checks through the same frozen bindings and leased workers.

The joint optimizer role authors selection.json, candidate.py and proposal.json in
one session; this command lets that session query real leased execution against the
frozen parent. It is authoring evidence only: a paired check is exploratory, never
acceptance, and never publishes or moves the current version even when its measured
criterion passes. Each invocation stages the exact saved bytes, records their hashes
and writes one immutable result under its own identity.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from uuid import uuid4

from kernel_optimizer.project.candidate_check import _rank_evidence
from kernel_optimizer.runtime.execution import write_json

_MODES = ("quality", "paired")


def capability(search, parent, allowed_scopes, eligible_groups, trial_root, *, allowed_modes=None, no_timing=False):
    """Publish a fixed context without provider settings or credentials.

    The context freezes run, parent, request/discovery hashes and the eligible
    groups/allowed scopes of THIS trial; the command then always reads the
    CURRENT saved selection.json/candidate.py/proposal.json from the optimizer's
    own sandbox, so a check can never silently reuse a previous attempt's bytes
    or a scope policy from another trial.
    """
    modes = tuple(allowed_modes) if allowed_modes is not None else _MODES
    if not modes or any(m not in _MODES for m in modes):
        raise ValueError(f"allowed_modes must be a non-empty subset of {list(_MODES)}, got {modes!r}")
    context = trial_root / "optimizer-check-context.json"
    value = {"run": str(search.output), "parent": parent.id,
             "allowed_scopes": list(allowed_scopes), "eligible_groups": list(eligible_groups),
             "allowed_modes": list(modes),
             "no_timing": bool(no_timing),
             "request_sha256": hashlib.sha256((search.output / "request.json").read_bytes()).hexdigest(),
             "discovery_sha256": hashlib.sha256((search.output / "discovery.json").read_bytes()).hexdigest()}
    write_json(context, value)
    # Bind the advertised command to the controller's imported source tree, exactly
    # as candidate_check does, so an inherited foreign PYTHONPATH cannot resolve a
    # different framework checkout. cwd stays the optimizer's own sandbox, so
    # --candidate . refers to its current saved files.
    source_root = str(Path(__file__).resolve().parents[2])
    bootstrap = ("import runpy, sys; "
                 f"sys.path.insert(0, {source_root!r}); "
                 f"runpy.run_module({__name__!r}, run_name='__main__')")
    mode_docs = {
        "quality": (
            "Run the saved files through the existing leased full-quality correctness, coverage, and non-timing fast_path_audit check only (timing withheld)."
            if no_timing else
            "Run the saved files through the existing leased full-quality evaluate endpoint once, with the dynamic selection validated before execution."
        ),
        "paired": "Run original full-quality evaluate endpoints in AB then BA order against the SAME frozen current parent, with the existing paired decision/noise/anchor logic.",
    }
    return json.dumps({"command": [sys.executable, "-c", bootstrap, "--context", str(context.resolve()),
                                   "--candidate", "."],
                       "parameters": "Optional --parameters JSON object; provide every declared parameter explicitly.",
                       "modes": {m: mode_docs[m] for m in modes},
                       "purpose": "Query real leased execution for the exact saved selection/candidate/proposal bytes during one joint optimizer session. "
                                  "Validates scope, group membership, effect closure, bundle inheritance, exact parameter domains and the frozen parent before any worker runs. "
                                  "No publication, no collectors, no parameter search, no acceptance, no retry loop.",
                       "evidence": "Each invocation records the exact selection/code/proposal bytes and hashes and writes one unique immutable result. "
                                   "Every endpoint delivers each rank's recorded checks, coverage, non-timing fast_path_audit (defined vs executed Triton kernels, "
                                   "candidate-declared fallbacks, reference-call counts, and silent-fallback flags), runtime warnings, samples (tails included, withheld under no_timing), "
                                   "metric names/values, metric samples, setup timing, math-policy observations, execution provenance and failures exactly as the worker measured them; "
                                   "missing values stay null. Always inspect ranks[*].fast_path_audit to verify custom kernels/fast paths actually executed without silent fallback. "
                                   "A paired check returns complete ordered rank evidence and the measured comparison with all samples and noise bounds, but is exploratory: "
                                   "accepted=false and published=false even when its measured criterion passes. Final ordinary screening and paired acceptance run "
                                   "independently on the final submitted bytes. Route labels are candidate declarations; kernel times are not recoverable latency. "
                                   "Avoid repeated identical probes and do not tune against unpaired timing."}, indent=2)


def _selection_closure(selection, discovery):
    """Observed containment closure of the agent's declared affected calls."""
    affected = set(selection["affected_calls"])
    while True:
        closure = affected | {c["id"] for c in discovery["calls"] if set(c["parents"]) & affected}
        if closure == affected:
            return affected
        affected = closure


def check(context_path: Path, generated: Path, parameters: dict, mode: str = "quality"):
    from kernel_optimizer.config import AppConfig
    from kernel_optimizer.control.direct_task import TaskSpace
    from kernel_optimizer.project.experiment_policy import check_selection
    from kernel_optimizer.project.generated import validate_proposal, Proposal
    from kernel_optimizer.project.measurement import paired_decision, valid_run
    from kernel_optimizer.project.search import ProjectSearch
    if mode not in _MODES:
        raise ValueError(f"optimizer check mode must be one of {list(_MODES)}")
    context = json.loads(context_path.read_bytes())
    allowed_modes = tuple(context.get("allowed_modes") or _MODES)
    if mode not in allowed_modes:
        raise ValueError(f"optimizer check mode {mode!r} is disabled for this trial (allowed: {list(allowed_modes)})")
    search = ProjectSearch(AppConfig(), Path(context["run"]))
    parent = search.revisions.current()
    if parent.id != context["parent"]:
        raise ValueError("optimizer check parent changed; start a new joint trial for the new parent")
    for name, key in (("request.json", "request_sha256"), ("discovery.json", "discovery_sha256")):
        if hashlib.sha256((search.output / name).read_bytes()).hexdigest() != context[key]:
            raise ValueError(f"optimizer check frozen {name} changed")
    ident = "jcheck-" + uuid4().hex[:12]
    root = context_path.parent / "optimizer-checks" / ident
    root.mkdir(parents=True)
    # Stage the exact saved bytes the optimizer session currently holds; a check
    # result can only ever refer to its own staged copies, never a mutable "latest".
    for name in ("selection.json", "candidate.py", "proposal.json"):
        (root / name).write_bytes((generated / name).read_bytes())
    record = {"kind": "optimizer_authoring_check", "mode": mode, "id": ident, "parent": parent.id,
              "artifacts": {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
                            for name in ("selection.json", "candidate.py", "proposal.json")},
              "parameters": parameters, "accepted": False, "published": False, "exploratory": True,
              "interpretation": "Exploratory joint-authoring evidence only: a check never accepts, publishes, "
                                "retunes or moves the current version, even when its measured criterion passes. "
                                "Final ordinary screening and paired acceptance run independently on the final "
                                "submitted bytes."}
    search.store.append("PROJECT_OPTIMIZER_CHECK_STARTED", record)
    try:
        # Dynamic selection validation happens entirely before any worker execution.
        discovery = json.loads((search.output / "discovery.json").read_bytes())
        eligible_ids = set(context["eligible_groups"])
        eligible = [g for g in discovery["groups"] if g["id"] in eligible_ids]
        if len(eligible) != len(eligible_ids):
            raise ValueError("frozen discovery does not contain every eligible group of this check context")
        selection = check_selection(root, discovery, tuple(context["allowed_scopes"]), eligible).model_dump(mode="json")
        selection["affected_calls"] = sorted(_selection_closure(selection, discovery))
        (root / "inputs").mkdir()
        # Supply the same installed-bundle inheritance manifest the ordinary
        # candidate validator reads, so requires/replaces face identical rules.
        write_json(root / "inputs" / "search.json", {"installed_bundles": [
            search.revisions.bundle(ident).model_dump(mode="json") for ident in parent.bundles]})
        write_json(root / "inputs" / "selection.json", selection)
        validate_proposal(root)
        proposal = Proposal.model_validate_json((root / "proposal.json").read_bytes())
        space = TaskSpace.model_validate(proposal.parameter_space)
        declared = {p.name: p.choices for p in space.params}
        if (not isinstance(parameters, dict) or set(parameters) != set(declared)
                or any(isinstance(parameters[k], bool) or parameters[k] not in choices for k, choices in declared.items())):
            raise ValueError("check parameters must match the candidate's declared domains")
        bundle, _ = search.bundle_from_outputs(root, selection, parent, discovery, ident)
        bundle = bundle.model_copy(update={"parameters": parameters})
        revision = search.revisions.stage(bundle)
        if mode == "quality":
            no_timing = bool(context.get("no_timing", False))
            eval_action = "evaluate_quality_only" if no_timing else "evaluate"
            run = search.execute(revision, ident, eval_action)
            write_json(root / "worker-result.json", run)
            ranks_ev = [_rank_evidence(r) for r in run.get("ranks", [])]
            if no_timing:
                for row in ranks_ev:
                    row["metrics"] = None
                    row["samples"] = None
                    row["metric_samples"] = None
                    row["setup"] = None
                exec_summary = {"failure": run.get("failure"), "timing_withheld": True}
            else:
                exec_summary = {"failure": run.get("failure"), "wall_s": run.get("wall_s"),
                                "lease_wait_s": run.get("lease_wait_s")}
            record.update(status=run["status"], quality_valid=valid_run(run), revision=revision.id,
                          worker_result=str(root / "worker-result.json"),
                          execution=exec_summary,
                          ranks=ranks_ev)
        else:
            pair_count = int(search.request.objective.get("paired_repeats", 2))
            if pair_count < 2:
                raise ValueError("paired optimizer check requires at least AB and BA endpoints")
            pairs, failed_endpoint = [], None
            for index in range(pair_count):
                pair = {}
                order = (("parent", parent), ("candidate", revision))
                for role, item in order if index % 2 == 0 else reversed(order):
                    run = search.execute(item, f"{ident}-pair-{index}-{role}", "evaluate")
                    write_json(root / f"worker-result-pair-{index}-{role}.json", run)
                    pair[role] = run
                    if not valid_run(run):
                        # Stop on the first failed endpoint; never retry it.
                        failed_endpoint = {"pair": index, "role": role, "status": run.get("status")}
                        break
                pairs.append(pair)
                if failed_endpoint is not None:
                    break
            complete = (failed_endpoint is None and len(pairs) == pair_count
                        and all(len(pair) == 2 for pair in pairs))
            anchor = json.loads((search.output / "prepared.json").read_text())["evaluation"]
            measurement = paired_decision(pairs, search.request.objective, anchor) if complete else {
                "valid": False, "objective": None, "reference": None, "reasons": ["paired_endpoint_failed"]}
            walls = [run.get("wall_s") for pair in pairs for run in pair.values()]
            record.update(status="passed" if complete else "failed", quality_valid=complete,
                          endpoints_complete=complete, revision=revision.id,
                          failed_endpoint=failed_endpoint, measurement=measurement,
                          pair_count=pair_count,
                          execution={"failures": [run.get("failure") for pair in pairs for run in pair.values()],
                                     "wall_s": sum(w for w in walls if isinstance(w, (int, float))) or None,
                                     "lease_wait_s": None},
                          pairs=[{"index": index,
                                  "order": ["parent", "candidate"] if index % 2 == 0 else ["candidate", "parent"],
                                  "parent": _endpoint_evidence(root, pair, index, "parent"),
                                  "candidate": _endpoint_evidence(root, pair, index, "candidate")}
                                 for index, pair in enumerate(pairs)])
    except Exception as exc:
        record.update(status="failed", quality_valid=False, error=f"{type(exc).__name__}: {exc}")
    finally:
        record["current_unchanged"] = search.revisions.current().id == parent.id
        write_json(root / "result.json", record)
        search.store.append("PROJECT_OPTIMIZER_CHECK_FINISHED", record)
    return {**record, "result_path": str(root / "result.json")}


def _endpoint_evidence(root, pair, index, role):
    """Project one paired endpoint verbatim; a failed arm keeps its failures."""
    run = pair.get(role)
    if run is None:
        return None
    return {"status": run.get("status"),
            "worker_result": str(root / f"worker-result-pair-{index}-{role}.json"),
            "execution": {"failure": run.get("failure"), "wall_s": run.get("wall_s"),
                          "lease_wait_s": run.get("lease_wait_s")},
            "ranks": [_rank_evidence(r) for r in run.get("ranks", [])]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--parameters", default="{}")
    parser.add_argument("--mode", choices=list(_MODES), default="quality")
    args = parser.parse_args()
    result = check(args.context, args.candidate, json.loads(args.parameters), args.mode)
    print(json.dumps(result, indent=2))
    # Endpoint quality, never the measured comparison, decides the exit code: a
    # below-noise paired result is a legitimate completed observation, not a failure.
    return 0 if result["quality_valid"] and result["current_unchanged"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
