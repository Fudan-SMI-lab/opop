"""Agent-invoked checks through the same frozen bindings and leased workers.

This is evidence during authoring, not a search loop or an acceptance operation.
Each invocation preserves the submitted bytes and its own worker result.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from uuid import uuid4

from kernel_optimizer.runtime.execution import write_json


def capability(search, parent, selection, trial_root):
    """Publish a fixed context without provider settings or credentials."""
    context = trial_root / "candidate-check-context.json"
    value = {"run": str(search.output), "parent": parent.id, "selection": selection,
             "request_sha256": hashlib.sha256((search.output / "request.json").read_bytes()).hexdigest(),
             "discovery_sha256": hashlib.sha256((search.output / "discovery.json").read_bytes()).hexdigest()}
    write_json(context, value)
    # The authoring process may inherit another checkout's PYTHONPATH and runs
    # from its own sandbox. Bind the advertised command to the controller's
    # imported source tree, just as LocalExecutor does for its workers. Keep
    # cwd unchanged so --candidate . still refers to the saved author files.
    source_root = str(Path(__file__).resolve().parents[2])
    bootstrap = ("import runpy, sys; "
                 f"sys.path.insert(0, {source_root!r}); "
                 f"runpy.run_module({__name__!r}, run_name='__main__')")
    return json.dumps({"command": [sys.executable, "-c", bootstrap, "--context", str(context.resolve()),
                                   "--candidate", "."],
                       "parameters": "Optional --parameters JSON object; provide every declared parameter explicitly.",
                       "purpose": "Run the saved candidate.py and proposal.json via original binding, full quality and leased devices. No publication, collector, parameter search or acceptance.",
                       "evidence": "Result retains code/proposal hashes, full worker files and actual routes, and delivers each rank's recorded samples (tails included), metric names/values, metric samples, setup timing, math-policy observations and execution provenance exactly as the worker measured them; fields the worker did not produce stay null rather than defaulted. Routes are candidate declarations and fallbacks are framework routes, neither proving engagement or speed. CPU probes or this unpaired run do not establish performance improvement or acceptance."}, indent=2)


def _rank_evidence(rank):
    """Project one already-measured rank verbatim; absent stays null, never a default."""
    result = rank.get("result") or {}
    return {"rank": rank["rank"], "status": rank.get("status"),
            "checks": result.get("checks"), "coverage": result.get("coverage"),
            "fast_path_audit": result.get("fast_path_audit"),
            **({"runtime_warnings": result.get("runtime_warnings")} if result.get("runtime_warnings") else {}),
            "error": rank.get("error"),
            "valid": result.get("valid"),
            "metrics": result.get("metrics"),
            "samples": result.get("samples"),
            "metric_samples": result.get("metric_samples"),
            "setup": result.get("setup"),
            "math_policy_initial": result.get("math_policy_initial"),
            "math_policy_final": result.get("math_policy_final"),
            "math_policy_unchanged": result.get("math_policy_unchanged"),
            "framework_source": rank.get("framework_source"),
            "binding": rank.get("binding"),
            "exit_code": rank.get("exit_code")}


def check(context_path: Path, generated: Path, parameters: dict):
    from kernel_optimizer.config import AppConfig
    from kernel_optimizer.control.direct_task import TaskSpace
    from kernel_optimizer.project.generated import validate_proposal, Proposal
    from kernel_optimizer.project.search import ProjectSearch
    from kernel_optimizer.project.measurement import valid_run
    context = json.loads(context_path.read_bytes())
    search = ProjectSearch(AppConfig(), Path(context["run"]))
    parent = search.revisions.current()
    if parent.id != context["parent"]:
        raise ValueError("candidate check parent changed; use the current ordinary trial")
    for name, key in (("request.json", "request_sha256"), ("discovery.json", "discovery_sha256")):
        if hashlib.sha256((search.output / name).read_bytes()).hexdigest() != context[key]:
            raise ValueError(f"candidate check frozen {name} changed")
    ident = "check-" + uuid4().hex[:12]
    root = context_path.parent / "candidate-checks" / ident
    root.mkdir(parents=True)
    # Stage the saved bytes, never a fixture copied from an earlier implementation.
    for name in ("candidate.py", "proposal.json"):
        (root / name).write_bytes((generated / name).read_bytes())
    write_json(root / "inputs" / "selection.json", context["selection"])
    hashes = {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
              for name in ("candidate.py", "proposal.json")}
    record = {"kind": "candidate_authoring_check", "id": ident, "parent": parent.id,
              "artifacts": hashes, "parameters": parameters, "accepted": False,
              "interpretation": "Unpaired authoring evidence; final ordinary screening and paired acceptance remain required."}
    search.store.append("PROJECT_CANDIDATE_CHECK_STARTED", record)
    try:
        validate_proposal(root)
        proposal = Proposal.model_validate_json((root / "proposal.json").read_bytes())
        space = TaskSpace.model_validate(proposal.parameter_space)
        declared = {p.name: p.choices for p in space.params}
        if (not isinstance(parameters, dict) or set(parameters) != set(declared)
                or any(isinstance(parameters[k], bool) or parameters[k] not in choices for k, choices in declared.items())):
            raise ValueError("check parameters must match the candidate's declared domains")
        discovery = json.loads((search.output / "discovery.json").read_bytes())
        bundle, _ = search.bundle_from_outputs(root, context["selection"], parent, discovery, ident)
        bundle = bundle.model_copy(update={"parameters": parameters})
        revision = search.revisions.stage(bundle)
        run = search.execute(revision, ident, "evaluate")
        write_json(root / "worker-result.json", run)
        record.update(status=run["status"], quality_valid=valid_run(run), revision=revision.id,
                      worker_result=str(root / "worker-result.json"),
                      execution={"failure": run.get("failure"), "wall_s": run.get("wall_s"),
                                 "lease_wait_s": run.get("lease_wait_s")},
                      ranks=[_rank_evidence(r) for r in run.get("ranks", [])])
    except Exception as exc:
        record.update(status="failed", quality_valid=False, error=f"{type(exc).__name__}: {exc}")
    finally:
        record["current_unchanged"] = search.revisions.current().id == parent.id
        write_json(root / "result.json", record)
        search.store.append("PROJECT_CANDIDATE_CHECK_FINISHED", record)
    return {**record, "result_path": str(root / "result.json")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--parameters", default="{}")
    args = parser.parse_args()
    result = check(args.context, args.candidate, json.loads(args.parameters))
    print(json.dumps(result, indent=2))
    return 0 if result["quality_valid"] and result["current_unchanged"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
