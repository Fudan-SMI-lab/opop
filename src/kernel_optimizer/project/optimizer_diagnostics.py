"""In-session draft hardware diagnostics for the joint optimizer (v8).

Closes the v7 gap where a joint optimizer session could verify quality and
scalar paired timing via optimizer-check, but had no leased way to inspect
WHY a draft regressed or failed to relieve a hardware bottleneck.

Follows the exact safety, immutability, and non-acceptance guarantees of
optimizer_check.py:
  - Strictly bounded probe budget per joint optimizer session (default <= 2)
  - Validates selection, proposal, bundle inheritance, and parameter domains
    against the frozen parent before running any worker
  - Stages the exact current saved bytes under a unique immutable probe ID
  - Runs quality verification first so diagnostics never measure broken drafts
  - Exploratory only: accepted=False, published=False, never moves current.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any
from uuid import uuid4

from kernel_optimizer.runtime.execution import write_json

_COLLECTORS = ("nsys_waveform", "ncu_kernel", "candidate_diagnostics")

AUTHORING_INSTRUCTION = """

This session additionally exposes bounded leased draft hardware diagnostics via
inputs/optimizer-diagnostics.json (read inputs/optimizer-diagnostics-contract.md).
Use it ONLY when an exploratory optimizer-check reveals an unexpected slowdown,
bottleneck shift, or fallback and hardware evidence will change your mechanism:
  - nsys_waveform: runs zero-hook Pass-2 Nsys on your saved draft and returns
    its <20 KB 7-dim hardware profile plus clean before/after hardware deltas
    (delta PCIe%, SM%, Tensor%, DRAM%, T_exec, T_wait, critical-path exposure).
  - ncu_kernel: profiles your custom Triton/CUDA kernel (pass --kernel-regex)
    for SOL%, L1/L2 hit rates, and top warp stalls (or static cuobjdump fallback).
  - candidate_diagnostics: traces handled exceptions / fallback paths in draft code.
Every invocation is exploratory (accepted=false, published=false) and counts
against your strict per-session probe budget.
"""


def contract_text(*, allow_exploratory_microbench: bool = False) -> str:
    shell_rule = (
        "  - Use this command for clean zero-hook whole-project Nsys/NCU deltas against\n"
        "    the frozen parent; exploratory component microbenchmarks belong in /tmp/kc_microbench/.\n"
        if allow_exploratory_microbench
        else "  - Do not run ad hoc GPU profiling in the shell; always use this command.\n"
    )
    return (
        "In-session draft hardware diagnostics contract (v8)\n"
        "===================================================\n\n"
        "The command advertised in inputs/optimizer-diagnostics.json executes your\n"
        "CURRENT saved selection.json, candidate.py and proposal.json through the\n"
        "frozen parent's real leased worker environment, strictly bounded by the\n"
        "session's max_probes budget.\n\n"
        "Supported collectors:\n"
        "  1. nsys_waveform: quality-gates the draft first, then runs zero-hook\n"
        "     Pass-2 Nsys (with 10 kHz GPU_METRICS when PMU is available) and\n"
        "     returns the draft's unit-normalized hardware-profile plus clean\n"
        "     before/after hardware deltas against the frozen parent.\n"
        "  2. ncu_kernel: quality-gates the draft first, then runs bounded NCU\n"
        "     sections (SpeedOfLight, Compute/MemoryWorkloadAnalysis, WarpStateStats)\n"
        "     on --kernel-regex (or top kernels), degrading cleanly to cuobjdump\n"
        "     when PMU access is denied.\n"
        "  3. candidate_diagnostics: captures handled exceptions and False returns\n"
        "     inside your draft candidate code.\n\n"
        "Guarantees:\n"
        "  - Exploratory authoring evidence ONLY: accepted=false, published=false.\n"
        "  - Never modifies current revision, discovery, request, or controls.\n"
        "  - Every call stages immutable copies of your saved bytes and hashes.\n"
        + shell_rule
    )


def capability(search, parent, allowed_scopes, eligible_groups, trial_root, *, max_probes: int = 2) -> str:
    """Publish a fixed diagnostics context without provider credentials."""
    context = trial_root / "optimizer-diagnostics-context.json"
    value = {
        "run": str(search.output),
        "parent": parent.id,
        "allowed_scopes": list(allowed_scopes),
        "eligible_groups": list(eligible_groups),
        "max_probes": int(max_probes),
        "request_sha256": hashlib.sha256((search.output / "request.json").read_bytes()).hexdigest(),
        "discovery_sha256": hashlib.sha256((search.output / "discovery.json").read_bytes()).hexdigest(),
    }
    write_json(context, value)
    source_root = str(Path(__file__).resolve().parents[2])
    bootstrap = (
        "import runpy, sys; "
        f"sys.path.insert(0, {source_root!r}); "
        f"runpy.run_module({__name__!r}, run_name='__main__')"
    )
    return json.dumps({
        "command": [sys.executable, "-c", bootstrap, "--context", str(context.resolve()), "--candidate", "."],
        "collectors": list(_COLLECTORS),
        "max_probes": int(max_probes),
        "optional_flags": {
            "--collector": "One of nsys_waveform, ncu_kernel, candidate_diagnostics.",
            "--kernel-regex": "Optional demangled kernel name regex for ncu_kernel (e.g. your Triton kernel name).",
            "--launch-count": "Optional positive int for ncu_kernel (default 2, max 4).",
            "--parameters": "Optional JSON object matching every declared parameter in proposal.json.",
        },
        "purpose": (
            "Diagnose WHY a draft candidate is slow, misaligned, or stalling on hardware during "
            "one joint optimizer session. Runs inside the frozen leased worker environment with a "
            "strict per-session budget. Exploratory only: never accepts or publishes."
        ),
    }, indent=2)


def _selection_closure(selection: dict, discovery: dict) -> set[str]:
    affected = set(selection["affected_calls"])
    while True:
        closure = affected | {c["id"] for c in discovery["calls"] if set(c["parents"]) & affected}
        if closure == affected:
            return affected
        affected = closure


def diagnose(context_path: Path, generated: Path, *,
             collector: str = "nsys_waveform",
             parameters: dict | None = None,
             kernel_regex: str | None = None,
             launch_count: int = 2) -> dict[str, Any]:
    from kernel_optimizer.config import AppConfig
    from kernel_optimizer.control.direct_task import TaskSpace
    from kernel_optimizer.project import hardware_profile
    from kernel_optimizer.project.collectors import CandidateDiagnostics, NcuKernel, Nsys
    from kernel_optimizer.project.experiment_policy import check_selection
    from kernel_optimizer.project.generated import Proposal, validate_proposal
    from kernel_optimizer.project.measurement import valid_run
    from kernel_optimizer.project.search import ProjectSearch

    if collector not in _COLLECTORS:
        raise ValueError(f"optimizer diagnostics collector must be one of {list(_COLLECTORS)}")
    parameters = {} if parameters is None else parameters
    context = json.loads(context_path.read_bytes())
    max_probes = int(context.get("max_probes", 2))
    diag_base = context_path.parent / "optimizer-diagnostics"
    prior_probes = [p for p in diag_base.glob("diag-*") if p.is_dir()] if diag_base.is_dir() else []

    search = ProjectSearch(AppConfig(), Path(context["run"]))
    parent = search.revisions.current()
    if parent.id != context["parent"]:
        raise ValueError("optimizer diagnostics parent changed; start a new joint trial")
    for name, key in (("request.json", "request_sha256"), ("discovery.json", "discovery_sha256")):
        if hashlib.sha256((search.output / name).read_bytes()).hexdigest() != context[key]:
            raise ValueError(f"optimizer diagnostics frozen {name} changed")

    if len(prior_probes) >= max_probes:
        exhausted = {
            "kind": "optimizer_authoring_diagnostics",
            "collector": collector,
            "status": "budget_exhausted",
            "probes_used": len(prior_probes),
            "max_probes": max_probes,
            "accepted": False,
            "published": False,
            "exploratory": True,
            "current_unchanged": search.revisions.current().id == parent.id,
            "error": f"per-session optimizer diagnostics budget exhausted ({len(prior_probes)}/{max_probes})",
        }
        search.store.append("PROJECT_OPTIMIZER_DIAGNOSTICS_REFUSED", exhausted)
        return exhausted

    ident = "diag-" + uuid4().hex[:12]
    root = diag_base / ident
    root.mkdir(parents=True)
    for name in ("selection.json", "candidate.py", "proposal.json"):
        (root / name).write_bytes((generated / name).read_bytes())

    record: dict[str, Any] = {
        "kind": "optimizer_authoring_diagnostics",
        "collector": collector,
        "id": ident,
        "parent": parent.id,
        "probes_used": len(prior_probes) + 1,
        "max_probes": max_probes,
        "artifacts": {
            name: hashlib.sha256((root / name).read_bytes()).hexdigest()
            for name in ("selection.json", "candidate.py", "proposal.json")
        },
        "parameters": parameters,
        "accepted": False,
        "published": False,
        "exploratory": True,
        "interpretation": (
            "Exploratory in-session hardware diagnosis only: never accepts, publishes, "
            "or moves the current version. Use hardware_delta / kernel_microarchitecture "
            "to revise your mechanism before final submission."
        ),
    }
    search.store.append("PROJECT_OPTIMIZER_DIAGNOSTICS_STARTED", record)

    try:
        discovery = json.loads((search.output / "discovery.json").read_bytes())
        eligible_ids = set(context["eligible_groups"])
        eligible = [g for g in discovery["groups"] if g["id"] in eligible_ids]
        if len(eligible) != len(eligible_ids):
            raise ValueError("frozen discovery does not contain every eligible group of this diagnostics context")
        selection = check_selection(root, discovery, tuple(context["allowed_scopes"]), eligible).model_dump(mode="json")
        selection["affected_calls"] = sorted(_selection_closure(selection, discovery))
        (root / "inputs").mkdir()
        write_json(root / "inputs" / "search.json", {
            "installed_bundles": [search.revisions.bundle(b).model_dump(mode="json") for b in parent.bundles]
        })
        write_json(root / "inputs" / "selection.json", selection)
        validate_proposal(root)
        proposal = Proposal.model_validate_json((root / "proposal.json").read_bytes())
        space = TaskSpace.model_validate(proposal.parameter_space)
        declared = {p.name: p.choices for p in space.params}
        if (not isinstance(parameters, dict) or set(parameters) != set(declared)
                or any(isinstance(parameters[k], bool) or parameters[k] not in choices for k, choices in declared.items())):
            raise ValueError("diagnostics parameters must match the candidate's declared domains")

        bundle, _ = search.bundle_from_outputs(root, selection, parent, discovery, ident)
        bundle = bundle.model_copy(update={"parameters": parameters})
        revision = search.revisions.stage(bundle)

        # Gate nsys_waveform / ncu_kernel behind a real quality check so we don't profile broken code.
        if collector in {"nsys_waveform", "ncu_kernel"}:
            eval_run = search.execute(revision, f"{ident}-quality", "evaluate")
            write_json(root / "quality-result.json", eval_run)
            record["quality_valid"] = valid_run(eval_run)
            if not record["quality_valid"]:
                record.update(status="quality_failed", revision=revision.id,
                              error="draft failed quality or coverage gate; fix correctness before hardware profiling")
                return {**record, "current_unchanged": search.revisions.current().id == parent.id,
                        "result_path": str(root / "result.json")}
        else:
            eval_run = None

        if collector == "nsys_waveform":
            nsys_obs = Nsys().collect(search, revision, options={
                "module_nvtx_hooks": False,
                "gpu_counters": "auto",
                "gpu_metrics_frequency": 10000,
            })
            cal_obs = (discovery.get("extra_collectors") or {}).get("collective_calibration")
            draft_profile = hardware_profile.build_hardware_profile(
                discovery={**discovery, "revision": revision.id},
                nsys_obs=nsys_obs,
                calibration_obs=cal_obs,
                baseline_eval=eval_run,
            )
            parent_profile = discovery.get("hardware_profile")
            delta = hardware_profile.profile_delta(parent_profile, draft_profile)
            record.update(
                status="observed" if nsys_obs.get("status") == "observed" else "unavailable",
                revision=revision.id,
                draft_hardware_profile=draft_profile,
                hardware_delta=delta,
            )
        elif collector == "ncu_kernel":
            bounded_launches = max(1, min(4, int(launch_count)))
            ncu_obs = NcuKernel().collect(search, revision, options={
                "kernel_regex": kernel_regex,
                "launch_count": bounded_launches,
            })
            record.update(
                status=ncu_obs.get("status", "unavailable"),
                revision=revision.id,
                kernel_microarchitecture=hardware_profile.summarize_ncu(ncu_obs),
            )
        elif collector == "candidate_diagnostics":
            cd_obs = CandidateDiagnostics().collect(search, revision)
            record.update(
                status=cd_obs.get("status", "unavailable"),
                revision=revision.id,
                candidate_diagnostics=cd_obs,
            )
    except Exception as exc:
        record.update(status="failed", error=f"{type(exc).__name__}: {exc}")
    finally:
        record["current_unchanged"] = search.revisions.current().id == parent.id
        write_json(root / "result.json", record)
        search.store.append("PROJECT_OPTIMIZER_DIAGNOSTICS_FINISHED", record)
    return {**record, "result_path": str(root / "result.json")}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--collector", choices=list(_COLLECTORS), default="nsys_waveform")
    parser.add_argument("--parameters", default="{}")
    parser.add_argument("--kernel-regex", default=None)
    parser.add_argument("--launch-count", type=int, default=2)
    args = parser.parse_args()
    result = diagnose(
        args.context,
        args.candidate,
        collector=args.collector,
        parameters=json.loads(args.parameters),
        kernel_regex=args.kernel_regex,
        launch_count=args.launch_count,
    )
    print(json.dumps(result, indent=2))
    return 0 if result.get("status") in {"observed", "partial"} and result.get("current_unchanged") else 1


if __name__ == "__main__":
    raise SystemExit(main())
