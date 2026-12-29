"""One optimizer generation that selects and implements a coherent scope jointly.

Opt-in architectural alternative to the staged selection->candidate split
(project_defaults.optimization_mode=joint). Exactly ONE ProjectAgents generation
under the "optimizer" role produces selection.json, candidate.py and proposal.json
together, with the same ordinary evidence, source, contracts and feedback the
staged roles receive. Scope choice and implementation may therefore co-evolve
inside a single session that can also query real leased execution through the
public optimizer-check command.

Nothing else moves: the frozen parent, evidence provenance, bundle construction,
parameter sampler, full quality checks and the independent paired
acceptance/publication path are shared with staged trials, and an authoring
observation is never turned into formal acceptance. This is a testable
architectural hypothesis, not a promised speedup; failed quality and weak
performance remain legitimate outcomes.
"""
from __future__ import annotations

import json
import os
import signal
import time
from pathlib import Path
from uuid import uuid4

from kernel_optimizer.project.agents import ProjectAgents
from kernel_optimizer.project.prompt_versions import load_prompt
from kernel_optimizer.runtime.execution import write_json
from kernel_optimizer.wiring import Runtime


def expand_closure(affected, discovery):
    """Observed containment closure; unknown alias/state edges stay unknown."""
    while True:
        closure = affected | {c["id"] for c in discovery["calls"] if set(c["parents"]) & affected}
        if closure == affected:
            return affected
        affected = closure


def _cleanup_exploratory_microbench_procs(trial_id: str | None = None) -> int:
    """Reap stray same-UID processes launched under this trial's microbench dir before formal eval."""
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return 0
    needle = f"/tmp/kc_microbench/{trial_id}".encode("utf-8") if trial_id else b"/tmp/kc_microbench"
    my_pid = os.getpid()
    my_uid = os.getuid() if hasattr(os, "getuid") else -1
    killed = 0
    for _pass in range(2):
        pids: list[int] = []
        for entry in proc_root.iterdir():
            if not entry.name.isdigit():
                continue
            pid = int(entry.name)
            if pid == my_pid:
                continue
            try:
                if my_uid >= 0 and entry.stat().st_uid != my_uid:
                    continue
                cmdline = (entry / "cmdline").read_bytes()
            except OSError:
                continue
            if needle in cmdline and b"opencode" not in cmdline:
                pids.append(pid)
        if not pids:
            break
        for pid in pids:
            try:
                os.kill(pid, signal.SIGKILL)
                killed += 1
            except (ProcessLookupError, PermissionError):
                pass
        time.sleep(0.2)
    return killed


def validate_joint_outputs(path, discovery, allowed_scopes, eligible):
    """Output-contract check for the optimizer role's three files, before execution."""
    from kernel_optimizer.project.experiment_policy import check_selection
    from kernel_optimizer.project.generated import Proposal, validate_proposal
    selection = check_selection(path, discovery, allowed_scopes, eligible)
    proposal = Proposal.model_validate_json((path / "proposal.json").read_bytes())
    if set(proposal.replacement_calls) - set(selection.affected_calls):
        raise ValueError("replacement_calls must stay inside the selection's declared effect closure")
    # validate_proposal checks exact parameter domains, constraint expressions and
    # installed-bundle inheritance against the supplied inputs/search.json, and
    # compiles candidate.py.
    validate_proposal(path)


def joint_trial(search, *, allowed_scopes, feedback, leaf_groups_only=False,
                selection_strategy="agent", feedback_view="full"):
    from kernel_optimizer.models.project import ExecutionPlan, GroupRegistry, ProjectContract
    from kernel_optimizer.project.experiment_policy import check_selection, eligible_groups
    from kernel_optimizer.project.experiment_policy import feedback_view as view_feedback
    from kernel_optimizer.project.feedback import route
    from kernel_optimizer.project.optimizer_check import capability
    if selection_strategy == "local_time":
        raise ValueError("optimization_mode=joint cannot replace the deterministic local_time "
                         "experiment control with a joint selection; run that control with the "
                         "default staged mode instead of silently changing it")
    if selection_strategy != "agent":
        raise ValueError("unknown experiment selection policy")
    if feedback_view not in {"full", "project"}:
        raise ValueError("unknown feedback view policy")
    discovery = search.current_discovery()
    parent = search.revisions.current()
    contract = search.revisions.load(parent.contract_ref, ProjectContract)
    eligible = eligible_groups(discovery, leaf_only=leaf_groups_only)
    if not eligible:
        raise ValueError("no eligible groups for this experiment policy")
    policy = {"allowed_scopes": list(allowed_scopes), "leaf_groups_only": bool(leaf_groups_only),
              "selection_strategy": selection_strategy, "feedback_view": feedback_view,
              "optimization_mode": "joint"}
    common, feedback = search.trial_inputs(discovery=discovery, parent=parent, contract=contract,
                                           policy=policy, eligible=eligible, feedback=feedback)
    registry = search.revisions.load(parent.registry_ref, GroupRegistry)
    plan = search.revisions.load(parent.plan_ref, ExecutionPlan)
    trial_id = "joint-" + uuid4().hex[:10]
    trial_root = search.output / "trials" / trial_id
    trial_root.mkdir(parents=True)
    common["optimizer-check.json"] = capability(
        search, parent, allowed_scopes, [g["id"] for g in eligible], trial_root,
        allowed_modes=search.config.project_defaults.optimizer_check_modes,
        no_timing=search.config.project_defaults.optimizer_check_no_timing,
    )
    # Attach frozen fixed-partner slope views when supplied (e.g. controlled 2x2
    # S x P ablation) or derived from prior parameter screening on the parent.
    probe_path_cfg = search.config.project_defaults.parent_probe_observations_path
    if probe_path_cfg:
        from pathlib import Path
        from kernel_optimizer.project.project_slopes import build_slope_views_from_probe_records
        p = Path(probe_path_cfg)
        if not p.is_absolute():
            p = search.output / p
        probe_payload = json.loads(p.read_text(encoding="utf-8"))
        slope_views = build_slope_views_from_probe_records(probe_payload)
        common["performance-slopes.json"] = json.dumps(slope_views["performance_slopes"], indent=2)
        common["resource-slopes.json"] = json.dumps(slope_views["resource_slopes"], indent=2)
    prompt = load_prompt(search.config, "optimizer")
    if search.config.project_defaults.optimizer_diagnostics:
        from kernel_optimizer.project import optimizer_diagnostics
        common["optimizer-diagnostics.json"] = optimizer_diagnostics.capability(
            search, parent, allowed_scopes, [g["id"] for g in eligible], trial_root,
            max_probes=search.config.project_defaults.optimizer_diagnostics_budget)
        common["optimizer-diagnostics-contract.md"] = optimizer_diagnostics.contract_text(
            allow_exploratory_microbench=search.config.project_defaults.allow_exploratory_microbench
        )
        prompt = prompt + optimizer_diagnostics.AUTHORING_INSTRUCTION
    if search.config.project_defaults.mechanism_ledger:
        from kernel_optimizer.project.feedback import build_mechanism_ledger
        common["mechanism-ledger.json"] = json.dumps(
            build_mechanism_ledger(search.output, current_revision=parent.id), indent=2)
    routed = view_feedback(route(feedback, current_revision=parent.id, registry=registry), feedback_view)

    def validator(path):
        validate_joint_outputs(path, discovery, allowed_scopes, eligible)

    mb_dir = f"/tmp/kc_microbench/{trial_id}" if search.config.project_defaults.allow_exploratory_microbench else None
    with Runtime(search.config, log_dir=trial_root) as runtime:
        try:
            generated, receipt = ProjectAgents(runtime, search.store).generate(
                "optimizer", common, prompt,
                ("selection.json", "candidate.py", "proposal.json"), routed,
                validator=validator, microbench_dir=mb_dir)
        finally:
            if search.config.project_defaults.allow_exploratory_microbench:
                _cleanup_exploratory_microbench_procs(trial_id)
    selection = json.loads((generated / "selection.json").read_text())
    selection["affected_calls"] = sorted(expand_closure(set(selection["affected_calls"]), discovery))
    bundle, proposal = search.bundle_from_outputs(generated, selection, parent, discovery, trial_id)
    # One actual generation: the receipt below is the session that produced all
    # three files, so no second selector/candidate generation is implied or counted.
    metadata = {"trial": trial_id, "selection": selection, "proposal": proposal,
                "optimization_mode": "joint", "optimizer_agent": receipt, "generations": 1,
                "experiment_policy": policy}
    write_json(trial_root / "generated.json", {**metadata, "bundle": bundle.model_dump(mode="json")})
    return search._evaluate_generated(bundle, metadata, discovery)
