"""ICML 2027 Real-Agent Behavioral & Efficiency Metrics Aggregator (v8).

Pure offline analyzer over immutable RunStore trials, hardware profiles, and
in-session check/diagnostics logs. Computes paper-grade Agent metrics:
  1. Valid Candidate Rate (quality + coverage + contract validity)
  2. Positive-Gain & Accepted Rate
  3. Bottleneck Targeting Accuracy (overlap with Pass-2 critical-path sites)
  4. In-Session Self-Correction Rate (draft revisions via optimizer-check / diagnostics)
  5. Cross-Round Mechanism Diversity & Compositional Stacking (axes A/B/C/D + requires)
  6. Agent Overhead Accounting (generations, repairs, tokens, probes, wall-clock)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def summarize_run(run_dir: Path) -> dict[str, Any]:
    run_dir = Path(run_dir)
    trials_root = run_dir / "trials"
    trial_dirs = sorted(
        [p for p in trials_root.glob("*") if p.is_dir() and (p / "result.json").is_file()],
        key=lambda p: (p / "result.json").stat().st_mtime,
    ) if trials_root.is_dir() else []

    total = len(trial_dirs)
    valid_count = 0
    accepted_count = 0
    positive_gain_count = 0
    compositional_stack_count = 0
    in_session_probe_sessions = 0
    in_session_self_corrected = 0
    total_check_probes = 0
    total_diag_probes = 0
    total_generations = 0
    total_repairs = 0
    tokens = {"input": 0, "output": 0, "reasoning": 0, "cache_read": 0, "cache_write": 0}
    reported_cost = 0.0
    axes_seen: dict[str, int] = {}
    portfolio_used_count = 0
    targeting_hits = 0
    targeting_denom = 0
    gains_pct: list[float] = []
    objectives: list[float] = []
    first_ref: float | None = None

    prepared = _load_json(run_dir / "prepared.json") or {}
    baseline_obj: float | None = None
    if isinstance(prepared, dict):
        req = _load_json(run_dir / "request.json") or {}
        obj_name = ((req.get("objective") or {}).get("name")) if isinstance(req, dict) else None
        ranks_eval = (prepared.get("evaluation") or {}).get("ranks") or []
        vals = []
        for rk in ranks_eval:
            m = (rk.get("result") or {}).get("metrics") or {}
            if obj_name and isinstance(m.get(obj_name), (int, float)):
                vals.append(float(m[obj_name]))
        if vals:
            baseline_obj = max(vals)

    discovery = _load_json(run_dir / "discovery.json") or {}
    hw_profile = discovery.get("hardware_profile") or _load_json(run_dir / "hardware-profile.json") or {}
    cp_kernel_names = set()
    for r in (hw_profile.get("critical_path") or {}).get("ranks", []):
        for tk in r.get("top_kernels", [])[:5]:
            cp_kernel_names.add(str(tk.get("name") or "").lower())
    comm_exposed = float((hw_profile.get("critical_path") or {}).get("max_comm_exposure_pct") or 0.0)

    for tdir in trial_dirs:
        res = _load_json(tdir / "result.json")
        if not isinstance(res, dict):
            continue
        decision = res.get("decision") or {}
        evaluation = res.get("evaluation") or {}
        measurement = res.get("measurement") or {}
        proposal = res.get("proposal") or {}
        selection = res.get("selection") or {}
        bundle = res.get("bundle") or {}

        is_valid = bool(evaluation.get("feasible", False))
        is_accepted = bool(decision.get("accepted", False))
        if is_valid:
            valid_count += 1
        if is_accepted:
            accepted_count += 1

        ref_val = measurement.get("reference")
        obj_val = measurement.get("objective")
        paired_gains = measurement.get("paired_gains") or []
        if paired_gains and all(g > 0 for g in paired_gains):
            positive_gain_count += 1
        if isinstance(ref_val, (int, float)) and first_ref is None and ref_val > 0:
            first_ref = float(ref_val)
        if isinstance(ref_val, (int, float)) and isinstance(obj_val, (int, float)) and ref_val > 0 and is_valid:
            gains_pct.append(round(100.0 * (ref_val - obj_val) / ref_val, 3))
            if is_accepted and obj_val > 0:
                objectives.append(float(obj_val))

        if proposal.get("requires"):
            compositional_stack_count += 1
        if proposal.get("hypothesis_portfolio"):
            portfolio_used_count += 1
        for ax in (proposal.get("resource_axes") or []):
            axes_seen[str(ax)] = axes_seen.get(str(ax), 0) + 1

        # Critical-path targeting heuristic: if communication is exposed (>25%) or top kernels match
        # selected groups/targets/rationale.
        if cp_kernel_names or comm_exposed > 0:
            targeting_denom += 1
            sel_text = (
                json.dumps(selection).lower()
                + " "
                + json.dumps(proposal).lower()
                + " "
                + json.dumps(bundle.get("calls") or []).lower()
            )
            comm_targeted = any(tok in sel_text for tok in (
                "c10d", "nccl", "allreduce", "allgather", "send", "recv", "comm", "ddp", "halo", "pcie", "wire", "exchange", "slab",
            ))
            compute_targeted = any(tok in sel_text for tok in ("triton", "sgemm", "gemm", "kernel", "stencil", "fused", "tensor", "fp16", "bf16"))
            if (
                (comm_exposed >= 25.0 and comm_targeted)
                or any(kn and kn[:12] in sel_text for kn in cp_kernel_names)
                or (comm_exposed < 25.0 and compute_targeted)
            ):
                targeting_hits += 1

        # Agent receipts & token overhead
        for role_key in ("optimizer_agent", "selection_agent", "candidate_agent"):
            receipt = res.get(role_key)
            if not isinstance(receipt, dict):
                continue
            total_generations += 1
            total_repairs += int(receipt.get("contract_repairs") or 0)
            usage = receipt.get("usage") or {}
            if isinstance(usage, dict):
                if isinstance(usage.get("reported_cost"), (int, float)):
                    reported_cost += float(usage["reported_cost"])
                tok = usage.get("tokens") if isinstance(usage.get("tokens"), dict) else usage
                tokens["input"] += int(tok.get("input_tokens") or tok.get("input") or 0)
                tokens["output"] += int(tok.get("output_tokens") or tok.get("output") or 0)
                tokens["reasoning"] += int(tok.get("reasoning_tokens") or tok.get("reasoning") or 0)
                tokens["cache_read"] += int(
                    tok.get("cache.read") or tok.get("cache_read_tokens") or tok.get("cache_read") or 0
                )
                tokens["cache_write"] += int(
                    tok.get("cache.write") or tok.get("cache_write_tokens") or tok.get("cache_write") or 0
                )

        # In-session self-correction tracking via optimizer-checks & optimizer-diagnostics
        check_results = [_load_json(p) for p in sorted((tdir / "optimizer-checks").glob("*/result.json"))] if (tdir / "optimizer-checks").is_dir() else []
        diag_results = [_load_json(p) for p in sorted((tdir / "optimizer-diagnostics").glob("*/result.json"))] if (tdir / "optimizer-diagnostics").is_dir() else []
        check_results = [r for r in check_results if isinstance(r, dict)]
        diag_results = [r for r in diag_results if isinstance(r, dict)]
        total_check_probes += len(check_results)
        total_diag_probes += len(diag_results)
        if check_results or diag_results:
            in_session_probe_sessions += 1
            probe_hashes = {
                (r.get("artifacts") or {}).get("candidate.py")
                for r in (*check_results, *diag_results)
                if (r.get("artifacts") or {}).get("candidate.py")
            }
            submitted_path = tdir / "submitted-candidate.py"
            final_hash = None
            if submitted_path.is_file():
                import hashlib
                final_hash = hashlib.sha256(submitted_path.read_bytes()).hexdigest()
            revised_after_probe = bool(final_hash and probe_hashes and (final_hash not in probe_hashes or len(probe_hashes) > 1))
            if revised_after_probe and is_valid:
                in_session_self_corrected += 1

    base_anchor = baseline_obj if baseline_obj is not None else first_ref
    best_obj = min(objectives) if objectives else None
    cum_speedup = round(base_anchor / best_obj, 3) if (base_anchor and best_obj and best_obj > 0) else None

    return {
        "schema_version": "icml-agent-metrics.v1",
        "run_dir": str(run_dir),
        "total_trials": total,
        "valid_candidate_count": valid_count,
        "valid_candidate_rate": round(valid_count / total, 4) if total else 0.0,
        "accepted_count": accepted_count,
        "accepted_rate": round(accepted_count / total, 4) if total else 0.0,
        "positive_gain_rate": round(positive_gain_count / total, 4) if total else 0.0,
        "baseline_objective": round(base_anchor, 4) if base_anchor is not None else None,
        "best_accepted_objective": round(best_obj, 4) if best_obj is not None else None,
        "cumulative_speedup_x": cum_speedup,
        "best_gain_pct": max(gains_pct) if gains_pct else None,
        "bottleneck_targeting_accuracy": round(targeting_hits / targeting_denom, 4) if targeting_denom else None,
        "in_session_probe_sessions": in_session_probe_sessions,
        "in_session_self_corrected_count": in_session_self_corrected,
        "in_session_self_correction_rate": round(in_session_self_corrected / in_session_probe_sessions, 4) if in_session_probe_sessions else None,
        "hypothesis_portfolio_usage_rate": round(portfolio_used_count / total, 4) if total else 0.0,
        "compositional_stacking_count": compositional_stack_count,
        "resource_axes_distribution": axes_seen,
        "agent_overhead": {
            "total_generations": total_generations,
            "total_contract_repairs": total_repairs,
            "optimizer_check_probes": total_check_probes,
            "optimizer_diagnostics_probes": total_diag_probes,
            "tokens": tokens,
            "reported_cost": round(reported_cost, 4),
            "generations_per_accepted": round(total_generations / accepted_count, 2) if accepted_count else None,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize_run(args.run_dir), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
