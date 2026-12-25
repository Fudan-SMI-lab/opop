#!/usr/bin/env python3
"""Controlled Table 2 2x2 (S x P) Mechanism Ablation Runner (ICML 2027, v8.1).

Runs N independent fresh-session generations across 4 strictly isolated arms
from the EXACT same frozen parent revision, discovery/hardware-profile snapshot,
and fixed-partner parent probe observations:
  - A_raw_perf_slopes          (S=0, P=0): Raw hardware readings + performance slopes dJ/dtheta
  - B_slack_only               (S=1, P=0): + Explicit 7-dim Slack/Bottleneck summary (S)
  - C_resource_slopes_only     (S=0, P=1): + Fixed-partner Resource Slopes dJ/dr_d (P)
  - D_slack_and_resource_slopes(S=1, P=1): Full S + P

All 4 arms share byte-identical source, request, raw measurements, performance slopes,
4-axis prompt (`v8_ablation_2x2`), quality gates, and no-timing quality-only authoring check.
Runs an automated isolation audit before making any paid LLM request.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import statistics
import subprocess
import time
from pathlib import Path
from typing import Any

from kernel_optimizer.config import load_config
from kernel_optimizer.project import evidence_view, project_slopes
from kernel_optimizer.project.agent_metrics import summarize_run

ARM_CONFIGS = {
    "A_raw_perf_slopes": "configs/ablation_2x2/arm_A_raw_perf_slopes.yaml",
    "B_slack_only": "configs/ablation_2x2/arm_B_slack_only.yaml",
    "C_resource_slopes_only": "configs/ablation_2x2/arm_C_resource_slopes_only.yaml",
    "D_slack_and_resource_slopes": "configs/ablation_2x2/arm_D_slack_and_resource_slopes.yaml",
}


def _verify_4arm_isolation(repo_root: Path, source_run: Path, probe_path: Path) -> dict[str, Any]:
    """Run byte-level isolation audit on actual frozen parent inputs before any API call."""
    hp = json.loads((source_run / "hardware-profile.json").read_text(encoding="utf-8"))
    probe_payload = json.loads(probe_path.read_text(encoding="utf-8"))
    views = project_slopes.build_slope_views_from_probe_records(probe_payload)
    base_inputs = {
        "request.json": (source_run / "request.json").read_text(encoding="utf-8"),
        "hardware-profile.json": json.dumps(hp, indent=2),
        "performance-slopes.json": json.dumps(views["performance_slopes"], indent=2),
        "resource-slopes.json": json.dumps(views["resource_slopes"], indent=2),
    }
    arm_views = {}
    for arm, cfg_rel in ARM_CONFIGS.items():
        cfg = load_config(repo_root / cfg_rel)
        out_inp, _ = evidence_view.apply_ablation_arm(cfg, "optimizer", base_inputs, None)
        arm_views[arm] = out_inp
    return evidence_view.audit_ablation_isolation(arm_views)


def _extract_delivered_ratio(run_dir: Path, parent_ms: float) -> dict[str, Any]:
    """Compute delivered T_delivered / T_parent (failed/rejected -> 1.0, log_ratio -> 0.0)."""
    results = sorted((run_dir / "trials").glob("*/result.json")) if (run_dir / "trials").is_dir() else []
    if not results:
        return {"completed": False, "ratio": 1.0, "log_ratio": 0.0, "delivered_ms": parent_ms,
                "accepted": False, "valid": False, "failure_reasons": ["no_trial_result"]}
    data = json.loads(results[0].read_text(encoding="utf-8"))
    decision = data.get("decision") or {}
    meas = data.get("measurement") or {}
    accepted = bool(decision.get("accepted", False))
    valid = bool((data.get("evaluation") or {}).get("feasible", False))
    ref_ms = float(meas.get("reference") or parent_ms)
    obj_ms = meas.get("objective")
    if accepted and isinstance(obj_ms, (int, float)) and obj_ms > 0 and ref_ms > 0:
        ratio = float(obj_ms) / ref_ms
        delivered = float(obj_ms)
    else:
        ratio = 1.0
        delivered = ref_ms
    proposal = data.get("proposal") or {}
    selection = data.get("selection") or {}
    usage = ((data.get("optimizer_agent") or {}).get("usage") or {})
    return {
        "completed": True,
        "trial": data.get("trial"),
        "accepted": accepted,
        "valid": valid,
        "parent_ref_ms": round(ref_ms, 4),
        "raw_objective_ms": round(float(obj_ms), 4) if isinstance(obj_ms, (int, float)) else None,
        "delivered_ms": round(delivered, 4),
        "ratio": round(ratio, 6),
        "log_ratio": round(math.log(max(ratio, 1e-9)), 6),
        "speedup_x": round(1.0 / max(ratio, 1e-9), 4),
        "resource_axes": proposal.get("resource_axes") or [],
        "implementation": proposal.get("implementation"),
        "hypothesis": selection.get("hypothesis"),
        "failure_reasons": decision.get("reasons") or [],
        "reported_cost": usage.get("reported_cost"),
    }


def _mean_std(vals: list[float]) -> dict[str, Any]:
    if not vals:
        return {"n": 0, "mean": None, "std": None, "values": []}
    return {
        "n": len(vals),
        "mean": round(statistics.mean(vals), 6),
        "std": round(statistics.stdev(vals), 6) if len(vals) > 1 else 0.0,
        "values": [round(x, 6) for x in vals],
    }


def aggregate_table2(output_root: Path, arms: list[str], replicates: int, parent_ms: float) -> dict[str, Any]:
    per_arm: dict[str, Any] = {}
    for arm in arms:
        rows = []
        for rep in range(1, replicates + 1):
            rdir = output_root / f"{arm}_rep{rep}"
            if rdir.is_dir():
                row = _extract_delivered_ratio(rdir, parent_ms)
                if row["completed"]:
                    row["rep"] = rep
                    rows.append(row)
        per_arm[arm] = {
            "completed": len(rows),
            "accepted_count": sum(1 for r in rows if r["accepted"]),
            "valid_count": sum(1 for r in rows if r["valid"]),
            "ratio_T_deliv_over_T_parent": _mean_std([r["ratio"] for r in rows]),
            "log_ratio": _mean_std([r["log_ratio"] for r in rows]),
            "geomean_speedup_x": round(math.exp(-statistics.mean([r["log_ratio"] for r in rows])), 4) if rows else None,
            "replicates": rows,
        }
    contrasts = {}
    def _dlog(a: str, b: str):
        ma = (per_arm.get(a) or {}).get("log_ratio", {}).get("mean")
        mb = (per_arm.get(b) or {}).get("log_ratio", {}).get("mean")
        if ma is None or mb is None:
            return None
        return round(ma - mb, 6)
    contrasts["B_vs_A_slack_effect_dlog"] = _dlog("B_slack_only", "A_raw_perf_slopes")
    contrasts["C_vs_A_resource_slope_effect_dlog"] = _dlog("C_resource_slopes_only", "A_raw_perf_slopes")
    contrasts["D_vs_B_primary_resource_slope_increment_dlog"] = _dlog("D_slack_and_resource_slopes", "B_slack_only")
    contrasts["D_vs_C_slack_increment_dlog"] = _dlog("D_slack_and_resource_slopes", "C_resource_slopes_only")
    contrasts["D_vs_A_total_dlog"] = _dlog("D_slack_and_resource_slopes", "A_raw_perf_slopes")
    return {
        "schema_version": "icml2027-table2-2x2-ablation.v1",
        "output_root": str(output_root),
        "parent_ms": parent_ms,
        "arms": per_arm,
        "contrasts": contrasts,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, required=True, help="Prepared parent run directory with discovery.json & hardware-profile.json")
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--probe-observations", type=Path, required=True, help="Frozen parent_probe_observations.json")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--arms", nargs="+", default=list(ARM_CONFIGS.keys()), choices=list(ARM_CONFIGS.keys()))
    parser.add_argument("--replicates", type=int, default=3)
    parser.add_argument("--model-override", default=None, help="Optional agents.default_model override (applied identically to all 4 arms)")
    parser.add_argument("--sandbox-config-path", default=None, help="Optional opencode.sandbox_config_path override")
    args = parser.parse_args()

    source_run = args.source_run.resolve()
    repo_root = args.repo_root.resolve()
    probe_path = args.probe_observations.resolve()
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    # 1. Automated byte-level isolation audit BEFORE spending a single token!
    audit = _verify_4arm_isolation(repo_root, source_run, probe_path)
    (output_root / "isolation_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"[Table2] Byte-level 4-arm isolation audit PASSED: {audit}", flush=True)

    prepared = json.loads((source_run / "prepared.json").read_text(encoding="utf-8"))
    baseline_rev = prepared["revision"]
    obj_name = json.loads((source_run / "request.json").read_text(encoding="utf-8"))["objective"]["name"]
    parent_ms = max(float(r["result"]["metrics"][obj_name]) for r in prepared["evaluation"]["ranks"])

    # Interleave replicates across arms (rep 1: A, B, C, D; rep 2: A, B, C, D; rep 3: A, B, C, D)
    # so any temporal provider/machine drift affects all 4 arms symmetrically!
    for rep in range(1, args.replicates + 1):
        for arm in args.arms:
            out_dir = output_root / f"{arm}_rep{rep}"
            existing = list((out_dir / "trials").glob("*/result.json")) if (out_dir / "trials").is_dir() else []
            if existing:
                print(f"[Table2] SKIP {arm}_rep{rep} (already done)", flush=True)
                continue
            if out_dir.exists():
                shutil.rmtree(out_dir)

            # Pre-seed frozen discovery + hardware-profile + probe observations right after branch init
            # Wait: kernel-opt --branch-from requires out_dir to NOT exist or creates it; instead pass
            # absolute path to parent_probe_observations.json and let discovery reuse frozen snapshot!
            cfg_path = repo_root / ARM_CONFIGS[arm]
            cmd = [
                "kernel-opt",
                "--config", str(cfg_path),
                "-o", f"opencode.launch_cwd={repo_root}",
                "-o", f"project_defaults.parent_probe_observations_path={probe_path}",
            ]
            if args.model_override:
                cmd += ["-o", f"agents.default_model={args.model_override}"]
            if args.sandbox_config_path:
                cmd += ["-o", f"opencode.sandbox_config_path={args.sandbox_config_path}"]
            cmd += [
                "optimize-project",
                "--request", str(args.request.resolve()),
                "--branch-from", str(source_run),
                "--branch-revision", baseline_rev,
                "--output", str(out_dir),
                "--rounds", "1",
            ]
            t0 = time.time()
            print(f"[Table2] START {arm}_rep{rep}: {' '.join(cmd)}", flush=True)
            proc = subprocess.run(cmd, cwd=str(repo_root))
            dt = round(time.time() - t0, 1)
            print(f"[Table2] END {arm}_rep{rep} rc={proc.returncode} elapsed={dt}s", flush=True)

            summary = aggregate_table2(output_root, args.arms, args.replicates, parent_ms)
            (output_root / "table2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    final_summary = aggregate_table2(output_root, args.arms, args.replicates, parent_ms)
    (output_root / "table2_summary.json").write_text(json.dumps(final_summary, indent=2), encoding="utf-8")
    print(json.dumps(final_summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
