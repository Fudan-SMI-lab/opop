#!/usr/bin/env python3
"""Controlled A2 Single-GPU +NCU vs. No-NCU Ablation Runner (ICML 2027, v8).

Prepares the single-GPU non-capacity-bound benchmark once (--prepare-only), then
forks N independent real-agent replicates across 2 controlled arms:
  - no_ncu   : configs/ablation_a2_no_ncu.yaml (Pass-2 timing only, no PMU/NCU, no diagnostics)
  - with_ncu : configs/v8_project.yaml         (Pass-2 PMU + targeted NCU microarchitecture + diagnostics)

Idempotent/resumable and writes paper-ready mean±std JSON summary to a2_summary.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import statistics
import subprocess
import time
from typing import Any

from kernel_optimizer.project.agent_metrics import summarize_run

ARM_CONFIGS = {
    "no_ncu": "configs/ablation_a2_no_ncu.yaml",
    "with_ncu": "configs/v8_project.yaml",
}


def _mean_std(vals: list[float | None]) -> dict[str, Any]:
    clean = [float(v) for v in vals if isinstance(v, (int, float))]
    if not clean:
        return {"n": 0, "mean": None, "std": None, "values": []}
    return {
        "n": len(clean),
        "mean": round(statistics.mean(clean), 4),
        "std": round(statistics.stdev(clean), 4) if len(clean) > 1 else 0.0,
        "values": [round(x, 4) for x in clean],
    }


def aggregate_a2(output_root: Path, arms: list[str], replicates: int) -> dict[str, Any]:
    per_arm: dict[str, Any] = {}
    for arm in arms:
        reps = []
        for rep in range(1, replicates + 1):
            rdir = output_root / f"{arm}_rep{rep}"
            if (rdir / "trials").is_dir():
                reps.append(summarize_run(rdir))
        per_arm[arm] = {
            "replicates_completed": len(reps),
            "valid_candidate_rate": _mean_std([r.get("valid_candidate_rate") for r in reps]),
            "accepted_rate": _mean_std([r.get("accepted_rate") for r in reps]),
            "cumulative_speedup_x": _mean_std([r.get("cumulative_speedup_x") for r in reps]),
            "best_gain_pct": _mean_std([r.get("best_gain_pct") for r in reps]),
            "in_session_self_correction_rate": _mean_std([r.get("in_session_self_correction_rate") for r in reps]),
            "reported_cost": _mean_std([(r.get("agent_overhead") or {}).get("reported_cost") for r in reps]),
            "per_replicate": reps,
        }
    return {
        "schema_version": "icml-a2-ncu-ablation.v1",
        "output_root": str(output_root),
        "arms": per_arm,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--arms", nargs="+", default=["no_ncu", "with_ncu"], choices=list(ARM_CONFIGS))
    parser.add_argument("--replicates", type=int, default=3)
    parser.add_argument("--rounds", type=int, default=1)
    args = parser.parse_args()

    repo_root = args.repo_root.resolve()
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    base_run = output_root / "_prepared_base"

    # Prepare frozen evaluator once (without discovery, so both arms run clean independent discovery).
    if not (base_run / "prepared.json").is_file():
        if base_run.exists():
            shutil.rmtree(base_run)
        prep_cmd = [
            "kernel-opt",
            "--config", str(repo_root / "configs" / "v8_project.yaml"),
            "-o", f"opencode.launch_cwd={repo_root}",
            "optimize-project",
            "--request", str(args.request.resolve()),
            "--output", str(base_run),
            "--prepare-only",
        ]
        print(f"[A2] PREPARE: {' '.join(prep_cmd)}", flush=True)
        rc = subprocess.run(prep_cmd, cwd=str(repo_root)).returncode
        if rc != 0:
            return rc

    prepared = json.loads((base_run / "prepared.json").read_text(encoding="utf-8"))
    if prepared.get("status") != "prepared":
        print(f"[A2] Prepare failed: {prepared.get('status')}", flush=True)
        return 2
    baseline_rev = prepared["revision"]

    for rep in range(1, args.replicates + 1):
        for arm in args.arms:
            out_dir = output_root / f"{arm}_rep{rep}"
            existing = list((out_dir / "trials").glob("*/result.json")) if (out_dir / "trials").is_dir() else []
            if len(existing) >= args.rounds:
                print(f"[A2] SKIP {arm}_rep{rep}", flush=True)
                continue
            if out_dir.exists():
                shutil.rmtree(out_dir)
            cmd = [
                "kernel-opt",
                "--config", str(repo_root / ARM_CONFIGS[arm]),
                "-o", f"opencode.launch_cwd={repo_root}",
                "optimize-project",
                "--request", str(args.request.resolve()),
                "--branch-from", str(base_run),
                "--branch-revision", baseline_rev,
                "--output", str(out_dir),
                "--rounds", str(args.rounds),
            ]
            t0 = time.time()
            print(f"[A2] START {arm}_rep{rep}", flush=True)
            rc = subprocess.run(cmd, cwd=str(repo_root)).returncode
            print(f"[A2] END {arm}_rep{rep} rc={rc} elapsed={round(time.time() - t0, 1)}s", flush=True)
            summary = aggregate_a2(output_root, args.arms, args.replicates)
            (output_root / "a2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    final_summary = aggregate_a2(output_root, args.arms, args.replicates)
    (output_root / "a2_summary.json").write_text(json.dumps(final_summary, indent=2), encoding="utf-8")
    print(json.dumps(final_summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
