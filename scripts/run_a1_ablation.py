#!/usr/bin/env python3
"""Controlled A1 Multi-GPU Feedback Ablation Runner (ICML 2027, v8).

Runs N independent real-agent replicates across 3 controlled feedback arms
forked from the exact same frozen prepared baseline revision (--branch-from):
  - raw          : configs/ablation_a1_raw.yaml          (no hardware-profile, no Pass-2 PMU, no diagnostics)
  - v7_perturbed : configs/ablation_a1_v7_perturbed.yaml (Pass-1 hooked timing + v7 structured evidence)
  - v8_clean_pmu : configs/v8_project.yaml               (Pass-2 zero-hook PMU + 7-dim Slack Matrix + diagnostics)

Idempotent/resumable and writes a paper-ready mean±std JSON summary after every replicate.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time
from typing import Any

from kernel_optimizer.project.agent_metrics import summarize_run

ARM_CONFIGS = {
    "raw": "configs/ablation_a1_raw.yaml",
    "v7_perturbed": "configs/ablation_a1_v7_perturbed.yaml",
    "v8_clean_pmu": "configs/v8_project.yaml",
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


def aggregate_ablation(output_root: Path, arms: list[str], replicates: int) -> dict[str, Any]:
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
            "positive_gain_rate": _mean_std([r.get("positive_gain_rate") for r in reps]),
            "cumulative_speedup_x": _mean_std([r.get("cumulative_speedup_x") for r in reps]),
            "best_gain_pct": _mean_std([r.get("best_gain_pct") for r in reps]),
            "bottleneck_targeting_accuracy": _mean_std([r.get("bottleneck_targeting_accuracy") for r in reps]),
            "in_session_self_correction_rate": _mean_std([r.get("in_session_self_correction_rate") for r in reps]),
            "reported_cost": _mean_std([(r.get("agent_overhead") or {}).get("reported_cost") for r in reps]),
            "per_replicate": reps,
        }
    return {
        "schema_version": "icml-a1-ablation.v1",
        "output_root": str(output_root),
        "arms": per_arm,
    }


def _cleanup_failed_obs(run_dir: Path) -> None:
    for p in run_dir.glob("jobs/jcheck-*/run/failed-observations-rank-*.pt"):
        try:
            p.unlink()
        except OSError:
            pass


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, required=True)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--baseline-revision", default=None)
    parser.add_argument("--arms", nargs="+", default=["raw", "v7_perturbed", "v8_clean_pmu"], choices=list(ARM_CONFIGS))
    parser.add_argument("--replicates", type=int, default=3)
    parser.add_argument("--rounds", type=int, default=1)
    args = parser.parse_args()

    source_run = args.source_run.resolve()
    repo_root = args.repo_root.resolve()
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    baseline_rev = args.baseline_revision
    if not baseline_rev:
        prepared = json.loads((source_run / "prepared.json").read_text(encoding="utf-8"))
        baseline_rev = prepared["revision"]

    print(f"[A1] source={source_run} baseline_rev={baseline_rev[:12]} arms={args.arms} reps={args.replicates} rounds={args.rounds}", flush=True)

    for rep in range(1, args.replicates + 1):
        for arm in args.arms:
            out_dir = output_root / f"{arm}_rep{rep}"
            existing_trials = list((out_dir / "trials").glob("*/result.json")) if (out_dir / "trials").is_dir() else []
            if len(existing_trials) >= args.rounds:
                print(f"[A1] SKIP {arm}_rep{rep} (already has {len(existing_trials)} completed trials)", flush=True)
                continue
            if out_dir.exists():
                import shutil
                shutil.rmtree(out_dir)

            cfg_path = repo_root / ARM_CONFIGS[arm]
            cmd = [
                "kernel-opt",
                "--config", str(cfg_path),
                "-o", f"opencode.launch_cwd={repo_root}",
                "optimize-project",
                "--request", str(args.request.resolve()),
                "--branch-from", str(source_run),
                "--branch-revision", baseline_rev,
                "--output", str(out_dir),
                "--rounds", str(args.rounds),
            ]
            t0 = time.time()
            print(f"[A1] START {arm}_rep{rep}: {' '.join(cmd)}", flush=True)
            proc = subprocess.run(cmd, cwd=str(repo_root))
            dt = round(time.time() - t0, 1)
            _cleanup_failed_obs(out_dir)
            print(f"[A1] END {arm}_rep{rep} rc={proc.returncode} elapsed={dt}s", flush=True)

            summary = aggregate_ablation(output_root, args.arms, args.replicates)
            (output_root / "a1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    final_summary = aggregate_ablation(output_root, args.arms, args.replicates)
    (output_root / "a1_summary.json").write_text(json.dumps(final_summary, indent=2), encoding="utf-8")
    print(json.dumps(final_summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
