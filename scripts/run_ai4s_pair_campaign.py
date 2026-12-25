#!/usr/bin/env python3
"""Symmetrical AI4S Campaign Runner (KernelCompass vs Vanilla Agent, same frozen evaluator).

For each specified AI4S task:
  1. Prepares the frozen evaluator ONCE (`prepare_only`) with `v8_project.yaml`
     so BOTH KernelCompass and Vanilla Agent share the exact same frozen
     `opop_adapter.py`, `controls/` reference tensors, and held-out sets.
  2. Runs `KernelCompass` (`configs/v8_project.yaml`, N rounds) via `--reuse-evaluator`.
  3. Runs `Vanilla Agent` (`configs/v8_vanilla_baseline.yaml`, N rounds) via `--reuse-evaluator`.
  4. Writes a live aggregated JSON report after every task.

Fully idempotent & resumable; pair with `scripts/experiment_supervisor.py`.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

from kernel_optimizer.project.agent_metrics import summarize_run

AI4S_TASKS = {
    "s1_1_fno3d": "benchmarks/ai4s/s1_1_fno3d/request.json",
    "s1_2_m3v2": "benchmarks/m3_halo3d_v2/request.json",
    "s2_1_mace": "benchmarks/ai4s/s2_1_mace/request.json",
    "s3_1_pyseqm": "benchmarks/ai4s/s3_1_pyseqm/request.json",
    "s4_1_openfold": "benchmarks/ai4s/s4_1_openfold_dap/request.json",
    "s5_1_sfno": "benchmarks/ai4s/s5_1_dist_sfno/request.json",
}


def _completed_trials(run_dir: Path) -> int:
    if not (run_dir / "trials").is_dir():
        return 0
    return len(list((run_dir / "trials").glob("*/result.json")))


def _run_cmd(cmd: list[str], cwd: Path, label: str) -> int:
    t0 = time.time()
    print(f"[AI4S] START {label}: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=str(cwd))
    dt = round(time.time() - t0, 1)
    print(f"[AI4S] END {label} rc={proc.returncode} elapsed={dt}s", flush=True)
    return proc.returncode


def aggregate(output_root: Path, tasks: list[str]) -> dict[str, Any]:
    rows: dict[str, Any] = {}
    for t in tasks:
        entry: dict[str, Any] = {}
        for method in ("kc", "vanilla"):
            rdir = output_root / f"{t}_{method}"
            if (rdir / "trials").is_dir():
                entry[method] = summarize_run(rdir)
            else:
                entry[method] = {"status": "not_started"}
        rows[t] = entry
    return {"schema_version": "icml2027-ai4s-table5.v1", "tasks": rows}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", required=True, choices=list(AI4S_TASKS.keys()))
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--model-override", default=None, help="Override agents.default_model identically for prepare, KC, and Vanilla")
    parser.add_argument("--sandbox-config-path", default=None, help="Optional opencode.sandbox_config_path override")
    parser.add_argument("--reuse-eval-map", default="{}", help='Optional JSON map of {"task": "/path/to/prepared_run"}')
    args = parser.parse_args()

    repo_root = args.repo_root.resolve()
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    reuse_map = json.loads(args.reuse_eval_map)

    extra_o = ["-o", f"opencode.launch_cwd={repo_root}"]
    if args.model_override:
        extra_o += ["-o", f"agents.default_model={args.model_override}"]
    if args.sandbox_config_path:
        extra_o += ["-o", f"opencode.sandbox_config_path={args.sandbox_config_path}"]

    for task in args.tasks:
        req_path = (repo_root / AI4S_TASKS[task]).resolve()
        # 1. Shared frozen evaluator preparation
        if task in reuse_map and (Path(reuse_map[task]) / "prepared.json").is_file():
            eval_source = Path(reuse_map[task]).resolve()
            print(f"[AI4S] Reusing frozen evaluator for {task}: {eval_source}", flush=True)
        else:
            eval_source = output_root / f"{task}_prepared"
            if not (eval_source / "prepared.json").is_file() or json.loads((eval_source / "prepared.json").read_text()).get("status") != "prepared":
                if eval_source.exists():
                    shutil.rmtree(eval_source)
                rc = _run_cmd([
                    "kernel-opt", "--config", str(repo_root / "configs/v8_project.yaml"),
                    *extra_o,
                    "optimize-project",
                    "--request", str(req_path),
                    "--output", str(eval_source),
                    "--prepare-only",
                ], repo_root, f"{task}:prepare")
                if rc != 0:
                    print(f"[AI4S] WARN: prepare failed for {task} (rc={rc}), skipping task", flush=True)
                    continue

        # 2. Run KernelCompass (v8_project.yaml) & Vanilla (v8_vanilla_baseline.yaml)
        for method, cfg_rel in (("kc", "configs/v8_project.yaml"), ("vanilla", "configs/v8_vanilla_baseline.yaml")):
            run_dir = output_root / f"{task}_{method}"
            done_n = _completed_trials(run_dir)
            if done_n >= args.rounds:
                print(f"[AI4S] SKIP {task}_{method} ({done_n}/{args.rounds} rounds already done)", flush=True)
                continue
            if done_n > 0 and (run_dir / "prepared.json").is_file():
                # Resume remaining rounds cleanly
                rem = args.rounds - done_n
                cmd = [
                    "kernel-opt", "--config", str(repo_root / cfg_rel),
                    *extra_o,
                    "optimize-project",
                    "--request", str(req_path),
                    "--output", str(run_dir),
                    "--resume",
                    "--rounds", str(rem),
                ]
            else:
                if run_dir.exists():
                    shutil.rmtree(run_dir)
                cmd = [
                    "kernel-opt", "--config", str(repo_root / cfg_rel),
                    *extra_o,
                    "optimize-project",
                    "--request", str(req_path),
                    "--reuse-evaluator", str(eval_source),
                    "--output", str(run_dir),
                    "--rounds", str(args.rounds),
                ]
            _run_cmd(cmd, repo_root, f"{task}_{method}")

            # Clean giant failed-observations tensors to preserve disk space
            for p in run_dir.glob("jobs/*/run/failed-observations-rank-*.pt"):
                try:
                    p.unlink()
                except OSError:
                    pass

            summary = aggregate(output_root, args.tasks)
            (output_root / "ai4s_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    final = aggregate(output_root, args.tasks)
    (output_root / "ai4s_summary.json").write_text(json.dumps(final, indent=2), encoding="utf-8")
    print(json.dumps(final, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
