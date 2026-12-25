#!/usr/bin/env python3
"""Run fair Vanilla Agent baselines for Table 4a (M1 3R, M2-Prefill 2R, M2-Decode 2R) on box1.

Reuses the EXACT frozen evaluators (`opop_adapter.py`, `request.json`, quality thresholds)
from the verified KernelCompass v8 runs, changing ONLY the config to `configs/v8_vanilla_baseline.yaml`.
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

TASKS = [
    ("m1_ddp_gpt2", "benchmarks/m1_ddp_gpt2/request.json", "/home/ubuntu/kc-runs/m1_ddp_gpt2_v8", 3),
    ("m2_qwen3_prefill", "benchmarks/m2_qwen_tp2/request_prefill.json", "/home/ubuntu/kc-runs/m2_qwen3_prefill_v8", 2),
    ("m2_qwen3_decode", "benchmarks/m2_qwen_tp2/request_decode.json", "/home/ubuntu/kc-runs/m2_qwen3_decode_v8", 2),
]


def _completed_trials(run_dir: Path) -> int:
    if not (run_dir / "trials").is_dir():
        return 0
    return len(list((run_dir / "trials").glob("*/result.json")))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=Path("/home/ubuntu/kc-runs/table4_vanilla"))
    parser.add_argument("--repo-root", type=Path, default=Path("/home/ubuntu/opop-v8"))
    parser.add_argument("--model-override", default=None)
    parser.add_argument("--sandbox-config-path", default=None)
    args = parser.parse_args()

    repo_root = args.repo_root.resolve()
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    cfg = repo_root / "configs/v8_vanilla_baseline.yaml"

    extra_o = ["-o", f"opencode.launch_cwd={repo_root}"]
    if args.model_override:
        extra_o += ["-o", f"agents.default_model={args.model_override}"]
    if args.sandbox_config_path:
        extra_o += ["-o", f"opencode.sandbox_config_path={args.sandbox_config_path}"]

    summary: dict[str, Any] = {"schema_version": "icml2027-table4-vanilla.v1", "tasks": {}}
    for name, req_rel, src_eval, rounds in TASKS:
        run_dir = output_root / f"{name}_vanilla"
        done_n = _completed_trials(run_dir)
        if done_n >= rounds:
            print(f"[T4-Vanilla] SKIP {name} ({done_n}/{rounds} already done)", flush=True)
        else:
            req_path = (repo_root / req_rel).resolve()
            if done_n > 0 and (run_dir / "prepared.json").is_file():
                cmd = [
                    "kernel-opt", "--config", str(cfg), *extra_o,
                    "optimize-project", "--request", str(req_path),
                    "--output", str(run_dir), "--resume", "--rounds", str(rounds - done_n),
                ]
            else:
                if run_dir.exists():
                    shutil.rmtree(run_dir)
                cmd = [
                    "kernel-opt", "--config", str(cfg), *extra_o,
                    "optimize-project", "--request", str(req_path),
                    "--reuse-evaluator", src_eval,
                    "--output", str(run_dir), "--rounds", str(rounds),
                ]
            t0 = time.time()
            print(f"[T4-Vanilla] START {name}: {' '.join(cmd)}", flush=True)
            proc = subprocess.run(cmd, cwd=str(repo_root))
            print(f"[T4-Vanilla] END {name} rc={proc.returncode} elapsed={round(time.time() - t0, 1)}s", flush=True)
            for p in run_dir.glob("jobs/*/run/failed-observations-rank-*.pt"):
                try:
                    p.unlink()
                except OSError:
                    pass
        if (run_dir / "trials").is_dir():
            summary["tasks"][name] = summarize_run(run_dir)
        (output_root / "table4_vanilla_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
