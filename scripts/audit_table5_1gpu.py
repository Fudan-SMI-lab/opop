#!/usr/bin/env python3
"""Zero-API direct same-baseline + cold-start + peak-HBM verification for Table 5 1-GPU AI4S tasks on box2:
  - S1.1 neuraloperator 3D FNO
  - S2.1 mace-torch (E+F, autograd required!)
  - S3.1 LANL PYSEQM PM3 SCF (fp64, internal backward required!)

Run on box2:
  ~/venvs/v7/bin/python scripts/audit_table5_1gpu.py --output /home/ubuntu/opop-v8/results/table5_1gpu_direct_audit.json
"""
from __future__ import annotations

import argparse
import json
import shutil
import statistics
import time
from pathlib import Path
from typing import Any

import torch

from kernel_optimizer.models.project import ExecutionPlan, ProjectContract
from kernel_optimizer.project.aggregation import rank_requirements
from kernel_optimizer.project.binding import BindingSession
from kernel_optimizer.project.evaluation import load_adapter, load_bundle_specs
from kernel_optimizer.project.resource_lifecycle import ResourceCleanupStack
from kernel_optimizer.project.transactions import RevisionStore
from kernel_optimizer.store.run_store import RunStore


def _find_adapter(run_root: Path) -> Path:
    for p in (run_root / "project" / "opop_adapter.py", run_root / "evaluator" / "opop_adapter.py", run_root / "opop_adapter.py"):
        if p.is_file():
            return p
    return next(run_root.rglob("opop_adapter.py"))


def _rel_l2_tree(a: Any, b: Any) -> float:
    worst = 0.0
    if isinstance(b, torch.Tensor) and b.is_floating_point():
        af, bf = a.detach().double().cpu(), b.detach().double().cpu()
        return float((af - bf).norm().item() / max(float(bf.norm().item()), 1e-12))
    if isinstance(b, dict):
        for k in b:
            worst = max(worst, _rel_l2_tree(a[k], b[k]))
    elif isinstance(b, (list, tuple)):
        for x, y in zip(a, b):
            worst = max(worst, _rel_l2_tree(x, y))
    return worst


def _max_abs_tree(a: Any, b: Any) -> float:
    worst = 0.0
    if isinstance(b, torch.Tensor) and b.is_floating_point():
        return float((a.detach().double().cpu() - b.detach().double().cpu()).abs().max().item())
    if isinstance(b, dict):
        for k in b:
            worst = max(worst, _max_abs_tree(a[k], b[k]))
    elif isinstance(b, (list, tuple)):
        for x, y in zip(a, b):
            worst = max(worst, _max_abs_tree(x, y))
    return worst


def _eval_one(run_root: Path | None, eval_base: Path, *, use_no_grad: bool) -> dict[str, Any]:
    request = json.loads((eval_base / "request.json").read_text(encoding="utf-8"))
    adapter = load_adapter(_find_adapter(eval_base))
    ctx = {"rank": 0, "world_size": 1, "local_rank": 0, "device": "cuda:0", "output": "/tmp/t5_1g_out"}
    bundles: list[dict] = []
    if run_root is not None:
        store = RunStore.open(run_root)
        revs = RevisionStore(store)
        rev = revs.current()
        tmp_base = Path(f"/tmp/t5_1g_audit_{run_root.name}")
        if tmp_base.exists():
            shutil.rmtree(tmp_base)
        revs.materialize(rev, tmp_base)
        contract = revs.load(rev.contract_ref, ProjectContract)
        for ident in rev.bundles:
            b = revs.bundle(ident)
            if b.installer is None:
                continue
            bundles.append({
                "id": ident,
                "file": str(tmp_base / b.installer),
                "parameters": b.parameters,
                "specs_path": str(tmp_base / Path(b.installer).with_suffix(".targets.json")),
                "expected_calls": list(b.calls),
                "expected_calls_by_rank": rank_requirements(
                    b,
                    revs.load(revs.revision(b.parent_revision).plan_ref, ExecutionPlan),
                    contract.world_size,
                ),
            })

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    _ = torch.empty(1, device=device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    with ResourceCleanupStack() as resources:
        state = adapter.prepare(ctx, request)
        t_i0 = time.perf_counter_ns()
        for b in bundles:
            specs = load_bundle_specs(b)
            expected = b.get("expected_calls_by_rank", {}).get("0", b["expected_calls"])
            binding = BindingSession(
                adapter, state, specs,
                rank=0, world_size=1,
                bundle_id=b["id"],
                backend=request.get("binding_backend", "legacy"),
            )
            resources.callback(binding.close)
            binding.tracking = False
            binding.install(Path(b["file"]), b.get("parameters", {}), expected_calls=expected)
        torch.cuda.synchronize()
        install_ms = (time.perf_counter_ns() - t_i0) / 1e6

        grad_ctx = torch.no_grad() if use_no_grad else torch.enable_grad()
        with grad_ctx:
            # Cold first call
            adapter.reset(state)
            torch.cuda.synchronize()
            t_c0 = time.perf_counter_ns()
            _ = adapter.run(state)
            torch.cuda.synchronize()
            first_call_ms = (time.perf_counter_ns() - t_c0) / 1e6

            # Warmup 2 + 5 timed repeats
            for _ in range(2):
                adapter.reset(state)
                _ = adapter.run(state)
            torch.cuda.synchronize()

            ts = []
            last_obs = None
            for _ in range(5):
                adapter.reset(state)
                torch.cuda.synchronize()
                t0 = time.perf_counter_ns()
                res_out = adapter.run(state)
                torch.cuda.synchronize()
                ts.append((time.perf_counter_ns() - t0) / 1e6)
                last_obs = adapter.observe(state, res_out)

        peak_gib = torch.cuda.max_memory_allocated(device) / (1024**3)
        return {
            "install_ms": round(install_ms, 2),
            "first_call_ms": round(first_call_ms, 2),
            "cold_total_ms": round(install_ms + first_call_ms, 2),
            "warm_median_ms": round(statistics.median(ts), 4),
            "warm_samples_ms": [round(x, 4) for x in ts],
            "peak_hbm_gib": round(peak_gib, 4),
            "obs": last_obs,
        }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    root = Path("/home/ubuntu/kc-runs/table5_ai4s_1gpu")
    tasks = [
        ("s1_1_fno3d", root / "s1_1_fno3d_prepared", root / "s1_1_fno3d_kc", root / "s1_1_fno3d_vanilla", True),
        ("s2_1_mace", root / "s2_1_mace_prepared", root / "s2_1_mace_kc", root / "s2_1_mace_vanilla", False),
        ("s3_1_pyseqm", root / "s3_1_pyseqm_prepared", root / "s3_1_pyseqm_kc", root / "s3_1_pyseqm_vanilla", False),
    ]
    report: dict[str, Any] = {"schema_version": "icml2027-table5-1gpu-direct-audit.v1", "tasks": {}}
    for name, prep_dir, kc_dir, van_dir, ng in tasks:
        ref = _eval_one(None, prep_dir, use_no_grad=ng)
        ref_obs = ref.pop("obs")
        entry: dict[str, Any] = {"source": ref}
        for label, rdir in (("kernelcompass", kc_dir), ("vanilla_agent", van_dir)):
            try:
                res = _eval_one(rdir, prep_dir, use_no_grad=ng)
                obs = res.pop("obs")
                res["primary_rel_l2"] = round(_rel_l2_tree(obs, ref_obs), 6)
                res["primary_max_abs"] = round(_max_abs_tree(obs, ref_obs), 6)
                res["speedup_vs_source_x"] = round(ref["warm_median_ms"] / max(res["warm_median_ms"], 1e-6), 3)
                entry[label] = res
            except Exception as exc:
                entry[label] = {"error": f"{type(exc).__name__}: {exc}"}
        report["tasks"][name] = entry

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
