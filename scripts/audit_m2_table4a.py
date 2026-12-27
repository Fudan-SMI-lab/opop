#!/usr/bin/env python3
"""Zero-API direct cold-start + warm steady-state + peak-HBM + exact-token audit for Table 4a M2-Prefill & M2-Decode.

Compares Source TP=2, KernelCompass final published revision, and Vanilla Agent final published
revision directly on the exact same frozen adapter and hardware (`box1`).

Run under:
  torchrun --nproc_per_node=2 scripts/audit_m2_table4a.py \
      --output /home/ubuntu/opop-v8/results/m2_table4a_direct_audit.json
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import time
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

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


def _eval_one(run_root: Path | None, base_run: Path, context: dict) -> dict[str, Any]:
    request = json.loads((base_run / "request.json").read_text(encoding="utf-8"))
    adapter = load_adapter(_find_adapter(base_run))
    bundles: list[dict] = []
    if run_root is not None:
        store = RunStore.open(run_root)
        revs = RevisionStore(store)
        rev = revs.current()
        tmp_base = Path(f"/tmp/m2_audit_{run_root.name}")
        if context["rank"] == 0:
            if tmp_base.exists():
                shutil.rmtree(tmp_base)
            revs.materialize(rev, tmp_base)
        dist.barrier()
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

    device = torch.device(context["device"])
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    with ResourceCleanupStack() as resources:
        state = adapter.prepare(context, request)
        t_install0 = time.perf_counter_ns()
        for b in bundles:
            specs = load_bundle_specs(b)
            expected = b.get("expected_calls_by_rank", {}).get(str(context["rank"]), b["expected_calls"])
            binding = BindingSession(
                adapter, state, specs,
                rank=context["rank"], world_size=context["world_size"],
                bundle_id=b["id"],
                backend=request.get("binding_backend", "legacy"),
            )
            resources.callback(binding.close)
            binding.tracking = False
            binding.install(Path(b["file"]), b.get("parameters", {}), expected_calls=expected)
        torch.cuda.synchronize()
        install_ms = (time.perf_counter_ns() - t_install0) / 1e6

        # Cold first call (includes CUDA Graph capture / Triton JIT / weight load)
        adapter.reset(state)
        torch.cuda.synchronize(); dist.barrier()
        t_c0 = time.perf_counter_ns()
        out0 = adapter.run(state)
        torch.cuda.synchronize()
        t_cold = torch.tensor([(time.perf_counter_ns() - t_c0) / 1e6], device=device, dtype=torch.float64)
        dist.all_reduce(t_cold, op=dist.ReduceOp.MAX)
        first_call_ms = float(t_cold.item())

        # Second warmup + 5 steady-state repeats
        adapter.reset(state)
        _ = adapter.run(state)
        torch.cuda.synchronize(); dist.barrier()
        ts = []
        last_obs = None
        for _ in range(5):
            adapter.reset(state)
            torch.cuda.synchronize(); dist.barrier()
            t0 = time.perf_counter_ns()
            res_out = adapter.run(state)
            torch.cuda.synchronize()
            t = torch.tensor([(time.perf_counter_ns() - t0) / 1e6], device=device, dtype=torch.float64)
            dist.all_reduce(t, op=dist.ReduceOp.MAX)
            ts.append(float(t.item()))
            last_obs = adapter.observe(state, res_out)

        peak_t = torch.tensor([torch.cuda.max_memory_allocated(device) / (1024**3)], device=device, dtype=torch.float64)
        dist.all_reduce(peak_t, op=dist.ReduceOp.MAX)
        return {
            "install_ms": round(install_ms, 2),
            "first_call_ms": round(first_call_ms, 2),
            "cold_total_ms": round(install_ms + first_call_ms, 2),
            "warm_median_ms": round(statistics.median(ts), 4),
            "warm_samples_ms": [round(x, 4) for x in ts],
            "peak_hbm_gib": round(float(peak_t.item()), 4),
            "obs": last_obs,
        }


def _extract_tokens_and_logits(obs):
    toks, logits = None, None
    if isinstance(obs, dict):
        for k, v in obs.items():
            if isinstance(v, torch.Tensor):
                if not v.is_floating_point() and toks is None:
                    toks = v.detach().cpu()
                elif v.is_floating_point() and logits is None:
                    logits = v.detach().float().cpu()
    elif isinstance(obs, torch.Tensor):
        if obs.is_floating_point():
            logits = obs.detach().float().cpu()
        else:
            toks = obs.detach().cpu()
    return toks, logits


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    torch.cuda.set_device(local_rank)
    ctx = {"rank": rank, "world_size": world, "local_rank": local_rank, "device": f"cuda:{local_rank}", "output": str(args.output.parent)}

    report: dict[str, Any] = {"schema_version": "icml2027-m2-table4a-direct-audit.v1", "tasks": {}}
    specs = [
        (
            "m2_qwen3_prefill",
            Path("/home/ubuntu/kc-runs/m2_qwen3_prefill_v8"),
            Path("/home/ubuntu/kc-runs/table4_vanilla/m2_qwen3_prefill_vanilla"),
            Path("/home/ubuntu/kc-runs/table4_true_vanilla/m2_qwen3_prefill_noprof"),
        ),
        (
            "m2_qwen3_decode",
            Path("/home/ubuntu/kc-runs/m2_qwen3_decode_v8"),
            Path("/home/ubuntu/kc-runs/table4_vanilla/m2_qwen3_decode_vanilla"),
            Path("/home/ubuntu/kc-runs/table4_true_vanilla/m2_qwen3_decode_noprof"),
        ),
    ]
    for name, kc_dir, van_dir, noprof_dir in specs:
        ref = _eval_one(None, kc_dir, ctx)
        ref_tok, ref_log = _extract_tokens_and_logits(ref.pop("obs"))
        entry: dict[str, Any] = {"source_tp2": ref}
        candidates = [("kernelcompass", kc_dir), ("nsys_guided_vanilla", van_dir)]
        if noprof_dir.is_dir():
            candidates.append(("true_noprof_vanilla", noprof_dir))
        for label, rdir in candidates:
            try:
                res = _eval_one(rdir, kc_dir, ctx)
                tok, log = _extract_tokens_and_logits(res.pop("obs"))
                if ref_tok is not None and tok is not None:
                    res["exact_tokens"] = bool(torch.equal(ref_tok, tok))
                if ref_log is not None and log is not None and ref_log.shape == log.shape:
                    res["logits_rel_l2"] = round(float((log - ref_log).norm().item() / max(float(ref_log.norm().item()), 1e-12)), 6)
                res["speedup_vs_source_x"] = round(ref["warm_median_ms"] / max(res["warm_median_ms"], 1e-6), 3)
                entry[label] = res
            except Exception as exc:
                entry[label] = {"error": f"{type(exc).__name__}: {exc}"}
            dist.barrier()
        report["tasks"][name] = entry

    if rank == 0:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2), flush=True)
    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
