#!/usr/bin/env python3
"""Zero-API direct same-baseline + cold-start + peak-HBM + OOD audit for Table 5 2-GPU AI4S tasks on box3:
  - S4.1 OpenFold 2-GPU DAP Evoformer
  - S5.1 torch-harmonics 2-GPU Distributed SFNO
  - S1.2 m3_halo3d_v2 2-GPU PDE Halo (includes arbitrary-input OOD smooth 3D field check!)

Evaluates Source, KernelCompass final published revision, and Vanilla Agent final published
revision directly on the exact same frozen adapter & shared baseline.

Run under:
  torchrun --nproc_per_node=2 scripts/audit_table5_2gpu.py \
      --output /home/ubuntu/opop-v8/results/table5_2gpu_direct_audit.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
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


def _make_ood_smooth_field(device: torch.device, seed: int = 99991) -> torch.Tensor:
    z_global, y_size, x_size, channels = 32, 256, 256, 32
    g = torch.Generator(device="cpu").manual_seed(seed)
    z = (2.0 * math.pi / z_global) * torch.arange(z_global, device=device, dtype=torch.float32)[:, None, None]
    y = torch.linspace(0.0, 2.0 * math.pi, y_size, device=device, dtype=torch.float32)[None, :, None]
    x = torch.linspace(0.0, 2.0 * math.pi, x_size, device=device, dtype=torch.float32)[None, None, :]
    proj = torch.randn(channels, 5, generator=g).to(device=device, dtype=torch.float32) * 0.4
    modes = torch.stack([
        (torch.cos(z + 1.1) * torch.sin(y - 0.5) * torch.cos(x + 0.3)).expand(z_global, y_size, x_size),
        (torch.sin(2.0 * z - 0.9) * torch.cos(2.0 * y + 0.7)).expand(z_global, y_size, x_size),
        (torch.cos(z - 2.0 * x + 0.4) * torch.sin(y + 1.3)).expand(z_global, y_size, x_size),
        (torch.sin(3.0 * z + 0.2) * torch.cos(x - y)).expand(z_global, y_size, x_size),
        (0.35 * torch.sin(z + 0.8) + 0.25 * torch.cos(2.0 * y - x)).expand(z_global, y_size, x_size),
    ], dim=0)
    return torch.einsum("ck,kzyx->czyx", proj, modes).contiguous()


def _nrmse(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.detach().float(), b.detach().float()
    rmse = float(torch.sqrt(torch.mean((af - bf) ** 2)).item())
    scale = float(torch.std(bf).item())
    if scale <= 1e-12:
        scale = max(float(torch.sqrt(torch.mean(bf * bf)).item()), 1e-12)
    return rmse / scale


def _rel_l2_tree(a: Any, b: Any) -> float:
    worst = 0.0
    if isinstance(b, torch.Tensor) and b.is_floating_point():
        af, bf = a.detach().float().cpu(), b.detach().float().cpu()
        return float((af - bf).norm().item() / max(float(bf.norm().item()), 1e-12))
    if isinstance(b, dict):
        for k in b:
            worst = max(worst, _rel_l2_tree(a[k], b[k]))
    elif isinstance(b, (list, tuple)):
        for x, y in zip(a, b):
            worst = max(worst, _rel_l2_tree(x, y))
    return worst


def _inject_ood_field(state: dict, u_local_ood: torch.Tensor) -> int:
    replaced = 0
    for k, v in list(state.items()):
        if isinstance(v, torch.Tensor) and tuple(v.shape) == tuple(u_local_ood.shape):
            state[k] = u_local_ood.clone()
            replaced += 1
        elif isinstance(v, dict):
            for kk, vv in list(v.items()):
                if isinstance(vv, torch.Tensor) and tuple(vv.shape) == tuple(u_local_ood.shape):
                    v[kk] = u_local_ood.clone()
                    replaced += 1
    return replaced


def _extract_tensor_by_shape(obs: Any, shape: tuple[int, ...]) -> torch.Tensor | None:
    if isinstance(obs, torch.Tensor) and tuple(obs.shape) == shape:
        return obs
    if isinstance(obs, dict):
        for v in obs.values():
            t = _extract_tensor_by_shape(v, shape)
            if t is not None:
                return t
    if isinstance(obs, (list, tuple)):
        for v in obs:
            t = _extract_tensor_by_shape(v, shape)
            if t is not None:
                return t
    return None


def _eval_one(
    run_root: Path | None,
    eval_base: Path,
    context: dict,
    *,
    ood_local: torch.Tensor | None = None,
    ood_ref: torch.Tensor | None = None,
) -> dict[str, Any]:
    request = json.loads((eval_base / "request.json").read_text(encoding="utf-8"))
    adapter = load_adapter(_find_adapter(eval_base))
    bundles: list[dict] = []
    if run_root is not None:
        store = RunStore.open(run_root)
        revs = RevisionStore(store)
        rev = revs.current()
        tmp_base = Path(f"/tmp/t5_2g_audit_{run_root.name}")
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
        t_i0 = time.perf_counter_ns()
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
        install_ms = (time.perf_counter_ns() - t_i0) / 1e6

        with torch.no_grad():
            # Cold first call
            adapter.reset(state)
            torch.cuda.synchronize(); dist.barrier()
            t_c0 = time.perf_counter_ns()
            _ = adapter.run(state)
            torch.cuda.synchronize()
            tc = torch.tensor([(time.perf_counter_ns() - t_c0) / 1e6], device=device, dtype=torch.float64)
            dist.all_reduce(tc, op=dist.ReduceOp.MAX)
            first_call_ms = float(tc.item())

            # Warmup 2 + 5 timed repeats
            for _ in range(2):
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

            ood_info = None
            if ood_local is not None and ood_ref is not None:
                try:
                    adapter.reset(state)
                    _inject_ood_field(state, ood_local)
                    torch.cuda.synchronize(); dist.barrier()
                    t0 = time.perf_counter_ns()
                    res_ood = adapter.run(state)
                    torch.cuda.synchronize()
                    t_o = torch.tensor([(time.perf_counter_ns() - t0) / 1e6], device=device, dtype=torch.float64)
                    dist.all_reduce(t_o, op=dist.ReduceOp.MAX)
                    obs_ood = adapter.observe(state, res_ood)
                    out_t = _extract_tensor_by_shape(obs_ood, tuple(ood_ref.shape))
                    err_val = _nrmse(out_t, ood_ref) if out_t is not None else 999.0
                    et = torch.tensor([err_val], device=device, dtype=torch.float64)
                    dist.all_reduce(et, op=dist.ReduceOp.MAX)
                    nrmse_val = round(float(et.item()), 6)
                    ood_info = {"ood_ms": round(float(t_o.item()), 4), "ood_nrmse": nrmse_val, "ood_pass_0p01": bool(nrmse_val <= 0.01)}
                except Exception as exc:
                    ood_info = {"error": f"{type(exc).__name__}: {exc}", "ood_pass_0p01": False}

        peak_t = torch.tensor([torch.cuda.max_memory_allocated(device) / (1024**3)], device=device, dtype=torch.float64)
        dist.all_reduce(peak_t, op=dist.ReduceOp.MAX)
        out = {
            "install_ms": round(install_ms, 2),
            "first_call_ms": round(first_call_ms, 2),
            "cold_total_ms": round(install_ms + first_call_ms, 2),
            "warm_median_ms": round(statistics.median(ts), 4),
            "warm_samples_ms": [round(x, 4) for x in ts],
            "peak_hbm_gib": round(float(peak_t.item()), 4),
            "obs": last_obs,
        }
        if ood_info is not None:
            out["ood"] = ood_info
        return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)
    ctx = {"rank": rank, "world_size": world, "local_rank": local_rank, "device": f"cuda:{local_rank}", "output": str(args.output.parent)}

    # Prepare exact OOD reference for S1.2 m3_halo3d_v2
    spec = importlib.util.spec_from_file_location("sim_v2", "/home/ubuntu/opop-v8/benchmarks/m3_halo3d_v2/sim.py")
    sim_mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(sim_mod)
    u_g = _make_ood_smooth_field(device)
    u_ood_local = u_g[:, rank * 16 : (rank + 1) * 16].contiguous()
    with torch.no_grad():
        s1g = sim_mod.HaloSolver3D(channels=32, halo_width=4, steps=6, dt=0.015).to(device).eval()
        ug_cur = u_g.clone()
        for _ in range(6):
            ug_cur = s1g.stencil(torch.cat([ug_cur[:, -4:], ug_cur, ug_cur[:, :4]], dim=1))
        ood_ref_local = ug_cur[:, rank * 16 : (rank + 1) * 16].contiguous()

    root = Path("/home/ubuntu/kc-runs/table5_ai4s_2gpu")
    tasks = [
        ("s4_1_openfold", root / "s4_1_openfold_prepared", root / "s4_1_openfold_kc", root / "s4_1_openfold_vanilla", False),
        ("s5_1_sfno", root / "s5_1_sfno_prepared", root / "s5_1_sfno_kc", root / "s5_1_sfno_vanilla", False),
        ("s1_2_m3v2", Path("/home/ubuntu/kc-runs/t2_m3v2_parent"), root / "s1_2_m3v2_kc", root / "s1_2_m3v2_vanilla", True),
    ]
    report: dict[str, Any] = {"schema_version": "icml2027-table5-2gpu-direct-audit.v1", "tasks": {}}
    for name, prep_dir, kc_dir, van_dir, do_ood in tasks:
        kw = {"ood_local": u_ood_local, "ood_ref": ood_ref_local} if do_ood else {}
        ref = _eval_one(None, prep_dir, ctx, **kw)
        ref_obs = ref.pop("obs")
        entry: dict[str, Any] = {"source": ref}
        for label, rdir in (("kernelcompass", kc_dir), ("vanilla_agent", van_dir)):
            try:
                res = _eval_one(rdir, prep_dir, ctx, **kw)
                obs = res.pop("obs")
                err = _rel_l2_tree(obs, ref_obs)
                et = torch.tensor([err], device=device, dtype=torch.float64)
                dist.all_reduce(et, op=dist.ReduceOp.MAX)
                res["primary_rel_l2"] = round(float(et.item()), 6)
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
