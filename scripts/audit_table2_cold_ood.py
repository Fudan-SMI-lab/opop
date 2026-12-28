#!/usr/bin/env python3
"""Varying-Input (Zero-Cache Cold Distinct-Input) OOD Audit for Table 2 2x2 Ablation (M3 Halo3D).

Evaluates every replicate across all four ablation arms (A/B/C/D) using KernelCompass's exact
`BindingSession` + frozen `opop_adapter.py`, injecting a brand-new, distinct smooth 3D periodic
initial field (unrelated to `make_initial_field`) on EVERY warmup and timed call (`seeds =
99991..99997`), guaranteeing 0% cross-call input-fingerprint cache hit rate and verifying exact
2-GPU periodic evolution against the 1-GPU global reference on every timed step.

Run under:
  PYTHONPATH=src torchrun --nproc_per_node=2 --master_port=29611 scripts/audit_table2_cold_ood.py \
      --table2-root /home/ubuntu/kc-runs/table2_m3clean_v83_2x2_n5 \
      --parent-run /home/ubuntu/kc-runs/t2_clean_v82_parent \
      --output /home/ubuntu/kc-runs/table2_m3clean_v83_2x2_n5/table2_cold_ood_audit.json
"""
from __future__ import annotations

import argparse
import importlib.util
import inspect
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


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_ood_field(
    device: torch.device,
    seed: int,
    *,
    channels: int = 32,
    z_global: int = 32,
    y_size: int = 256,
    x_size: int = 256,
) -> torch.Tensor:
    """Smooth global 3D periodic field completely unrelated to `make_initial_field`, parameterized by `seed`."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    z = (2.0 * math.pi / z_global) * torch.arange(z_global, device=device, dtype=torch.float32)[:, None, None]
    y = torch.linspace(0.0, 2.0 * math.pi, y_size, device=device, dtype=torch.float32)[None, :, None]
    x = torch.linspace(0.0, 2.0 * math.pi, x_size, device=device, dtype=torch.float32)[None, None, :]
    proj = torch.randn(channels, 5, generator=g).to(device=device, dtype=torch.float32) * 0.4
    p1 = (seed % 17) * 0.13
    p2 = (seed % 23) * 0.19
    m0 = (torch.cos(z + 1.1 + p1) * torch.sin(y - 0.5 + p2) * torch.cos(x + 0.3)).expand(z_global, y_size, x_size)
    m1 = (torch.sin(2.0 * z - 0.9 + p2) * torch.cos(2.0 * y + 0.7)).expand(z_global, y_size, x_size)
    m2 = (torch.cos(z - 2.0 * x + 0.4 + p1) * torch.sin(y + 1.3)).expand(z_global, y_size, x_size)
    m3 = (torch.sin(3.0 * z + 0.2) * torch.cos(x - y + p1)).expand(z_global, y_size, x_size)
    m4 = (0.35 * torch.sin(z + 0.8 + p2) + 0.25 * torch.cos(2.0 * y - x)).expand(z_global, y_size, x_size)
    modes = torch.stack([m0, m1, m2, m3, m4], dim=0)
    return torch.einsum("ck,kzyx->czyx", proj, modes).contiguous()


def _nrmse(pred: torch.Tensor, ref: torch.Tensor) -> float:
    diff = pred.float() - ref.float()
    rmse = float(torch.sqrt(torch.mean(diff * diff)).item())
    scale = float(torch.std(ref.float()).item())
    if scale <= 1e-12:
        scale = max(float(torch.sqrt(torch.mean(ref.float() * ref.float())).item()), 1e-12)
    return rmse / scale


def _inject(state: dict, u_local: torch.Tensor) -> int:
    replaced = 0
    for k, v in list(state.items()):
        if isinstance(v, torch.Tensor) and tuple(v.shape) == tuple(u_local.shape):
            state[k] = u_local.clone()
            replaced += 1
        elif isinstance(v, dict):
            for kk, vv in list(v.items()):
                if isinstance(vv, torch.Tensor) and tuple(vv.shape) == tuple(u_local.shape):
                    v[kk] = u_local.clone()
                    replaced += 1
    return replaced


def _extract(obs: Any, expected_shape: tuple[int, ...]) -> torch.Tensor | None:
    if isinstance(obs, torch.Tensor) and tuple(obs.shape) == expected_shape:
        return obs
    if isinstance(obs, dict):
        for v in obs.values():
            t = _extract(v, expected_shape)
            if t is not None:
                return t
    if isinstance(obs, (list, tuple)):
        for v in obs:
            t = _extract(v, expected_shape)
            if t is not None:
                return t
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table2-root", type=Path, required=True)
    parser.add_argument("--parent-run", type=Path, required=True)
    parser.add_argument("--sim-path", type=Path, default=None)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)

    request = json.loads((args.parent_run / "request.json").read_text(encoding="utf-8"))
    adapter_path = next(args.parent_run.rglob("opop_adapter.py"))
    sim_path = args.sim_path
    if sim_path is None:
        for cand_sp in (
            Path(request["source_root"]) / "sim.py" if request.get("source_root") else None,
            args.parent_run / "project" / "sim.py",
            Path("/home/ubuntu/opop-v8/benchmarks/m3_halo3d_t2_clean/sim.py"),
        ):
            if cand_sp is not None and cand_sp.is_file():
                sim_path = cand_sp
                break
        if sim_path is None:
            raise FileNotFoundError(f"sim.py not found for {args.parent_run}")

    sim_ref = _load_module("sim_ref", sim_path)
    context = {"rank": rank, "world_size": world, "local_rank": local_rank, "device": f"cuda:{local_rank}", "output": str(args.output.parent)}

    # 7 distinct OOD fields: 2 warmup + 5 timed cold inputs (0% cross-call input-cache hit rate)
    seeds = [99991, 99992, 99993, 99994, 99995, 99996, 99997]
    wl = request.get("workload") or {}
    channels = int(wl.get("channels", 32))
    halo_width = int(wl.get("halo_width", 4))
    steps = int(wl.get("steps", 8))
    dt = float(wl.get("dt", 0.015))
    diff_coeff = float(wl.get("diff_coeff", 0.12))
    solver_kwargs: dict[str, Any] = {"channels": channels, "halo_width": halo_width, "steps": steps, "dt": dt}
    if "diff_coeff" in inspect.signature(sim_ref.HaloSolver3D.__init__).parameters:
        solver_kwargs["diff_coeff"] = diff_coeff

    solver_1gpu = sim_ref.HaloSolver3D(**solver_kwargs).to(device).eval()
    u_locals: list[torch.Tensor] = []
    ref_locals: list[torch.Tensor] = []
    z_local = 32 // world
    with torch.no_grad():
        for sd in seeds:
            ug = make_ood_field(device, sd, channels=channels)
            u_locals.append(ug[:, rank * z_local : (rank + 1) * z_local].contiguous())
            u_g = ug.clone()
            r = halo_width
            for _ in range(steps):
                pad = torch.cat([u_g[:, -r:], u_g, u_g[:, :r]], dim=1)
                u_g = solver_1gpu.stencil(pad)
            ref_locals.append(u_g[:, rank * z_local : (rank + 1) * z_local].contiguous())

        solver_2gpu = sim_ref.HaloSolver3D(**solver_kwargs).to(device).eval()
        for i in range(2):
            _ = solver_2gpu(u_locals[i])
        torch.cuda.synchronize(); dist.barrier()
        base_ts = []
        for i in range(2, 7):
            torch.cuda.synchronize(); dist.barrier()
            t0 = time.perf_counter_ns()
            _ = solver_2gpu(u_locals[i])
            torch.cuda.synchronize()
            t = torch.tensor([(time.perf_counter_ns() - t0) / 1e6], device=device, dtype=torch.float64)
            dist.all_reduce(t, op=dist.ReduceOp.MAX)
            base_ts.append(float(t.item()))
        base_cold_ms = round(statistics.median(base_ts), 4)

    arms = ("A_raw_perf_slopes", "B_slack_only", "C_resource_slopes_only", "D_slack_and_resource_slopes")
    discovered_reps: set[int] = set()
    for arm in arms:
        for p in args.table2_root.glob(f"{arm}_rep*"):
            suf = p.name.rsplit("_rep", 1)[-1]
            if suf.isdigit():
                discovered_reps.add(int(suf))
    reps = sorted(discovered_reps) if discovered_reps else [1, 2, 3, 4, 5]

    report: dict[str, Any] = {
        "schema_version": "icml2027-m3-varying-input-ood-audit.v1",
        "sim_path": str(sim_path),
        "seeds_warmup": seeds[:2],
        "seeds_timed": seeds[2:],
        "replicates_audited": reps,
        "baseline_2gpu_cold_ood_ms": base_cold_ms,
        "arms": {},
    }

    for arm in arms:
        rows = []
        for rep in reps:
            rdir = args.table2_root / f"{arm}_rep{rep}"
            trial_dirs = sorted((rdir / "trials").glob("joint-*")) if (rdir / "trials").is_dir() else []
            if not trial_dirs:
                rows.append({"rep": rep, "status": "missing"})
                continue
            store = RunStore.open(rdir)
            revs = RevisionStore(store)
            rev = revs.current()
            tmp_base = Path(f"/tmp/cold_ood_{rdir.name}")
            if rank == 0:
                if tmp_base.exists():
                    shutil.rmtree(tmp_base)
                revs.materialize(rev, tmp_base)
            dist.barrier()
            contract = revs.load(rev.contract_ref, ProjectContract)
            bundles = []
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
            adapter = load_adapter(adapter_path)
            try:
                with ResourceCleanupStack() as resources:
                    state = adapter.prepare(context, request)
                    for bundle in bundles:
                        specs = load_bundle_specs(bundle)
                        expected = bundle.get("expected_calls_by_rank", {}).get(str(rank), bundle["expected_calls"])
                        binding = BindingSession(
                            adapter, state, specs,
                            rank=rank, world_size=world, bundle_id=bundle["id"],
                            backend=request.get("binding_backend", "legacy"),
                        )
                        resources.callback(binding.close)
                        binding.tracking = False
                        binding.install(Path(bundle["file"]), bundle.get("parameters", {}), expected_calls=expected)
                    with torch.no_grad():
                        for i in range(2):
                            adapter.reset(state)
                            if _inject(state, u_locals[i]) == 0:
                                raise RuntimeError("Could not inject warmup OOD field")
                            _ = adapter.observe(state, adapter.run(state))
                        torch.cuda.synchronize(); dist.barrier()
                        ts, errs = [], []
                        for i in range(2, 7):
                            adapter.reset(state)
                            if _inject(state, u_locals[i]) == 0:
                                raise RuntimeError("Could not inject timed OOD field")
                            torch.cuda.synchronize(); dist.barrier()
                            t0 = time.perf_counter_ns()
                            out = adapter.run(state)
                            torch.cuda.synchronize()
                            t = torch.tensor([(time.perf_counter_ns() - t0) / 1e6], device=device, dtype=torch.float64)
                            dist.all_reduce(t, op=dist.ReduceOp.MAX)
                            ts.append(float(t.item()))
                            obs = adapter.observe(state, out)
                            ot = _extract(obs, tuple(ref_locals[i].shape))
                            if ot is None:
                                raise RuntimeError("Could not extract output tensor")
                            e = torch.tensor([_nrmse(ot, ref_locals[i])], device=device, dtype=torch.float64)
                            dist.all_reduce(e, op=dist.ReduceOp.MAX)
                            errs.append(float(e.item()))
                    med = statistics.median(ts)
                    rows.append({
                        "rep": rep,
                        "status": "ok",
                        "cold_ood_median_ms": round(med, 4),
                        "cold_ood_speedup_x": round(base_cold_ms / max(med, 1e-6), 4),
                        "cold_ood_max_nrmse": round(max(errs), 6),
                        "cold_pass_0p01": bool(max(errs) <= 0.01),
                        "all_ms": [round(x, 2) for x in ts],
                    })
            except Exception as exc:
                rows.append({"rep": rep, "status": "error", "error": f"{type(exc).__name__}: {exc}"})
            dist.barrier()
        report["arms"][arm] = rows

    if rank == 0:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2), flush=True)
    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
