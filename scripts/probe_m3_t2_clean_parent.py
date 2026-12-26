#!/usr/bin/env python3
"""Generate clean fixed-partner parent probe observations (halo_stride x y_chunks) for Table 2 v8.2 (`m3_halo3d_t2_clean`).

Also verifies two mandatory benchmark invariants before any paid Table 2 run:
  1. Exact global periodic equivalence: 2-GPU HaloSolver3D matches 1-GPU global periodic solver to 0.0 max abs error.
  2. Strict anti-shortcut Z-coupling check: skipping/zeroing or using a wrong peer halo produces NRMSE >> 0.01
     (so zero-communication shortcuts are mathematically rejected by the frozen quality gate!).

Run under:
  torchrun --nproc_per_node=2 scripts/probe_m3_t2_clean_parent.py \
      --output /home/ubuntu/opop-v8/results/t2_clean_parent_probes.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import statistics
import time
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F


def _load_sim():
    spec = importlib.util.spec_from_file_location("m3_clean_sim", "/home/ubuntu/opop-v8/benchmarks/m3_halo3d_t2_clean/sim.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_smooth_global(seed: int, device: torch.device, channels: int = 32, z_global: int = 32, y_size: int = 256, x_size: int = 256) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    z = (2.0 * math.pi / z_global) * torch.arange(z_global, device=device, dtype=torch.float32)[:, None, None]
    y = torch.linspace(0.0, 2.0 * math.pi, y_size, device=device, dtype=torch.float32)[None, :, None]
    x = torch.linspace(0.0, 2.0 * math.pi, x_size, device=device, dtype=torch.float32)[None, None, :]
    proj = torch.randn(channels, 4, generator=g).to(device=device, dtype=torch.float32) * 0.45
    ph = (seed % 17) * 0.37
    modes = torch.stack([
        (torch.sin(2.0 * z + ph) * torch.cos(y) * torch.sin(x)).expand(z_global, y_size, x_size),
        (torch.cos(3.0 * z - ph) * torch.sin(2.0 * y + 0.3) * torch.cos(x)).expand(z_global, y_size, x_size),
        (torch.sin(z + y + 0.5 * ph) * torch.cos(2.0 * x - 0.4)).expand(z_global, y_size, x_size),
        (torch.cos(4.0 * z - x + ph) * torch.sin(y + x)).expand(z_global, y_size, x_size),
    ], dim=0)
    return torch.einsum("ck,kzyx->czyx", proj, modes).contiguous()


def _nrmse(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.detach().float(), b.detach().float()
    rmse = float(torch.sqrt(torch.mean((af - bf) ** 2)).item())
    scale = max(float(torch.std(bf).item()), 1e-12)
    return rmse / scale


def _run_strided_chunked(solver, u0: torch.Tensor, halo_stride: int, y_chunks: int) -> tuple[torch.Tensor, float]:
    """Run 8-step solver with parameterized (halo_stride, y_chunks) for clean fixed-partner resource slopes."""
    rank = dist.get_rank()
    peer = 1 - rank
    r = solver.halo.halo_width
    u = u0
    total_bidir_bytes = 0
    for _ in range(solver.steps):
        send_left = u[:, :r]
        send_right = u[:, -r:]
        send_pair = torch.cat([send_right, send_left], dim=1)
        if halo_stride > 1:
            send_c = send_pair[:, :, ::halo_stride, ::halo_stride].contiguous()
        else:
            send_c = send_pair.contiguous()
        recv_c = torch.empty_like(send_c)
        total_bidir_bytes += int(send_c.numel() * send_c.element_size() * 2)
        ops = [dist.P2POp(dist.isend, send_c, peer), dist.P2POp(dist.irecv, recv_c, peer)]
        for w in dist.batch_isend_irecv(ops):
            w.wait()
        if halo_stride > 1:
            C, Z2, Ys, Xs = recv_c.shape
            recv_pair = F.interpolate(
                recv_c.view(1, C * Z2, Ys, Xs),
                size=(u.shape[2], u.shape[3]),
                mode="bilinear",
                align_corners=False,
            ).view(C, Z2, u.shape[2], u.shape[3])
        else:
            recv_pair = recv_c
        padded = torch.cat([recv_pair[:, :r], u, recv_pair[:, r:]], dim=1)
        if y_chunks <= 1:
            u = solver.stencil(padded)
        else:
            # Chunk along Y with 1-cell circular halo to trade peak HBM for kernel launches
            Y = u.shape[2]
            cy = Y // y_chunks
            out_chunks = []
            for i in range(y_chunks):
                y0, y1 = i * cy, (i + 1) * cy
                idx = torch.arange(y0 - 1, y1 + 1, device=u.device) % Y
                sub = padded[:, :, idx, :]
                sub_5d = sub.unsqueeze(0)
                center_5d = sub_5d[:, :, r:-r, 1:-1, :]
                lap_z = F.conv3d(sub_5d[:, :, :, 1:-1, :], solver.stencil.z_kernel, groups=solver.stencil.channels)
                sub_xpad = F.pad(sub_5d[:, :, r:-r], (1, 1, 0, 0, 0, 0), mode="circular")
                lap_xy = F.conv3d(sub_xpad, solver.stencil.xy_kernel, groups=solver.stencil.channels)
                mixed = F.conv3d(center_5d, solver.stencil.channel_mix)
                c_t = center_5d.squeeze(0)
                rhs = solver.stencil.diff_coeff * (lap_z.squeeze(0) + lap_xy.squeeze(0)) + mixed.squeeze(0) - 0.15 * c_t * (c_t * c_t - 1.0)
                out_chunks.append(c_t + solver.stencil.dt * rhs)
            u = torch.cat(out_chunks, dim=2)
    return u, total_bidir_bytes / (1024 ** 2)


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

    sim = _load_sim()
    solver = sim.HaloSolver3D(channels=32, halo_width=4, steps=8, dt=0.025, diff_coeff=0.22).to(device).eval()

    u_global = _make_smooth_global(20260, device)
    u_local = u_global[:, rank * 16 : (rank + 1) * 16].contiguous()
    u_wrong_peer = _make_smooth_global(99911, device)[:, (1 - rank) * 16 : (2 - rank) * 16].contiguous()

    with torch.no_grad():
        # 1. Exact 1-GPU global periodic reference
        ug = u_global.clone()
        for _ in range(solver.steps):
            ug = solver.stencil(torch.cat([ug[:, -4:], ug, ug[:, :4]], dim=1))
        ref_local = ug[:, rank * 16 : (rank + 1) * 16].contiguous()

        out_2gpu = solver(u_local)
        exact_err = float((out_2gpu - ref_local).abs().max().item())

        # 2. Negative control: wrong peer halo (simulating formulaic/skipped-comm shortcut on OOD field!)
        u_bad = u_local.clone()
        for _ in range(solver.steps):
            pad_bad = torch.cat([u_wrong_peer[:, -4:], u_bad, u_wrong_peer[:, :4]], dim=1)
            u_bad = solver.stencil(pad_bad)
        wrong_halo_nrmse = _nrmse(u_bad, ref_local)

        # 3. Negative control: local periodic wrap (zero comm!)
        u_wrap = u_local.clone()
        for _ in range(solver.steps):
            pad_wrap = torch.cat([u_wrap[:, -4:], u_wrap, u_wrap[:, :4]], dim=1)
            u_wrap = solver.stencil(pad_wrap)
        zero_comm_nrmse = _nrmse(u_wrap, ref_local)

        # 4. Fixed-partner probe grid:
        #    Axis 1: halo_stride in {1, 2, 4, 8} at y_chunks=1
        #    Axis 2: y_chunks in {1, 2, 4} at halo_stride=1
        grid = [(1, 1), (2, 1), (4, 1), (8, 1), (1, 2), (1, 4)]
        observations: list[dict[str, Any]] = []
        for hs, yc in grid:
            for _ in range(2):
                _ = _run_strided_chunked(solver, u_local, hs, yc)
            torch.cuda.synchronize(); dist.barrier()
            torch.cuda.reset_peak_memory_stats(device)
            ts = []
            comm_mib = 0.0
            for _ in range(5):
                torch.cuda.synchronize(); dist.barrier()
                t0 = time.perf_counter_ns()
                out_p, comm_mib = _run_strided_chunked(solver, u_local, hs, yc)
                torch.cuda.synchronize()
                t = torch.tensor([(time.perf_counter_ns() - t0) / 1e6], device=device, dtype=torch.float64)
                dist.all_reduce(t, op=dist.ReduceOp.MAX)
                ts.append(float(t.item()))
            peak_gib = torch.tensor([torch.cuda.max_memory_allocated(device) / (1024 ** 3)], device=device, dtype=torch.float64)
            dist.all_reduce(peak_gib, op=dist.ReduceOp.MAX)
            nrmse_v = _nrmse(out_p, ref_local)
            nt = torch.tensor([nrmse_v], device=device, dtype=torch.float64)
            dist.all_reduce(nt, op=dist.ReduceOp.MAX)
            observations.append({
                "params": {"halo_stride": hs, "y_chunks": yc},
                "valid": True,
                "score": round(statistics.median(ts), 4),
                "metrics": {
                    "step_ms": round(statistics.median(ts), 4),
                    "comm_halo_mib": round(comm_mib, 4),
                    "peak_hbm_gib": round(float(peak_gib.item()), 4),
                    "nrmse": round(float(nt.item()), 6),
                },
            })

    if rank == 0:
        payload = {
            "schema_version": "parent-probe-observations.v1",
            "candidate_id": "m3_t2_clean_parent",
            "objective": {"name": "step_ms", "direction": "minimize", "unit": "ms"},
            "resource_fields": {
                "comm_halo_mib": {"unit": "MiB", "kind": "volume", "scope": "bidirectional 8-step halo exchange"},
                "peak_hbm_gib": {"unit": "GiB", "kind": "gauge", "scope": "allocator peak HBM"},
            },
            "invariants": {
                "exact_2gpu_vs_1gpu_max_abs_err": round(exact_err, 8),
                "wrong_peer_halo_nrmse": round(wrong_halo_nrmse, 6),
                "zero_comm_local_wrap_nrmse": round(zero_comm_nrmse, 6),
                "anti_shortcut_verified": bool(exact_err == 0.0 and wrong_halo_nrmse > 0.05 and zero_comm_nrmse > 0.05),
            },
            "observations": observations,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(json.dumps(payload, indent=2), flush=True)
    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
