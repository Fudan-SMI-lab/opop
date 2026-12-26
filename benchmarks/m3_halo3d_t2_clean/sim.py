"""2-GPU 3D coupled reaction-diffusion PDE solver with exact periodic Z-boundary halo exchange (Table 2 v8.2 clean).

Key properties vs m3_halo3d_v2:
  - Stronger Z-axis diffusion coupling (steps=8, dt=0.025, diff_coeff=0.22) so omitting or
    corrupting peer halo slabs produces whole-volume NRMSE > 0.08 >> 0.01 (making zero-comm
    approximations strictly infeasible).
  - Solver module exposes ONLY the physical PDE operator (`HaloSolver3D`, `HaloExchange3D`,
    `StencilStep3D`) — NO formulaic `case_id`-indexed held-out input generator is exposed inside
    the solver module, eliminating input-reconstruction shortcuts across all ablation arms.
"""
from __future__ import annotations

import math
import os
import time
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F


class HaloExchange3D(nn.Module):
    """Exact periodic Z-boundary ghost-slab exchange for any world_size >= 1."""

    def __init__(self, halo_width: int = 4):
        super().__init__()
        self.halo_width = int(halo_width)

    def forward(self, field: torch.Tensor) -> torch.Tensor:
        r = self.halo_width
        if not dist.is_initialized() or dist.get_world_size() == 1:
            return torch.cat([field[:, -r:], field, field[:, :r]], dim=1)

        rank = dist.get_rank()
        world = dist.get_world_size()
        send_left = field[:, :r].contiguous()
        send_right = field[:, -r:].contiguous()

        if world == 2:
            peer = 1 - rank
            send_pair = torch.cat([send_right, send_left], dim=1).contiguous()
            recv_pair = torch.empty_like(send_pair)
            ops = [
                dist.P2POp(dist.isend, send_pair, peer),
                dist.P2POp(dist.irecv, recv_pair, peer),
            ]
            for work in dist.batch_isend_irecv(ops):
                work.wait()
            recv_left = recv_pair[:, :r]
            recv_right = recv_pair[:, r:]
            return torch.cat([recv_left, field, recv_right], dim=1)

        left_rank = (rank - 1 + world) % world
        right_rank = (rank + 1) % world
        recv_left = torch.empty_like(send_right)
        recv_right = torch.empty_like(send_left)
        ops = [
            dist.P2POp(dist.isend, send_left, left_rank),
            dist.P2POp(dist.isend, send_right, right_rank),
            dist.P2POp(dist.irecv, recv_left, left_rank),
            dist.P2POp(dist.irecv, recv_right, right_rank),
        ]
        for work in dist.batch_isend_irecv(ops):
            work.wait()
        return torch.cat([recv_left, field, recv_right], dim=1)


class StencilStep3D(nn.Module):
    """Vectorized 3D multi-channel diffusion + nonlinear reaction step."""

    def __init__(self, channels: int = 32, halo_width: int = 4, dt: float = 0.025, diff_coeff: float = 0.22):
        super().__init__()
        self.channels = int(channels)
        self.halo_width = int(halo_width)
        self.dt = float(dt)
        self.diff_coeff = float(diff_coeff)

        z_weights = torch.tensor(
            [-1.0 / 560.0, 8.0 / 315.0, -1.0 / 5.0, 8.0 / 5.0, -205.0 / 72.0,
             8.0 / 5.0, -1.0 / 5.0, 8.0 / 315.0, -1.0 / 560.0],
            dtype=torch.float32,
        )
        kz = z_weights.view(1, 1, 2 * halo_width + 1, 1, 1).expand(channels, 1, -1, 1, 1).contiguous()
        self.register_buffer("z_kernel", kz)

        xy = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], dtype=torch.float32)
        kxy = xy.view(1, 1, 1, 3, 3).expand(channels, 1, 1, 3, 3).contiguous()
        self.register_buffer("xy_kernel", kxy)

        g = torch.Generator().manual_seed(2026)
        raw = torch.randn(channels, channels, generator=g) * 0.08
        sym = 0.5 * (raw + raw.t())
        sym.fill_diagonal_(0.0)
        self.register_buffer("channel_mix", sym.view(channels, channels, 1, 1, 1).contiguous())

    def forward(self, padded: torch.Tensor) -> torch.Tensor:
        r = self.halo_width
        padded_5d = padded.unsqueeze(0)
        center_5d = padded_5d[:, :, r:-r]

        lap_z = F.conv3d(padded_5d, self.z_kernel, groups=self.channels)
        center_xy_pad = F.pad(center_5d, (1, 1, 1, 1, 0, 0), mode="circular")
        lap_xy = F.conv3d(center_xy_pad, self.xy_kernel, groups=self.channels)
        mixed = F.conv3d(center_5d, self.channel_mix)

        center = center_5d.squeeze(0)
        rhs = self.diff_coeff * (lap_z.squeeze(0) + lap_xy.squeeze(0)) + mixed.squeeze(0) - 0.15 * center * (center * center - 1.0)
        return center + self.dt * rhs


class HaloSolver3D(nn.Module):
    def __init__(self, channels: int = 32, halo_width: int = 4, steps: int = 8, dt: float = 0.025, diff_coeff: float = 0.22):
        super().__init__()
        self.steps = int(steps)
        self.halo = HaloExchange3D(halo_width=halo_width)
        self.stencil = StencilStep3D(channels=channels, halo_width=halo_width, dt=dt, diff_coeff=diff_coeff)

    def forward(self, field: torch.Tensor) -> torch.Tensor:
        u = field
        for _ in range(self.steps):
            padded = self.halo(u)
            u = self.stencil(padded)
        return u


def _demo_field(channels: int, z_local: int, y_size: int, x_size: int, rank: int, world_size: int, device: torch.device) -> torch.Tensor:
    """Default smooth periodic field for standalone CLI demo execution only."""
    z_global = z_local * world_size
    z = (2.0 * math.pi / z_global) * torch.arange(rank * z_local, (rank + 1) * z_local, device=device, dtype=torch.float32)[:, None, None]
    y = torch.linspace(0.0, 2.0 * math.pi, y_size, device=device, dtype=torch.float32)[None, :, None]
    x = torch.linspace(0.0, 2.0 * math.pi, x_size, device=device, dtype=torch.float32)[None, None, :]
    g = torch.Generator(device="cpu").manual_seed(20260)
    proj = torch.randn(channels, 4, generator=g).to(device=device, dtype=torch.float32) * 0.45
    modes = torch.stack([
        (torch.sin(2.0 * z + 0.3) * torch.cos(y) * torch.sin(x)).expand(z_local, y_size, x_size),
        (torch.cos(3.0 * z - 0.4) * torch.sin(2.0 * y) * torch.cos(x)).expand(z_local, y_size, x_size),
        (torch.sin(z + y) * torch.cos(2.0 * x)).expand(z_local, y_size, x_size),
        (torch.cos(2.0 * z - x) * torch.sin(y + x)).expand(z_local, y_size, x_size),
    ], dim=0)
    return torch.einsum("ck,kzyx->czyx", proj, modes).contiguous()


def main():
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    solver = HaloSolver3D(channels=32, halo_width=4, steps=8, dt=0.025, diff_coeff=0.22).to(device)
    u0 = _demo_field(32, 16, 256, 256, rank, world, device)
    with torch.no_grad():
        for _ in range(2):
            _ = solver(u0)
        torch.cuda.synchronize()
        dist.barrier()
        t0 = time.perf_counter_ns()
        out = solver(u0)
        torch.cuda.synchronize()
        ms = (time.perf_counter_ns() - t0) / 1e6
    if rank == 0:
        print(f"M3-T2-Clean HaloSolver3D baseline: {ms:.3f} ms | shape={tuple(out.shape)} | norm={float(out.norm()):.4f}")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
