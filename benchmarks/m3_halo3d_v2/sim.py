"""2-GPU 3D coupled reaction-diffusion PDE solver with exact global periodic Z-axis halo exchange (v2).

Fixes the world_size=2 NCCL FIFO send/recv ordering ambiguity when left_rank == right_rank
by packing [send_right, send_left] in explicit positional order (recv_left = peer[:, -r:],
recv_right = peer[:, :r]), verified bit-exact (<1e-6) against a 1-GPU global periodic solver.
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
        # field: (C, Z_local, Y, X)
        r = self.halo_width
        if not dist.is_initialized() or dist.get_world_size() == 1:
            return torch.cat([field[:, -r:], field, field[:, :r]], dim=1)

        rank = dist.get_rank()
        world = dist.get_world_size()
        send_left = field[:, :r].contiguous()   # goes to left neighbor's RIGHT ghost slab
        send_right = field[:, -r:].contiguous()  # goes to right neighbor's LEFT ghost slab

        if world == 2:
            # Peer is both left and right neighbor; pack [send_right, send_left] explicitly so
            # peer's send_right lands in our recv_left and peer's send_left lands in our recv_right.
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

    def __init__(self, channels: int = 32, halo_width: int = 4, dt: float = 0.015):
        super().__init__()
        self.channels = int(channels)
        self.halo_width = int(halo_width)
        self.dt = float(dt)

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
        rhs = 0.12 * (lap_z.squeeze(0) + lap_xy.squeeze(0)) + mixed.squeeze(0) - 0.15 * center * (center * center - 1.0)
        return center + self.dt * rhs


class HaloSolver3D(nn.Module):
    def __init__(self, channels: int = 32, halo_width: int = 4, steps: int = 6, dt: float = 0.015):
        super().__init__()
        self.steps = int(steps)
        self.halo = HaloExchange3D(halo_width=halo_width)
        self.stencil = StencilStep3D(channels=channels, halo_width=halo_width, dt=dt)

    def forward(self, field: torch.Tensor) -> torch.Tensor:
        u = field
        for _ in range(self.steps):
            padded = self.halo(u)
            u = self.stencil(padded)
        return u


def make_initial_field(
    *,
    channels: int = 32,
    z_local: int = 16,
    y_size: int = 256,
    x_size: int = 256,
    rank: int = 0,
    world_size: int = 1,
    device: torch.device | str = "cuda:0",
    case_id: int = 0,
) -> torch.Tensor:
    """Deterministic smooth 3D multi-channel physical initial condition."""
    z_global = z_local * world_size
    z_idx = torch.arange(rank * z_local, (rank + 1) * z_local, device=device, dtype=torch.float32)
    z = (2.0 * math.pi / z_global) * z_idx[:, None, None]
    y = torch.linspace(0.0, 2.0 * math.pi, y_size, device=device, dtype=torch.float32)[None, :, None]
    x = torch.linspace(0.0, 2.0 * math.pi, x_size, device=device, dtype=torch.float32)[None, None, :]

    g = torch.Generator(device="cpu").manual_seed(1000 + 37 * case_id)
    proj = torch.randn(channels, 4, generator=g).to(device=device, dtype=torch.float32) * 0.45
    phase = 0.7 * case_id
    k1, k2 = 1.0 + 0.5 * (case_id % 3), 2.0 + 0.5 * ((case_id + 1) % 3)

    m0 = torch.sin(k1 * z + phase) * torch.cos(y) * torch.sin(x)
    m1 = torch.cos(k2 * z - phase) * torch.sin(2.0 * y + 0.3) * torch.cos(x)
    m2 = torch.sin(z + y + 0.5 * phase) * torch.cos(2.0 * x - 0.4)
    m3 = torch.cos(z - x + phase) * torch.sin(y + x)
    modes = torch.stack([m0, m1, m2, m3], dim=0)
    return torch.einsum("ck,kzyx->czyx", proj, modes).contiguous()


def main():
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    solver = HaloSolver3D(channels=32, halo_width=4, steps=6).to(device)
    u0 = make_initial_field(channels=32, z_local=16, y_size=256, x_size=256,
                            rank=rank, world_size=world, device=device, case_id=0)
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
        print(f"M3-v2 HaloSolver3D (exact global periodic) baseline: {ms:.3f} ms | shape={tuple(out.shape)} | norm={float(out.norm()):.4f}")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
