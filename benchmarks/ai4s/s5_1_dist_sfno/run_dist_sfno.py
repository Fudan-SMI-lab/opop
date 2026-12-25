"""S5.1 (AI4S Discipline 5: Weather/Climate): Real NVIDIA torch-harmonics 2-GPU Distributed SFNO.

Uses the exact NVIDIA `torch-harmonics` (`DistributedRealSHT` / `DistributedInverseRealSHT`,
the core distributed spherical spectral engine of NVIDIA Makani / FourCastNet-v2) across
2 GPUs sharded along latitude (polar domain decomposition) for 4-step spherical weather rollout.
"""
from __future__ import annotations

import math
import os
import time
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import torch_harmonics.distributed as thd


class DistributedSFNOBlock(nn.Module):
    def __init__(self, dsht: nn.Module, disht: nn.Module, channels: int, l_local: int):
        super().__init__()
        self.dsht = dsht
        self.disht = disht
        self.weight_re = nn.Parameter(torch.empty(channels, channels, l_local))
        self.weight_im = nn.Parameter(torch.empty(channels, channels, l_local))
        self.skip = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.norm = nn.GroupNorm(num_groups=8, num_channels=channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        spec = self.dsht(x)
        w = torch.complex(self.weight_re, self.weight_im)
        spec_out = torch.einsum("bclm,dcl->bdlm", spec, w)
        spatial = self.disht(spec_out)
        return self.norm(F.gelu(spatial + self.skip(x)))


class DistributedSFNOModel(nn.Module):
    def __init__(self, nlat: int = 256, nlon: int = 512, channels: int = 32, num_layers: int = 4):
        super().__init__()
        self.nlat = nlat
        self.nlon = nlon
        self.channels = channels
        self.dsht = thd.DistributedRealSHT(nlat, nlon, grid="equiangular")
        self.disht = thd.DistributedInverseRealSHT(nlat, nlon, grid="equiangular")
        # Polar shard spectral l-dimension size (determined dynamically from dsht)
        self.l_local = self.dsht.lmax_local if hasattr(self.dsht, "lmax_local") else (self.dsht.lmax // max(1, thd.polar_group_size()))
        self.layers = nn.ModuleList([
            DistributedSFNOBlock(self.dsht, self.disht, channels, self.l_local)
            for _ in range(num_layers)
        ])

    def forward(self, x_local: torch.Tensor) -> torch.Tensor:
        h = x_local
        for layer in self.layers:
            h = h + 0.25 * layer(h)
        return h


def init_polar_distributed() -> None:
    if dist.is_initialized() and not thd.is_initialized():
        thd.init(polar_process_group=dist.group.WORLD, azimuth_process_group=None)


def build_model(device: torch.device | str = "cuda:0") -> DistributedSFNOModel:
    init_polar_distributed()
    torch.manual_seed(2026)
    model = DistributedSFNOModel(nlat=256, nlon=512, channels=32, num_layers=4).to(device=device, dtype=torch.float32)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "weight_re" in name or "weight_im" in name:
                p.normal_(0.0, 0.04)
    return model.eval()


def make_global_atmosphere_shard(
    *,
    batch_size: int = 4,
    channels: int = 32,
    nlat: int = 256,
    nlon: int = 512,
    rank: int = 0,
    world_size: int = 1,
    device: torch.device | str = "cuda:0",
    case_id: int = 0,
) -> torch.Tensor:
    """Deterministic smooth spherical atmospheric state sharded along latitude across ranks."""
    lat_local = nlat // world_size
    lat_idx = torch.arange(rank * lat_local, (rank + 1) * lat_local, device=device, dtype=torch.float32)
    theta = (math.pi * (lat_idx + 0.5) / nlat)[:, None]
    phi = torch.linspace(0.0, 2.0 * math.pi, nlon, device=device, dtype=torch.float32)[None, :]

    g = torch.Generator(device="cpu").manual_seed(6100 + 83 * case_id)
    proj = (torch.randn((batch_size, channels, 4), generator=g) * 0.4).to(device)
    ph = 0.5 * case_id
    m1, m2 = 2.0 + (case_id % 3), 3.0 + ((case_id + 1) % 3)
    modes = torch.stack([
        torch.sin(theta) * torch.cos(m1 * phi + ph),
        torch.sin(2.0 * theta) * torch.sin(m2 * phi - ph),
        torch.cos(theta) * torch.cos(phi + 0.3 * ph) * torch.sin(theta),
        (torch.sin(theta) ** 2) * torch.sin(4.0 * phi + ph),
    ], dim=0)
    return torch.einsum("bck,klp->bclp", proj, modes).contiguous()


def main() -> None:
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    ws = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)

    model = build_model(device)
    x_loc = make_global_atmosphere_shard(batch_size=4, channels=32, nlat=256, nlon=512,
                                         rank=rank, world_size=ws, device=device, case_id=0)
    with torch.no_grad():
        for _ in range(2):
            _ = model(x_loc)
        torch.cuda.synchronize()
        dist.barrier()
        t0 = time.perf_counter_ns()
        y_loc = model(x_loc)
        torch.cuda.synchronize()
        ms = (time.perf_counter_ns() - t0) / 1e6
    if rank == 0:
        print(f"S5.1 torch-harmonics 2-GPU Distributed SFNO baseline: {ms:.3f} ms | out={tuple(y_loc.shape)} | norm={float(y_loc.norm()):.4f}")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
