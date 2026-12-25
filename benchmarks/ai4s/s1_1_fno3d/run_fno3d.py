"""S1.1 (AI4S Discipline 1: Fluid/PDE): Real neuraloperator 3D Fourier Neural Operator (FNO).

Pure standard open-source `neuralop.models.FNO` workload (zero framework imports,
zero optimization hints). Evaluates a 4-layer 3D FNO over 3D multi-channel smooth
turbulent velocity fields with primary and unseen held-out initial flow fields.
"""
from __future__ import annotations

import math
import time
import torch
from neuralop.models import FNO


def build_model(device: torch.device | str = "cuda:0") -> FNO:
    torch.manual_seed(2026)
    model = FNO(
        n_modes=(16, 16, 16),
        hidden_channels=64,
        in_channels=4,
        out_channels=4,
        n_layers=4,
    ).to(device=device).eval()
    return model


def make_flow_field(
    *,
    batch_size: int = 8,
    grid_size: int = 32,
    channels: int = 4,
    device: torch.device | str = "cuda:0",
    case_id: int = 0,
) -> torch.Tensor:
    """Deterministic multi-mode 3D periodic velocity/pressure flow field."""
    g = torch.Generator(device="cpu").manual_seed(3000 + 53 * case_id)
    coords = torch.linspace(0.0, 2.0 * math.pi, grid_size, device=device, dtype=torch.float32)
    zz, yy, xx = torch.meshgrid(coords, coords, coords, indexing="ij")
    proj = torch.randn(batch_size, channels, 4, generator=g).to(device=device, dtype=torch.float32) * 0.5
    ph = 0.6 * case_id
    k1, k2 = 1.0 + (case_id % 3), 2.0 + ((case_id + 1) % 3)
    modes = torch.stack([
        torch.sin(k1 * xx + ph) * torch.cos(yy) * torch.sin(zz),
        torch.cos(k2 * yy - ph) * torch.sin(xx + zz),
        torch.sin(zz + xx + 0.4 * ph) * torch.cos(2.0 * yy),
        torch.cos(k1 * zz - yy) * torch.sin(k2 * xx - ph),
    ], dim=0)
    return torch.einsum("bck,kzyx->bczyx", proj, modes).contiguous()


def main() -> None:
    device = torch.device("cuda:0")
    model = build_model(device)
    x = make_flow_field(batch_size=8, grid_size=32, channels=4, device=device, case_id=0)
    with torch.no_grad():
        for _ in range(2):
            _ = model(x)
        torch.cuda.synchronize()
        t0 = time.perf_counter_ns()
        y = model(x)
        torch.cuda.synchronize()
        ms = (time.perf_counter_ns() - t0) / 1e6
    print(f"S1.1 neuraloperator 3D FNO baseline: {ms:.3f} ms | out={tuple(y.shape)} | norm={float(y.norm()):.4f}")


if __name__ == "__main__":
    main()
