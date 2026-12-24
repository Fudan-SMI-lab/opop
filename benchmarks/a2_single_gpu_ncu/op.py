"""A2 Single-GPU Non-Capacity-Bound Microarchitecture Benchmark (v8).

Multi-head strided neighbor gather + RMSNorm + gated nonlinear mixing + weighted
reduction (representative of sparse/graph-attention & MoE token-gather blocks).
Naive PyTorch launches multiple uncoalesced/strided memory and reduction kernels
with low L1/L2 cache hit rates and high warp stall cycles, making it ideal for
controlled single-GPU +NCU vs. No-NCU real-agent ablation (addressing R1/R2).
"""
from __future__ import annotations

import time
import torch
import torch.nn as nn
import torch.nn.functional as F


class StridedGatedGatherBlock(nn.Module):
    def __init__(self, n_tokens: int = 8192, k_neighbors: int = 16, d_model: int = 512, eps: float = 1e-6):
        super().__init__()
        self.n_tokens = n_tokens
        self.k_neighbors = k_neighbors
        self.d_model = d_model
        self.eps = eps
        self.norm_weight = nn.Parameter(torch.ones(d_model))
        self.gate_proj = nn.Parameter(torch.randn(d_model, d_model) * (d_model ** -0.5))
        self.scale = nn.Parameter(torch.ones(k_neighbors) / k_neighbors)

    def forward(self, x: torch.Tensor, nbr_idx: torch.Tensor, nbr_weights: torch.Tensor) -> torch.Tensor:
        # x: [N, D] fp16/bf16, nbr_idx: [N, K] int64 (non-contiguous scatter/gather pattern),
        # nbr_weights: [N, K] float32
        gathered = x[nbr_idx]  # [N, K, D] uncoalesced gather
        w = F.softmax(nbr_weights * self.scale.unsqueeze(0), dim=-1).to(x.dtype)  # [N, K]
        agg = (gathered * w.unsqueeze(-1)).sum(dim=1)  # [N, D]
        var = agg.float().pow(2).mean(dim=-1, keepdim=True)
        normed = (agg.float() * torch.rsqrt(var + self.eps)).to(x.dtype) * self.norm_weight.to(x.dtype)
        gate = F.silu(F.linear(normed, self.gate_proj.to(x.dtype)))
        return normed * gate + x


def make_inputs(n_tokens: int = 8192, k_neighbors: int = 16, d_model: int = 512,
                device: torch.device = torch.device("cuda"), dtype: torch.dtype = torch.bfloat16):
    g = torch.Generator(device="cpu").manual_seed(2027)
    x = torch.randn((n_tokens, d_model), generator=g, dtype=torch.float32).to(device=device, dtype=dtype)
    # Deterministic pseudo-random strided neighbor table with poor spatial locality
    base = torch.arange(n_tokens, dtype=torch.int64).unsqueeze(1)
    offsets = torch.randint(0, n_tokens, (n_tokens, k_neighbors), generator=g, dtype=torch.int64)
    nbr_idx = ((base * 37 + offsets) % n_tokens).to(device)
    nbr_weights = torch.randn((n_tokens, k_neighbors), generator=g, dtype=torch.float32).to(device)
    return x, nbr_idx, nbr_weights


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    torch.manual_seed(2027)
    model = StridedGatedGatherBlock().to(device=device, dtype=dtype).eval()
    x, nbr_idx, nbr_weights = make_inputs(device=device, dtype=dtype)
    with torch.no_grad():
        for _ in range(5):
            y = model(x, nbr_idx, nbr_weights)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        iters = 20
        for _ in range(iters):
            y = model(x, nbr_idx, nbr_weights)
        if device.type == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0 / iters
    print(f"A2 StridedGatedGatherBlock baseline: {ms:.3f} ms | out_norm={float(y.float().norm()):.4f}")


if __name__ == "__main__":
    main()
