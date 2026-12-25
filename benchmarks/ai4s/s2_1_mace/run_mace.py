"""S2.1 (AI4S Discipline 2: MD/Materials): Real mace-torch Equivariant Interatomic Potential.

Pure standard open-source `mace-torch` + `e3nn` workload (zero framework imports,
zero optimization hints). Computes total potential energy E and exact autograd
atomic forces F = -dE/dr for a 512-atom 3D periodic molecular system.
"""
from __future__ import annotations

import time
import torch
from e3nn import o3
from mace.modules import (
    MACE,
    RealAgnosticInteractionBlock,
    RealAgnosticResidualInteractionBlock,
)


def build_model(device: torch.device | str = "cuda:0") -> MACE:
    torch.manual_seed(2026)
    model = MACE(
        r_max=5.0,
        num_bessel=8,
        num_polynomial_cutoff=5,
        max_ell=2,
        interaction_cls=RealAgnosticResidualInteractionBlock,
        interaction_cls_first=RealAgnosticInteractionBlock,
        num_interactions=2,
        num_elements=3,
        hidden_irreps=o3.Irreps("64x0e + 64x1o"),
        MLP_irreps=o3.Irreps("16x0e"),
        atomic_energies=torch.zeros(3).numpy(),
        avg_num_neighbors=12.0,
        atomic_numbers=[1, 6, 8],
        correlation=3,
        gate=torch.nn.functional.silu,
    ).to(device=device, dtype=torch.float32).eval()
    return model


def make_atomic_graph(
    *,
    n_atoms: int = 512,
    box_len: float = 12.5,
    cutoff: float = 4.2,
    device: torch.device | str = "cuda:0",
    case_id: int = 0,
) -> dict[str, torch.Tensor]:
    """Deterministic 3D molecular configuration with radius neighbor graph."""
    g = torch.Generator(device="cpu").manual_seed(4200 + 79 * case_id)
    pos = (torch.rand((n_atoms, 3), generator=g, dtype=torch.float32) * box_len).to(device)
    dmat = torch.cdist(pos, pos)
    edge_index = ((dmat > 0.35) & (dmat < cutoff)).nonzero(as_tuple=False).t().contiguous()
    n_edges = edge_index.shape[1]
    elem_idx = torch.randint(0, 3, (n_atoms,), generator=g)
    node_attrs = torch.nn.functional.one_hot(elem_idx, num_classes=3).float().to(device)
    return {
        "positions": pos,
        "node_attrs": node_attrs,
        "edge_index": edge_index,
        "shifts": torch.zeros((n_edges, 3), device=device, dtype=torch.float32),
        "unit_shifts": torch.zeros((n_edges, 3), device=device, dtype=torch.float32),
        "cell": torch.eye(3, device=device, dtype=torch.float32).unsqueeze(0) * box_len,
        "batch": torch.zeros(n_atoms, dtype=torch.long, device=device),
        "ptr": torch.tensor([0, n_atoms], dtype=torch.long, device=device),
    }


class MaceForceRunner(torch.nn.Module):
    """Wraps MACE forward + autograd force evaluation F = -dE/dr."""

    def __init__(self, model: MACE):
        super().__init__()
        self.mace = model

    def forward(self, data: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        pos = data["positions"].detach().clone().requires_grad_(True)
        out = self.mace({**data, "positions": pos}, compute_force=True)
        return out["energy"], out["forces"]


def main() -> None:
    device = torch.device("cuda:0")
    runner = MaceForceRunner(build_model(device)).eval()
    data = make_atomic_graph(n_atoms=512, device=device, case_id=0)
    for _ in range(2):
        _ = runner(data)
    torch.cuda.synchronize()
    t0 = time.perf_counter_ns()
    energy, forces = runner(data)
    torch.cuda.synchronize()
    ms = (time.perf_counter_ns() - t0) / 1e6
    print(f"S2.1 mace-torch E+F baseline (N=512, E={data['edge_index'].shape[1]}): {ms:.3f} ms | E={float(energy.item()):.4f} | F={tuple(forces.shape)}")


if __name__ == "__main__":
    main()
