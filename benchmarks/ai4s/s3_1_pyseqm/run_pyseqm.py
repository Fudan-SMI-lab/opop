"""S3.1 (AI4S Discipline 3: Quantum Chemistry): Real LANL PYSEQM PM3 SCF Solver.

Pure standard open-source `lanl/PYSEQM` workload (zero framework imports,
zero optimization hints). Solves batched semi-empirical PM3 self-consistent field
(SCF) electronic structure equations in float64 to tight convergence (scf_eps=1e-6).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
import torch

_PYSEQM_ROOT = Path("/home/ubuntu/external_repos/PYSEQM")
if _PYSEQM_ROOT.is_dir() and str(_PYSEQM_ROOT) not in sys.path:
    sys.path.insert(0, str(_PYSEQM_ROOT))

from seqm.seqm_functions.constants import Constants
from seqm.Molecule import Molecule
from seqm.ElectronicStructure import Electronic_Structure


def make_seqm_parameters() -> dict:
    return {
        "method": "PM3",
        "elements": [0, 1, 6, 7, 8],
        "learned": [],
        "parameter_file_dir": str(_PYSEQM_ROOT / "seqm/params") + "/",
        "pair_outer_cutoff": 1e10,
        "eig": True,
        "scf_eps": 1e-6,
        "scf_converger": [2, 0.0],
        "sp2": [False, 1e-5],
        "scf_backward": 0,
    }


def make_molecule_batch(
    *,
    batch_size: int = 64,
    device: torch.device | str = "cuda:0",
    case_id: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic batch of perturbed C2H6O (ethanol) conformers (descending Z)."""
    species = torch.tensor(
        [[8, 6, 6, 1, 1, 1, 1, 1, 1]] * batch_size,
        dtype=torch.int64,
        device=device,
    )
    base_coord = torch.tensor(
        [
            [2.05, 1.32, 0.00], [0.00, 0.00, 0.00], [1.52, 0.00, 0.00],
            [-0.36, 1.02, 0.00], [-0.36, -0.51, 0.89], [-0.36, -0.51, -0.89],
            [1.88, -0.51, 0.89], [1.88, -0.51, -0.89], [2.99, 1.32, 0.00],
        ],
        dtype=torch.float64,
        device=device,
    )
    g = torch.Generator(device="cpu").manual_seed(700 + 41 * case_id)
    noise = torch.randn((batch_size, 9, 3), generator=g, dtype=torch.float64).to(device) * 0.05
    coords = (base_coord.unsqueeze(0) + noise).contiguous()
    return species, coords


class PyseqmScfRunner(torch.nn.Module):
    """Thin nn.Module wrapper around PYSEQM Electronic_Structure for clean profiling."""

    def __init__(self, device: torch.device | str = "cuda:0"):
        super().__init__()
        self.seqm_params = make_seqm_parameters()
        self.consts = Constants().to(device)
        self.es = Electronic_Structure(self.seqm_params).to(device)

    def forward(self, species: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        mol = Molecule(self.consts, self.seqm_params, coords, species).to(coords.device)
        self.es(mol)
        return mol.Etot


def main() -> None:
    device = torch.device("cuda:0")
    runner = PyseqmScfRunner(device).eval()
    species, coords = make_molecule_batch(batch_size=64, device=device, case_id=0)
    for _ in range(1):
        _ = runner(species, coords)
    torch.cuda.synchronize()
    t0 = time.perf_counter_ns()
    etot = runner(species, coords)
    torch.cuda.synchronize()
    ms = (time.perf_counter_ns() - t0) / 1e6
    print(f"S3.1 PYSEQM PM3 SCF baseline (B=64): {ms:.3f} ms | mean_Etot={float(etot.mean()):.5f} eV")


if __name__ == "__main__":
    main()
