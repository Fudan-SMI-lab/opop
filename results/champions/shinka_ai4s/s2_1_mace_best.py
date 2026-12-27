"""S2.1 mace-torch Equivariant Interatomic Potential (E+F) candidate for ShinkaEvolve."""
from __future__ import annotations

import importlib.util
import torch

_SPEC = importlib.util.spec_from_file_location("s21_base", "/home/ubuntu/opop-v8/benchmarks/ai4s/s2_1_mace/run_mace.py")
_BASE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_BASE)


# EVOLVE-BLOCK-START
def build_optimized_runner(model: torch.nn.Module, device: torch.device):
    """Return a callable runner(data: dict) -> (energy, forces) matching MaceForceRunner(model)(data).

    Note: forces = -dE/d(positions) must match the reference float32 energy and forces
    within relative_l2 <= 0.005 on primary and unseen held-out atomic graphs.
    Do NOT import cuequivariance (this tests autonomous optimization of pure mace-torch/e3nn).
    """
    base_runner = _BASE.MaceForceRunner(model).eval()

    def runner(data: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        return base_runner(data)

    return runner
# EVOLVE-BLOCK-END
