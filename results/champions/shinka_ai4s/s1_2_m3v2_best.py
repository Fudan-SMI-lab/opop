"""S1.2 2-GPU 3D Coupled Reaction-Diffusion PDE Halo Solver (m3_halo3d_v2) for ShinkaEvolve."""
from __future__ import annotations

import importlib.util
import torch
import torch.distributed as dist

_SPEC = importlib.util.spec_from_file_location("s12_base", "/home/ubuntu/opop-v8/benchmarks/m3_halo3d_v2/sim.py")
_BASE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_BASE)


# EVOLVE-BLOCK-START
def build_optimized_solver(solver: torch.nn.Module, rank: int, world_size: int, device: torch.device):
    """Return a callable run_solver(u_local) -> torch.Tensor matching the 6-step exact periodic solver."""
    solver.eval()

    compiled = None
    try:
        compiled = torch.compile(solver, dynamic=False, mode="max-autotune-no-cudagraphs")
        # Warm-up with a zero tensor of the standard shape so compilation
        # happens outside the timed region. Compiled code is reusable and
        # input-independent (no output caching).
        dummy = torch.zeros((32, 16, 256, 256), dtype=torch.float32, device=device)
        with torch.no_grad():
            _ = compiled(dummy)
        torch.cuda.synchronize(device)
    except Exception:
        compiled = None

    def run_solver(u_local: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            if compiled is not None:
                try:
                    return compiled(u_local)
                except Exception:
                    pass
            return solver(u_local)

    return run_solver
# EVOLVE-BLOCK-END
