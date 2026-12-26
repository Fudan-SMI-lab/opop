"""S3.1 LANL PYSEQM PM3 SCF (fp64) candidate for OpenEvolve."""
from __future__ import annotations
import importlib.util
import torch

_SPEC = importlib.util.spec_from_file_location("s31_base", "/home/ubuntu/opop-v8/benchmarks/ai4s/s3_1_pyseqm/run_pyseqm.py")
_BASE = importlib.util.module_from_spec(_SPEC); _SPEC.loader.exec_module(_BASE)


# EVOLVE-BLOCK-START
def build_optimized_runner(runner: torch.nn.Module, device: torch.device):
    """Return callable fn(species, coords) -> Etot matching PyseqmScfRunner(device)(species, coords) (max_abs_err <= 1e-4 eV)."""
    runner.eval()
    def fn(species: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        return runner(species, coords)
    return fn
# EVOLVE-BLOCK-END
