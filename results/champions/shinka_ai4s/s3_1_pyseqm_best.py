"""S3.1 LANL PYSEQM PM3 SCF (fp64) candidate for OpenEvolve."""
from __future__ import annotations
import importlib.util
import torch

_SPEC = importlib.util.spec_from_file_location("s31_base", "/home/ubuntu/opop-v8/benchmarks/ai4s/s3_1_pyseqm/run_pyseqm.py")
_BASE = importlib.util.module_from_spec(_SPEC); _SPEC.loader.exec_module(_BASE)


# EVOLVE-BLOCK-START
def build_optimized_runner(runner: torch.nn.Module, device: torch.device):
    """Return callable fn(species, coords) -> Etot matching
    PyseqmScfRunner(device)(species, coords) (max_abs_err <= 1e-4 eV)."""
    runner.eval()

    eager = runner

    # Try to build a compiled graph of the full SCF computation.
    compiled = None
    try:
        compiled = torch.compile(runner, mode="max-autotune", dynamic=False)
    except Exception:
        compiled = None

    # One-time warmup so compilation/autotune happens at build time.
    if compiled is not None:
        try:
            with torch.no_grad():
                dummy_species = torch.zeros(
                    (1, 4), dtype=torch.long, device=device)
                dummy_coords = torch.zeros(
                    (1, 4, 3), dtype=torch.float64, device=device)
                compiled(dummy_species, dummy_coords)
                torch.cuda.synchronize(device)
        except Exception:
            compiled = None

    fn = compiled if compiled is not None else eager

    if compiled is not None:
        def call(species: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
            try:
                return fn(species, coords)
            except Exception:
                return eager(species, coords)
        return call

    def call_eager(species: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        return eager(species, coords)
    return call_eager
# EVOLVE-BLOCK-END
