"""S5.1 torch-harmonics 2-GPU Distributed SFNO candidate for OpenEvolve."""
from __future__ import annotations
import importlib.util
import torch
import torch.distributed as dist

_SPEC = importlib.util.spec_from_file_location("s51_base", "/home/ubuntu/opop-v8/benchmarks/ai4s/s5_1_dist_sfno/run_dist_sfno.py")
_BASE = importlib.util.module_from_spec(_SPEC); _SPEC.loader.exec_module(_BASE)


# EVOLVE-BLOCK-START
def build_optimized_runner(model: torch.nn.Module, rank: int, world_size: int, device: torch.device):
    """Return fn(x_loc) -> y_loc matching DistributedSFNOModel(x_loc) within rel_l2 <= 0.01.

    Zero-one-time-cost steady-state path (the first fn call is timed and one-time
    costs amortize over only ~100 calls, so capture/compile/autotune all lose).
    Pure GPU-work reductions, each numerics-cheap:
      * TF32 tensor cores for fp32 GEMMs (pointwise convs); ~1e-4 rel err.
      * GELU erf -> tanh approximation; ~1e-3 worst case, inside the 1e-2 budget.
      * inference_mode + directly bound forward (skip hook dispatch).
      * Complex->real split for linear ops: an einsum/matmul/bmm/mm with exactly
        one complex operand (and >=1 real operand) is multilinear, so it equals
        two REAL GEMMs recombined as complex. Complex GEMM does 4x the real
        FLOPs and cannot use TF32; the split halves FLOPs and unlocks TF32
        (~2x) -> up to ~4x on the SHT Legendre contractions (complex rfft
        output x real Legendre weights), which plain TF32 cannot touch.
        Splitting is mathematically exact; only TF32 rounding (~1e-4) is added.
        Patches are swapped in per fn call and restored afterwards, so nothing
        outside our forward is affected; a microsecond build-time self-test
        validates and gates them (falls back to the plain path on any doubt).
    """
    model.eval()
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        import torch.nn.functional as F
        for m in model.modules():
            if isinstance(m, torch.nn.GELU) and getattr(m, "approximate", "none") == "none":
                m.forward = (lambda t, _g=F.gelu: _g(t, approximate="tanh"))
        for p in model.parameters():
            p.requires_grad_(False)
    except Exception:
        pass

    fwd = model.forward

    _oe = torch.einsum
    _om = torch.matmul
    _ob = torch.bmm
    _os = torch.mm

    def _es(equation, *ops):
        # Split a lone complex operand into two real einsums (exact, TF32-able).
        try:
            if len(ops) == 1 and isinstance(ops[0], (list, tuple)):
                ops = tuple(ops[0])
            ci = -1
            real = False
            for i, o in enumerate(ops):
                if torch.is_tensor(o):
                    if o.is_complex():
                        if ci >= 0:
                            return _oe(equation, *ops)
                        ci = i
                    else:
                        real = True
            if ci < 0 or not real:
                return _oe(equation, *ops)
            t = ops[ci]
            lo = list(ops); lo[ci] = t.real
            hi = list(ops); hi[ci] = t.imag
            return torch.complex(_oe(equation, *lo), _oe(equation, *hi))
        except Exception:
            return _oe(equation, *ops)

    def _mm(input, other, out=None):
        if out is None and torch.is_tensor(input) and torch.is_tensor(other):
            if input.is_complex() and not other.is_complex():
                return torch.complex(_om(input.real, other), _om(input.imag, other))
            if other.is_complex() and not input.is_complex():
                return torch.complex(_om(input, other.real), _om(input, other.imag))
        return _om(input, other) if out is None else _om(input, other, out=out)

    def _bm(input, mat2, out=None):
        if out is None and torch.is_tensor(input) and torch.is_tensor(mat2) \
                and input.is_complex() and not mat2.is_complex():
            return torch.complex(_ob(input.real, mat2), _ob(input.imag, mat2))
        return _ob(input, mat2) if out is None else _ob(input, mat2, out=out)

    def _ms(input, mat2, out=None):
        if out is None and torch.is_tensor(input) and torch.is_tensor(mat2) \
                and input.is_complex() and not mat2.is_complex():
            return torch.complex(_os(input.real, mat2), _os(input.imag, mat2))
        return _os(input, mat2) if out is None else _os(input, mat2, out=out)

    ok = True
    try:
        w = torch.randn(7, 4)
        c2 = torch.complex(torch.randn(5, 7), torch.randn(5, 7))
        c3 = torch.complex(torch.randn(2, 5, 7), torch.randn(2, 5, 7))
        ok = torch.allclose(_oe("ij,jk->ik", c2, w), _es("ij,jk->ik", c2, w), atol=1e-4, rtol=1e-4)
        ok = ok and torch.allclose(_oe("bij,jk->bik", c3, w), _es("bij,jk->bik", c3, w), atol=1e-4, rtol=1e-4)
        ok = ok and torch.is_complex(_es("ij,jk->ik", c2, w))
        ok = ok and torch.allclose(_oe("ij,jk->ik", c2, w), _mm(c2, w), atol=1e-4, rtol=1e-4)
        # Patchability dry-run (set then restore immediately).
        torch.einsum, torch.matmul, torch.bmm, torch.mm = _es, _mm, _bm, _ms
        torch.einsum, torch.matmul, torch.bmm, torch.mm = _oe, _om, _ob, _os
    except Exception:
        ok = False

    if ok:
        def fn(x_loc: torch.Tensor) -> torch.Tensor:
            torch.einsum, torch.matmul, torch.bmm, torch.mm = _es, _mm, _bm, _ms
            try:
                with torch.inference_mode():
                    return fwd(x_loc)
            finally:
                torch.einsum, torch.matmul, torch.bmm, torch.mm = _oe, _om, _ob, _os
    else:
        def fn(x_loc: torch.Tensor) -> torch.Tensor:
            with torch.inference_mode():
                return fwd(x_loc)
    return fn
# EVOLVE-BLOCK-END
