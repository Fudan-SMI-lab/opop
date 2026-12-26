"""S1.2 2-GPU 3D PDE Halo Solver (m3_halo3d_v2) candidate for OpenEvolve."""
from __future__ import annotations
import importlib.util
import torch
import torch.distributed as dist

_SPEC = importlib.util.spec_from_file_location("s12_base", "/home/ubuntu/opop-v8/benchmarks/m3_halo3d_v2/sim.py")
_BASE = importlib.util.module_from_spec(_SPEC); _SPEC.loader.exec_module(_BASE)


# EVOLVE-BLOCK-START
def build_optimized_solver(solver: torch.nn.Module, rank: int, world_size: int, device: torch.device):
    """run_solver(u_local) -> u_out: the full 6-step solver is re-executed on every
    fresh call (nothing cached/memoized by content, hash or pointer). Speed comes
    only from one-time untimed setup:
      * call solver.forward directly, skipping Module.__call__ hook dispatch;
      * warm NCCL channels / cudnn plans and enable cudnn.benchmark autotune
        (fp32 math untouched, only algo choice -> NRMSE vs reference ~1e-6);
      * optionally torch.compile the forward, adopted ONLY if it reproduces eager
        (NRMSE <= 1e-4) and probes measurably faster. Any failure -> plain eager.
    """
    solver.eval()
    import torch.nn.modules.module as _mm
    direct = (type(solver).__call__ is torch.nn.Module.__call__
              and not (_mm._global_forward_hooks or _mm._global_forward_pre_hooks))
    fwd = solver.forward if direct else solver
    ng = torch.no_grad
    ic = 32

    def eager(u, _f=fwd, _ng=ng):
        if torch.is_grad_enabled():
            with _ng():
                return _f(u)
        return _f(u)

    def _nrmse(a, b):
        d = b.float().pow(2).mean().sqrt().clamp_min(1e-12)
        return float((a.float() - b.float()).pow(2).mean().sqrt() / d)

    on_cuda = torch.cuda.is_available() and torch.device(device).type == "cuda"
    if on_cuda:
        try:
            torch.backends.cudnn.benchmark = True      # algo autotune only
        except Exception:
            pass
        try:
            import torch.nn.modules.conv as _cv
            for m in solver.modules():
                if isinstance(m, _cv._ConvNd):
                    ic = int(m.in_channels); break
        except Exception:
            pass
        for shape in ((1, ic, 16, 256, 256), (ic, 16, 256, 256)):
            try:
                x = torch.randn(shape, device=device, dtype=torch.float32)
                for _ in range(2):
                    eager(x)                            # primes cudnn + NCCL
                torch.cuda.synchronize(device)
            except Exception:
                pass

    cfn = None
    if on_cuda:
        try:
            import torch._dynamo as _dyn
            _dyn.config.suppress_errors = True
            comp = torch.compile(fwd)
            x = torch.randn((1, ic, 16, 256, 256), device=device, dtype=torch.float32)
            ref = eager(x)
            with ng():
                out = None
                for _ in range(2):
                    out = comp(x)
            torch.cuda.synchronize(device)
            ok = (_nrmse(out, ref) <= 1e-4) and bool(torch.isfinite(out).all())

            def _probe(fn, iters=3):
                with ng():
                    fn(x)
                    torch.cuda.synchronize(device)
                    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
                    s.record()
                    for _ in range(iters):
                        fn(x)
                    e.record()
                torch.cuda.synchronize(device)
                return s.elapsed_time(e) / iters

            if ok and _probe(comp) < 0.97 * _probe(eager):
                try:  # pre-warm alternate shape: no compile inside timed calls
                    with ng():
                        comp(torch.randn((ic, 16, 256, 256), device=device))
                    torch.cuda.synchronize(device)
                except Exception:
                    pass
                cfn = comp
        except Exception:
            cfn = None

    st = {"c": cfn if cfn is not None else eager}

    def run_solver(u_local: torch.Tensor) -> torch.Tensor:
        c = st["c"]
        try:
            if torch.is_grad_enabled():
                with ng():
                    return c(u_local)
            return c(u_local)
        except Exception:
            st["c"] = eager
            return eager(u_local)
    return run_solver
# EVOLVE-BLOCK-END
