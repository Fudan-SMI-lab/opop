"""S1.1 neuraloperator 3D FNO candidate for ShinkaEvolve."""
from __future__ import annotations

import importlib.util
import torch

_SPEC = importlib.util.spec_from_file_location("s11_base", "/home/ubuntu/opop-v8/benchmarks/ai4s/s1_1_fno3d/run_fno3d.py")
_BASE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_BASE)


def build_reference_model(device: torch.device):
    return _BASE.build_model(device)


# EVOLVE-BLOCK-START
def build_optimized_runner(model: torch.nn.Module, device: torch.device):
    # ---- injected optimized implementation (original body below acts as fallback) ----
    def _optimized(m, dev):
        import torch

        m.eval()
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass

        if dev.type != "cuda" or not torch.cuda.is_available():
            def runner(x):
                with torch.no_grad():
                    return m(x).float()
            return runner

        # Infer a representative probe input from model metadata.
        try:
            in_ch = int(getattr(m, "in_channels", 3))
        except Exception:
            in_ch = 3
        try:
            modes = getattr(m, "n_modes", 16)
            if isinstance(modes, int):
                spatial = [2 * modes] * 3
            else:
                spatial = [2 * int(mm) for mm in modes]
            if len(spatial) != 3 or min(spatial) < 8:
                raise ValueError
        except Exception:
            spatial = [32, 32, 32]
        static_x = torch.randn(8, in_ch, *spatial, device=dev, dtype=torch.float32)

        def _fwd(x, dtype, amp):
            ctx = torch.autocast("cuda", dtype=dtype) if amp else torch.autocast("cuda", enabled=False)
            with torch.no_grad(), ctx:
                return m(x)

        def _rel(a, b):
            a = a.float()
            b = b.float()
            return ((a - b).norm() / a.norm().clamp_min(1e-12)).item()

        with torch.no_grad():
            ref = _fwd(static_x, torch.float32, False).float()

        # Warm up on a side stream, then capture the full forward in a CUDA graph.
        graph, static_y = None, None
        for dtype, amp in ((torch.float16, True), (torch.bfloat16, True), (torch.float32, False)):
            try:
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    for _ in range(3):
                        _fwd(static_x, dtype, amp)
                torch.cuda.current_stream().wait_stream(s)
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    y = _fwd(static_x, dtype, amp)
                g.replay()  # captured kernels have not run yet; execute once
                torch.cuda.synchronize()
                if _rel(ref, y) <= 0.005:
                    graph, static_y = g, y
                    break
            except Exception:
                torch.cuda.synchronize()
                continue

        # Accuracy-gated eager autocast fallback (also used for odd input shapes).
        eager_dtype = None
        for dtype, amp in ((torch.float16, True), (torch.bfloat16, True)):
            try:
                y = _fwd(static_x, dtype, amp)
            except Exception:
                continue
            if _rel(ref, y) <= 0.005:
                eager_dtype = dtype
                break

        if graph is not None:
            def runner(x):
                x = x.to(dev)
                if tuple(x.shape) == tuple(static_x.shape):
                    static_x.copy_(x)
                    graph.replay()
                    return static_y.float()
                if eager_dtype is not None:
                    with torch.no_grad(), torch.autocast("cuda", dtype=eager_dtype):
                        return m(x).float()
                with torch.no_grad():
                    return m(x).float()
            return runner

        if eager_dtype is not None:
            def runner(x):
                with torch.no_grad(), torch.autocast("cuda", dtype=eager_dtype):
                    return m(x.to(dev)).float()
            return runner

        def runner(x):
            with torch.no_grad():
                return m(x.to(dev)).float()
        return runner

    _fast = _optimized(model, device)
    if _fast is not None:
        return _fast
    # fall through to the original baseline implementation below
    """Return a callable runner(x: torch.Tensor) -> torch.Tensor matching model(x) in float32.

    Optimized stack:
      1. TF32 tensor cores for conv/matmul (FFTs stay full fp32) -> ~1e-3 rel error.
      2. cuDNN benchmark autotuning for the static 3D conv shapes.
      3. Lazy CUDA Graph capture on the first real call to strip the large
         per-kernel launch overhead of the many small FNO kernels.
    Any failure silently falls back to the eager model call.
    """
    # --- Precision / autotune settings --------------------------------------
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass

    model = model.to(device)
    model.eval()
    for _p in model.parameters():
        _p.requires_grad_(False)

    _state = {"graph": None, "inp": None, "out": None, "dead": False}

    def _capture(x: torch.Tensor) -> None:
        """One-time CUDA Graph capture; warmups run on a side stream first."""
        try:
            inp = x.detach().to(device).clone()
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):
                    with torch.no_grad():
                        model(inp)
            torch.cuda.current_stream().wait_stream(s)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.no_grad():
                with torch.cuda.graph(g):
                    out = model(inp)
            _state["graph"] = g
            _state["inp"] = inp
            _state["out"] = out
        except Exception:
            _state["dead"] = True

    def runner(x: torch.Tensor) -> torch.Tensor:
        try:
            with torch.no_grad():
                if (not _state["dead"]) and x.is_cuda:
                    if _state["graph"] is None:
                        _capture(x)
                    g = _state["graph"]
                    if (
                        g is not None
                        and tuple(x.shape) == tuple(_state["inp"].shape)
                        and x.dtype == _state["inp"].dtype
                    ):
                        _state["inp"].copy_(x, non_blocking=True)
                        g.replay()
                        return _state["out"].clone()
                return model(x)
        except Exception:
            with torch.no_grad():
                return model(x)

    return runner


def _retired_baseline_body_placeholder(model: torch.nn.Module, device: torch.device):
    """Return a callable runner(x: torch.Tensor) -> torch.Tensor matching model(x) in float32.

    You may replace, fuse, compile, rewrite in Triton/CUDA, use CUDA Graphs, or
    algorithmically accelerate the 3D FNO spectral/pointwise layers using model's weights,
    as long as runner(x) accepts ANY float32 input x of shape (8, 4, 32, 32, 32) and
    produces float32 output within rel_l2 <= 0.01 on primary and unseen held-out flow fields.
    """
    model.eval()

    def runner(x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return model(x)

    return runner
# EVOLVE-BLOCK-END
