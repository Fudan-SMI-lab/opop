"""S1.1 neuraloperator 3D FNO candidate for OpenEvolve."""
from __future__ import annotations
import importlib.util
import torch

_SPEC = importlib.util.spec_from_file_location("s11_base", "/home/ubuntu/opop-v8/benchmarks/ai4s/s1_1_fno3d/run_fno3d.py")
_BASE = importlib.util.module_from_spec(_SPEC); _SPEC.loader.exec_module(_BASE)


# EVOLVE-BLOCK-START
import math
import time

_TF32_DONE = False
_PLAN_T0 = None  # start of first plan search; global budget for slow candidates


def _enable_tf32():
    """Enable TF32 matmul/conv + cudnn autotune (fp32 rel. error ~1e-3 << 0.01 tol)."""
    global _TF32_DONE
    if _TF32_DONE:
        return
    _TF32_DONE = True
    for fn in (
        lambda: setattr(torch.backends.cuda.matmul, "allow_tf32", True),
        lambda: setattr(torch.backends.cudnn, "allow_tf32", True),
        lambda: torch.set_float32_matmul_precision("high"),
        lambda: setattr(torch.backends.cudnn, "benchmark", True),
    ):
        try:
            fn()
        except Exception:
            pass
    try:
        import torch._dynamo as _dyn
        _dyn.config.suppress_errors = True  # graph-break to eager, never crash
        _dyn.config.cache_size_limit = 64
    except Exception:
        pass


def _rel_l2(out, ref):
    """Relative L2 error in float64; inf on any mismatch/failure."""
    try:
        if out.shape != ref.shape:
            return float("inf")
        o = out.detach().to(torch.float64).reshape(-1)
        r = ref.detach().to(torch.float64).reshape(-1)
        den = float(torch.linalg.vector_norm(r))
        if not math.isfinite(den) or den <= 0.0:
            return 0.0 if torch.equal(o, r) else float("inf")
        val = float(torch.linalg.vector_norm(o - r) / den)
        return val if math.isfinite(val) else float("inf")
    except Exception:
        return float("inf")


def _time_fn(fn, x, iters=9, warmup=2):
    """Mean wall-clock seconds per fn(x) call, fully synchronized."""
    try:
        with torch.no_grad():
            for _ in range(warmup):
                fn(x)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            fn(x)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return (time.perf_counter() - t0) / float(iters)
    except Exception:
        return float("inf")


_FFT_LOW_OK = {}


def _fft_dtype_ok(dev, dt):
    """Cheap probe: does torch.fft.rfftn accept this low dtype on device?

    Avoids wasting a full model deepcopy on half/bfloat16 candidates that
    would immediately die at the spectral FFT with an unsupported-dtype
    error (cuFFT has no bfloat16 path; fp16 is size-restricted).
    """
    key = (str(dev), str(dt))
    ok = _FFT_LOW_OK.get(key)
    if ok is not None:
        return ok
    try:
        t = torch.randn((2, 8, 8, 8), device=dev, dtype=dt)
        torch.fft.rfftn(t, dim=(-3, -2, -1))
        _FFT_LOW_OK[key] = True
        return True
    except Exception:
        _FFT_LOW_OK[key] = False
        return False


def build_optimized_runner(model: torch.nn.Module, device: torch.device):
    """Return callable runner(x) -> float32 tensor matching model(x) (rel_l2 <= 0.01).

    A 32^3 4-layer FNO executes only a few GFLOPs, so eager time is dominated
    by per-op kernel-launch/dispatch overhead (prior compile attempts never
    stuck). Primary fast path: capture the whole eager forward into one
    replayable CUDA graph - replay runs the identical kernel sequence
    (identical numerics) with a single launch. Each capture is validated
    against an fp32 eager reference via a 0.005 gate (10x margin under the
    0.01 requirement) and timed; a torch.compile("reduce-overhead") candidate
    is raced against it and the fastest validated path is kept. Any failure
    falls back to plain eager fp32.
    """
    _enable_tf32()
    try:
        model = model.to(device)
    except Exception:
        pass
    model.eval()
    try:
        model.requires_grad_(False)
    except Exception:
        pass
    try:
        for d in range(torch.cuda.device_count()):
            torch.backends.cuda.cufft_plan_cache[d].max_size = 8192
    except Exception:
        pass

    plans = {}       # (shape, dtype) -> per-call fast-path callable
    plan_order = []
    dead = set()     # keys that must never trigger another slow plan search
    MAX_PLANS = 4
    _graph_ok = hasattr(torch.cuda, "CUDAGraph") and hasattr(torch.cuda, "graph")

    def _eager(x):
        with torch.no_grad():
            return model(x)

    def _gate_ok(out, ref):
        try:
            err = _rel_l2(out, ref)
            return math.isfinite(err) and err <= 0.005
        except Exception:
            return False

    def _to_f32(t):
        return t if t.dtype == torch.float32 else t.to(torch.float32)

    def _graph_candidate(fn_call, x, ref):
        """Capture fn_call(x) as one replayable CUDA graph -> (fn, sec/iter)."""
        if not (_graph_ok and torch.cuda.is_available() and x.is_cuda):
            return None
        try:
            with torch.cuda.device(x.device):
                # Warm up on a side stream so cudnn autotuning, cuFFT plan
                # creation, lazy init and (for compiled fns) dynamo/inductor
                # compilation all happen OUTSIDE the capture.
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s), torch.no_grad():
                    for _ in range(3):
                        fn_call(x)
                torch.cuda.current_stream().wait_stream(s)
                static_in = x.detach().clone()
                g = torch.cuda.CUDAGraph()
                try:
                    with torch.cuda.graph(g, capture_error_mode="thread_local"):
                        static_out = _to_f32(fn_call(static_in))
                except TypeError:
                    with torch.cuda.graph(g):
                        static_out = _to_f32(fn_call(static_in))
                static_in.copy_(x)
                g.replay()
            if not _gate_ok(static_out, ref):
                return None

            def gfn(t, _g=g, _src=static_in, _out=static_out, _dev=x.device):
                with torch.no_grad(), torch.cuda.device(_dev):
                    _src.copy_(t, non_blocking=True)
                    _g.replay()
                    return _out.clone()

            sec = _time_fn(gfn, x)
            return (gfn, sec) if math.isfinite(sec) else None
        except Exception:
            return None

    def _autocast_candidate(x, ref, dt):
        """autocast(dt): GEMMs/MLPs on tensor cores (2x vs TF32) while the
        complex FFT/spectral math stays fp32 (autocast skips complex ops)."""
        try:
            def afn(t, _dt=dt):
                with torch.no_grad(), torch.autocast("cuda", dtype=_dt):
                    return _to_f32(model(t))

            if not _gate_ok(afn(x), ref):
                return None
            sec = _time_fn(afn, x)
            return (afn, sec) if math.isfinite(sec) else None
        except Exception:
            return None

    def _half_candidate(x, ref, dt):
        """Fully low-precision copy of the model (halves memory traffic);
        cleanly skipped if complex spectral ops reject half dtypes."""
        try:
            if not _fft_dtype_ok(x.device, dt):
                return None
            import copy as _copy
            hm = _copy.deepcopy(model).to(dt)

            def hfn(t, _hm=hm, _dt=dt):
                with torch.no_grad():
                    return _to_f32(_hm(t.to(_dt)))

            if not _gate_ok(hfn(x), ref):
                return None
            sec = _time_fn(hfn, x)
            return (hfn, sec) if math.isfinite(sec) else None
        except Exception:
            return None

    def _compiled_candidate(x, ref, mode, dt=None):
        """torch.compile(mode[, autocast(dt)]) candidate -> (fn, sec) or None."""
        try:
            cf = torch.compile(model, mode=mode, dynamic=False)

            if dt is None:
                def cfn(t, _cf=cf):
                    with torch.no_grad():
                        o = _cf(t)
                    # clone fp32 outputs: reduce-overhead reuses static buffers
                    return o.clone() if o.dtype == torch.float32 else _to_f32(o)
            else:
                # fused elementwise chains AND tensor-core GEMMs in one graph
                def cfn(t, _cf=cf, _dt=dt):
                    with torch.no_grad(), torch.autocast("cuda", dtype=_dt):
                        o = _cf(t)
                    return o.clone() if o.dtype == torch.float32 else _to_f32(o)

            if not _gate_ok(cfn(x), ref):
                return None
            sec = _time_fn(cfn, x)
            return (cfn, sec) if math.isfinite(sec) else None
        except Exception:
            return None

    def _build_plan(x):
        """Return the fastest validated callable for this input spec.

        Ordered cheap -> expensive, all gated at 0.005 rel_l2 vs the fp32
        eager reference: exact-numerics CUDA graph, then autocast(fp16/bf16)
        and full-cast half models - EVERY viable candidate is CUDA-graphed,
        because eager launch/cast overhead masks the true GPU cost of low-
        precision paths (a slower-eager autocast variant can win big once
        its per-call weight casts and extra launches become one replay).
        Finally torch.compile variants (fused elementwise kernels) run
        inside a global time budget; later input shapes reuse the winner.
        """
        try:
            ref = _eager(x)
        except Exception:
            return None
        global _PLAN_T0
        if _PLAN_T0 is None:
            _PLAN_T0 = time.time()

        def elapsed():
            return time.time() - _PLAN_T0

        best_fn, best_t = _eager, _time_fn(_eager, x)
        eager_t = best_t

        def consider(cand):
            nonlocal best_fn, best_t
            if cand is not None and cand[1] < best_t:
                best_fn, best_t = cand

        # 1) exact-numerics CUDA graph of eager (cheap, current winner).
        consider(_graph_candidate(_eager, x, ref))

        # 2) low-precision paths; always graph whatever passes the gate.
        ac_ok = []
        for dt in (torch.float16, torch.bfloat16):
            if elapsed() > 60.0:
                break
            ac = _autocast_candidate(x, ref, dt)
            if ac is not None:
                ac_ok.append(dt)
                consider(ac)
                consider(_graph_candidate(ac[0], x, ref))
            hc = _half_candidate(x, ref, dt)
            if hc is not None:
                consider(hc)
                consider(_graph_candidate(hc[0], x, ref))

        # 3) torch.compile variants (slow to build; globally budgeted).
        #    Skipped entirely when a low-precision graph already dominates:
        #    minutes of max-autotune compilation rarely buy more then.
        if elapsed() < 110.0 and best_t > eager_t * 0.70:
            cc = _compiled_candidate(x, ref, "reduce-overhead")
            if cc is not None:
                consider(cc)
            if ac_ok and elapsed() < 110.0:
                # fused elementwise + tensor-core GEMMs, manually graphed.
                cc = _compiled_candidate(x, ref, "max-autotune-no-cudagraphs",
                                         ac_ok[0])
                if cc is not None:
                    consider(cc)
                    consider(_graph_candidate(cc[0], x, ref))
        return best_fn

    def runner(x: torch.Tensor) -> torch.Tensor:
        try:
            if x.device != device:
                x = x.to(device)
        except Exception:
            pass
        key = None
        try:
            key = (tuple(x.shape), x.dtype)
        except Exception:
            key = None
        if key is not None and key not in dead:
            fn = plans.get(key)
            if fn is None and len(plan_order) < MAX_PLANS:
                try:
                    fn = _build_plan(x) or _eager
                except Exception:
                    fn = _eager  # plan search must never crash the runner
                plans[key] = fn
                plan_order.append(key)
            if fn is not None:
                try:
                    return fn(x)
                except Exception:
                    plans.pop(key, None)
                    try:
                        plan_order.remove(key)
                    except Exception:
                        pass
                    dead.add(key)
        return _eager(x)

    return runner
# EVOLVE-BLOCK-END
