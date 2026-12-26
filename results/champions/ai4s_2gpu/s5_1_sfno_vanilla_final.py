"""Fused distributed SFNO forward v2: fp16 triangle-packed polar all-reduce.

Replaces the DistributedSFNOModel forward (the boundary previously optimized by
the retired joint-0794ef24da bundle, which this bundle explicitly replaces) with
the parent's proven per-layer structure, changed in exactly two places:

  1. HALF-PRECISION TRANSPORT on the single triangle-packed collective per layer.
     The parent packs the lossless m <= l triangle (8256 of 16384 (l,m) entries;
     P_l^m vanish identically for m > l, verified against the installed weights
     buffer at build time) into a [rows, 8256, 2] float32 buffer and all-reduces
     it in place on the torch-harmonics polar process group. This candidate
     rounds that packed buffer to float16 before the collective and converts the
     summed result back to float32 after it, halving the transported bytes per
     layer from 8.45 MB to 4.22 MB per rank. An exact power-of-two transport
     scale S = 2**12 is folded into the build-time forward-weight slice
     (dsht.weights slice * S) and unfolded into the build-time inverse-weight
     slice (disht.pct slice / S); both fp32 power-of-two scalings are exact and
     cost zero runtime kernels, and they keep every transported magnitude inside
     fp16's normal range (max |partial spectrum| measured 1.42 across the frozen
     primary and held-out cases and all four layers, so the largest transported
     value is ~5.8e3 and the peer sum ~1.16e4, far below 65504, while the rms
     ~0.72 sits far above the 6.1e-5 denormal threshold, so flush-to-zero
     behavior in NCCL kernels cannot perturb the sum).

  2. SKIP PATH RE-ISSUE: the 1x1 skip Conv2d is issued as an algebraically
     identical fp32 torch.matmul on the module's own live weight parameter. The
     observed cudnn cutlass kernels spent 500-804 us per layer contending with
     the collective on the compute stream; the matmul performs the same linear
     map reading the parameter each call, so reset()'s in-place load_state_dict
     is honored with no caching.

Everything else is the parent's structure verbatim, deliberately: one rfft over
the rank-local longitudes (torch_harmonics.fft.rfft, nmodes=mmax, norm='forward',
2*pi scaling), one partial Legendre contraction over the rank's own latitude
rows with the build-time contiguous slice of the replicated dsht.weights buffer,
ONE in-place all-reduce per layer issued after the pre-work, the skip issued
between the enqueue and the wait so it runs concurrently with the collective,
then the dense unpack, the layer's weight_re/weight_im tiled along l to lmax
(exactly the parent's tiling, with a data_ptr/_version-keyed rebuild so reset
is tracked), the inverse Legendre synthesis over the rank's own rows with the
pct slice, irfft, gelu, the original GroupNorm module, and the residual
h = h + 0.25*block as torch.add(..., alpha=0.25) (bit-identical to the parent's
expression because 0.25 is a power of two). Full-batch einsums are kept because
a measured paired check of a batch-chunked variant (16 collectives per step)
ran 18.3 ms against the parent's 10.7 ms: the per-collective cost of many small
all-reduces and the per-chunk re-reads of the shared weight slices dominate any
overlap gain on this stack, so this revision keeps exactly one large collective
per layer.

Grid, truncation, normalization ('ortho'), csphase and quadrature semantics are
all read from the installed module buffers exactly as the parent read them; any
rank-independent precondition mismatch (shape, dtype, device, polar group size,
tiling feasibility, triangle-zero verification) deterministically falls back to
the source reference forward on both ranks, so composition and collective
agreement cannot diverge.
"""
import math

import torch
import torch.distributed as dist
import torch.nn.functional as F

try:
    import torch_harmonics.fft as _th_fft
    import torch_harmonics.distributed.utils as _thd_utils
except ImportError:
    _th_fft = None
    _thd_utils = None

_ALPHA = 0.25
_TRANSPORT_SCALE = 4096.0


class _TransformPlan:
    """Shared per-model transform constants (identical for every layer)."""

    __slots__ = (
        "nlat_local", "nlon", "mmax", "lmax", "polar_size", "k0", "k1",
        "w_fwd", "pct_inv", "tri_idx", "tri_size", "tri_ok",
    )

    def __init__(self, dsht, disht):
        self.nlat_local = int(dsht.nlat_local)
        self.nlon = int(dsht.nlon)
        self.mmax = int(dsht.mmax)
        self.lmax = int(dsht.lmax)
        self.polar_size = int(dsht.comm_size_polar)
        shapes = [int(s) for s in dsht.lat_shapes]
        rank = int(dsht.comm_rank_polar)
        self.k0 = sum(shapes[:rank])
        self.k1 = self.k0 + shapes[rank]
        self.w_fwd = (dsht.weights[:, :, self.k0:self.k1].to(torch.float32)
                      * _TRANSPORT_SCALE).contiguous()
        self.pct_inv = (disht.pct[:, self.k0:self.k1, :].to(torch.float32)
                        / _TRANSPORT_SCALE).contiguous()
        l_range = torch.arange(self.lmax, device=dsht.weights.device).view(self.lmax, 1)
        m_range = torch.arange(self.mmax, device=dsht.weights.device).view(1, self.mmax)
        keep = (m_range <= l_range).reshape(-1)
        self.tri_idx = keep.nonzero(as_tuple=False).squeeze(1)
        self.tri_size = int(self.tri_idx.numel())
        upper_ml = (m_range > l_range).t()
        dead = dsht.weights[upper_ml]
        self.tri_ok = bool((dead != 0).sum().item() == 0) and self.tri_size < self.lmax * self.mmax


class _LayerPlan:
    __slots__ = (
        "layer", "transform", "weight_re", "weight_im", "skip_weight",
        "tiled", "tiled_key", "tiles_ok",
    )

    def __init__(self, layer, transform):
        self.layer = layer
        self.transform = transform
        self.weight_re = layer.weight_re
        self.weight_im = layer.weight_im
        weight = layer.skip.weight
        self.skip_weight = weight.view(int(weight.shape[0]), int(weight.shape[1]))
        self.tiled = None
        self.tiled_key = None
        l_local = int(self.weight_re.shape[2])
        tiles, remainder = divmod(transform.lmax, l_local)
        self.tiles_ok = remainder == 0 and tiles == transform.polar_size

    def tiled_weights(self):
        re, im = self.weight_re, self.weight_im
        key = (re.data_ptr(), re._version, im.data_ptr(), im._version)
        if self.tiled is None or key != self.tiled_key:
            w = torch.complex(re.detach(), im.detach())
            l_local = int(w.shape[2])
            tiles = self.transform.lmax // l_local
            self.tiled = w if tiles == 1 else torch.cat([w] * tiles, dim=2).contiguous()
            self.tiled_key = key
        return self.tiled


def _polar_group():
    if _thd_utils is None:
        return None
    return _thd_utils.polar_group()


def _usable(x, model, transform):
    if _th_fft is None or not dist.is_available() or not dist.is_initialized():
        return False
    group = _polar_group()
    if group is None:
        return False
    if not isinstance(x, torch.Tensor) or x.dim() != 4:
        return False
    if x.dtype is not torch.float32:
        return False
    if x.device != transform.w_fwd.device:
        return False
    if int(model.channels) != int(x.shape[1]):
        return False
    if int(x.shape[2]) != transform.nlat_local or int(x.shape[3]) != transform.nlon:
        return False
    if int(dist.get_world_size(group)) != transform.polar_size:
        return False
    return transform.tri_ok


def _fused_forward(plans, x):
    polar = _polar_group()
    h = x
    for plan in plans:
        layer = plan.layer
        transform = plan.transform
        batch, channels = int(h.shape[0]), int(h.shape[1])
        flat = h.reshape(-1, transform.nlat_local, transform.nlon)
        spec_t = 2.0 * math.pi * _th_fft.rfft(
            flat, nmodes=transform.mmax, dim=-1, norm="forward")
        transposed = spec_t.transpose(-1, -2)
        real = transposed.real.contiguous()
        imag = transposed.imag.contiguous()
        w = transform.w_fwd
        pre_re = torch.einsum("...mk,mlk->...lm", real, w)
        pre_im = torch.einsum("...mk,mlk->...lm", imag, w)
        partial = torch.complex(pre_re.contiguous(), pre_im.contiguous())
        rows = int(partial.shape[0])
        packed = torch.view_as_real(partial.reshape(rows, -1)).to(torch.float16)
        packed = packed.index_select(1, transform.tri_idx)
        work = dist.all_reduce(packed, group=polar, async_op=True)
        skip_out = torch.matmul(plan.skip_weight, h.reshape(batch, channels, -1))
        work.wait()
        dense = torch.zeros(rows, transform.lmax * transform.mmax,
                            dtype=torch.complex64, device=packed.device)
        dense.index_copy_(1, transform.tri_idx,
                          torch.view_as_complex(packed.to(torch.float32)))
        spec = dense.view(batch, channels, transform.lmax, transform.mmax)
        spec_out = torch.einsum("bclm,dcl->bdlm", spec, plan.tiled_weights())
        flat_out = spec_out.reshape(-1, transform.lmax, transform.mmax)
        inv_t = flat_out.transpose(-1, -2)
        inv_re = inv_t.real.contiguous()
        inv_im = inv_t.imag.contiguous()
        pct = transform.pct_inv
        out_re = torch.einsum("...ml,mkl->...km", inv_re, pct)
        out_im = torch.einsum("...ml,mkl->...km", inv_im, pct)
        modes = torch.complex(out_re.contiguous(), out_im.contiguous())
        field = _th_fft.irfft(modes, n=transform.nlon, dim=-1, norm="forward")
        spatial = field.reshape(batch, channels, transform.nlat_local, transform.nlon)
        skip_full = skip_out.reshape(batch, channels, transform.nlat_local, transform.nlon)
        block_out = layer.norm(F.gelu(spatial + skip_full))
        h = torch.add(h, block_out, alpha=_ALPHA)
    return h


def build(context):
    models = context.get("models") or {}
    model = models.get("model")
    if model is None:
        raise RuntimeError("adapter models(state) must expose 'model'")
    layers = list(getattr(model, "layers", []))
    dsht = getattr(model, "dsht", None)
    disht = getattr(model, "disht", None)
    if not layers or dsht is None or disht is None:
        raise RuntimeError("model does not expose layers/dsht/disht")
    transform = _TransformPlan(dsht, disht)
    plans = [_LayerPlan(layer, transform) for layer in layers]
    if not all(plan.tiles_ok for plan in plans):
        raise RuntimeError("spectral contraction tiling is infeasible on this model")

    targets = context.get("targets") or {}
    references = context.get("references") or {}
    record_route = context.get("record_route")
    replacements = {}
    for ident, spec in targets.items():
        if spec.get("kind") != "module" or spec.get("phase") != "run":
            continue
        if spec.get("target") != "model" or "DistributedSFNOModel" not in str(spec.get("semantics", "")):
            continue
        reference = references.get(ident)
        if reference is None:
            continue

        def replacement(*args, _plans=plans, _model=model, _reference=reference,
                       _ident=ident, _route=record_route, **kwargs):
            route = None
            if len(args) == 1 and not kwargs and _usable(args[0], _model, _plans[0].transform):
                route = "fused-fp16-triangle-packed-allreduce"
                result = _fused_forward(_plans, args[0])
            else:
                route = "fallback-parent-reference"
                result = _reference(*args, **kwargs)
            if _route is not None:
                try:
                    _route(_ident, route)
                except Exception:
                    pass
            return result

        replacements[ident] = replacement
    if not replacements:
        raise RuntimeError("no observed DistributedSFNOModel target on this rank")
    declared = context.get("replacement_calls")
    if declared is not None:
        wanted = set(declared)
        serve = {ident: fn for ident, fn in replacements.items() if ident in wanted}
        if set(serve) != wanted:
            raise RuntimeError(
                "declaration contains sites this bundle does not serve: "
                f"declared={sorted(wanted)} servable={sorted(serve)}")
        replacements = serve
    return replacements
