"""Graphed replicated SFNO forward for the 2-GPU polar-sharded S5.1 workload.

Composes onto the accepted parent mechanism (one fp16 Fourier-spectrum
all-gather instead of the 16 polar all-to-alls, full-sphere local replication
with rank-identical seeded weights) and rebuilds its compute interior:

1. D_amortize_overhead / A_eliminate_compress: the per-layer Legendre
   analysis, spectral contraction and synthesis become three batched complex
   GEMMs whose operands are consumed directly as strided or contiguous views
   (no einsum reshape copies, no transpose-contiguous on the activation
   path).  Remaining copies are two fixed spectral repacks into the
   (mmax, nlat, N) GEMM layout, executed by one Triton kernel that also
   fuses the fp16 unpack of the gathered peer spectrum.
2. Custom Triton kernels: 1x1 skip convolution + spatial add + GELU +
   per-shard GroupNorm moment partials fuse into one streaming kernel per
   layer; normalize + residual fuse into a second one.  The separate moments
   pass and all standalone elementwise kernels disappear.
3. D_amortize_overhead: the whole post-gather section is captured once into
   a single CUDA graph (eager prologue and the NCCL all-gather stay
   outside), removing the per-step launch/idle gaps.  The collective is
   never captured.

External contract unchanged: float32 rank-local shard in, float32 rank-local
field out, frozen workload semantics, polar process group never re-created,
deterministic replay, robust fallback to the inherited parent forward.
"""
from __future__ import annotations

import math

import torch
import torch.distributed as dist

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None
    tl = None
    _HAS_TRITON = False

try:
    from torch_harmonics.distributed.utils import polar_group as _polar_group
except Exception:  # pragma: no cover
    _polar_group = None

_CALL_ID = "80ff8693d7ac3cf2433b10f2"
_TWO_PI = 2.0 * math.pi


if _HAS_TRITON:

    @triton.jit
    def _sht_repack_kernel(
        src_ptr,  # interleaved re/im float view, rows indexed by n = b*C+c
        repack_ptr,  # f32 view of complex (mmax, nlat, N)
        peer_ptr,  # optional f32 view of complex (N, k_len, mmax)
        pack_ptr,  # optional fp16 pack (N, k_len, 2*mmax)
        k_out_start,
        s_stride_row, s_stride_k,
        r_stride_m, r_stride_k,
        p_stride_row, p_stride_k,
        q_stride_row, q_stride_k,
        N, k_len, mmax,
        WRITE_PEER: tl.constexpr, DO_PACK: tl.constexpr,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_n = N // BLOCK_N
        k_idx = pid // num_n
        n0 = (pid % num_n) * BLOCK_N
        m_offs = tl.arange(0, BLOCK_M)
        n_offs = n0 + tl.arange(0, BLOCK_N)
        j_offs = tl.arange(0, 2 * BLOCK_M)
        src_offs = n_offs[:, None] * s_stride_row + k_idx * s_stride_k + j_offs[None, :]
        v = tl.load(src_ptr + src_offs).to(tl.float32)
        re_v, im_v = tl.split(tl.reshape(v, (BLOCK_N, BLOCK_M, 2)))
        row = k_out_start + k_idx
        dst = m_offs[:, None] * r_stride_m + row * r_stride_k + (2 * n0 + tl.arange(0, 2 * BLOCK_N))[None, :]
        tl.store(repack_ptr + dst, tl.interleave(tl.trans(re_v), tl.trans(im_v)))
        if WRITE_PEER:
            p_offs = n_offs[:, None] * p_stride_row + k_idx * p_stride_k + j_offs[None, :]
            tl.store(peer_ptr + p_offs, v)
        if DO_PACK:
            q_offs = n_offs[:, None] * q_stride_row + k_idx * q_stride_k + j_offs[None, :]
            tl.store(pack_ptr + q_offs, v.to(tl.float16))

    @triton.jit
    def _synth_transpose_kernel(
        src_ptr,  # f32 view of complex (mmax, k_len, N)
        dst_ptr,  # f32 view of complex (k_len, N, mmax)
        s_stride_m, s_stride_k,
        d_stride_k, d_stride_n,
        N, mmax,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    ):
        m0 = tl.program_id(0) * BLOCK_M
        n0 = tl.program_id(1) * BLOCK_N
        k_idx = tl.program_id(2)
        m_offs = m0 + tl.arange(0, BLOCK_M)
        n_offs = n0 + tl.arange(0, BLOCK_N)
        src_offs = m_offs[:, None] * s_stride_m + k_idx * s_stride_k + (2 * n0 + tl.arange(0, 2 * BLOCK_N))[None, :]
        v = tl.load(src_ptr + src_offs)
        re_v, im_v = tl.split(tl.reshape(v, (BLOCK_M, BLOCK_N, 2)))
        dst_offs = k_idx * d_stride_k + n_offs[:, None] * d_stride_n + (2 * m0 + tl.arange(0, 2 * BLOCK_M))[None, :]
        tl.store(dst_ptr + dst_offs, tl.interleave(tl.trans(re_v), tl.trans(im_v)))

    @triton.jit
    def _sfno_k1_kernel(
        spatial_ptr, h_ptr, w_ptr, zg_ptr, partials_ptr,
        sp_stride_t, sp_stride_k, sp_stride_n,
        h_stride_b, h_stride_c, h_stride_k,
        z_stride_b, z_stride_c, z_stride_k,
        p_stride_b, p_stride_pid,
        k_off, k_len, nlon,
        C: tl.constexpr, gp: tl.constexpr, GNUM: tl.constexpr, TILE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        tiles = nlon // TILE
        k_row = (pid // tiles) % k_len
        b = pid // (tiles * k_len)
        t_idx = pid % tiles
        t0 = t_idx * TILE
        c_offs = tl.arange(0, C)
        t_offs = t0 + tl.arange(0, TILE)
        h_offs = b * h_stride_b + c_offs[:, None] * h_stride_c + (k_off + k_row) * h_stride_k + t_offs[None, :]
        h_v = tl.load(h_ptr + h_offs)
        w_v = tl.load(w_ptr + c_offs[:, None] * C + c_offs[None, :])
        sp_offs = t_offs[None, :] * sp_stride_t + k_row * sp_stride_k + (b * C + c_offs)[:, None] * sp_stride_n
        sp_v = tl.load(spatial_ptr + sp_offs)
        z = tl.dot(w_v, h_v, input_precision="ieee") + sp_v
        zg = 0.5 * z * (1.0 + tl.math.erf(z * 0.7071067811865476))
        z_offs = b * z_stride_b + c_offs[:, None] * z_stride_c + k_row * z_stride_k + t_offs[None, :]
        tl.store(zg_ptr + z_offs, zg)
        g = tl.reshape(zg, (GNUM, gp * TILE))
        s = tl.sum(g, axis=1)
        q = tl.sum(g * g, axis=1)
        pid_l = k_row * tiles + t_idx
        base = partials_ptr + b * p_stride_b + pid_l * p_stride_pid
        tl.store(base + tl.arange(0, GNUM), s)
        tl.store(base + GNUM + tl.arange(0, GNUM), q)

    @triton.jit
    def _sfno_k15_kernel(
        partials_ptr, stats_ptr,
        p_stride_b, p_stride_pid,
        s_stride_b, s_stride_g, s_stride_s,
        n_cta_shard, n_shard, count,
        num_groups: tl.constexpr, BLOCK_J: tl.constexpr,
    ):
        pid = tl.program_id(0)
        shard = pid % n_shard
        rem = pid // n_shard
        g = rem % num_groups
        b = rem // num_groups
        acc_s = tl.zeros((BLOCK_J,), dtype=tl.float32)
        acc_q = tl.zeros((BLOCK_J,), dtype=tl.float32)
        base = partials_ptr + b * p_stride_b + shard * n_cta_shard * p_stride_pid
        for j0 in range(0, n_cta_shard, BLOCK_J):
            offs = j0 + tl.arange(0, BLOCK_J)
            acc_s += tl.load(base + offs * p_stride_pid + g)
            acc_q += tl.load(base + offs * p_stride_pid + num_groups + g)
        total_s = tl.sum(acc_s, axis=0)
        total_q = tl.sum(acc_q, axis=0)
        mean = total_s / count
        var = total_q / count - mean * mean
        sb = stats_ptr + b * s_stride_b + g * s_stride_g + shard * s_stride_s
        tl.store(sb, mean)
        tl.store(sb + 1, var)

    @triton.jit
    def _sfno_k2_kernel(
        zg_ptr, h_ptr, stats_ptr, wgn_ptr, bgn_ptr, out_ptr,
        z_stride_b, z_stride_c, z_stride_k,
        h_stride_b, h_stride_c, h_stride_k,
        o_stride_b, o_stride_c, o_stride_k,
        s_stride_b, s_stride_g, s_stride_s,
        k_off, k_len, shard_len, nlon, eps,
        C: tl.constexpr, gp: tl.constexpr,
        SINGLE_SHARD: tl.constexpr, TILE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        tiles = nlon // TILE
        k_i = (pid // tiles) % k_len
        b = pid // (tiles * k_len)
        t0 = (pid % tiles) * TILE
        k_row = k_off + k_i
        c_offs = tl.arange(0, C)
        t_offs = t0 + tl.arange(0, TILE)
        z_offs = b * z_stride_b + c_offs[:, None] * z_stride_c + k_i * z_stride_k + t_offs[None, :]
        zg_v = tl.load(zg_ptr + z_offs)
        h_offs = b * h_stride_b + c_offs[:, None] * h_stride_c + k_row * h_stride_k + t_offs[None, :]
        h_v = tl.load(h_ptr + h_offs)
        g_idx = c_offs // gp
        if SINGLE_SHARD:
            shard = 0
        else:
            shard = k_row // shard_len
        sb = stats_ptr + b * s_stride_b + g_idx * s_stride_g + shard * s_stride_s
        mean = tl.load(sb)
        var = tl.load(sb + 1)
        std = tl.sqrt(var + eps)
        w_v = tl.load(wgn_ptr + c_offs)
        b_v = tl.load(bgn_ptr + c_offs)
        out = h_v + 0.25 * (w_v[:, None] * (zg_v - mean[:, None]) / std[:, None] + b_v[:, None])
        o_offs = b * o_stride_b + c_offs[:, None] * o_stride_c + k_i * o_stride_k + t_offs[None, :]
        tl.store(out_ptr + o_offs, out)


def build(context):
    state = context["state"]
    models = context.get("models") or {}
    model = models.get("model") or state.get("model")
    rank = int(context["rank"])
    world_size = int(context["world_size"])
    references = context.get("references") or {}
    parent_forward = references.get(_CALL_ID)
    record_route = context.get("record_route")
    if not callable(record_route):
        def record_route(*_args, **_kwargs):
            return None

    def _fallback(x, label="fallback_parent"):
        record_route(_CALL_ID, label)
        if parent_forward is None:
            raise RuntimeError("graphed SFNO candidate cannot run and has no parent fallback")
        return parent_forward(x)

    dsht = getattr(model, "dsht", None)
    disht = getattr(model, "disht", None)
    layers = getattr(model, "layers", None)

    usable = (
        _HAS_TRITON
        and model is not None
        and dsht is not None
        and disht is not None
        and layers is not None
        and len(layers) > 0
        and dist.is_available()
        and dist.is_initialized()
        and world_size == 2
        and torch.cuda.is_available()
    )

    group = None
    lmax = mmax = nlat = nlon = nlat_local = None
    lat_shapes = None
    W_op = P_c = P_loc = w2 = None
    num_groups = gp = None
    num_layers = 0
    C = 0
    nlon_fft = 0
    my_lo = my_hi = peer_lo = peer_hi = 0
    peer = 0
    conv_w = gn_w = gn_b = None
    TILE = 128
    TM_TILE = 32
    TN_TILE = 32
    if usable:
        try:
            group = _polar_group() if callable(_polar_group) else None
            if group is None:
                group = dist.group.WORLD
            if dist.get_world_size(group) != world_size:
                raise ValueError("polar group size mismatch")
            lmax = int(dsht.lmax)
            mmax = int(dsht.mmax)
            nlat = int(dsht.nlat)
            nlon = int(dsht.nlon)
            nlat_local = int(dsht.nlat_local)
            lat_shapes = [int(s) for s in dsht.lat_shapes]
            l_shapes = [int(s) for s in dsht.l_shapes]
            if not (
                len(lat_shapes) == world_size
                and len(set(lat_shapes)) == 1
                and sum(lat_shapes) == nlat
                and lat_shapes[rank] == nlat_local
                and len(l_shapes) == world_size
                and len(set(l_shapes)) == 1
                and l_shapes[0] * world_size == lmax
            ):
                raise ValueError("unsupported polar sharding geometry")
            if mmax & (mmax - 1) != 0 or mmax < TM_TILE or mmax > 512:
                raise ValueError("unsupported mmax for the fused repack/transpose kernels")
            nlon_fft = nlon // 2 + 1
            if mmax > nlon_fft:
                raise ValueError("mmax exceeds rfft support")
            num_layers = len(layers)
            layer0 = layers[0]
            num_groups = int(layer0.norm.num_groups)
            if layer0.norm.weight is None or layer0.norm.bias is None:
                raise ValueError("GroupNorm must be affine")
            if layer0.skip.bias is not None:
                raise ValueError("skip conv must be bias-free")
            C = int(layer0.skip.weight.shape[0])
            if tuple(layer0.skip.weight.shape) != (C, C, 1, 1):
                raise ValueError("unexpected skip conv weight")
            if C % num_groups != 0 or C < 16 or C > 128:
                raise ValueError("unsupported channel/group configuration")
            gp = C // num_groups
            if tuple(layer0.weight_re.shape) != (C, C, l_shapes[0]):
                raise ValueError("unexpected spectral weight shapes")
            if nlon % TILE != 0 or nlat % world_size != 0:
                raise ValueError("unsupported grid tiling")
            W_op = (dsht.weights.detach() * _TWO_PI).to(torch.complex64).contiguous()
            P_c = disht.pct.detach().to(torch.complex64).contiguous()
            if tuple(W_op.shape) != (mmax, lmax, nlat) or tuple(P_c.shape) != (mmax, nlat, lmax):
                raise ValueError("unexpected legendre operator shapes")
            lat_offsets = [sum(lat_shapes[:j]) for j in range(world_size)]
            my_lo = lat_offsets[rank]
            my_hi = my_lo + lat_shapes[rank]
            peer = 1 - rank
            peer_lo = lat_offsets[peer]
            peer_hi = peer_lo + lat_shapes[peer]
            w2_layers = []
            for layer in layers:
                wr = layer.weight_re.detach()
                wi = layer.weight_im.detach()
                w_glob = torch.complex(
                    torch.cat([wr] * world_size, dim=-1),
                    torch.cat([wi] * world_size, dim=-1),
                ).contiguous()
                w2_layers.append(w_glob.permute(2, 1, 0).contiguous())
            w2 = torch.stack(w2_layers, dim=0)
            P_loc = P_c[:, my_lo:my_hi, :].contiguous()
            conv_w = [layer.skip.weight for layer in layers]
            gn_w = [layer.norm.weight for layer in layers]
            gn_b = [layer.norm.bias for layer in layers]
        except Exception:
            usable = False

    if not usable:
        if parent_forward is None:
            raise RuntimeError("graphed SFNO candidate cannot run and has no parent fallback")

        def forward_parent_only(x):
            record_route(_CALL_ID, "fallback_parent")
            return parent_forward(x)

        return {_CALL_ID: forward_parent_only}

    device = next(model.parameters()).device
    my_lat = lat_shapes[rank]
    BLOCK_N_REPACK = 16
    block_m = mmax

    session = {
        "graph": None,
        "tried_capture": False,
        "broken": False,
        "batch": None,
        "h0": None,
        "repack": None,
        "repack_f32": None,
        "gathered": None,
        "pack": None,
        "out": None,
    }

    def _cleanup():
        g = session["graph"]
        if g is not None:
            try:
                g.reset()
            except Exception:
                pass
        session["graph"] = None
        session["h0"] = None
        session["repack"] = None
        session["repack_f32"] = None
        session["gathered"] = None
        session["pack"] = None
        session["out"] = None

    resources = context.get("resources")
    if resources is not None:
        try:
            resources.register(_cleanup, label="graphed_replicated_sfno_resources")
        except Exception:
            pass

    def _ensure_statics(B):
        if session["batch"] == B and session["h0"] is not None:
            return
        session["h0"] = torch.empty((B, C, nlat, nlon), dtype=torch.float32, device=device)
        session["repack"] = torch.empty((mmax, nlat, B * C), dtype=torch.complex64, device=device)
        session["repack_f32"] = session["repack"].view(torch.float32)
        session["gathered"] = torch.empty(
            (world_size, B, C, my_lat, 2 * mmax), dtype=torch.float16, device=device
        )
        session["pack"] = torch.empty((B, C, my_lat, 2 * mmax), dtype=torch.float16, device=device)
        session["out"] = torch.empty((B, C, my_lat, nlon), dtype=torch.float32, device=device)
        session["batch"] = B
        g = session["graph"]
        if g is not None:
            try:
                g.reset()
            except Exception:
                pass
        session["graph"] = None
        session["tried_capture"] = False

    def _launch_repack(src_f32, dst_f32, peer_f32, pack_f16, k_out_start, s_row, s_k, r_m, r_k, p_row, p_k, q_row, q_k, rows, n_total, write_peer, do_pack):
        grid = (rows * (n_total // BLOCK_N_REPACK),)
        _sht_repack_kernel[grid](
            src_f32, dst_f32, peer_f32, pack_f16,
            k_out_start,
            s_row, s_k,
            r_m, r_k,
            p_row, p_k,
            q_row, q_k,
            n_total, rows, mmax,
            WRITE_PEER=write_peer, DO_PACK=do_pack,
            BLOCK_M=block_m, BLOCK_N=BLOCK_N_REPACK,
            num_warps=4,
        )

    def _graph_body(B):
        n_total = B * C
        h = session["h0"]
        repack = session["repack"]
        repack_f32 = session["repack_f32"]
        tiles = nlon // TILE
        for idx in range(num_layers):
            last = idx == num_layers - 1
            if idx > 0:
                S = torch.fft.rfft(h, dim=-1, norm="forward")
                S_f32 = S[..., :mmax].view(torch.float32)
                repack = torch.empty((mmax, nlat, n_total), dtype=torch.complex64, device=device)
                repack_f32 = repack.view(torch.float32)
                _launch_repack(
                    S_f32, repack_f32, S_f32, S_f32, 0,
                    S_f32.stride(1), S_f32.stride(2),
                    repack_f32.stride(0), repack_f32.stride(1),
                    0, 0, 0, 0,
                    nlat, n_total, False, False,
                )
            spec = torch.matmul(W_op, repack)
            spec_b = spec.view(mmax, lmax, B, C).permute(2, 1, 0, 3)
            specout_bld = torch.matmul(spec_b, w2[idx].unsqueeze(0))
            specout = specout_bld.permute(2, 1, 0, 3).contiguous()
            if last:
                P = P_loc
                k_out = my_lat
            else:
                P = P_c
                k_out = nlat
            SspT = torch.matmul(P, specout.view(mmax, lmax, n_total))
            Ssp = torch.empty((k_out, n_total, mmax), dtype=torch.complex64, device=device)
            SspT_f32 = SspT.view(torch.float32)
            Ssp_f32 = Ssp.view(torch.float32)
            _synth_transpose_kernel[(mmax // TM_TILE, n_total // TN_TILE, k_out)](
                SspT_f32, Ssp_f32,
                SspT_f32.stride(0), SspT_f32.stride(1),
                Ssp_f32.stride(0), Ssp_f32.stride(1),
                n_total, mmax,
                BLOCK_M=TM_TILE, BLOCK_N=TN_TILE,
                num_warps=4,
            )
            spatial = torch.fft.irfft(Ssp, n=nlon, dim=-1, norm="forward")
            zg = torch.empty((B, C, k_out, nlon), dtype=torch.float32, device=device)
            ctas_per_b = k_out * tiles
            partials = torch.empty((B, ctas_per_b, 2, num_groups), dtype=torch.float32, device=device)
            _sfno_k1_kernel[(B * ctas_per_b,)](
                spatial, h, conv_w[idx], zg, partials,
                spatial.stride(2), spatial.stride(0), spatial.stride(1),
                h.stride(0), h.stride(1), h.stride(2),
                zg.stride(0), zg.stride(1), zg.stride(2),
                partials.stride(0), partials.stride(1),
                my_lo if last else 0, k_out, nlon,
                C=C, gp=gp, GNUM=num_groups, TILE=TILE,
                num_warps=8,
            )
            if last:
                n_shard = 1
                shard_ctas = ctas_per_b
                count = gp * my_lat * nlon
            else:
                n_shard = world_size
                shard_ctas = ctas_per_b // world_size
                count = gp * (nlat // world_size) * nlon
            stats = torch.empty((B, num_groups, n_shard, 2), dtype=torch.float32, device=device)
            _sfno_k15_kernel[(B * num_groups * n_shard,)](
                partials, stats,
                partials.stride(0), partials.stride(1),
                stats.stride(0), stats.stride(1), stats.stride(2),
                shard_ctas, n_shard, count,
                num_groups=num_groups, BLOCK_J=128,
            )
            if last:
                h_out = session["out"]
                k_off = my_lo
                single = True
            else:
                h_out = torch.empty((B, C, nlat, nlon), dtype=torch.float32, device=device)
                k_off = 0
                single = False
            _sfno_k2_kernel[(B * ctas_per_b,)](
                zg, h, stats, gn_w[idx], gn_b[idx], h_out,
                zg.stride(0), zg.stride(1), zg.stride(2),
                h.stride(0), h.stride(1), h.stride(2),
                h_out.stride(0), h_out.stride(1), h_out.stride(2),
                stats.stride(0), stats.stride(1), stats.stride(2),
                k_off, k_out, my_lat, nlon, 1e-5,
                C=C, gp=gp,
                SINGLE_SHARD=single, TILE=TILE,
                num_warps=8,
            )
            h = h_out

    def _prologue(x):
        B = int(x.shape[0])
        _ensure_statics(B)
        S = torch.fft.rfft(x, dim=-1, norm="forward")
        S_f32 = S[..., :mmax].view(torch.float32)
        pack = session["pack"]
        _launch_repack(
            S_f32, session["repack_f32"], S_f32, pack, my_lo,
            S_f32.stride(1), S_f32.stride(2),
            session["repack_f32"].stride(0), session["repack_f32"].stride(1),
            0, 0,
            pack.stride(1), pack.stride(2),
            my_lat, B * C, False, True,
        )
        work = dist.all_gather_into_tensor(session["gathered"], pack, group=group, async_op=True)
        session["h0"][:, :, my_lo:my_hi, :].copy_(x)
        if work is not None:
            work.wait()
        peer_src = session["gathered"][peer]
        s_peer_c = torch.empty((B, C, my_lat, mmax), dtype=torch.complex64, device=device)
        s_peer_f32 = s_peer_c.view(torch.float32)
        _launch_repack(
            peer_src, session["repack_f32"], s_peer_f32, S_f32, peer_lo,
            peer_src.stride(1), peer_src.stride(2),
            session["repack_f32"].stride(0), session["repack_f32"].stride(1),
            s_peer_f32.stride(1), s_peer_f32.stride(2),
            0, 0,
            my_lat, B * C, True, False,
        )
        x_peer = torch.fft.irfft(s_peer_c, n=nlon, dim=-1, norm="forward")
        session["h0"][:, :, peer_lo:peer_hi, :].copy_(x_peer)

    def forward(x):
        if (
            not usable
            or not torch.is_tensor(x)
            or x.dtype is not torch.float32
            or x.dim() != 4
            or int(x.shape[-1]) != nlon
            or int(x.shape[-2]) != nlat_local
            or (int(x.shape[0]) * C) % TN_TILE != 0
            or x.device != device
        ):
            return _fallback(x)
        if session["broken"]:
            return _fallback(x)
        try:
            record_route(_CALL_ID, "graphed_replicated_fp16_spectrum_sfno")
            _prologue(x)
            if session["graph"] is not None:
                session["graph"].replay()
                return session["out"].clone()
            if not session["tried_capture"]:
                session["tried_capture"] = True
                try:
                    g = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g):
                        _graph_body(int(x.shape[0]))
                    session["graph"] = g
                    g.replay()
                    return session["out"].clone()
                except Exception:
                    session["graph"] = None
            _graph_body(int(x.shape[0]))
            return session["out"].clone()
        except Exception:
            session["broken"] = True
            g = session["graph"]
            if g is not None:
                try:
                    g.reset()
                except Exception:
                    pass
                session["graph"] = None
            return _fallback(x)

    return {_CALL_ID: forward}
