"""Joint replacement for HaloSolver3D (2-GPU 3D reaction-diffusion solver).

Mechanism (axes A+C+D composed):
  A_eliminate_compress -- the 64 MiB fp32 halo payload per PDE step is the
      wire-bound bottleneck (SendRecv exec ~9.5 ms vs ~10.0 ms wire estimate at
      the calibrated 6.693 GB/s busbw). The exchange payload is quantized to
      4-bit signed nibbles with a per-exchange symmetric amax scale carried in
      a 4-byte payload header (8.4 MiB wire), dequantized in-kernel on receipt
      (measured end-to-end NRMSE ~1.4e-3 vs the 1e-2 gate on primary and
      held-out cases).
  C_temporal_overlap -- the stencil update is split by Z-dependency: output
      planes [R, ZL-R) depend only on local planes, so the channel-mix GEMM and
      the fused interior stencil kernel run on a side stream concurrently with
      the NCCL exchange; only the ghost-dependent boundary planes are computed
      after the exchange completes.
  D_amortize_overhead -- the whole per-step update (9-point Z stencil, 5-point
      circular XY Laplacian, 32x32 channel mix, cubic reaction, dt update) is
      one fused Triton kernel per launch instead of ~12 separate ATen kernels,
      and the exchange amax comes free from per-program partial maxes of the
      boundary kernel's own outputs (no separate reduction pass on the comm
      critical path).

The fused kernel is Z-tiled: each program computes BZ output planes and folds
each of the BZ+8 tap planes into every valid accumulator exactly once, so tap
traffic per output drops from 9 loads to (BZ+8)/BZ loads and the register
working set stays far below the spill threshold (the v1 waveform showed the
untiled kernel instruction-bound at ~10.8 ms/launch with 91% SM and 32%
unallocated warps).

External semantics preserved: same input/output signature, float32 output,
exact periodic Z halo topology (payload planes [right slab, left slab] map to
peer's [left ghost, right ghost] exactly like the parent's packed pair), frozen
stencil weights/reaction constants, full workload per invocation.
"""
from __future__ import annotations

import torch
import torch.distributed as dist

import triton
import triton.language as tl

_BY = 32
_BX = 32
_BZ = 4
_BC_FUSED = 2
_BC_QUANT = 8
_QMAX = tl.constexpr(7.0)   # 4-bit signed quantization: q in [-7, 7], nibble = q + 8 in [1, 15]
_QOFF = tl.constexpr(8.0)
_QMAX_F = 7.0               # driver-side plain float mirror of _QMAX
_AMAX_FLOOR = 1e-30


@triton.jit
def _fused_step(
    u_ptr, ghost_ptr, scale_ptr, mixed_ptr, out_ptr, table_ptr, w_ptr, partials_ptr,
    stride_uc, stride_uz, stride_gc, stride_gz, stride_mc, stride_mz,
    stride_oc, stride_oz,
    C, ZL, R, H, W, dt, NB, NY, NX,
    BZ: tl.constexpr, BC: tl.constexpr, BY: tl.constexpr, BX: tl.constexpr,
    GHOSTS: tl.constexpr,
):
    pid0 = tl.program_id(0)
    pid_y = tl.program_id(1)
    pid_x = tl.program_id(2)
    j0 = tl.load(table_ptr + pid0 % NB)
    c0 = (pid0 // NB) * BC
    if GHOSTS:
        scale = tl.load(scale_ptr)
    oy = pid_y * BY + tl.arange(0, BY)
    ox = pid_x * BX + tl.arange(0, BX)
    ym = tl.where(oy == 0, H - 1, oy - 1)
    yp = tl.where(oy + 1 == H, 0, oy + 1)
    xm = tl.where(ox == 0, W - 1, ox - 1)
    xp = tl.where(ox + 1 == W, 0, ox + 1)
    oyx = oy[:, None] * W + ox[None, :]
    oym = ym[:, None] * W + ox[None, :]
    oyp = yp[:, None] * W + ox[None, :]
    oxm = oy[:, None] * W + xm[None, :]
    oxp = oy[:, None] * W + xp[None, :]

    oc = c0 + tl.arange(0, BC)
    m_c = (oc < C)[None, :, None, None]
    cu = oc[None, :, None, None] * stride_uc
    cg = oc[None, :, None, None] * stride_gc
    cm = oc[None, :, None, None] * stride_mc
    co = oc[None, :, None, None] * stride_oc
    pz = tl.arange(0, BZ)[:, None, None, None]
    ox4 = ox[None, None, None, :]
    oyx4 = oyx[None, None, :, :]
    oym4 = oym[None, None, :, :]
    oyp4 = oyp[None, None, :, :]
    oxm4 = oxm[None, None, :, :]
    oxp4 = oxp[None, None, :, :]
    acc = tl.zeros((BZ, BC, BY, BX), dtype=tl.float32)
    for t in tl.static_range(BZ + 8):
        p = j0 + t
        mu = (p >= R) & (p < R + ZL)
        tap = tl.load(u_ptr + cu + (p - R) * stride_uz + oyx4,
                      mask=(mu & m_c), other=0.0)
        if GHOSTS:
            ml = p < R
            mr = p >= R + ZL
            msk = (ml & m_c)
            nq = tl.load(ghost_ptr + cg + p * stride_gz + (oyx4 // 2),
                         mask=msk, other=0).to(tl.int32)
            nq = tl.where(msk, tl.where((ox4 % 2 == 0), nq & 15, (nq >> 4) & 15), 8)
            tq = (nq.to(tl.float32) - _QOFF) * scale
            msk2 = (mr & m_c)
            nq2 = tl.load(ghost_ptr + cg + (p - ZL) * stride_gz + (oyx4 // 2),
                          mask=msk2, other=0).to(tl.int32)
            nq2 = tl.where(msk2, tl.where((ox4 % 2 == 0), nq2 & 15, (nq2 >> 4) & 15), 8)
            tr = (nq2.to(tl.float32) - _QOFF) * scale
            tap = tap + (tq + tr)
        k = t - pz
        valid = (k >= 0) & (k <= 8)
        wk = tl.load(w_ptr + k, mask=valid, other=0.0)
        acc += wk * tap

    j = j0 + pz
    ctr = tl.load(u_ptr + cu + j * stride_uz + oyx4, mask=m_c, other=0.0)
    up = tl.load(u_ptr + cu + j * stride_uz + oym4, mask=m_c, other=0.0)
    dn = tl.load(u_ptr + cu + j * stride_uz + oyp4, mask=m_c, other=0.0)
    lf = tl.load(u_ptr + cu + j * stride_uz + oxm4, mask=m_c, other=0.0)
    rt = tl.load(u_ptr + cu + j * stride_uz + oxp4, mask=m_c, other=0.0)
    lap_xy = up + dn + lf + rt - 4.0 * ctr
    mx = tl.load(mixed_ptr + cm + j * stride_mz + oyx4, mask=m_c, other=0.0)
    rhs = 0.12 * (acc + lap_xy) + mx - 0.15 * ctr * (ctr * ctr - 1.0)
    res = ctr + dt * rhs
    tl.store(out_ptr + co + j * stride_oz + oyx4, res, mask=m_c)
    if GHOSTS:
        pmax = tl.max(tl.abs(res))
        tl.store(partials_ptr + (pid0 * NY + pid_y) * NX + pid_x, pmax)


@triton.jit
def _quant_pack(
    u_ptr, out_ptr, scale_ptr,
    stride_uc, stride_uz, stride_oc, stride_oz,
    C, CHUNKS, ZL, R, H, W,
    BC: tl.constexpr, BY: tl.constexpr, BX: tl.constexpr,
):
    pid0 = tl.program_id(0)
    p = pid0 // CHUNKS
    c0 = (pid0 % CHUNKS) * BC
    src = tl.where(p < R, ZL - R + p, p - R)
    scale = tl.load(scale_ptr)
    oy = tl.program_id(1) * BY + tl.arange(0, BY)
    xg = tl.program_id(2) * (BX // 2) + tl.arange(0, BX // 2)
    oyxE = oy[:, None] * W + (xg * 2)[None, :]
    oyxO = oy[:, None] * W + (xg * 2 + 1)[None, :]
    oc = c0 + tl.arange(0, BC)
    m_c = (oc < C)[:, None, None]
    cu = oc[:, None, None] * stride_uc
    vE = tl.load(u_ptr + cu + src * stride_uz + oyxE[None, :, :], mask=m_c, other=0.0)
    vO = tl.load(u_ptr + cu + src * stride_uz + oyxO[None, :, :], mask=m_c, other=0.0)
    qE = tl.minimum(tl.maximum(tl.floor(vE / scale + 0.5), -_QMAX), _QMAX) + _QOFF
    qO = tl.minimum(tl.maximum(tl.floor(vO / scale + 0.5), -_QMAX), _QMAX) + _QOFF
    byte = (qE.to(tl.int32) | (qO.to(tl.int32) << 4)).to(tl.uint8)
    tl.store(out_ptr + oc[:, None, None] * stride_oc + p * stride_oz
             + oy[:, None] * (W // 2) + xg[None, :],
             byte, mask=m_c)


@triton.jit
def _amax_reduce(partials_ptr, out_ptr, N: tl.constexpr, BLOCK: tl.constexpr):
    m = tl.full((BLOCK,), -1e30, dtype=tl.float32)
    for i in range(0, N, BLOCK):
        idx = i + tl.arange(0, BLOCK)
        v = tl.load(partials_ptr + idx, mask=idx < N, other=-1e30)
        m = tl.maximum(m, v)
    amax = tl.max(m, axis=0)
    tl.store(out_ptr, tl.maximum(amax, 1e-30) / _QMAX)


def build(context):
    specs = context["targets"]
    solver_id = None
    for ident, spec in specs.items():
        if spec.get("kind") == "module" and str(spec.get("target")) == "solver":
            solver_id = ident
            break
    if solver_id is None:
        raise RuntimeError("solver module target not observed on this rank")
    solver = context["modules"][solver_id]
    stencil = solver.stencil
    halo_mod = solver.halo
    parent = context["references"][solver_id]
    resources = context["resources"]
    state = context["state"]

    rank = int(context["rank"])
    world = int(context["world_size"])
    r = int(halo_mod.halo_width)
    dt = float(stencil.dt)
    steps = int(solver.steps)
    channels = int(stencil.channels)
    zl = int(state["z_local"])
    h = int(state["y_size"])
    w = int(state["x_size"])

    # Deterministic fast-path eligibility (identical on every rank; a mismatch
    # between ranks would deadlock the symmetric exchange, so any shape or
    # divisibility irregularity falls back to the parent on ALL ranks).
    usable = (
        world == 2
        and steps >= 1
        and zl > 2 * r
        and r % _BZ == 0
        and (zl - 2 * r) % _BZ == 0
        and channels % _BC_FUSED == 0
        and channels % _BC_QUANT == 0
        and h % _BY == 0
        and w % _BX == 0
    )

    st = {}
    if usable:
        device = torch.device(state["device"])
        zk = stencil.z_kernel
        w_list = [float(zk[0, 0, k, 0, 0]) for k in range(2 * r + 1)]
        interior_blocks = list(range(r, zl - r, _BZ))
        covered = set()
        for j0 in interior_blocks:
            covered.update(range(j0, j0 + _BZ))
        boundary_blocks = [j for j in range(0, zl, _BZ) if j not in covered]
        st["device"] = device
        st["S"] = torch.cuda.Stream(device=device)
        st["C"] = torch.cuda.Stream(device=device)
        st["bufs"] = [
            torch.empty(channels, zl, h, w, dtype=torch.float32, device=device),
            torch.empty(channels, zl, h, w, dtype=torch.float32, device=device),
        ]
        st["mixed"] = torch.empty(channels, zl, h, w, dtype=torch.float32, device=device)
        st["M"] = stencil.channel_mix.view(channels, channels)
        st["w"] = torch.tensor(w_list, dtype=torch.float32, device=device)
        st["table_in"] = torch.tensor(interior_blocks, dtype=torch.int32, device=device)
        st["table_bd"] = torch.tensor(boundary_blocks, dtype=torch.int32, device=device)
        half_w = w // 2
        st["send"] = torch.empty(4 + channels * 2 * r * h * half_w, dtype=torch.uint8, device=device)
        st["recv"] = torch.empty_like(st["send"])
        st["send_hdr"] = st["send"][:4].view(torch.float32)
        st["recv_hdr"] = st["recv"][:4].view(torch.float32)
        st["send_data"] = st["send"][4:].view(channels, 2 * r, h, half_w)
        st["recv_data"] = st["recv"][4:].view(channels, 2 * r, h, half_w)
        st["partials"] = torch.empty(
            len(boundary_blocks) * (channels // _BC_FUSED) * (h // _BY) * (w // _BX),
            dtype=torch.float32, device=device)
        st["closed"] = False

        def _cleanup():
            if st.get("closed"):
                return
            st["closed"] = True
            for key in ("S", "C"):
                stream = st.get(key)
                if stream is not None:
                    try:
                        stream.synchronize()
                    except Exception:
                        pass
            for key in ("bufs", "mixed", "w", "table_in", "table_bd",
                        "send", "recv", "send_hdr", "recv_hdr",
                        "send_data", "recv_data", "M", "partials"):
                st.pop(key, None)

        resources.register(_cleanup, label="halo-q4-fused-overlap session resources")

    def _usable(field):
        return (
            usable
            and isinstance(field, torch.Tensor)
            and field.is_cuda
            and field.dtype == torch.float32
            and field.dim() == 4
            and tuple(field.shape) == (channels, zl, h, w)
            and field.is_contiguous()
            and dist.is_available()
            and dist.is_initialized()
            and dist.get_world_size() == 2
        )

    def solver_forward(field):
        if not _usable(field):
            return parent(field)
        dev = field.device
        s_stream = st["S"]
        c_stream = st["C"]
        bufs = st["bufs"]
        mixed = st["mixed"]
        w_buf = st["w"]
        m_mat = st["M"]
        table_in = st["table_in"]
        table_bd = st["table_bd"]
        send_payload = st["send"]
        recv_payload = st["recv"]
        send_hdr = st["send_hdr"]
        recv_hdr = st["recv_hdr"]
        send_data = st["send_data"]
        recv_data = st["recv_data"]
        partials = st["partials"]
        peer = 1 - rank
        plane_uc = zl * h * w
        plane_z = h * w
        half_w = w // 2
        ghost_pz = h * half_w
        ghost_c = 2 * r * ghost_pz
        chunks_q = channels // _BC_QUANT
        grid_q = (2 * r * chunks_q, h // _BY, w // _BX)
        n_in = table_in.numel()
        n_bd = table_bd.numel()
        chunks_f = channels // _BC_FUSED
        ny = h // _BY
        nx = w // _BX
        grid_in = (n_in * chunks_f, ny, nx)
        grid_bd = (n_bd * chunks_f, ny, nx)
        n_part = n_bd * chunks_f * ny * nx
        reduce_grid = (1,)

        ev_cur = torch.cuda.Event()
        ev_cur.record(torch.cuda.current_stream(dev))
        c_stream.wait_event(ev_cur)
        s_stream.wait_event(ev_cur)

        cur = field
        final = torch.empty_like(field)
        for k in range(steps):
            out = final if k == steps - 1 else bufs[k & 1]

            c_stream.wait_event(ev_cur)
            with torch.cuda.stream(c_stream):
                if k == 0:
                    a1 = torch.aminmax(cur[:, zl - r:])
                    a2 = torch.aminmax(cur[:, :r])
                    amax = torch.maximum(torch.maximum(a1.max, -a1.min),
                                         torch.maximum(a2.max, -a2.min))
                    send_hdr.copy_(torch.clamp_min(amax, _AMAX_FLOOR) / _QMAX_F)
                else:
                    _amax_reduce[reduce_grid](
                        partials, send_hdr, n_part, BLOCK=128, num_warps=1)
                _quant_pack[grid_q](
                    cur, send_data, send_hdr,
                    plane_uc, plane_z, ghost_c, ghost_pz,
                    channels, chunks_q, zl, r, h, w,
                    BC=_BC_QUANT, BY=_BY, BX=_BX, num_warps=8)
                ops = [
                    dist.P2POp(dist.isend, send_payload, peer),
                    dist.P2POp(dist.irecv, recv_payload, peer),
                ]
                works = dist.batch_isend_irecv(ops)

            with torch.cuda.stream(s_stream):
                torch.mm(m_mat, cur.view(channels, -1), out=mixed.view(channels, -1))
                _fused_step[grid_in](
                    cur, recv_data, recv_hdr, mixed, out, table_in, w_buf, partials,
                    plane_uc, plane_z, ghost_c, ghost_pz, plane_uc, plane_z,
                    plane_uc, plane_z,
                    channels, zl, r, h, w, dt, n_in, ny, nx,
                    BZ=_BZ, BC=_BC_FUSED, BY=_BY, BX=_BX, GHOSTS=False, num_warps=8)

            for work in works:
                work.wait()

            with torch.cuda.stream(s_stream):
                _fused_step[grid_bd](
                    cur, recv_data, recv_hdr, mixed, out, table_bd, w_buf, partials,
                    plane_uc, plane_z, ghost_c, ghost_pz, plane_uc, plane_z,
                    plane_uc, plane_z,
                    channels, zl, r, h, w, dt, n_bd, ny, nx,
                    BZ=_BZ, BC=_BC_FUSED, BY=_BY, BX=_BX, GHOSTS=True, num_warps=8)
            ev_cur = torch.cuda.Event()
            ev_cur.record(s_stream)
            cur = out

        torch.cuda.current_stream(dev).wait_event(ev_cur)
        return cur

    return {solver_id: solver_forward}
