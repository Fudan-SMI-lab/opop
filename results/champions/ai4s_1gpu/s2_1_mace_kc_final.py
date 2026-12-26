"""S2.1 joint candidate: fused Triton rewrite of the MACE energy+force step.

Replaces the whole accepted parent bundle (joint-05cd9a2791 CUDA-graph replay
of the eager MaceForceRunner forward) at the same module site with a
hand-written evaluation of the identical mathematics, captured in one CUDA
graph.

Why: after the parent bundle removed host dispatch overhead, the remaining
~9.8 ms per step is pure GPU kernel time -- cuBLAS batched GEMMs launched as
512/27608-deep batches of tiny matrices (~3.9 ms for <0.5 GFLOP of real math)
plus ~370 eager elementwise/copy/fill kernels (~3.9 ms) materializing the
einsum temporaries of e3nn's generic lowering, at 13% DRAM / 24% SM
utilization (7-dim slack matrix: every resource in surplus; the bottleneck is
kernel-count / launch-shape pathology).

Mechanism (axes D_amortize_overhead + A_eliminate_compress):
  * one Triton kernel per edge block computes edge geometry (edge vectors,
    real spherical harmonics l<=2, bessel x polynomial-cutoff radial
    features); its exact analytic backward atomically accumulates dE/dpos.
  * one Triton kernel per tensor-product instruction (3 + 7) reads node
    features through the sender index (no [E,256] gather materialization),
    applies the Clebsch-Gordan couplings probed from the live module, and
    atomically scatters contributions into the receiver message (no
    [E,576/1344] intermediate); exact backward.
  * the symmetric contraction is evaluated as the correlation-3/2/1
    polynomial over symmetrized constant coefficient tensors (identical
    polynomial value, cheaper association), one Triton program per
    (atom, feature, output component), forward and backward, reading the
    (mul, ir)-strided linear output directly (no reshape copies).
  * plain cuBLAS GEMMs for channel linears / radial MLP / readouts with a
    fused silu*xconstant Triton kernel; /avg_num_neighbors is folded into
    the probed linear weights.

Every coefficient is extracted from the live model by probing at setup, so no
e3nn codegen detail is assumed. The engine is validated against the parent
callable on the live inputs and on perturbed positions before the fast path
is armed; any failure, capture problem or validation mismatch falls back to
the parent reference (exact numerics, parent speed). Setup (probes, Triton
JIT, capture, validation) happens once inside the first invocation, outside
the timed repeats, and is disclosed in proposal.json.
"""

from __future__ import annotations

import math
import os
import threading
import time
import traceback

import torch

_DBG_PATH = os.environ.get("MACE_CAND_DBG", "/tmp/opencode/mace_dbg.log")


def _dbg(msg):
    try:
        with open(_DBG_PATH, "a") as fh:
            fh.write(msg.rstrip() + "\n")
    except Exception:
        pass

try:
    import triton
    import triton.language as tl
    _TRITON = True
except Exception:  # pragma: no cover
    _TRITON = False

_CALL_ID = "374d1597e0cbee96accb0672"
_VALIDATE_REL_TOL = 1e-4
_WARMUP_PASSES = 2
_EDGE_BE = 64


# ==========================================================================
# Triton kernels
# ==========================================================================

if _TRITON:

    @triton.jit
    def _edge_fwd(pos_ptr, ei_ptr, shifts_ptr, y_ptr, ef_ptr, w_ptr,
                  r_max, pref, E, BE: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BE + tl.arange(0, BE)
        m = offs < E
        i0 = tl.load(ei_ptr + offs, mask=m, other=0)
        j0 = tl.load(ei_ptr + E + offs, mask=m, other=0)
        s0 = tl.load(shifts_ptr + offs * 3 + 0, mask=m, other=0.0)
        s1 = tl.load(shifts_ptr + offs * 3 + 1, mask=m, other=0.0)
        s2 = tl.load(shifts_ptr + offs * 3 + 2, mask=m, other=0.0)
        v0 = tl.load(pos_ptr + j0 * 3 + 0, mask=m, other=0.0) \
            - tl.load(pos_ptr + i0 * 3 + 0, mask=m, other=0.0) + s0
        v1 = tl.load(pos_ptr + j0 * 3 + 1, mask=m, other=0.0) \
            - tl.load(pos_ptr + i0 * 3 + 1, mask=m, other=0.0) + s1
        v2 = tl.load(pos_ptr + j0 * 3 + 2, mask=m, other=0.0) \
            - tl.load(pos_ptr + i0 * 3 + 2, mask=m, other=0.0) + s2
        r = tl.sqrt(v0 * v0 + v1 * v1 + v2 * v2)
        rs = tl.maximum(r, 1e-12)
        u0 = v0 / rs
        u1 = v1 / rs
        u2 = v2 / rs
        tl.store(y_ptr + offs * 9 + 0, 1.0, mask=m)
        tl.store(y_ptr + offs * 9 + 1, 1.7320508075688772 * u0, mask=m)
        tl.store(y_ptr + offs * 9 + 2, 1.7320508075688772 * u1, mask=m)
        tl.store(y_ptr + offs * 9 + 3, 1.7320508075688772 * u2, mask=m)
        tl.store(y_ptr + offs * 9 + 4, 3.872983346207417 * u0 * u2, mask=m)
        tl.store(y_ptr + offs * 9 + 5, 3.872983346207417 * u0 * u1, mask=m)
        tl.store(y_ptr + offs * 9 + 6,
                 2.23606797749979 * (u1 * u1 - 0.5 * (u0 * u0 + u2 * u2)), mask=m)
        tl.store(y_ptr + offs * 9 + 7, 3.872983346207417 * u1 * u2, mask=m)
        tl.store(y_ptr + offs * 9 + 8, 1.9364916731037085 * (u2 * u2 - u0 * u0), mask=m)
        rm = rs / r_max
        rm2 = rm * rm
        rm4 = rm2 * rm2
        rm5 = rm4 * rm
        env = 1.0 - 21.0 * rm5 + 35.0 * rm5 * rm - 15.0 * rm5 * rm2
        cut = env * (r < r_max).to(tl.float32)
        for k in tl.static_range(8):
            wk = tl.load(w_ptr + k)
            swk = tl.sin(wk * rs)
            bessel = pref * (swk / rs)
            tl.store(ef_ptr + offs * 8 + k, bessel * cut, mask=m)

    @triton.jit
    def _edge_bwd(pos_ptr, ei_ptr, shifts_ptr, gy_ptr, gef_ptr, gpos_ptr,
                  w_ptr, r_max, pref, E, BE: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BE + tl.arange(0, BE)
        m = offs < E
        i0 = tl.load(ei_ptr + offs, mask=m, other=0)
        j0 = tl.load(ei_ptr + E + offs, mask=m, other=0)
        s0 = tl.load(shifts_ptr + offs * 3 + 0, mask=m, other=0.0)
        s1 = tl.load(shifts_ptr + offs * 3 + 1, mask=m, other=0.0)
        s2 = tl.load(shifts_ptr + offs * 3 + 2, mask=m, other=0.0)
        v0 = tl.load(pos_ptr + j0 * 3 + 0, mask=m, other=0.0) \
            - tl.load(pos_ptr + i0 * 3 + 0, mask=m, other=0.0) + s0
        v1 = tl.load(pos_ptr + j0 * 3 + 1, mask=m, other=0.0) \
            - tl.load(pos_ptr + i0 * 3 + 1, mask=m, other=0.0) + s1
        v2 = tl.load(pos_ptr + j0 * 3 + 2, mask=m, other=0.0) \
            - tl.load(pos_ptr + i0 * 3 + 2, mask=m, other=0.0) + s2
        r = tl.sqrt(v0 * v0 + v1 * v1 + v2 * v2)
        rs = tl.maximum(r, 1e-12)
        u0 = v0 / rs
        u1 = v1 / rs
        u2 = v2 / rs
        gy1 = tl.load(gy_ptr + offs * 9 + 1, mask=m, other=0.0)
        gy2 = tl.load(gy_ptr + offs * 9 + 2, mask=m, other=0.0)
        gy3 = tl.load(gy_ptr + offs * 9 + 3, mask=m, other=0.0)
        gy4 = tl.load(gy_ptr + offs * 9 + 4, mask=m, other=0.0)
        gy5 = tl.load(gy_ptr + offs * 9 + 5, mask=m, other=0.0)
        gy6 = tl.load(gy_ptr + offs * 9 + 6, mask=m, other=0.0)
        gy7 = tl.load(gy_ptr + offs * 9 + 7, mask=m, other=0.0)
        gy8 = tl.load(gy_ptr + offs * 9 + 8, mask=m, other=0.0)
        gp0 = 1.7320508075688772 * gy1 + 3.872983346207417 * u2 * gy4 \
            + 3.872983346207417 * u1 * gy5 - 2.23606797749979 * u0 * gy6 \
            - 3.872983346207417 * u0 * gy8
        gp1 = 1.7320508075688772 * gy2 + 3.872983346207417 * u0 * gy5 \
            + 4.47213595499958 * u1 * gy6 + 3.872983346207417 * u2 * gy7
        gp2 = 1.7320508075688772 * gy3 + 3.872983346207417 * u0 * gy4 \
            - 2.23606797749979 * u2 * gy6 + 3.872983346207417 * u1 * gy7 \
            + 3.872983346207417 * u2 * gy8
        rm = rs / r_max
        rm2 = rm * rm
        rm4 = rm2 * rm2
        rm5 = rm4 * rm
        cut = (1.0 - 21.0 * rm5 + 35.0 * rm5 * rm - 15.0 * rm5 * rm2) * (r < r_max).to(tl.float32)
        cutp = (-105.0 * rm4 * (1.0 - rm) * (1.0 - rm) / r_max) * (r < r_max).to(tl.float32)
        gr = tl.zeros((BE,), dtype=tl.float32)
        for k in tl.static_range(8):
            wk = tl.load(w_ptr + k)
            swk = tl.sin(wk * rs)
            cw = tl.cos(wk * rs)
            bessel = pref * (swk / rs)
            besselp = pref * (wk * cw / rs - swk / (rs * rs))
            gef = tl.load(gef_ptr + offs * 8 + k, mask=m, other=0.0)
            gr += gef * (besselp * cut + bessel * cutp)
        dot = gp0 * u0 + gp1 * u1 + gp2 * u2
        g0 = (gp0 - dot * u0) / rs + gr * u0
        g1 = (gp1 - dot * u1) / rs + gr * u1
        g2 = (gp2 - dot * u2) / rs + gr * u2
        tl.atomic_add(gpos_ptr + i0 * 3 + 0, -g0, mask=m)
        tl.atomic_add(gpos_ptr + i0 * 3 + 1, -g1, mask=m)
        tl.atomic_add(gpos_ptr + i0 * 3 + 2, -g2, mask=m)
        tl.atomic_add(gpos_ptr + j0 * 3 + 0, g0, mask=m)
        tl.atomic_add(gpos_ptr + j0 * 3 + 1, g1, mask=m)
        tl.atomic_add(gpos_ptr + j0 * 3 + 2, g2, mask=m)

    @triton.jit
    def _silu_cst(h_ptr, o_ptr, cst, NUM, BLK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLK + tl.arange(0, BLK)
        m = offs < NUM
        h = tl.load(h_ptr + offs, mask=m, other=0.0)
        o = h / (1.0 + tl.exp(-h)) * cst
        tl.store(o_ptr + offs, o, mask=m)

    @triton.jit
    def _silu_bwd_cst(z_ptr, g_ptr, o_ptr, cst, NUM, BLK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLK + tl.arange(0, BLK)
        m = offs < NUM
        z = tl.load(z_ptr + offs, mask=m, other=0.0)
        g = tl.load(g_ptr + offs, mask=m, other=0.0)
        sg = 1.0 / (1.0 + tl.exp(-z))
        o = g * (sg * (1.0 + z * (1.0 - sg))) * cst
        tl.store(o_ptr + offs, o, mask=m)

    @triton.jit
    def _tp_fwd(x_ptr, y_ptr, w_ptr, cg_ptr, ei_ptr, msg_ptr,
                DIN, WNUM, DOUT, E,
                X_START: tl.constexpr, W_OFF: tl.constexpr,
                OUT_START: tl.constexpr, Y_BASE: tl.constexpr,
                DR1: tl.constexpr, DR2: tl.constexpr, DRO: tl.constexpr,
                DP1: tl.constexpr, DP2: tl.constexpr, DPO: tl.constexpr,
                MUL: tl.constexpr):
        e = tl.program_id(0)
        i0 = tl.load(ei_ptr + e)
        j0 = tl.load(ei_ptr + E + e)
        f = tl.arange(0, MUL)
        o8 = tl.arange(0, DPO)
        z8 = tl.arange(0, DP2)
        p4 = tl.arange(0, DP1)
        yv = tl.load(y_ptr + e * 9 + Y_BASE + z8, mask=z8 < DR2, other=0.0)
        cgt = tl.load(cg_ptr + (p4[:, None, None] * DR2 + z8[None, :, None]) * DRO
                      + o8[None, None, :],
                      mask=(p4[:, None, None] < DR1) & (z8[None, :, None] < DR2)
                      & (o8[None, None, :] < DRO),
                      other=0.0)
        a = tl.sum(cgt * yv[None, :, None], axis=1)
        xt = tl.load(x_ptr + i0 * DIN + X_START + f[:, None] * DR1 + p4[None, :],
                     mask=p4[None, :] < DR1, other=0.0)
        acc = tl.sum(xt[:, :, None] * a[None, :, :], axis=1)
        wv = tl.load(w_ptr + e * WNUM + W_OFF + f)
        acc = acc * wv[:, None]
        dst = msg_ptr + j0 * DOUT + OUT_START + f[:, None] * DRO + o8[None, :]
        tl.atomic_add(dst, acc, mask=o8[None, :] < DRO)

    @triton.jit
    def _tp_bwd(x_ptr, y_ptr, w_ptr, cg_ptr, ei_ptr, gmsg_ptr,
                gxs_ptr, gw_ptr, gy_ptr,
                DIN, WNUM, DOUT, E,
                X_START: tl.constexpr, W_OFF: tl.constexpr,
                OUT_START: tl.constexpr, Y_BASE: tl.constexpr,
                DR1: tl.constexpr, DR2: tl.constexpr, DRO: tl.constexpr,
                DP1: tl.constexpr, DP2: tl.constexpr, DPO: tl.constexpr,
                MUL: tl.constexpr):
        e = tl.program_id(0)
        i0 = tl.load(ei_ptr + e)
        j0 = tl.load(ei_ptr + E + e)
        f = tl.arange(0, MUL)
        o8 = tl.arange(0, DPO)
        z8 = tl.arange(0, DP2)
        p4 = tl.arange(0, DP1)
        yv = tl.load(y_ptr + e * 9 + Y_BASE + z8, mask=z8 < DR2, other=0.0)
        cgt = tl.load(cg_ptr + (p4[:, None, None] * DR2 + z8[None, :, None]) * DRO
                      + o8[None, None, :],
                      mask=(p4[:, None, None] < DR1) & (z8[None, :, None] < DR2)
                      & (o8[None, None, :] < DRO),
                      other=0.0)
        a = tl.sum(cgt * yv[None, :, None], axis=1)
        xt = tl.load(x_ptr + i0 * DIN + X_START + f[:, None] * DR1 + p4[None, :],
                     mask=p4[None, :] < DR1, other=0.0)
        wv = tl.load(w_ptr + e * WNUM + W_OFF + f)
        go = tl.load(gmsg_ptr + j0 * DOUT + OUT_START + f[:, None] * DRO + o8[None, :],
                     mask=o8[None, :] < DRO, other=0.0)
        t = xt[:, :, None] * a[None, :, :] * go[:, None, :]
        gw = tl.sum(tl.sum(t, axis=2), axis=1)
        tl.store(gw_ptr + e * WNUM + W_OFF + f, gw)
        gx = tl.sum(go[:, None, :] * a[None, :, :], axis=2) * wv[:, None]
        tl.atomic_add(gxs_ptr + i0 * DIN + X_START + f[:, None] * DR1 + p4[None, :],
                      gx, mask=p4[None, :] < DR1)
        upo = tl.sum(xt[:, :, None] * go[:, None, :] * wv[:, None, None], axis=0)
        gyv = tl.sum(tl.sum(cgt * upo[:, None, :], axis=0), axis=1)
        tl.atomic_add(gy_ptr + e * 9 + Y_BASE + z8, gyv, mask=z8 < DR2)

    @triton.jit
    def _sc_fwd(x_ptr, attrs_ptr, t3_ptr, q2_ptr, q1_ptr,
                mult_ptr, off_ptr, out_ptr,
                F, OUT_DIM, S_E, S_F, S_I, S_E2, S_F2, S_I2,
                S_E1, S_F1, S_I1, INST: tl.constexpr):
        pid = tl.program_id(0)
        n = pid // F
        f = pid % F
        a0 = tl.load(attrs_ptr + n * 3 + 0)
        a1 = tl.load(attrs_ptr + n * 3 + 1)
        a2 = tl.load(attrs_ptr + n * 3 + 2)
        e_sel = tl.where(a2 >= tl.maximum(a0, a1), 2,
                         tl.where(a1 >= a0, 1, 0))
        j16 = tl.arange(0, 16)
        xflat = tl.where(j16 == 0, f,
                         tl.where(j16 < 4, 64 + f * 3 + (j16 - 1),
                                  256 + f * 5 + (j16 - 4)))
        xb = tl.load(x_ptr + n * 576 + xflat, mask=j16 < 9, other=0.0)
        for inst in tl.static_range(INST):
            base = t3_ptr + e_sel * S_E + f * S_F + inst * S_I
            P2 = tl.zeros((16, 16), dtype=tl.float32)
            for i in tl.static_range(9):
                xi = tl.load(x_ptr + n * 576
                             + tl.where(i == 0, f,
                                        tl.where(i < 4, 64 + f * 3 + (i - 1),
                                                 256 + f * 5 + (i - 4))))
                ti = tl.load(base + i * 256 + j16[:, None] * 16 + j16[None, :],
                             mask=(j16[:, None] < 9) & (j16[None, :] < 9),
                             other=0.0)
                P2 += xi * ti
            P1 = tl.sum(P2 * xb[:, None], axis=0)
            base2 = q2_ptr + e_sel * S_E2 + f * S_F2 + inst * S_I2
            q2 = tl.load(base2 + j16[:, None] * 16 + j16[None, :],
                         mask=(j16[:, None] < 9) & (j16[None, :] < 9), other=0.0)
            R1 = tl.sum(q2 * xb[:, None], axis=0)
            q1v = tl.load(q1_ptr + e_sel * S_E1 + f * S_F1 + inst * S_I1 + j16,
                          mask=j16 < 9, other=0.0)
            tot = P1 + R1 + q1v
            val = tl.sum(tot * xb)
            mult = tl.load(mult_ptr + inst)
            off = tl.load(off_ptr + inst)
            col = f * mult + off
            tl.store(out_ptr + n * OUT_DIM + col, val)

    @triton.jit
    def _sc_bwd(x_ptr, attrs_ptr, t3_ptr, q2_ptr, q1_ptr,
                mult_ptr, off_ptr, g_ptr, gx_ptr,
                F, OUT_DIM, S_E, S_F, S_I, S_E2, S_F2, S_I2,
                S_E1, S_F1, S_I1, INST: tl.constexpr):
        pid = tl.program_id(0)
        n = pid // F
        f = pid % F
        a0 = tl.load(attrs_ptr + n * 3 + 0)
        a1 = tl.load(attrs_ptr + n * 3 + 1)
        a2 = tl.load(attrs_ptr + n * 3 + 2)
        e_sel = tl.where(a2 >= tl.maximum(a0, a1), 2,
                         tl.where(a1 >= a0, 1, 0))
        j16 = tl.arange(0, 16)
        xflat = tl.where(j16 == 0, f,
                         tl.where(j16 < 4, 64 + f * 3 + (j16 - 1),
                                  256 + f * 5 + (j16 - 4)))
        xb = tl.load(x_ptr + n * 576 + xflat, mask=j16 < 9, other=0.0)
        xx = xb[:, None] * xb[None, :]
        gxc = tl.zeros((16,), dtype=tl.float32)
        for inst in tl.static_range(INST):
            base = t3_ptr + e_sel * S_E + f * S_F + inst * S_I
            P2 = tl.zeros((16, 16), dtype=tl.float32)
            v1a = tl.zeros((16,), dtype=tl.float32)
            for i in tl.static_range(9):
                xi = tl.load(x_ptr + n * 576
                             + tl.where(i == 0, f,
                                        tl.where(i < 4, 64 + f * 3 + (i - 1),
                                                 256 + f * 5 + (i - 4))))
                ti = tl.load(base + i * 256 + j16[:, None] * 16 + j16[None, :],
                             mask=(j16[:, None] < 9) & (j16[None, :] < 9),
                             other=0.0)
                P2 += xi * ti
                v1a += tl.where(j16 == i, tl.sum(xx * ti), 0.0)
            P1 = tl.sum(P2 * xb[:, None], axis=0)
            v2 = tl.sum(P2 * xb[None, :], axis=1)
            base2 = q2_ptr + e_sel * S_E2 + f * S_F2 + inst * S_I2
            q2 = tl.load(base2 + j16[:, None] * 16 + j16[None, :],
                         mask=(j16[:, None] < 9) & (j16[None, :] < 9), other=0.0)
            R1 = tl.sum(q2 * xb[:, None], axis=0)
            tu = tl.sum(q2 * xb[None, :], axis=1)
            q1v = tl.load(q1_ptr + e_sel * S_E1 + f * S_F1 + inst * S_I1 + j16,
                          mask=j16 < 9, other=0.0)
            mult = tl.load(mult_ptr + inst)
            off = tl.load(off_ptr + inst)
            col = f * mult + off
            gv = tl.load(g_ptr + n * OUT_DIM + col)
            gxc += gv * (P1 + v1a + v2 + R1 + tu + q1v)
        tl.store(gx_ptr + n * 576 + xflat, gxc, mask=j16 < 9)


# ==========================================================================
# probe helpers (setup-time extraction from the live model)
# ==========================================================================


def probe_linear_dense(lin, din, device, dtype):
    eye = torch.eye(din, device=device, dtype=dtype)
    with torch.no_grad():
        w = lin(eye)
    return w.detach().clone()


def probe_element_linear(mod, din, dout, num_elem, device, dtype):
    eye = torch.eye(din, device=device, dtype=dtype)
    ws = []
    for e in range(num_elem):
        y = torch.zeros(din, num_elem, device=device, dtype=dtype)
        y[:, e] = 1.0
        with torch.no_grad():
            out = mod(eye, y)
        ws.append(out.detach().clone())
    return torch.stack(ws, dim=0)


def probe_conv_tp_cg(tp, device, dtype):
    x_dim = tp.irreps_in1.dim
    y_dim = tp.irreps_in2.dim
    rows = []
    acc = 0
    for mul, ir in tp.irreps_in1:
        for c in range(ir.dim):
            rows.append(acc + c)
        acc += mul * ir.dim
    eye = torch.zeros(len(rows), x_dim, device=device, dtype=dtype)
    for r_i, flat in enumerate(rows):
        eye[r_i, flat] = 1.0
    ones_w = torch.ones(1, tp.weight_numel, device=device, dtype=dtype)
    outs = []
    for m2 in range(y_dim):
        y = torch.zeros(len(rows), y_dim, device=device, dtype=dtype)
        y[:, m2] = 1.0
        ww = ones_w.expand(len(rows), -1).contiguous()
        with torch.no_grad():
            o = tp(eye, y, ww)
        outs.append(o.detach().clone())
    D = torch.stack(outs, dim=1)
    starts, row_base = [], []
    ncomp = acc = 0
    for mul, ir in tp.irreps_in1:
        starts.append(acc)
        row_base.append(ncomp)
        ncomp += ir.dim
        acc += mul * ir.dim
    cgs = []
    out_start = w_off = 0
    for ins in tp.instructions:
        wnum = 1
        for d in ins.path_shape:
            wnum *= d
        mul1 = tp.irreps_in1[ins.i_in1].mul
        d1 = tp.irreps_in1[ins.i_in1].ir.dim
        d_out = tp.irreps_out[ins.i_out].ir.dim
        if wnum != mul1:
            raise RuntimeError("unexpected tensor-product weight layout")
        r0 = row_base[ins.i_in1]
        cg_full = D[r0:r0 + d1, :, out_start:out_start + d_out]
        nz = cg_full.abs().sum(dim=(0, 2)) > 0
        yrows = nz.nonzero().flatten()
        cg = cg_full[:, yrows].contiguous()
        cgs.append({"cg": cg, "d1": d1, "d2": int(yrows.numel()),
                    "d_out": d_out, "mul": mul1,
                    "y_base": int(yrows[0].item()),
                    "x_start": starts[ins.i_in1],
                    "weight_offset": w_off, "out_start": out_start})
        w_off += wnum
        out_start += mul1 * d_out
    return cgs


def _symmetrize_tail3(t):
    n = t.dim() - 3
    out = torch.zeros_like(t)
    for perm in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
        out = out + t.permute(*range(n), n + perm[0], n + perm[1], n + perm[2])
    return (out / 6.0).contiguous()


def _symmetrize_tail2(t):
    return (0.5 * (t + t.transpose(-2, -1))).contiguous()


def extract_contract_constants(contraction, device, dtype):
    U3 = contraction.U_tensors(3)
    U2 = contraction.U_tensors(2)
    U1 = contraction.U_tensors(1)
    wm = contraction.weights_max
    w2 = contraction.weights[0]
    w1 = contraction.weights[1]
    if U3.dim() == 5:      # [mo, i, j, k, p]
        T3 = torch.einsum("epf,oijkp->efoijk", wm, U3)
        Q2 = torch.einsum("epf,oijp->efoij", w2, U2)
        Q1 = torch.einsum("epf,oip->efoi", w1, U1)
    else:                  # [i, j, k, p]
        T3 = torch.einsum("epf,ijkp->efijk", wm, U3)
        Q2 = torch.einsum("epf,ijp->efij", w2, U2)
        Q1 = torch.einsum("epf,ip->efi", w1, U1)
    T3 = _symmetrize_tail3(T3)
    Q2 = _symmetrize_tail2(Q2)
    if T3.dim() == 6:      # [e, f, mo, i, j, k]
        mo = T3.shape[2]
    else:                  # [e, f, i, j, k]
        mo = 1
        T3 = T3.unsqueeze(2)
        Q2 = Q2.unsqueeze(2)
        Q1 = Q1.unsqueeze(2)
    Fd = T3.shape[1]
    T3v = T3.reshape(3, Fd, mo, 9, 9, 9)
    T3p = torch.zeros(3, Fd, mo, 16, 16, 16, device=T3.device, dtype=T3.dtype)
    T3p[:, :, :, :9, :9, :9] = T3v
    T3p = T3p.reshape(3, Fd, mo, 4096).contiguous()
    Q2v = Q2.reshape(3, Fd, mo, 9, 9)
    Q2p = torch.zeros(3, Fd, mo, 16, 16, device=Q2.device, dtype=Q2.dtype)
    Q2p[:, :, :, :9, :9] = Q2v
    Q2p = Q2p.reshape(3, Fd, mo, 256).contiguous()
    Q1v = Q1.reshape(3, Fd, mo, 9)
    Q1p = torch.zeros(3, Fd, mo, 16, device=Q1.device, dtype=Q1.dtype)
    Q1p[:, :, :, :9] = Q1v
    Q1p = Q1p.reshape(3, Fd, mo * 16).contiguous()
    return {"T3": T3p, "Q2": Q2p, "Q1": Q1p, "mo": mo, "F": Fd}


# ==========================================================================
# engine
# ==========================================================================


def _next_pow2(v):
    p = 1
    while p < v:
        p *= 2
    return p


class _Engine:
    """Fused evaluation of the MaceForceRunner forward: returns (E, F)."""

    def __init__(self, model, device):
        if not _TRITON:
            raise RuntimeError("triton unavailable")
        self.model = model
        self.device = torch.device(device)
        self.dtype = torch.float32
        self._build()

    def _build(self):
        dev, dt = self.device, self.dtype
        m = self.model
        avg = float(m.interactions[0].avg_num_neighbors)
        bfn = m.radial_embedding.bessel_fn
        self.bessel_w = bfn.bessel_weights.detach().to(device=dev, dtype=dt).contiguous()
        self.bessel_pref = float(bfn.prefactor)
        self.r_max = float(m.radial_embedding.cutoff_fn.r_max)
        self.W_emb = probe_linear_dense(m.node_embedding.linear, 3, dev, dt)

        self.blocks = []
        for inter in m.interactions:
            blk = {}
            lu = inter.linear_up
            blk["lin_up"] = probe_linear_dense(lu, lu.irreps_in.dim, dev, dt)
            fc = inter.conv_tp_weights
            layers = [getattr(fc, f"layer{i}") for i in range(4)]
            cst = None
            ws = []
            for lay in layers:
                h_in = lay.weight.shape[0]
                ws.append((lay.weight.detach().to(device=dev, dtype=dt)
                           / math.sqrt(h_in)).contiguous())
                if lay.act is not None and cst is None:
                    cst = float(lay.act.cst)
            blk["fcn_w"] = ws
            blk["gate_cst"] = cst if cst is not None else 1.0
            blk["tp"] = probe_conv_tp_cg(inter.conv_tp, dev, dt)
            li = inter.linear
            win = li.irreps_in.dim
            blk["lin"] = (probe_linear_dense(li, win, dev, dt) / avg).contiguous()
            st = inter.skip_tp
            blk["skip"] = probe_element_linear(st, st.irreps_in1.dim,
                                               st.irreps_out.dim, 3, dev, dt)
            blk["x_dim"] = int(inter.conv_tp.irreps_in1.dim)
            blk["wnum_total"] = int(inter.conv_tp.weight_numel)
            blk["msg_dim"] = int(win)
            self.blocks.append(blk)

        self.prods = []
        for prod in m.products:
            sc = prod.symmetric_contractions
            parts = [extract_contract_constants(c, dev, dt) for c in sc.contractions]
            insts_t3 = torch.cat([p["T3"].reshape(3, 64, -1, 4096)
                                  for p in parts], dim=2).contiguous()
            insts_q2 = torch.cat([p["Q2"].reshape(3, 64, -1, 256)
                                  for p in parts], dim=2).contiguous()
            insts_q1 = torch.cat([p["Q1"].reshape(3, 64, -1, 16)
                                  for p in parts], dim=2).contiguous()
            pl = prod.linear
            out_dim = int(pl.irreps_out.dim)
            # SC output is the concatenation of per-contraction blocks, each
            # f-major with the output component fastest:
            #   col = base_c + f * mo_c + m
            mults, offs = [], []
            base = 0
            for p in parts:
                mo_c = p["mo"]
                for m_ in range(mo_c):
                    mults.append(mo_c)
                    offs.append(base + m_)
                base += mo_c * 64
            self.prods.append({
                "T3": insts_t3, "Q2": insts_q2, "Q1": insts_q1,
                "mult": torch.tensor(mults, device=dev, dtype=torch.int32),
                "off": torch.tensor(offs, device=dev, dtype=torch.int32),
                "lin": probe_linear_dense(pl, pl.irreps_in.dim, dev, dt),
                "out_dim": out_dim,
                "n_inst": len(mults),
            })

        r0 = m.readouts[0].linear
        self.W_r0 = probe_linear_dense(r0, r0.irreps_in.dim, dev, dt)
        r1 = m.readouts[1]
        self.W_r1a = (r1.linear_1.weight.detach().reshape(64, 16).to(device=dev, dtype=dt)
                      / math.sqrt(64.0)).contiguous()
        self.r1_cst = float(r1.non_linearity.acts[0].cst)
        self.W_r1b = (r1.linear_2.weight.detach().reshape(16, 1).to(device=dev, dtype=dt)
                      / math.sqrt(16.0)).contiguous()
        self.avg_num_neighbors = avg

    # ---------------------------------------------------------- small ops

    def _fcn(self, ef, blk, acts):
        ws = blk["fcn_w"]
        cst = blk["gate_cst"]
        h = ef
        for i, w in enumerate(ws[:-1]):
            h = h @ w
            a = torch.empty_like(h)
            n = h.numel()
            _silu_cst[(triton.cdiv(n, 4096),)](h, a, cst, n, BLK=4096, num_warps=4)
            acts.append((h, a))
            h = a
        return h @ ws[-1]

    def _fcn_backward(self, acts, g_wt, blk):
        ws = blk["fcn_w"]
        cst = blk["gate_cst"]
        g = g_wt
        g_ef = None
        for i in range(len(ws) - 1, 0, -1):
            g_a = g @ ws[i].t()
            h_pre, _a = acts[i - 1]
            n = h_pre.numel()
            g_h = torch.empty_like(h_pre)
            _silu_bwd_cst[(triton.cdiv(n, 4096),)](h_pre, g_a, g_h, cst, n,
                                                   BLK=4096, num_warps=4)
            g = g_h
            if i == 1:
                g_ef = g @ ws[0].t()
        return g_ef

    def _skip(self, x, attrs, W):
        ye = torch.bmm(W.transpose(1, 2), x.t().expand(W.shape[0], -1, -1))
        return torch.einsum("ne,eno->no", attrs, ye.transpose(1, 2))

    def _skip_backward(self, attrs, g_out, W):
        gw = attrs.t().unsqueeze(2) * g_out.unsqueeze(0)
        return torch.bmm(gw, W.transpose(1, 2)).sum(0)

    # ------------------------------------------------------------ the step

    def make_workspace(self, N, E, device):
        return {
            "Y": torch.empty(E, 9, device=device, dtype=torch.float32),
            "ef": torch.empty(E, 8, device=device, dtype=torch.float32),
            "gpos": torch.zeros(N, 3, device=device, dtype=torch.float32),
            "msg0": torch.zeros(N, 576, device=device, dtype=torch.float32),
            "msg1": torch.zeros(N, 1344, device=device, dtype=torch.float32),
            "p0": torch.empty(N, 256, device=device, dtype=torch.float32),
            "o1": torch.empty(N, 64, device=device, dtype=torch.float32),
            "gx0": torch.zeros(N, 64, device=device, dtype=torch.float32),
            "gx1": torch.zeros(N, 256, device=device, dtype=torch.float32),
            "gy": torch.zeros(E, 9, device=device, dtype=torch.float32),
            "gwt0": torch.empty(E, 192, device=device, dtype=torch.float32),
            "gwt1": torch.empty(E, 448, device=device, dtype=torch.float32),
            "h1p": torch.empty(N, 16, device=device, dtype=torch.float32),
        }

    def forward_forces(self, pos, node_attrs, edge_index, shifts, ws):
        N = pos.shape[0]
        E = edge_index.shape[1]
        dev = pos.device
        Y = ws["Y"]
        ef = ws["ef"]
        gpos = ws["gpos"]
        gpos.zero_()
        ws["gy"].zero_()
        ws["gx0"].zero_()
        ws["gx1"].zero_()
        grid_e = (triton.cdiv(E, _EDGE_BE),)
        _edge_fwd[grid_e](pos, edge_index, shifts, Y, ef, self.bessel_w,
                          self.r_max, self.bessel_pref, E, BE=_EDGE_BE, num_warps=4)
        b0 = self.blocks[0]
        x0 = node_attrs @ self.W_emb @ b0["lin_up"] if False else \
            (node_attrs @ self.W_emb) @ b0["lin_up"]
        acts0 = []
        wt0 = self._fcn(ef, b0, acts0)
        msg0 = ws["msg0"]
        msg0.zero_()
        for c in b0["tp"]:
            _tp_fwd[(E,)](x0, Y, wt0, c["cg"], edge_index, msg0,
                          b0["x_dim"], b0["wnum_total"], b0["msg_dim"], E,
                          X_START=c["x_start"], W_OFF=c["weight_offset"],
                          OUT_START=c["out_start"], Y_BASE=c["y_base"],
                          DR1=c["d1"], DR2=c["d2"], DRO=c["d_out"],
                          DP1=max(_next_pow2(c["d1"]), 2),
                          DP2=max(_next_pow2(c["d2"]), 2),
                          DPO=max(_next_pow2(c["d_out"]), 2),
                          MUL=64, num_warps=4)
        lin0 = msg0 @ b0["lin"]
        sk0 = self._skip(lin0, node_attrs, b0["skip"])
        pr0 = self.prods[0]
        p0 = ws["p0"]
        _sc_fwd[(N * 64,)](sk0, node_attrs, pr0["T3"], pr0["Q2"], pr0["Q1"],
                           pr0["mult"], pr0["off"], p0,
                           64, pr0["out_dim"],
                           pr0["T3"].stride(0), pr0["T3"].stride(1), pr0["T3"].stride(2),
                           pr0["Q2"].stride(0), pr0["Q2"].stride(1), pr0["Q2"].stride(2),
                           pr0["Q1"].stride(0), pr0["Q1"].stride(1), pr0["Q1"].stride(2),
                           INST=pr0["n_inst"], num_warps=4)
        q0 = p0 @ pr0["lin"]
        b1 = self.blocks[1]
        sc1 = self._skip(q0, node_attrs, b1["skip"])
        x1 = q0 @ b1["lin_up"]
        acts1 = []
        wt1 = self._fcn(ef, b1, acts1)
        msg1 = ws["msg1"]
        msg1.zero_()
        for c in b1["tp"]:
            _tp_fwd[(E,)](x1, Y, wt1, c["cg"], edge_index, msg1,
                          b1["x_dim"], b1["wnum_total"], b1["msg_dim"], E,
                          X_START=c["x_start"], W_OFF=c["weight_offset"],
                          OUT_START=c["out_start"], Y_BASE=c["y_base"],
                          DR1=c["d1"], DR2=c["d2"], DRO=c["d_out"],
                          DP1=max(_next_pow2(c["d1"]), 2),
                          DP2=max(_next_pow2(c["d2"]), 2),
                          DPO=max(_next_pow2(c["d_out"]), 2),
                          MUL=64, num_warps=4)
        lin1 = msg1 @ b1["lin"]
        pr1 = self.prods[1]
        o1 = ws["o1"]
        _sc_fwd[(N * 64,)](lin1, node_attrs, pr1["T3"], pr1["Q2"], pr1["Q1"],
                           pr1["mult"], pr1["off"], o1,
                           64, pr1["out_dim"],
                           pr1["T3"].stride(0), pr1["T3"].stride(1), pr1["T3"].stride(2),
                           pr1["Q2"].stride(0), pr1["Q2"].stride(1), pr1["Q2"].stride(2),
                           pr1["Q1"].stride(0), pr1["Q1"].stride(1), pr1["Q1"].stride(2),
                           INST=pr1["n_inst"], num_warps=4)
        p1 = o1 @ pr1["lin"] + sc1
        h1p = p1 @ self.W_r1a
        h1 = torch.empty_like(h1p)
        n16 = h1p.numel()
        _silu_cst[(triton.cdiv(n16, 1024),)](h1p, h1, self.r1_cst, n16, BLK=1024,
                                             num_warps=2)
        e_r0 = q0 @ self.W_r0
        e_r1 = h1 @ self.W_r1b
        energy = (e_r0.sum() + e_r1.sum()).view(1)
        # ------------------------------- backward
        g_h1p = self.W_r1b.reshape(1, 16).expand(N, 16).contiguous()
        g_q1 = torch.empty(N, 16, device=dev, dtype=torch.float32)
        _silu_bwd_cst[(triton.cdiv(n16, 1024),)](h1p, g_h1p, g_q1, self.r1_cst, n16,
                                                 BLK=1024, num_warps=2)
        g_p1 = g_q1 @ self.W_r1a.t()
        g_o1 = g_p1 @ self.prods[1]["lin"].t()
        g_lin1 = torch.empty(N, 576, device=dev, dtype=torch.float32)
        _sc_bwd[(N * 64,)](lin1, node_attrs, pr1["T3"], pr1["Q2"], pr1["Q1"],
                           pr1["mult"], pr1["off"], g_o1, g_lin1,
                           64, pr1["out_dim"],
                           pr1["T3"].stride(0), pr1["T3"].stride(1), pr1["T3"].stride(2),
                           pr1["Q2"].stride(0), pr1["Q2"].stride(1), pr1["Q2"].stride(2),
                           pr1["Q1"].stride(0), pr1["Q1"].stride(1), pr1["Q1"].stride(2),
                           INST=pr1["n_inst"], num_warps=4)
        g_msg1 = g_lin1 @ b1["lin"].t()
        g_x1 = ws["gx1"]
        g_wt1 = ws["gwt1"]
        g_Yacc = ws["gy"]
        for c in b1["tp"]:
            _tp_bwd[(E,)](x1, Y, wt1, c["cg"], edge_index, g_msg1,
                          g_x1, g_wt1, g_Yacc,
                          b1["x_dim"], b1["wnum_total"], b1["msg_dim"], E,
                          X_START=c["x_start"], W_OFF=c["weight_offset"],
                          OUT_START=c["out_start"], Y_BASE=c["y_base"],
                          DR1=c["d1"], DR2=c["d2"], DRO=c["d_out"],
                          DP1=max(_next_pow2(c["d1"]), 2),
                          DP2=max(_next_pow2(c["d2"]), 2),
                          DPO=max(_next_pow2(c["d_out"]), 2),
                          MUL=64, num_warps=4)
        g_ef1 = self._fcn_backward(acts1, g_wt1, b1)
        g_q0_a = g_x1 @ b1["lin_up"].t()
        g_q0_skip = self._skip_backward(node_attrs, g_p1, b1["skip"])
        g_q0 = g_q0_a + g_q0_skip + self.W_r0.reshape(1, -1)
        g_p0pre = g_q0 @ self.prods[0]["lin"].t()
        g_sk0 = torch.empty(N, 576, device=dev, dtype=torch.float32)
        _sc_bwd[(N * 64,)](sk0, node_attrs, pr0["T3"], pr0["Q2"], pr0["Q1"],
                           pr0["mult"], pr0["off"], g_p0pre, g_sk0,
                           64, pr0["out_dim"],
                           pr0["T3"].stride(0), pr0["T3"].stride(1), pr0["T3"].stride(2),
                           pr0["Q2"].stride(0), pr0["Q2"].stride(1), pr0["Q2"].stride(2),
                           pr0["Q1"].stride(0), pr0["Q1"].stride(1), pr0["Q1"].stride(2),
                           INST=pr0["n_inst"], num_warps=4)
        g_lin0 = self._skip_backward(node_attrs, g_sk0, b0["skip"])
        g_msg0 = g_lin0 @ b0["lin"].t()
        g_x0 = ws["gx0"]
        g_wt0 = ws["gwt0"]
        for c in b0["tp"]:
            _tp_bwd[(E,)](x0, Y, wt0, c["cg"], edge_index, g_msg0,
                          g_x0, g_wt0, g_Yacc,
                          b0["x_dim"], b0["wnum_total"], b0["msg_dim"], E,
                          X_START=c["x_start"], W_OFF=c["weight_offset"],
                          OUT_START=c["out_start"], Y_BASE=c["y_base"],
                          DR1=c["d1"], DR2=c["d2"], DRO=c["d_out"],
                          DP1=max(_next_pow2(c["d1"]), 2),
                          DP2=max(_next_pow2(c["d2"]), 2),
                          DPO=max(_next_pow2(c["d_out"]), 2),
                          MUL=64, num_warps=4)
        g_ef0 = self._fcn_backward(acts0, g_wt0, b0)
        gef = g_ef0 + g_ef1
        _edge_bwd[grid_e](pos, edge_index, shifts, g_Yacc, gef, gpos,
                          self.bessel_w, self.r_max, self.bessel_pref, E,
                          BE=_EDGE_BE, num_warps=4)
        forces = -gpos
        return energy, forces


def _self_test(engine, model, device):
    """GPU-side unit checks of each Triton kernel against the live modules."""
    dev, dt = device, torch.float32
    g = torch.Generator(device="cpu").manual_seed(7)
    N, E = 40, 180
    pos = (torch.rand((N, 3), generator=g) * 12.5).to(dev)
    pos[0] = 0.0
    pos[1] = torch.tensor([1.0, 2.0, 2.0], device=dev)
    ei_full = ((torch.cdist(pos, pos) > 0.5) & (torch.cdist(pos, pos) < 4.2)).nonzero().t().contiguous()
    E = ei_full.shape[1]
    elem = torch.randint(0, 3, (N,), generator=g)
    na = torch.nn.functional.one_hot(elem, 3).float().to(dev)
    shifts = torch.zeros((E, 3), device=dev, dtype=dt)
    # ---- edge kernel
    Y = torch.empty(E, 9, device=dev, dtype=dt)
    ef = torch.empty(E, 8, device=dev, dtype=dt)
    grid_e = (triton.cdiv(E, _EDGE_BE),)
    _edge_fwd[grid_e](pos, ei_full, shifts, Y, ef, engine.bessel_w,
                      engine.r_max, engine.bessel_pref, E, BE=_EDGE_BE, num_warps=4)
    vectors = pos[ei_full[1]] - pos[ei_full[0]] + shifts
    lengths = torch.linalg.vector_norm(vectors, dim=-1, keepdim=True)
    Yref = model.spherical_harmonics(vectors)
    efref, _ = model.radial_embedding(lengths, na, ei_full, model.atomic_numbers)
    _dbg(f"selftest edge: Y rel={_rel_l2(Y, Yref):.3e} ef rel={_rel_l2(ef, efref):.3e}")
    # ---- tp kernels (per block): compare scattered message vs module
    sender, receiver = ei_full[0], ei_full[1]
    for b, blk in enumerate(engine.blocks):
        inter = model.interactions[b]
        xin = torch.randn((N, blk["x_dim"]), generator=g).to(dev) * 0.3
        wt = torch.randn((E, blk["wnum_total"]), generator=g).to(dev) * 0.3
        msg = torch.zeros((N, blk["msg_dim"]), device=dev, dtype=dt)
        for c in blk["tp"]:
            _tp_fwd[(E,)](xin, Y, wt, c["cg"], ei_full, msg,
                          blk["x_dim"], blk["wnum_total"], blk["msg_dim"], E,
                          X_START=c["x_start"], W_OFF=c["weight_offset"],
                          OUT_START=c["out_start"], Y_BASE=c["y_base"],
                          DR1=c["d1"], DR2=c["d2"], DRO=c["d_out"],
                          DP1=max(_next_pow2(c["d1"]), 2),
                          DP2=max(_next_pow2(c["d2"]), 2),
                          DPO=max(_next_pow2(c["d_out"]), 2),
                          MUL=64, num_warps=4)
        mji_ref = inter.conv_tp(xin[sender], Yref, wt)
        msg_ref = torch.zeros((N, mji_ref.shape[1]), device=dev, dtype=dt)
        msg_ref = msg_ref.index_add(0, receiver, mji_ref)
        _dbg(f"selftest tp{b}: msg rel={_rel_l2(msg, msg_ref):.3e}")
    # ---- SC kernel (per product): compare vs module on synthetic lin
    for pi, prod in enumerate(engine.prods):
        lin = torch.randn((N, 576), generator=g).to(dev) * 0.3
        pr = engine.prods[pi]
        out = torch.empty((N, pr["out_dim"]), device=dev, dtype=dt)
        _sc_fwd[(N * 64,)](lin, na, pr["T3"], pr["Q2"], pr["Q1"],
                           pr["mult"], pr["off"], out,
                           64, pr["out_dim"],
                           pr["T3"].stride(0), pr["T3"].stride(1), pr["T3"].stride(2),
                           pr["Q2"].stride(0), pr["Q2"].stride(1), pr["Q2"].stride(2),
                           pr["Q1"].stride(0), pr["Q1"].stride(1), pr["Q1"].stride(2),
                           INST=pr["n_inst"], num_warps=4)
        nf = model_inter_reshape(model, pi, lin)
        scmod = model.products[pi].symmetric_contractions
        ref = scmod(nf, na)
        _dbg(f"selftest sc{pi}: rel={_rel_l2(out, ref):.3e}")
        # ---- SC backward self-test vs autograd of the polynomial mirror
        lin_g = lin.detach().clone().requires_grad_(True)
        out_g = torch.empty((N, pr["out_dim"]), device=dev, dtype=dt)
        _sc_fwd[(N * 64,)](lin_g.detach(), na, pr["T3"], pr["Q2"], pr["Q1"],
                           pr["mult"], pr["off"], out_g,
                           64, pr["out_dim"],
                           pr["T3"].stride(0), pr["T3"].stride(1), pr["T3"].stride(2),
                           pr["Q2"].stride(0), pr["Q2"].stride(1), pr["Q2"].stride(2),
                           pr["Q1"].stride(0), pr["Q1"].stride(1), pr["Q1"].stride(2),
                           INST=pr["n_inst"], num_warps=4)
        gv = torch.randn((N, pr["out_dim"]), generator=g).to(dev)
        gxk = torch.empty((N, 576), device=dev, dtype=dt)
        _sc_bwd[(N * 64,)](lin.detach(), na, pr["T3"], pr["Q2"], pr["Q1"],
                           pr["mult"], pr["off"], gv, gxk,
                           64, pr["out_dim"],
                           pr["T3"].stride(0), pr["T3"].stride(1), pr["T3"].stride(2),
                           pr["Q2"].stride(0), pr["Q2"].stride(1), pr["Q2"].stride(2),
                           pr["Q1"].stride(0), pr["Q1"].stride(1), pr["Q1"].stride(2),
                           INST=pr["n_inst"], num_warps=4)
        # torch reference: polynomial gradient via autograd on the same constants
        e_sel = na.argmax(dim=-1)
        c0 = lin_g[:, 0:64].unsqueeze(-1)
        c1 = lin_g[:, 64:256].reshape(N, 64, 3)
        c2 = lin_g[:, 256:576].reshape(N, 64, 5)
        xg = torch.cat([c0, c1, c2], dim=-1)
        # rebuild per-contraction constants from the padded inst arrays
        offs = [int(v) for v in pr["off"].tolist()]
        mults = [int(v) for v in pr["mult"].tolist()]
        groups = []
        cur = []
        for idx, (mm, oo) in enumerate(zip(mults, offs)):
            if cur and oo == cur[0][1] + len(cur):
                cur.append((mm, oo, idx))
            elif not cur:
                cur = [(mm, oo, idx)]
            else:
                groups.append(cur)
                cur = [(mm, oo, idx)]
        if cur:
            groups.append(cur)
        full = torch.zeros(N, pr["out_dim"], device=dev, dtype=dt)
        inst_base = 0
        for grp in groups:
            mo = grp[0][0]
            base_col = grp[0][1]
            t3 = pr["T3"][:, :, inst_base:inst_base + mo]
            q2 = pr["Q2"][:, :, inst_base:inst_base + mo]
            q1 = pr["Q1"][:, :, inst_base:inst_base + mo]
            inst_base += mo
            t3v = t3[e_sel].reshape(N, 64, mo, 16, 16, 16)[..., :9, :9, :9]
            q2v = q2[e_sel].reshape(N, 64, mo, 16, 16)[..., :9, :9]
            q1v = q1[e_sel].reshape(N, 64, mo, 16)[..., :9]
            P2 = torch.einsum("nfi,nfmijk->nfmjk", xg, t3v)
            P1 = torch.einsum("nfj,nfmjk->nfmk", xg, P2)
            R1 = torch.einsum("nfi,nfmij->nfmj", xg, q2v)
            tot = P1 + R1 + q1v
            o = torch.einsum("nfk,nfmk->nfm", xg, tot)
            full[:, base_col:base_col + 64 * mo] = o.reshape(N, 64 * mo)
        gx_ref, = torch.autograd.grad(full, lin_g, gv)
        _dbg(f"selftest scbwd{pi}: rel={_rel_l2(gxk, gx_ref):.3e}")
def model_inter_reshape(model, pi, lin):
    inter = model.interactions[pi]
    return inter.reshape(lin)


# ==========================================================================
# candidate wrapper
# ==========================================================================


class _Entry:
    __slots__ = ("graph", "static", "energy", "forces", "ws", "engine")


def _rel_l2(a, b):
    a = a.detach().to(torch.float64)
    b = b.detach().to(torch.float64)
    d = (a - b).pow(2).sum().sqrt()
    den = b.pow(2).sum().sqrt().clamp_min(1e-30)
    return float((d / den).item())


def _shape_key(data):
    p = data.get("positions")
    e = data.get("edge_index")
    dev = p.device if torch.is_tensor(p) else None
    return (tuple(p.shape) if torch.is_tensor(p) else None,
            tuple(e.shape) if torch.is_tensor(e) else None, str(dev))


def _tensor_items(mapping):
    return [(k, v) for k, v in mapping.items() if torch.is_tensor(v)]


def _make_replacement(reference, model, resources):
    lock = threading.Lock()
    entries = {}
    broken = set()

    def cleanup():
        with lock:
            pending = list(entries.values())
            entries.clear()
            broken.clear()
        if pending:
            try:
                torch.cuda.synchronize()
            except Exception:
                pass
        del pending

    if resources is not None:
        resources.register(cleanup, label="mace-fused-triton-graph-entries")

    def _try_setup(reference, data, key):
        device = data["positions"].device
        t0 = time.perf_counter()
        engine = _Engine(model, device)
        _dbg(f"setup: engine built in {time.perf_counter()-t0:.2f}s")
        N = data["positions"].shape[0]
        E = data["edge_index"].shape[1]
        ws = engine.make_workspace(N, E, device)
        _self_test(engine, model, device)
        torch.cuda.synchronize(device)
        for _ in range(_WARMUP_PASSES):
            t1 = time.perf_counter()
            engine.forward_forces(data["positions"], data["node_attrs"],
                                  data["edge_index"], data["shifts"], ws)
            torch.cuda.synchronize(device)
            _dbg("setup: warmup pass %.2f ms" % ((time.perf_counter() - t1) * 1000))
        torch.cuda.synchronize(device)
        ref_e, ref_f = reference(data)
        my_e, my_f = engine.forward_forces(data["positions"], data["node_attrs"],
                                           data["edge_index"], data["shifts"], ws)
        torch.cuda.synchronize(device)
        rel_e, rel_f = _rel_l2(my_e, ref_e), _rel_l2(my_f, ref_f)
        _dbg("validate live: relE=%.3e relF=%.3e" % (rel_e, rel_f))
        if rel_e > _VALIDATE_REL_TOL or rel_f > _VALIDATE_REL_TOL:
            raise RuntimeError("engine validation failed on live inputs")
        g = torch.Generator(device="cpu").manual_seed(20261226)
        noise = (torch.randn(data["positions"].shape, generator=g, dtype=torch.float32)
                 * 0.01).to(device)
        pos2 = (data["positions"] + noise).contiguous()
        data2 = dict(data)
        data2["positions"] = pos2
        ref_e2, ref_f2 = reference(data2)
        my_e2, my_f2 = engine.forward_forces(pos2, data["node_attrs"],
                                             data["edge_index"], data["shifts"], ws)
        torch.cuda.synchronize(device)
        if _rel_l2(my_e2, ref_e2) > _VALIDATE_REL_TOL or \
                _rel_l2(my_f2, ref_f2) > _VALIDATE_REL_TOL:
            raise RuntimeError("engine validation failed on perturbed inputs")
        del ref_e2, ref_f2, my_e2, my_f2
        static = {k: v.detach().clone() for k, v in _tensor_items(data)}
        side = torch.cuda.Stream(device=device)
        side.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(side):
            for _ in range(2):
                engine.forward_forces(static["positions"], static["node_attrs"],
                                      static["edge_index"], static["shifts"], ws)
        torch.cuda.current_stream(device).wait_stream(side)
        torch.cuda.synchronize(device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.device(device):
            with torch.cuda.graph(graph):
                energy, forces = engine.forward_forces(
                    static["positions"], static["node_attrs"],
                    static["edge_index"], static["shifts"], ws)
        torch.cuda.synchronize(device)
        entry = _Entry()
        entry.graph = graph
        entry.static = static
        entry.ws = ws
        entry.engine = engine
        entry.energy = energy
        entry.forces = forces
        ref_e3, ref_f3 = reference(data)
        entry.graph.replay()
        torch.cuda.synchronize(device)
        if _rel_l2(entry.energy, ref_e3) > _VALIDATE_REL_TOL or \
                _rel_l2(entry.forces, ref_f3) > _VALIDATE_REL_TOL:
            raise RuntimeError("graph replay diverged from parent reference")
        del ref_e3, ref_f3
        return entry

    def replacement(data):
        if not torch.cuda.is_available():
            return reference(data)
        key = _shape_key(data)
        if key in broken:
            return reference(data)
        entry = entries.get(key)
        if entry is None:
            with lock:
                entry = entries.get(key)
                if entry is None:
                    try:
                        entry = _try_setup(reference, data, key)
                    except Exception:
                        _dbg("setup FAILED:\n" + traceback.format_exc())
                        entry = None
                    if entry is None:
                        broken.add(key)
                        return reference(data)
                    entries[key] = entry
        for k, v in _tensor_items(data):
            buf = entry.static.get(k)
            if (not torch.is_tensor(buf) or buf.shape != v.shape
                    or buf.dtype != v.dtype or buf.device != v.device):
                with lock:
                    entries.pop(key, None)
                    broken.add(key)
                return reference(data)
            buf.copy_(v)
        entry.graph.replay()
        return entry.energy.clone(), entry.forces.clone()

    return replacement


def build(context):
    _dbg("build: called; replacement_calls=%r" % (context.get("replacement_calls"),))
    declaration = context.get("replacement_calls")
    if declaration is not None and set(declaration) != {_CALL_ID}:
        raise ValueError(f"unexpected rank-local replacement declaration: {tuple(declaration)}")
    references = context["references"]
    if _CALL_ID not in references:
        raise ValueError(f"reference for {_CALL_ID} missing from context")
    modules = context.get("modules") or {}
    runner = modules.get(_CALL_ID)
    model = getattr(runner, "mace", None)
    if model is None:
        state = context.get("state") or {}
        model = state.get("model")
    if model is None:
        raise ValueError("cannot resolve the MACE model from context")
    replacement = _make_replacement(references[_CALL_ID], model,
                                    context.get("resources"))
    return {_CALL_ID: replacement}
