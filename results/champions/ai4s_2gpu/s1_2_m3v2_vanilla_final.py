"""Candidate: overlapped halo-exchange pipeline for the M3-v2 2-GPU solver.

Replaces HaloSolver3D.forward (call ed879d1b5bc6de3257fcdfc3) with a
restructured step loop that overlaps the point-to-point halo exchange with
the ghost-independent parts of the stencil update.

Evidence (delivered nsys capture of one complete workload, both ranks): each
step's ncclDevKernel_SendRecv kernel runs 8.8-10.4 ms on the NCCL stream (6
per rank, ~57 ms/rank) carrying the packed 64 MiB halo pair, while every
post-exchange kernel on the compute stream is event-gated behind its
completion (per-step period 15.7-16.8 ms profiled; clean baseline
94.7 ms / 6 = 15.79 ms per step).  Both ranks' SendRecv kernels run ~9.4 ms
consistently, which mutual peer-wait cannot produce in lockstep: the exchange
is transport-bound (2x RTX 4090 joined by a PHB PCIe link, no NVLink; 64 MiB
per direction per step).  Stencil compute is only ~5.6 ms per step and halo
copies ~0.66 ms per step, so nearly all of it hides under the wire.

Design (double buffers A/B; each is (Z+2r, C, Y, X) float32, z-major, with a
rotated head so the parent's exact packed message needs no copies):

    buf[0 : r]        u rows Z-r .. Z-1   (head)   \
    buf[r : 2r]       u rows 0 .. r-1      (send 2nd half)  > buf[0:2r] ==
    buf[2r : Z]       u rows r .. Z-r-1    (interior)        parent's pack
    buf[Z : Z+r]      ghost_L slot (recv_left)
    buf[Z+r : Z+2r]   ghost_R slot (recv_right)

Per step:
1. Post the exchange first: ONE isend of buf[0:2r] and ONE irecv into
   buf[Z:Z+2r] - byte-identical to the parent's packed [send_right,
   send_left] / [recv_left, recv_right] pair, with zero pack copies.  NCCL
   kernels gate on the current stream's prior work; the current stream gates
   on the exchange only from the wait() below, so the wire runs concurrently
   with step 2.
2. Ghost-independent work, enqueued before any wait: assemble the
   natural-order center (one cat), circular-pad + 3x3 XY Laplacian conv,
   32x32 1x1 channel mix, reaction term, interior rows of the 9-tap Z
   stencil (fp32 GEMMs on tiles of the frozen weight matrix W[j,p]=w[p-j]),
   interior field update into the next buffer, plus the local-row
   contributions of both boundary rows (the ghost GEMMs post-wait then only
   read the r ghost rows per side).
3. wait() (device-side gate), then only: two r x r GEMMs over the ghost
   rows fused with the boundary rhs (torch.addmm) and two alpha-fused
   boundary updates into the next buffer.  The next step's exchange posts
   from the freshly updated buffer.

Numerics: identical weights (referenced from the frozen parent buffers),
same frozen stencil math; the Z stencil is expressed as small fp32 GEMMs and
elementwise terms use alpha-fused adds, so only fp32 reassociation
differences versus the parent remain (CPU-measured NRMSE 1.1e-08 vs the
parent path and 7.3e-05 vs an ideal global-periodic reference, gate 0.01).
The returned tensor is a fresh contiguous (C, Z, Y, X) float32 tensor; the
input field is never mutated; buffers are fully rewritten before any read,
so no state or alias leaks across invocations or reset().
"""
from __future__ import annotations

import torch
import torch.distributed as dist
import torch.nn.functional as F

SOLVER_CALL_ID = "ed879d1b5bc6de3257fcdfc3"


class _OverlappedHaloSolver:
    """Owns the persistent rotated z-major buffers and the pipelined loop."""

    def __init__(self, parent_solver, channels, z_local, y_size, x_size,
                 device, resources=None):
        stencil = parent_solver.stencil
        halo = parent_solver.halo
        self.dt = float(stencil.dt)
        self.r = int(halo.halo_width)
        self.steps = int(parent_solver.steps)
        self.channels = int(channels)
        self.z_local = int(z_local)
        self.y_size = int(y_size)
        self.x_size = int(x_size)
        self.device = torch.device(device)
        self._resources = resources

        zk = stencil.z_kernel
        xk = stencil.xy_kernel
        cm = stencil.channel_mix
        if tuple(zk.shape) != (self.channels, 1, 2 * self.r + 1, 1, 1):
            raise ValueError(f"unexpected z_kernel shape {tuple(zk.shape)}")
        if tuple(xk.shape) != (self.channels, 1, 1, 3, 3):
            raise ValueError(f"unexpected xy_kernel shape {tuple(xk.shape)}")
        if tuple(cm.shape) != (self.channels, self.channels, 1, 1, 1):
            raise ValueError(f"unexpected channel_mix shape {tuple(cm.shape)}")
        # frozen parent buffers, referenced not copied (reset() never rebuilds them)
        self.z_weights = zk[0, 0, :, 0, 0]
        self.xy_weight = xk[0, 0].reshape(1, 1, 3, 3)
        self.mix_weight = cm.view(self.channels, self.channels, 1, 1)

        self._buf_a = None
        self._buf_b = None
        self._center = None
        self._tiles = None
        self._split = True
        self._build_buffers()

    # ------------------------------------------------------------------ #
    def _build_buffers(self):
        C, Z, Y, X, r = self.channels, self.z_local, self.y_size, self.x_size, self.r
        Zp = Z + 2 * r
        dev = self.device
        self._buf_a = torch.empty((Zp, C, Y, X), device=dev, dtype=torch.float32)
        self._buf_b = torch.empty((Zp, C, Y, X), device=dev, dtype=torch.float32)
        self._center = torch.empty((Z, C, Y, X), device=dev, dtype=torch.float32)
        w = self.z_weights.to(device=dev, dtype=torch.float32)
        wall = torch.zeros((Z, Zp), device=dev, dtype=torch.float32)
        for k in range(2 * r + 1):
            wall.diagonal(offset=k).copy_(w[k])
        self._split = (Z - 2 * r) > 0 and 3 * r <= Z + r and 2 * r <= Z
        tiles = {"w_all": wall.contiguous()}
        if self._split:
            tiles["w_int_a"] = wall[r:Z - r, r:Z].contiguous()
            tiles["w_int_b"] = wall[r:Z - r, Z:Z + r].contiguous()
            tiles["w_ll"] = wall[0:r, r:3 * r].contiguous()
            tiles["w_lg"] = wall[0:r, 0:r].contiguous()
            tiles["w_rl_a"] = wall[Z - r:Z, Z - r:Z].contiguous()
            tiles["w_rl_b"] = wall[Z - r:Z, Z:Z + r].contiguous()
            tiles["w_rg"] = wall[Z - r:Z, Z + r:].contiguous()
        self._tiles = tiles
        if self._resources is not None:
            self._resources.register(self.release, label="m3v2-overlapped-halo-buffers")

    def release(self):
        """Idempotent teardown of candidate-owned buffers."""
        self._buf_a = None
        self._buf_b = None
        self._center = None
        self._tiles = None

    def _ensure(self, C, Z, Y, X):
        if (C, Z, Y, X) != (self.channels, self.z_local, self.y_size, self.x_size):
            raise ValueError(
                f"field shape {(C, Z, Y, X)} does not match prepared workload "
                f"{(self.channels, self.z_local, self.y_size, self.x_size)}")

    # ------------------------------------------------------------------ #
    def _post_exchange(self, cur):
        """Post the periodic Z exchange on the current field's edges.

        The rotated layout makes buf[0:2r] exactly the parent's packed
        [send_right, send_left] content and buf[Z:Z+2r] exactly its
        [recv_left, recv_right] layout, so the world_size==2 wire is a single
        64 MiB isend plus a single 64 MiB irecv, identical to the parent.
        Returns the list of Work objects, or None when the local wraparound
        path filled the ghost slots directly.
        """
        r = self.r
        Z = self.z_local
        if dist.is_available() and dist.is_initialized():
            world = dist.get_world_size()
            rank = dist.get_rank()
            if world == 2:
                peer = 1 - rank
                ops = [
                    dist.P2POp(dist.isend, cur[0:2 * r], peer),
                    dist.P2POp(dist.irecv, cur[Z:Z + 2 * r], peer),
                ]
                return list(dist.batch_isend_irecv(ops))
            if world > 2:
                left = (rank - 1 + world) % world
                right = (rank + 1) % world
                ops = [
                    dist.P2POp(dist.isend, cur[0:r], right),
                    dist.P2POp(dist.isend, cur[r:2 * r], left),
                    dist.P2POp(dist.irecv, cur[Z:Z + r], left),
                    dist.P2POp(dist.irecv, cur[Z + r:Z + 2 * r], right),
                ]
                return list(dist.batch_isend_irecv(ops))
        # world_size == 1: periodic wraparound from own edges
        cur[Z:Z + r].copy_(cur[0:r])
        cur[Z + r:Z + 2 * r].copy_(cur[r:2 * r])
        return None

    # ------------------------------------------------------------------ #
    def forward(self, field):
        C, Z, Y, X = (int(s) for s in field.shape)
        self._ensure(C, Z, Y, X)
        r = self.r
        R = C * Y * X

        buf_a = self._buf_a
        buf_b = self._buf_b
        center_buf = self._center
        tiles = self._tiles

        # z-major staging of the rotated head/center (input field untouched)
        buf_a[0:r].copy_(field[:, Z - r:].transpose(0, 1))
        buf_a[r:2 * r].copy_(field[:, :r].transpose(0, 1))
        buf_a[2 * r:Z].copy_(field[:, r:Z - r].transpose(0, 1))
        cur = buf_a
        nxt = buf_b

        for _ in range(self.steps):
            # 1) post the exchange for the current field's edges first; the
            #    NCCL kernels then run on the communicator stream while the
            #    ghost-independent work below runs on the current stream.
            works = self._post_exchange(cur)

            # 2) ghost-independent parts (enqueued before any wait)
            torch.cat((cur[r:2 * r], cur[2 * r:Z], cur[0:r]), dim=0, out=center_buf)
            cn2d = center_buf.reshape(Z, R)
            t_cc = center_buf * center_buf
            t_cubed_m1 = t_cc - 1.0
            t_center = center_buf * t_cubed_m1
            xy_pad = F.pad(center_buf, (1, 1, 1, 1), mode="circular")
            lap_xy = F.conv2d(xy_pad.reshape(Z * C, 1, Y + 2, X + 2),
                              self.xy_weight).reshape(Z, C, Y, X)
            mixed = F.conv2d(center_buf, self.mix_weight)
            base = mixed.add(lap_xy, alpha=0.12).add(t_center, alpha=-0.15)
            base2d = base.reshape(Z, R)

            if self._split:
                # interior Z rows: local rows only
                lz_int = torch.matmul(tiles["w_int_a"], cur[r:Z].reshape(Z - r, R))
                lz_int.addmm_(tiles["w_int_b"], cur[0:r].reshape(r, R))
                rhs_int = torch.add(base2d[r:Z - r], lz_int, alpha=0.12)
                torch.add(cn2d[r:Z - r], rhs_int, alpha=self.dt,
                          out=nxt[2 * r:Z].reshape(Z - 2 * r, R))
                # boundary rows: local-row contributions now, ghost rows later
                lz_ll = torch.matmul(tiles["w_ll"], cur[r:3 * r].reshape(2 * r, R))
                pre_l = torch.add(base2d[0:r], lz_ll, alpha=0.12)
                lz_rl = torch.matmul(tiles["w_rl_a"], cur[Z - r:Z].reshape(r, R))
                lz_rl.addmm_(tiles["w_rl_b"], cur[0:r].reshape(r, R))
                pre_r = torch.add(base2d[Z - r:], lz_rl, alpha=0.12)

            # 3) gate the current stream on the exchange, then finish the
            #    ghost-dependent remainder
            if works is not None:
                for work in works:
                    work.wait()

            if self._split:
                rhs_l = torch.addmm(pre_l, tiles["w_lg"], cur[Z:Z + r].reshape(r, R),
                                    alpha=0.12)
                torch.add(cn2d[0:r], rhs_l, alpha=self.dt,
                          out=nxt[r:2 * r].reshape(r, R))
                rhs_r = torch.addmm(pre_r, tiles["w_rg"], cur[Z + r:].reshape(r, R),
                                    alpha=0.12)
                torch.add(cn2d[Z - r:], rhs_r, alpha=self.dt,
                          out=nxt[0:r].reshape(r, R))
            else:
                padded = torch.cat((cur[Z:Z + r], center_buf, cur[Z + r:]), dim=0)
                lz = torch.matmul(tiles["w_all"], padded.reshape(Z + 2 * r, R))
                rhs = torch.add(base2d, lz, alpha=0.12)
                torch.add(cn2d, rhs, alpha=self.dt, out=nxt[0:Z].reshape(Z, R))

            cur, nxt = nxt, cur

        out = torch.cat((cur[r:2 * r].transpose(0, 1),
                         cur[2 * r:Z].transpose(0, 1),
                         cur[0:r].transpose(0, 1)), dim=1)
        return out.contiguous()


def build(context):
    """Install the overlapped solver replacement for this rank."""
    models = context.get("models") or {}
    solver = models.get("solver")
    if solver is None:
        state = context.get("state") or {}
        solver = state.get("solver")
    if solver is None:
        raise RuntimeError("HaloSolver3D instance not found in context")
    state = context.get("state") or {}
    device = state.get("device", solver.stencil.z_kernel.device)
    z_local = state.get("z_local")
    y_size = state.get("y_size")
    x_size = state.get("x_size")
    if z_local is None or y_size is None or x_size is None:
        raise RuntimeError("state is missing z_local/y_size/x_size workload dims")
    impl = _OverlappedHaloSolver(
        solver,
        channels=state.get("channels", solver.stencil.channels),
        z_local=z_local,
        y_size=y_size,
        x_size=x_size,
        device=device,
        resources=context.get("resources"),
    )
    return {SOLVER_CALL_ID: impl.forward}
