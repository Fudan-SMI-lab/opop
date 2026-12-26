"""S3.1 PYSEQM PM3 SCF candidate: whole-pipeline static-shape CUDA-graph execution.

The observed parent spends ~88% of its wall time in host idle/launch gaps: thousands of
tiny fp64 elementwise/index kernels dispatched from Python, plus several device->host
syncs per SCF iteration (`.item()`, `.tolist()`, `nonzero`, boolean-mask indexing).
All seven hardware dimensions are in surplus (SM 1.68%, DRAM 0.48%, PCIe ~1%).

Mechanism (axis D_amortize_overhead, composed with a sync-eliminating restructure):
  * The runner module call is replaced by a reimplementation of the exact PYSEQM PM3
    pipeline (Molecule parse -> hcore/TETCI -> Pulay-DIIS SCF -> energy terms -> autograd
    force) whose every stage is static-shaped for a fixed species pattern:
      - pair topology / parameters / P0 / Eiso are cached per species signature;
      - every data-dependent boolean-mask op is replaced by an equivalent static index
        gather/scatter or `torch.where`, so no kernel changes numerics for retained rows;
      - the SCF loop keeps PYSEQM's Pulay-DIIS `scf_forward2` update order bit-for-bit,
        expressed with mask-free ops on preallocated state buffers.
  * The pipeline is executed as CUDA graphs: prep (grad-recorded), SCF head + three
    fragments per DIIS iteration (no-grad), final energy (grad-recorded) and the captured
    autograd backward. Only two batched `eigh` calls per iteration run eagerly (with
    static `out=` buffers) so the graphs never contain device syncs.
  * Convergence stays dynamic: 10 graph-replayed iterations per probe, one `.any()`
    sync per probe, then an eager no-grad tail that continues the identical iteration
    function if any molecule is still unconverged.
  * Every stage falls back to the same eager (still de-synced) implementation if its
    capture fails, so quality never depends on graph capture succeeding.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch

_PYSEQM_ROOT = Path("/home/ubuntu/external_repos/PYSEQM")
if _PYSEQM_ROOT.is_dir() and str(_PYSEQM_ROOT) not in sys.path:
    sys.path.insert(0, str(_PYSEQM_ROOT))

from seqm.seqm_functions.constants import Constants, a0, ev, overlap_cutoff  # noqa: E402
from seqm.seqm_functions.scf_loop import (  # noqa: E402
    CONVERGENCE_DIIS_FACTOR,
    CONVERGENCE_DM_ELEMENT_FACTOR,
    CONVERGENCE_DM_ERROR_FACTOR,
    DIIS_RESET_COND,
    MAX_ITER,
    SCFConfiguration,
    SCFProblem,
    build_fock,
    normalize_scf_configuration,
    reshape_Hcore,
)
from seqm.seqm_functions.diag import degen_symeig  # noqa: E402
from seqm.seqm_functions.pack import _pack_batch_same, _unpack_batch_same  # noqa: E402
from seqm.seqm_functions.energy import (  # noqa: E402
    elec_energy,
    elec_energy_isolated_atom,
    pair_bond_parameters,
    total_energy,
)
from seqm.seqm_functions.diat_overlap_PM6_SP import SET, diatom_overlap_rotate  # noqa: E402
from seqm.seqm_functions.two_elec_two_center_int import (  # noqa: E402
    _RANK_BLOCKS,
    _RANK_INVERSE,
    _RANK_ORDER,
    _SP_LOCAL_OUT,
    _SP_LOCAL_RI,
    _SP_PAIR_FIRST,
    _SP_PAIR_SECOND,
    _SP_XH_LOCAL_OUT,
    _SP_XH_LOCAL_RI,
    rotate_to_bond_frame,
)
_B_SERIES_CUTOFF = 1.8
_B_SERIES_TERMS = 8
_B_NORDER = 13
_b_series_tables_cache = {}


def _b_series_tables(dtype, device):
    """Taylor coefficients of B_k in u = x^2 and the odd-k mask (parent formula)."""
    key = (dtype, str(device))
    if key not in _b_series_tables_cache:
        C = torch.zeros(_B_SERIES_TERMS, _B_NORDER, dtype=torch.float64)
        for k in range(_B_NORDER):
            for j in range(_B_SERIES_TERMS):
                m = 2 * j + k % 2
                C[j, k] = 2.0 * (-1) ** m / (math.factorial(m) * (k + m + 1))
        odd = torch.arange(_B_NORDER, dtype=torch.float64) % 2
        _b_series_tables_cache[key] = (C.to(dtype=dtype, device=device), odd.to(dtype=dtype, device=device))
    return _b_series_tables_cache[key]
from seqm.basics import Pack_Parameters  # noqa: E402
from seqm.seqm_functions.omx_utils import (  # noqa: E402
    build_beta_tensor,
    get_orbital_zeta_tensor,
    prepare_parameters,
)

_NF = 10  # Pulay history length (parent nFock)
_ALPHA_DIRECT = 0.5
_EVAL_EPS = 1e-13
_CLAMP_EPS = 1e-15

_DEV_CACHE = {}


def _dev(t, device):
    """Device-resident copy of a module-level constant, warmed outside graph capture."""
    key = (id(t), str(device))
    v = _DEV_CACHE.get(key)
    if v is None:
        v = t.to(device)
        _DEV_CACHE[key] = v
    return v


_ZERO_CACHE = {}


def _zero_scalar(dtype, device):
    key = (dtype, str(device))
    v = _ZERO_CACHE.get(key)
    if v is None:
        v = torch.zeros((), dtype=dtype, device=device)
        _ZERO_CACHE[key] = v
    return v


def _neg_zero_inv(dtype, device):
    """Device scalar 1/0 (inf) without a host->device copy during capture."""
    key = ("nzi", dtype, str(device))
    v = _ZERO_CACHE.get(key)
    if v is None:
        v = torch.divide(
            torch.ones((), dtype=dtype, device=device), torch.zeros((), dtype=dtype, device=device)
        )
        _ZERO_CACHE[key] = v
    return v


def _aintgs_static(x0, jcall):
    """`aintgs` with device-cached scalars (the parent creates CPU scalars per call)."""
    th = torch
    x = th.where(x0 != 0, x0, _neg_zero_inv(x0.dtype, x0.device)).reshape(-1, 1)
    inv_x = x.reciprocal()
    a1 = th.exp(-x) * inv_x
    a2 = a1 + a1 * inv_x
    a3 = a1 + 2.0 * a2 * inv_x
    z = lambda ref: torch.zeros_like(ref)
    jcallp3 = (jcall >= 3).reshape((-1, 1))
    a4 = th.where(jcallp3, a1 + 3.0 * a3 * inv_x, z(a1))
    jcallp4 = (jcall >= 4).reshape((-1, 1))
    a5 = th.where(jcallp4, a1 + 4.0 * a4 * inv_x, z(a1))
    jcallp5 = (jcall >= 5).reshape((-1, 1))
    a6 = th.where(jcallp5, a1 + 5.0 * a5 * inv_x, z(a1))
    jcallp6 = (jcall >= 6).reshape((-1, 1))
    a7 = th.where(jcallp6, a1 + 6.0 * a6 * inv_x, z(a1))
    jcallp7 = (jcall >= 7).reshape((-1, 1))
    a8 = th.where(jcallp7, a1 + 7.0 * a7 * inv_x, z(a1))
    jcallp8 = (jcall >= 8).reshape((-1, 1))
    a9 = th.where(jcallp8, a1 + 8.0 * a8 * inv_x, z(a1))
    jcallp9 = (jcall >= 9).reshape((-1, 1))
    a10 = th.where(jcallp9, a1 + 9.0 * a9 * inv_x, z(a1))
    jcallp10 = (jcall >= 10).reshape((-1, 1))
    a11 = th.where(jcallp10, a1 + 10.0 * a10 * inv_x, z(a1))
    jcallp11 = (jcall >= 11).reshape((-1, 1))
    a12 = th.where(jcallp11, a1 + 11.0 * a11 * inv_x, z(a1))
    jcallp12 = (jcall >= 12).reshape((-1, 1))
    a13 = th.where(jcallp12, a1 + 12.0 * a12 * inv_x, z(a1))
    return th.cat((a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13), dim=1)


# --------------------------------------------------------------------------------------
# Static-shape rewrites of the PYSEQM integral kernels. Every formula is copied verbatim
# from the parent module; only data-dependent boolean-mask indexing is replaced by static
# index gathers or torch.where, which returns identical values for every retained row.
# --------------------------------------------------------------------------------------


def _overlap_local_terms_static(rij, zeta_a, zeta_b, jcall):
    """`diatom_overlap_local_terms` with class masks applied via torch.where.

    Formulas are the parent's, evaluated on all pairs; `torch.where` selects exactly the
    rows the parent's masked assignment wrote, so selected values are bit-identical.
    """
    th = torch
    A111, B111 = _set_static(rij, jcall, zeta_a[..., 0], zeta_b[..., 0])
    A211, B211 = _set_static(rij, jcall, zeta_a[..., 1], zeta_b[..., 0])
    A121, B121 = _set_static(rij, jcall, zeta_a[..., 0], zeta_b[..., 1])
    A22, B22 = _set_static(rij, jcall, zeta_a[..., 1], zeta_b[..., 1])

    za0, za1 = zeta_a[..., 0], zeta_a[..., 1]
    zb0, zb1 = zeta_b[..., 0], zeta_b[..., 1]
    S111 = th.zeros(rij.shape[0], dtype=rij.dtype, device=rij.device)
    S211 = th.zeros_like(S111)
    S121 = th.zeros_like(S111)
    S221 = th.zeros_like(S111)
    S222 = th.zeros_like(S111)

    m2 = jcall == 2
    S111 = th.where(
        m2,
        th.pow(za0 * zb0 * rij**2, 1.5)
        * (A111[..., 2] * B111[..., 0] - B111[..., 2] * A111[..., 0])
        / 4.0,
        S111,
    )

    m3 = jcall == 3
    S111 = th.where(
        m3,
        th.pow(zb0, 1.5)
        * th.pow(za0, 2.5)
        * rij**4
        * (
            A111[..., 3] * B111[..., 0]
            - B111[..., 3] * A111[..., 0]
            + A111[..., 2] * B111[..., 1]
            - B111[..., 2] * A111[..., 1]
        )
        / (math.sqrt(3.0) * 8.0),
        S111,
    )
    S211 = th.where(
        m3,
        th.pow(zb0, 1.5)
        * th.pow(za1, 2.5)
        * rij**4
        * (
            A211[..., 2] * B211[..., 0]
            - B211[..., 2] * A211[..., 0]
            + A211[..., 3] * B211[..., 1]
            - B211[..., 3] * A211[..., 1]
        )
        / 8.0,
        S211,
    )

    m4 = jcall == 4
    w4 = th.pow(zb1 * za1, 2.5) * rij**5 / 16.0
    S111 = th.where(
        m4,
        th.pow(zb0 * za0, 2.5)
        * rij**5
        * (
            A111[..., 4] * B111[..., 0]
            + B111[..., 4] * A111[..., 0]
            - 2.0 * A111[..., 2] * B111[..., 2]
        )
        / 48.0,
        S111,
    )
    S211 = th.where(
        m4,
        th.pow(zb0 * za1, 2.5)
        * rij**5
        * (
            A211[..., 3] * (B211[..., 0] - B211[..., 2])
            - A211[..., 1] * (B211[..., 2] - B211[..., 4])
            + B211[..., 3] * (A211[..., 0] - A211[..., 2])
            - B211[..., 1] * (A211[..., 2] - A211[..., 4])
        )
        / (16.0 * math.sqrt(3.0)),
        S211,
    )
    S121 = th.where(
        m4,
        th.pow(zb1 * za0, 2.5)
        * rij**5
        * (
            A121[..., 3] * (B121[..., 0] - B121[..., 2])
            - A121[..., 1] * (B121[..., 2] - B121[..., 4])
            - B121[..., 3] * (A121[..., 0] - A121[..., 2])
            + B121[..., 1] * (A121[..., 2] - A121[..., 4])
        )
        / (16.0 * math.sqrt(3.0)),
        S121,
    )
    S221 = th.where(
        m4,
        -w4
        * (B22[..., 2] * (A22[..., 4] + A22[..., 0]) - A22[..., 2] * (B22[..., 4] + B22[..., 0])),
        S221,
    )
    S222 = th.where(
        m4,
        0.5
        * w4
        * (
            A22[..., 4] * (B22[..., 0] - B22[..., 2])
            - B22[..., 4] * (A22[..., 0] - A22[..., 2])
            - A22[..., 2] * B22[..., 0]
            + B22[..., 2] * A22[..., 0]
        ),
        S222,
    )

    m431 = jcall == 431
    S111 = th.where(
        m431,
        th.pow(zb0, 1.5)
        * th.pow(za0, 3.5)
        * rij**5
        * (
            A111[..., 4] * B111[..., 0]
            + 2 * B111[..., 1] * A111[..., 3]
            - 2.0 * A111[..., 1] * B111[..., 3]
            - B111[..., 4] * A111[..., 0]
        )
        / (math.sqrt(10.0) * 24.0),
        S111,
    )
    S211 = th.where(
        m431,
        th.pow(zb0, 1.5)
        * th.pow(za1, 3.5)
        * rij**5
        * (
            A211[..., 3] * (B211[..., 0] + B211[..., 2])
            - A211[..., 1] * (B211[..., 4] + B211[..., 2])
            + B211[..., 1] * (A211[..., 2] + A211[..., 4])
            - B211[..., 3] * (A211[..., 2] + A211[..., 0])
        )
        / (8.0 * math.sqrt(30.0)),
        S211,
    )

    m5 = jcall == 5
    S111 = th.where(
        m5,
        th.pow(zb0, 2.5)
        * th.pow(za0, 3.5)
        * rij**6
        * (
            A111[..., 5] * B111[..., 0]
            + B111[..., 1] * A111[..., 4]
            - 2 * B111[..., 2] * A111[..., 3]
            - 2.0 * A111[..., 2] * B111[..., 3]
            + B111[..., 4] * A111[..., 1]
            + B111[..., 5] * A111[..., 0]
        )
        / (math.sqrt(30.0) * 48.0),
        S111,
    )
    S211 = th.where(
        m5,
        th.pow(zb0, 2.5)
        * th.pow(za1, 3.5)
        * rij**6
        * (
            A211[..., 4] * B211[..., 0]
            + B211[..., 1] * A211[..., 5]
            - 2.0 * B211[..., 3] * A211[..., 3]
            - 2.0 * A211[..., 2] * B211[..., 2]
            + A211[..., 1] * B211[..., 5]
            + A211[..., 0] * B211[..., 4]
        )
        / (48.0 * math.sqrt(10.0)),
        S211,
    )
    S121 = th.where(
        m5,
        th.pow(zb1, 2.5)
        * th.pow(za0, 3.5)
        * rij**6
        * (
            (A121[..., 4] * B121[..., 0] - A121[..., 5] * B121[..., 1])
            + 2.0 * (A121[..., 3] * B121[..., 1] - A121[..., 4] * B121[..., 2])
            - 2.0 * (A121[..., 1] * B121[..., 3] - A121[..., 2] * B121[..., 4])
            - (A121[..., 0] * B121[..., 4] - A121[..., 1] * B121[..., 5])
        )
        / (48.0 * math.sqrt(10.0)),
        S121,
    )
    S221 = th.where(
        m5,
        th.pow(zb1, 2.5)
        * th.pow(za1, 3.5)
        * rij**6
        * (
            (A22[..., 3] * B22[..., 0] - A22[..., 5] * B22[..., 2])
            + (A22[..., 2] * B22[..., 1] - A22[..., 4] * B22[..., 3])
            - (A22[..., 1] * B22[..., 2] - A22[..., 3] * B22[..., 4])
            - (A22[..., 0] * B22[..., 3] - A22[..., 2] * B22[..., 5])
        )
        / (16.0 * math.sqrt(30.0)),
        S221,
    )
    S222 = th.where(
        m5,
        th.pow(zb1, 2.5)
        * th.pow(za1, 3.5)
        * rij**6
        * (
            (A22[..., 5] - A22[..., 3]) * (B22[..., 0] - B22[..., 2])
            + (A22[..., 4] - A22[..., 2]) * (B22[..., 1] - B22[..., 3])
            - (A22[..., 3] - A22[..., 1]) * (B22[..., 2] - B22[..., 4])
            - (A22[..., 2] - A22[..., 0]) * (B22[..., 3] - B22[..., 5])
        )
        / (32.0 * math.sqrt(30.0)),
        S222,
    )

    m6 = jcall == 6
    S111 = th.where(
        m6,
        th.pow(zb0 * za0, 3.5)
        * rij**7
        * (
            A111[..., 6] * B111[..., 0]
            - 3.0 * B111[..., 2] * A111[..., 4]
            + 3.0 * A111[..., 2] * B111[..., 4]
            - A111[..., 0] * B111[..., 6]
        )
        / 1440.0,
        S111,
    )
    S211 = th.where(
        m6,
        th.pow(zb0 * za1, 3.5)
        * rij**7
        * (
            (A211[..., 5] * B211[..., 0] + A211[..., 6] * B211[..., 1])
            + (-A211[..., 4] * B211[..., 1] - A211[..., 5] * B211[..., 2])
            - 2.0 * (A211[..., 3] * B211[..., 2] + A211[..., 4] * B211[..., 3])
            - 2.0 * (-A211[..., 2] * B211[..., 3] - A211[..., 3] * B211[..., 4])
            + (A211[..., 1] * B211[..., 4] + A211[..., 2] * B211[..., 5])
            + (-A211[..., 0] * B211[..., 5] - A211[..., 1] * B211[..., 6])
        )
        / (480.0 * math.sqrt(3.0)),
        S211,
    )
    S121 = th.where(
        m6,
        th.pow(zb1 * za0, 3.5)
        * rij**7
        * (
            (A121[..., 5] * B121[..., 0] - A121[..., 6] * B121[..., 1])
            + (A121[..., 4] * B121[..., 1] - A121[..., 5] * B121[..., 2])
            - 2.0 * (A121[..., 3] * B121[..., 2] - A121[..., 4] * B121[..., 3])
            - 2.0 * (A121[..., 2] * B121[..., 3] - A121[..., 3] * B121[..., 4])
            + (A121[..., 1] * B121[..., 4] - A121[..., 2] * B121[..., 5])
            + (A121[..., 0] * B121[..., 5] - A121[..., 1] * B121[..., 6])
        )
        / (480.0 * math.sqrt(3.0)),
        S121,
    )
    S221 = th.where(
        m6,
        th.pow(zb1, 3.5)
        * th.pow(za1, 3.5)
        * rij**7
        * (
            (A22[..., 4] * B22[..., 0] - A22[..., 6] * B22[..., 2])
            - 2.0 * (A22[..., 2] * B22[..., 2] - A22[..., 4] * B22[..., 4])
            + (A22[..., 0] * B22[..., 4] - A22[..., 2] * B22[..., 6])
        )
        / 480.0,
        S221,
    )
    S222 = th.where(
        m6,
        th.pow(zb1, 3.5)
        * th.pow(za1, 3.5)
        * rij**7
        * (
            (A22[..., 6] - A22[..., 4]) * (B22[..., 0] - B22[..., 2])
            - 2.0 * (A22[..., 4] - A22[..., 2]) * (B22[..., 2] - B22[..., 4])
            + (A22[..., 2] - A22[..., 0]) * (B22[..., 4] - B22[..., 6])
        )
        / 960.0,
        S222,
    )

    return th.stack([S111, S211, S121, S221, S222], dim=1)


def _tetci_local_static(ni, nj, rij, tore, da, db, qa, qb, rho0a, rho0b, rho1a, rho1b, rho2a, rho2b, hh, xh, xx):
    """`two_elec_two_center_int_local_frame` with static class index gathers.

    Each formula is evaluated on the full pair array and the class rows are gathered with
    precomputed static indices, reproducing the parent's per-class values bit-for-bit.
    """
    ev1 = ev / 2.0
    ev2 = ev / 4.0
    ev3 = ev / 8.0
    ev4 = ev / 16.0
    sq = torch.sqrt

    riHH_all = ev / sq(rij * rij + (rho0a + rho0b) ** 2)
    riHH = riHH_all[hh]
    coreHH = torch.stack((tore[1] * riHH, tore[1] * riHH), dim=1)

    rXH = rij[xh]
    daXH = da[xh]
    qaXH = qa[xh] * 2.0
    aeeXH = (rho0a[xh] + rho0b[xh]) ** 2
    adeXH = (rho1a[xh] + rho0b[xh]) ** 2
    aqeXH = (rho2a[xh] + rho0b[xh]) ** 2
    ev1dsqr6XH = ev1 / sq(rXH * rXH + aqeXH)
    eeXH = ev / sq(rXH * rXH + aeeXH)
    riXH = torch.zeros((xh.numel(), 4), dtype=rij.dtype, device=rij.device)
    riXH[..., 0] = eeXH
    riXH[..., 1] = ev1 / sq((rXH + daXH) ** 2 + adeXH) - ev1 / sq((rXH - daXH) ** 2 + adeXH)
    riXH[..., 2] = (
        eeXH
        + ev2 / sq((rXH + qaXH) ** 2 + aqeXH)
        + ev2 / sq((rXH - qaXH) ** 2 + aqeXH)
        - ev1dsqr6XH
    )
    riXH[..., 3] = eeXH + ev1 / sq(rXH * rXH + qaXH * qaXH + aqeXH) - ev1dsqr6XH
    coreXH = torch.zeros((xh.numel(), 5), dtype=rij.dtype, device=rij.device)
    coreXH[..., 0] = tore[1] * riXH[..., 0]
    coreXH[..., 1] = tore[1] * riXH[..., 1]
    coreXH[..., 2] = tore[1] * riXH[..., 2]
    coreXH[..., 3] = tore[1] * riXH[..., 3]
    coreXH[..., 4] = tore[ni[xh]] * riXH[..., 0]

    r = rij[xx]
    daX = da[xx]
    dbX = db[xx]
    qaX = qa[xx] * 2.0
    qbX = qb[xx] * 2.0
    qa1 = qa[xx]
    qb1 = qb[xx]
    aee = (rho0a[xx] + rho0b[xx]) ** 2
    ade = (rho1a[xx] + rho0b[xx]) ** 2
    aqe = (rho2a[xx] + rho0b[xx]) ** 2
    aed = (rho0a[xx] + rho1b[xx]) ** 2
    aeq = (rho0a[xx] + rho2b[xx]) ** 2
    axx = (rho1a[xx] + rho1b[xx]) ** 2
    adq = (rho1a[xx] + rho2b[xx]) ** 2
    aqd = (rho2a[xx] + rho1b[xx]) ** 2
    aqq = (rho2a[xx] + rho2b[xx]) ** 2
    ee = ev / sq(r * r + aee)
    dze = -ev1 / sq((r + daX) ** 2 + ade) + ev1 / sq((r - daX) ** 2 + ade)
    ev1dsqr6 = ev1 / sq(r * r + aqe)
    qzze = ev2 / sq((r - qaX) ** 2 + aqe) + ev2 / sq((r + qaX) ** 2 + aqe) - ev1dsqr6
    qxxe = ev1 / sq(r * r + qaX * qaX + aqe) - ev1dsqr6
    edz = -ev1 / sq((r - dbX) ** 2 + aed) + ev1 / sq((r + dbX) ** 2 + aed)
    ev1dsqr12 = ev1 / sq(r * r + aeq)
    eqzz = ev2 / sq((r - qbX) ** 2 + aeq) + ev2 / sq((r + qbX) ** 2 + aeq) - ev1dsqr12
    eqxx = ev1 / sq(r * r + qbX * qbX + aeq) - ev1dsqr12
    ev2dsqr20 = ev2 / sq((r + daX) ** 2 + adq)
    ev2dsqr22 = ev2 / sq((r - daX) ** 2 + adq)
    ev2dsqr24 = ev2 / sq((r - dbX) ** 2 + aqd)
    ev2dsqr26 = ev2 / sq((r + dbX) ** 2 + aqd)
    ev2dsqr36 = ev2 / sq(r * r + aqq)
    ev2dsqr39 = ev2 / sq(r * r + qaX * qaX + aqq)
    ev2dsqr40 = ev2 / sq(r * r + qbX * qbX + aqq)
    ev3dsqr42 = ev3 / sq((r - qbX) ** 2 + aqq)
    ev3dsqr44 = ev3 / sq((r + qbX) ** 2 + aqq)
    ev3dsqr46 = ev3 / sq((r + qaX) ** 2 + aqq)
    ev3dsqr48 = ev3 / sq((r - qaX) ** 2 + aqq)
    ri = torch.zeros((xx.numel(), 22), dtype=rij.dtype, device=rij.device)
    core = torch.zeros((xx.numel(), 8), dtype=rij.dtype, device=rij.device)
    ri[..., 0] = ee
    ri[..., 1] = -dze
    ri[..., 2] = ee + qzze
    ri[..., 3] = ee + qxxe
    ri[..., 4] = -edz
    ri[..., 5] = (
        ev2 / sq((r + daX - dbX) ** 2 + axx)
        + ev2 / sq((r - daX + dbX) ** 2 + axx)
        - ev2 / sq((r - daX - dbX) ** 2 + axx)
        - ev2 / sq((r + daX + dbX) ** 2 + axx)
    )
    ri[..., 6] = ev1 / sq(r * r + (daX - dbX) ** 2 + axx) - ev1 / sq(r * r + (daX + dbX) ** 2 + axx)
    ri[..., 7] = (
        -edz
        + ev3 / sq((r + qaX - dbX) ** 2 + aqd)
        - ev3 / sq((r + qaX + dbX) ** 2 + aqd)
        + ev3 / sq((r - qaX - dbX) ** 2 + aqd)
        - ev3 / sq((r - qaX + dbX) ** 2 + aqd)
        - ev2dsqr24
        + ev2dsqr26
    )
    ri[..., 8] = (
        -edz
        - ev2dsqr24
        + ev2 / sq((r - dbX) ** 2 + qaX * qaX + aqd)
        + ev2dsqr26
        - ev2 / sq((r + dbX) ** 2 + qaX * qaX + aqd)
    )
    ri[..., 9] = (
        ev2 / sq((qa1 - dbX) ** 2 + (r + qa1) ** 2 + aqd)
        - ev2 / sq((qa1 - dbX) ** 2 + (r - qa1) ** 2 + aqd)
        - ev2 / sq((qa1 + dbX) ** 2 + (r + qa1) ** 2 + aqd)
        + ev2 / sq((qa1 + dbX) ** 2 + (r - qa1) ** 2 + aqd)
    )
    ri[..., 10] = ee + eqzz
    ri[..., 11] = ee + eqxx
    ri[..., 12] = (
        -dze
        + ev3 / sq((r + daX - qbX) ** 2 + adq)
        - ev3 / sq((r - daX - qbX) ** 2 + adq)
        + ev3 / sq((r + daX + qbX) ** 2 + adq)
        - ev3 / sq((r - daX + qbX) ** 2 + adq)
        + ev2dsqr22
        - ev2dsqr20
    )
    ri[..., 13] = (
        -dze
        - ev2dsqr20
        + ev2 / sq((r + daX) ** 2 + qbX * qbX + adq)
        + ev2dsqr22
        - ev2 / sq((r - daX) ** 2 + qbX * qbX + adq)
    )
    ri[..., 14] = (
        ev2 / sq((daX - qb1) ** 2 + (r - qb1) ** 2 + adq)
        - ev2 / sq((daX - qb1) ** 2 + (r + qb1) ** 2 + adq)
        - ev2 / sq((daX + qb1) ** 2 + (r - qb1) ** 2 + adq)
        + ev2 / sq((daX + qb1) ** 2 + (r + qb1) ** 2 + adq)
    )
    ri[..., 15] = (
        ee
        + eqzz
        + qzze
        + ev4 / sq((r + qaX - qbX) ** 2 + aqq)
        + ev4 / sq((r + qaX + qbX) ** 2 + aqq)
        + ev4 / sq((r - qaX - qbX) ** 2 + aqq)
        + ev4 / sq((r - qaX + qbX) ** 2 + aqq)
        - ev3dsqr48
        - ev3dsqr46
        - ev3dsqr42
        - ev3dsqr44
        + ev2dsqr36
    )
    ri[..., 16] = (
        ee
        + eqzz
        + qxxe
        + ev3 / sq((r - qbX) ** 2 + qaX * qaX + aqq)
        + ev3 / sq((r + qbX) ** 2 + qaX * qaX + aqq)
        - ev3dsqr42
        - ev3dsqr44
        - ev2dsqr39
        + ev2dsqr36
    )
    ri[..., 17] = (
        ee
        + eqxx
        + qzze
        + ev3 / sq((r + qaX) ** 2 + qbX * qbX + aqq)
        + ev3 / sq((r - qaX) ** 2 + qbX * qbX + aqq)
        - ev3dsqr46
        - ev3dsqr48
        - ev2dsqr40
        + ev2dsqr36
    )
    qxxqxx = (
        ev3 / sq(r * r + (qaX - qbX) ** 2 + aqq)
        + ev3 / sq(r * r + (qaX + qbX) ** 2 + aqq)
        - ev2dsqr39
        - ev2dsqr40
        + ev2dsqr36
    )
    ri[..., 18] = ee + eqxx + qxxe + qxxqxx
    ri[..., 19] = (
        ev3 / sq((r + qa1 - qb1) ** 2 + (qa1 - qb1) ** 2 + aqq)
        - ev3 / sq((r + qa1 + qb1) ** 2 + (qa1 - qb1) ** 2 + aqq)
        - ev3 / sq((r - qa1 - qb1) ** 2 + (qa1 - qb1) ** 2 + aqq)
        + ev3 / sq((r - qa1 + qb1) ** 2 + (qa1 - qb1) ** 2 + aqq)
        - ev3 / sq((r + qa1 - qb1) ** 2 + (qa1 + qb1) ** 2 + aqq)
        + ev3 / sq((r + qa1 + qb1) ** 2 + (qa1 + qb1) ** 2 + aqq)
        + ev3 / sq((r - qa1 - qb1) ** 2 + (qa1 + qb1) ** 2 + aqq)
        - ev3 / sq((r - qa1 + qb1) ** 2 + (qa1 + qb1) ** 2 + aqq)
    )
    qxxqyy = ev2 / sq(r * r + qaX * qaX + qbX * qbX + aqq) - ev2dsqr39 - ev2dsqr40 + ev2dsqr36
    ri[..., 20] = ee + eqxx + qxxe + qxxqyy
    ri[..., 21] = 0.5 * (qxxqxx - qxxqyy)
    core[..., 0] = tore[nj[xx]] * ri[..., 0]
    core[..., 1] = tore[nj[xx]] * ri[..., 1]
    core[..., 2] = tore[nj[xx]] * ri[..., 2]
    core[..., 3] = tore[nj[xx]] * ri[..., 3]
    core[..., 4] = tore[ni[xx]] * ri[..., 0]
    core[..., 5] = tore[ni[xx]] * ri[..., 4]
    core[..., 6] = tore[ni[xx]] * ri[..., 10]
    core[..., 7] = tore[ni[xx]] * ri[..., 11]
    return riHH, riXH, ri, coreHH, coreXH, core


def _set_static(rij, jcall, z1, z2):
    """`_SET_kernel` with the device-cached `aintgs` (no host copies during capture)."""
    alpha = 0.5 * rij * (z1[..., :] + z2[..., :])
    beta = 0.5 * rij * (z1[..., :] - z2[..., :])
    return _aintgs_static(alpha, jcall), _bintgs_parent(beta, jcall)


def _bintgs_parent(x0, jcall):
    """`bintgs` verbatim (already free of host copies); kept local for capture safety."""
    th = torch
    x = x0.reshape(-1, 1)
    large = th.abs(x) > _B_SERIES_CUTOFF
    x_large = th.where(large, x, th.ones_like(x))
    inv_x = x_large.reciprocal()
    tx = th.exp(x_large) * inv_x
    tmx = -th.exp(-x_large) * inv_x
    large_values = []
    previous = tx + tmx
    large_values.append(previous)
    for order in range(2, 14):
        leading = (-tx if order % 2 == 0 else tx) + tmx
        previous = leading + (order - 1) * previous * inv_x
        large_values.append(previous)
    x_small = th.where(large, th.zeros_like(x), x)
    u = x_small * x_small
    coeff, odd = _b_series_tables(x.dtype, x.device)
    series = coeff[-1].expand(x.shape[0], _B_NORDER)
    for j in range(_B_SERIES_TERMS - 2, -1, -1):
        series = series * u + coeff[j]
    series = series * (1.0 + odd * (x_small - 1.0))
    return th.where(large, th.cat(large_values, dim=1), series)


def _pair_rotation_matrix_static(rot):
    device = rot.device
    first = _dev(_SP_PAIR_FIRST, device)
    second = _dev(_SP_PAIR_SECOND, device)
    U = torch.zeros((rot.shape[0], 4, 4), dtype=rot.dtype, device=device)
    U[:, 0, 0] = 1.0
    U[:, 1:, 1:] = rot
    transform = U[:, first[:, None], first[None, :]] * U[:, second[:, None], second[None, :]]
    swapped = U[:, second[:, None], first[None, :]] * U[:, first[:, None], second[None, :]]
    transform = transform + swapped * (first != second).reshape(1, -1, 1)
    return transform.transpose(1, 2)


def _local_sp_integral_matrix_static(ri):
    local = ri.new_zeros((*ri.shape[:-1], 100))
    local[..., _dev(_SP_LOCAL_OUT, ri.device)] = ri[..., _dev(_SP_LOCAL_RI, ri.device)]
    return local.view(*ri.shape[:-1], 10, 10)


def _local_xh_integral_vector_static(riXH):
    local = riXH.new_zeros((*riXH.shape[:-1], 10))
    local[..., _dev(_SP_XH_LOCAL_OUT, riXH.device)] = riXH[
        ..., _dev(_SP_XH_LOCAL_RI, riXH.device)
    ]
    return local


def _block_sandwich_static(A, W, B):
    perm = _dev(_RANK_ORDER, W.device)
    inverse = _dev(_RANK_INVERSE, W.device)

    def diagonal_blocks(M):
        Mg = M[..., perm[:, None], perm[None, :]]
        return [Mg[..., a, a].contiguous() for a in _RANK_BLOCKS]

    Ab = diagonal_blocks(A)
    Bb = Ab if B is A else diagonal_blocks(B)
    Wg = W[..., perm[:, None], perm[None, :]]
    rows = []
    for a, Aa in zip(_RANK_BLOCKS, Ab):
        row = [(Aa @ Wg[..., a, b]) @ Bj.transpose(-1, -2) for b, Bj in zip(_RANK_BLOCKS, Bb)]
        rows.append(torch.cat(row, dim=-1))
    return torch.cat(rows, dim=-2)[..., inverse[:, None], inverse[None, :]]


def _block_matvec_static(A, v):
    perm = _dev(_RANK_ORDER, v.device)
    inverse = _dev(_RANK_INVERSE, v.device)
    Ag = A[..., perm[:, None], perm[None, :]]
    vg = v[..., perm]
    out = [(Ag[..., a, a] @ vg[..., a].unsqueeze(-1)).squeeze(-1) for a in _RANK_BLOCKS]
    return torch.cat(out, dim=-1)[..., inverse]


def _rotate_sp_integrals_static(xij_xh, xij_xx, riXH, ri):
    local = _local_sp_integral_matrix_static(ri)
    local_xh = _local_xh_integral_vector_static(riXH)
    transform = _pair_rotation_matrix_static(rotate_to_bond_frame(-xij_xx))
    w = _block_sandwich_static(transform, local, transform)
    transform_xh = _pair_rotation_matrix_static(rotate_to_bond_frame(-xij_xh))
    wXH = _block_matvec_static(transform_xh, local_xh)
    return wXH, w.reshape(-1, 100)


def _w_in_bond_frame_static(tore, ni, nj, xij, riXH, ri, wHH, xh, xx, hh, npairs):
    """`w_in_bond_frame` + TETCI's s/p assembly with static class indices."""
    wXH, w = _rotate_sp_integrals_static(xij[xh], xij[xx], riXH, ri)

    e1b = torch.zeros((xij.shape[0], 4, 4), dtype=w.dtype, device=w.device)
    e2a = torch.zeros((xij.shape[0], 4, 4), dtype=w.dtype, device=w.device)
    w_ = w.view(-1, 10, 10)
    p = _dev(_SP_PAIR_FIRST, xij.device)
    q = _dev(_SP_PAIR_SECOND, xij.device)
    e1b[xh[:, None], q, p] = -tore[nj[xh], None] * wXH
    e1b[xx[:, None], q, p] = -tore[nj[xx], None] * w_[:, :, 0]
    e2a[xx[:, None], q, p] = -tore[ni[xx], None] * w_[:, 0, :]
    e1b[hh, 0, 0] = -tore[1] * wHH
    e2a[hh, 0, 0] = -tore[1] * wHH
    e2a[xh, 0, 0] = -tore[ni[xh]] * wXH[:, 0]

    wc = torch.zeros((npairs, 10, 10), dtype=w.dtype, device=w.device)
    wc[hh, 0, 0] = wHH
    wc[xh, :, 0] = wXH
    wc[xx] = w_
    return e1b, e2a, wc


def _pack_orbits(F, nho, nhy):
    return _pack_batch_same(F, nho, nhy)


def _sym_eig_trunc_static(F, nho, nhy, nocc, norb_t, eig_only=False, size=36):
    """`sym_eig_trunc` fast path for a uniform batch: int pack/unpack, no host syncs."""
    x0 = _pack_batch_same(F, nho, nhy)
    e0, v = degen_symeig.apply(x0)
    e = torch.nn.functional.pad(e0, (0, size - e0.shape[-1]))
    e = torch.where(
        torch.arange(e.shape[-1], device=e.device)[None, :] < norb_t[:, None], e, torch.zeros_like(e)
    )
    if eig_only:
        return e, v
    occupied = v[:, :, :nocc]
    t = 2.0 * torch.matmul(occupied, occupied.transpose(1, 2))
    return e, _unpack_batch_same(t, nho, nhy, size), v


# --------------------------------------------------------------------------------------
# Structure cache: everything derivable from the species pattern only.
# --------------------------------------------------------------------------------------


class _Cache:
    def __init__(self, device, species, seqm_parameters, const):
        self.device = device
        self.species = species
        self.const = const
        nmol, molsize = species.shape
        self.nmol, self.molsize = nmol, molsize

        nonblank = species > 0
        real_atoms = torch.nonzero(nonblank.reshape(-1), as_tuple=False).squeeze(1)
        n_real = real_atoms.numel()
        Z = species.reshape(-1)[real_atoms]
        self.Z = Z
        tore = const.tore
        n_charge = torch.sum(tore[species], dim=1).reshape(-1).type(torch.int64)
        nocc = n_charge // 2
        if bool(((n_charge % 2) == 1).any()):
            raise ValueError("RHF setting requires closed shell systems (even number of electrons)")
        t1 = (torch.arange(molsize, dtype=torch.int64, device=device) * (molsize + 1)).reshape((1, -1))
        t2 = (torch.arange(nmol, dtype=torch.int64, device=device) * molsize**2).reshape((-1, 1))
        maskd = (t1 + t2).reshape(-1)[real_atoms]
        self.maskd = maskd
        tri_i, tri_j = torch.triu_indices(molsize, molsize, offset=1, device=device)
        nat_per_mol = nonblank.sum(dim=1)
        valid = tri_j.unsqueeze(0) < nat_per_mol.unsqueeze(1)
        pair_mol = torch.arange(nmol, device=device, dtype=torch.int64).unsqueeze(1).expand_as(valid)[valid]
        ai = tri_i.unsqueeze(0).expand_as(valid)[valid]
        aj = tri_j.unsqueeze(0).expand_as(valid)[valid]
        # pair_outer_cutoff == 1e10 keeps every real pair of any physical structure.
        flat_i = pair_mol * molsize + ai
        flat_j = pair_mol * molsize + aj
        self.flat_i, self.flat_j = flat_i, flat_j
        inv_real_atoms = torch.empty((nmol * molsize,), device=device, dtype=torch.int64)
        inv_real_atoms[real_atoms] = torch.arange(n_real, device=device, dtype=torch.int64)
        idxi = inv_real_atoms[flat_i]
        idxj = inv_real_atoms[flat_j]
        self.idxi, self.idxj = idxi, idxj
        self.ni = Z[idxi]
        self.nj = Z[idxj]
        self.mask = flat_i * molsize + aj
        self.mask_l = flat_j * molsize + ai
        self.maskd_i = maskd[idxi]
        self.maskd_j = maskd[idxj]
        self.pair_molid = pair_mol
        self.atom_molid = (
            torch.arange(nmol, device=device, dtype=torch.int64)
            .unsqueeze(1)
            .expand(-1, molsize)
            .reshape(-1)[nonblank.reshape(-1)]
        )
        self.nHeavy = torch.sum(species > 1, dim=1)
        self.nHydro = torch.sum(species == 1, dim=1)
        self.nSuperHeavy = torch.zeros(nmol, dtype=torch.int64, device=device)
        self.nocc = nocc
        self.uniform = bool(
            torch.equal(self.nHeavy, self.nHeavy[:1].expand_as(self.nHeavy))
            and torch.equal(self.nHydro, self.nHydro[:1].expand_as(self.nHydro))
            and torch.equal(nocc, nocc[:1].expand_as(nocc))
        )
        if not self.uniform:
            raise ValueError("candidate supports batches with uniform molecule sizes")
        self.nho = 4 * int(self.nHeavy[0].item())
        self.nhy = int(self.nHydro[0].item())
        self.nocc_i = int(nocc[0].item())
        self.norb = self.nho + self.nhy
        self.norb_t = torch.full((nmol,), self.norb, dtype=torch.int64, device=device)
        self.lumo_idx = nocc.reshape(-1, 1)
        self.mss = (self.nSuperHeavy * 9 + self.nHeavy * 4 + self.nHydro * 4).to(torch.float64)

        packpar = Pack_Parameters(seqm_parameters).to(device)
        parameters, alp, chi = packpar(Z, learned_params={})
        parameters = dict(parameters)
        parameters["beta"] = build_beta_tensor(parameters, False)
        prepare_parameters(parameters, seqm_parameters["method"], Z, dtype=torch.float64, device=device)
        self.parameters = parameters
        self.alp, self.chi = alp, chi
        self.eheat_t = const.eheat[Z]

        self.zeta = get_orbital_zeta_tensor(parameters, seqm_parameters["method"], include_d=False)
        self.zeta_a = self.zeta[idxi]
        self.zeta_b = self.zeta[idxj]
        qn_int = const.qn_int
        jcall = torch.zeros_like(self.ni)
        qni = qn_int[self.ni]
        qnj = qn_int[self.nj]
        jcall[(qni == 1) & (qnj == 1)] = 2
        jcall[(qni == 2) & (qnj == 1)] = 3
        jcall[(qni == 2) & (qnj == 2)] = 4
        jcall[(qni == 3) & (qnj == 1)] = 431
        jcall[(qni == 3) & (qnj == 2)] = 5
        jcall[(qni == 3) & (qnj == 3)] = 6
        self.jcall = jcall
        if bool(torch.any(jcall == 0)):
            raise ValueError("unsupported element pair in overlap kernel")

        from seqm.seqm_functions.cal_par import sp_additive_terms

        dd, qq, rho_0, rho_1, rho_2 = sp_additive_terms(
            const, Z, parameters["zeta_s"], parameters["zeta_p"],
            parameters["g_ss"], parameters["g_pp"], parameters["g_p2"], parameters["h_sp"],
        )
        self.rho0xi = rho_0[idxi]
        self.rho0xj = rho_0[idxj]
        self.da, self.db = dd[idxi], dd[idxj]
        self.qa, self.qb = qq[idxi], qq[idxj]
        self.rho1a, self.rho1b = rho_1[idxi], rho_1[idxj]
        self.rho2a, self.rho2b = rho_2[idxi], rho_2[idxj]

        HH = (self.ni == 1) & (self.nj == 1)
        XH = (self.ni > 1) & (self.nj == 1)
        XX = (self.ni > 1) & (self.nj > 1)
        self.hh = torch.nonzero(HH, as_tuple=False).squeeze(1)
        self.xh = torch.nonzero(XH, as_tuple=False).squeeze(1)
        self.xx = torch.nonzero(XX, as_tuple=False).squeeze(1)

        nblocks = nmol * molsize * molsize
        M = torch.zeros((nblocks, 4, 4), dtype=torch.float64, device=device)
        for orb, key in enumerate(["U_ss", "U_pp", "U_pp", "U_pp"]):
            M[maskd, orb, orb] = parameters[key].to(dtype=M.dtype, device=M.device)
        self.M_template = M

        b_atom = parameters["beta"]
        beta_atoms = b_atom[:, [0, 1, 1, 1]]
        bi = beta_atoms[idxi]
        bj = beta_atoms[idxj]
        self.bsum = (bi.unsqueeze(2) + bj.unsqueeze(1)) * 0.5

        P0 = torch.zeros((nmol * molsize * molsize, 4, 4), dtype=torch.float64, device=device)
        heavy = Z > 1
        tore_z = tore[Z].to(dtype=P0.dtype, device=P0.device)
        P0[maskd[heavy], 0, 0] = tore_z[heavy] / 4.0
        P0[maskd, 1, 1] = P0[maskd, 0, 0]
        P0[maskd, 2, 2] = P0[maskd, 0, 0]
        P0[maskd, 3, 3] = P0[maskd, 0, 0]
        P0[maskd[Z == 1], 0, 0] = 1.0
        self.P0 = (
            P0.reshape(nmol, molsize, molsize, 4, 4)
            .transpose(2, 3)
            .reshape(nmol, molsize * 4, molsize * 4)
            .contiguous()
        )

        self.Eiso = elec_energy_isolated_atom(
            const,
            Z,
            uss=parameters["U_ss"],
            upp=parameters["U_pp"],
            gss=parameters["g_ss"],
            gpp=parameters["g_pp"],
            gsp=parameters["g_sp"],
            gp2=parameters["g_p2"],
            hsp=parameters["h_sp"],
        )

        self.tri_i, self.tri_j = torch.triu_indices(molsize * 4, molsize * 4, device=device)
        self.ntri = self.tri_i.numel()
        self.slots = torch.arange(_NF, device=device)
        self.eye11 = torch.eye(_NF + 1, dtype=torch.float64, device=device)
        self.emat_template = (
            (torch.eye(_NF + 1, _NF + 1, dtype=torch.float64, device=device) - 1.0)
            .expand(nmol, _NF + 1, _NF + 1)
            .tril()
            .clone()
        )

        K = torch.stack([parameters[f"Gaussian{i}_K"] for i in range(1, 3)], dim=1)
        Lg = torch.stack([parameters[f"Gaussian{i}_L"] for i in range(1, 3)], dim=1)
        Mg = torch.stack([parameters[f"Gaussian{i}_M"] for i in range(1, 3)], dim=1)
        self.Ki, self.Li, self.Mi = K[idxi], Lg[idxi], Mg[idxi]
        self.Kj, self.Lj, self.Mj = K[idxj], Lg[idxj], Mg[idxj]
        alpha_p = parameters["alpha"]
        self.alpha_i = alpha_p[idxi]
        self.alpha_j = alpha_p[idxj]
        self.XH_nuc = (((self.ni == 7) | (self.ni == 8)) & (self.nj == 1)).clone()
        self.tore_ni_nj = tore[self.ni] * tore[self.nj]
        bond = pair_bond_parameters(alp, chi, self.ni, self.nj)
        if bond is not None:
            has_bond, alpb, xfac = bond
            self.bond_has, self.bond_alpb, self.bond_xfac = has_bond, alpb, xfac
        else:
            self.bond_has = self.bond_alpb = self.bond_xfac = None

        self.W0 = torch.tensor([0], device=device)


def _make_problem(cache, prep):
    from seqm.seqm_functions.fock import prepare_two_center as _ptc

    two_center = _ptc(prep["w"], cache.maskd, cache.mask, cache.idxi, cache.idxj, cache.Z, False)
    return SCFProblem(
        M=prep["M"],
        w=prep["w"],
        W=cache.W0,
        gss=cache.parameters["g_ss"],
        gpp=cache.parameters["g_pp"],
        gsp=cache.parameters["g_sp"],
        gp2=cache.parameters["g_p2"],
        hsp=cache.parameters["h_sp"],
        nHydro=cache.nHydro,
        nHeavy=cache.nHeavy,
        nSuperHeavy=cache.nSuperHeavy,
        nOccMO=cache.nocc,
        nmol=cache.nmol,
        molsize=cache.molsize,
        maskd=cache.maskd,
        mask=cache.mask,
        atom_molid=cache.atom_molid,
        pair_molid=cache.pair_molid,
        idxi=cache.idxi,
        idxj=cache.idxj,
        zetas=cache.parameters["s_orb_exp_tail"],
        zetap=cache.parameters["p_orb_exp_tail"],
        zetad=cache.parameters["d_orb_exp_tail"],
        Z=cache.Z,
        F0SD=cache.parameters["F0SD"],
        G2SD=cache.parameters["G2SD"],
        two_center=two_center,
    )


def _prep_compute(cache, coords):
    """Geometry -> overlap -> TETCI -> block Hcore M. All static-shaped; grad-connected."""
    th = torch
    coords3 = coords.reshape(-1, 3)
    paircoord = coords3[cache.flat_j] - coords3[cache.flat_i]
    pairdist_sq = paircoord.square().sum(dim=1)
    pairdist = pairdist_sq.sqrt()
    rij = pairdist * cache.const.length_conversion_factor
    xij = paircoord / pairdist.unsqueeze(1)

    terms = _overlap_local_terms_static(rij, cache.zeta_a, cache.zeta_b, cache.jcall)
    di = diatom_overlap_rotate(terms, xij)
    mask_ov = rij <= overlap_cutoff
    di = th.where(mask_ov.view(-1, 1, 1), di, th.zeros_like(di))

    riHH, riXH, ri, coreHH, coreXH, core = _tetci_local_static(
        cache.ni, cache.nj, rij, cache.const.tore, cache.da, cache.db, cache.qa, cache.qb,
        cache.rho0xi, cache.rho0xj, cache.rho1a, cache.rho1b, cache.rho2a, cache.rho2b,
        cache.hh, cache.xh, cache.xx,
    )
    e1b, e2a, w = _w_in_bond_frame_static(
        cache.const.tore, cache.ni, cache.nj, xij, riXH, ri, riHH, cache.xh, cache.xx, cache.hh,
        rij.shape[0],
    )

    M = cache.M_template.clone()
    M.index_add_(0, cache.maskd_i, e1b)
    M.index_add_(0, cache.maskd_j, e2a)
    M[cache.mask] = di * cache.bsum

    return {
        "M": M,
        "w": w,
        "rij": rij,
        "xij": xij,
        "Hcore": reshape_Hcore(M, cache.nmol, cache.molsize, False),
    }


class _ScfBuffers:
    def __init__(self, cache, device):
        nmol, nb = cache.nmol, cache.molsize * 4
        f64 = torch.float64
        mk = lambda *shape, dtype=f64: torch.zeros(*shape, dtype=dtype, device=device)
        self.P = mk(nmol, nb, nb)
        self.Pold = mk(nmol, nb, nb)
        self.F = mk(nmol, nb, nb)
        self.Fpack = mk(nmol, cache.norb, cache.norb)
        self.FOCK = mk(nmol, _NF, nb, nb)
        self.FPPF = mk(nmol, _NF, cache.ntri)
        self.EMAT = mk(nmol, _NF + 1, _NF + 1)
        self.EVEC = mk(nmol, _NF + 1, _NF + 1)
        self.valid = torch.ones(nmol, _NF + 1, dtype=torch.bool, device=device)
        self.Le = mk(nmol, _NF + 1)
        self.Q = mk(nmol, _NF + 1, _NF + 1)
        self.e0 = mk(nmol, cache.norb)
        self.v = mk(nmol, cache.norb, cache.norb)
        self.nvalid = mk(nmol, dtype=torch.int64)
        self.diis_error = mk(nmol)
        self.err = mk(nmol)
        self.dm_err = mk(nmol)
        self.dm_element_err = mk(nmol)
        self.Eelec = mk(nmol)
        self.notconverged = torch.ones(nmol, dtype=torch.bool, device=device)
        self.diis_max = torch.full((nmol,), torch.finfo(f64).max, dtype=f64, device=device)
        self.mixv = mk(nmol, 1, 1)


def _scf_head(cache, problem, configuration, prep, bufs):
    """SCF init: P0, initial Fock, initial Eelec, state resets (parent's pre-loop code)."""
    bufs.P.copy_(cache.P0)
    bufs.nvalid.zero_()
    bufs.EMAT.copy_(cache.emat_template)
    bufs.diis_error.copy_(bufs.diis_max)
    bufs.notconverged.fill_(True)
    bufs.dm_err.fill_(1.0)
    bufs.dm_element_err.fill_(1.0)
    bufs.err.fill_(1.0)
    F0 = build_fock(problem, configuration, bufs.P)
    bufs.F.copy_(F0)
    Eelec0 = elec_energy(bufs.P, F0, prep["Hcore"])
    bufs.Eelec.copy_(Eelec0)


def _scf_frag_a(cache, bufs, i):
    """DIIS bookkeeping of iteration i (parent scf_forward2, mask-free static shapes)."""
    cFock = min(i + 1, _NF)
    counter = i % _NF
    bufs.nvalid.add_(1).clamp_(max=_NF)
    bufs.FOCK[:, counter].copy_(bufs.F)
    FP = torch.bmm(bufs.F, bufs.P)
    C_packed = FP[:, cache.tri_i, cache.tri_j] - FP[:, cache.tri_j, cache.tri_i]
    bufs.FPPF[:, counter, :].copy_(C_packed)
    bufs.diis_error.copy_(torch.amax(C_packed.abs(), dim=1))
    prod = torch.bmm(
        bufs.FPPF[:, counter : counter + 1, :], bufs.FPPF[:, :cFock, :].transpose(1, 2)
    )
    bufs.EMAT[:, counter, :cFock].copy_(prod[:, 0, :])
    bufs.EMAT[:, :cFock, counter].copy_(prod[:, 0, :])
    if cFock < 2:
        return False
    valid = (counter - cache.slots) % _NF < bufs.nvalid[:, None]
    valid = torch.cat((valid, valid.new_ones(valid.shape[0], 1)), dim=1)
    bufs.valid.copy_(valid)
    bufs.EVEC.copy_(bufs.EMAT)
    denom = bufs.EVEC[:, counter, counter].clamp(_CLAMP_EPS)
    bufs.EVEC[:, :_NF, :_NF] /= denom.view(-1, 1, 1)
    bufs.EVEC.copy_(
        torch.where(bufs.valid[:, :, None] & bufs.valid[:, None, :], bufs.EVEC, cache.eye11)
    )
    return True


def _scf_diis_eigh(bufs):
    torch.linalg.eigh(bufs.EVEC, out=(bufs.Le, bufs.Q))


def _scf_frag_b(cache, bufs, i):
    """Pulay coefficients + mixed Fock + its packed view (parent order)."""
    cFock = min(i + 1, _NF)
    counter = i % _NF
    mix = _ALPHA_DIRECT * (bufs.nvalid < 2).to(bufs.P.dtype)
    if cFock >= 2:
        absvals = bufs.Le.abs()
        cond = torch.amax(absvals, dim=-1) / torch.amin(absvals, dim=-1)
        bufs.nvalid.mul_((cond <= DIIS_RESET_COND).to(torch.int64))
        valid_eigs = absvals > _EVAL_EPS
        inv_eig = torch.where(valid_eigs, bufs.Le.reciprocal(), torch.zeros_like(bufs.Le))
        coeff = -torch.einsum("bki,bi,bi->bk", bufs.Q[:, :cFock, :], inv_eig, bufs.Q[:, -1, :])
        coeff = torch.where(
            (mix > 0)[:, None],
            (cache.slots[:cFock] == counter).to(bufs.P.dtype),
            coeff * bufs.valid[:, :cFock].to(bufs.P.dtype),
        )
        F_new = torch.sum(bufs.FOCK[:, :cFock] * coeff[:, :, None, None], dim=1)
        bufs.F.copy_(F_new)
    bufs.mixv.copy_(mix.view(-1, 1, 1))
    bufs.Fpack.copy_(_pack_batch_same(bufs.F, cache.nho, cache.nhy))


def _scf_frag_c(cache, problem, configuration, prep, bufs, i):
    """Density update from the eigensolve, Fock rebuild, energy and convergence measure."""
    e0, v = bufs.e0, bufs.v
    e = torch.nn.functional.pad(e0, (0, cache.molsize * 4 - cache.norb))
    e = torch.where(
        torch.arange(e.shape[-1], device=e.device)[None, :] < cache.norb_t[:, None],
        e,
        torch.zeros_like(e),
    )
    occupied = v[:, :, : cache.nocc_i]
    t = 2.0 * torch.matmul(occupied, occupied.transpose(1, 2))
    Pnew = _unpack_batch_same(t, cache.nho, cache.nhy, cache.molsize * 4)
    bufs.Pold.copy_(bufs.P)
    P_tmp = bufs.mixv * bufs.P + (1.0 - bufs.mixv) * Pnew
    bufs.P.copy_(P_tmp)
    F_rebuilt = build_fock(problem, configuration, bufs.P)
    bufs.F.copy_(F_rebuilt)
    Eelec_new = elec_energy(bufs.P, F_rebuilt, prep["Hcore"])
    eps = configuration.eps
    bufs.err.copy_(Eelec_new - bufs.Eelec)
    bad = bufs.err.abs() > eps
    diis_bad = bufs.diis_error > CONVERGENCE_DIIS_FACTOR * eps
    dP = bufs.P - bufs.Pold
    bufs.dm_err.copy_(torch.linalg.vector_norm(dP, dim=(1, 2)) / cache.mss)
    bufs.dm_element_err.copy_(torch.amax(dP.abs(), dim=(1, 2)))
    dm_bad = bufs.dm_err > eps * CONVERGENCE_DM_ERROR_FACTOR
    dm_elem_bad = bufs.dm_element_err > eps * CONVERGENCE_DM_ELEMENT_FACTOR
    bufs.notconverged.copy_(bad | diis_bad | dm_bad | dm_elem_bad)
    bufs.Eelec.copy_(Eelec_new)


def _scf_iter_eager(cache, problem, configuration, prep, bufs, i):
    if _scf_frag_a(cache, bufs, i):
        _scf_diis_eigh(bufs)
    _scf_frag_b(cache, bufs, i)
    torch.linalg.eigh(bufs.Fpack, UPLO="U", out=(bufs.e0, bufs.v))
    _scf_frag_c(cache, problem, configuration, prep, bufs, i)


def _scf_iter_body(cache, problem, configuration, prep, bufs, i):
    """One whole DIIS iteration including both eigh calls (for single-graph capture)."""
    if _scf_frag_a(cache, bufs, i):
        _scf_diis_eigh(bufs)
    _scf_frag_b(cache, bufs, i)
    torch.linalg.eigh(bufs.Fpack, UPLO="U", out=(bufs.e0, bufs.v))
    _scf_frag_c(cache, problem, configuration, prep, bufs, i)


def _gaussian_core_core_static(cache, rija):
    def terms(K, L, M, r):
        d = r[:, None] - M
        return (K * torch.exp(-L * d * d)).sum(dim=1)

    total = terms(cache.Ki, cache.Li, cache.Mi, rija) + terms(cache.Kj, cache.Lj, cache.Mj, rija)
    if cache.bond_has is not None:
        total = total * (cache.bond_xfac <= 1e-4)
    return total


def _pair_nuclear_energy_static(cache, rij, gam):
    rija = rij * a0
    t1 = cache.tore_ni_nj * gam
    tmp = torch.exp(-cache.alpha_i * rija)
    t2 = torch.where(cache.XH_nuc, tmp * rija, tmp)
    t3 = torch.exp(-cache.alpha_j * rija)
    scale = 1.0 + t2 + t3
    if cache.bond_has is not None:
        scale = torch.where(
            cache.bond_has, 1.0 + 2.0 * cache.bond_xfac * torch.exp(-cache.bond_alpb * rija), scale
        )
    t4 = cache.tore_ni_nj / rija
    return t1 * scale + t4 * _gaussian_core_core_static(cache, rija)


def _final_energy(cache, problem, configuration, prep, bufs):
    """Post-SCF energy terms and heat of formation; grad-connected, no eigensolve."""
    P = bufs.P
    F_final = build_fock(problem, configuration, P)
    Hcore = prep["Hcore"]
    gam = prep["w"][..., 0, 0]
    EnucAB = _pair_nuclear_energy_static(cache, prep["rij"], gam)
    Eelec = elec_energy(P, F_final, Hcore)
    Etot, Enuc = total_energy(cache.nmol, cache.pair_molid, EnucAB, Eelec)
    Eexcited = torch.zeros(cache.nmol, dtype=Eelec.dtype, device=Eelec.device)
    Etot = Etot + Eexcited
    Etot = Etot + torch.zeros_like(Etot)  # dispersion_energy == 0 for PM3 without correction
    Eiso = cache.Eiso.to(dtype=Etot.dtype, device=Etot.device)
    Eiso_sum = torch.zeros_like(Etot)
    Eiso_sum.index_add_(0, cache.atom_molid, Eiso)
    eheat_sum = torch.zeros_like(Etot)
    eheat_sum.index_add_(0, cache.atom_molid, cache.eheat_t.to(dtype=Etot.dtype, device=Etot.device))
    Hf = Etot - Eiso_sum + eheat_sum
    L = Hf.sum()
    with torch.no_grad():
        q = P.diagonal(dim1=1, dim2=2).reshape(cache.nmol, cache.molsize, 4).sum(dim=2)
    return {
        "L": L,
        "Etot": Etot,
        "Hf": Hf,
        "Eelec": Eelec,
        "Enuc": Enuc,
        "Eiso_sum": Eiso_sum,
        "F": F_final,
        "q": q,
    }


def _final_orbitals(cache, out, bufs):
    """Final orbital analysis (parent final_orbital_analysis), eager with static outputs."""
    e, v = _sym_eig_trunc_static(
        out["F"],
        cache.nho,
        cache.nhy,
        cache.nocc_i,
        cache.norb_t,
        eig_only=True,
        size=cache.molsize * 4,
    )
    e_gap = (e.gather(1, cache.lumo_idx) - e.gather(1, cache.lumo_idx - 1)).reshape(-1)
    out["e"] = e
    out["e_gap"] = e_gap
    out["v"] = v
    return out


def _final_compute(cache, problem, configuration, prep, bufs):
    out = _final_energy(cache, problem, configuration, prep, bufs)
    return _final_orbitals(cache, out, bufs)


# --------------------------------------------------------------------------------------
# Graphed runner: capture per stage with graceful eager fallbacks.
# --------------------------------------------------------------------------------------


def _scf_frag_a_needed(i):
    return min(i + 1, _NF) >= 2


class _GraphedRunner:
    """Owns the static buffers, the captured graphs and the per-call fast/eager dispatch."""

    def __init__(self, device, species, coords0, seqm_parameters, const):
        self.device = device
        self.seqm_parameters = seqm_parameters
        self.cache = _Cache(device, species.contiguous(), seqm_parameters, const)
        self.species_in = species.detach().clone()
        self.bufs = _ScfBuffers(self.cache, device)
        self.coords_in = coords0.detach().clone().contiguous()
        self.coords_leaf = torch.zeros_like(self.coords_in)
        self.coords_leaf.requires_grad_(True)
        eps = torch.as_tensor(seqm_parameters["scf_eps"], dtype=torch.float64, device=device)
        self.configuration = normalize_scf_configuration(
            False,
            tuple(seqm_parameters.get("sp2", (False, 1e-5))),
            tuple(seqm_parameters.get("scf_converger", (2, 0.0))),
            eps,
            torch.as_tensor(
                seqm_parameters.get("scf_backward_eps", seqm_parameters["scf_eps"]),
                dtype=torch.float64,
                device=device,
            ),
            True,
        )
        self.graphs = []
        self.mode = {"prep": False, "scf": False, "final": False, "bwd": False}
        self.iter_plan = []
        self.frag_iters = 0
        self.stats = {"fast_runs": 0, "eager_runs": 0, "tail_iters": 0, "captures_failed": []}
        self.g_prep = self.g_head = self.g_final = self.g_bwd = None
        self.prep_static = None
        self.problem_static = None
        self.out_static = None
        self.grad_static = None
        self.L_static = None
        self.captured = False

    # -- resource registration ---------------------------------------------------------
    def register(self, resources):
        runner = self

        def cleanup():
            for g in list(runner.graphs):
                try:
                    g.reset()
                except Exception:
                    pass
            runner.graphs = []
            runner.mode = {k: False for k in runner.mode}
            if torch.cuda.is_available():
                torch.cuda.synchronize()

        resources.register(cleanup, label="pyseqm_static_graphs")

    # -- pipeline pieces ----------------------------------------------------------------
    def _prep_grad(self):
        return _prep_compute(self.cache, self.coords_leaf)

    def _problem_for(self, prep):
        return _make_problem(self.cache, prep)

    def _final_grad(self, prep, problem):
        return _final_compute(self.cache, problem, self.configuration, prep, self.bufs)

    def _bwd(self, L):
        (g,) = torch.autograd.grad(L, (self.coords_leaf,))
        return -g

    def _scf_eager_loop(self, prep, problem):
        i = 0
        while i <= MAX_ITER and bool(self.bufs.notconverged.any().item()):
            _scf_iter_eager(self.cache, problem, self.configuration, prep, self.bufs, i)
            i += 1
        return i

    # -- eager whole pipeline -----------------------------------------------------------
    def run_eager(self):
        with torch.no_grad():
            self.coords_leaf.copy_(self.coords_in)
        prep = self._prep_grad()
        problem = self._problem_for(prep)
        with torch.no_grad():
            _scf_head(self.cache, problem, self.configuration, prep, self.bufs)
            self._scf_eager_loop(prep, problem)
        out = self._final_grad(prep, problem)
        out["force"] = self._bwd(out["L"])
        self.stats["eager_runs"] += 1
        return out

    # -- capture ------------------------------------------------------------------------
    def _capture(self, fn, label):
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(graph):
                fn()
            torch.cuda.synchronize()
        except Exception as exc:  # capture failed: this stage stays eager
            torch.cuda.synchronize()
            self.stats["captures_failed"].append(f"{label}: {type(exc).__name__}: {exc}")
            try:
                graph.reset()
            except Exception:
                pass
            return None
        self.graphs.append(graph)
        return graph

    def capture_all(self):
        if not torch.cuda.is_available():
            return False
        cache, bufs, cfg = self.cache, self.bufs, self.configuration
        holder = {}

        # warm the eager path on a side stream so lazy inits stay out of captures
        torch.cuda.synchronize()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):
                self.run_eager()
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()

        # stage 1: prep (grad-recorded); its pool outputs feed every later stage
        def prep_fn():
            holder["prep"] = self._prep_grad()
            holder["problem"] = self._problem_for(holder["prep"])

        self.g_prep = self._capture(prep_fn, "prep")
        self.mode["prep"] = self.g_prep is not None
        self.prep_static = holder.get("prep")
        self.problem_static = holder.get("problem")
        if not self.mode["prep"]:
            return False

        # stage 2: scf head + per-iteration fragments (no grad); the capture executions
        # themselves advance the SCF state exactly like a real run.
        def head_fn():
            with torch.no_grad():
                _scf_head(cache, holder["problem"], cfg, holder["prep"], bufs)

        self.g_head = self._capture(head_fn, "scf_head")
        ok = self.g_head is not None
        self.iter_plan = []

        def a_fn(idx):
            def fn():
                with torch.no_grad():
                    _scf_frag_a(cache, bufs, idx)
            return fn

        def b_fn(idx):
            def fn():
                with torch.no_grad():
                    _scf_frag_b(cache, bufs, idx)
            return fn

        def c_fn(idx):
            def fn():
                with torch.no_grad():
                    _scf_frag_c(cache, holder["problem"], cfg, holder["prep"], bufs, idx)
            return fn

        # NOTE: a whole-iteration capture (eigh inside the graph) was probed and fails on
        # this stack (cusolver's batched syevd performs an internal device sync during
        # capture), so every iteration is captured as its three eigh-free fragments with
        # the two batched eigh calls running eagerly between replays.
        for i in range(2 * _NF):
            if not ok:
                break
            ga = self._capture(a_fn(i), f"scf_frag_a_{i}")
            if ga is None:
                ok = False
                break
            if _scf_frag_a_needed(i):
                try:
                    _scf_diis_eigh(bufs)
                except Exception as exc:
                    self.stats["captures_failed"].append(f"diis_eigh_{i}: {exc}")
                    ok = False
                    break
            gb = self._capture(b_fn(i), f"scf_frag_b_{i}")
            if gb is None:
                ok = False
                break
            try:
                torch.linalg.eigh(bufs.Fpack, UPLO="U", out=(bufs.e0, bufs.v))
            except Exception as exc:
                self.stats["captures_failed"].append(f"f_eigh_{i}: {exc}")
                ok = False
                break
            gc_ = self._capture(c_fn(i), f"scf_frag_c_{i}")
            if gc_ is None:
                ok = False
                break
            self.iter_plan.append(("frag", ga, gb, gc_))
        self.mode["scf"] = ok
        self.frag_iters = len(self.iter_plan)

        # stage 3: final energy (grad-recorded, no eigensolve inside the capture)
        self.g_final = None
        self.out_static = None
        self.L_static = None
        if self.mode["scf"]:
            def final_fn():
                holder["out"] = _final_energy(
                    self.cache, holder["problem"], self.configuration, holder["prep"], self.bufs
                )

            self.g_final = self._capture(final_fn, "final")
            self.mode["final"] = self.g_final is not None
            self.out_static = holder.get("out")
            self.L_static = self.out_static.get("L") if self.out_static else None

        # stage 4: captured backward
        self.g_bwd = None
        self.grad_static = None
        if self.mode["final"]:
            def bwd_fn():
                holder["grad"] = torch.autograd.grad(self.L_static, (self.coords_leaf,))[0]

            self.g_bwd = self._capture(bwd_fn, "backward")
            self.mode["bwd"] = self.g_bwd is not None
            self.grad_static = holder.get("grad")
        self.captured = True
        return True

    # -- per-call dispatch ----------------------------------------------------------------
    def run(self, species, coords):
        if (
            species.shape != self.species_in.shape
            or coords.shape != self.coords_in.shape
            or coords.dtype != torch.float64
            or not coords.is_cuda
            or species.dtype != torch.int64
        ):
            return self._foreign_input(species, coords)
        with torch.no_grad():
            self.coords_in.copy_(coords)
        ready = self.mode["prep"] and self.mode["scf"]
        if ready and bool(torch.equal(species, self.species_in)):
            return self._run_fast(coords)
        return self._foreign_input(species, coords)

    def _foreign_input(self, species, coords):
        if (
            torch.is_tensor(species)
            and species.shape == self.species_in.shape
            and species.dtype == torch.int64
            and bool(torch.equal(species, self.species_in))
        ):
            # same species: plain eager run on the existing static structures
            with torch.no_grad():
                self.coords_in.copy_(coords)
            return self.run_eager()["Etot"]
        # unseen species signature: the captured graphs are invalid, retire them.
        self.mode = {k: False for k in self.mode}
        try:
            self.cache = _Cache(self.device, species.contiguous(), self.seqm_parameters, self.cache.const)
            self.species_in = species.detach().clone()
            self.bufs = _ScfBuffers(self.cache, self.device)
            self.coords_in = torch.zeros_like(coords, dtype=torch.float64, device=self.device).contiguous()
            self.coords_leaf = torch.zeros_like(self.coords_in)
            self.coords_leaf.requires_grad_(True)
        except Exception:
            pass
        with torch.no_grad():
            self.coords_leaf.copy_(coords)
        return self.run_eager()["Etot"]

    def _run_fast(self, coords):
        self.stats["fast_runs"] += 1
        cache, bufs, cfg = self.cache, self.bufs, self.configuration
        with torch.no_grad():
            self.coords_leaf.copy_(coords)
        self.g_prep.replay()
        prep, problem = self.prep_static, self.problem_static
        with torch.no_grad():
            self.g_head.replay()
            i = 0
            n = self.frag_iters
            while i < n:
                kind, g1, g2, g3 = self.iter_plan[i]
                if kind == "whole":
                    g1.replay()
                else:
                    g1.replay()
                    if _scf_frag_a_needed(i):
                        _scf_diis_eigh(bufs)
                    g2.replay()
                    torch.linalg.eigh(bufs.Fpack, UPLO="U", out=(bufs.e0, bufs.v))
                    g3.replay()
                i += 1
                # per-iteration convergence probe after a small grace period: the GPU is
                # the bottleneck (~1 ms/iter), so the sync costs ~launch latency while
                # skipping up to 9 fixed-point iterations of real GPU work.
                if i >= 6 and not bool(bufs.notconverged.any().item()):
                    break
            while bool(bufs.notconverged.any().item()) and i <= MAX_ITER:
                _scf_iter_eager(cache, problem, cfg, prep, bufs, i)
                i += 1
                self.stats["tail_iters"] += 1
        if self.mode["final"]:
            self.g_final.replay()
            out = self.out_static
            _final_orbitals(cache, out, bufs)
        else:
            out = _final_energy(cache, problem, cfg, prep, bufs)
            _final_orbitals(cache, out, bufs)
        if self.mode["final"] and self.mode["bwd"]:
            self.g_bwd.replay()
            out["force"] = -self.grad_static
        else:
            out["force"] = self._bwd(out["L"])
        return out["Etot"]

        return out["Etot"]


# --------------------------------------------------------------------------------------
# build(context): install the replacement for the PyseqmScfRunner module call.
# --------------------------------------------------------------------------------------

_STATE = {"runner": None, "log": []}


def _discover_runner_call(context):
    decl = context.get("replacement_calls")
    if decl:
        return [str(c) for c in decl]
    targets = context.get("targets")
    found = []
    if isinstance(targets, dict):
        for call_id, spec in targets.items():
            text = str(spec)
            if "PyseqmScfRunner" in text or (isinstance(spec, dict) and spec.get("target") == "runner"):
                found.append(str(call_id))
    if not found:
        found = ["5e0bbc9c3377ef63420b4cfa"]
    return found


def build(context):
    device_str = context.get("device", "cuda:0")
    device = torch.device(device_str)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("candidate requires CUDA")
    models = context.get("models") or {}
    runner = models.get("runner") if isinstance(models, dict) else None
    if runner is None:
        raise RuntimeError("runner model not available in context['models']")

    # The runner may be the source wrapper or a generated variant; read what exists and
    # fall back to the frozen workload configuration for the rest.
    const = getattr(runner, "consts", None) or getattr(runner, "const", None)
    if const is None:
        const = Constants().to(device)
    method = "PM3"
    scf_eps = 1e-6
    es = getattr(runner, "es", None)
    if es is not None:
        try:
            energy = es.conservative_force.energy
            method = str(getattr(energy, "method", method))
            eps_t = energy.hamiltonian.eps.detach().reshape(-1)[0]
            scf_eps = float(eps_t.item())
        except Exception:
            pass
    seqm_parameters = {
        "method": method,
        "elements": [0, 1, 6, 7, 8],
        "learned": [],
        "parameter_file_dir": str(_PYSEQM_ROOT / "seqm/params") + "/",
        "pair_outer_cutoff": 1e10,
        "eig": True,
        "scf_eps": scf_eps,
        "scf_converger": [2, 0.0],
        "sp2": [False, 1e-5],
        "scf_backward": 0,
    }

    call_ids = _discover_runner_call(context)
    targets = context.get("replacement_targets")
    if targets:
        for cid in call_ids:
            spec = targets.get(cid)
            if spec is None:
                raise RuntimeError(f"declared call {cid} missing from replacement_targets")
            text = str(spec)
            if "PyseqmScfRunner" not in text and "runner" not in text:
                raise RuntimeError(f"declared call {cid} is not the PyseqmScfRunner site: {text}")

    # First-call capture; the very first invocation runs the pipeline eagerly and then
    # records the graphs, so both the warmup result and later replays are exact.
    probe_species = None
    probe_coords = None
    state = context.get("state") or {}
    if isinstance(state, dict):
        probe_species = state.get("species")
        probe_coords = state.get("coords")
    if probe_species is None or probe_coords is None:
        # fall back to constructing the frozen workload batch for capture warm-up only
        batch_size = 64
        species = torch.tensor(
            [[8, 6, 6, 1, 1, 1, 1, 1, 1]] * batch_size, dtype=torch.int64, device=device
        )
        base_coord = torch.tensor(
            [
                [2.05, 1.32, 0.00], [0.00, 0.00, 0.00], [1.52, 0.00, 0.00],
                [-0.36, 1.02, 0.00], [-0.36, -0.51, 0.89], [-0.36, -0.51, -0.89],
                [1.88, -0.51, 0.89], [1.88, -0.51, -0.89], [2.99, 1.32, 0.00],
            ],
            dtype=torch.float64,
            device=device,
        )
        g = torch.Generator(device="cpu").manual_seed(700)
        noise = torch.randn((batch_size, 9, 3), generator=g, dtype=torch.float64).to(device) * 0.05
        probe_coords = (base_coord.unsqueeze(0) + noise).contiguous()
        probe_species = species

    graphed = _GraphedRunner(device, probe_species, probe_coords, seqm_parameters, const)

    def replacement(species, coords):
        if _STATE["runner"] is None:
            _STATE["runner"] = graphed
            graphed.register(context["resources"])
            try:
                graphed.capture_all()
            except Exception as exc:
                _STATE["log"].append(f"capture_all failed: {exc}")
                graphed.mode = {k: False for k in graphed.mode}
        return graphed.run(species, coords)

    return {cid: replacement for cid in call_ids}
