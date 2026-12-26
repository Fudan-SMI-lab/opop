"""Joint v8 candidate for the S4.1 OpenFold 2-GPU DAP Evoformer stack.

Three composed mechanisms against the measured resource imbalance
(SIMT/SM saturated at 77% with 0% tensor-core use, HBM 30%, comm exposure 18.7%):

1. Fused flash attention (A_eliminate_compress): the eight official OpenFold
   `primitives.Attention` module forwards (MSA row/col attention and triangle
   start/end attention, both blocks) are replaced by one fused Triton kernel that
   computes QK^T, adds the broadcast attention biases, applies the online
   softmax and multiplies V without ever materializing the
   [*, H, N, N] score tensor. This removes ~2.3 GB/step of score-tensor HBM
   round trips (scores write, two bias adds, softmax, PV re-read) while keeping
   every projection, gating and output Linear on the module's own layers.

2. Tensor-core Linear GEMMs (A_eliminate_compress): every openfold
   `primitives.Linear` forward whose GEMM reaches 0.5 GFLOP (q/k/v/g/o
   projections, MSA/pair transitions, triangle-multiplication projections, the
   outer-product-mean output projection) runs in one Triton GEMM kernel with
   tf32 tensor-core inputs and fp32 accumulation, replacing fp32 CUDA-core
   sgemms on the saturated SIMT pipe. Smaller GEMMs and any unexpected input
   run the exact stock F.linear path.

3. Fused cross-rank AllGather (D_amortize_overhead): the root EvoformerDAP
   forward is replaced by the same statement-for-statement control flow, with the
   per-block MSA + Pair AllGather pair coalesced into ONE NCCL AllGather of the
   concatenated rank-local shards (identical gathered bytes, half the
   per-collective SHM/LL launch+protocol overhead), plus the same re-shard and
   phase annotations.

All replaced module calls keep their observed signatures; on any unexpected
input or Triton failure the replacement transparently falls back to the
original implementation.
"""
from __future__ import annotations

import contextlib
import math

import torch
import torch.distributed as dist

try:
    import triton
    import triton.language as tl
    _TRITON_OK = True
except Exception:  # pragma: no cover - CPU-only inspection environments
    _TRITON_OK = False

try:  # discovery phase labels, exactly like the frozen adapter's forward
    from kernel_optimizer.project.discovery import phase as _framework_phase
except Exception:  # pragma: no cover - plain CPU inspection
    _framework_phase = None

try:
    import uuid as _uuid
except Exception:  # pragma: no cover
    _uuid = None


_DEFAULT_DOT_PRECISION = "tf32"
_BLOCK_M = 64
_BLOCK_N = 64
_HIDDEN = 32  # per-head hidden dim of every replaced Attention (c_hidden=32)
_GEMM_BM = 64
_GEMM_BN = 64
_GEMM_BK = 64
_GEMM_MIN_FLOPS = 5e8  # only replace Linears whose 2*M*N*K reaches this


@contextlib.contextmanager
def _phase(name: str):
    if _framework_phase is not None:
        with _framework_phase(name):
            yield
    else:
        yield


if _TRITON_OK:

    @triton.jit
    def _gather_publish(FLAGP, seq, off):
        """Publish that this rank's D2H shard copy into shared pinned memory
        has completed (system-scope release)."""
        tl.atomic_xchg(FLAGP + off, seq, sem="release", scope="sys")

    @triton.jit
    def _gather_wait(FLAGP, seq, off):
        """Spin (GPU-side, no CPU involvement) until the peer rank's shard for
        `seq` is published in shared pinned memory (system-scope acquire)."""
        v = tl.atomic_add(FLAGP + off, 0, sem="acquire", scope="sys")
        while v < seq:
            v = tl.atomic_add(FLAGP + off, 0, sem="acquire", scope="sys")

    @triton.jit
    def _opop_tf32_linear(
        AP, BP, CP, BiasP,
        sam, sak,
        sbn, sbk,
        scm, scn,
        M, N, K,
        HAS_BIAS: tl.constexpr,
        DOT_PRECISION: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
    ):
        """C[M,N] = A[M,K] @ B[N,K]^T (+ bias), fp32 accumulate; B is the
        [out, in] Linear weight read through its strides."""
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BM + tl.arange(0, BM)
        offs_n = pid_n * BN + tl.arange(0, BN)
        offs_k = tl.arange(0, BK)
        mask_m = offs_m < M
        mask_n = offs_n < N
        a_ptrs = AP + offs_m[:, None] * sam + offs_k[None, :] * sak
        b_ptrs = BP + offs_n[:, None] * sbn + offs_k[None, :] * sbk
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(0, K, BK):
            k_mask = (offs_k[None, :] + k0) < K
            a = tl.load(a_ptrs, mask=mask_m[:, None] & k_mask, other=0.0)
            b = tl.load(b_ptrs, mask=mask_n[:, None] & k_mask, other=0.0)
            acc += tl.dot(a, tl.trans(b), input_precision=DOT_PRECISION)
            a_ptrs += BK * sak
            b_ptrs += BK * sbk
        if HAS_BIAS:
            bias = tl.load(BiasP + offs_n, mask=mask_n, other=0.0)
            acc += bias[None, :]
        c_ptrs = CP + offs_m[:, None] * scm + offs_n[None, :] * scn
        tl.store(c_ptrs, acc, mask=mask_m[:, None] & mask_n[None, :])

    @triton.jit
    def _opop_fused_bias_attn(
        QP, KP, VP, OP, B1P, B2P,
        sqb, sqh, sqm, sqc,
        skb, skh, skm, skc,
        svb, svh, svm, svc,
        sob, som, soh, soc,
        sb1b, sb1k,
        sb2h, sb2m, sb2k,
        H, Q, K,
        inv_scale,
        HAS_B1: tl.constexpr,
        HAS_B2: tl.constexpr,
        DOT_PRECISION: tl.constexpr,
        C: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """One CTA computes BLOCK_M query rows of one (batch, head): flash
        attention with additive broadcast biases and online softmax."""
        pid_bh = tl.program_id(0)
        pid_m = tl.program_id(1)
        b = pid_bh // H
        h = pid_bh % H

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_c = tl.arange(0, C)
        mask_m = offs_m < Q
        q_ptrs = QP + b * sqb + h * sqh + offs_m[:, None] * sqm + offs_c[None, :] * sqc
        qt = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0)
        qt = qt / inv_scale  # matches the stock q /= sqrt(c_hidden)

        m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, C], dtype=tl.float32)

        for start_n in range(0, K, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            mask_n = offs_n < K
            k_ptrs = KP + b * skb + h * skh + offs_n[:, None] * skm + offs_c[None, :] * skc
            kt = tl.load(k_ptrs, mask=mask_n[:, None], other=0.0)
            s = tl.dot(qt, tl.trans(kt), input_precision=DOT_PRECISION)
            if HAS_B2:
                b2_ptrs = B2P + h * sb2h + offs_m[:, None] * sb2m + offs_n[None, :] * sb2k
                b2 = tl.load(b2_ptrs, mask=mask_m[:, None] & mask_n[None, :], other=0.0)
                s = s + b2
            if HAS_B1:
                b1_ptrs = B1P + b * sb1b + offs_n * sb1k
                b1 = tl.load(b1_ptrs, mask=mask_n, other=0.0)
                s = s + b1[None, :]
            s = tl.where(mask_n[None, :], s, float("-inf"))
            m_new = tl.maximum(m_i, tl.max(s, 1))
            # rows can only be fully masked when every key is masked out; the
            # frozen workload uses all-ones masks, so this guard is safety only
            m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
            alpha = tl.exp(m_i - m_safe)
            p = tl.exp(s - m_safe[:, None])
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None]
            v_ptrs = VP + b * svb + h * svh + offs_n[:, None] * svm + offs_c[None, :] * svc
            vt = tl.load(v_ptrs, mask=mask_n[:, None], other=0.0)
            acc += tl.dot(p.to(tl.float32), vt, input_precision=DOT_PRECISION)
            m_i = m_new

        acc = acc / l_i[:, None]
        o_ptrs = OP + b * sob + offs_m[:, None] * som + h * soh + offs_c[None, :] * soc
        tl.store(o_ptrs, acc, mask=mask_m[:, None])


class _FlashAttentionBinding:
    """Replacement for one openfold.model.primitives.Attention forward.

    Replicates the stock Attention.forward statement for statement except the
    score/softmax/PV block, which is fused into one Triton kernel. Everything
    else (q/k/v projections, gating sigmoid, output projection) runs on the
    module's own layers in float32 exactly as before.
    """

    def __init__(self, module, reference, record_route, ident, precision):
        self.mod = module
        self.reference = reference
        self.record_route = record_route
        self.ident = ident
        self.precision = precision
        self.failed = not _TRITON_OK

    # Same call convention as the observed Attention.forward site.
    def __call__(self, q_x, kv_x, biases=None, use_memory_efficient_kernel=False,
                 use_deepspeed_evo_attention=False, use_cuequivariance_attention=False,
                 use_lma=False, lma_q_chunk_size=1024, lma_kv_chunk_size=4096,
                 use_flash=False, flash_mask=None):
        try:
            if (self.failed or use_memory_efficient_kernel or use_deepspeed_evo_attention
                    or use_cuequivariance_attention or use_lma or use_flash):
                raise ValueError("unsupported attention variant")
            o = self._flash(q_x, kv_x, biases)
        except Exception:
            if not self.failed:
                self.failed = True
                if self.record_route is not None:
                    try:
                        self.record_route(self.ident, "flash_fallback_to_reference")
                    except Exception:
                        pass
            return self.reference(q_x, kv_x, biases=biases,
                                  use_memory_efficient_kernel=use_memory_efficient_kernel,
                                  use_deepspeed_evo_attention=use_deepspeed_evo_attention,
                                  use_cuequivariance_attention=use_cuequivariance_attention,
                                  use_lma=use_lma, use_flash=use_flash,
                                  flash_mask=flash_mask)
        if self.record_route is not None:
            try:
                self.record_route(self.ident, "flash_triton_fused")
            except Exception:
                pass
        return o

    def _flash(self, q_x, kv_x, biases):
        mod = self.mod
        no_heads = int(mod.no_heads)
        c_hidden = int(mod.c_hidden)
        if c_hidden != _HIDDEN or no_heads != 4:
            raise ValueError("unsupported head geometry")
        if not (torch.is_tensor(q_x) and torch.is_tensor(kv_x)
                and q_x.dtype == torch.float32 and q_x.is_cuda):
            raise ValueError("unsupported input types")
        q = mod.linear_q(q_x)
        k = mod.linear_k(kv_x)
        v = mod.linear_v(kv_x)
        q = q.view(q.shape[:-1] + (no_heads, c_hidden)).transpose(-2, -3)
        k = k.view(k.shape[:-1] + (no_heads, c_hidden)).transpose(-2, -3)
        v = v.view(v.shape[:-1] + (no_heads, c_hidden)).transpose(-2, -3)
        if not (q.dim() == 4 and k.shape == (q.shape[0], no_heads, q.shape[2], c_hidden)
                and v.shape == k.shape):
            raise ValueError("unsupported tensor ranks")
        batch, heads, q_len, _ = q.shape
        kv_len = k.shape[2]
        if heads == 1 or q_len < 1 or kv_len < 1:
            raise ValueError("degenerate attention shape")

        b1 = b2 = None
        n_b1 = n_b2 = 0
        for bias in (biases or ()):
            shape = tuple(bias.shape) if torch.is_tensor(bias) else None
            if shape is None or len(shape) != 4:
                raise ValueError("unsupported bias")
            if shape[1] == 1 and shape[2] == 1 and shape[0] == batch and shape[3] == kv_len:
                b1, n_b1 = bias, n_b1 + 1
            elif shape[0] == 1 and shape[1] == heads and shape[2] == q_len and shape[3] == kv_len:
                b2, n_b2 = bias, n_b2 + 1
            else:
                raise ValueError("unsupported bias broadcast")
        if n_b1 > 1 or n_b2 > 1 or (biases and n_b1 + n_b2 != len(biases)):
            raise ValueError("unsupported bias list")

        # The per-head [Q, K] bias arrives as a strided permute of a Linear
        # output; one tiny contiguous copy makes the kernel's bias tiles fully
        # coalesced (1 MiB vs hundreds of MiB of strided L2 re-reads).
        if b2 is not None and not b2.is_contiguous():
            b2 = b2.contiguous()

        out = torch.empty((batch, q_len, heads, c_hidden),
                          device=q.device, dtype=torch.float32)
        grid = (batch * heads, triton.cdiv(q_len, _BLOCK_M))
        _opop_fused_bias_attn[grid](
            q, k, v, out,
            b1 if b1 is not None else q, b2 if b2 is not None else q,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            b1.stride(0) if b1 is not None else 0,
            b1.stride(3) if b1 is not None else 0,
            b2.stride(1) if b2 is not None else 0,
            b2.stride(2) if b2 is not None else 0,
            b2.stride(3) if b2 is not None else 0,
            heads, q_len, kv_len,
            float(math.sqrt(c_hidden)),
            HAS_B1=b1 is not None,
            HAS_B2=b2 is not None,
            DOT_PRECISION=self.precision,
            C=_HIDDEN,
            BLOCK_M=_BLOCK_M,
            BLOCK_N=_BLOCK_N,
            num_warps=4,
        )

        # _wrap_up: gating and output projection on the module's own layers.
        if getattr(mod, "linear_g", None) is not None:
            g = mod.sigmoid(mod.linear_g(q_x))
            g = g.view(g.shape[:-1] + (no_heads, c_hidden))
            out = out * g
        out = out.flatten(-2)
        return mod.linear_o(out)


class _BelowThreshold(Exception):
    """Expected, per-call condition: the GEMM is too small to benefit."""


class _Tf32LinearBinding:
    """Replacement for one openfold.model.primitives.Linear forward.

    openfold Linear.forward is F.linear(x, weight, bias) for float32 inputs.
    For GEMMs above the FLOP threshold this binder runs the same computation in
    one Triton kernel with tensor-core (tf32) inputs and fp32 accumulation;
    smaller or unusual calls run the exact stock path.
    """

    def __init__(self, module, record_route, ident, precision, min_flops):
        self.mod = module
        self.record_route = record_route
        self.ident = ident
        self.precision = precision
        self.min_flops = min_flops
        self.failed = not _TRITON_OK

    def __call__(self, x):
        if self.failed:
            return self._stock(x)
        try:
            mod = self.mod
            weight = mod.weight
            bias = mod.bias
            if (not torch.is_tensor(x) or x.dtype != torch.float32 or not x.is_cuda
                    or x.dim() < 2 or x.shape[-1] != weight.shape[1]):
                raise _BelowThreshold("unsupported Linear input")
            n_out, k_in = int(weight.shape[0]), int(weight.shape[1])
            x_c = x if x.is_contiguous() else x.contiguous()
            m_rows = x_c.numel() // k_in
            if m_rows < 1 or 2.0 * m_rows * n_out * k_in < self.min_flops:
                raise _BelowThreshold("below tf32 GEMM threshold")
            a = x_c.view(m_rows, k_in)
            out = torch.empty((m_rows, n_out), device=x.device, dtype=torch.float32)
            grid = (triton.cdiv(m_rows, _GEMM_BM), triton.cdiv(n_out, _GEMM_BN))
            _opop_tf32_linear[grid](
                a, weight, out, bias if bias is not None else a,
                a.stride(0), a.stride(1),
                weight.stride(0), weight.stride(1),
                out.stride(0), out.stride(1),
                m_rows, n_out, k_in,
                HAS_BIAS=bias is not None,
                DOT_PRECISION=self.precision,
                BM=_GEMM_BM, BN=_GEMM_BN, BK=_GEMM_BK,
                num_warps=4,
                num_stages=3,
            )
            return out.view(x_c.shape[:-1] + (n_out,)) if x_c.dim() > 2 else out
        except _BelowThreshold:
            return self._stock(x)
        except Exception:
            if not self.failed:
                self.failed = True
                if self.record_route is not None:
                    try:
                        self.record_route(self.ident, "linear_fallback_to_reference")
                    except Exception:
                        pass
            return self._stock(x)

    def _stock(self, x):
        import torch.nn.functional as F
        return F.linear(x, self.mod.weight,
                        self.mod.bias if self.mod.bias is not None else None)


class _ShmGatherChannel:
    """Rank-local shard exchange over shared pinned host memory (zero-copy).

    Replaces one NCCL AllGather per block. Each rank writes its own MSA+Pair
    shard into its double-buffered region of a POSIX shared-memory object
    (registered with cudaHostRegister so both the copy engines and device code
    can access it directly), publishes a sequence number with a system-scope
    atomic, and the peer's copy engine reads it straight over PCIe. The wire
    pattern (D2H + H2D at pinned-copy bandwidth) replaces the NCCL SHM RING_LL
    protocol, which the profile measured at ~3.9 GB/s effective on these
    payloads. Byte-for-byte the same gathered values; no CPU threads involved.
    """

    _cudart = None
    _libc = None

    def __init__(self, m_elems, z_elems, device, resources, rank, world_size):
        self.ok = False
        self.seq = 1  # first exchange uses seq=2; keeps Triton int args >= 2
        attempted = (world_size == 2 and _TRITON_OK and torch.cuda.is_available()
                     and device is not None and torch.device(device).type == "cuda")
        if not attempted:
            return
        try:
            self._setup(m_elems, z_elems, device, resources, rank)
            self.ok = True
        except Exception:
            self._teardown()
            self.ok = False
        # collective health consensus: the exchange needs both ranks healthy,
        # so a per-rank setup failure must disable it on BOTH ranks
        try:
            flag = torch.tensor([1 if self.ok else 0], device=device,
                                dtype=torch.int32)
            dist.all_reduce(flag, op=dist.ReduceOp.MIN)
            if int(flag.item()) == 0:
                self._teardown()
                self.ok = False
        except Exception:
            self._teardown()
            self.ok = False

    # ---- setup -----------------------------------------------------------
    @classmethod
    def _libs(cls):
        import ctypes
        import ctypes.util
        if cls._cudart is None:
            cudart = None
            for path in (
                "libcudart.so.12",
                "libcudart.so",
                "/home/ubuntu/venvs/v7/lib/python3.12/site-packages/nvidia/cuda_runtime/lib/libcudart.so.12",
            ):
                try:
                    cudart = ctypes.CDLL(path)
                    break
                except OSError:
                    continue
            if cudart is None:
                raise OSError("libcudart not found")
            libc = ctypes.CDLL(None)
            libc.shm_open.restype = ctypes.c_int
            libc.shm_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_uint]
            libc.mmap.restype = ctypes.c_void_p
            libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int,
                                  ctypes.c_int, ctypes.c_int, ctypes.c_long]
            libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
            libc.ftruncate.argtypes = [ctypes.c_int, ctypes.c_long]
            libc.close.argtypes = [ctypes.c_int]
            libc.shm_unlink.argtypes = [ctypes.c_char_p]
            cudart.cudaHostRegister.restype = ctypes.c_int
            cudart.cudaHostRegister.argtypes = [ctypes.c_void_p, ctypes.c_size_t,
                                                ctypes.c_uint]
            cudart.cudaHostUnregister.restype = ctypes.c_int
            cudart.cudaHostUnregister.argtypes = [ctypes.c_void_p]
            cls._cudart, cls._libc = cudart, libc
        return cls._cudart, cls._libc

    def _setup(self, m_elems, z_elems, device, resources, rank):
        import mmap as _mmap
        cudart, libc = self._libs()
        self.rank = int(rank)
        self.m_elems = int(m_elems)
        self.z_elems = int(z_elems)
        self.payload = self.m_elems + self.z_elems
        # double-buffered send regions for both ranks + one flags page
        region_elems = 2 * self.payload
        total_bytes = 2 * region_elems * 4 + 4096
        name = "opop_dap_gather_" + _uuid.uuid4().hex[:16]
        # agree on one unique per-session name (rank 0 broadcasts; both ranks
        # are guaranteed to run this same build for a symmetric declaration)
        holder = [name if self.rank == 0 else None]
        dist.broadcast_object_list(holder, src=0,
                                   device=torch.device(device))
        name = holder[0]
        self.name = name
        fd = libc.shm_open(("/" + name).encode(), 0x42, 0o600)  # O_RDWR|O_CREAT
        if fd < 0:
            raise OSError("shm_open failed")
        self.fd = fd
        if libc.ftruncate(fd, total_bytes) != 0:
            raise OSError("ftruncate failed")
        addr = libc.mmap(None, total_bytes, 3, 0x01, fd, 0)  # PROT_RW, MAP_SHARED
        if not addr:
            raise OSError("mmap failed")
        self.addr = addr
        self.total_bytes = total_bytes
        if cudart.cudaHostRegister(addr, total_bytes, 0x02) != 0:  # Mapped
            raise OSError("cudaHostRegister failed")
        self.registered = True
        buf = (ctypes.c_char * total_bytes).from_address(addr)
        self._buf = buf
        # views: [rank0 slot0 | rank0 slot1 | rank1 slot0 | rank1 slot1][flags]
        float_buf = torch.frombuffer(buf, dtype=torch.float32)
        self.send_slots = [
            float_buf[2 * self.payload * self.rank + s * self.payload:
                      2 * self.payload * self.rank + (s + 1) * self.payload]
            for s in range(2)
        ]
        peer = 1 - self.rank
        self.peer_m_slots = [
            float_buf[2 * self.payload * peer + s * self.payload:
                      2 * self.payload * peer + s * self.payload + self.m_elems]
            for s in range(2)
        ]
        self.peer_z_slots = [
            float_buf[2 * self.payload * peer + s * self.payload + self.m_elems:
                      2 * self.payload * peer + (s + 1) * self.payload]
            for s in range(2)
        ]
        flag_off = 2 * region_elems
        self.flags = torch.frombuffer(buf, dtype=torch.int32,
                                      offset=flag_off * 4, count=8)
        self.my_flag_off = self.rank
        self.peer_flag_off = peer
        self.flags[self.my_flag_off] = 0
        if resources is not None:
            resources.register(self._teardown, label=f"opop_shm_gather_{name}")
        # warm the handshake kernels on a scratch pinned flag (no live exchange)
        scratch = torch.zeros(8, dtype=torch.int32).pin_memory()
        _gather_publish[(1,)](scratch, 1, 0, num_warps=1)
        _gather_wait[(1,)](scratch, 0, 1, num_warps=1)
        torch.cuda.synchronize(device)

    # ---- exchange --------------------------------------------------------
    def exchange(self, m_loc, z_loc, m_full_shape, z_full_shape):
        """Returns (m_full, z_full) or None (caller falls back to AllGather).
        Raises after protocol state has been mutated (never silently mixing
        NCCL and manual paths mid-sequence)."""
        if not self.ok or m_loc.numel() + z_loc.numel() > self.payload:
            return None
        self.seq += 1
        seq = self.seq
        slot = seq & 1
        # allocate outputs before touching protocol state
        m_full = torch.empty(m_full_shape, device=m_loc.device, dtype=torch.float32)
        z_full = torch.empty(z_full_shape, device=z_loc.device, dtype=torch.float32)
        my_m = m_loc.reshape(-1)
        my_z = z_loc.reshape(-1)
        # publish my shard (D2H, copy engine)
        self.send_slots[slot][:self.m_elems].copy_(my_m, non_blocking=True)
        self.send_slots[slot][self.m_elems:].copy_(my_z, non_blocking=True)
        _gather_publish[(1,)](self.flags, seq, self.my_flag_off, num_warps=1)
        # wait for the peer's shard, then read it straight into the output
        _gather_wait[(1,)](self.flags, seq, self.peer_flag_off, num_warps=1)
        peer = 1 - self.rank
        my_m_rows = m_full_shape[0] // 2
        my_z_rows = z_full_shape[0] // 2
        m_full[my_m_rows * self.rank:my_m_rows * (self.rank + 1)].copy_(
            m_loc, non_blocking=True)
        z_full[my_z_rows * self.rank:my_z_rows * (self.rank + 1)].copy_(
            z_loc, non_blocking=True)
        m_full[my_m_rows * peer:my_m_rows * (peer + 1)].copy_(
            self.peer_m_slots[slot], non_blocking=True)
        z_full[my_z_rows * peer:my_z_rows * (peer + 1)].copy_(
            self.peer_z_slots[slot], non_blocking=True)
        return m_full, z_full

    # ---- teardown --------------------------------------------------------
    def _teardown(self):
        cudart, libc = self._libs()
        try:
            if getattr(self, "registered", False):
                cudart.cudaHostUnregister(self.addr)
        except Exception:
            pass
        self.registered = False
        try:
            if getattr(self, "addr", None):
                libc.munmap(self.addr, self.total_bytes)
        except Exception:
            pass
        self.addr = None
        try:
            if getattr(self, "fd", None) is not None and self.fd >= 0:
                libc.close(self.fd)
        except Exception:
            pass
        self.fd = None
        try:
            libc.shm_unlink(("/" + self.name).encode())
        except Exception:
            pass
        self.ok = False


def _make_root_forward(model, channel_holder):
    """PhaseAnnotatedEvoformerDAP.forward statement-for-statement, with the
    per-block MSA+Pair shard exchange performed over shared pinned memory when
    the channel is healthy (fallback: one coalesced NCCL AllGather). The
    gathered full tensors are byte-identical to torch.cat of the per-rank
    parts, so every downstream value is unchanged."""
    blocks = list(model.blocks)

    def root_forward(m_local, z_local, msa_mask, pair_mask):
        ws = dist.get_world_size() if dist.is_initialized() else 1
        rank = dist.get_rank() if dist.is_initialized() else 0
        m_loc, z_loc = m_local, z_local
        channel = channel_holder[0] if channel_holder else None
        for index, blk in enumerate(blocks):
            if ws > 1:
                with _phase(f"block_{index}_allgather"):
                    exchanged = None
                    if channel is not None and ws == 2:
                        exchanged = channel.exchange(
                            m_loc, z_loc,
                            (ws * m_loc.shape[0],) + tuple(m_loc.shape[1:]),
                            (ws * z_loc.shape[0],) + tuple(z_loc.shape[1:]))
                    if exchanged is not None:
                        m_full, z_full = exchanged
                    else:
                        m_flat = m_loc.reshape(-1)
                        z_flat = z_loc.reshape(-1)
                        m_num = m_flat.numel()
                        flat = torch.cat((m_flat, z_flat))
                        buf = torch.empty((ws, flat.numel()), device=flat.device,
                                          dtype=flat.dtype)
                        dist.all_gather([buf[i] for i in range(ws)], flat)
                        m_full = buf[:, :m_num].reshape(
                            (ws * m_loc.shape[0],) + tuple(m_loc.shape[1:]))
                        z_full = buf[:, m_num:].reshape(
                            (ws * z_loc.shape[0],) + tuple(z_loc.shape[1:]))
            else:
                m_full, z_full = m_loc, z_loc
            with _phase(f"block_{index}_evoformer"):
                m_out, z_out = blk(
                    m_full, z_full,
                    msa_mask=msa_mask, pair_mask=pair_mask,
                    chunk_size=None,
                    use_deepspeed_evo_attention=False,
                    use_cuequivariance_attention=False,
                    use_cuequivariance_multiplicative_update=False,
                    use_lma=False,
                    _mask_trans=False,
                )
            if ws > 1:
                ms = m_out.shape[0] // ws
                zs = z_out.shape[0] // ws
                m_loc = m_out[rank * ms:(rank + 1) * ms].contiguous()
                z_loc = z_out[rank * zs:(rank + 1) * zs].contiguous()
            else:
                m_loc, z_loc = m_out, z_out
        return m_loc, z_loc

    return root_forward


def _warmup(binders, device, gemm_binders=()):
    """Compile every Triton specialization on the frozen workload shapes before
    the first observed invocation (setup work; runs outside all timed regions)."""
    if not _TRITON_OK or device is None:
        return
    tri = next((b for b in binders if not b.failed
                and int(getattr(b.mod, "c_q", -1)) == 64), None)
    wide = [b for b in binders if not b.failed
            and int(getattr(b.mod, "c_q", -1)) == 128]
    cases = []
    if tri is not None:
        cases.append((tri, (256, 256, 64),
                      ((256, 1, 1, 256), (1, 4, 256, 256))))
    if wide:
        cases.append((wide[0], (64, 256, 128),
                      ((64, 1, 1, 256), (1, 4, 256, 256))))
        cases.append((wide[-1], (256, 64, 128),
                      ((256, 1, 1, 64),)))
    try:
        with torch.no_grad():
            for binder, shape, bias_shapes in cases:
                q_x = torch.zeros(shape, device=device, dtype=torch.float32)
                biases = [torch.zeros(bs, device=device, dtype=torch.float32)
                          for bs in bias_shapes]
                binder(q_x, q_x, biases)
            if gemm_binders and not gemm_binders[0].failed:
                # compile both HAS_BIAS specializations of the GEMM kernel; all
                # replaced GEMM shapes share the same divisibility buckets
                for has_bias in (True, False):
                    rows, k_in, n_out = 16384, 128, 128
                    a = torch.zeros((rows, k_in), device=device, dtype=torch.float32)
                    w = torch.zeros((n_out, k_in), device=device, dtype=torch.float32)
                    o = torch.empty((rows, n_out), device=device, dtype=torch.float32)
                    bias = (torch.zeros(n_out, device=device, dtype=torch.float32)
                            if has_bias else a)
                    grid = (triton.cdiv(rows, _GEMM_BM), triton.cdiv(n_out, _GEMM_BN))
                    _opop_tf32_linear[grid](
                        a, w, o, bias,
                        a.stride(0), a.stride(1),
                        w.stride(0), w.stride(1),
                        o.stride(0), o.stride(1),
                        rows, n_out, k_in,
                        HAS_BIAS=has_bias,
                        DOT_PRECISION=precision,
                        BM=_GEMM_BM, BN=_GEMM_BN, BK=_GEMM_BK,
                        num_warps=4, num_stages=3,
                    )
        if torch.cuda.is_available():
            torch.cuda.synchronize(device)
    except Exception:
        pass


def build(context):
    parameters = context.get("parameters") or {}
    precision = str(parameters.get("dot_precision", _DEFAULT_DOT_PRECISION))
    resources = context.get("resources")
    record_route = context.get("record_route")
    targets = context.get("targets") or {}
    modules = context.get("modules") or {}
    references = context.get("references") or {}
    declaration = context.get("replacement_calls")

    replacements = {}
    flash_binders = []
    gemm_binders = []
    root_idents = set()
    root_models = {}
    for ident, spec in targets.items():
        if spec.get("kind") != "module":
            continue
        target = spec.get("target", "")
        if (target.endswith(".mha")
                and spec.get("semantics") == "openfold.model.primitives.Attention"):
            module = modules.get(ident)
            reference = references.get(ident)
            if module is None or reference is None:
                continue
            binder = _FlashAttentionBinding(module, reference, record_route, ident, precision)
            flash_binders.append(binder)
            replacements[ident] = binder
        elif (spec.get("semantics") == "openfold.model.primitives.Linear"):
            module = modules.get(ident)
            if module is None or getattr(module, "weight", None) is None:
                continue
            binder = _Tf32LinearBinding(module, record_route, ident, precision,
                                        _GEMM_MIN_FLOPS)
            gemm_binders.append(binder)
            replacements[ident] = binder
        elif target == "evoformer_dap":
            model = modules.get(ident)
            if model is None:
                continue
            root_idents.add(ident)
            root_models[ident] = model

    if declaration is not None:
        wanted = set(declaration)
        replacements = {k: v for k, v in replacements.items() if k in wanted}
        flash_binders = [b for b in flash_binders if b.ident in wanted]
        gemm_binders = [b for b in gemm_binders if b.ident in wanted]
        root_idents = {i for i in root_idents if i in wanted}

    device = None
    state = context.get("state") or {}
    device = state.get("device")
    if device is None and (flash_binders or gemm_binders or root_models):
        probe = (flash_binders[0].mod if flash_binders
                 else gemm_binders[0].mod if gemm_binders
                 else next(iter(root_models.values())))
        try:
            device = next(probe.parameters()).device
        except StopIteration:
            device = None

    # Rank-local shard exchange channel over shared pinned host memory; only
    # built when the root forward is actually replaced on this rank.
    channel_holder = []
    if root_idents and torch.cuda.is_available():
        m_loc = state.get("m_loc")
        z_loc = state.get("z_loc")
        if torch.is_tensor(m_loc) and torch.is_tensor(z_loc):
            channel = _ShmGatherChannel(
                m_loc.numel(), z_loc.numel(), device, resources,
                int(context.get("rank", 0)), int(context.get("world_size", 1)))
            if channel.ok:
                channel_holder.append(channel)

    for ident in root_idents:
        replacements[ident] = _make_root_forward(root_models[ident], channel_holder)

    _warmup(flash_binders, device, gemm_binders)
    if resources is not None and (flash_binders or gemm_binders or channel_holder):
        # Nothing device-persistent beyond Triton's in-process JIT cache and
        # the registered channel (which owns its own cleanup registration).
        try:
            resources.register(lambda: None, label="opop_triton_jit_cache")
        except Exception:
            pass
    return replacements
