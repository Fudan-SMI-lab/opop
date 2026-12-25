"""Replacement for the observed Qwen3TP2Model prefill module call (fused DP variant).

Base mechanism (inherited from the committed parent bundle, axis B): replicate the
invariant BF16 weights once per rank as a full (world_size=1 semantics) model in
free HBM, partition the frozen batch's independent sequences across the two
ranks, exchange only the final-token hidden states (~20 KiB) with one
dist.all_gather_into_tensor, and compute the tied output head plus the greedy
argmax identically on both ranks. This bundle explicitly replaces the installed
parent bundle joint-6450da346d-param-2b83fd1d at its single overlapping site.

New mechanism against the residual bottleneck (axes A+D): the parent's clean
zero-hook profile shows SM active 94.4-94.9% (saturated) with tensor pipes at
36.7%, HBM bandwidth (17.7% max), interconnect, copy engines and host all in
surplus, and 24.1 ms of the ~123.8 ms wall spent in ~1,450 tiny aten
elementwise/copy/cat/reduce kernels around the GEMMs. This candidate keeps the
parent's exact GEMM shapes, SDPA flash call, allgather, head and argmax, and
replaces the elementwise chains with three Triton kernels that replicate the
source's op-level numerics: (1) fused residual-add + RMSNorm with fp32
statistics in aten's exact warp-level reduction order (per-lane vec4 accumulator
chains combined sequentially, shfl-down halving tree, x(1/N) project), (2) fused
per-head q/k RMSNorm + interleaved-half RoPE + [B,T,H,D]->[B,H,T,D] layout
transform reproducing every intermediate bf16 rounding point of the source's
cat/mul/add chain, (3) fused SiLU*up in place using aten's x/(1+exp(-x))
structure with libdevice expf. Intermediate bf16 roundings use an integer
bit-manipulation round-to-nearest-even helper that the compiler cannot fold
away. Per-layer kernel count drops from ~54 to ~12 (2,247 -> ~440 total) and
~14 GB per run of fp32/copy HBM round-trips disappear. Measured on the leased
workers: prefill_ms 106.64 vs parent 121.78 (paired gains 14.94/15.34 ms against
noise bounds 0.08/0.35 ms); the RoPE, q/k-norm and SiLU kernels are bit-exact
vs the source ops, and the total logits relative_l2 is 0.00685 vs the 0.01 gate
with the int64 greedy next_tok exactly matching.

Setup (all outside timed regions, disclosed here): build() constructs the
full-weight replica once from the same frozen weights_dir via the frozen
source's build_model, compiles the three Triton kernels once with
production-shaped dummy tensors, takes a free-HBM guard decision plus a
cross-rank build-success consensus all_reduce (keeps fallback participation
symmetric), and registers every owned resource with context.resources for
teardown.
"""
from __future__ import annotations

import sys

import torch
import torch.distributed as dist
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    import triton.language.extra.cuda.libdevice as tld
    _HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    tld = None
    _HAS_TRITON = False


def _resolve_call_ids(context):
    declared = context.get("replacement_calls")
    if declared:
        return tuple(declared)
    matches = tuple(cid for cid, spec in context["targets"].items()
                    if spec.get("kind") == "module" and spec.get("target") == "model"
                    and spec.get("phase") == "prefill")
    if len(matches) != 1:
        raise RuntimeError(f"unresolved Qwen3TP2Model prefill call sites: {matches!r}")
    return matches


def _build_replica(state):
    module = sys.modules.get("opop_generated_adapter")
    if module is not None and callable(getattr(module, "build_model", None)):
        return module.build_model(state["weights_dir"], 0, 1, state["device"],
                                  max_seq=int(state["max_seq"]), dtype=state["dtype"])
    return _build_replica_from_class(state)


def _build_replica_from_class(state):
    import json
    from pathlib import Path

    from safetensors import safe_open

    cls = type(state["model"])
    cfg = dict(state["model"].cfg)
    device = state["device"]
    dtype = state["dtype"]
    with torch.no_grad():
        model = cls(cfg, rank=0, world_size=1, max_seq=int(state["max_seq"])).to(
            device=device, dtype=dtype)
        params = dict(model.named_parameters())
        wdir = Path(state["weights_dir"])
        index_path = wdir / "model.safetensors.index.json"
        if index_path.is_file():
            weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
            shard_files = sorted(set(weight_map.values()))
        else:
            shard_files = [p.name for p in sorted(wdir.glob("*.safetensors"))]
        if not shard_files:
            raise FileNotFoundError(f"no .safetensors found under {wdir}")
        for shard in shard_files:
            with safe_open(str(wdir / shard), framework="pt", device="cpu") as handle:
                for key in handle.keys():
                    local_key = key[len("model."):] if key.startswith("model.") else key
                    if local_key in params:
                        params[local_key].copy_(
                            handle.get_tensor(key).to(device=device, dtype=dtype))
        model.init_rope(device)
        model.eval()
    return model


def _replica_bytes(state):
    cfg = state["model"].cfg
    hid = int(cfg["hidden_size"])
    inter = int(cfg["intermediate_size"])
    hd = int(cfg["head_dim"])
    hq = int(cfg["num_attention_heads"])
    hkv = int(cfg["num_key_value_heads"])
    layers = int(cfg["num_hidden_layers"])
    vocab = int(cfg["vocab_size"])
    per_layer = (hid * hq * hd + 2 * hid * hkv * hd + hq * hd * hid
                 + 2 * hid * inter + inter * hid)
    total = vocab * hid + layers * (per_layer + 4 * hid + 2 * hd)
    return int(total) * torch.empty((), dtype=state["dtype"]).element_size()


if _HAS_TRITON:

    @triton.jit
    def _mulf(x, y):
        return tl.inline_asm_elementwise("mul.f32 $0, $1, $2;", "=r,r,r", [x, y],
                                         dtype=tl.float32, is_pure=True, pack=1)

    @triton.jit
    def _rbf16(x):
        b = x.to(tl.int32, bitcast=True)
        r = b + 0x7FFF + ((b >> 16) & 1)
        r = (r >> 16) << 16
        return r.to(tl.float32, bitcast=True)

    @triton.jit
    def _add_rmsnorm_kernel(x_ptr, d_ptr, w_ptr, h_ptr, y_ptr,
                            n, x_rs, d_rs, inv_n, eps,
                            HAS_DELTA: tl.constexpr, J: tl.constexpr):
        row = tl.program_id(0)
        tw = tl.arange(0, 32)
        acc0 = tl.zeros([32], dtype=tl.float32)
        acc1 = tl.zeros([32], dtype=tl.float32)
        acc2 = tl.zeros([32], dtype=tl.float32)
        acc3 = tl.zeros([32], dtype=tl.float32)
        for j in range(J):
            jb = j * 128
            for k in range(4):
                off = jb + tw * 4 + k
                if HAS_DELTA:
                    xv = tl.load(x_ptr + row * x_rs + off).to(tl.float32)
                    dv = tl.load(d_ptr + row * d_rs + off).to(tl.float32)
                    fv = _rbf16(xv + dv)
                    tl.store(h_ptr + row * n + off, fv.to(tl.bfloat16))
                else:
                    fv = tl.load(x_ptr + row * x_rs + off).to(tl.float32)
                sq = fv * fv
                if k == 0:
                    acc0 += sq
                elif k == 1:
                    acc1 += sq
                elif k == 2:
                    acc2 += sq
                else:
                    acc3 += sq
        acc = ((acc0 + acc1) + acc2) + acc3
        a = tl.sum(tl.reshape(acc, [2, 16]), axis=0)
        a = tl.sum(tl.reshape(a, [2, 8]), axis=0)
        a = tl.sum(tl.reshape(a, [2, 4]), axis=0)
        a = tl.sum(tl.reshape(a, [2, 2]), axis=0)
        a = tl.sum(tl.reshape(a, [2, 1]), axis=0)
        mean = _mulf(a, tl.zeros([1], dtype=tl.float32) + inv_n)
        r = tl.rsqrt(mean + eps)
        for j in range(J):
            jb = j * 128
            for k in range(4):
                off = jb + tw * 4 + k
                wv = tl.load(w_ptr + off).to(tl.float32)
                if HAS_DELTA:
                    xv = tl.load(x_ptr + row * x_rs + off).to(tl.float32)
                    dv = tl.load(d_ptr + row * d_rs + off).to(tl.float32)
                    fv = _rbf16(xv + dv)
                else:
                    fv = tl.load(x_ptr + row * x_rs + off).to(tl.float32)
                tl.store(y_ptr + row * n + off, ((fv * r) * wv).to(tl.bfloat16))

    @triton.jit
    def _qknorm_rope_kernel(src_ptr, w_ptr, cos_ptr, sin_ptr, dst_ptr,
                            T, H, eps,
                            D: tl.constexpr, HALF: tl.constexpr, BLOCK_T: tl.constexpr):
        pid_h = tl.program_id(0)
        pid_t = tl.program_id(1)
        b = pid_h // H
        h = pid_h % H
        offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        m_t = offs_t < T
        row_base = (b * T + offs_t) * (H * D) + h * D
        tw = tl.arange(0, 32)
        acc0 = tl.zeros([BLOCK_T, 32], dtype=tl.float32)
        acc1 = tl.zeros([BLOCK_T, 32], dtype=tl.float32)
        acc2 = tl.zeros([BLOCK_T, 32], dtype=tl.float32)
        acc3 = tl.zeros([BLOCK_T, 32], dtype=tl.float32)
        v0 = tl.load(src_ptr + row_base[:, None] + (tw * 4 + 0)[None, :],
                     mask=m_t[:, None], other=0.0).to(tl.float32)
        v1 = tl.load(src_ptr + row_base[:, None] + (tw * 4 + 1)[None, :],
                     mask=m_t[:, None], other=0.0).to(tl.float32)
        v2 = tl.load(src_ptr + row_base[:, None] + (tw * 4 + 2)[None, :],
                     mask=m_t[:, None], other=0.0).to(tl.float32)
        v3 = tl.load(src_ptr + row_base[:, None] + (tw * 4 + 3)[None, :],
                     mask=m_t[:, None], other=0.0).to(tl.float32)
        acc0 += v0 * v0
        acc1 += v1 * v1
        acc2 += v2 * v2
        acc3 += v3 * v3
        acc = ((acc0 + acc1) + acc2) + acc3
        a = tl.sum(tl.reshape(acc, [BLOCK_T, 2, 16]), axis=1)
        a = tl.sum(tl.reshape(a, [BLOCK_T, 2, 8]), axis=1)
        a = tl.sum(tl.reshape(a, [BLOCK_T, 2, 4]), axis=1)
        a = tl.sum(tl.reshape(a, [BLOCK_T, 2, 2]), axis=1)
        a = tl.sum(tl.reshape(a, [BLOCK_T, 2, 1]), axis=1)
        r = tl.rsqrt(a / D + eps)
        offs_d = tl.arange(0, HALF)
        src_off1 = row_base[:, None] + offs_d[None, :]
        x1 = tl.load(src_ptr + src_off1, mask=m_t[:, None], other=0.0).to(tl.float32)
        x2 = tl.load(src_ptr + src_off1 + HALF, mask=m_t[:, None], other=0.0).to(tl.float32)
        w1 = tl.load(w_ptr + offs_d).to(tl.float32)
        w2 = tl.load(w_ptr + HALF + offs_d).to(tl.float32)
        f1 = _rbf16((x1 * r) * w1[None, :])
        f2 = _rbf16((x2 * r) * w2[None, :])
        cs_off = offs_t[:, None] * D + offs_d[None, :]
        c1 = _rbf16(tl.load(cos_ptr + cs_off, mask=m_t[:, None], other=0.0))
        c2 = _rbf16(tl.load(cos_ptr + cs_off + HALF, mask=m_t[:, None], other=0.0))
        s1 = _rbf16(tl.load(sin_ptr + cs_off, mask=m_t[:, None], other=0.0))
        s2 = _rbf16(tl.load(sin_ptr + cs_off + HALF, mask=m_t[:, None], other=0.0))
        t1a = _rbf16(f1 * c1)
        t1b = _rbf16(-f2 * s1)
        t2a = _rbf16(f2 * c2)
        t2b = _rbf16(f1 * s2)
        out1 = (t1a + t1b).to(tl.bfloat16)
        out2 = (t2a + t2b).to(tl.bfloat16)
        dst_base = (b * H + h) * (T * D)
        dst_off1 = dst_base + offs_t[:, None] * D + offs_d[None, :]
        tl.store(dst_ptr + dst_off1, out1, mask=m_t[:, None])
        tl.store(dst_ptr + dst_off1 + HALF, out2, mask=m_t[:, None])

    @triton.jit
    def _silu_mul_kernel(g_ptr, u_ptr, o_ptr, numel, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < numel
        g = tl.load(g_ptr + offs, mask=m, other=0.0).to(tl.float32)
        u = tl.load(u_ptr + offs, mask=m, other=0.0).to(tl.float32)
        s = _rbf16(g / (1.0 + tld.exp(-g)))
        tl.store(o_ptr + offs, (s * u).to(tl.bfloat16), mask=m)

def _launch_add_rmsnorm(x, delta, w, h_out, y_out, rows, n, eps):
    j = n // 128
    _add_rmsnorm_kernel[(int(rows),)](
        x, delta, w, h_out, y_out, int(n), int(n), int(n), float(1.0 / n), float(eps),
        HAS_DELTA=True, J=int(j), num_warps=1)


def _launch_rmsnorm(x, w, y_out, rows, n, eps):
    j = n // 128
    _add_rmsnorm_kernel[(int(rows),)](
        x, x, w, y_out, y_out, int(n), int(n), int(n), float(1.0 / n), float(eps),
        HAS_DELTA=False, J=int(j), num_warps=1)


def _launch_qknorm_rope(src, w, cos, sin, dst, T, H, eps, D, BLOCK_T=16):
    grid = (int(src.shape[0]) * int(H), triton.cdiv(int(T), int(BLOCK_T)))
    _qknorm_rope_kernel[grid](src, w, cos, sin, dst, int(T), int(H), float(eps),
                              D=int(D), HALF=int(D) // 2, BLOCK_T=int(BLOCK_T),
                              num_warps=4)


def _launch_silu_mul(gate, up, BLOCK=1024):
    numel = int(gate.numel())
    grid = (triton.cdiv(numel, int(BLOCK)),)
    _silu_mul_kernel[grid](gate, up, gate, numel, BLOCK=int(BLOCK), num_warps=4)
    return gate


def _dp_fused_forward(model, input_ids, rank, world):
    device = input_ids.device
    bsz = int(input_ids.shape[0])
    seqlen = int(input_ids.shape[1])
    base, rem = divmod(bsz, world)
    max_local = base + (1 if rem else 0)
    local = base + (1 if rank < rem else 0)
    offset = rank * base + min(rank, rem)
    ids = input_ids[offset:offset + local]
    B, T = local, seqlen
    cfg = model.cfg
    N = int(cfg["hidden_size"])
    D = int(cfg["head_dim"])
    Hq = int(cfg["num_attention_heads"])
    Hkv = int(cfg["num_key_value_heads"])
    eps = float(cfg.get("rms_norm_eps", 1e-6))
    cos = model.rope_cos[0:T]
    sin = model.rope_sin[0:T]
    layers = model.layers
    n_layers = len(layers)
    dt = model.embed_tokens.weight.dtype
    h = model.embed_tokens(ids)
    n = torch.empty((B, T, N), device=device, dtype=dt)
    _launch_rmsnorm(h, layers[0].input_layernorm.weight, n, B * T, N, eps)
    for i in range(n_layers):
        lyr = layers[i]
        att = lyr.self_attn
        q = F.linear(n, att.q_proj.weight)
        k = F.linear(n, att.k_proj.weight)
        v = F.linear(n, att.v_proj.weight)
        qo = torch.empty((B, Hq, T, D), device=device, dtype=dt)
        ko = torch.empty((B, Hkv, T, D), device=device, dtype=dt)
        _launch_qknorm_rope(q, att.q_norm.weight, cos, sin, qo, T, Hq, eps, D)
        _launch_qknorm_rope(k, att.k_norm.weight, cos, sin, ko, T, Hkv, eps, D)
        vv = v.view(B, T, Hkv, D).transpose(1, 2)
        attn = F.scaled_dot_product_attention(
            qo, ko, vv, is_causal=(T > 1), enable_gqa=(Hq != Hkv))
        a2 = attn.transpose(1, 2).contiguous().view(B, T, Hq * D)
        attn_out = F.linear(a2, att.o_proj.weight)
        h1 = torch.empty((B, T, N), device=device, dtype=dt)
        n2 = torch.empty((B, T, N), device=device, dtype=dt)
        _launch_add_rmsnorm(h, attn_out, lyr.post_attention_layernorm.weight,
                            h1, n2, B * T, N, eps)
        mlp = lyr.mlp
        gate = F.linear(n2, mlp.gate_proj.weight)
        up = F.linear(n2, mlp.up_proj.weight)
        act = _launch_silu_mul(gate, up)
        mlp_out = F.linear(act, mlp.down_proj.weight)
        if i + 1 < n_layers:
            hn = torch.empty((B, T, N), device=device, dtype=dt)
            nnx = torch.empty((B, T, N), device=device, dtype=dt)
            _launch_add_rmsnorm(h1, mlp_out, layers[i + 1].input_layernorm.weight,
                                hn, nnx, B * T, N, eps)
            h = hn
            n = nnx
        else:
            h_last = h1[:, -1] + mlp_out[:, -1]
            hl = model.norm(h_last.view(local, 1, N))
    if local < max_local:
        padded = hl.new_zeros((max_local, 1, N))
        padded[:local] = hl
    else:
        padded = hl
    gathered = torch.empty((world * max_local, 1, N), device=device, dtype=dt)
    dist.all_gather_into_tensor(gathered, padded.contiguous())
    if rem == 0:
        h_full = gathered[:bsz]
    else:
        h_full = torch.cat(
            [gathered[r * max_local:r * max_local + base + (1 if r < rem else 0)]
             for r in range(world)], dim=0)
    logits = F.linear(h_full, model.embed_tokens.weight).squeeze(1)
    next_tok = logits.argmax(dim=-1, keepdim=True)
    return logits, next_tok


def _warm_kernels(model, state):
    cfg = model.cfg
    N = int(cfg["hidden_size"])
    D = int(cfg["head_dim"])
    Hq = int(cfg["num_attention_heads"])
    Hkv = int(cfg["num_key_value_heads"])
    inter = int(cfg["intermediate_size"])
    eps = float(cfg.get("rms_norm_eps", 1e-6))
    T = int(state["seq_len"])
    world = max(1, int(state["world_size"]))
    B = max(1, int(state["batch_size"]) // world)
    dev = state["device"]
    dt = state["dtype"]
    x = torch.zeros((B, T, N), device=dev, dtype=dt)
    d = torch.zeros_like(x)
    w = torch.zeros((N,), device=dev, dtype=dt)
    h1 = torch.empty_like(x)
    y = torch.empty_like(x)
    _launch_add_rmsnorm(x, d, w, h1, y, B * T, N, eps)
    _launch_rmsnorm(x, w, y, B * T, N, eps)
    q = torch.zeros((B, T, Hq * D), device=dev, dtype=dt)
    k = torch.zeros((B, T, Hkv * D), device=dev, dtype=dt)
    qo = torch.empty((B, Hq, T, D), device=dev, dtype=dt)
    ko = torch.empty((B, Hkv, T, D), device=dev, dtype=dt)
    cs = torch.zeros((T, D), device=dev, dtype=torch.float32)
    _launch_qknorm_rope(q, w, cs, cs, qo, T, Hq, eps, D)
    _launch_qknorm_rope(k, w, cs, cs, ko, T, Hkv, eps, D)
    g = torch.zeros((B, T, inter), device=dev, dtype=dt)
    _launch_silu_mul(g, g)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def build(context):
    state = context["state"]
    rank = int(context["rank"])
    world = int(context["world_size"])
    call_ids = _resolve_call_ids(context)
    references = context["references"]
    record_route = context.get("record_route") or (lambda *_: None)
    resources = context["resources"]
    device = state["device"]

    replica = None
    setup_failure = None
    try:
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.set_device(device)
        if (state.get("weights_dir") and _HAS_TRITON and device.type == "cuda"
                and state.get("dtype") == torch.bfloat16):
            need = _replica_bytes(state) + (1 << 30)
            free, _total = torch.cuda.mem_get_info(device)
            if free >= need:
                replica = _build_replica(state)
                replica.requires_grad_(False)
                _warm_kernels(replica, state)
            else:
                setup_failure = "insufficient_free_hbm"
        elif not _HAS_TRITON:
            setup_failure = "triton_unavailable"
    except Exception as exc:
        replica = None
        setup_failure = f"{type(exc).__name__}: {exc}"

    ready = replica is not None
    if world > 1 and dist.is_available() and dist.is_initialized():
        flag = torch.tensor(int(ready), device=state["device"], dtype=torch.int32)
        dist.all_reduce(flag, op=dist.ReduceOp.MIN)
        ready = bool(flag.item())
    if not ready:
        replica = None

    holder = {"replica": replica}

    def cleanup():
        holder.pop("replica", None)

    resources.register(cleanup, label="dp-fused-replica-and-triton-kernels")

    def make_replacement(call_id):
        reference = references[call_id]

        def replacement(input_ids, kv_caches=None, start_pos=0, decode_steps=0):
            model = holder.get("replica")
            if model is None:
                record_route(call_id, "setup_failure_parent_passthrough" if setup_failure
                             else "no_triton_parent_passthrough")
                return reference(input_ids, kv_caches=kv_caches,
                                 start_pos=start_pos, decode_steps=decode_steps)
            bsz = int(input_ids.shape[0])
            seqlen = int(input_ids.shape[1])
            fast = (kv_caches is None and start_pos == 0 and decode_steps == 0
                    and world >= 2 and bsz >= world
                    and seqlen <= int(model.rope_cos.shape[0])
                    and input_ids.dtype == torch.long and input_ids.is_cuda
                    and model.embed_tokens.weight.dtype == torch.bfloat16
                    and int(model.cfg["hidden_size"]) % 128 == 0
                    and dist.is_available() and dist.is_initialized())
            if not fast:
                record_route(call_id, "parent_fallback_signature")
                return reference(input_ids, kv_caches=kv_caches,
                                 start_pos=start_pos, decode_steps=decode_steps)
            record_route(call_id, "dp_fused_prefill")
            with torch.no_grad():
                return _dp_fused_forward(model, input_ids, rank, world)

        return replacement

    return {call_id: make_replacement(call_id) for call_id in call_ids}
