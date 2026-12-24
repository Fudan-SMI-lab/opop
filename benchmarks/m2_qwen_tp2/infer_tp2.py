"""M2: 2-GPU Native Tensor-Parallel (TP=2) Qwen3-4B Inference Benchmark (v8).

Supports two multi-objective workloads over the exact same pretrained BF16 TP=2
Qwen3-4B architecture:
  - mode="prefill": large-token prefill (batch=4, seq=1024), large AllReduces
    + Tensor-Core GEMM / SDPA.
  - mode="decode": 32-step KV-cached autoregressive decode (batch=1, prompt=512,
    decode_steps=32), 2,304 tiny-message AllReduces + HBM weight-BW + dispatch.

Zero optimization hints; clean idiomatic PyTorch TP=2 using safetensors weights.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import time
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        normed = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(orig_dtype)


def precompute_rope(max_seq: int, head_dim: int, theta: float, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    pos = torch.arange(max_seq, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos(), emb.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, D], cos/sin: [T, D]
    half = x.shape[-1] // 2
    x_rot = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    c = cos.unsqueeze(0).unsqueeze(0).to(x.dtype)
    s = sin.unsqueeze(0).unsqueeze(0).to(x.dtype)
    return x * c + x_rot * s


class Qwen3AttentionTP2(nn.Module):
    def __init__(self, hidden_size: int, n_heads: int, n_kv_heads: int, head_dim: int,
                 eps: float, world_size: int):
        super().__init__()
        assert n_heads % world_size == 0 and n_kv_heads % world_size == 0
        self.local_heads = n_heads // world_size
        self.local_kv_heads = n_kv_heads // world_size
        self.head_dim = head_dim
        self.world_size = world_size

        self.q_proj = nn.Linear(hidden_size, self.local_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, self.local_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, self.local_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(self.local_heads * head_dim, hidden_size, bias=False)
        self.q_norm = RMSNorm(head_dim, eps=eps)
        self.k_norm = RMSNorm(head_dim, eps=eps)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        start_pos: int = 0,
    ) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        q = self.q_proj(x).view(bsz, seqlen, self.local_heads, self.head_dim)
        k = self.k_proj(x).view(bsz, seqlen, self.local_kv_heads, self.head_dim)
        v = self.v_proj(x).view(bsz, seqlen, self.local_kv_heads, self.head_dim)

        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if kv_cache is not None:
            k_buf, v_buf = kv_cache
            k_buf[:bsz, :, start_pos:start_pos + seqlen, :] = k
            v_buf[:bsz, :, start_pos:start_pos + seqlen, :] = v
            k_ctx = k_buf[:bsz, :, :start_pos + seqlen, :]
            v_ctx = v_buf[:bsz, :, :start_pos + seqlen, :]
        else:
            k_ctx, v_ctx = k, v

        attn = F.scaled_dot_product_attention(
            q, k_ctx, v_ctx,
            is_causal=(seqlen > 1),
            enable_gqa=(self.local_heads != self.local_kv_heads),
        )
        attn = attn.transpose(1, 2).contiguous().view(bsz, seqlen, self.local_heads * self.head_dim)
        out = self.o_proj(attn)
        if self.world_size > 1 and dist.is_initialized():
            dist.all_reduce(out, op=dist.ReduceOp.SUM)
        return out


class Qwen3MLPTP2(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, world_size: int):
        super().__init__()
        assert intermediate_size % world_size == 0
        self.local_inter = intermediate_size // world_size
        self.world_size = world_size
        self.gate_proj = nn.Linear(hidden_size, self.local_inter, bias=False)
        self.up_proj = nn.Linear(hidden_size, self.local_inter, bias=False)
        self.down_proj = nn.Linear(self.local_inter, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.gate_proj(x)) * self.up_proj(x)
        out = self.down_proj(h)
        if self.world_size > 1 and dist.is_initialized():
            dist.all_reduce(out, op=dist.ReduceOp.SUM)
        return out


class Qwen3LayerTP2(nn.Module):
    def __init__(self, cfg: dict[str, Any], world_size: int):
        super().__init__()
        eps = float(cfg.get("rms_norm_eps", 1e-6))
        self.input_layernorm = RMSNorm(cfg["hidden_size"], eps=eps)
        self.self_attn = Qwen3AttentionTP2(
            cfg["hidden_size"], cfg["num_attention_heads"], cfg["num_key_value_heads"],
            cfg["head_dim"], eps, world_size,
        )
        self.post_attention_layernorm = RMSNorm(cfg["hidden_size"], eps=eps)
        self.mlp = Qwen3MLPTP2(cfg["hidden_size"], cfg["intermediate_size"], world_size)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
        start_pos: int = 0,
    ) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, kv_cache=kv_cache, start_pos=start_pos)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class Qwen3TP2Model(nn.Module):
    def __init__(self, cfg: dict[str, Any], rank: int, world_size: int, max_seq: int = 2048):
        super().__init__()
        self.cfg = dict(cfg)
        self.rank = rank
        self.world_size = world_size
        self.max_seq = max_seq
        self.embed_tokens = nn.Embedding(cfg["vocab_size"], cfg["hidden_size"])
        self.layers = nn.ModuleList([Qwen3LayerTP2(cfg, world_size) for _ in range(cfg["num_hidden_layers"])])
        self.norm = RMSNorm(cfg["hidden_size"], eps=float(cfg.get("rms_norm_eps", 1e-6)))
        self.register_buffer("rope_cos", torch.empty(0), persistent=False)
        self.register_buffer("rope_sin", torch.empty(0), persistent=False)

    def init_rope(self, device: torch.device) -> None:
        cos, sin = precompute_rope(
            self.max_seq, self.cfg["head_dim"], float(self.cfg.get("rope_theta", 1000000.0)), device
        )
        self.rope_cos = cos
        self.rope_sin = sin

    def allocate_kv_cache(self, batch_size: int, max_seq: int, device: torch.device, dtype: torch.dtype) -> list[tuple[torch.Tensor, torch.Tensor]]:
        local_kv = self.cfg["num_key_value_heads"] // self.world_size
        hd = self.cfg["head_dim"]
        return [
            (
                torch.zeros((batch_size, local_kv, max_seq, hd), device=device, dtype=dtype),
                torch.zeros((batch_size, local_kv, max_seq, hd), device=device, dtype=dtype),
            )
            for _ in range(self.cfg["num_hidden_layers"])
        ]

    def forward_tokens(
        self,
        input_ids: torch.Tensor,
        kv_caches: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        start_pos: int = 0,
    ) -> torch.Tensor:
        seqlen = input_ids.shape[1]
        h = self.embed_tokens(input_ids)
        cos = self.rope_cos[start_pos:start_pos + seqlen]
        sin = self.rope_sin[start_pos:start_pos + seqlen]
        for idx, layer in enumerate(self.layers):
            cache = kv_caches[idx] if kv_caches is not None else None
            h = layer(h, cos, sin, kv_cache=cache, start_pos=start_pos)
        h_last = self.norm(h[:, -1:, :])
        return F.linear(h_last, self.embed_tokens.weight).squeeze(1)

    def forward(
        self,
        input_ids: torch.Tensor,
        kv_caches: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        start_pos: int = 0,
        decode_steps: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if decode_steps <= 0:
            logits = self.forward_tokens(input_ids, kv_caches=kv_caches, start_pos=start_pos)
            next_tok = logits.argmax(dim=-1, keepdim=True)
            return logits, next_tok

        cur_ids = input_ids
        pos = start_pos
        generated = []
        logits = None
        for _ in range(decode_steps):
            logits = self.forward_tokens(cur_ids, kv_caches=kv_caches, start_pos=pos)
            next_tok = logits.argmax(dim=-1, keepdim=True)
            generated.append(next_tok)
            cur_ids = next_tok
            pos += 1
        assert logits is not None
        return logits, torch.cat(generated, dim=-1)


def load_tp2_weights(model: Qwen3TP2Model, weights_dir: str | Path, device: torch.device, dtype: torch.dtype) -> None:
    """Load real pretrained Qwen3 safetensors shards directly into TP=2 slices."""
    from safetensors import safe_open

    wdir = Path(weights_dir)
    index_path = wdir / "model.safetensors.index.json"
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        shard_files = sorted(set(weight_map.values()))
    else:
        shard_files = [p.name for p in sorted(wdir.glob("*.safetensors"))]
    if not shard_files:
        raise FileNotFoundError(f"No .safetensors found under {wdir}")

    rank, ws = model.rank, model.world_size
    col_sharded = (".q_proj.weight", ".k_proj.weight", ".v_proj.weight", ".gate_proj.weight", ".up_proj.weight")
    row_sharded = (".o_proj.weight", ".down_proj.weight")
    params = dict(model.named_parameters())

    with torch.no_grad():
        for sf in shard_files:
            with safe_open(str(wdir / sf), framework="pt", device="cpu") as f:
                for key in f.keys():
                    local_key = key[len("model."):] if key.startswith("model.") else key
                    if local_key not in params:
                        continue
                    t = f.get_tensor(key)
                    if local_key.endswith(col_sharded):
                        chunk = t.shape[0] // ws
                        t = t[rank * chunk:(rank + 1) * chunk, :]
                    elif local_key.endswith(row_sharded):
                        chunk = t.shape[1] // ws
                        t = t[:, rank * chunk:(rank + 1) * chunk]
                    params[local_key].copy_(t.to(device=device, dtype=dtype))


def build_model(weights_dir: str | Path | None, rank: int, world_size: int,
                device: torch.device, max_seq: int = 2048,
                dtype: torch.dtype = torch.bfloat16) -> Qwen3TP2Model:
    if weights_dir is not None and (Path(weights_dir) / "config.json").is_file():
        cfg = json.loads((Path(weights_dir) / "config.json").read_text(encoding="utf-8"))
    else:
        # Lightweight deterministic fallback config for unit tests without downloaded weights.
        cfg = {
            "vocab_size": 1024, "hidden_size": 256, "intermediate_size": 512,
            "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
            "head_dim": 64, "rms_norm_eps": 1e-6, "rope_theta": 1000000.0,
        }
    model = Qwen3TP2Model(cfg, rank=rank, world_size=world_size, max_seq=max_seq).to(device=device, dtype=dtype)
    if weights_dir is not None:
        load_tp2_weights(model, weights_dir, device=device, dtype=dtype)
    else:
        torch.manual_seed(42)
        with torch.no_grad():
            for p in model.parameters():
                p.normal_(0.0, 0.02)
    model.init_rope(device)
    model.eval()
    return model


def make_prompt_ids(batch_size: int, seq_len: int, vocab_size: int, device: torch.device, seed: int = 2026) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randint(100, min(vocab_size, 50000), (batch_size, seq_len), generator=g, dtype=torch.long).to(device)


def main() -> None:
    mode = os.environ.get("M2_MODE", "prefill")
    weights_dir = os.environ.get("M2_WEIGHTS_DIR", "/home/ubuntu/models/Qwen3-4B")
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)

    model = build_model(weights_dir, rank, world_size, device, max_seq=2048, dtype=torch.bfloat16)

    with torch.no_grad():
        if mode == "prefill":
            ids = make_prompt_ids(4, 1024, model.cfg["vocab_size"], device)
            for _ in range(2):
                model(ids, kv_caches=None, start_pos=0, decode_steps=0)
            torch.cuda.synchronize()
            dist.barrier()
            t0 = time.perf_counter()
            logits, tok = model(ids, kv_caches=None, start_pos=0, decode_steps=0)
            torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) * 1000.0
            if rank == 0:
                print(f"M2 Qwen3-4B TP2 PREFILL baseline: {ms:.3f} ms | next_tok={tok.squeeze(-1).tolist()}")
        else:
            prompt_len, decode_steps = 512, 32
            prompt = make_prompt_ids(1, prompt_len, model.cfg["vocab_size"], device)
            kv = model.allocate_kv_cache(1, prompt_len + decode_steps + 16, device, torch.bfloat16)
            _, first_tok = model(prompt, kv_caches=kv, start_pos=0, decode_steps=0)
            # Warmup decode
            for _ in range(2):
                model(first_tok, kv_caches=kv, start_pos=prompt_len, decode_steps=decode_steps)
            torch.cuda.synchronize()
            dist.barrier()
            t0 = time.perf_counter()
            logits, gen = model(first_tok, kv_caches=kv, start_pos=prompt_len, decode_steps=decode_steps)
            torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) * 1000.0
            if rank == 0:
                print(f"M2 Qwen3-4B TP2 DECODE ({decode_steps} steps) baseline: {ms:.3f} ms ({ms/decode_steps:.2f} ms/tok) | first8={gen[0, :8].tolist()}")

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
