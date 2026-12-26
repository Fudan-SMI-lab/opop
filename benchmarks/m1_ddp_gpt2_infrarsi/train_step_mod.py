"""Mutable model + DDP train_step module for InfraRSI on M1 MiniGPT-12L BF16 (2 GPUs).

Identical architecture and initial weights/batches to `benchmarks/m1_ddp_gpt2/train.py`.
InfraRSI may tune config knobs AND freely optimize this module (fused kernels, custom
communication overlap, compiled graphs, memory layout) while preserving loss/grad_norm
and parameter semantics within tolerance 0.01.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP


class CausalSelfAttention(nn.Module):
    def __init__(self, n_embd: int, n_head: int):
        super().__init__()
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.qkv = nn.Linear(n_embd, 3 * n_embd, bias=False)
        self.proj = nn.Linear(n_embd, n_embd, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_head, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(y.transpose(1, 2).contiguous().view(B, T, C))


class MLP(nn.Module):
    def __init__(self, n_embd: int):
        super().__init__()
        self.fc1 = nn.Linear(n_embd, 4 * n_embd, bias=False)
        self.fc2 = nn.Linear(4 * n_embd, n_embd, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, n_embd: int, n_head: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head)
        self.ln2 = nn.LayerNorm(n_embd)
        self.mlp = MLP(n_embd)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class MiniGPT(nn.Module):
    def __init__(self, vocab_size: int = 8192, seq_len: int = 512,
                 n_layer: int = 12, n_head: int = 12, n_embd: int = 768):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, n_embd)
        self.pos_emb = nn.Embedding(seq_len, n_embd)
        self.blocks = nn.ModuleList([Block(n_embd, n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        for blk in self.blocks:
            x = blk(x)
        return self.lm_head(self.ln_f(x))


def build_training_components(cfg: dict, local_rank: int, device: torch.device):
    torch.manual_seed(2026)
    base = MiniGPT(vocab_size=8192, seq_len=512, n_layer=12, n_head=12, n_embd=768).to(
        device=device, dtype=torch.bfloat16
    )
    ddp_cfg = cfg.get("ddp", {})
    opt_cfg = cfg.get("optim", {})
    rt_cfg = cfg.get("runtime", {})
    if rt_cfg.get("allow_tf32", False):
        torch.backends.cuda.matmul.allow_tf32 = True
    model = DDP(
        base,
        device_ids=[local_rank],
        bucket_cap_mb=int(ddp_cfg.get("bucket_cap_mb", 25)),
        gradient_as_bucket_view=bool(ddp_cfg.get("gradient_as_bucket_view", False)),
        static_graph=bool(ddp_cfg.get("static_graph", False)),
        find_unused_parameters=bool(ddp_cfg.get("find_unused_parameters", False)),
    )
    if bool(rt_cfg.get("torch_compile", False)):
        model = torch.compile(model, mode=str(rt_cfg.get("compile_mode", "default")))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(opt_cfg.get("lr", 1e-4)),
        weight_decay=float(opt_cfg.get("weight_decay", 0.01)),
        fused=bool(opt_cfg.get("fused_adamw", False)),
    )
    return model, optimizer


def train_step(ddp_model: nn.Module, optimizer: torch.optim.Optimizer,
               x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    optimizer.zero_grad(set_to_none=True)
    logits = ddp_model(x)
    loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
    loss.backward()
    optimizer.step()
    return loss
