"""2-GPU PyTorch DistributedDataParallel (DDP) GPT-style Transformer training step.

Pure standard PyTorch + torch.distributed workload (zero framework imports,
zero optimization hints). Exercises full forward, cross-entropy loss, backward
with DDP gradient AllReduce, and AdamW parameter update.
"""
from __future__ import annotations

import math
import os
import time
import torch
import torch.distributed as dist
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


def make_batch(batch_size: int, seq_len: int, vocab_size: int, rank: int, device: torch.device):
    g = torch.Generator(device="cpu").manual_seed(4200 + rank)
    tokens = torch.randint(0, vocab_size, (batch_size, seq_len + 1), generator=g, dtype=torch.long)
    return tokens[:, :-1].to(device), tokens[:, 1:].to(device)


def train_step(ddp_model: nn.Module, optimizer: torch.optim.Optimizer,
               x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    optimizer.zero_grad(set_to_none=True)
    logits = ddp_model(x)
    loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
    loss.backward()
    optimizer.step()
    return loss


def main():
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    torch.manual_seed(2026)
    base = MiniGPT(vocab_size=8192, seq_len=512, n_layer=12, n_head=12, n_embd=768).to(device=device, dtype=torch.bfloat16)
    ddp_model = DDP(base, device_ids=[local_rank])
    optimizer = torch.optim.AdamW(ddp_model.parameters(), lr=1e-4, weight_decay=0.01)
    x, y = make_batch(batch_size=4, seq_len=512, vocab_size=8192, rank=rank, device=device)

    for _ in range(2):
        _ = train_step(ddp_model, optimizer, x, y)
    torch.cuda.synchronize()
    dist.barrier()
    t0 = time.perf_counter_ns()
    loss = train_step(ddp_model, optimizer, x, y)
    torch.cuda.synchronize()
    ms = (time.perf_counter_ns() - t0) / 1e6
    if rank == 0:
        print(f"M1 MiniGPT-12L BF16 DDP baseline: {ms:.3f} ms | loss={float(loss):.5f}")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
