#!/usr/bin/env python3
"""Frozen InfraRSI runner wrapper for M1 MiniGPT-12L BF16 DDP (2 GPUs)."""
from __future__ import annotations

import argparse
import json
import os
import time

import torch
import torch.distributed as dist
import yaml

import train_step_mod


def make_step_batch(step: int, batch_size: int, seq_len: int, vocab_size: int, rank: int, device: torch.device):
    g = torch.Generator(device="cpu").manual_seed(4200 + 100 * step + rank)
    tokens = torch.randint(0, vocab_size, (batch_size, seq_len + 1), generator=g, dtype=torch.long)
    return tokens[:, :-1].to(device), tokens[:, 1:].to(device)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--steps", type=int, default=12)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    rt = cfg.get("runtime", {})
    if "nccl_p2p_disable" in rt:
        os.environ["NCCL_P2P_DISABLE"] = str(rt["nccl_p2p_disable"])
    if "nccl_buffsize" in rt:
        os.environ["NCCL_BUFFSIZE"] = str(rt["nccl_buffsize"])

    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    model, optimizer = train_step_mod.build_training_components(cfg, local_rank, device)
    probe_path = os.environ.get("INFRARSI_PROBE")
    pf = open(probe_path, "a", encoding="utf-8") if (probe_path and rank == 0) else None

    lr = float(cfg.get("optim", {}).get("lr", 1e-4))
    tokens_per_step = 4 * 512 * world

    for step in range(1, args.steps + 1):
        x, y = make_step_batch(step, batch_size=4, seq_len=512, vocab_size=8192, rank=rank, device=device)
        torch.cuda.synchronize()
        dist.barrier()
        t0 = time.perf_counter()
        loss = train_step_mod.train_step(model, optimizer, x, y)
        torch.cuda.synchronize()
        step_s = time.perf_counter() - t0
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        if grads:
            gnorm = float(torch.linalg.vector_norm(torch.stack([g.detach().float().norm() for g in grads])).item())
        else:
            gnorm = 0.0
        mem_gib = torch.cuda.max_memory_allocated(device) / (1024**3)
        loss_val = float(loss.detach().float().item())
        if rank == 0:
            print(
                f"step {step} | optim_step {step} | loss {loss_val:.6f} | grad_norm {gnorm:.6f} | lr {lr:.6e} | "
                f"tokens {tokens_per_step} | step_ms {step_s * 1000.0:.3f} | mem {mem_gib:.2f}GiB",
                flush=True,
            )
            if pf:
                pf.write(json.dumps({
                    "step": step,
                    "t": time.time(),
                    "loss": loss_val,
                    "grad_norm": gnorm,
                    "lr": lr,
                    "tokens": tokens_per_step,
                    "data": f"m1_step_{step}",
                }) + "\n")
                pf.flush()

    if pf:
        pf.close()
    if rank == 0:
        print("training done", flush=True)
    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
