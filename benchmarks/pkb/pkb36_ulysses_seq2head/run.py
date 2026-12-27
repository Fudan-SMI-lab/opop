"""ParallelKernelBench #36: 2-GPU BF16 Ulysses Sequence-Parallel All-to-All (4096x4096)."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist

_V8_ROOT = Path(__file__).resolve().parents[3]
if str(_V8_ROOT) not in sys.path:
    sys.path.insert(0, str(_V8_ROOT))
from benchmarks.pkb.common import PkbReferenceModule, make_pkb_inputs

PROBLEM_ID = 36
STEM = "36_ulysses_gather_seq_scatter_heads"
SHAPE = tuple([4096, 4096])
DTYPE_NAME = "bfloat16"


def build_model(device: torch.device | str = "cuda:0") -> PkbReferenceModule:
    return PkbReferenceModule(STEM).to(device=device).eval()


def make_inputs(rank: int = 0, world_size: int = 2, device: torch.device | str = "cuda:0", case_id: int = 0):
    return make_pkb_inputs(
        problem_id=PROBLEM_ID,
        shape=SHAPE,
        dtype_name=DTYPE_NAME,
        rank=rank,
        world_size=world_size,
        device=device,
        case_id=case_id,
    )


def main() -> None:
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    ws = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)

    model = build_model(device)
    inputs = make_inputs(rank=rank, world_size=ws, device=device, case_id=0)
    with torch.no_grad():
        for _ in range(2):
            out = model(*inputs)
        torch.cuda.synchronize()
        dist.barrier()
        t0 = time.perf_counter_ns()
        for _ in range(5):
            out = model(*inputs)
        torch.cuda.synchronize()
        dist.barrier()
        ms = (time.perf_counter_ns() - t0) / 5e6
    if rank == 0:
        shape_str = tuple(out.shape) if isinstance(out, torch.Tensor) else type(out).__name__
        print(f"[{STEM}] step_ms={ms:.3f} out={shape_str}")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
