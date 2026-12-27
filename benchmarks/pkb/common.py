"""Shared loader wrapping unmodified official ParallelKernelBench reference problems."""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

PKB_ROOT = Path(os.environ.get("PKB_ROOT", "/home/ubuntu/external_repos/ParallelKernelBench"))

DTYPE_MAP = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}

PKB_TASKS: dict[str, dict[str, Any]] = {
    "pkb13_gemm_allreduce": {
        "problem_id": 13,
        "stem": "13_gemm_allreduce",
        "shape": [4096, 4096],
        "dtype": "bfloat16",
        "desc": "ParallelKernelBench #13: 2-GPU BF16 GEMM + AllReduce (M=4096, N=4096)",
    },
    "pkb16_gemm_reducescatter": {
        "problem_id": 16,
        "stem": "16_gemm_reducescatter",
        "shape": [4096, 4096],
        "dtype": "bfloat16",
        "desc": "ParallelKernelBench #16: 2-GPU BF16 GEMM + ReduceScatter (M=4096, N=4096)",
    },
    "pkb36_ulysses_seq2head": {
        "problem_id": 36,
        "stem": "36_ulysses_gather_seq_scatter_heads",
        "shape": [4096, 4096],
        "dtype": "bfloat16",
        "desc": "ParallelKernelBench #36: 2-GPU BF16 Ulysses Sequence-Parallel All-to-All (4096x4096)",
    },
    "pkb49_moe_ep_balanced": {
        "problem_id": 49,
        "stem": "49_moe_ep_balanced",
        "shape": [4096, 4096],
        "dtype": "bfloat16",
        "desc": "ParallelKernelBench #49: 2-GPU BF16 MoE Expert-Parallel Balanced All-to-All + Expert GEMM (4096x4096)",
    },
    "pkb54_ring_attention": {
        "problem_id": 54,
        "stem": "54_ring_attention",
        "shape": [4096, 4096],
        "dtype": "bfloat16",
        "desc": "ParallelKernelBench #54: 2-GPU BF16 Ring Attention P2P Send/Recv + FlashAttention (4096x4096)",
    },
    "pkb59_physicsnemo_rfft": {
        "problem_id": 59,
        "stem": "59_physicsnemo_distributed_rfft",
        "shape": [1024, 1024],
        "dtype": "bfloat16",
        "desc": "ParallelKernelBench #59: 2-GPU NVIDIA PhysicsNeMo Distributed 2D RFFT + All-to-All Transpose (1024x1024)",
    },
}


def _ensure_pkb_path() -> None:
    p = str(PKB_ROOT)
    if p not in sys.path:
        sys.path.insert(0, p)


def load_reference_solution(stem: str):
    _ensure_pkb_path()
    ref_py = PKB_ROOT / "reference" / f"{stem}.py"
    if not ref_py.is_file():
        raise FileNotFoundError(f"Missing ParallelKernelBench reference file: {ref_py}")
    spec = importlib.util.spec_from_file_location(f"pkb_ref_{stem}", str(ref_py))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.solution, ref_py.read_text(encoding="utf-8")


def make_pkb_inputs(
    *,
    problem_id: int,
    shape: tuple[int, ...],
    dtype_name: str,
    rank: int,
    world_size: int,
    device: torch.device | str,
    case_id: int = 0,
) -> tuple[Any, ...]:
    _ensure_pkb_path()
    from utils.input_output_tensors import create_input_tensor

    dev = torch.device(device)
    dt = DTYPE_MAP[dtype_name]
    out = create_input_tensor(
        rank=rank,
        world_size=world_size,
        problem_id=problem_id,
        base_shape=tuple(shape),
        dtype=dt,
        trial=case_id,
        device=dev,
    )
    return out if isinstance(out, tuple) else (out,)


class PkbReferenceModule(nn.Module):
    """Thin nn.Module wrapper around an official ParallelKernelBench `solution(*args)`."""

    def __init__(self, stem: str):
        super().__init__()
        self.stem = stem
        self._solution, _ = load_reference_solution(stem)

    def forward(self, *args: Any):
        return self._solution(*args)
