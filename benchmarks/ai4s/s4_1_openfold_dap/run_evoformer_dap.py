"""S4.1 (AI4S Discipline 4: Structural Biology): Official OpenFold 2-GPU DAP Evoformer Stack.

Extracts the official `openfold.model.evoformer.EvoformerBlock` (aqlaboratory/openfold)
into a clean 2-GPU Dynamic Axial Parallelism (DAP) multi-block inference workload
with cross-rank sequence/MSA AllGather communication between blocks.
"""
from __future__ import annotations

import os
import sys
import time
import types
from pathlib import Path
import torch
import torch.distributed as dist
import torch.nn as nn

_OPENFOLD_ROOT = Path("/home/ubuntu/external_repos/openfold")
if _OPENFOLD_ROOT.is_dir() and str(_OPENFOLD_ROOT) not in sys.path:
    sys.path.insert(0, str(_OPENFOLD_ROOT))
# OpenFold imports optional compiled C++ attn_core_inplace_cuda at module load time
# even when pure-PyTorch attention is selected; stub only if absent.
if "attn_core_inplace_cuda" not in sys.modules:
    try:
        __import__("attn_core_inplace_cuda")
    except ModuleNotFoundError:
        sys.modules["attn_core_inplace_cuda"] = types.ModuleType("attn_core_inplace_cuda")

from openfold.model.evoformer import EvoformerBlock


class EvoformerDAP2GPU(nn.Module):
    """2-GPU Dynamic Axial Parallelism (DAP) stack of official OpenFold EvoformerBlocks.

    MSA tensor [N_msa, N_res, C_m] is sharded along N_msa across ranks; Pair tensor
    [N_res, N_res, C_z] is sharded along N_res across ranks. Each block performs
    cross-rank AllGather synchronization of the distributed MSA/Pair states before
    official Evoformer attention & triangular multiplicative updates, then re-shards.
    """

    def __init__(self, num_blocks: int = 2, c_m: int = 128, c_z: int = 64):
        super().__init__()
        self.blocks = nn.ModuleList([
            EvoformerBlock(
                c_m=c_m,
                c_z=c_z,
                c_hidden_msa_att=32,
                c_hidden_opm=32,
                c_hidden_mul=64,
                c_hidden_pair_att=32,
                no_heads_msa=4,
                no_heads_pair=4,
                transition_n=4,
                msa_dropout=0.0,
                pair_dropout=0.0,
                no_column_attention=False,
                opm_first=False,
                fuse_projection_weights=False,
                inf=1e9,
                eps=1e-8,
            )
            for _ in range(num_blocks)
        ])

    def forward(
        self,
        m_local: torch.Tensor,
        z_local: torch.Tensor,
        msa_mask: torch.Tensor,
        pair_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ws = dist.get_world_size() if dist.is_initialized() else 1
        rank = dist.get_rank() if dist.is_initialized() else 0
        m_loc, z_loc = m_local, z_local
        for blk in self.blocks:
            if ws > 1:
                m_parts = [torch.empty_like(m_loc) for _ in range(ws)]
                z_parts = [torch.empty_like(z_loc) for _ in range(ws)]
                dist.all_gather(m_parts, m_loc.contiguous())
                dist.all_gather(z_parts, z_loc.contiguous())
                m_full = torch.cat(m_parts, dim=0)
                z_full = torch.cat(z_parts, dim=0)
            else:
                m_full, z_full = m_loc, z_loc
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


def build_model(device: torch.device | str = "cuda:0") -> EvoformerDAP2GPU:
    torch.manual_seed(2026)
    model = EvoformerDAP2GPU(num_blocks=2, c_m=128, c_z=64).to(device=device, dtype=torch.float32)
    # AlphaFold2/OpenFold initializes residual output projections (`init="final"`) to exact zeros
    # for training step 0. Populate realistic non-zero trained-scale weights so inference executes
    # non-trivial Evoformer MSA/Pair updates rather than a degenerate identity map.
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.ndim >= 2 and float(p.abs().max().item()) == 0.0:
                p.normal_(0.0, 0.02)
            elif p.ndim == 1 and "bias" in name and float(p.abs().max().item()) == 0.0:
                p.normal_(0.0, 0.005)
    return model.eval()


def make_inputs(
    *,
    n_msa: int = 64,
    n_res: int = 256,
    c_m: int = 128,
    c_z: int = 64,
    rank: int = 0,
    world_size: int = 1,
    device: torch.device | str = "cuda:0",
    case_id: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(5100 + 67 * case_id)
    m_full = (torch.randn((n_msa, n_res, c_m), generator=g) * 0.25).to(device)
    z_full = (torch.randn((n_res, n_res, c_z), generator=g) * 0.25).to(device)
    msa_mask = torch.ones((n_msa, n_res), device=device, dtype=torch.float32)
    pair_mask = torch.ones((n_res, n_res), device=device, dtype=torch.float32)
    ms = n_msa // world_size
    zs = n_res // world_size
    return (
        m_full[rank * ms:(rank + 1) * ms].contiguous(),
        z_full[rank * zs:(rank + 1) * zs].contiguous(),
        msa_mask,
        pair_mask,
    )


def main() -> None:
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    ws = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)

    model = build_model(device)
    m_loc, z_loc, msa_mask, pair_mask = make_inputs(rank=rank, world_size=ws, device=device, case_id=0)
    with torch.no_grad():
        for _ in range(1):
            _ = model(m_loc, z_loc, msa_mask, pair_mask)
        torch.cuda.synchronize()
        dist.barrier()
        t0 = time.perf_counter_ns()
        mo, zo = model(m_loc, z_loc, msa_mask, pair_mask)
        torch.cuda.synchronize()
        ms = (time.perf_counter_ns() - t0) / 1e6
    if rank == 0:
        print(f"S4.1 OpenFold 2-GPU DAP Evoformer baseline: {ms:.3f} ms | m={tuple(mo.shape)} z={tuple(zo.shape)}")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
