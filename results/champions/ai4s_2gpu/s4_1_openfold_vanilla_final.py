"""Candidate: eliminate the redundant inter-block AllGather in the 2-GPU DAP Evoformer stack.

Observed mechanism (from the frozen discovery + nsys evidence):
  Each rank runs the *identical* official EvoformerBlock on the *identical* full
  [n_msa, n_res, c_m]/[n_res, n_res, c_z] tensors (identical weights from the frozen
  seed policy, identical gathered inputs), so the full block output m_out/z_out exists
  completely in every rank's own memory. The parent loop nevertheless AllGathers the
  re-sharded block output before the next block: the NCCL AllGather RING_LL kernels
  (~0.9 ms for the 4 MiB MSA shard, ~1.9 ms for the 8 MiB Pair shard per launch per
  rank) re-transfer data the receiving rank already holds, and both cat kernels plus
  the intermediate re-shard serve only that re-transfer.

Replacement (module target `evoformer_dap`, phase `run`):
  * Block 0 keeps the parent's cross-rank AllGather exactly (the initial MSA/Pair
    shards are genuinely rank-local: same buffers, same order, same phase label).
  * Blocks >= 1 reconstruct the full block input directly from the rank's own full
    previous output (m_out/z_out), skipping the AllGather, the cat and the dead
    intermediate re-shard. The gathered tensor and the reconstructed tensor carry
    identical values up to cross-rank kernel determinism; the official EvoformerBlock
    call, its arguments and the final re-shard are statement-for-statement unchanged.
  * Phase labels (block_i_allgather / block_i_evoformer) are preserved for every
    surviving parent region; only the eliminated region loses its label.

No state, no lazy capture, no persistent buffers, no extra collectives: both ranks
execute the identical decision, so the collective sequence stays symmetric. If the
dispatcher's signature guard ever falls back, the untouched parent forward runs and
the output stays correct (only the speedup is lost).
"""
from __future__ import annotations

from contextlib import nullcontext

import torch
import torch.distributed as dist

_ROOT_TARGET = "evoformer_dap"

try:  # discovery phase labels, exactly like the frozen adapter uses them
    from kernel_optimizer.project.discovery import phase as _discovery_phase
except Exception:  # plain CPU inspection without the framework
    _discovery_phase = None


def _phase(name: str):
    if _discovery_phase is not None:
        return _discovery_phase(name)
    return nullcontext()


def _make_forward(model):
    blocks = list(model.blocks)

    def forward(m_local, z_local, msa_mask, pair_mask):
        ws = dist.get_world_size() if dist.is_initialized() else 1
        rank = dist.get_rank() if dist.is_initialized() else 0
        m_out = z_out = None
        for index, blk in enumerate(blocks):
            if index == 0:
                # Genuine cross-rank AllGather of the DAP-sharded inputs, verbatim.
                if ws > 1:
                    with _phase(f"block_{index}_allgather"):
                        m_parts = [torch.empty_like(m_local) for _ in range(ws)]
                        z_parts = [torch.empty_like(z_local) for _ in range(ws)]
                        dist.all_gather(m_parts, m_local.contiguous())
                        dist.all_gather(z_parts, z_local.contiguous())
                        m_full = torch.cat(m_parts, dim=0)
                        z_full = torch.cat(z_parts, dim=0)
                else:
                    m_full, z_full = m_local, z_local
            else:
                # Every rank already computed and holds the identical full previous
                # block output; the parent's AllGather + cat would return exactly it.
                m_full = m_out if m_out.is_contiguous() else m_out.contiguous()
                z_full = z_out if z_out.is_contiguous() else z_out.contiguous()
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
            return (m_out[rank * ms:(rank + 1) * ms].contiguous(),
                    z_out[rank * zs:(rank + 1) * zs].contiguous())
        return m_out, z_out

    return forward


def build(context):
    """Return {call_id: callable} for the observed `evoformer_dap` root forward."""
    models = context["models"]
    if _ROOT_TARGET not in models:
        raise ValueError(f"candidate requires the {_ROOT_TARGET!r} model in context['models']")
    model = models[_ROOT_TARGET]
    if not hasattr(model, "blocks"):
        raise ValueError(f"model {_ROOT_TARGET!r} has no 'blocks' ModuleList")

    def is_root_site(spec):
        return (spec.get("kind") == "module"
                and str(spec.get("target", "")).partition(".")[0] == _ROOT_TARGET)

    declaration = context.get("replacement_calls")
    specs = context["targets"]
    if declaration is not None:
        chosen = []
        for ident in declaration:
            spec = specs.get(ident)
            if spec is None or not is_root_site(spec):
                raise ValueError(
                    f"declared replacement site {ident!r} is not the {_ROOT_TARGET!r} root "
                    f"forward this candidate implements")
            chosen.append(ident)
        if len(set(chosen)) != len(chosen):
            raise ValueError("duplicate declared replacement sites for one physical forward")
    else:
        candidates = sorted(ident for ident, spec in specs.items() if is_root_site(spec))
        if not candidates:
            raise ValueError(f"no observed {_ROOT_TARGET!r} module site in this rank's targets")
        # One physical module forward per phase; installing two variants for the
        # same (owner, phase) is ambiguous, so exactly one site is replaced.
        chosen = [candidates[0]]
    return {ident: _make_forward(model) for ident in chosen}
