"""Tiny exact CUDA evaluator adapter for the failed-quality native fixture.

Every quality observation is a complete nested tree of small CUDA tensors
backed by exact small-integer math: a synchronized NCCL all_reduce and
all_gather whose inputs depend on rank and continuous step, plus a persistent
reused CUDA buffer accumulated from the real collective results. The
evaluate-phase deviation declared through parameters offsets exactly one
derived tensor element on exactly one rank by +0.5 after the symmetric
collectives; the collective order itself is identical on all ranks and the
tolerance stays 0/0.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch


def local_contribution(rank: int, step: int) -> int:
    return 3 * (rank + 1) + 2 * step


def observation_tree(rank, world_size, step, reduced_total, gathered, buffer, bias):
    device = buffer.device
    return {
        "rank": rank,
        "step": step,
        "reduced": torch.tensor([reduced_total], dtype=torch.int64, device=device),
        "gathered": torch.tensor(list(gathered), dtype=torch.int64, device=device),
        "buffer": buffer,
        "derived": {
            "quarters": torch.tensor([reduced_total * 0.25 + bias, step * 0.5],
                                     dtype=torch.float32, device=device),
            "tokens": torch.tensor([step, rank + step, reduced_total],
                                   dtype=torch.int64, device=device),
            "mask": torch.tensor([step % 2 == 1, rank == world_size - 1],
                                 dtype=torch.bool, device=device),
            "label": f"rank-{rank}-step-{step}",
            "cycle": ("pair", 2 * step, [0.5, -1.5], None),
        },
    }


def _flush(state):
    state["log_path"].write_text(json.dumps(state["events"]), encoding="utf-8")


def _event(state, payload):
    state["events"].append(payload)
    if payload["event"] != "run":
        _flush(state)


def prepare(context, request):
    rank = context["rank"]
    parameters = context.get("parameters", {})
    deviate = parameters.get("action") == "evaluate" and parameters.get("deviate_rank") == rank
    state = {"rank": rank, "world_size": context["world_size"], "device": context["device"],
             "step": 0, "buffer": torch.zeros(4, dtype=torch.float32, device=context["device"]),
             "bias": float(parameters.get("deviation", 0.0)) if deviate else 0.0,
             "mode": "quality", "events": [],
             "log_path": Path(context["output"]) / f"adapter-log-rank-{rank}.json"}
    _event(state, {"event": "prepare", "device": str(context["device"]), "bias": state["bias"],
                   "deviate": deviate, "mode": state["mode"]})
    return state


def reset(state):
    _event(state, {"event": "reset", "mode": state["mode"]})
    state["step"] = 0
    state["buffer"].zero_()


def run(state):
    step = state["step"] + 1
    state["step"] = step
    rank, world, device = state["rank"], state["world_size"], state["device"]
    local = local_contribution(rank, step)
    reduced = torch.tensor([local], dtype=torch.int64, device=device)
    torch.distributed.all_reduce(reduced, op=torch.distributed.ReduceOp.SUM)
    gathered = [torch.empty(1, dtype=torch.int64, device=device) for _ in range(world)]
    torch.distributed.all_gather(gathered, torch.tensor([local], dtype=torch.int64, device=device))
    total = int(reduced.item())
    values = [int(part.item()) for part in gathered]
    state["buffer"].add_(float(total))
    _event(state, {"event": "run", "mode": state["mode"], "step": step, "local": local,
                   "reduced": total, "gathered": values, "bias": state["bias"]})
    return {"step": step, "reduced_total": total, "gathered": values,
            "buffer": state["buffer"], "bias": state["bias"]}


def observe(state, result):
    tree = observation_tree(state["rank"], state["world_size"], result["step"],
                            result["reduced_total"], result["gathered"],
                            state["buffer"], result["bias"])
    tensors = {}

    def scan(value, path):
        if isinstance(value, torch.Tensor):
            tensors[path] = {"device": str(value.device), "dtype": str(value.dtype),
                             "shape": list(value.shape)}
        elif isinstance(value, dict):
            for key, item in value.items():
                scan(item, f"{path}.{key}")
        elif isinstance(value, (list, tuple)):
            for index, item in enumerate(value):
                scan(item, f"{path}[{index}]")

    scan(tree, "output")
    _event(state, {"event": "observe", "mode": state["mode"], "step": result["step"],
                   "buffer_ptr": state["buffer"].data_ptr(), "tensors": tensors,
                   "all_cuda": all(info["device"].startswith("cuda") for info in tensors.values())})
    return tree


def metrics(state, result, elapsed_ms):
    _event(state, {"event": "metrics", "mode": state["mode"], "step": result["step"]})
    return {"elapsed_ms": float(elapsed_ms), "collective_total": float(result["reduced_total"])}


def models(state):
    return {"persistent_cuda_buffer": f"float32(4) on {state['device']}"}


def set_mode(state, mode):
    _event(state, {"event": "set_mode", "mode": mode})
    state["mode"] = mode
