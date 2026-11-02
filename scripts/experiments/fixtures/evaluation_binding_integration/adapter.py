"""Deterministic generic Torch fixture adapter for the evaluator integration regression.

Current inputs change across continuous steps, every run performs real two-rank
collectives on the worker's own process group, and all observations are exact
small integer-valued float32 values so expected results can be calculated
independently. The adapter holds no cache, optimizer or pretrained weights.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn

WIDTH = 6
RANDINT_HIGH = 50


class FixtureNet(nn.Module):
    def __init__(self, partner: torch.Tensor):
        super().__init__()
        self.register_buffer("partner", partner)

    def forward(self, local: torch.Tensor) -> torch.Tensor:
        return torch.add(local, self.partner)


def _draw(key: int) -> torch.Tensor:
    generator = torch.Generator("cpu").manual_seed(key)
    return torch.randint(0, RANDINT_HIGH, (WIDTH,), generator=generator).to(torch.float32)


def _tensor_bytes(state: dict) -> int:
    total = 0
    for buffer in state["model"].buffers():
        total += buffer.numel() * buffer.element_size()
    for value in state["last"].values():
        if isinstance(value, torch.Tensor):
            total += value.numel() * value.element_size()
    return total


def prepare(context: dict, request: dict) -> dict:
    if not (dist.is_available() and dist.is_initialized()):
        raise RuntimeError("fixture requires the worker's initialized process group")
    fixture = request["fixture"]
    rank = int(context["rank"])
    partner = _draw(int(fixture["seed"]) + 7919 * (rank + 1)).to(context["device"])
    return {"rank": rank, "world_size": int(context["world_size"]), "device": context["device"],
            "seed": int(fixture["seed"]), "step": 0, "mode": None, "last": {},
            "model": FixtureNet(partner).to(context["device"]),
            "record_path": Path(fixture["record_path"])}


def reset(state: dict) -> None:
    state["step"] = 0
    state["last"] = {}


def set_mode(state: dict, name: str) -> None:
    state["mode"] = name


def run(state: dict) -> dict:
    if not (dist.is_available() and dist.is_initialized()):
        raise RuntimeError("fixture requires the worker's initialized process group")
    state["step"] += 1
    step = state["step"]
    local = _draw(state["seed"] * 1000 + step * 10 + state["rank"]).to(state["device"])
    shifted = state["model"](local)
    reduced = shifted.clone()
    dist.all_reduce(reduced, op=dist.ReduceOp.SUM)
    parts = [torch.empty_like(local) for _ in range(state["world_size"])]
    dist.all_gather(parts, local)
    gathered = torch.stack(parts)
    result = {"step": step, "rank": state["rank"], "local": local, "shifted": shifted,
              "reduced": reduced, "gathered": gathered, "checksum": reduced.sum()}
    state["last"] = result
    return result


def observe(state: dict, result: dict) -> dict:
    observation = {"step": int(result["step"]), "rank": int(result["rank"]), "local": result["local"],
                   "shifted": result["shifted"], "reduced": result["reduced"],
                   "gathered": result["gathered"], "checksum": result["checksum"]}
    record = {key: (value.detach().cpu().tolist() if isinstance(value, torch.Tensor) else value)
              for key, value in observation.items()}
    record["phase"] = state["mode"]
    record["tensor_state_bytes"] = _tensor_bytes(state)
    with state["record_path"].open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record) + "\n")
    return observation


def metrics(state: dict, result: dict, elapsed: float) -> dict:
    return {"fixture.step": float(state["step"]),
            "fixture.observed_elements": float(WIDTH * (3 + state["world_size"]) + 3),
            "fixture.tensor_state_bytes": float(_tensor_bytes(state))}


def models(state: dict) -> dict:
    return {"net": state["model"]}
