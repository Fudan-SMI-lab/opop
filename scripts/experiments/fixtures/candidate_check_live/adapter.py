"""Original evaluator adapter for the tiny seeded CPU projection workload.

The adapter preserves the frozen source (tiny_workload.py) semantics: prepare()
materializes the seeded task data, reset() restores the two-value state protocol
(step index and accumulator), and run() advances exactly one stateful projection
step per invocation so two consecutive calls after reset reproduce steps 0 and 1
deterministically. Observations carry the complete projection output, the
accumulator, the step index and the accumulator checksum; metrics expose the
frozen objective workload_ms in its native unit.
"""
from __future__ import annotations

import torch
from torch import nn

import tiny_workload as source_workload


class SourceProjection(nn.Module):
    """The source's single projection module: linear(value, weight, bias)."""

    def __init__(self, weight, bias):
        super().__init__()
        self.weight = nn.Parameter(weight)
        self.register_buffer("bias", bias)

    def forward(self, value):
        return source_workload.project(self.weight, self.bias, value)


def prepare(context, request):
    workload = request["workload"]
    weight, bias, inputs, buffer = source_workload.initial_state(
        workload["seed"], workload["feature_width"], workload["batch"], workload["stateful_steps"])
    return {"model": SourceProjection(weight, bias), "inputs": inputs,
            "initial_buffer": buffer.clone(), "buffer": buffer.clone(), "step": 0,
            "device": context["device"]}


def reset(state):
    state["step"] = 0
    state["buffer"] = state["initial_buffer"].clone()


def run(state):
    step = state["step"]
    value = state["inputs"][step % len(state["inputs"])]
    with torch.no_grad():
        projection = state["model"](value)
        state["buffer"] = source_workload.accumulate(state["buffer"], projection, step)
        scaled = source_workload.scale(projection, step)
    state["step"] = step + 1
    return scaled


def observe(state, result):
    return {"projection": result.detach().clone(),
            "accumulator": state["buffer"].detach().clone(),
            "step": int(state["step"]),
            "accumulator_sum": float(state["buffer"].sum())}


def metrics(state, result, elapsed_ms):
    return {"workload_ms": float(elapsed_ms), "elements": float(result.numel())}


def models(state):
    return {"net": state["model"]}
