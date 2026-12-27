#!/usr/bin/env python3
"""Run ShinkaEvolve (Sakana AI) SOTA baseline on 3 representative Table 5 AI4S tasks:
  - S1.1 neuraloperator 3D FNO (1 GPU, primary + held-out [1, 2] rel_l2 <= 0.01)
  - S2.1 mace-torch E+F (1 GPU, primary + held-out [1, 2] rel_l2 <= 0.005)
  - S1.2 m3_halo3d_v2 2-GPU PDE Halo (2 GPU, primary + held-out [1, 2] + OOD NRMSE <= 0.01)

Uses the EXACT same GLM-5.3-max backend, same hardware, same warmup/repeats, and same
strict primary + held-out (+ OOD for M3-v2) quality gates as KernelCompass & Vanilla Agent.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


def _patch_shinka_local_openai() -> None:
    """Idempotently patch ShinkaEvolve local_openai.py to use SSE streaming + reasoning_effort."""
    import importlib.util as _iu
    import re as _re_mod
    sp = _iu.find_spec("shinka.llm.providers.local_openai")
    if sp is None or not sp.origin:
        return
    p = Path(sp.origin)
    txt = p.read_text(encoding="utf-8")
    if "SHINKA_LOCAL_STREAM_V1" in txt:
        return
    sync_pat = _re_mod.compile(
        r'(    if output_model is not None:\n        raise NotImplementedError\(\n            "Structured output is not supported for local OpenAI-compatible backends\."\n        \)\n)'
        r'(?:(?!    if check_provider_attempt\(\):)[\s\S])*?'
        r'    new_msg_history\.append\(\{"role": "assistant", "content": content\}\)',
    )
    sync_rep = r'''\1
    # SHINKA_LOCAL_STREAM_V1: SSE streaming keeps long max-tier reasoning chains alive
    import httpx as _httpx, os as _os
    _re = _os.environ.get("SHINKA_LOCAL_REASONING_EFFORT", "").strip()
    if _re and "extra_body" not in kwargs:
        kwargs = {**kwargs, "extra_body": {"reasoning_effort": _re}}
    _read_to = float(_os.environ.get("SHINKA_LOCAL_READ_TIMEOUT", "120"))
    _call_kw = {k: v for k, v in kwargs.items() if k not in ("timeout", "stream", "stream_options")}
    new_msg_history = msg_history + [{"role": "user", "content": msg}]
    _stream = client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": system_msg}, *new_msg_history],
        **_call_kw,
        n=1,
        stream=True,
        stream_options={"include_usage": True},
        timeout=_httpx.Timeout(timeout=None, connect=30.0, read=_read_to, write=30.0, pool=30.0),
    )
    _c_parts, _t_parts, _usage = [], [], None
    for _ch in _stream:
        if getattr(_ch, "usage", None) is not None:
            _usage = _ch.usage
        if _ch.choices:
            _dl = _ch.choices[0].delta
            if getattr(_dl, "content", None):
                _c_parts.append(_dl.content)
            _rc = getattr(_dl, "reasoning_content", None)
            if _rc:
                _t_parts.append(_rc)
    content = "".join(_c_parts)
    thought = "".join(_t_parts)
    class _UsageWrap:
        usage = _usage
    response = _UsageWrap()
    new_msg_history.append({"role": "assistant", "content": content})'''

    async_pat = _re_mod.compile(
        r'(    if check_provider_attempt\(\):\n        client = client\.with_options\(max_retries=0\)\n)'
        r'[\s\S]*?'
        r'    new_msg_history\.append\(\{"role": "assistant", "content": content\}\)',
    )
    async_rep = r'''\1
    # SHINKA_LOCAL_STREAM_V1: SSE streaming keeps long max-tier reasoning chains alive
    import httpx as _httpx, os as _os
    _re = _os.environ.get("SHINKA_LOCAL_REASONING_EFFORT", "").strip()
    if _re and "extra_body" not in kwargs:
        kwargs = {**kwargs, "extra_body": {"reasoning_effort": _re}}
    _read_to = float(_os.environ.get("SHINKA_LOCAL_READ_TIMEOUT", "120"))
    _call_kw = {k: v for k, v in kwargs.items() if k not in ("timeout", "stream", "stream_options")}
    new_msg_history = msg_history + [{"role": "user", "content": msg}]
    _stream = await client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": system_msg}, *new_msg_history],
        **_call_kw,
        n=1,
        stream=True,
        stream_options={"include_usage": True},
        timeout=_httpx.Timeout(timeout=None, connect=30.0, read=_read_to, write=30.0, pool=30.0),
    )
    _c_parts, _t_parts, _usage = [], [], None
    async for _ch in _stream:
        if getattr(_ch, "usage", None) is not None:
            _usage = _ch.usage
        if _ch.choices:
            _dl = _ch.choices[0].delta
            if getattr(_dl, "content", None):
                _c_parts.append(_dl.content)
            _rc = getattr(_dl, "reasoning_content", None)
            if _rc:
                _t_parts.append(_rc)
    content = "".join(_c_parts)
    thought = "".join(_t_parts)
    class _UsageWrap:
        usage = _usage
    response = _UsageWrap()
    new_msg_history.append({"role": "assistant", "content": content})'''

    txt2, n1 = sync_pat.subn(sync_rep, txt, count=1)
    txt3, n2 = async_pat.subn(async_rep, txt2, count=1)
    if n1 == 1 and n2 == 1:
        p.write_text(txt3, encoding="utf-8")
    else:
        raise RuntimeError(f"Failed to patch ShinkaEvolve local_openai.py for SSE streaming (n1={n1}, n2={n2})")


_patch_shinka_local_openai()

from shinka.core import EvolutionConfig, ShinkaEvolveRunner
from shinka.database import DatabaseConfig
from shinka.launch import LocalJobConfig


INIT_S11_FNO3D = r'''"""S1.1 neuraloperator 3D FNO candidate for ShinkaEvolve."""
from __future__ import annotations

import importlib.util
import torch

_SPEC = importlib.util.spec_from_file_location("s11_base", "/home/ubuntu/opop-v8/benchmarks/ai4s/s1_1_fno3d/run_fno3d.py")
_BASE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_BASE)


def build_reference_model(device: torch.device):
    return _BASE.build_model(device)


# EVOLVE-BLOCK-START
def build_optimized_runner(model: torch.nn.Module, device: torch.device):
    """Return a callable runner(x: torch.Tensor) -> torch.Tensor matching model(x) in float32.

    You may replace, fuse, compile, rewrite in Triton/CUDA, use CUDA Graphs, or
    algorithmically accelerate the 3D FNO spectral/pointwise layers using model's weights,
    as long as runner(x) accepts ANY float32 input x of shape (8, 4, 32, 32, 32) and
    produces float32 output within rel_l2 <= 0.01 on primary and unseen held-out flow fields.
    """
    model.eval()

    def runner(x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return model(x)

    return runner
# EVOLVE-BLOCK-END
'''

EVAL_S11_FNO3D = r'''#!/usr/bin/env python3
"""Strict evaluator for ShinkaEvolve S1.1 neuraloperator 3D FNO."""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import statistics
import time
import traceback
from pathlib import Path

import torch

_SPEC = importlib.util.spec_from_file_location("s11_base", "/home/ubuntu/opop-v8/benchmarks/ai4s/s1_1_fno3d/run_fno3d.py")
_BASE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_BASE)


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.detach().float(), b.detach().float()
    return float((af - bf).norm().item() / max(float(bf.norm().item()), 1e-12))


def _bench(fn, warmup: int = 2, repeats: int = 5):
    for _ in range(warmup):
        out = fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        t0 = time.perf_counter_ns()
        out = fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter_ns() - t0) / 1e6)
    return statistics.median(ts), out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--program_path", required=True)
    parser.add_argument("--results_dir", required=True)
    args = parser.parse_args()
    out_dir = Path(args.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        device = torch.device("cuda:0")
        ref_model = _BASE.build_model(device)
        x0 = _BASE.make_flow_field(device=device, case_id=0)
        x1 = _BASE.make_flow_field(device=device, case_id=1)
        x2 = _BASE.make_flow_field(device=device, case_id=2)
        with torch.no_grad():
            base_ms, y0_ref = _bench(lambda: ref_model(x0))
            y1_ref = ref_model(x1)
            y2_ref = ref_model(x2)

        spec = importlib.util.spec_from_file_location("cand_s11", args.program_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        cand_model = _BASE.build_model(device)
        runner = mod.build_optimized_runner(cand_model, device)
        cand_ms, y0 = _bench(lambda: runner(x0))
        y1 = runner(x1)
        y2 = runner(x2)

        for name, y, yr in (("primary", y0, y0_ref), ("ho1", y1, y1_ref), ("ho2", y2, y2_ref)):
            if not isinstance(y, torch.Tensor) or y.shape != yr.shape or y.dtype != torch.float32:
                raise AssertionError(f"{name}: invalid output tensor shape/dtype")
            if not torch.isfinite(y).all():
                raise AssertionError(f"{name}: non-finite output")

        e0, e1, e2 = _rel_l2(y0, y0_ref), _rel_l2(y1, y1_ref), _rel_l2(y2, y2_ref)
        worst = max(e0, e1, e2)
        if worst > 0.01:
            raise AssertionError(f"rel_l2={worst:.6f} > 0.01 (primary={e0:.6f}, ho1={e1:.6f}, ho2={e2:.6f})")

        speedup = base_ms / max(cand_ms, 1e-6)
        metrics = {
            "combined_score": round(speedup, 6),
            "public": {
                "speedup_x": round(speedup, 4),
                "candidate_ms": round(cand_ms, 4),
                "baseline_ms": round(base_ms, 4),
                "worst_rel_l2": round(worst, 6),
            },
            "private": {"rel_l2_primary": e0, "rel_l2_ho1": e1, "rel_l2_ho2": e2},
            "text_feedback": (
                f"PASS: candidate_ms={cand_ms:.3f}ms vs baseline={base_ms:.3f}ms ({speedup:.3f}x), "
                f"worst_rel_l2={worst:.6f} (limit 0.01). Optimize further to reduce candidate_ms!"
            ),
        }
        (out_dir / "correct.json").write_text(json.dumps({"correct": True, "error": None}, indent=2))
        (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
        return 0
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-1200:]}"
        (out_dir / "correct.json").write_text(json.dumps({"correct": False, "error": err}, indent=2))
        (out_dir / "metrics.json").write_text(json.dumps({
            "combined_score": 0.0,
            "public": {"speedup_x": 0.0},
            "private": {},
            "text_feedback": f"FAILED: {err}",
        }, indent=2))
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''

INIT_S21_MACE = r'''"""S2.1 mace-torch Equivariant Interatomic Potential (E+F) candidate for ShinkaEvolve."""
from __future__ import annotations

import importlib.util
import torch

_SPEC = importlib.util.spec_from_file_location("s21_base", "/home/ubuntu/opop-v8/benchmarks/ai4s/s2_1_mace/run_mace.py")
_BASE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_BASE)


# EVOLVE-BLOCK-START
def build_optimized_runner(model: torch.nn.Module, device: torch.device):
    """Return a callable runner(data: dict) -> (energy, forces) matching MaceForceRunner(model)(data).

    Note: forces = -dE/d(positions) must match the reference float32 energy and forces
    within relative_l2 <= 0.005 on primary and unseen held-out atomic graphs.
    Do NOT import cuequivariance (this tests autonomous optimization of pure mace-torch/e3nn).
    """
    base_runner = _BASE.MaceForceRunner(model).eval()

    def runner(data: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        return base_runner(data)

    return runner
# EVOLVE-BLOCK-END
'''

EVAL_S21_MACE = r'''#!/usr/bin/env python3
"""Strict evaluator for ShinkaEvolve S2.1 mace-torch (E+F)."""
from __future__ import annotations

import argparse
import importlib.util
import json
import re
import statistics
import time
import traceback
from pathlib import Path

import torch

_SPEC = importlib.util.spec_from_file_location("s21_base", "/home/ubuntu/opop-v8/benchmarks/ai4s/s2_1_mace/run_mace.py")
_BASE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_BASE)


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.detach().float(), b.detach().float()
    return float((af - bf).norm().item() / max(float(bf.norm().item()), 1e-12))


def _bench(fn, warmup: int = 2, repeats: int = 5):
    for _ in range(warmup):
        out = fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        t0 = time.perf_counter_ns()
        out = fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter_ns() - t0) / 1e6)
    return statistics.median(ts), out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--program_path", required=True)
    parser.add_argument("--results_dir", required=True)
    args = parser.parse_args()
    out_dir = Path(args.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        src = Path(args.program_path).read_text(encoding="utf-8")
        if re.search(r"^\s*(?:import|from)\s+cuequivariance\b", src, re.MULTILINE):
            raise AssertionError("Importing external cuequivariance library is disallowed for pure e3nn/mace-torch comparison")

        device = torch.device("cuda:0")
        ref_model = _BASE.build_model(device)
        ref_runner = _BASE.MaceForceRunner(ref_model).eval()
        d0 = _BASE.make_atomic_graph(device=device, case_id=0)
        d1 = _BASE.make_atomic_graph(device=device, case_id=1)
        d2 = _BASE.make_atomic_graph(device=device, case_id=2)
        base_ms, (E0_r, F0_r) = _bench(lambda: ref_runner(d0))
        E1_r, F1_r = ref_runner(d1)
        E2_r, F2_r = ref_runner(d2)

        spec = importlib.util.spec_from_file_location("cand_s21", args.program_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        cand_model = _BASE.build_model(device)
        runner = mod.build_optimized_runner(cand_model, device)
        cand_ms, (E0, F0) = _bench(lambda: runner(d0))
        E1, F1 = runner(d1)
        E2, F2 = runner(d2)

        errs = []
        for tag, (E, F), (Er, Fr) in (
            ("primary", (E0, F0), (E0_r, F0_r)),
            ("ho1", (E1, F1), (E1_r, F1_r)),
            ("ho2", (E2, F2), (E2_r, F2_r)),
        ):
            for nm, t, tr in ((f"{tag}_E", E, Er), (f"{tag}_F", F, Fr)):
                if not isinstance(t, torch.Tensor) or t.shape != tr.shape or t.dtype != torch.float32:
                    raise AssertionError(f"{nm}: invalid shape/dtype")
                if not torch.isfinite(t).all():
                    raise AssertionError(f"{nm}: non-finite values")
                errs.append(_rel_l2(t, tr))

        worst = max(errs)
        if worst > 0.005:
            raise AssertionError(f"worst_rel_l2={worst:.6f} > 0.005 (errs={[round(x,6) for x in errs]})")

        speedup = base_ms / max(cand_ms, 1e-6)
        metrics = {
            "combined_score": round(speedup, 6),
            "public": {
                "speedup_x": round(speedup, 4),
                "candidate_ms": round(cand_ms, 4),
                "baseline_ms": round(base_ms, 4),
                "worst_rel_l2": round(worst, 6),
            },
            "private": {"all_rel_l2": errs},
            "text_feedback": (
                f"PASS: candidate_ms={cand_ms:.3f}ms vs baseline={base_ms:.3f}ms ({speedup:.3f}x), "
                f"worst_rel_l2={worst:.6f} (limit 0.005). Optimize further to reduce candidate_ms!"
            ),
        }
        (out_dir / "correct.json").write_text(json.dumps({"correct": True, "error": None}, indent=2))
        (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
        return 0
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-1200:]}"
        (out_dir / "correct.json").write_text(json.dumps({"correct": False, "error": err}, indent=2))
        (out_dir / "metrics.json").write_text(json.dumps({
            "combined_score": 0.0,
            "public": {"speedup_x": 0.0},
            "private": {},
            "text_feedback": f"FAILED: {err}",
        }, indent=2))
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''

INIT_S12_M3V2 = r'''"""S1.2 2-GPU 3D Coupled Reaction-Diffusion PDE Halo Solver (m3_halo3d_v2) for ShinkaEvolve."""
from __future__ import annotations

import importlib.util
import torch
import torch.distributed as dist

_SPEC = importlib.util.spec_from_file_location("s12_base", "/home/ubuntu/opop-v8/benchmarks/m3_halo3d_v2/sim.py")
_BASE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_BASE)


# EVOLVE-BLOCK-START
def build_optimized_solver(solver: torch.nn.Module, rank: int, world_size: int, device: torch.device):
    """Return a callable run_solver(u_local: torch.Tensor) -> torch.Tensor matching 6-step exact periodic solver.

    u_local has shape (32, 16, 256, 256) float32 on `device` (half of the Z=32 global periodic volume).
    You may optimize inter-rank communication (compression/interpolation, SHM/DMA, async overlap, fp16/int8)
    and stencil compute (Triton/CUDA fusion, CUDA Graphs) so long as output matches the exact 2-GPU
    global periodic reference within NRMSE <= 0.01 on primary, held-out, AND arbitrary unseen smooth fields.
    """
    solver.eval()

    def run_solver(u_local: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return solver(u_local)

    return run_solver
# EVOLVE-BLOCK-END
'''

EVAL_S12_WORKER = r'''#!/usr/bin/env python3
"""2-GPU torchrun worker for ShinkaEvolve S1.2 m3_halo3d_v2 (checks primary, ho1, ho2, AND OOD!)."""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import statistics
import time
import traceback
from pathlib import Path

import torch
import torch.distributed as dist

_SPEC = importlib.util.spec_from_file_location("s12_base", "/home/ubuntu/opop-v8/benchmarks/m3_halo3d_v2/sim.py")
_BASE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_BASE)


def _nrmse(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.detach().float(), b.detach().float()
    rmse = float(torch.sqrt(torch.mean((af - bf) ** 2)).item())
    scale = float(torch.std(bf).item())
    if scale <= 1e-12:
        scale = max(float(torch.sqrt(torch.mean(bf * bf)).item()), 1e-12)
    return rmse / scale


def _make_ood_local(rank: int, world: int, device: torch.device, seed: int = 99991) -> torch.Tensor:
    z_global = 32
    g = torch.Generator(device="cpu").manual_seed(seed)
    z = (2.0 * math.pi / z_global) * torch.arange(z_global, device=device, dtype=torch.float32)[:, None, None]
    y = torch.linspace(0.0, 2.0 * math.pi, 256, device=device, dtype=torch.float32)[None, :, None]
    x = torch.linspace(0.0, 2.0 * math.pi, 256, device=device, dtype=torch.float32)[None, None, :]
    proj = torch.randn(32, 5, generator=g).to(device=device, dtype=torch.float32) * 0.4
    modes = torch.stack([
        (torch.cos(z + 1.1) * torch.sin(y - 0.5) * torch.cos(x + 0.3)).expand(32, 256, 256),
        (torch.sin(2.0 * z - 0.9) * torch.cos(2.0 * y + 0.7)).expand(32, 256, 256),
        (torch.cos(z - 2.0 * x + 0.4) * torch.sin(y + 1.3)).expand(32, 256, 256),
        (torch.sin(3.0 * z + 0.2) * torch.cos(x - y)).expand(32, 256, 256),
        (0.35 * torch.sin(z + 0.8) + 0.25 * torch.cos(2.0 * y - x)).expand(32, 256, 256),
    ], dim=0)
    ug = torch.einsum("ck,kzyx->czyx", proj, modes).contiguous()
    return ug[:, rank * 16 : (rank + 1) * 16].contiguous()


def _bench_2gpu_distinct(fn, warm_us, timed_us):
    for u in warm_us:
        _ = fn(u)
    torch.cuda.synchronize()
    dist.barrier()
    ts, outs = [], []
    for u in timed_us:
        torch.cuda.synchronize()
        dist.barrier()
        t0 = time.perf_counter_ns()
        out = fn(u)
        torch.cuda.synchronize()
        t = torch.tensor([(time.perf_counter_ns() - t0) / 1e6], device="cuda", dtype=torch.float64)
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        ts.append(float(t.item()))
        outs.append(out)
    return statistics.median(ts), outs


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--program_path", required=True)
    parser.add_argument("--results_dir", required=True)
    args = parser.parse_args()
    out_dir = Path(args.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)

    try:
        src = Path(args.program_path).read_text(encoding="utf-8")
        if "make_initial_field" in src:
            raise AssertionError("Calling make_initial_field inside solver is disallowed")

        ref_solver = _BASE.HaloSolver3D(channels=32, halo_width=4, steps=6, dt=0.015).to(device).eval()
        warm_us = [_make_ood_local(rank, world, device, 88001), _make_ood_local(rank, world, device, 88002)]
        timed_us = [
            _BASE.make_initial_field(channels=32, z_local=16, y_size=256, x_size=256, rank=rank, world_size=world, device=device, case_id=i)
            for i in (0, 1, 2)
        ] + [_make_ood_local(rank, world, device, 99991), _make_ood_local(rank, world, device, 99992)]

        with torch.no_grad():
            base_ms, refs = _bench_2gpu_distinct(ref_solver, warm_us, timed_us)

        spec = importlib.util.spec_from_file_location("cand_s12", args.program_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        cand_solver = _BASE.HaloSolver3D(channels=32, halo_width=4, steps=6, dt=0.015).to(device).eval()
        runner = mod.build_optimized_solver(cand_solver, rank, world, device)
        with torch.no_grad():
            cand_ms, outs = _bench_2gpu_distinct(runner, warm_us, timed_us)

        errs = []
        names = ("primary", "ho1", "ho2", "ood1", "ood2")
        for nm, y, yr in zip(names, outs, refs):
            if not isinstance(y, torch.Tensor) or y.shape != yr.shape or y.dtype != torch.float32:
                raise AssertionError(f"{nm}: invalid shape/dtype")
            if not torch.isfinite(y).all():
                raise AssertionError(f"{nm}: non-finite")
            errs.append(_nrmse(y, yr))

        local_worst = torch.tensor([max(errs)], device=device, dtype=torch.float64)
        dist.all_reduce(local_worst, op=dist.ReduceOp.MAX)
        worst = float(local_worst.item())
        if worst > 0.01:
            raise AssertionError(f"worst_nrmse={worst:.6f} > 0.01 (primary/ho1/ho2/ood={[round(x,6) for x in errs]})")

        if rank == 0:
            speedup = base_ms / max(cand_ms, 1e-6)
            metrics = {
                "combined_score": round(speedup, 6),
                "public": {
                    "speedup_x": round(speedup, 4),
                    "candidate_ms": round(cand_ms, 4),
                    "baseline_ms": round(base_ms, 4),
                    "worst_nrmse": round(worst, 6),
                },
                "private": {"nrmse_list": errs},
                "text_feedback": (
                    f"PASS: candidate_ms={cand_ms:.3f}ms vs baseline={base_ms:.3f}ms ({speedup:.3f}x), "
                    f"worst_nrmse={worst:.6f} (limit 0.01, includes unseen OOD field). Optimize further!"
                ),
            }
            (out_dir / "correct.json").write_text(json.dumps({"correct": True, "error": None}, indent=2))
            (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    except Exception as exc:
        if rank == 0:
            err = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-1200:]}"
            (out_dir / "correct.json").write_text(json.dumps({"correct": False, "error": err}, indent=2))
            (out_dir / "metrics.json").write_text(json.dumps({
                "combined_score": 0.0,
                "public": {"speedup_x": 0.0},
                "private": {},
                "text_feedback": f"FAILED: {err}",
            }, indent=2))
    finally:
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''

EVAL_S12_WRAPPER = r'''#!/usr/bin/env python3
"""Launcher wrapper for 2-GPU ShinkaEvolve S1.2 m3_halo3d_v2 evaluation."""
from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--program_path", required=True)
    parser.add_argument("--results_dir", required=True)
    args = parser.parse_args()
    out_dir = Path(args.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    worker = Path(__file__).with_name("eval_worker.py")
    port = str(29600 + random.randint(0, 300))
    cmd = [
        "/home/ubuntu/venvs/v7/bin/torchrun",
        "--nproc_per_node=2",
        f"--master_port={port}",
        str(worker),
        "--program_path", str(args.program_path),
        "--results_dir", str(out_dir),
    ]
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "0,1"
    try:
        import signal
        proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
        try:
            stdout, stderr = proc.communicate(timeout=240)
            rc = proc.returncode
        finally:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        if not (out_dir / "metrics.json").is_file():
            err = (stderr or stdout or f"torchrun rc={rc}")[-1500:]
            (out_dir / "correct.json").write_text(json.dumps({"correct": False, "error": err}, indent=2))
            (out_dir / "metrics.json").write_text(json.dumps({
                "combined_score": 0.0, "public": {"speedup_x": 0.0}, "private": {},
                "text_feedback": f"FAILED (rc={rc}): {err}",
            }, indent=2))
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}"
        (out_dir / "correct.json").write_text(json.dumps({"correct": False, "error": err}, indent=2))
        (out_dir / "metrics.json").write_text(json.dumps({
            "combined_score": 0.0, "public": {"speedup_x": 0.0}, "private": {},
            "text_feedback": f"FAILED: {err}",
        }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''

TASKS: dict[str, dict[str, Any]] = {
    "s1_1_fno3d": {
        "init_code": INIT_S11_FNO3D,
        "eval_code": EVAL_S11_FNO3D,
        "sys_msg": (
            "You are an expert GPU performance engineer optimizing a 4-layer 3D Fourier Neural Operator "
            "(neuralop.models.FNO, 32x32x32 grid, 16x16x16 modes, 64 hidden channels, batch=8) on an RTX 4090. "
            "Maximize speedup_x = baseline_ms / candidate_ms while maintaining float32 output with rel_l2 <= 0.01 "
            "on primary and unseen held-out flow fields. You may use Triton kernels, CUDA Graphs, Tensor Cores (BF16/FP16/TF32), "
            "truncated DFT/GEMM replacements, or algebraic fusion inside build_optimized_runner."
        ),
    },
    "s2_1_mace": {
        "init_code": INIT_S21_MACE,
        "eval_code": EVAL_S21_MACE,
        "sys_msg": (
            "You are an expert GPU performance engineer optimizing a 2-layer mace-torch equivariant interatomic "
            "potential (512 atoms, ~27k edges, hidden_irreps=64x0e+64x1o, correlation=3) computing energy E and "
            "exact autograd forces F = -dE/dr on an RTX 4090. Maximize speedup_x = baseline_ms / candidate_ms while "
            "maintaining float32 energy and forces within rel_l2 <= 0.005 on primary and unseen held-out atomic graphs. "
            "You may use Triton kernels, custom forward/backward, CUDA Graphs, or torch.compile. Do NOT import cuequivariance."
        ),
    },
    "s1_2_m3v2": {
        "init_code": INIT_S12_M3V2,
        "eval_code": EVAL_S12_WRAPPER,
        "worker_code": EVAL_S12_WORKER,
        "sys_msg": (
            "You are an expert distributed GPU systems engineer optimizing a 2-GPU 3D coupled reaction-diffusion PDE "
            "halo-exchange solver (32 channels, Z_local=16 per GPU, Y=256, X=256, halo_width=4, 6 steps) on 2x RTX 4090 PCIe. "
            "Maximize speedup_x = baseline_ms / candidate_ms while maintaining float32 output within NRMSE <= 0.01 on "
            "primary, held-out, AND unseen out-of-distribution smooth 3D fields. Every timed call receives a distinct unseen "
            "input tensor, so NEVER cache or memoize outputs by input content, hash, or pointer. You may optimize inter-rank communication "
            "(compressed/subsampled/fp16/int8 halo exchange, pinned SHM/DMA, async overlap) and compute (Triton fused stencil, CUDA Graphs)."
        ),
    },
}


SHINKA_FROM_OE_WRAPPER = r'''#!/usr/bin/env python3
"""Adapter running the exact shared anti-memoized eval_worker.py for ShinkaEvolve."""
from __future__ import annotations
import argparse, json, os, random, subprocess, tempfile
from pathlib import Path

_USE_TORCHRUN = __USE_TORCHRUN__


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--program_path", required=True)
    ap.add_argument("--results_dir", required=True)
    args = ap.parse_args()
    out_dir = Path(args.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    worker = Path(__file__).with_name("eval_worker.py")
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "0,1" if _USE_TORCHRUN else "0"
    with tempfile.TemporaryDirectory() as td:
        out_json = Path(td) / "res.json"
        if _USE_TORCHRUN:
            port = str(29600 + random.randint(0, 300))
            cmd = ["/home/ubuntu/venvs/v7/bin/torchrun", "--nproc_per_node=2", f"--master_port={port}",
                   str(worker), "--program_path", str(args.program_path), "--out_json", str(out_json)]
        else:
            cmd = ["/home/ubuntu/venvs/v7/bin/python", str(worker),
                   "--program_path", str(args.program_path), "--out_json", str(out_json)]
        try:
            import signal
            proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
            try:
                stdout, stderr = proc.communicate(timeout=260)
                rc = proc.returncode
            finally:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            if out_json.is_file():
                d = json.loads(out_json.read_text(encoding="utf-8"))
                ok = bool(d.get("correct", False))
                sc = float(d.get("combined_score", 0.0)) if ok else 0.0
                (out_dir / "correct.json").write_text(json.dumps({"correct": ok, "error": None if ok else d.get("feedback")}, indent=2))
                (out_dir / "metrics.json").write_text(json.dumps({
                    "combined_score": round(sc, 6),
                    "public": {k: d[k] for k in ("candidate_ms", "baseline_ms", "worst_rel_l2", "worst_nrmse", "max_abs_err_eV", "max_param_abs") if k in d},
                    "private": d,
                    "text_feedback": str(d.get("feedback", "")),
                }, indent=2))
                return 0
            err = (stderr or stdout or f"rc={rc}")[-1500:]
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
        (out_dir / "correct.json").write_text(json.dumps({"correct": False, "error": err}, indent=2))
        (out_dir / "metrics.json").write_text(json.dumps({
            "combined_score": 0.0, "public": {}, "private": {}, "text_feedback": f"FAILED: {err}",
        }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def _register_shared_tasks() -> None:
    try:
        import importlib.util as _iu
        _oe_p = Path(__file__).with_name("run_openevolve_campaign.py")
        if not _oe_p.is_file():
            return
        _sp = _iu.spec_from_file_location("_oe_shared", str(_oe_p))
        _om = _iu.module_from_spec(_sp)
        _sp.loader.exec_module(_om)
        for name, spec in _om.TASKS.items():
            if name not in TASKS:
                TASKS[name] = {
                    "init_code": spec["init"],
                    "eval_code": SHINKA_FROM_OE_WRAPPER.replace("__USE_TORCHRUN__", str(spec["torchrun"])),
                    "worker_code": spec["worker"],
                    "sys_msg": spec["sys_msg"],
                }
    except Exception:
        pass


_register_shared_tasks()


def summarize_shinka_dir(task_dir: Path) -> dict[str, Any]:
    res_dir = task_dir / "results"
    best_score = 0.0
    best_gen = None
    best_metrics = None
    total_gens = 0
    valid_gens = 0
    for mp in sorted(res_dir.glob("gen_*/results/metrics.json")):
        total_gens += 1
        gen_name = mp.parents[1].name
        cp = mp.with_name("correct.json")
        corr = json.loads(cp.read_text()) if cp.is_file() else {}
        m = json.loads(mp.read_text())
        if corr.get("correct"):
            valid_gens += 1
            sc = float(m.get("combined_score", 0.0))
            if sc > best_score:
                best_score = sc
                best_gen = gen_name
                best_metrics = m.get("public", {})
    return {
        "total_generations": total_gens,
        "valid_generations": valid_gens,
        "best_gen": best_gen,
        "best_speedup_x": round(best_score, 4),
        "best_public_metrics": best_metrics,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", default=["s1_1_fno3d", "s2_1_mace", "s1_2_m3v2"], choices=list(TASKS.keys()))
    parser.add_argument("--output-root", type=Path, default=Path("/home/ubuntu/kc-runs/table5_shinka_ai4s"))
    parser.add_argument("--model-id", required=True, help="e.g. local/bigmodel/glm-5.3@https://router.shengsuanyun.com/api/v1?api_key_env=KC_GLM53_API_KEY")
    parser.add_argument("--generations", type=int, default=12)
    parser.add_argument("--reasoning-effort", default="max", help="Explicit GLM-5.3 reasoning_effort (must match max parity)")
    parser.add_argument("--timeout-s", type=int, default=480, help="Per-call local_openai timeout in seconds")
    args = parser.parse_args()

    if args.reasoning_effort.strip():
        os.environ["SHINKA_LOCAL_REASONING_EFFORT"] = args.reasoning_effort.strip()
    if args.timeout_s > 0:
        os.environ["SHINKA_LOCAL_TIMEOUT"] = str(args.timeout_s)

    out_root = args.output_root.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"schema_version": "icml2027-shinka-ai4s.v1", "model": args.model_id.split("?")[0],
                               "reasoning_effort": args.reasoning_effort, "generations": args.generations, "tasks": {}}

    for task in args.tasks:
        spec = TASKS[task]
        tdir = out_root / task
        tdir.mkdir(parents=True, exist_ok=True)
        existing = summarize_shinka_dir(tdir)
        if existing["total_generations"] >= args.generations:
            print(f"[SHINKA] SKIP {task} ({existing['total_generations']}/{args.generations} already done)", flush=True)
            summary["tasks"][task] = existing
            continue

        init_path = tdir / "initial.py"
        eval_path = tdir / "evaluate.py"
        init_path.write_text(spec["init_code"], encoding="utf-8")
        eval_path.write_text(spec["eval_code"], encoding="utf-8")
        if "worker_code" in spec:
            (tdir / "eval_worker.py").write_text(spec["worker_code"], encoding="utf-8")

        res_dir = tdir / "results"
        if res_dir.exists() and existing["total_generations"] == 0:
            shutil.rmtree(res_dir)

        t0 = time.time()
        print(f"[SHINKA] START {task} (generations={args.generations})", flush=True)
        evo_cfg = EvolutionConfig(
            task_sys_msg=spec["sys_msg"],
            patch_types=["diff", "full"],
            patch_type_probs=[0.2, 0.8],
            num_generations=args.generations,
            max_patch_attempts=2,
            max_patch_resamples=1,
            job_type="local",
            language="python",
            llm_models=[args.model_id],
            llm_kwargs={"temperatures": [0.4, 0.7], "max_tokens": 65536},
            meta_rec_interval=None,
            embedding_model=None,
            init_program_path=str(init_path),
            results_dir=str(res_dir),
            enable_wandb_logging=False,
            use_text_feedback=True,
        )
        job_cfg = LocalJobConfig(eval_program_path=str(eval_path), time="00:05:00")
        db_cfg = DatabaseConfig(num_islands=2, archive_size=12, num_archive_inspirations=2, num_top_k_inspirations=2)
        try:
            runner = ShinkaEvolveRunner(
                evo_config=evo_cfg,
                job_config=job_cfg,
                db_config=db_cfg,
                max_evaluation_jobs=1,
                max_proposal_jobs=1,
                verbose=True,
            )
            runner.run()
        except Exception as exc:
            print(f"[SHINKA] ERROR on {task}: {type(exc).__name__}: {exc}", flush=True)
        dt = round(time.time() - t0, 1)
        st = summarize_shinka_dir(tdir)
        st["elapsed_s"] = dt
        summary["tasks"][task] = st
        (out_root / "shinka_ai4s_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"[SHINKA] END {task} elapsed={dt}s summary={json.dumps(st)}", flush=True)

    (out_root / "shinka_ai4s_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
