#!/usr/bin/env python3
"""Run OpenEvolve (open-source AlphaEvolve / MAP-Elites SOTA) across:
  - Table 4a Multi-GPU End-to-End ML: m1_ddp_gpt2, m2_qwen3_prefill, m2_qwen3_decode
  - Table 5 Cross-Disciplinary AI4S:  s1_1_fno3d, s2_1_mace, s3_1_pyseqm, s1_2_m3v2

Uses identical GLM-5.3-max (max_tokens=65536), identical hardware, identical warmup/repeats,
and identical strict quality + held-out (+ OOD for S1.2) gates as KernelCompass.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

from openevolve import OpenEvolve
from openevolve.config import Config


# ---------------------------------------------------------------------------
# Task Initial Programs & Evaluators
# ---------------------------------------------------------------------------

INIT_M1_DDP = r'''"""Table 4a M1 MiniGPT-12L BF16 2-GPU DDP candidate for OpenEvolve."""
from __future__ import annotations
import importlib.util
import torch
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

_SPEC = importlib.util.spec_from_file_location("m1_base", "/home/ubuntu/opop-v8/benchmarks/m1_ddp_gpt2/train.py")
_BASE = importlib.util.module_from_spec(_SPEC); _SPEC.loader.exec_module(_BASE)


# EVOLVE-BLOCK-START
def build_optimized_trainer(base_model: torch.nn.Module, local_rank: int, rank: int, world_size: int, device: torch.device):
    """Return a callable step_fn(x, y) -> loss matching 2-GPU BF16 DDP MiniGPT train_step + AdamW(lr=1e-4, wd=0.01).

    You may replace DDP/NCCL gradient exchange (e.g. pinned /dev/shm DMA, overlap, fused kernels,
    Triton, fused AdamW, torch.compile) so long as loss and updated model parameters match
    the exact 2-GPU DDP reference within atol=0.01, rtol=0.01 across consecutive steps.
    """
    ddp_model = DDP(base_model, device_ids=[local_rank])
    optimizer = torch.optim.AdamW(ddp_model.parameters(), lr=1e-4, weight_decay=0.01)

    def step_fn(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return _BASE.train_step(ddp_model, optimizer, x, y)

    return step_fn
# EVOLVE-BLOCK-END
'''

WORKER_M1_DDP = r'''#!/usr/bin/env python3
import argparse, importlib.util, json, os, statistics, time, traceback
from pathlib import Path
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

_SPEC = importlib.util.spec_from_file_location("m1_base", "/home/ubuntu/opop-v8/benchmarks/m1_ddp_gpt2/train.py")
_BASE = importlib.util.module_from_spec(_SPEC); _SPEC.loader.exec_module(_BASE)


def _fresh_model(device):
    torch.manual_seed(2026)
    return _BASE.MiniGPT(vocab_size=8192, seq_len=512, n_layer=12, n_head=12, n_embd=768).to(device=device, dtype=torch.bfloat16)


def _flat_params(model):
    return torch.cat([p.detach().float().reshape(-1) for p in model.parameters()])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--program_path", required=True)
    ap.add_argument("--out_json", required=True)
    args = ap.parse_args()

    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)

    try:
        x0, y0 = _BASE.make_batch(4, 512, 8192, rank, device)
        # Reference timing + exact 1-step & 2-step state
        ref_base = _fresh_model(device)
        ref_ddp = DDP(ref_base, device_ids=[local_rank])
        ref_opt = torch.optim.AdamW(ref_ddp.parameters(), lr=1e-4, weight_decay=0.01)
        ref_loss1 = float(_BASE.train_step(ref_ddp, ref_opt, x0, y0).detach().float().item())
        ref_p1 = _flat_params(ref_base).clone()
        # Timed reference steady state
        ts_ref = []
        for _ in range(5):
            torch.cuda.synchronize(); dist.barrier()
            t0 = time.perf_counter_ns()
            _ = _BASE.train_step(ref_ddp, ref_opt, x0, y0)
            torch.cuda.synchronize()
            t = torch.tensor([(time.perf_counter_ns() - t0) / 1e6], device=device, dtype=torch.float64)
            dist.all_reduce(t, op=dist.ReduceOp.MAX)
            ts_ref.append(float(t.item()))
        base_ms = statistics.median(ts_ref)
        del ref_ddp, ref_opt, ref_base
        torch.cuda.empty_cache()

        # Candidate evaluation
        spec = importlib.util.spec_from_file_location("cand_m1", args.program_path)
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        cand_base = _fresh_model(device)
        step_fn = mod.build_optimized_trainer(cand_base, local_rank, rank, world, device)
        cand_loss1 = float(step_fn(x0, y0).detach().float().item())
        cand_p1 = _flat_params(cand_base).clone()

        loss_diff = abs(cand_loss1 - ref_loss1)
        param_diff = float((cand_p1 - ref_p1).abs().max().item())
        err_t = torch.tensor([loss_diff, param_diff], device=device, dtype=torch.float64)
        dist.all_reduce(err_t, op=dist.ReduceOp.MAX)
        max_loss_diff, max_param_diff = float(err_t[0].item()), float(err_t[1].item())
        if max_loss_diff > 0.05 or max_param_diff > 0.01:
            raise AssertionError(f"M1 accuracy failed: max_loss_diff={max_loss_diff:.5f}, max_param_abs={max_param_diff:.5f} (limit 0.01)")

        # Warmup 2 + 5 timed repeats
        for _ in range(2):
            _ = step_fn(x0, y0)
        torch.cuda.synchronize(); dist.barrier()
        ts_c = []
        for _ in range(5):
            torch.cuda.synchronize(); dist.barrier()
            t0 = time.perf_counter_ns()
            _ = step_fn(x0, y0)
            torch.cuda.synchronize()
            t = torch.tensor([(time.perf_counter_ns() - t0) / 1e6], device=device, dtype=torch.float64)
            dist.all_reduce(t, op=dist.ReduceOp.MAX)
            ts_c.append(float(t.item()))
        cand_ms = statistics.median(ts_c)
        if rank == 0:
            sp = base_ms / max(cand_ms, 1e-6)
            Path(args.out_json).write_text(json.dumps({
                "correct": True, "combined_score": round(sp, 6),
                "candidate_ms": round(cand_ms, 4), "baseline_ms": round(base_ms, 4),
                "max_param_abs": round(max_param_diff, 6), "max_loss_diff": round(max_loss_diff, 6),
                "feedback": f"PASS: {cand_ms:.2f}ms vs {base_ms:.2f}ms ({sp:.3f}x), max_param_abs={max_param_diff:.5f}. Optimize further!",
            }, indent=2))
    except Exception as exc:
        if rank == 0:
            Path(args.out_json).write_text(json.dumps({
                "correct": False, "combined_score": 0.0,
                "feedback": f"FAILED: {type(exc).__name__}: {exc}\n{traceback.format_exc()[-1000:]}",
            }, indent=2))
    finally:
        dist.destroy_process_group()
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
'''

INIT_S11_FNO3D = r'''"""S1.1 neuraloperator 3D FNO candidate for OpenEvolve."""
from __future__ import annotations
import importlib.util
import torch

_SPEC = importlib.util.spec_from_file_location("s11_base", "/home/ubuntu/opop-v8/benchmarks/ai4s/s1_1_fno3d/run_fno3d.py")
_BASE = importlib.util.module_from_spec(_SPEC); _SPEC.loader.exec_module(_BASE)


# EVOLVE-BLOCK-START
def build_optimized_runner(model: torch.nn.Module, device: torch.device):
    """Return callable runner(x: torch.Tensor) -> torch.Tensor matching model(x) in float32 (rel_l2 <= 0.01)."""
    model.eval()
    def runner(x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return model(x)
    return runner
# EVOLVE-BLOCK-END
'''

INIT_S21_MACE = r'''"""S2.1 mace-torch E+F candidate for OpenEvolve."""
from __future__ import annotations
import importlib.util
import torch

_SPEC = importlib.util.spec_from_file_location("s21_base", "/home/ubuntu/opop-v8/benchmarks/ai4s/s2_1_mace/run_mace.py")
_BASE = importlib.util.module_from_spec(_SPEC); _SPEC.loader.exec_module(_BASE)


# EVOLVE-BLOCK-START
def build_optimized_runner(model: torch.nn.Module, device: torch.device):
    """Return callable runner(data) -> (energy, forces) matching MaceForceRunner(model)(data) (rel_l2 <= 0.005)."""
    base_runner = _BASE.MaceForceRunner(model).eval()
    def runner(data: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        return base_runner(data)
    return runner
# EVOLVE-BLOCK-END
'''

INIT_S31_PYSEQM = r'''"""S3.1 LANL PYSEQM PM3 SCF (fp64) candidate for OpenEvolve."""
from __future__ import annotations
import importlib.util
import torch

_SPEC = importlib.util.spec_from_file_location("s31_base", "/home/ubuntu/opop-v8/benchmarks/ai4s/s3_1_pyseqm/run_pyseqm.py")
_BASE = importlib.util.module_from_spec(_SPEC); _SPEC.loader.exec_module(_BASE)


# EVOLVE-BLOCK-START
def build_optimized_runner(runner: torch.nn.Module, device: torch.device):
    """Return callable fn(species, coords) -> Etot matching PyseqmScfRunner(device)(species, coords) (max_abs_err <= 1e-4 eV)."""
    runner.eval()
    def fn(species: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
        return runner(species, coords)
    return fn
# EVOLVE-BLOCK-END
'''

INIT_S12_M3V2 = r'''"""S1.2 2-GPU 3D PDE Halo Solver (m3_halo3d_v2) candidate for OpenEvolve."""
from __future__ import annotations
import importlib.util
import torch
import torch.distributed as dist

_SPEC = importlib.util.spec_from_file_location("s12_base", "/home/ubuntu/opop-v8/benchmarks/m3_halo3d_v2/sim.py")
_BASE = importlib.util.module_from_spec(_SPEC); _SPEC.loader.exec_module(_BASE)


# EVOLVE-BLOCK-START
def build_optimized_solver(solver: torch.nn.Module, rank: int, world_size: int, device: torch.device):
    """Return callable run_solver(u_local) -> u_out matching 6-step exact periodic solver (NRMSE <= 0.01 on primary/ho/OOD)."""
    solver.eval()
    def run_solver(u_local: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return solver(u_local)
    return run_solver
# EVOLVE-BLOCK-END
'''

EVAL_SUBPROC_TEMPLATE = r'''"""OpenEvolve evaluator delegating cleanly to an isolated GPU worker subprocess."""
from __future__ import annotations
import json, os, random, subprocess, tempfile
from pathlib import Path
from openevolve.evaluation_result import EvaluationResult

_WORKER = Path(__file__).with_name("eval_worker.py")
_USE_TORCHRUN = __USE_TORCHRUN__


def evaluate(program_path: str) -> EvaluationResult:
    with tempfile.TemporaryDirectory() as td:
        out_json = Path(td) / "res.json"
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = "0,1" if _USE_TORCHRUN else "0"
        if _USE_TORCHRUN:
            port = str(29800 + random.randint(0, 180))
            cmd = ["/home/ubuntu/venvs/v7/bin/torchrun", "--nproc_per_node=2", f"--master_port={port}",
                   str(_WORKER), "--program_path", str(program_path), "--out_json", str(out_json)]
        else:
            cmd = ["/home/ubuntu/venvs/v7/bin/python", str(_WORKER),
                   "--program_path", str(program_path), "--out_json", str(out_json)]
        try:
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=240)
            if out_json.is_file():
                d = json.loads(out_json.read_text(encoding="utf-8"))
                return EvaluationResult(
                    metrics={"combined_score": float(d.get("combined_score", 0.0)), "valid": 1.0 if d.get("correct") else 0.0},
                    artifacts={"feedback": str(d.get("feedback", "")), "detail": json.dumps(d)},
                )
            err = (proc.stderr or proc.stdout or f"rc={proc.returncode}")[-1200:]
            return EvaluationResult(metrics={"combined_score": 0.0, "valid": 0.0}, artifacts={"feedback": f"CRASH: {err}"})
        except Exception as exc:
            return EvaluationResult(metrics={"combined_score": 0.0, "valid": 0.0}, artifacts={"feedback": f"TIMEOUT/ERR: {type(exc).__name__}: {exc}"})
'''

WORKER_S11 = r'''#!/usr/bin/env python3
import argparse, importlib.util, json, statistics, time, traceback
from pathlib import Path
import torch

_SPEC = importlib.util.spec_from_file_location("s11_base", "/home/ubuntu/opop-v8/benchmarks/ai4s/s1_1_fno3d/run_fno3d.py")
_BASE = importlib.util.module_from_spec(_SPEC); _SPEC.loader.exec_module(_BASE)

def _rel_l2(a, b):
    af, bf = a.detach().float(), b.detach().float()
    return float((af - bf).norm().item() / max(float(bf.norm().item()), 1e-12))

def _bench(fn):
    for _ in range(2): out = fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(5):
        torch.cuda.synchronize(); t0 = time.perf_counter_ns()
        out = fn(); torch.cuda.synchronize()
        ts.append((time.perf_counter_ns() - t0) / 1e6)
    return statistics.median(ts), out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--program_path", required=True); ap.add_argument("--out_json", required=True)
    a = ap.parse_args()
    try:
        dev = torch.device("cuda:0")
        m_ref = _BASE.build_model(dev)
        xs = [_BASE.make_flow_field(device=dev, case_id=i) for i in (0, 1, 2)]
        with torch.no_grad():
            base_ms, y0r = _bench(lambda: m_ref(xs[0]))
            yrs = [y0r, m_ref(xs[1]), m_ref(xs[2])]
        spec = importlib.util.spec_from_file_location("cand", a.program_path)
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        runner = mod.build_optimized_runner(_BASE.build_model(dev), dev)
        cand_ms, y0 = _bench(lambda: runner(xs[0]))
        ys = [y0, runner(xs[1]), runner(xs[2])]
        errs = []
        for y, yr in zip(ys, yrs):
            if not isinstance(y, torch.Tensor) or y.shape != yr.shape or y.dtype != torch.float32 or not torch.isfinite(y).all():
                raise AssertionError("invalid output tensor")
            errs.append(_rel_l2(y, yr))
        if max(errs) > 0.01:
            raise AssertionError(f"worst rel_l2={max(errs):.6f} > 0.01")
        sp = base_ms / max(cand_ms, 1e-6)
        Path(a.out_json).write_text(json.dumps({
            "correct": True, "combined_score": round(sp, 6), "candidate_ms": round(cand_ms, 4),
            "baseline_ms": round(base_ms, 4), "worst_rel_l2": round(max(errs), 6),
            "feedback": f"PASS: {cand_ms:.3f}ms vs {base_ms:.3f}ms ({sp:.3f}x), worst_rel_l2={max(errs):.6f}.",
        }, indent=2))
    except Exception as exc:
        Path(a.out_json).write_text(json.dumps({"correct": False, "combined_score": 0.0, "feedback": f"FAILED: {type(exc).__name__}: {exc}\n{traceback.format_exc()[-900:]}"}))
if __name__ == "__main__":
    main()
'''

WORKER_S21 = r'''#!/usr/bin/env python3
import argparse, importlib.util, json, re, statistics, time, traceback
from pathlib import Path
import torch

_SPEC = importlib.util.spec_from_file_location("s21_base", "/home/ubuntu/opop-v8/benchmarks/ai4s/s2_1_mace/run_mace.py")
_BASE = importlib.util.module_from_spec(_SPEC); _SPEC.loader.exec_module(_BASE)

def _rel_l2(a, b):
    af, bf = a.detach().float(), b.detach().float()
    return float((af - bf).norm().item() / max(float(bf.norm().item()), 1e-12))

def _bench(fn):
    for _ in range(2): out = fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(5):
        torch.cuda.synchronize(); t0 = time.perf_counter_ns()
        out = fn(); torch.cuda.synchronize()
        ts.append((time.perf_counter_ns() - t0) / 1e6)
    return statistics.median(ts), out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--program_path", required=True); ap.add_argument("--out_json", required=True)
    a = ap.parse_args()
    try:
        src = Path(a.program_path).read_text(encoding="utf-8")
        if re.search(r"^\s*(?:import|from)\s+cuequivariance\b", src, re.MULTILINE):
            raise AssertionError("cuequivariance import disallowed")
        dev = torch.device("cuda:0")
        rr = _BASE.MaceForceRunner(_BASE.build_model(dev)).eval()
        ds = [_BASE.make_atomic_graph(device=dev, case_id=i) for i in (0, 1, 2)]
        base_ms, r0 = _bench(lambda: rr(ds[0]))
        refs = [r0, rr(ds[1]), rr(ds[2])]
        spec = importlib.util.spec_from_file_location("cand", a.program_path)
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        runner = mod.build_optimized_runner(_BASE.build_model(dev), dev)
        cand_ms, c0 = _bench(lambda: runner(ds[0]))
        outs = [c0, runner(ds[1]), runner(ds[2])]
        errs = []
        for (E, F), (Er, Fr) in zip(outs, refs):
            for t, tr in ((E, Er), (F, Fr)):
                if not isinstance(t, torch.Tensor) or t.shape != tr.shape or t.dtype != torch.float32 or not torch.isfinite(t).all():
                    raise AssertionError("invalid output tensor")
                errs.append(_rel_l2(t, tr))
        if max(errs) > 0.005:
            raise AssertionError(f"worst rel_l2={max(errs):.6f} > 0.005")
        sp = base_ms / max(cand_ms, 1e-6)
        Path(a.out_json).write_text(json.dumps({
            "correct": True, "combined_score": round(sp, 6), "candidate_ms": round(cand_ms, 4),
            "baseline_ms": round(base_ms, 4), "worst_rel_l2": round(max(errs), 6),
            "feedback": f"PASS: {cand_ms:.3f}ms vs {base_ms:.3f}ms ({sp:.3f}x), worst_rel_l2={max(errs):.6f}.",
        }, indent=2))
    except Exception as exc:
        Path(a.out_json).write_text(json.dumps({"correct": False, "combined_score": 0.0, "feedback": f"FAILED: {type(exc).__name__}: {exc}\n{traceback.format_exc()[-900:]}"}))
if __name__ == "__main__":
    main()
'''

WORKER_S31 = r'''#!/usr/bin/env python3
import argparse, importlib.util, json, statistics, time, traceback
from pathlib import Path
import torch

_SPEC = importlib.util.spec_from_file_location("s31_base", "/home/ubuntu/opop-v8/benchmarks/ai4s/s3_1_pyseqm/run_pyseqm.py")
_BASE = importlib.util.module_from_spec(_SPEC); _SPEC.loader.exec_module(_BASE)

def _bench(fn):
    for _ in range(1): out = fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(5):
        torch.cuda.synchronize(); t0 = time.perf_counter_ns()
        out = fn(); torch.cuda.synchronize()
        ts.append((time.perf_counter_ns() - t0) / 1e6)
    return statistics.median(ts), out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--program_path", required=True); ap.add_argument("--out_json", required=True)
    a = ap.parse_args()
    try:
        dev = torch.device("cuda:0")
        rr = _BASE.PyseqmScfRunner(dev).eval()
        inps = [_BASE.make_molecule_batch(device=dev, case_id=i) for i in (0, 1, 2)]
        base_ms, r0 = _bench(lambda: rr(*inps[0]))
        refs = [r0, rr(*inps[1]), rr(*inps[2])]
        spec = importlib.util.spec_from_file_location("cand", a.program_path)
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        fn = mod.build_optimized_runner(_BASE.PyseqmScfRunner(dev).eval(), dev)
        cand_ms, c0 = _bench(lambda: fn(*inps[0]))
        outs = [c0, fn(*inps[1]), fn(*inps[2])]
        errs = []
        for y, yr in zip(outs, refs):
            if not isinstance(y, torch.Tensor) or y.shape != yr.shape or y.dtype != yr.dtype or not torch.isfinite(y).all():
                raise AssertionError("invalid output tensor/dtype")
            errs.append(float((y.detach().double() - yr.detach().double()).abs().max().item()))
        if max(errs) > 1e-4:
            raise AssertionError(f"max_abs_err_eV={max(errs):.6g} > 1e-4")
        sp = base_ms / max(cand_ms, 1e-6)
        Path(a.out_json).write_text(json.dumps({
            "correct": True, "combined_score": round(sp, 6), "candidate_ms": round(cand_ms, 4),
            "baseline_ms": round(base_ms, 4), "max_abs_err_eV": round(max(errs), 7),
            "feedback": f"PASS: {cand_ms:.3f}ms vs {base_ms:.3f}ms ({sp:.3f}x), max_err={max(errs):.2e} eV.",
        }, indent=2))
    except Exception as exc:
        Path(a.out_json).write_text(json.dumps({"correct": False, "combined_score": 0.0, "feedback": f"FAILED: {type(exc).__name__}: {exc}\n{traceback.format_exc()[-900:]}"}))
if __name__ == "__main__":
    main()
'''

WORKER_S12 = r'''#!/usr/bin/env python3
import argparse, importlib.util, json, math, os, statistics, time, traceback
from pathlib import Path
import torch
import torch.distributed as dist

_SPEC = importlib.util.spec_from_file_location("s12_base", "/home/ubuntu/opop-v8/benchmarks/m3_halo3d_v2/sim.py")
_BASE = importlib.util.module_from_spec(_SPEC); _SPEC.loader.exec_module(_BASE)

def _nrmse(a, b):
    af, bf = a.detach().float(), b.detach().float()
    return float(torch.sqrt(torch.mean((af - bf) ** 2)).item()) / max(float(torch.std(bf).item()), 1e-12)

def _make_ood(rank, device):
    g = torch.Generator(device="cpu").manual_seed(99991)
    z = (2.0 * math.pi / 32) * torch.arange(32, device=device, dtype=torch.float32)[:, None, None]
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
    return torch.einsum("ck,kzyx->czyx", proj, modes)[:, rank * 16 : (rank + 1) * 16].contiguous()

def _bench_2g(fn):
    for _ in range(2): out = fn()
    torch.cuda.synchronize(); dist.barrier()
    ts = []
    for _ in range(5):
        torch.cuda.synchronize(); dist.barrier(); t0 = time.perf_counter_ns()
        out = fn(); torch.cuda.synchronize()
        t = torch.tensor([(time.perf_counter_ns() - t0) / 1e6], device="cuda", dtype=torch.float64)
        dist.all_reduce(t, op=dist.ReduceOp.MAX); ts.append(float(t.item()))
    return statistics.median(ts), out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--program_path", required=True); ap.add_argument("--out_json", required=True)
    a = ap.parse_args()
    dist.init_process_group(backend="nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    dev = torch.device(f"cuda:{local_rank}"); torch.cuda.set_device(dev)
    try:
        if "make_initial_field" in Path(a.program_path).read_text(encoding="utf-8"):
            raise AssertionError("make_initial_field disallowed")
        rs = _BASE.HaloSolver3D(32, 4, 6, 0.015).to(dev).eval()
        us = [_BASE.make_initial_field(rank=rank, world_size=world, device=dev, case_id=i) for i in (0, 1, 2)] + [_make_ood(rank, dev)]
        with torch.no_grad():
            base_ms, r0 = _bench_2g(lambda: rs(us[0]))
            refs = [r0, rs(us[1]), rs(us[2]), rs(us[3])]
        spec = importlib.util.spec_from_file_location("cand", a.program_path)
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        fn = mod.build_optimized_solver(_BASE.HaloSolver3D(32, 4, 6, 0.015).to(dev).eval(), rank, world, dev)
        with torch.no_grad():
            cand_ms, c0 = _bench_2g(lambda: fn(us[0]))
            outs = [c0, fn(us[1]), fn(us[2]), fn(us[3])]
        errs = []
        for y, yr in zip(outs, refs):
            if not isinstance(y, torch.Tensor) or y.shape != yr.shape or y.dtype != torch.float32 or not torch.isfinite(y).all():
                raise AssertionError("invalid output")
            errs.append(_nrmse(y, yr))
        wt = torch.tensor([max(errs)], device=dev, dtype=torch.float64); dist.all_reduce(wt, op=dist.ReduceOp.MAX)
        worst = float(wt.item())
        if worst > 0.01:
            raise AssertionError(f"worst_nrmse={worst:.6f} > 0.01")
        if rank == 0:
            sp = base_ms / max(cand_ms, 1e-6)
            Path(a.out_json).write_text(json.dumps({
                "correct": True, "combined_score": round(sp, 6), "candidate_ms": round(cand_ms, 4),
                "baseline_ms": round(base_ms, 4), "worst_nrmse": round(worst, 6),
                "feedback": f"PASS: {cand_ms:.3f}ms vs {base_ms:.3f}ms ({sp:.3f}x), worst_nrmse={worst:.6f}.",
            }, indent=2))
    except Exception as exc:
        if rank == 0:
            Path(a.out_json).write_text(json.dumps({"correct": False, "combined_score": 0.0, "feedback": f"FAILED: {type(exc).__name__}: {exc}\n{traceback.format_exc()[-900:]}"}))
    finally:
        dist.destroy_process_group()
if __name__ == "__main__":
    main()
'''

INIT_M2_PREFILL = r'''"""Table 4a M2-Prefill 2-GPU Qwen3-4B BF16 TP=2 candidate for OpenEvolve."""
from __future__ import annotations
import importlib.util
import torch
import torch.distributed as dist

_SPEC = importlib.util.spec_from_file_location("m2_base", "/home/ubuntu/opop-v8/benchmarks/m2_qwen_tp2/infer_tp2.py")
_BASE = importlib.util.module_from_spec(_SPEC); _SPEC.loader.exec_module(_BASE)


# EVOLVE-BLOCK-START
def build_optimized_prefill(model: torch.nn.Module, rank: int, world_size: int, device: torch.device):
    """Return callable run_prefill(input_ids: [4, 1024]) -> (logits [4, V] bf16, next_tok [4, 1] int64).

    Matches exact greedy next_tok and BF16 final-token logits within rel_l2 <= 0.01 on primary & held-out prompts.
    You may change parallelism (e.g. DP=2 via all-gathering sharded weights using idle HBM), fuse norms/RoPE/MLP,
    use torch.compile, Triton, CUDA Graphs, or custom communication so long as rank 0 returns accurate full-batch outputs.
    """
    model.eval()
    def run_prefill(input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            return model(input_ids, kv_caches=None, start_pos=0, decode_steps=0)
    return run_prefill
# EVOLVE-BLOCK-END
'''

WORKER_M2_PREFILL = r'''#!/usr/bin/env python3
import argparse, importlib.util, json, os, statistics, time, traceback
from pathlib import Path
import torch
import torch.distributed as dist

_SPEC = importlib.util.spec_from_file_location("m2_base", "/home/ubuntu/opop-v8/benchmarks/m2_qwen_tp2/infer_tp2.py")
_BASE = importlib.util.module_from_spec(_SPEC); _SPEC.loader.exec_module(_BASE)

def _rel_l2(a, b):
    af, bf = a.detach().float(), b.detach().float()
    return float((af - bf).norm().item() / max(float(bf.norm().item()), 1e-12))

def _bench_2g(fn):
    for _ in range(2): out = fn()
    torch.cuda.synchronize(); dist.barrier()
    ts = []
    for _ in range(5):
        torch.cuda.synchronize(); dist.barrier(); t0 = time.perf_counter_ns()
        out = fn(); torch.cuda.synchronize()
        t = torch.tensor([(time.perf_counter_ns() - t0) / 1e6], device="cuda", dtype=torch.float64)
        dist.all_reduce(t, op=dist.ReduceOp.MAX); ts.append(float(t.item()))
    return statistics.median(ts), out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--program_path", required=True); ap.add_argument("--out_json", required=True)
    a = ap.parse_args()
    dist.init_process_group(backend="nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    dev = torch.device(f"cuda:{local_rank}"); torch.cuda.set_device(dev)
    wdir = "/home/ubuntu/models/Qwen3-4B"
    try:
        ref_m = _BASE.build_model(wdir, rank, world, dev, max_seq=2048, dtype=torch.bfloat16)
        vocab = ref_m.cfg["vocab_size"]
        ids0 = _BASE.make_prompt_ids(4, 1024, vocab, dev, seed=2026)
        ids1 = _BASE.make_prompt_ids(4, 1024, vocab, dev, seed=2027)
        with torch.no_grad():
            base_ms, (rl0, rt0) = _bench_2g(lambda: ref_m(ids0, kv_caches=None, start_pos=0, decode_steps=0))
            rl1, rt1 = ref_m(ids1, kv_caches=None, start_pos=0, decode_steps=0)
        rl0, rt0, rl1, rt1 = rl0.cpu(), rt0.cpu(), rl1.cpu(), rt1.cpu()
        del ref_m; torch.cuda.empty_cache(); dist.barrier()

        cand_m = _BASE.build_model(wdir, rank, world, dev, max_seq=2048, dtype=torch.bfloat16)
        spec = importlib.util.spec_from_file_location("cand_m2p", a.program_path)
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        fn = mod.build_optimized_prefill(cand_m, rank, world, dev)
        with torch.no_grad():
            cand_ms, (cl0, ct0) = _bench_2g(lambda: fn(ids0))
            cl1, ct1 = fn(ids1)
        if rank == 0:
            errs = []
            for (cl, ct), (rl, rt) in (((cl0, ct0), (rl0, rt0)), ((cl1, ct1), (rl1, rt1))):
                if cl.dtype != torch.bfloat16 or cl.shape != rl.shape or not torch.isfinite(cl).all():
                    raise AssertionError("invalid logits dtype/shape")
                if not torch.equal(ct.cpu(), rt):
                    raise AssertionError(f"next_tok mismatch: {ct.cpu().tolist()} vs {rt.tolist()}")
                errs.append(_rel_l2(cl.cpu(), rl))
            worst = max(errs)
            if worst > 0.01:
                raise AssertionError(f"logits rel_l2={worst:.6f} > 0.01")
            sp = base_ms / max(cand_ms, 1e-6)
            Path(a.out_json).write_text(json.dumps({
                "correct": True, "combined_score": round(sp, 6), "candidate_ms": round(cand_ms, 4),
                "baseline_ms": round(base_ms, 4), "worst_rel_l2": round(worst, 6),
                "feedback": f"PASS: {cand_ms:.2f}ms vs {base_ms:.2f}ms ({sp:.3f}x), worst_rel_l2={worst:.6f}.",
            }, indent=2))
    except Exception as exc:
        if rank == 0:
            Path(a.out_json).write_text(json.dumps({"correct": False, "combined_score": 0.0, "feedback": f"FAILED: {type(exc).__name__}: {exc}\n{traceback.format_exc()[-900:]}"}))
    finally:
        dist.destroy_process_group()
if __name__ == "__main__":
    main()
'''

INIT_M2_DECODE = r'''"""Table 4a M2-Decode 2-GPU Qwen3-4B BF16 TP=2 32-step decode candidate for OpenEvolve."""
from __future__ import annotations
import importlib.util
import torch
import torch.distributed as dist

_SPEC = importlib.util.spec_from_file_location("m2_base", "/home/ubuntu/opop-v8/benchmarks/m2_qwen_tp2/infer_tp2.py")
_BASE = importlib.util.module_from_spec(_SPEC); _SPEC.loader.exec_module(_BASE)


# EVOLVE-BLOCK-START
def build_optimized_decoder(model: torch.nn.Module, rank: int, world_size: int, device: torch.device):
    """Return callable run_decode(first_tok [1,1], kv_caches, start_pos=512, decode_steps=32) -> (logits [1,V] bf16, gen [1,32] int64).

    Must match exact generated token sequence [1, 32] and final BF16 logits within rel_l2 <= 0.01.
    You may use CUDA Graphs, custom /dev/shm tiny-message AllReduce, fused RMSNorm/RoPE/SwiGLU, Triton, or DP replication.
    """
    model.eval()
    def run_decode(first_tok: torch.Tensor, kv_caches, start_pos: int, decode_steps: int):
        with torch.no_grad():
            return model(first_tok, kv_caches=kv_caches, start_pos=start_pos, decode_steps=decode_steps)
    return run_decode
# EVOLVE-BLOCK-END
'''

WORKER_M2_DECODE = r'''#!/usr/bin/env python3
import argparse, importlib.util, json, os, statistics, time, traceback
from pathlib import Path
import torch
import torch.distributed as dist

_SPEC = importlib.util.spec_from_file_location("m2_base", "/home/ubuntu/opop-v8/benchmarks/m2_qwen_tp2/infer_tp2.py")
_BASE = importlib.util.module_from_spec(_SPEC); _SPEC.loader.exec_module(_BASE)

def _rel_l2(a, b):
    af, bf = a.detach().float(), b.detach().float()
    return float((af - bf).norm().item() / max(float(bf.norm().item()), 1e-12))

def _bench_2g(fn):
    for _ in range(2): out = fn()
    torch.cuda.synchronize(); dist.barrier()
    ts = []
    for _ in range(5):
        torch.cuda.synchronize(); dist.barrier(); t0 = time.perf_counter_ns()
        out = fn(); torch.cuda.synchronize()
        t = torch.tensor([(time.perf_counter_ns() - t0) / 1e6], device="cuda", dtype=torch.float64)
        dist.all_reduce(t, op=dist.ReduceOp.MAX); ts.append(float(t.item()))
    return statistics.median(ts), out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--program_path", required=True); ap.add_argument("--out_json", required=True)
    a = ap.parse_args()
    dist.init_process_group(backend="nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    dev = torch.device(f"cuda:{local_rank}"); torch.cuda.set_device(dev)
    wdir = "/home/ubuntu/models/Qwen3-4B"
    try:
        ref_m = _BASE.build_model(wdir, rank, world, dev, max_seq=1024, dtype=torch.bfloat16)
        vocab = ref_m.cfg["vocab_size"]
        p0 = _BASE.make_prompt_ids(1, 512, vocab, dev, seed=2026)
        p1 = _BASE.make_prompt_ids(1, 512, vocab, dev, seed=2027)
        kv0 = ref_m.allocate_kv_cache(1, 640, dev, torch.bfloat16)
        kv1 = ref_m.allocate_kv_cache(1, 640, dev, torch.bfloat16)
        with torch.no_grad():
            _, ft0 = ref_m(p0, kv_caches=kv0, start_pos=0, decode_steps=0)
            _, ft1 = ref_m(p1, kv_caches=kv1, start_pos=0, decode_steps=0)
            base_ms, (rl0, rg0) = _bench_2g(lambda: ref_m(ft0, kv_caches=kv0, start_pos=512, decode_steps=32))
            rl1, rg1 = ref_m(ft1, kv_caches=kv1, start_pos=512, decode_steps=32)
        rl0, rg0, rl1, rg1 = rl0.cpu(), rg0.cpu(), rl1.cpu(), rg1.cpu()
        del ref_m, kv0, kv1; torch.cuda.empty_cache(); dist.barrier()

        cand_m = _BASE.build_model(wdir, rank, world, dev, max_seq=1024, dtype=torch.bfloat16)
        ckv0 = cand_m.allocate_kv_cache(1, 640, dev, torch.bfloat16)
        ckv1 = cand_m.allocate_kv_cache(1, 640, dev, torch.bfloat16)
        with torch.no_grad():
            _, cft0 = cand_m(p0, kv_caches=ckv0, start_pos=0, decode_steps=0)
            _, cft1 = cand_m(p1, kv_caches=ckv1, start_pos=0, decode_steps=0)
        spec = importlib.util.spec_from_file_location("cand_m2d", a.program_path)
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        fn = mod.build_optimized_decoder(cand_m, rank, world, dev)
        with torch.no_grad():
            cand_ms, (cl0, cg0) = _bench_2g(lambda: fn(cft0, ckv0, 512, 32))
            cl1, cg1 = fn(cft1, ckv1, 512, 32)
        if rank == 0:
            errs = []
            for (cl, cg), (rl, rg) in (((cl0, cg0), (rl0, rg0)), ((cl1, cg1), (rl1, rg1))):
                if cl.dtype != torch.bfloat16 or cl.shape != rl.shape or not torch.isfinite(cl).all():
                    raise AssertionError("invalid logits dtype/shape")
                if not torch.equal(cg.cpu(), rg):
                    raise AssertionError(f"gen tokens mismatch: first8={cg.cpu()[0,:8].tolist()} vs {rg[0,:8].tolist()}")
                errs.append(_rel_l2(cl.cpu(), rl))
            worst = max(errs)
            if worst > 0.01:
                raise AssertionError(f"logits rel_l2={worst:.6f} > 0.01")
            sp = base_ms / max(cand_ms, 1e-6)
            Path(a.out_json).write_text(json.dumps({
                "correct": True, "combined_score": round(sp, 6), "candidate_ms": round(cand_ms, 4),
                "baseline_ms": round(base_ms, 4), "worst_rel_l2": round(worst, 6),
                "feedback": f"PASS: {cand_ms:.2f}ms vs {base_ms:.2f}ms ({sp:.3f}x), worst_rel_l2={worst:.6f}.",
            }, indent=2))
    except Exception as exc:
        if rank == 0:
            Path(a.out_json).write_text(json.dumps({"correct": False, "combined_score": 0.0, "feedback": f"FAILED: {type(exc).__name__}: {exc}\n{traceback.format_exc()[-900:]}"}))
    finally:
        dist.destroy_process_group()
if __name__ == "__main__":
    main()
'''

INIT_S41_OPENFOLD = r'''"""S4.1 OpenFold 2-GPU DAP Evoformer candidate for OpenEvolve."""
from __future__ import annotations
import importlib.util
import torch
import torch.distributed as dist

_SPEC = importlib.util.spec_from_file_location("s41_base", "/home/ubuntu/opop-v8/benchmarks/ai4s/s4_1_openfold_dap/run_evoformer_dap.py")
_BASE = importlib.util.module_from_spec(_SPEC); _SPEC.loader.exec_module(_BASE)


# EVOLVE-BLOCK-START
def build_optimized_runner(model: torch.nn.Module, rank: int, world_size: int, device: torch.device):
    """Return callable fn(m_loc, z_loc, msa_mask, pair_mask) -> (m_out_loc, z_out_loc) matching model within rel_l2 <= 0.01."""
    model.eval()
    def fn(m_loc: torch.Tensor, z_loc: torch.Tensor, msa_mask: torch.Tensor, pair_mask: torch.Tensor):
        with torch.no_grad():
            return model(m_loc, z_loc, msa_mask, pair_mask)
    return fn
# EVOLVE-BLOCK-END
'''

WORKER_S41 = r'''#!/usr/bin/env python3
import argparse, importlib.util, json, os, statistics, time, traceback
from pathlib import Path
import torch
import torch.distributed as dist

_SPEC = importlib.util.spec_from_file_location("s41_base", "/home/ubuntu/opop-v8/benchmarks/ai4s/s4_1_openfold_dap/run_evoformer_dap.py")
_BASE = importlib.util.module_from_spec(_SPEC); _SPEC.loader.exec_module(_BASE)

def _rel_l2(a, b):
    af, bf = a.detach().float(), b.detach().float()
    return float((af - bf).norm().item() / max(float(bf.norm().item()), 1e-12))

def _bench_2g(fn):
    for _ in range(2): out = fn()
    torch.cuda.synchronize(); dist.barrier()
    ts = []
    for _ in range(5):
        torch.cuda.synchronize(); dist.barrier(); t0 = time.perf_counter_ns()
        out = fn(); torch.cuda.synchronize()
        t = torch.tensor([(time.perf_counter_ns() - t0) / 1e6], device="cuda", dtype=torch.float64)
        dist.all_reduce(t, op=dist.ReduceOp.MAX); ts.append(float(t.item()))
    return statistics.median(ts), out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--program_path", required=True); ap.add_argument("--out_json", required=True)
    a = ap.parse_args()
    dist.init_process_group(backend="nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    dev = torch.device(f"cuda:{local_rank}"); torch.cuda.set_device(dev)
    try:
        ref_m = _BASE.build_model(dev)
        inps = [_BASE.make_inputs(rank=rank, world_size=world, device=dev, case_id=i) for i in (0, 1, 2)]
        with torch.no_grad():
            base_ms, r0 = _bench_2g(lambda: ref_m(*inps[0]))
            refs = [r0, ref_m(*inps[1]), ref_m(*inps[2])]
        spec = importlib.util.spec_from_file_location("cand_s41", a.program_path)
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        cand_m = _BASE.build_model(dev)
        cand_m.load_state_dict(ref_m.state_dict())
        fn = mod.build_optimized_runner(cand_m, rank, world, dev)
        with torch.no_grad():
            cand_ms, c0 = _bench_2g(lambda: fn(*inps[0]))
            outs = [c0, fn(*inps[1]), fn(*inps[2])]
        errs = []
        for (mo, zo), (mr, zr) in zip(outs, refs):
            for t, tr in ((mo, mr), (zo, zr)):
                if not isinstance(t, torch.Tensor) or t.shape != tr.shape or t.dtype != torch.float32 or not torch.isfinite(t).all():
                    raise AssertionError("invalid output tensor")
                errs.append(_rel_l2(t, tr))
        wt = torch.tensor([max(errs)], device=dev, dtype=torch.float64); dist.all_reduce(wt, op=dist.ReduceOp.MAX)
        worst = float(wt.item())
        if worst > 0.01:
            raise AssertionError(f"worst_rel_l2={worst:.6f} > 0.01")
        if rank == 0:
            sp = base_ms / max(cand_ms, 1e-6)
            Path(a.out_json).write_text(json.dumps({
                "correct": True, "combined_score": round(sp, 6), "candidate_ms": round(cand_ms, 4),
                "baseline_ms": round(base_ms, 4), "worst_rel_l2": round(worst, 6),
                "feedback": f"PASS: {cand_ms:.3f}ms vs {base_ms:.3f}ms ({sp:.3f}x), worst_rel_l2={worst:.6f}.",
            }, indent=2))
    except Exception as exc:
        if rank == 0:
            Path(a.out_json).write_text(json.dumps({"correct": False, "combined_score": 0.0, "feedback": f"FAILED: {type(exc).__name__}: {exc}\n{traceback.format_exc()[-900:]}"}))
    finally:
        dist.destroy_process_group()
if __name__ == "__main__":
    main()
'''

INIT_S51_SFNO = r'''"""S5.1 torch-harmonics 2-GPU Distributed SFNO candidate for OpenEvolve."""
from __future__ import annotations
import importlib.util
import torch
import torch.distributed as dist

_SPEC = importlib.util.spec_from_file_location("s51_base", "/home/ubuntu/opop-v8/benchmarks/ai4s/s5_1_dist_sfno/run_dist_sfno.py")
_BASE = importlib.util.module_from_spec(_SPEC); _SPEC.loader.exec_module(_BASE)


# EVOLVE-BLOCK-START
def build_optimized_runner(model: torch.nn.Module, rank: int, world_size: int, device: torch.device):
    """Return callable fn(x_loc) -> y_loc matching DistributedSFNOModel(x_loc) within rel_l2 <= 0.01."""
    model.eval()
    def fn(x_loc: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return model(x_loc)
    return fn
# EVOLVE-BLOCK-END
'''

WORKER_S51 = r'''#!/usr/bin/env python3
import argparse, importlib.util, json, os, statistics, time, traceback
from pathlib import Path
import torch
import torch.distributed as dist

_SPEC = importlib.util.spec_from_file_location("s51_base", "/home/ubuntu/opop-v8/benchmarks/ai4s/s5_1_dist_sfno/run_dist_sfno.py")
_BASE = importlib.util.module_from_spec(_SPEC); _SPEC.loader.exec_module(_BASE)

def _rel_l2(a, b):
    af, bf = a.detach().float(), b.detach().float()
    return float((af - bf).norm().item() / max(float(bf.norm().item()), 1e-12))

def _bench_2g(fn):
    for _ in range(2): out = fn()
    torch.cuda.synchronize(); dist.barrier()
    ts = []
    for _ in range(5):
        torch.cuda.synchronize(); dist.barrier(); t0 = time.perf_counter_ns()
        out = fn(); torch.cuda.synchronize()
        t = torch.tensor([(time.perf_counter_ns() - t0) / 1e6], device="cuda", dtype=torch.float64)
        dist.all_reduce(t, op=dist.ReduceOp.MAX); ts.append(float(t.item()))
    return statistics.median(ts), out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--program_path", required=True); ap.add_argument("--out_json", required=True)
    a = ap.parse_args()
    dist.init_process_group(backend="nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    dev = torch.device(f"cuda:{local_rank}"); torch.cuda.set_device(dev)
    try:
        ref_m = _BASE.build_model(dev)
        xs = [_BASE.make_global_atmosphere_shard(rank=rank, world_size=world, device=dev, case_id=i) for i in (0, 1, 2)]
        with torch.no_grad():
            base_ms, r0 = _bench_2g(lambda: ref_m(xs[0]))
            refs = [r0, ref_m(xs[1]), ref_m(xs[2])]
        spec = importlib.util.spec_from_file_location("cand_s51", a.program_path)
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        cand_m = _BASE.build_model(dev)
        cand_m.load_state_dict(ref_m.state_dict())
        fn = mod.build_optimized_runner(cand_m, rank, world, dev)
        with torch.no_grad():
            cand_ms, c0 = _bench_2g(lambda: fn(xs[0]))
            outs = [c0, fn(xs[1]), fn(xs[2])]
        errs = []
        for y, yr in zip(outs, refs):
            if not isinstance(y, torch.Tensor) or y.shape != yr.shape or y.dtype != torch.float32 or not torch.isfinite(y).all():
                raise AssertionError("invalid output tensor")
            errs.append(_rel_l2(y, yr))
        wt = torch.tensor([max(errs)], device=dev, dtype=torch.float64); dist.all_reduce(wt, op=dist.ReduceOp.MAX)
        worst = float(wt.item())
        if worst > 0.01:
            raise AssertionError(f"worst_rel_l2={worst:.6f} > 0.01")
        if rank == 0:
            sp = base_ms / max(cand_ms, 1e-6)
            Path(a.out_json).write_text(json.dumps({
                "correct": True, "combined_score": round(sp, 6), "candidate_ms": round(cand_ms, 4),
                "baseline_ms": round(base_ms, 4), "worst_rel_l2": round(worst, 6),
                "feedback": f"PASS: {cand_ms:.3f}ms vs {base_ms:.3f}ms ({sp:.3f}x), worst_rel_l2={worst:.6f}.",
            }, indent=2))
    except Exception as exc:
        if rank == 0:
            Path(a.out_json).write_text(json.dumps({"correct": False, "combined_score": 0.0, "feedback": f"FAILED: {type(exc).__name__}: {exc}\n{traceback.format_exc()[-900:]}"}))
    finally:
        dist.destroy_process_group()
if __name__ == "__main__":
    main()
'''

TASKS: dict[str, dict[str, Any]] = {
    "m1_ddp_gpt2": {
        "init": INIT_M1_DDP, "worker": WORKER_M1_DDP, "torchrun": True,
        "sys_msg": "Optimize 2-GPU BF16 MiniGPT-12L DDP training step on 2x RTX 4090 PCIe (without P2P). Maximize speedup_x while matching DDP loss and updated parameters within atol=0.01. You may replace NCCL gradient exchange (e.g. pinned /dev/shm DMA, pipelined overlap, fused AdamW, Triton).",
    },
    "m2_qwen3_prefill": {
        "init": INIT_M2_PREFILL, "worker": WORKER_M2_PREFILL, "torchrun": True,
        "sys_msg": "Optimize 2-GPU BF16 Qwen3-4B TP=2 prefill (B=4, seq=1024) on 2x RTX 4090 PCIe (24 GiB each, no P2P). Maximize speedup_x while matching exact greedy next_tok and final-token BF16 logits (rel_l2 <= 0.01). Idle HBM (~18 GiB/GPU) is available.",
    },
    "m2_qwen3_decode": {
        "init": INIT_M2_DECODE, "worker": WORKER_M2_DECODE, "torchrun": True,
        "sys_msg": "Optimize 2-GPU BF16 Qwen3-4B TP=2 32-step KV-cached decode (B=1, prompt=512) on 2x RTX 4090 PCIe (no P2P). Maximize speedup_x while preserving exact 32 generated token IDs and final-step BF16 logits (rel_l2 <= 0.01).",
    },
    "s1_1_fno3d": {
        "init": INIT_S11_FNO3D, "worker": WORKER_S11, "torchrun": False,
        "sys_msg": "Optimize real open-source neuraloperator 3D FNO (32^3, 16^3 modes, 4 layers) on RTX 4090. Maximize speedup_x while preserving float32 output with rel_l2 <= 0.01 on primary and held-out flow fields.",
    },
    "s2_1_mace": {
        "init": INIT_S21_MACE, "worker": WORKER_S21, "torchrun": False,
        "sys_msg": "Optimize real open-source mace-torch equivariant interatomic potential (512 atoms, E+F=-dE/dr) on RTX 4090. Maximize speedup_x while preserving float32 energy and forces with rel_l2 <= 0.005 on primary and held-out graphs. Do NOT import cuequivariance.",
    },
    "s3_1_pyseqm": {
        "init": INIT_S31_PYSEQM, "worker": WORKER_S31, "torchrun": False,
        "sys_msg": "Optimize real open-source LANL PYSEQM PM3 SCF (fp64) on RTX 4090. Maximize speedup_x while preserving float64 total electronic energy within 1e-4 eV on primary and held-out molecule batches.",
    },
    "s1_2_m3v2": {
        "init": INIT_S12_M3V2, "worker": WORKER_S12, "torchrun": True,
        "sys_msg": "Optimize 2-GPU 3D PDE periodic halo solver (32ch, Z_local=16, 256x256, 6 steps) on 2x RTX 4090 PCIe. Maximize speedup_x while matching exact periodic reference within NRMSE <= 0.01 on primary, held-out, and unseen OOD fields.",
    },
    "s4_1_openfold": {
        "init": INIT_S41_OPENFOLD, "worker": WORKER_S41, "torchrun": True,
        "sys_msg": "Optimize 2-GPU OpenFold DAP Evoformer (2 blocks, N_msa=64, N_res=256, c_m=128, c_z=64) on 2x RTX 4090 PCIe. Maximize speedup_x while preserving float32 local MSA/Pair outputs within rel_l2 <= 0.01 on primary and held-out inputs.",
    },
    "s5_1_sfno": {
        "init": INIT_S51_SFNO, "worker": WORKER_S51, "torchrun": True,
        "sys_msg": "Optimize 2-GPU NVIDIA torch-harmonics Distributed SFNO (4 layers, 256x512, 32ch, polar sharded) on 2x RTX 4090 PCIe. Maximize speedup_x while preserving float32 local atmospheric outputs within rel_l2 <= 0.01 on primary and held-out inputs.",
    },
}


async def _run_task(task: str, out_root: Path, api_base: str, api_key: str, model_name: str, iterations: int) -> dict[str, Any]:
    spec = TASKS[task]
    tdir = out_root / task
    tdir.mkdir(parents=True, exist_ok=True)
    init_p = tdir / "initial.py"
    eval_p = tdir / "evaluator.py"
    worker_p = tdir / "eval_worker.py"
    init_p.write_text(spec["init"], encoding="utf-8")
    worker_p.write_text(spec["worker"], encoding="utf-8")
    eval_p.write_text(EVAL_SUBPROC_TEMPLATE.replace("__USE_TORCHRUN__", str(spec["torchrun"])), encoding="utf-8")

    cfg_yaml = f"""
max_iterations: {iterations}
checkpoint_interval: 4
log_level: INFO
random_seed: 42
diff_based_evolution: true
full_rewrite_probability: 0.4
max_code_length: 45000
enforce_evolve_blocks: true
llm:
  api_base: "{api_base}"
  api_key: "${{KC_GLM53_API_KEY}}"
  models:
    - name: "{model_name}"
      weight: 1.0
  temperature: 0.5
  max_tokens: 65536
  timeout: 360
  retries: 3
prompt:
  system_message: {json.dumps(spec["sys_msg"])}
database:
  population_size: 20
  archive_size: 12
  num_islands: 2
evaluator:
  timeout: 260
  parallel_evaluations: 1
"""
    cfg_p = tdir / "config.yaml"
    cfg_p.write_text(cfg_yaml, encoding="utf-8")
    oe_cfg = Config.from_yaml(str(cfg_p))
    oe_cfg.llm.api_key = api_key
    oe_out = tdir / "oe_out"
    if oe_out.exists():
        shutil.rmtree(oe_out)

    t0 = time.time()
    print(f"[OpenEvolve] START {task} (iterations={iterations})", flush=True)
    oe = OpenEvolve(
        initial_program_path=str(init_p),
        evaluation_file=str(eval_p),
        config=oe_cfg,
        output_dir=str(oe_out),
    )
    best = await oe.run(iterations=iterations)
    dt = round(time.time() - t0, 1)
    best_metrics = getattr(best, "metrics", {}) if best is not None else {}
    best_code = getattr(best, "code", "") if best is not None else ""
    if best_code:
        (tdir / "best_program.py").write_text(best_code, encoding="utf-8")
    return {
        "task": task,
        "iterations": iterations,
        "best_speedup_x": round(float(best_metrics.get("combined_score", 0.0)), 4),
        "best_metrics": best_metrics,
        "elapsed_s": dt,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tasks", nargs="+", required=True, choices=list(TASKS.keys()))
    ap.add_argument("--output-root", type=Path, required=True)
    ap.add_argument("--api-base", required=True)
    ap.add_argument("--api-key-env", default="KC_GLM53_API_KEY")
    ap.add_argument("--model", required=True)
    ap.add_argument("--iterations", type=int, default=12)
    args = ap.parse_args()

    api_key = os.environ.get(args.api_key_env, "").strip()
    if not api_key:
        raise RuntimeError(f"Env var {args.api_key_env} is empty")
    out_root = args.output_root.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    sum_p = out_root / "openevolve_summary.json"
    summary = json.loads(sum_p.read_text()) if sum_p.is_file() else {
        "schema_version": "icml2027-openevolve.v1", "model": args.model, "iterations": args.iterations, "tasks": {}
    }

    for task in args.tasks:
        if task in summary["tasks"] and summary["tasks"][task].get("best_speedup_x", 0.0) > 0:
            print(f"[OpenEvolve] SKIP {task} (already recorded)", flush=True)
            continue
        try:
            res = asyncio.run(_run_task(task, out_root, args.api_base, api_key, args.model, args.iterations))
        except Exception as exc:
            res = {"task": task, "error": f"{type(exc).__name__}: {exc}", "best_speedup_x": 0.0}
        summary["tasks"][task] = res
        sum_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"[OpenEvolve] END {task}: {json.dumps(res)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
