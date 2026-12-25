#!/usr/bin/env python3
"""Zero-token baseline measurement for all 6 AI4S tasks (Ref, torch.compile, cuEquivariance).

Run under:
  torchrun --nproc_per_node=2 scripts/measure_ai4s_baselines.py --output results/ai4s_zero_token_baselines.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import statistics
import time
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

REPO = Path(__file__).resolve().parents[1]


def _load(name: str, rel: str):
    path = REPO / rel
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _bench_1gpu(fn, warmup: int = 2, repeats: int = 5):
    for _ in range(warmup):
        out = fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    ts = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        t0 = time.perf_counter_ns()
        out = fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter_ns() - t0) / 1e6)
    peak_gib = round(torch.cuda.max_memory_allocated() / (1024**3), 4)
    return {"median_ms": round(statistics.median(ts), 4), "samples_ms": [round(x, 4) for x in ts], "peak_hbm_gib": peak_gib}, out


def _bench_2gpu(fn, warmup: int = 2, repeats: int = 5):
    for _ in range(warmup):
        out = fn()
    torch.cuda.synchronize()
    dist.barrier()
    torch.cuda.reset_peak_memory_stats()
    ts = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        dist.barrier()
        t0 = time.perf_counter_ns()
        out = fn()
        torch.cuda.synchronize()
        t = torch.tensor([(time.perf_counter_ns() - t0) / 1e6], device="cuda", dtype=torch.float64)
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        ts.append(float(t.item()))
    tp = torch.tensor([torch.cuda.max_memory_allocated() / (1024**3)], device="cuda", dtype=torch.float64)
    dist.all_reduce(tp, op=dist.ReduceOp.MAX)
    return {"median_ms": round(statistics.median(ts), 4), "samples_ms": [round(x, 4) for x in ts], "peak_hbm_gib": round(float(tp.item()), 4)}, out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=REPO / "results/ai4s_zero_token_baselines.json")
    args = parser.parse_args()

    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)

    report: dict[str, Any] = {"gpu": torch.cuda.get_device_name(device), "world_size": dist.get_world_size(), "tasks": {}}

    # --- 1-GPU tasks run on rank 0 ---
    if rank == 0:
        # S1.1 neuraloperator 3D FNO
        m1 = _load("s11", "benchmarks/ai4s/s1_1_fno3d/run_fno3d.py")
        fno = m1.build_model(device)
        x = m1.make_flow_field(device=device, case_id=0)
        with torch.no_grad():
            e1, y1 = _bench_1gpu(lambda: fno(x))
            t0 = time.perf_counter()
            fno_c = torch.compile(fno)
            _ = fno_c(x)
            torch.cuda.synchronize()
            c_cold = round((time.perf_counter() - t0) * 1000.0, 2)
            c1, y1c = _bench_1gpu(lambda: fno_c(x))
            c1["cold_compile_ms"] = c_cold
            c1["rel_l2"] = round(float((y1 - y1c).norm().item() / max(float(y1.norm().item()), 1e-12)), 6)
        report["tasks"]["s1_1_fno3d"] = {"gpus": 1, "eager": e1, "torch_compile": c1}
        del fno, fno_c, x, y1, y1c
        torch.cuda.empty_cache()

        # S2.1 mace-torch + official cuEquivariance expert ceiling + torch.compile
        m2 = _load("s21", "benchmarks/ai4s/s2_1_mace/run_mace.py")
        mace_mod = m2.build_model(device)
        runner = m2.MaceForceRunner(mace_mod).eval()
        data = m2.make_atomic_graph(device=device, case_id=0)
        e2, (E0, F0) = _bench_1gpu(lambda: runner(data))
        s2_entry: dict[str, Any] = {"gpus": 1, "n_atoms": 512, "n_edges": int(data["edge_index"].shape[1]), "eager": e2}
        try:
            from mace.cli.convert_e3nn_cueq import run as e3nn_to_cueq
            mace_cueq = e3nn_to_cueq(mace_mod, device="cuda").eval()
            runner_cueq = m2.MaceForceRunner(mace_cueq).eval()
            q2, (Eq, Fq) = _bench_1gpu(lambda: runner_cueq(data))
            q2["speedup_x"] = round(e2["median_ms"] / q2["median_ms"], 3)
            q2["energy_abs_diff"] = round(float((E0 - Eq).abs().max().item()), 6)
            q2["force_rel_l2"] = round(float((F0 - Fq).norm().item() / max(float(F0.norm().item()), 1e-12)), 6)
            s2_entry["cuequivariance_expert"] = q2
            del mace_cueq, runner_cueq
        except Exception as exc:
            s2_entry["cuequivariance_expert"] = {"error": f"{type(exc).__name__}: {exc}"}
        try:
            t0 = time.perf_counter()
            runner_c = torch.compile(runner)
            _ = runner_c(data)
            torch.cuda.synchronize()
            c_cold = round((time.perf_counter() - t0) * 1000.0, 2)
            c2, (Ec, Fc) = _bench_1gpu(lambda: runner_c(data))
            c2["cold_compile_ms"] = c_cold
            c2["force_rel_l2"] = round(float((F0 - Fc).norm().item() / max(float(F0.norm().item()), 1e-12)), 6)
            s2_entry["torch_compile"] = c2
        except Exception as exc:
            s2_entry["torch_compile"] = {"error": f"{type(exc).__name__}: {exc}"}
        report["tasks"]["s2_1_mace"] = s2_entry
        del mace_mod, runner, data
        torch.cuda.empty_cache()

        # S3.1 LANL PYSEQM PM3 SCF
        m3 = _load("s31", "benchmarks/ai4s/s3_1_pyseqm/run_pyseqm.py")
        seqm_r = m3.PyseqmScfRunner(device).eval()
        sp, co = m3.make_molecule_batch(device=device, case_id=0)
        e3, et0 = _bench_1gpu(lambda: seqm_r(sp, co), warmup=1, repeats=5)
        s3_entry: dict[str, Any] = {"gpus": 1, "eager": e3, "mean_etot_eV": round(float(et0.mean().item()), 5)}
        try:
            t0 = time.perf_counter()
            seqm_c = torch.compile(seqm_r)
            _ = seqm_c(sp, co)
            torch.cuda.synchronize()
            c_cold = round((time.perf_counter() - t0) * 1000.0, 2)
            c3, etc = _bench_1gpu(lambda: seqm_c(sp, co), warmup=1, repeats=5)
            c3["cold_compile_ms"] = c_cold
            c3["max_diff_eV"] = round(float((et0 - etc).abs().max().item()), 6)
            s3_entry["torch_compile"] = c3
        except Exception as exc:
            s3_entry["torch_compile"] = {"error": f"{type(exc).__name__}: {exc}"}
        report["tasks"]["s3_1_pyseqm"] = s3_entry
        del seqm_r, sp, co
        torch.cuda.empty_cache()

    dist.barrier()

    # --- 2-GPU tasks run across both ranks ---
    # S4.1 OpenFold 2-GPU DAP Evoformer
    m4 = _load("s41", "benchmarks/ai4s/s4_1_openfold_dap/run_evoformer_dap.py")
    evo = m4.build_model(device)
    inp4 = m4.make_inputs(rank=rank, world_size=2, device=device, case_id=0)
    with torch.no_grad():
        e4, (mo4, zo4) = _bench_2gpu(lambda: evo(*inp4), warmup=1, repeats=4)
        s4_entry: dict[str, Any] = {"gpus": 2, "eager": e4}
        try:
            t0 = time.perf_counter()
            evo_c = torch.compile(evo)
            _ = evo_c(*inp4)
            torch.cuda.synchronize(); dist.barrier()
            c_cold = round((time.perf_counter() - t0) * 1000.0, 2)
            c4, (mo4c, zo4c) = _bench_2gpu(lambda: evo_c(*inp4), warmup=1, repeats=4)
            c4["cold_compile_ms"] = c_cold
            c4["m_rel_l2"] = round(float((mo4 - mo4c).norm().item() / max(float(mo4.norm().item()), 1e-12)), 6)
            s4_entry["torch_compile"] = c4
        except Exception as exc:
            s4_entry["torch_compile"] = {"error": f"{type(exc).__name__}: {exc}"}
    report["tasks"]["s4_1_openfold"] = s4_entry
    del evo, inp4
    torch.cuda.empty_cache()
    dist.barrier()

    # S5.1 torch-harmonics 2-GPU Distributed SFNO
    m5 = _load("s51", "benchmarks/ai4s/s5_1_dist_sfno/run_dist_sfno.py")
    sfno = m5.build_model(device)
    x5 = m5.make_global_atmosphere_shard(rank=rank, world_size=2, device=device, case_id=0)
    with torch.no_grad():
        e5, y5 = _bench_2gpu(lambda: sfno(x5), warmup=2, repeats=5)
        s5_entry: dict[str, Any] = {"gpus": 2, "eager": e5}
        try:
            t0 = time.perf_counter()
            sfno_c = torch.compile(sfno)
            _ = sfno_c(x5)
            torch.cuda.synchronize(); dist.barrier()
            c_cold = round((time.perf_counter() - t0) * 1000.0, 2)
            c5, y5c = _bench_2gpu(lambda: sfno_c(x5), warmup=2, repeats=5)
            c5["cold_compile_ms"] = c_cold
            c5["rel_l2"] = round(float((y5 - y5c).norm().item() / max(float(y5.norm().item()), 1e-12)), 6)
            s5_entry["torch_compile"] = c5
        except Exception as exc:
            s5_entry["torch_compile"] = {"error": f"{type(exc).__name__}: {exc}"}
    report["tasks"]["s5_1_sfno"] = s5_entry

    if rank == 0:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
