#!/usr/bin/env python3
"""Unified single-tenant shared-denominator 2-GPU direct audit across all 6 ParallelKernelBench tasks.

Measures every method in a fresh isolated `torchrun --nproc_per_node=2` process on the SAME host:
  1. `source`: official ParallelKernelBench reference `solution(*inputs)`
  2. `kc`: KernelCompass v8 committed champion (loaded via BindingSession identically to opop_evaluate)
  3. `openevolve`: OpenEvolve best_program.py (`build_optimized_solution`)
  4. `shinka`: ShinkaEvolve best main.py (`build_optimized_solution`)
  5. `raw_prof_v7` (optional, archived for Appendix): internal KC raw-profiling variant

For each task & method reports:
  - `primary_warm_median_ms` (10 timed steps after 3 warmups, worst-rank MAX across ranks, case_id=0)
  - `unseen_5case_worst_rel_l2` (5 distinct unseen random inputs case_id=101..105, rel_l2 <= 0.01 gate)
  - `unseen_5case_fresh_median_ms` (median per-call latency across the 5 freshly allocated unseen cases,
    exposing any cross-call pointer/weight caching vs true fresh-input speedup!)
  - `valid_0p01` (True iff all 5 unseen cases pass shape/dtype/finite and worst_rel_l2 <= 0.01)
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import signal
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import torch
import torch.distributed as dist

from benchmarks.pkb.common import PKB_TASKS, PkbReferenceModule, make_pkb_inputs


def _tensor_rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.detach().float(), b.detach().float()
    if af.is_complex() or bf.is_complex():
        af = torch.view_as_real(af.to(torch.complex64))
        bf = torch.view_as_real(bf.to(torch.complex64))
    return float((af - bf).norm().item() / max(float(bf.norm().item()), 1e-12))


def _check_match(cand: Any, ref: Any) -> float:
    if isinstance(ref, torch.Tensor):
        if not isinstance(cand, torch.Tensor):
            raise AssertionError(f"Expected Tensor, got {type(cand)}")
        if cand.shape != ref.shape or cand.dtype != ref.dtype:
            raise AssertionError(f"Shape/dtype mismatch: {cand.shape}/{cand.dtype} vs {ref.shape}/{ref.dtype}")
        if not torch.isfinite(cand.real if cand.is_complex() else cand).all():
            raise AssertionError("Non-finite output")
        return _tensor_rel_l2(cand, ref)
    if isinstance(ref, (tuple, list)):
        if not isinstance(cand, (tuple, list)) or len(cand) != len(ref):
            raise AssertionError("Sequence output mismatch")
        return max((_check_match(c, r) for c, r in zip(cand, ref)), default=0.0)
    return 0.0


def _clone_inp(x: Any) -> Any:
    if isinstance(x, torch.Tensor):
        return x.clone()
    if isinstance(x, torch.nn.Module):
        import copy
        return copy.deepcopy(x)
    if isinstance(x, tuple):
        return tuple(_clone_inp(e) for e in x)
    if isinstance(x, list):
        return [_clone_inp(e) for e in x]
    return x


def _load_kc_callable(task: str, bundle_dir: Path, rank: int, local_rank: int, world_size: int, device: torch.device, work_dir: Path):
    """Load materialized KC / raw_prof_v7 bundle using the task's real opop_adapter.py + BindingSession."""
    from kernel_optimizer.project.binding import BindingSession
    from kernel_optimizer.project.evaluation import load_bundle_specs
    from kernel_optimizer.project.resource_lifecycle import ResourceCleanupStack

    src_dir = bundle_dir / "source"
    adapter_path = src_dir / "opop_adapter.py"
    spec_mod = importlib.util.spec_from_file_location(f"pkb_adapter_{task}", str(adapter_path))
    adapter = importlib.util.module_from_spec(spec_mod)
    spec_mod.loader.exec_module(adapter)

    req_path = REPO_ROOT / "benchmarks" / "pkb" / task / "request.json"
    request = json.loads(req_path.read_text(encoding="utf-8"))
    request["source_root"] = str(req_path.parent)
    ctx = {
        "rank": rank,
        "world_size": world_size,
        "local_rank": local_rank,
        "device": f"cuda:{local_rank}",
        "output": str(work_dir),
    }
    state = adapter.prepare(ctx, request)

    meta = json.loads((bundle_dir / "bundles_meta.json").read_text(encoding="utf-8"))
    resources = ResourceCleanupStack()
    resources.__enter__()
    for b in meta:
        b_dict = {
            "id": b["id"],
            "file": str(src_dir / b["installer"]),
            "parameters": b.get("parameters") or {},
            "specs_path": str(src_dir / b["specs_path"]),
        }
        specs = load_bundle_specs(b_dict)
        binding = BindingSession(adapter, state, specs, rank=rank, world_size=world_size, bundle_id=b["id"], backend="legacy")
        resources.callback(binding.close)
        binding.tracking = False
        binding.install(Path(b_dict["file"]), b_dict["parameters"])

    # Detect which key run(state) reads inputs from (standard: "inputs", fallback: "primary_inputs" / "args")
    in_key = "inputs" if "inputs" in state else ("primary_inputs" if "primary_inputs" in state else ("args" if "args" in state else None))

    def fn(*inputs):
        if in_key is not None:
            state[in_key] = inputs
        with torch.no_grad():
            if in_key is not None and hasattr(adapter, "run"):
                return adapter.run(state)
            return state["model"](*inputs)

    return fn, resources


def _load_evo_callable(prog_path: Path, rank: int, world_size: int, device: torch.device):
    spec = importlib.util.spec_from_file_location("pkb_evo_cand", str(prog_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.build_optimized_solution(rank, world_size, device)


def _worker_main(args) -> int:
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    dist.init_process_group(backend="nccl", init_method="env://", rank=rank, world_size=world_size)

    task = args.worker_task
    method = args.worker_method
    spec = PKB_TASKS[task]
    out_json = Path(args.worker_out)
    session = None

    try:
        ref_model = PkbReferenceModule(spec["stem"]).to(device=device).eval()

        def ref_fn(*inputs):
            with torch.no_grad():
                return ref_model(*inputs)

        if method == "source":
            cand_fn = ref_fn
        elif method in ("kc", "raw_prof_v7"):
            cand_fn, session = _load_kc_callable(task, Path(args.worker_artifact), rank, local_rank, world_size, device, out_json.parent)
        else:
            cand_fn = _load_evo_callable(Path(args.worker_artifact), rank, world_size, device)

        # 1. Primary steady-state inputs (case_id=0)
        prim_in = make_pkb_inputs(
            problem_id=spec["problem_id"], shape=tuple(spec["shape"]),
            dtype_name=spec["dtype"], rank=rank, world_size=world_size,
            device=device, case_id=0,
        )
        # Warmup (3 calls) + primary accuracy check against ref
        ref_prim = ref_fn(*_clone_inp(prim_in))
        torch.cuda.synchronize(device)
        dist.barrier()

        prim_err = 0.0
        for wi in range(3):
            out = cand_fn(*_clone_inp(prim_in)) if wi == 0 else cand_fn(*prim_in)
            if wi == 0:
                prim_err = _check_match(out, ref_prim)
        torch.cuda.synchronize(device)
        dist.barrier()

        # 10 timed steady-state steps (worst-rank MAX)
        prim_samples = []
        for _ in range(10):
            dist.barrier()
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            _ = cand_fn(*prim_in)
            torch.cuda.synchronize(device)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            t_max = torch.tensor([dt_ms], device=device, dtype=torch.float64)
            dist.all_reduce(t_max, op=dist.ReduceOp.MAX)
            prim_samples.append(round(float(t_max.item()), 4))

        # 2. 5 distinct unseen fresh-tensor cases (case_id=101..105): BOTH accuracy AND fresh-call latency
        unseen_errs = []
        unseen_fresh_ms = []
        for cid in (101, 102, 103, 104, 105):
            u_in = make_pkb_inputs(
                problem_id=spec["problem_id"], shape=tuple(spec["shape"]),
                dtype_name=spec["dtype"], rank=rank, world_size=world_size,
                device=device, case_id=cid,
            )
            u_ref = ref_fn(*_clone_inp(u_in))
            torch.cuda.synchronize(device)
            dist.barrier()
            t0 = time.perf_counter()
            u_out = cand_fn(*u_in)
            torch.cuda.synchronize(device)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            err = _check_match(u_out, u_ref)
            t_max = torch.tensor([dt_ms], device=device, dtype=torch.float64)
            e_max = torch.tensor([err], device=device, dtype=torch.float64)
            dist.all_reduce(t_max, op=dist.ReduceOp.MAX)
            dist.all_reduce(e_max, op=dist.ReduceOp.MAX)
            unseen_fresh_ms.append(round(float(t_max.item()), 4))
            unseen_errs.append(round(float(e_max.item()), 6))

        worst_err = max([prim_err] + unseen_errs)
        res = {
            "status": "ok",
            "primary_warm_median_ms": round(statistics.median(prim_samples), 4),
            "primary_samples_ms": prim_samples,
            "primary_rel_l2": round(prim_err, 6),
            "unseen_5case_fresh_median_ms": round(statistics.median(unseen_fresh_ms), 4),
            "unseen_5case_fresh_samples_ms": unseen_fresh_ms,
            "unseen_5case_rel_l2s": unseen_errs,
            "worst_rel_l2": round(worst_err, 6),
            "valid_0p01": bool(worst_err <= 0.01),
        }
        if rank == 0:
            out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    except Exception as exc:
        if rank == 0:
            out_json.write_text(json.dumps({
                "status": "error",
                "valid_0p01": False,
                "error": f"{type(exc).__name__}: {exc}",
            }, indent=2), encoding="utf-8")
    finally:
        if session is not None:
            try:
                session.__exit__(None, None, None)
            except Exception:
                pass
        dist.destroy_process_group()
    return 0


def _materialize_local_kc(run_dir: Path, dst: Path) -> Path | None:
    if not run_dir.is_dir():
        return None
    from kernel_optimizer.store.run_store import RunStore
    from kernel_optimizer.project.transactions import RevisionStore

    st = RunStore.open(run_dir)
    rs = RevisionStore(st)
    rev = rs.current()
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)
    rs.materialize(rev, dst / "source")
    bundles = []
    for bid in rev.bundles:
        b = rs.bundle(bid)
        bundles.append({
            "id": bid,
            "installer": b.installer,
            "parameters": b.parameters,
            "specs_path": str(Path(b.installer).with_suffix(".targets.json")),
        })
    (dst / "bundles_meta.json").write_text(json.dumps(bundles, indent=2), encoding="utf-8")
    return dst


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--part1-export", type=Path, required=True, help="Exported Part 1 champions dir (pkb13,16,59)")
    ap.add_argument("--part2-root", type=Path, required=True, help="Local Part 2 campaign dir (pkb36,49,54)")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--include-raw-prof", action="store_true", help="Also audit internal raw_prof_v7 for Appendix")
    # Worker internal flags
    ap.add_argument("--worker-task", default=None)
    ap.add_argument("--worker-method", default=None)
    ap.add_argument("--worker-artifact", default=None)
    ap.add_argument("--worker-out", default=None)
    args = ap.parse_args()

    if args.worker_task is not None:
        return _worker_main(args)

    work = Path("/tmp/pkb_e1_unified_audit_work")
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)
    mat_dir = work / "materialized_part2"
    torchrun_bin = str(Path(sys.executable).parent / "torchrun")

    part1_tasks = {"pkb13_gemm_allreduce", "pkb16_gemm_reducescatter", "pkb59_physicsnemo_rfft"}
    ordered_tasks = [
        "pkb13_gemm_allreduce",
        "pkb16_gemm_reducescatter",
        "pkb36_ulysses_seq2head",
        "pkb49_moe_ep_balanced",
        "pkb54_ring_attention",
        "pkb59_physicsnemo_rfft",
    ]
    methods = ["source", "kc", "openevolve", "shinka"]
    if args.include_raw_prof:
        methods.append("raw_prof_v7")

    p2_sum = json.loads((args.part2_root / "pkb_campaign_summary.json").read_text(encoding="utf-8"))

    report: dict[str, Any] = {
        "schema_version": "icml2027-pkb-e1-unified-6task-audit.v1",
        "protocol": "Single-tenant isolated 2-GPU torchrun per method on same box2 (driver 580); 10 warm steady steps (case 0) + 5 distinct unseen fresh-tensor cases (101..105); worst-rank MAX timing; rel_l2 <= 0.01 gate",
        "tasks": {},
    }

    port = 29710
    for task in ordered_tasks:
        is_p1 = task in part1_tasks
        t_res: dict[str, Any] = {}
        for m in methods:
            art: Path | None = None
            if m == "source":
                art = Path("source")
            elif is_p1:
                if m == "kc":
                    art = args.part1_export / "kc" / task
                elif m == "raw_prof_v7":
                    art = args.part1_export / "true_vanilla" / task
                elif m == "openevolve":
                    art = args.part1_export / "openevolve" / task / "best_program.py"
                elif m == "shinka":
                    art = args.part1_export / "shinka" / task / "main.py"
            else:
                if m == "kc":
                    art = _materialize_local_kc(args.part2_root / "kc" / task, mat_dir / "kc" / task)
                elif m == "raw_prof_v7":
                    art = _materialize_local_kc(args.part2_root / "true_vanilla" / task, mat_dir / "raw_prof_v7" / task)
                elif m == "openevolve":
                    art = args.part2_root / "openevolve" / task / "oe_out" / "best" / "best_program.py"
                elif m == "shinka":
                    art = args.part2_root / "shinka" / task / "results" / "best" / "main.py"
                    if not art.is_file():
                        bg = ((p2_sum.get("tasks") or {}).get(task) or {}).get("shinka", {}).get("best_gen")
                        if bg:
                            art = args.part2_root / "shinka" / task / "results" / bg / "main.py"

            if m != "source" and (art is None or not art.exists()):
                t_res[m] = {"status": "missing_artifact", "valid_0p01": False}
                continue

            w_out = work / f"{task}_{m}.json"
            cmd = [
                torchrun_bin, "--nproc_per_node=2", f"--master_port={port}",
                str(Path(__file__).resolve()),
                "--part1-export", str(args.part1_export),
                "--part2-root", str(args.part2_root),
                "--output", str(args.output),
                "--worker-task", task,
                "--worker-method", m,
                "--worker-artifact", str(art),
                "--worker-out", str(w_out),
            ]
            port += 1
            print(f"[PKB-Unified-Audit] {task} / {m} ...", flush=True)
            proc = subprocess.Popen(cmd, start_new_session=True)
            timed_out = False
            try:
                proc.wait(timeout=180)
            except subprocess.TimeoutExpired:
                timed_out = True
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                    time.sleep(2)
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except Exception:
                    pass
            if timed_out:
                t_res[m] = {"status": "timeout_deadlock", "valid_0p01": False}
            else:
                t_res[m] = json.loads(w_out.read_text(encoding="utf-8")) if w_out.is_file() else {"status": "crash_no_output", "valid_0p01": False}

        # Compute shared-denominator speedups vs `source`
        src_prim = (t_res.get("source") or {}).get("primary_warm_median_ms")
        src_fresh = (t_res.get("source") or {}).get("unseen_5case_fresh_median_ms")
        for m, md in t_res.items():
            if m == "source" or md.get("status") != "ok":
                continue
            if src_prim and md.get("primary_warm_median_ms"):
                md["primary_speedup_vs_source_x"] = round(src_prim / max(md["primary_warm_median_ms"], 1e-6), 3)
            if src_fresh and md.get("unseen_5case_fresh_median_ms"):
                md["fresh_speedup_vs_source_x"] = round(src_fresh / max(md["unseen_5case_fresh_median_ms"], 1e-6), 3)

        report["tasks"][task] = t_res
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Compute geomeans across valid tasks
    import math
    geomeans = {}
    for m in [x for x in methods if x != "source"]:
        ps = [report["tasks"][t][m]["primary_speedup_vs_source_x"]
              for t in ordered_tasks
              if report["tasks"][t].get(m, {}).get("valid_0p01") and report["tasks"][t][m].get("primary_speedup_vs_source_x")]
        fs = [report["tasks"][t][m]["fresh_speedup_vs_source_x"]
              for t in ordered_tasks
              if report["tasks"][t].get(m, {}).get("valid_0p01") and report["tasks"][t][m].get("fresh_speedup_vs_source_x")]
        geomeans[m] = {
            "valid_count": len(ps),
            "primary_geomean_x": round(math.exp(sum(math.log(x) for x in ps) / len(ps)), 3) if ps else None,
            "fresh_geomean_x": round(math.exp(sum(math.log(x) for x in fs) / len(fs)), 3) if fs else None,
        }
    report["summary_geomeans"] = geomeans
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["summary_geomeans"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
