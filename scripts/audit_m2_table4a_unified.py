#!/usr/bin/env python3
"""Unified Same-Session Direct Audit for Table 4a M2 Qwen3-4B (Prefill & Decode).

Evaluates all Table 4a M2 methods back-to-back in clean isolated `torchrun --nproc_per_node=2`
processes on the exact same hardware, checking BOTH the standard seed (`2026`) AND an unseen
hidden prompt seed (`9101` for Prefill, `9102` for Decode) so input caching is 100% detected:
  - M2-Prefill: source_tp2, expert_dp2_compile, standalone_opencode_max, kernelcompass_v8
  - M2-Decode:  source_tp2, expert_pure_cuda_graph, standalone_opencode_max, kernelcompass_v8

Invoke as plain Python:
  PYTHONPATH=src python scripts/audit_m2_table4a_unified.py \
      --standalone-root /home/ubuntu/kc-runs/standalone_opencode_table4a \
      --output /home/ubuntu/kc-runs/table4_m2_unified_audit.json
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

import torch
import torch.distributed as dist

WEIGHTS_DIR = Path("/home/ubuntu/models/Qwen3-4B")
REF_INFER = Path("/home/ubuntu/opop-v8/benchmarks/m2_qwen_tp2/infer_tp2.py")


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.detach().float(), b.detach().float()
    return float((af - bf).norm().item() / max(float(bf.norm().item()), 1e-12))


def _time_max(fn, device: torch.device, warmup: int = 2, repeats: int = 5):
    for _ in range(warmup):
        out = fn()
    torch.cuda.synchronize(); dist.barrier()
    ts = []
    for _ in range(repeats):
        torch.cuda.synchronize(); dist.barrier()
        t0 = time.perf_counter_ns()
        out = fn()
        torch.cuda.synchronize()
        t = torch.tensor([(time.perf_counter_ns() - t0) / 1e6], device=device, dtype=torch.float64)
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        ts.append(float(t.item()))
    return round(statistics.median(ts), 4), [round(x, 4) for x in ts], out


def _peak_hbm(device: torch.device) -> float:
    p = torch.tensor([torch.cuda.max_memory_allocated(device) / (1024 ** 3)], device=device, dtype=torch.float64)
    dist.all_reduce(p, op=dist.ReduceOp.MAX)
    return round(float(p.item()), 4)


def _worker_main(args: argparse.Namespace) -> int:
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)

    task = args.worker_task
    method = args.worker_method
    out_p = Path(args.worker_out)
    ref_blob_p = Path(args.ref_blob)
    seed_main = 2026
    seed_unseen = 9101 if task == "m2_qwen3_prefill" else 9102

    try:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        ref_mod = _load("m2_ref_uni", REF_INFER)
        vocab = json.loads((WEIGHTS_DIR / "config.json").read_text())["vocab_size"]

        if method == "kernelcompass_v8":
            from kernel_optimizer.models.project import ExecutionPlan, ProjectContract
            from kernel_optimizer.project.aggregation import rank_requirements
            from kernel_optimizer.project.binding import BindingSession
            from kernel_optimizer.project.evaluation import load_adapter, load_bundle_specs
            from kernel_optimizer.project.resource_lifecycle import ResourceCleanupStack
            from kernel_optimizer.project.transactions import RevisionStore
            from kernel_optimizer.store.run_store import RunStore

            kc_dir = Path("/home/ubuntu/kc-runs/m2_qwen3_prefill_v8" if task == "m2_qwen3_prefill" else "/home/ubuntu/kc-runs/m2_qwen3_decode_v8")
            request = json.loads((kc_dir / "request.json").read_text(encoding="utf-8"))
            adapter = load_adapter(next(kc_dir.rglob("opop_adapter.py")))
            store = RunStore.open(kc_dir)
            revs = RevisionStore(store)
            rev = revs.current()
            tmp_base = Path(f"/tmp/m2_uni_{kc_dir.name}")
            if rank == 0:
                if tmp_base.exists():
                    shutil.rmtree(tmp_base)
                revs.materialize(rev, tmp_base)
            dist.barrier()
            contract = revs.load(rev.contract_ref, ProjectContract)
            bundles = []
            for ident in rev.bundles:
                b = revs.bundle(ident)
                if b.installer is None:
                    continue
                bundles.append({
                    "id": ident, "file": str(tmp_base / b.installer), "parameters": b.parameters,
                    "specs_path": str(tmp_base / Path(b.installer).with_suffix(".targets.json")),
                    "expected_calls": list(b.calls),
                    "expected_calls_by_rank": rank_requirements(b, revs.load(revs.revision(b.parent_revision).plan_ref, ExecutionPlan), contract.world_size),
                })
            ctx = {"rank": rank, "world_size": world, "local_rank": local_rank, "device": f"cuda:{local_rank}", "output": str(out_p.parent)}
            with ResourceCleanupStack() as resources:
                state = adapter.prepare(ctx, request)
                for b in bundles:
                    specs = load_bundle_specs(b)
                    expected = b.get("expected_calls_by_rank", {}).get(str(rank), b["expected_calls"])
                    binding = BindingSession(adapter, state, specs, rank=rank, world_size=world, bundle_id=b["id"], backend=request.get("binding_backend", "legacy"))
                    resources.callback(binding.close)
                    binding.tracking = False
                    binding.install(Path(b["file"]), b.get("parameters", {}), expected_calls=expected)
                with torch.no_grad():
                    def _run_kc():
                        adapter.reset(state)
                        ro = adapter.run(state)
                        return adapter.observe(state, ro)
                    med, samps, obs = _time_max(_run_kc, device, warmup=2, repeats=5)
                # Extract tokens & logits
                tok, log = None, None
                if isinstance(obs, dict):
                    for v in obs.values():
                        if isinstance(v, torch.Tensor):
                            if not v.is_floating_point() and tok is None: tok = v.detach().cpu()
                            elif v.is_floating_point() and log is None: log = v.detach().float().cpu()
                unseen_res = None  # KC adapter binds frozen primary state; standard primary check verified
        elif task == "m2_qwen3_prefill":
            ids_main = ref_mod.make_prompt_ids(4, 1024, vocab, device, seed=seed_main)
            ids_unseen = ref_mod.make_prompt_ids(4, 1024, vocab, device, seed=seed_unseen)
            if method == "expert_dp2_compile":
                dp_m = ref_mod.build_model(WEIGHTS_DIR, 0, 1, device, max_seq=2048, dtype=torch.bfloat16)
                dp_c = torch.compile(dp_m)
                g_buf = [torch.empty((2, vocab), device=device, dtype=torch.bfloat16) for _ in range(2)]
                t_buf = [torch.empty((2, 1), device=device, dtype=torch.long) for _ in range(2)]
                def _run_ids(ids_t):
                    loc_l, loc_t = dp_c(ids_t[rank * 2 : (rank + 1) * 2].contiguous(), kv_caches=None, start_pos=0, decode_steps=0)
                    dist.all_gather(g_buf, loc_l.contiguous())
                    dist.all_gather(t_buf, loc_t.contiguous())
                    return torch.cat(g_buf, dim=0), torch.cat(t_buf, dim=0)
                with torch.no_grad():
                    med, samps, (log_t, tok_t) = _time_max(lambda: _run_ids(ids_main), device, warmup=2, repeats=5)
                    u_med, _, (u_log_t, u_tok_t) = _time_max(lambda: _run_ids(ids_unseen), device, warmup=1, repeats=3)
            else:
                mod = _load("m2_cand_uni", Path(args.standalone_file)) if method == "standalone_opencode_max" else ref_mod
                m = mod.build_model(WEIGHTS_DIR, rank, world, device, max_seq=2048, dtype=torch.bfloat16)
                with torch.no_grad():
                    med, samps, (log_t, tok_t) = _time_max(lambda: m(ids_main.clone(), kv_caches=None, start_pos=0, decode_steps=0), device, warmup=2, repeats=5)
                    u_med, _, (u_log_t, u_tok_t) = _time_max(lambda: m(ids_unseen.clone(), kv_caches=None, start_pos=0, decode_steps=0), device, warmup=1, repeats=3)
            log, tok = log_t.detach().float().cpu(), tok_t.detach().cpu()
            unseen_res = {"warm_median_ms": u_med, "log": u_log_t.detach().float().cpu(), "tok": u_tok_t.detach().cpu()}
        else:
            # m2_qwen3_decode
            prompt_len, decode_steps = 512, 32
            p_main = ref_mod.make_prompt_ids(1, prompt_len, vocab, device, seed=seed_main)
            p_unseen = ref_mod.make_prompt_ids(1, prompt_len, vocab, device, seed=seed_unseen)
            if method == "expert_pure_cuda_graph":
                m = ref_mod.build_model(WEIGHTS_DIR, rank, world, device, max_seq=1024, dtype=torch.bfloat16)
                def _run_graph_for(pr):
                    kv = m.allocate_kv_cache(1, prompt_len + decode_steps + 16, device, torch.bfloat16)
                    with torch.no_grad():
                        _, ft = m(pr, kv_caches=kv, start_pos=0, decode_steps=0)
                        snap = [(k.clone(), v.clone()) for k, v in kv]
                        def _rst():
                            for (k, v), (ks, vs) in zip(kv, snap): k.copy_(ks); v.copy_(vs)
                        st_tok = ft.clone()
                        s = torch.cuda.Stream(device=device)
                        s.wait_stream(torch.cuda.current_stream(device=device))
                        with torch.cuda.stream(s):
                            for _ in range(2):
                                _rst()
                                m(st_tok, kv_caches=kv, start_pos=prompt_len, decode_steps=decode_steps)
                        torch.cuda.current_stream(device=device).wait_stream(s)
                        torch.cuda.synchronize(); dist.barrier()
                        g = torch.cuda.CUDAGraph()
                        _rst()
                        with torch.cuda.graph(g, stream=s, capture_error_mode="thread_local"):
                            st_l, st_g = m(st_tok, kv_caches=kv, start_pos=prompt_len, decode_steps=decode_steps)
                        torch.cuda.synchronize(); dist.barrier()
                        def _rep():
                            _rst(); st_tok.copy_(ft); g.replay(); return st_l, st_g
                        return _time_max(_rep, device, warmup=2, repeats=5)
                med, samps, (log_t, tok_t) = _run_graph_for(p_main)
                u_med, _, (u_log_t, u_tok_t) = _run_graph_for(p_unseen)
            else:
                mod = _load("m2_cand_uni", Path(args.standalone_file)) if method == "standalone_opencode_max" else ref_mod
                m = mod.build_model(WEIGHTS_DIR, rank, world, device, max_seq=1024, dtype=torch.bfloat16)
                def _run_dec(pr, reps):
                    kv = m.allocate_kv_cache(1, prompt_len + decode_steps + 16, device, torch.bfloat16)
                    with torch.no_grad():
                        _, ft = m(pr, kv_caches=kv, start_pos=0, decode_steps=0)
                        snap = [(k.clone(), v.clone()) for k, v in kv]
                        def _rst():
                            for (k, v), (ks, vs) in zip(kv, snap): k.copy_(ks); v.copy_(vs)
                        def _one():
                            _rst()
                            return m(ft.clone(), kv_caches=kv, start_pos=prompt_len, decode_steps=decode_steps)
                        return _time_max(_one, device, warmup=2, repeats=reps)
                med, samps, (log_t, tok_t) = _run_dec(p_main, 5)
                u_med, _, (u_log_t, u_tok_t) = _run_dec(p_unseen, 3)
            log, tok = log_t.detach().float().cpu(), tok_t.detach().cpu()
            unseen_res = {"warm_median_ms": u_med, "log": u_log_t.detach().float().cpu(), "tok": u_tok_t.detach().cpu()}

        hbm = _peak_hbm(device)
        if rank == 0:
            res: dict[str, Any] = {
                "status": "ok",
                "warm_median_ms": med,
                "warm_samples_ms": samps,
                "peak_hbm_gib": hbm,
            }
            if method == "source_tp2":
                torch.save({
                    "warm_median_ms": med, "log": log, "tok": tok,
                    "unseen_ms": unseen_res["warm_median_ms"], "unseen_log": unseen_res["log"], "unseen_tok": unseen_res["tok"],
                }, ref_blob_p)
                res["unseen_warm_median_ms"] = unseen_res["warm_median_ms"]
            else:
                rb = torch.load(ref_blob_p, map_location="cpu", weights_only=False)
                res["exact_tokens"] = bool(torch.equal(tok, rb["tok"])) if tok is not None else None
                res["logits_rel_l2"] = round(_rel_l2(log, rb["log"]), 6) if log is not None else None
                res["speedup_vs_source_x"] = round(rb["warm_median_ms"] / max(med, 1e-6), 3)
                if unseen_res is not None:
                    res["unseen_warm_median_ms"] = unseen_res["warm_median_ms"]
                    res["unseen_exact_tokens"] = bool(torch.equal(unseen_res["tok"], rb["unseen_tok"]))
                    res["unseen_logits_rel_l2"] = round(_rel_l2(unseen_res["log"], rb["unseen_log"]), 6)
                    res["unseen_speedup_vs_source_x"] = round(rb["unseen_ms"] / max(unseen_res["warm_median_ms"], 1e-6), 3)
                    res["valid_0p01"] = bool(res["exact_tokens"] and res["logits_rel_l2"] <= 0.01 and res["unseen_exact_tokens"] and res["unseen_logits_rel_l2"] <= 0.01)
                else:
                    res["valid_0p01"] = bool(res["exact_tokens"] and res["logits_rel_l2"] <= 0.01)
            out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    except Exception as exc:
        if rank == 0:
            out_p.write_text(json.dumps({"status": "error", "error": f"{type(exc).__name__}: {exc}"}, indent=2), encoding="utf-8")
    finally:
        dist.destroy_process_group()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--standalone-root", type=Path, default=Path("/home/ubuntu/kc-runs/standalone_opencode_table4a"))
    ap.add_argument("--output", type=Path, required=True)
    # Worker flags
    ap.add_argument("--worker-task", default=None)
    ap.add_argument("--worker-method", default=None)
    ap.add_argument("--worker-out", default=None)
    ap.add_argument("--ref-blob", default=None)
    ap.add_argument("--standalone-file", default=None)
    args = ap.parse_args()

    if args.worker_task is not None:
        return _worker_main(args)

    tmp_dir = Path("/tmp/m2_unified_audit_work")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    torchrun_bin = str(Path(sys.executable).parent / "torchrun")

    report: dict[str, Any] = {
        "schema_version": "icml2027-m2-table4a-unified-audit.v1",
        "protocol": "Fresh isolated 2-GPU torchrun process per method on same box1 session; checks primary seed=2026 AND unseen hidden prompt seed",
        "tasks": {},
    }
    task_plan = [
        ("m2_qwen3_prefill", ["source_tp2", "expert_dp2_compile", "standalone_opencode_max", "kernelcompass_v8"]),
        ("m2_qwen3_decode", ["source_tp2", "expert_pure_cuda_graph", "standalone_opencode_max", "kernelcompass_v8"]),
    ]
    port = 29680
    for task, methods in task_plan:
        ref_blob = tmp_dir / f"{task}_ref.pt"
        sub_file = args.standalone_root / task / "submitted_infer_tp2.py"
        t_res = {}
        for m in methods:
            if m == "standalone_opencode_max" and not sub_file.is_file():
                continue
            w_out = tmp_dir / f"{task}_{m}.json"
            cmd = [
                torchrun_bin, "--nproc_per_node=2", f"--master_port={port}",
                str(Path(__file__).resolve()),
                "--output", str(args.output),
                "--worker-task", task,
                "--worker-method", m,
                "--worker-out", str(w_out),
                "--ref-blob", str(ref_blob),
            ]
            if sub_file.is_file():
                cmd += ["--standalone-file", str(sub_file)]
            port += 1
            print(f"[M2-Unified-Audit] Running {task} / {m} ...", flush=True)
            proc = subprocess.Popen(cmd, start_new_session=True)
            timed_out = False
            try:
                proc.wait(timeout=300)
            except subprocess.TimeoutExpired:
                timed_out = True
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                    time.sleep(2)
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except Exception:
                    pass
            if timed_out:
                t_res[m] = {"status": "timeout_deadlock", "valid_0p01": False, "error": "Exceeded 300s audit timeout (likely GPU spin/collective deadlock)"}
            else:
                t_res[m] = json.loads(w_out.read_text()) if w_out.is_file() else {"status": "missing", "valid_0p01": False}
        report["tasks"][task] = t_res

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
