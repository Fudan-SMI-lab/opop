#!/usr/bin/env python3
"""Unified Same-Session 5-Step Unseen-Batch Max-Rank Audit for Table 4a M1 DDP GPT-2.

Runs each candidate back-to-back in its own clean isolated `torchrun --nproc_per_node=2`
process (so NCCL_BUFFSIZE, torch.compile caches, and CUDA state never cross-contaminate)
on the EXACT SAME 5 unseen random batches (`seed = 77000 + 131*s + rank`), comparing:
  1. source_ddp               (unmodified PyTorch DDP)
  2. tuned_ddp_compile        (0-token expert: bucket=100MB, static_graph, grad_as_view, fused AdamW, torch.compile)
  3. infrarsi_bcomp_max       (exact promoted c1: bucket=50, static_graph, grad_as_view, fused_adamw, compile=reduce-overhead, NCCL_BUFFSIZE=8388608)
  4. optico_max               (exact promoted c4: bucket=100, static_graph, grad_as_view, fused_adamw, compile=reduce-overhead, NCCL_BUFFSIZE=2097152)
  5. standalone_opencode_max  (submitted `train.py` from standalone bare OpenCode, if present)
  6. kernelcompass_v8         (published revision from `--kc-run` via exact RevisionStore + BindingSession)

Invoke as plain Python (orchestrates torchrun workers):
  PYTHONPATH=src python scripts/audit_m1_table4a_unified.py \
      --kc-run /home/ubuntu/kc-runs/m1_ddp_gpt2_v82_kc \
      --standalone-file /home/ubuntu/kc-runs/standalone_opencode_table4a/m1_ddp_gpt2/submitted_train.py \
      --output /home/ubuntu/kc-runs/table4_m1_unified_audit.json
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
from torch.nn.parallel import DistributedDataParallel as DDP

REF_TRAIN = Path("/home/ubuntu/opop-v8/benchmarks/m1_ddp_gpt2/train.py")


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_unseen_batch(step_idx: int, rank: int, device: torch.device):
    g = torch.Generator(device="cpu").manual_seed(77000 + 131 * step_idx + rank)
    toks = torch.randint(0, 8192, (4, 512 + 1), generator=g, dtype=torch.long)
    return toks[:, :-1].to(device), toks[:, 1:].to(device)


def _flat_params(model) -> torch.Tensor:
    return torch.cat([p.detach().float().reshape(-1) for p in model.parameters()])


def _worker_main(args: argparse.Namespace) -> int:
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)

    mode = args.worker_mode
    steps = args.steps
    params_path = Path(args.params_out)
    ref_params_path = Path(args.ref_params) if args.ref_params else None
    out_json = Path(args.worker_out)

    try:
        if mode == "kernelcompass_v8":
            from kernel_optimizer.models.project import ExecutionPlan, ProjectContract
            from kernel_optimizer.project.aggregation import rank_requirements
            from kernel_optimizer.project.binding import BindingSession
            from kernel_optimizer.project.evaluation import load_adapter, load_bundle_specs
            from kernel_optimizer.project.resource_lifecycle import ResourceCleanupStack
            from kernel_optimizer.project.transactions import RevisionStore
            from kernel_optimizer.store.run_store import RunStore

            kc_run = Path(args.kc_run)
            request = json.loads((kc_run / "request.json").read_text(encoding="utf-8"))
            adapter_path = next(kc_run.rglob("opop_adapter.py"))
            adapter = load_adapter(adapter_path)
            store = RunStore.open(kc_run)
            revs = RevisionStore(store)
            rev = revs.current()
            tmp_base = Path(f"/tmp/m1_uni_kc_{kc_run.name}")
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
                    "id": ident,
                    "file": str(tmp_base / b.installer),
                    "parameters": b.parameters,
                    "specs_path": str(tmp_base / Path(b.installer).with_suffix(".targets.json")),
                    "expected_calls": list(b.calls),
                    "expected_calls_by_rank": rank_requirements(
                        b, revs.load(revs.revision(b.parent_revision).plan_ref, ExecutionPlan), contract.world_size
                    ),
                })
            ctx = {"rank": rank, "world_size": world, "local_rank": local_rank, "device": f"cuda:{local_rank}", "output": str(out_json.parent)}
            with ResourceCleanupStack() as resources:
                state = adapter.prepare(ctx, request)
                for b in bundles:
                    specs = load_bundle_specs(b)
                    expected = b.get("expected_calls_by_rank", {}).get(str(rank), b["expected_calls"])
                    binding = BindingSession(adapter, state, specs, rank=rank, world_size=world, bundle_id=b["id"], backend=request.get("binding_backend", "legacy"))
                    resources.callback(binding.close)
                    binding.tracking = False
                    binding.install(Path(b["file"]), b.get("parameters", {}), expected_calls=expected)
                for _ in range(2):
                    adapter.reset(state)
                    adapter.run(state)
                torch.cuda.synchronize(); dist.barrier()
                adapter.reset(state)
                losses, step_ms = [], []
                for s in range(steps):
                    x, y = _make_unseen_batch(s, rank, device)
                    for kx, ky in (("x", "y"), ("inputs", "targets"), ("input_ids", "labels")):
                        if kx in state and ky in state:
                            state[kx], state[ky] = x, y
                            break
                    torch.cuda.synchronize(); dist.barrier()
                    t0 = time.perf_counter_ns()
                    res_out = adapter.run(state)
                    torch.cuda.synchronize()
                    t = torch.tensor([(time.perf_counter_ns() - t0) / 1e6], device=device, dtype=torch.float64)
                    dist.all_reduce(t, op=dist.ReduceOp.MAX)
                    step_ms.append(round(float(t.item()), 4))
                    obs = adapter.observe(state, res_out)
                    lv = obs.get("loss") if isinstance(obs, dict) else obs
                    if isinstance(lv, torch.Tensor):
                        lv = float(lv.detach().float().item())
                    losses.append(round(float(lv), 6))
                models = adapter.models(state)
                final_p = torch.cat([p.detach().float().reshape(-1) for k in sorted(models.keys()) for p in models[k].parameters()]).cpu()
        else:
            mod = _load("m1_mod_uni", Path(args.standalone_file) if mode == "standalone_opencode_max" else REF_TRAIN)

            def _build_obj():
                torch.manual_seed(2026)
                base = mod.MiniGPT(vocab_size=8192, seq_len=512, n_layer=12, n_head=12, n_embd=768).to(device=device, dtype=torch.bfloat16)
                if mode == "standalone_opencode_max":
                    if hasattr(mod, "build_trainer"):
                        m_obj, opt = mod.build_trainer(base, local_rank, rank, world, device)
                    else:
                        m_obj = DDP(base, device_ids=[local_rank])
                        opt = torch.optim.AdamW(m_obj.parameters(), lr=1e-4, weight_decay=0.01)
                    return base, m_obj, opt
                ddp_kw = {"device_ids": [local_rank]}
                fused = False
                use_compile = False
                compile_mode = "default"
                if mode == "tuned_ddp_compile":
                    ddp_kw.update(bucket_cap_mb=100, gradient_as_bucket_view=True, static_graph=True)
                    fused, use_compile, compile_mode = True, True, "reduce-overhead"
                elif mode == "infrarsi_bcomp_max":
                    ddp_kw.update(bucket_cap_mb=50, gradient_as_bucket_view=True, static_graph=True)
                    fused, use_compile, compile_mode = True, True, "reduce-overhead"
                elif mode == "optico_max":
                    ddp_kw.update(bucket_cap_mb=100, gradient_as_bucket_view=True, static_graph=True)
                    fused, use_compile, compile_mode = True, True, "reduce-overhead"
                m_obj = DDP(base, **ddp_kw)
                if use_compile:
                    m_obj = torch.compile(m_obj, mode=compile_mode)
                opt = torch.optim.AdamW(m_obj.parameters(), lr=1e-4, weight_decay=0.01, fused=fused)
                return base, m_obj, opt

            # 2 warmup steps (including torch.compile / cudagraph warmup), then fresh init for exact 5-step rollout
            bw, mw, ow = _build_obj()
            for s in range(2):
                x, y = _make_unseen_batch(90 + s, rank, device)
                _ = mod.train_step(mw, ow, x, y)
            del bw, mw, ow
            torch.cuda.synchronize(); dist.barrier()

            base, m_obj, opt = _build_obj()
            # Warmup on the active DDP/compiled instance, then cleanly restore initial weights & optimizer
            if mode in ("source_ddp", "tuned_ddp_compile", "infrarsi_bcomp_max", "optico_max"):
                init_sd = {k: v.detach().clone() for k, v in base.state_dict().items()}
                for wi in range(2):
                    xw, yw = _make_unseen_batch(95 + wi, rank, device)
                    _ = mod.train_step(m_obj, opt, xw, yw)
                base.load_state_dict(init_sd)
                opt = torch.optim.AdamW(m_obj.parameters(), lr=1e-4, weight_decay=0.01, fused=(mode != "source_ddp"))
                torch.cuda.synchronize(); dist.barrier()

            losses, step_ms = [], []
            for s in range(steps):
                x, y = _make_unseen_batch(s, rank, device)
                torch.cuda.synchronize(); dist.barrier()
                t0 = time.perf_counter_ns()
                loss = mod.train_step(m_obj, opt, x, y)
                torch.cuda.synchronize()
                t = torch.tensor([(time.perf_counter_ns() - t0) / 1e6], device=device, dtype=torch.float64)
                dist.all_reduce(t, op=dist.ReduceOp.MAX)
                step_ms.append(round(float(t.item()), 4))
                losses.append(round(float(loss.detach().float().item()), 6))
            final_p = _flat_params(base).cpu()

        if rank == 0:
            res: dict[str, Any] = {
                "status": "ok",
                "losses": losses,
                "step_ms": step_ms,
                "median_step_ms": round(statistics.median(step_ms), 4),
            }
            if mode == "source_ddp":
                torch.save({"params": final_p, "losses": losses, "median_step_ms": res["median_step_ms"]}, params_path)
            elif ref_params_path and ref_params_path.is_file():
                ref_blob = torch.load(ref_params_path, map_location="cpu", weights_only=False)
                ref_p = ref_blob["params"]
                diff = (final_p - ref_p).abs()
                res["param_max_abs_diff"] = round(float(diff.max().item()), 6)
                res["param_rel_l2_diff"] = round(float(diff.norm().item() / max(float(ref_p.norm().item()), 1e-12)), 6)
                loss_diffs = [round(abs(a - b), 6) for a, b in zip(losses, ref_blob["losses"])]
                res["loss_abs_diffs"] = loss_diffs
                res["max_loss_diff"] = max(loss_diffs)
                res["valid_0p01"] = bool(res["max_loss_diff"] <= 0.01 and res["param_rel_l2_diff"] <= 0.01)
                res["speedup_vs_source_x"] = round(ref_blob["median_step_ms"] / max(res["median_step_ms"], 1e-6), 3)
            out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    except Exception as exc:
        if rank == 0:
            out_json.write_text(json.dumps({"status": "error", "error": f"{type(exc).__name__}: {exc}"}, indent=2), encoding="utf-8")
    finally:
        dist.destroy_process_group()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kc-run", type=Path, default=Path("/home/ubuntu/kc-runs/m1_ddp_gpt2_v82_kc"))
    ap.add_argument("--standalone-file", type=Path, default=None)
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--output", type=Path, required=True)
    # Internal worker flags
    ap.add_argument("--worker-mode", default=None)
    ap.add_argument("--worker-out", default=None)
    ap.add_argument("--params-out", default=None)
    ap.add_argument("--ref-params", default=None)
    args = ap.parse_args()

    if args.worker_mode is not None:
        return _worker_main(args)

    tmp_dir = Path("/tmp/m1_unified_audit_work")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    ref_params = tmp_dir / "ref_params.pt"

    modes: list[tuple[str, dict[str, str]]] = [
        ("source_ddp", {}),
        ("tuned_ddp_compile", {}),
        ("infrarsi_bcomp_max", {"NCCL_BUFFSIZE": "8388608"}),
        ("optico_max", {"NCCL_BUFFSIZE": "2097152"}),
    ]
    if args.standalone_file and args.standalone_file.is_file():
        modes.append(("standalone_opencode_max", {}))
    modes.append(("kernelcompass_v8", {}))

    report: dict[str, Any] = {
        "schema_version": "icml2027-m1-table4a-unified-audit.v1",
        "steps": args.steps,
        "protocol": "2 warmup + 5 consecutive unseen-batch steps (seed=77000+131*s+rank), worst-rank MAX timing, fresh isolated torchrun process per method",
        "methods": {},
    }
    torchrun_bin = str(Path(sys.executable).parent / "torchrun")
    for idx, (m, extra_env) in enumerate(modes):
        w_out = tmp_dir / f"{m}.json"
        env = dict(os.environ)
        env.update(extra_env)
        cmd = [
            torchrun_bin, "--nproc_per_node=2", f"--master_port={29670 + idx}",
            str(Path(__file__).resolve()),
            "--kc-run", str(args.kc_run),
            "--steps", str(args.steps),
            "--output", str(args.output),
            "--worker-mode", m,
            "--worker-out", str(w_out),
            "--params-out", str(ref_params),
            "--ref-params", str(ref_params),
        ]
        if args.standalone_file and args.standalone_file.is_file():
            cmd += ["--standalone-file", str(args.standalone_file)]
        print(f"[M1-Unified-Audit] Running {m} ...", flush=True)
        proc = subprocess.Popen(cmd, env=env, start_new_session=True)
        timed_out = False
        try:
            proc.wait(timeout=120)
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                time.sleep(2)
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                pass
        if timed_out:
            report["methods"][m] = {"status": "timeout_deadlock", "valid_0p01": False, "error": "Exceeded 120s audit timeout (likely GPU spin/collective deadlock)"}
        else:
            report["methods"][m] = json.loads(w_out.read_text()) if w_out.is_file() else {"status": "missing", "valid_0p01": False}

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
