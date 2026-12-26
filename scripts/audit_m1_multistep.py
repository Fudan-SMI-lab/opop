#!/usr/bin/env python3
"""5-step unseen-batch rollout verification for Table 4a M1 DDP GPT-2 candidates (KC vs Vanilla vs Source).

Loads each run's published revision via RevisionStore + BindingSession, then runs 5 consecutive
steps on brand-new unseen random token batches (different seeds from the single frozen batch)
without resetting parameters between steps, comparing loss trajectory and final parameter max-abs
and relative-L2 drift against the exact Source DDP reference across both ranks.

Run under:
  torchrun --nproc_per_node=2 scripts/audit_m1_multistep.py \
      --kc-run /home/ubuntu/kc-runs/m1_ddp_gpt2_v8 \
      --vanilla-run /home/ubuntu/kc-runs/table4_vanilla/m1_ddp_gpt2_vanilla \
      --output /home/ubuntu/opop-v8/results/m1_multistep_rollout_audit.json
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import time
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from kernel_optimizer.models.project import ExecutionPlan, ProjectContract
from kernel_optimizer.project.aggregation import rank_requirements
from kernel_optimizer.project.binding import BindingSession
from kernel_optimizer.project.evaluation import load_adapter, load_bundle_specs
from kernel_optimizer.project.resource_lifecycle import ResourceCleanupStack
from kernel_optimizer.project.transactions import RevisionStore
from kernel_optimizer.store.run_store import RunStore


def _make_unseen_batch(step_idx: int, rank: int, device: torch.device, batch_size: int = 4, seq_len: int = 512, vocab_size: int = 8192):
    g = torch.Generator(device="cpu").manual_seed(77000 + 131 * step_idx + rank)
    toks = torch.randint(0, vocab_size, (batch_size, seq_len + 1), generator=g, dtype=torch.long)
    return toks[:, :-1].to(device), toks[:, 1:].to(device)


def _inject_batch(state: dict, x: torch.Tensor, y: torch.Tensor) -> bool:
    for kx, ky in (("x", "y"), ("inputs", "targets"), ("input_ids", "labels")):
        if kx in state and ky in state:
            state[kx] = x
            state[ky] = y
            return True
    # Fallback: search by shape (4, 512) long tensors
    long_keys = [k for k, v in state.items() if isinstance(v, torch.Tensor) and v.dtype == torch.long and tuple(v.shape) == tuple(x.shape)]
    if len(long_keys) >= 2:
        state[long_keys[0]] = x
        state[long_keys[1]] = y
        return True
    return False


def _find_adapter(run_root: Path) -> Path:
    for p in (run_root / "project" / "opop_adapter.py", run_root / "evaluator" / "opop_adapter.py", run_root / "opop_adapter.py"):
        if p.is_file():
            return p
    return next(run_root.rglob("opop_adapter.py"))


def _flatten_params(adapter, state) -> torch.Tensor:
    models = adapter.models(state)
    parts = []
    for k in sorted(models.keys()):
        for p in models[k].parameters():
            parts.append(p.detach().float().reshape(-1))
    return torch.cat(parts)


def run_rollout(run_root: Path | None, base_run: Path, context: dict, steps: int = 5) -> dict[str, Any]:
    request = json.loads((base_run / "request.json").read_text(encoding="utf-8"))
    adapter_path = _find_adapter(base_run)
    adapter = load_adapter(adapter_path)

    bundles: list[dict] = []
    if run_root is not None:
        store = RunStore.open(run_root)
        revs = RevisionStore(store)
        rev = revs.current()
        tmp_base = Path(f"/tmp/m1_rollout_{run_root.name}")
        if context["rank"] == 0:
            if tmp_base.exists():
                shutil.rmtree(tmp_base)
            revs.materialize(rev, tmp_base)
        dist.barrier()
        contract = revs.load(rev.contract_ref, ProjectContract)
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
                    b,
                    revs.load(revs.revision(b.parent_revision).plan_ref, ExecutionPlan),
                    contract.world_size,
                ),
            })

    with ResourceCleanupStack() as resources:
        state = adapter.prepare(context, request)
        for b in bundles:
            specs = load_bundle_specs(b)
            expected = b.get("expected_calls_by_rank", {}).get(str(context["rank"]), b["expected_calls"])
            binding = BindingSession(
                adapter, state, specs,
                rank=context["rank"], world_size=context["world_size"],
                bundle_id=b["id"],
                backend=request.get("binding_backend", "legacy"),
            )
            resources.callback(binding.close)
            binding.tracking = False
            binding.install(Path(b["file"]), b.get("parameters", {}), expected_calls=expected)

        # Warmup 2 steps on pristine reset state, then reset once cleanly before 5-step rollout
        for _ in range(2):
            adapter.reset(state)
            adapter.run(state)
        torch.cuda.synchronize()
        dist.barrier()

        adapter.reset(state)
        device = torch.device(context["device"])
        losses = []
        step_ms = []
        for s in range(steps):
            x, y = _make_unseen_batch(s, context["rank"], device)
            if not _inject_batch(state, x, y):
                raise RuntimeError(f"Could not inject batch into state keys={list(state.keys())}")
            torch.cuda.synchronize()
            dist.barrier()
            t0 = time.perf_counter_ns()
            res_out = adapter.run(state)
            torch.cuda.synchronize()
            t = torch.tensor([(time.perf_counter_ns() - t0) / 1e6], device=device, dtype=torch.float64)
            dist.all_reduce(t, op=dist.ReduceOp.MAX)
            step_ms.append(round(float(t.item()), 4))
            obs = adapter.observe(state, res_out)
            loss_v = obs.get("loss") if isinstance(obs, dict) else obs
            if isinstance(loss_v, torch.Tensor):
                loss_v = float(loss_v.detach().float().item())
            losses.append(round(float(loss_v), 6) if loss_v is not None else None)

        final_params = _flatten_params(adapter, state).cpu()
        return {
            "losses": losses,
            "step_ms": step_ms,
            "median_step_ms": round(statistics.median(step_ms), 4),
            "final_params": final_params,
        }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kc-run", type=Path, required=True)
    ap.add_argument("--vanilla-run", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    torch.cuda.set_device(local_rank)
    context = {"rank": rank, "world_size": world, "local_rank": local_rank, "device": f"cuda:{local_rank}", "output": str(args.output.parent)}

    ref = run_rollout(None, args.kc_run, context, steps=args.steps)
    ref_p = ref.pop("final_params")
    report: dict[str, Any] = {"schema_version": "icml2027-m1-multistep-audit.v1", "steps": args.steps, "source_ddp": ref}

    for label, rdir in (("kernelcompass", args.kc_run), ("vanilla_agent", args.vanilla_run)):
        try:
            out = run_rollout(rdir, args.kc_run, context, steps=args.steps)
            p = out.pop("final_params")
            diff = (p - ref_p).abs()
            max_abs = float(diff.max().item())
            rel_l2 = float(diff.norm().item() / max(float(ref_p.norm().item()), 1e-12))
            loss_diffs = [round(abs(a - b), 6) for a, b in zip(out["losses"], ref["losses"]) if a is not None and b is not None]
            out["param_max_abs_diff"] = round(max_abs, 6)
            out["param_rel_l2_diff"] = round(rel_l2, 6)
            out["loss_abs_diffs"] = loss_diffs
            out["max_loss_diff"] = max(loss_diffs) if loss_diffs else None
            out["speedup_vs_source_x"] = round(ref["median_step_ms"] / max(out["median_step_ms"], 1e-6), 3)
            report[label] = out
        except Exception as exc:
            report[label] = {"error": f"{type(exc).__name__}: {exc}"}
        dist.barrier()

    if rank == 0:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2), flush=True)
    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
