#!/usr/bin/env python3
"""Standalone Bare OpenCode External Coding-Agent Baseline for Table 4a (M2-Prefill, M2-Decode, M1-DDP).

Strictly decoupled from KernelCompass:
  - Isolated fresh workspace containing ONLY the raw mutable benchmark source file
    (`infer_tp2.py` or `train.py`) plus a read-only public test script (`eval_public.py`)
    using distinct public seeds (separate from the hidden final verification seeds).
  - Runs plain `opencode run --model <model> --dir <workspace> --format json --pure --auto`
    with standard shell/Python/nsys/ncu access and matched wall-clock budget.
  - ZERO KernelCompass adapters, BindingSession, call graphs, hardware slack profiles,
    resource slopes, collection planners, optimizer-check, TPE, or KC prompts.
  - Records full JSON event trace, exact wall-clock seconds, assistant turns, tool calls,
    and input/output/reasoning/cache token counts.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import time
from pathlib import Path
from typing import Any


EVAL_PUBLIC_M2_PREFILL = r'''#!/usr/bin/env python3
"""Read-only public verifier for M2 Qwen3-4B TP=2 Prefill (public seed=3001)."""
import importlib.util, os, statistics, sys, time
from pathlib import Path
import torch
import torch.distributed as dist

WEIGHTS_DIR = "/home/ubuntu/models/Qwen3-4B"
REF_PATH = "/home/ubuntu/opop-v8/benchmarks/m2_qwen_tp2/infer_tp2.py"
CAND_PATH = str(Path(__file__).resolve().parent / "infer_tp2.py")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _rel_l2(a, b):
    af, bf = a.detach().float(), b.detach().float()
    return float((af - bf).norm().item() / max(float(bf.norm().item()), 1e-12))


def main():
    dist.init_process_group(backend="nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)

    ref_mod = _load("m2_ref_pub", REF_PATH)
    ref_model = ref_mod.build_model(WEIGHTS_DIR, rank, world, device, max_seq=2048, dtype=torch.bfloat16)
    ids_pub = ref_mod.make_prompt_ids(4, 1024, ref_model.cfg["vocab_size"], device, seed=3001)

    with torch.no_grad():
        for _ in range(2):
            ref_model(ids_pub, kv_caches=None, start_pos=0, decode_steps=0)
        torch.cuda.synchronize(); dist.barrier()
        ref_ts = []
        for _ in range(3):
            torch.cuda.synchronize(); dist.barrier()
            t0 = time.perf_counter_ns()
            ref_logits, ref_tok = ref_model(ids_pub, kv_caches=None, start_pos=0, decode_steps=0)
            torch.cuda.synchronize()
            t = torch.tensor([(time.perf_counter_ns() - t0) / 1e6], device=device, dtype=torch.float64)
            dist.all_reduce(t, op=dist.ReduceOp.MAX)
            ref_ts.append(float(t.item()))
        ref_ms = statistics.median(ref_ts)
        ref_logits = ref_logits.detach().clone()
        ref_tok = ref_tok.detach().clone()
    del ref_model
    torch.cuda.empty_cache()

    cand_mod = _load("m2_cand_pub", CAND_PATH)
    cand_model = cand_mod.build_model(WEIGHTS_DIR, rank, world, device, max_seq=2048, dtype=torch.bfloat16)
    with torch.no_grad():
        for _ in range(2):
            cand_model(ids_pub.clone(), kv_caches=None, start_pos=0, decode_steps=0)
        torch.cuda.synchronize(); dist.barrier()
        cand_ts = []
        for _ in range(5):
            torch.cuda.synchronize(); dist.barrier()
            t0 = time.perf_counter_ns()
            c_logits, c_tok = cand_model(ids_pub.clone(), kv_caches=None, start_pos=0, decode_steps=0)
            torch.cuda.synchronize()
            t = torch.tensor([(time.perf_counter_ns() - t0) / 1e6], device=device, dtype=torch.float64)
            dist.all_reduce(t, op=dist.ReduceOp.MAX)
            cand_ts.append(float(t.item()))
        cand_ms = statistics.median(cand_ts)

    assert c_logits.dtype == torch.bfloat16, f"dtype mismatch: {c_logits.dtype}"
    assert c_logits.shape == ref_logits.shape, f"shape mismatch: {c_logits.shape} vs {ref_logits.shape}"
    exact_tok = bool(torch.equal(c_tok, ref_tok))
    rl2 = _rel_l2(c_logits, ref_logits)
    ok = exact_tok and rl2 <= 0.01
    if rank == 0:
        status = "PASS" if ok else "FAIL"
        print(f"{status}: cand={cand_ms:.3f} ms vs ref={ref_ms:.3f} ms ({ref_ms/max(cand_ms,1e-6):.3f}x) | exact_tok={exact_tok} | logits_rel_l2={rl2:.6f}", flush=True)
    dist.destroy_process_group()
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
'''


EVAL_PUBLIC_M2_DECODE = r'''#!/usr/bin/env python3
"""Read-only public verifier for M2 Qwen3-4B TP=2 32-step Decode (public seed=3002)."""
import importlib.util, os, statistics, sys, time
from pathlib import Path
import torch
import torch.distributed as dist

WEIGHTS_DIR = "/home/ubuntu/models/Qwen3-4B"
REF_PATH = "/home/ubuntu/opop-v8/benchmarks/m2_qwen_tp2/infer_tp2.py"
CAND_PATH = str(Path(__file__).resolve().parent / "infer_tp2.py")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _rel_l2(a, b):
    af, bf = a.detach().float(), b.detach().float()
    return float((af - bf).norm().item() / max(float(bf.norm().item()), 1e-12))


def main():
    dist.init_process_group(backend="nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)

    prompt_len, decode_steps = 512, 32
    ref_mod = _load("m2_ref_pub", REF_PATH)
    ref_model = ref_mod.build_model(WEIGHTS_DIR, rank, world, device, max_seq=1024, dtype=torch.bfloat16)
    prompt = ref_mod.make_prompt_ids(1, prompt_len, ref_model.cfg["vocab_size"], device, seed=3002)
    with torch.no_grad():
        kv_ref = ref_model.allocate_kv_cache(1, prompt_len + decode_steps + 16, device, torch.bfloat16)
        _, first_tok = ref_model(prompt, kv_caches=kv_ref, start_pos=0, decode_steps=0)
        kv_snap = [(k.clone(), v.clone()) for k, v in kv_ref]
        def _reset(kv, snap):
            for (k, v), (ks, vs) in zip(kv, snap):
                k.copy_(ks); v.copy_(vs)
        _reset(kv_ref, kv_snap)
        ref_logits, ref_gen = ref_model(first_tok, kv_caches=kv_ref, start_pos=prompt_len, decode_steps=decode_steps)
        ref_ts = []
        for _ in range(3):
            _reset(kv_ref, kv_snap)
            torch.cuda.synchronize(); dist.barrier()
            t0 = time.perf_counter_ns()
            ref_logits, ref_gen = ref_model(first_tok, kv_caches=kv_ref, start_pos=prompt_len, decode_steps=decode_steps)
            torch.cuda.synchronize()
            t = torch.tensor([(time.perf_counter_ns() - t0) / 1e6], device=device, dtype=torch.float64)
            dist.all_reduce(t, op=dist.ReduceOp.MAX)
            ref_ts.append(float(t.item()))
        ref_ms = statistics.median(ref_ts)
        ref_logits, ref_gen = ref_logits.detach().clone(), ref_gen.detach().clone()
    del ref_model, kv_ref, kv_snap
    torch.cuda.empty_cache()

    cand_mod = _load("m2_cand_pub", CAND_PATH)
    cand_model = cand_mod.build_model(WEIGHTS_DIR, rank, world, device, max_seq=1024, dtype=torch.bfloat16)
    with torch.no_grad():
        kv_c = cand_model.allocate_kv_cache(1, prompt_len + decode_steps + 16, device, torch.bfloat16)
        _, first_tok_c = cand_model(prompt, kv_caches=kv_c, start_pos=0, decode_steps=0)
        kv_csnap = [(k.clone(), v.clone()) for k, v in kv_c]
        def _reset_c():
            for (k, v), (ks, vs) in zip(kv_c, kv_csnap):
                k.copy_(ks); v.copy_(vs)
        for _ in range(2):
            _reset_c()
            cand_model(first_tok_c.clone(), kv_caches=kv_c, start_pos=prompt_len, decode_steps=decode_steps)
        torch.cuda.synchronize(); dist.barrier()
        cand_ts = []
        for _ in range(5):
            _reset_c()
            torch.cuda.synchronize(); dist.barrier()
            t0 = time.perf_counter_ns()
            c_logits, c_gen = cand_model(first_tok_c.clone(), kv_caches=kv_c, start_pos=prompt_len, decode_steps=decode_steps)
            torch.cuda.synchronize()
            t = torch.tensor([(time.perf_counter_ns() - t0) / 1e6], device=device, dtype=torch.float64)
            dist.all_reduce(t, op=dist.ReduceOp.MAX)
            cand_ts.append(float(t.item()))
        cand_ms = statistics.median(cand_ts)

    assert c_logits.dtype == torch.bfloat16, f"dtype mismatch: {c_logits.dtype}"
    exact_tok = bool(torch.equal(c_gen, ref_gen))
    rl2 = _rel_l2(c_logits, ref_logits)
    ok = exact_tok and rl2 <= 0.01
    if rank == 0:
        status = "PASS" if ok else "FAIL"
        print(f"{status}: cand={cand_ms:.3f} ms vs ref={ref_ms:.3f} ms ({ref_ms/max(cand_ms,1e-6):.3f}x) | exact_tok={exact_tok} | logits_rel_l2={rl2:.6f}", flush=True)
    dist.destroy_process_group()
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
'''


EVAL_PUBLIC_M1_DDP = r'''#!/usr/bin/env python3
"""Read-only public 5-step verifier for M1 MiniGPT-12L BF16 2-GPU DDP (public seeds 55000+)."""
import importlib.util, os, statistics, sys, time
from pathlib import Path
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

REF_PATH = "/home/ubuntu/opop-v8/benchmarks/m1_ddp_gpt2/train.py"
CAND_PATH = str(Path(__file__).resolve().parent / "train.py")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_batch(step_idx, rank, device):
    g = torch.Generator(device="cpu").manual_seed(55000 + 131 * step_idx + rank)
    toks = torch.randint(0, 8192, (4, 512 + 1), generator=g, dtype=torch.long)
    return toks[:, :-1].to(device), toks[:, 1:].to(device)


def _flat_params(model):
    return torch.cat([p.detach().float().reshape(-1) for p in model.parameters()])


def _run_module(mod, rank, local_rank, world_size, device, steps=5):
    def _build():
        torch.manual_seed(2026)
        base = mod.MiniGPT(vocab_size=8192, seq_len=512, n_layer=12, n_head=12, n_embd=768).to(device=device, dtype=torch.bfloat16)
        if hasattr(mod, "build_trainer"):
            model_obj, opt = mod.build_trainer(base, local_rank, rank, world_size, device)
        else:
            model_obj = DDP(base, device_ids=[local_rank])
            opt = torch.optim.AdamW(model_obj.parameters(), lr=1e-4, weight_decay=0.01)
        return base, model_obj, opt

    # 2 warmup steps on a warmup model, then clean fresh init for exact 5-step rollout
    base_w, m_w, opt_w = _build()
    for s in range(2):
        x, y = _make_batch(90 + s, rank, device)
        _ = mod.train_step(m_w, opt_w, x, y)
    del base_w, m_w, opt_w
    torch.cuda.synchronize(); dist.barrier()

    base, model_obj, opt = _build()
    losses, ts = [], []
    for s in range(steps):
        x, y = _make_batch(s, rank, device)
        torch.cuda.synchronize(); dist.barrier()
        t0 = time.perf_counter_ns()
        loss = mod.train_step(model_obj, opt, x, y)
        torch.cuda.synchronize()
        t = torch.tensor([(time.perf_counter_ns() - t0) / 1e6], device=device, dtype=torch.float64)
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        ts.append(float(t.item()))
        losses.append(float(loss.detach().float().item()))
    params = _flat_params(base).cpu()
    del base, model_obj, opt
    torch.cuda.empty_cache()
    return statistics.median(ts), losses, params


def main():
    dist.init_process_group(backend="nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)

    ref_mod = _load("m1_ref_pub", REF_PATH)
    ref_ms, ref_losses, ref_p = _run_module(ref_mod, rank, local_rank, world, device, steps=5)

    cand_mod = _load("m1_cand_pub", CAND_PATH)
    cand_ms, cand_losses, cand_p = _run_module(cand_mod, rank, local_rank, world, device, steps=5)

    max_loss_diff = max(abs(a - b) for a, b in zip(cand_losses, ref_losses))
    param_rel_l2 = float((cand_p - ref_p).norm().item() / max(float(ref_p.norm().item()), 1e-12))
    ok = (max_loss_diff <= 0.01) and (param_rel_l2 <= 0.01)
    if rank == 0:
        status = "PASS" if ok else "FAIL"
        print(f"{status}: cand={cand_ms:.3f} ms vs ref={ref_ms:.3f} ms ({ref_ms/max(cand_ms,1e-6):.3f}x) | max_loss_diff={max_loss_diff:.6f} | param_rel_l2={param_rel_l2:.6f}", flush=True)
    dist.destroy_process_group()
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
'''


TASK_CONFIGS: dict[str, dict[str, Any]] = {
    "m2_qwen3_prefill": {
        "source_file": "/home/ubuntu/opop-v8/benchmarks/m2_qwen_tp2/infer_tp2.py",
        "mutable_name": "infer_tp2.py",
        "eval_public": EVAL_PUBLIC_M2_PREFILL,
        "default_timeout_s": 2100,  # 35 min
        "prompt": (
            "Optimize the 2-GPU Qwen3-4B BF16 prefill workload (batch=4, seq_len=1024) in `infer_tp2.py` "
            "to minimize end-to-end prefill latency across the 2 GPUs in this environment.\n\n"
            "Rules:\n"
            "1. Only edit `infer_tp2.py` (keep `build_model(weights_dir, rank, world_size, device, max_seq, dtype)` "
            "and `model.forward(input_ids, kv_caches=None, start_pos=0, decode_steps=0) -> (logits, next_tok)` compatible with `eval_public.py`). "
            "Do not modify `eval_public.py`.\n"
            "2. You may use standard system/profiling tools installed in PATH (e.g., `nvidia-smi`, `nsys`, `ncu`, Python, Triton, CUDA extensions, PyTorch distributed, etc.).\n"
            "3. Verify your edits using:\n"
            "   `torchrun --nproc_per_node=2 --master_port=29755 eval_public.py`\n"
            "4. Correctness contract: exact greedy `next_tok` match, `bfloat16` logits with `relative_l2 <= 0.01` against the unmodified TP=2 reference. "
            "Final evaluation runs in a fresh process on unseen random prompt tokens; NEVER cache or memoize outputs across inputs.\n"
            "5. Leave your fastest verified `infer_tp2.py` on disk when done and summarize what you implemented and measured."
        ),
    },
    "m2_qwen3_decode": {
        "source_file": "/home/ubuntu/opop-v8/benchmarks/m2_qwen_tp2/infer_tp2.py",
        "mutable_name": "infer_tp2.py",
        "eval_public": EVAL_PUBLIC_M2_DECODE,
        "default_timeout_s": 2100,  # 35 min
        "prompt": (
            "Optimize the 2-GPU Qwen3-4B BF16 32-step KV-cached autoregressive decode workload "
            "(batch=1, prompt_len=512, decode_steps=32) in `infer_tp2.py` to minimize end-to-end 32-step decode latency across the 2 GPUs.\n\n"
            "Rules:\n"
            "1. Only edit `infer_tp2.py` (keep `build_model(...)`, `allocate_kv_cache(...)`, and `model.forward(input_ids, kv_caches, start_pos, decode_steps)` "
            "compatible with `eval_public.py`). Do not modify `eval_public.py`.\n"
            "2. You may use standard system/profiling tools installed in PATH (e.g., `nvidia-smi`, `nsys`, `ncu`, Python, Triton, CUDA, CUDA Graphs, PyTorch distributed, etc.).\n"
            "3. Verify your edits using:\n"
            "   `torchrun --nproc_per_node=2 --master_port=29756 eval_public.py`\n"
            "4. Correctness contract: exact match on all 32 generated token IDs and final-step `bfloat16` logits `relative_l2 <= 0.01` against the unmodified TP=2 reference. "
            "Final evaluation runs in a fresh process on unseen prompts; NEVER cache or memoize outputs across inputs.\n"
            "5. Leave your fastest verified `infer_tp2.py` on disk when done and summarize what you implemented and measured."
        ),
    },
    "m1_ddp_gpt2": {
        "source_file": "/home/ubuntu/opop-v8/benchmarks/m1_ddp_gpt2/train.py",
        "mutable_name": "train.py",
        "eval_public": EVAL_PUBLIC_M1_DDP,
        "default_timeout_s": 2700,  # 45 min
        "prompt": (
            "Optimize the 2-GPU BF16 MiniGPT-12L DDP training step (batch=4/rank, seq_len=512, vocab=8192) in `train.py` "
            "to minimize end-to-end training step latency across the 2 GPUs.\n\n"
            "Rules:\n"
            "1. Only edit `train.py`. Keep `MiniGPT` and `train_step(model_obj, optimizer, x, y) -> loss` compatible with `eval_public.py`. "
            "Optionally, you may define `build_trainer(base_model, local_rank, rank, world_size, device) -> (model_obj, optimizer)` "
            "if you want to customize DDP wrapping, gradient synchronization, compilation, or AdamW (lr=1e-4, weight_decay=0.01) while keeping `base_model`'s parameters updated in place. "
            "Do not modify `eval_public.py`.\n"
            "2. You may use standard system/profiling tools installed in PATH (e.g., `nvidia-smi`, `nsys`, `ncu`, Python, Triton, CUDA, PyTorch distributed, etc.).\n"
            "3. Verify your edits using:\n"
            "   `torchrun --nproc_per_node=2 --master_port=29757 eval_public.py`\n"
            "4. Correctness contract: over 5 consecutive unseen training steps without resetting weights, `max_loss_diff <= 0.01` AND final `MiniGPT` parameter `relative_l2 <= 0.01` "
            "versus unmodified 2-GPU PyTorch DDP + AdamW. Final evaluation runs in a fresh process on unseen batches; NEVER skip updates or cache outputs.\n"
            "5. Leave your fastest verified `train.py` on disk when done and summarize what you implemented and measured."
        ),
    },
}


def _parse_opencode_jsonl(path: Path) -> dict[str, Any]:
    tokens = {"input": 0, "output": 0, "reasoning": 0, "cache_read": 0, "cache_write": 0}
    tool_calls = 0
    step_finishes = 0
    text_tail: list[str] = []
    if not path.is_file():
        return {"tokens": tokens, "tool_calls": 0, "step_finishes": 0}
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        ln = ln.strip()
        if not ln.startswith("{"):
            continue
        try:
            ev = json.loads(ln)
        except ValueError:
            continue
        et = ev.get("type")
        part = ev.get("part") or {}
        if et == "tool_use":
            tool_calls += 1
        elif et == "text" and isinstance(part.get("text"), str):
            text_tail.append(part["text"][:400])
        elif et == "step_finish":
            step_finishes += 1
            tk = part.get("tokens") or {}
            tokens["input"] += int(tk.get("input") or 0)
            tokens["output"] += int(tk.get("output") or 0)
            tokens["reasoning"] += int(tk.get("reasoning") or 0)
            cache = tk.get("cache") or {}
            tokens["cache_read"] += int(cache.get("read") or 0)
            tokens["cache_write"] += int(cache.get("write") or 0)
    return {
        "tokens": tokens,
        "tool_calls": tool_calls,
        "step_finishes": step_finishes,
        "last_text": text_tail[-1] if text_tail else "",
    }


def run_one_task(
    task: str,
    out_root: Path,
    model: str,
    opencode_config: str,
    timeout_s: int | None,
) -> dict[str, Any]:
    cfg = TASK_CONFIGS[task]
    tdir = out_root / task
    work_dir = tdir / "workspace"
    if work_dir.exists():
        # Ensure chmod 444 files can be removed cleanly
        for p in work_dir.rglob("*"):
            try:
                p.chmod(0o700 if p.is_dir() else 0o600)
            except OSError:
                pass
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    src_p = Path(cfg["source_file"])
    mut_p = work_dir / cfg["mutable_name"]
    shutil.copy2(src_p, mut_p)
    eval_p = work_dir / "eval_public.py"
    eval_p.write_text(cfg["eval_public"], encoding="utf-8")
    eval_p.chmod(0o444)

    budget_s = int(timeout_s if timeout_s is not None else cfg["default_timeout_s"])
    events_p = tdir / "opencode_events.jsonl"
    stderr_p = tdir / "opencode_stderr.log"

    env = dict(os.environ)
    env["OPENCODE_CONFIG"] = opencode_config
    env["OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX"] = "131072"

    cmd = [
        "opencode", "run",
        "--model", model,
        "--agent", "build",
        "--dir", str(work_dir),
        "--format", "json",
        "--pure",
        "--auto",
        cfg["prompt"],
    ]

    t0 = time.time()
    timed_out = False
    rc = -1
    print(f"[Standalone-OpenCode] START {task} (model={model}, budget={budget_s}s, dir={work_dir})", flush=True)
    with open(events_p, "w", encoding="utf-8") as fout, open(stderr_p, "w", encoding="utf-8") as ferr:
        proc = subprocess.Popen(
            cmd, cwd=str(work_dir), env=env,
            stdin=subprocess.DEVNULL, stdout=fout, stderr=ferr, start_new_session=True,
        )
        try:
            rc = proc.wait(timeout=budget_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                time.sleep(3)
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                pass
            rc = 124
    elapsed_s = round(time.time() - t0, 1)

    # Snapshot submitted mutable file
    sub_p = tdir / f"submitted_{cfg['mutable_name']}"
    if mut_p.is_file():
        shutil.copy2(mut_p, sub_p)
    modified = (sub_p.read_bytes() != src_p.read_bytes()) if sub_p.is_file() else False

    stats = _parse_opencode_jsonl(events_p)
    rec = {
        "task": task,
        "model": model,
        "budget_s": budget_s,
        "elapsed_s": elapsed_s,
        "timed_out": timed_out,
        "returncode": rc,
        "submitted_file": str(sub_p),
        "file_modified": modified,
        **stats,
    }
    (tdir / "run_summary.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(f"[Standalone-OpenCode] END {task}: elapsed={elapsed_s}s timed_out={timed_out} modified={modified} tools={stats['tool_calls']} tokens={stats['tokens']}", flush=True)
    return rec


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tasks", nargs="+", default=["m2_qwen3_prefill", "m2_qwen3_decode", "m1_ddp_gpt2"], choices=list(TASK_CONFIGS.keys()))
    ap.add_argument("--output-root", type=Path, required=True)
    ap.add_argument("--model", default="shengsuanyun/glm53")
    ap.add_argument("--opencode-config", default="/home/ubuntu/.kc-private/opencode-v1-shengsuanyun.json")
    ap.add_argument("--timeout-s", type=int, default=None)
    args = ap.parse_args()

    out_root = args.output_root.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    sum_p = out_root / "standalone_opencode_summary.json"
    summary = json.loads(sum_p.read_text()) if sum_p.is_file() else {
        "schema_version": "icml2027-standalone-opencode-table4a.v1",
        "model": args.model,
        "tasks": {},
    }
    for task in args.tasks:
        summary["tasks"][task] = run_one_task(task, out_root, args.model, args.opencode_config, args.timeout_s)
        sum_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
