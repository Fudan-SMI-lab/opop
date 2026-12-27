#!/usr/bin/env python3
"""Run multi-baseline Table 3 ParallelKernelBench Zone A campaign on any 2-GPU node (E1 PCIe or E2 NVLink).

Supports identical frozen tasks across:
  - `kc`:           KernelCompass v8.2 (`configs/v8_project.yaml`, N rounds)
  - `true_vanilla`: No-Profiler GLM-5.3 Coding Agent (`configs/v8_true_vanilla_noprofiler.yaml`, N rounds)
  - `openevolve`:   OpenEvolve MAP-Elites SOTA (anti-memoized 5-distinct-unseen-input evaluator, killpg-safe)
  - `shinka`:       ShinkaEvolve (Sakana AI) SOTA (anti-memoized 5-distinct-unseen-input evaluator, killpg-safe)
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from benchmarks.pkb.common import PKB_TASKS, load_reference_solution

try:
    from kernel_optimizer.project.agent_metrics import summarize_run
except Exception:
    summarize_run = None  # type: ignore[assignment]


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
    # Replace sync and async completion bodies cleanly (works on both pristine & previously patched files)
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


def _patch_openevolve_streaming() -> None:
    """Idempotently patch openevolve OpenAILLM._call_api to use SSE streaming for long max-tier calls."""
    import importlib.util as _iu
    sp = _iu.find_spec("openevolve.llm.openai")
    if sp is None or not sp.origin:
        return
    p = Path(sp.origin)
    txt = p.read_text(encoding="utf-8")
    if "OE_SSE_STREAM_V1" in txt:
        return
    old = "        response = await self.client.chat.completions.create(**params, stream=False)"
    if old not in txt:
        return
    rep = """        # OE_SSE_STREAM_V1: SSE streaming prevents proxy/read timeouts on long max-tier reasoning calls
        import httpx as _httpx
        from types import SimpleNamespace as _NS
        _stream_params = {k: v for k, v in params.items() if k not in ("stream", "stream_options", "timeout")}
        _stream = await self.client.chat.completions.create(
            **_stream_params,
            stream=True,
            stream_options={"include_usage": True},
            timeout=_httpx.Timeout(timeout=None, connect=30.0, read=120.0, write=30.0, pool=30.0),
        )
        _c_parts, _usage, _finish = [], None, None
        async for _ch in _stream:
            if getattr(_ch, "usage", None) is not None:
                _usage = _ch.usage
            if _ch.choices:
                _c0 = _ch.choices[0]
                if getattr(_c0, "finish_reason", None):
                    _finish = _c0.finish_reason
                _dl = getattr(_c0, "delta", None)
                if _dl is not None and getattr(_dl, "content", None):
                    _c_parts.append(_dl.content)
        response = _NS(
            choices=[_NS(message=_NS(content="".join(_c_parts)), finish_reason=_finish)],
            usage=_usage,
        )"""
    p.write_text(txt.replace(old, rep, 1), encoding="utf-8")


_INIT_TEMPLATE = r'''"""ParallelKernelBench __TASK_NAME__ (__STEM__) candidate."""
from __future__ import annotations

import importlib.util
import sys
import torch
import torch.distributed as dist

sys.path.insert(0, "/home/ubuntu/opop-v8")
from benchmarks.pkb.common import load_reference_solution

_REF_SOLUTION, _ = load_reference_solution("__STEM__")


# EVOLVE-BLOCK-START
def build_optimized_solution(rank: int, world_size: int, device: torch.device):
    """Return callable fn(*inputs) -> output matching official ParallelKernelBench __STEM__ solution(*inputs).

    Reference source summary:
__REF_COMMENT__

    You may optimize communication and computation (e.g., tile/chunk compute-comm overlap,
    pinned /dev/shm host-DDR DMA relay for PCIe or NVLink/IPC fast paths, Triton/CUDA fused
    kernels, torch.compile, CUDA Graphs, stream overlap) so long as outputs match the exact
    reference dtype/shape within rel_l2 <= 0.01 across 5 distinct unseen random input trials.
    NEVER cache or memoize outputs by input content, hash, or pointer.
    """
    def fn(*inputs):
        with torch.no_grad():
            return _REF_SOLUTION(*inputs)

    return fn
# EVOLVE-BLOCK-END
'''

_WORKER_TEMPLATE = r'''#!/usr/bin/env python3
"""Anti-memoized 5-distinct-unseen-input 2-GPU evaluator worker for ParallelKernelBench."""
from __future__ import annotations
import argparse, importlib.util, json, os, statistics, sys, time, traceback
from pathlib import Path
import torch
import torch.distributed as dist

sys.path.insert(0, "/home/ubuntu/opop-v8")
from benchmarks.pkb.common import load_reference_solution, make_pkb_inputs

PROBLEM_ID = __PROBLEM_ID__
STEM = "__STEM__"
SHAPE = tuple(__SHAPE__)
DTYPE = "__DTYPE__"


def _tensor_rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.detach().float(), b.detach().float()
    if af.is_complex() or bf.is_complex():
        af = torch.view_as_real(af.to(torch.complex64))
        bf = torch.view_as_real(bf.to(torch.complex64))
    return float((af - bf).norm().item() / max(float(bf.norm().item()), 1e-12))


def _check_match(cand, ref) -> float:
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


def _clone_inp(x):
    if isinstance(x, torch.Tensor):
        return x.clone()
    if isinstance(x, tuple):
        return tuple(_clone_inp(e) for e in x)
    if isinstance(x, list):
        return [_clone_inp(e) for e in x]
    return x


def _bench_2g_distinct(fn, warm_inps, timed_inps, dev):
    for inp in warm_inps:
        _ = fn(*_clone_inp(inp))
    torch.cuda.synchronize(); dist.barrier()
    ts, outs = [], []
    for inp in timed_inps:
        ci = _clone_inp(inp)
        torch.cuda.synchronize(); dist.barrier()
        t0 = time.perf_counter_ns()
        out = fn(*ci)
        torch.cuda.synchronize()
        t = torch.tensor([(time.perf_counter_ns() - t0) / 1e6], device=dev, dtype=torch.float64)
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        ts.append(float(t.item()))
        outs.append(out)
    return statistics.median(ts), outs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--program_path", required=True)
    ap.add_argument("--out_json", required=True)
    a = ap.parse_args()

    dist.init_process_group(backend="nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    dev = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(dev)
    try:
        ref_sol, _ = load_reference_solution(STEM)
        warm = [make_pkb_inputs(problem_id=PROBLEM_ID, shape=SHAPE, dtype_name=DTYPE, rank=rank, world_size=world, device=dev, case_id=i) for i in (10, 11)]
        timed = [make_pkb_inputs(problem_id=PROBLEM_ID, shape=SHAPE, dtype_name=DTYPE, rank=rank, world_size=world, device=dev, case_id=i) for i in (0, 1, 2, 3, 4)]
        with torch.no_grad():
            base_ms, refs = _bench_2g_distinct(ref_sol, warm, timed, dev)

        spec = importlib.util.spec_from_file_location("cand_pkb", a.program_path)
        mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        fn = mod.build_optimized_solution(rank, world, dev)
        with torch.no_grad():
            cand_ms, outs = _bench_2g_distinct(fn, warm, timed, dev)

        errs = [_check_match(y, yr) for y, yr in zip(outs, refs)]
        wt = torch.tensor([max(errs)], device=dev, dtype=torch.float64)
        dist.all_reduce(wt, op=dist.ReduceOp.MAX)
        worst = float(wt.item())
        if worst > 0.01:
            raise AssertionError(f"worst_rel_l2={worst:.6f} > 0.01")
        if rank == 0:
            sp = base_ms / max(cand_ms, 1e-6)
            Path(a.out_json).write_text(json.dumps({
                "correct": True, "combined_score": round(sp, 6),
                "candidate_ms": round(cand_ms, 4), "baseline_ms": round(base_ms, 4),
                "worst_rel_l2": round(worst, 6),
                "feedback": f"PASS: {cand_ms:.3f}ms vs {base_ms:.3f}ms ({sp:.3f}x), worst_rel_l2={worst:.6f}. Optimize further!",
            }, indent=2))
    except Exception as exc:
        if rank == 0:
            Path(a.out_json).write_text(json.dumps({
                "correct": False, "combined_score": 0.0,
                "feedback": f"FAILED: {type(exc).__name__}: {exc}\n{traceback.format_exc()[-900:]}",
            }, indent=2))
    finally:
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''

_OE_EVAL_TEMPLATE = r'''#!/usr/bin/env python3
from __future__ import annotations
import json, os, random, signal, subprocess, tempfile
from pathlib import Path
from openevolve.evaluation_result import EvaluationResult

_WORKER = Path(__file__).with_name("eval_worker.py")


def evaluate(program_path: str) -> EvaluationResult:
    with tempfile.TemporaryDirectory() as td:
        out_json = Path(td) / "res.json"
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = "0,1"
        port = str(29810 + random.randint(0, 160))
        cmd = ["/home/ubuntu/venvs/v7/bin/torchrun", "--nproc_per_node=2", f"--master_port={port}",
               str(_WORKER), "--program_path", str(program_path), "--out_json", str(out_json)]
        try:
            proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
            try:
                stdout, stderr = proc.communicate(timeout=200)
                rc = proc.returncode
            finally:
                try: os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError: pass
            if out_json.is_file():
                d = json.loads(out_json.read_text(encoding="utf-8"))
                return EvaluationResult(
                    metrics={"combined_score": float(d.get("combined_score", 0.0)), "valid": 1.0 if d.get("correct") else 0.0},
                    artifacts={"feedback": str(d.get("feedback", "")), "detail": json.dumps(d)},
                )
            err = (stderr or stdout or f"rc={rc}")[-1200:]
            return EvaluationResult(metrics={"combined_score": 0.0, "valid": 0.0}, artifacts={"feedback": f"CRASH: {err}"})
        except Exception as exc:
            return EvaluationResult(metrics={"combined_score": 0.0, "valid": 0.0}, artifacts={"feedback": f"TIMEOUT/ERR: {type(exc).__name__}: {exc}"})
'''

_SHINKA_EVAL_TEMPLATE = r'''#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, os, random, signal, subprocess, tempfile
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--program_path", required=True)
    ap.add_argument("--results_dir", required=True)
    args = ap.parse_args()
    out_dir = Path(args.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    worker = Path(__file__).with_name("eval_worker.py")
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "0,1"
    with tempfile.TemporaryDirectory() as td:
        out_json = Path(td) / "res.json"
        port = str(29610 + random.randint(0, 160))
        cmd = ["/home/ubuntu/venvs/v7/bin/torchrun", "--nproc_per_node=2", f"--master_port={port}",
               str(worker), "--program_path", str(args.program_path), "--out_json", str(out_json)]
        try:
            proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
            try:
                stdout, stderr = proc.communicate(timeout=200)
                rc = proc.returncode
            finally:
                try: os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError: pass
            if out_json.is_file():
                d = json.loads(out_json.read_text(encoding="utf-8"))
                ok = bool(d.get("correct", False))
                sc = float(d.get("combined_score", 0.0)) if ok else 0.0
                (out_dir / "correct.json").write_text(json.dumps({"correct": ok, "error": None if ok else d.get("feedback")}, indent=2))
                (out_dir / "metrics.json").write_text(json.dumps({
                    "combined_score": round(sc, 6),
                    "public": {k: d[k] for k in ("candidate_ms", "baseline_ms", "worst_rel_l2") if k in d},
                    "private": d,
                    "text_feedback": str(d.get("feedback", "")),
                }, indent=2))
                return 0
            err = (stderr or stdout or f"rc={rc}")[-1500:]
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
        (out_dir / "correct.json").write_text(json.dumps({"correct": False, "error": err}, indent=2))
        (out_dir / "metrics.json").write_text(json.dumps({"combined_score": 0.0, "public": {}, "private": {}, "text_feedback": f"FAILED: {err}"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def _materialize_evo_files(task: str, tdir: Path, for_shinka: bool) -> tuple[Path, Path, str]:
    spec = PKB_TASKS[task]
    _, ref_src = load_reference_solution(spec["stem"])
    ref_comment = "\n".join(f"    # {ln}" for ln in ref_src.splitlines()[:45])
    init_code = (
        _INIT_TEMPLATE
        .replace("__TASK_NAME__", task)
        .replace("__STEM__", spec["stem"])
        .replace("__REF_COMMENT__", ref_comment)
    )
    worker_code = (
        _WORKER_TEMPLATE
        .replace("__PROBLEM_ID__", str(spec["problem_id"]))
        .replace("__STEM__", spec["stem"])
        .replace("__SHAPE__", repr(spec["shape"]))
        .replace("__DTYPE__", spec["dtype"])
    )
    tdir.mkdir(parents=True, exist_ok=True)
    init_p = tdir / "initial.py"
    worker_p = tdir / "eval_worker.py"
    eval_p = tdir / ("evaluate.py" if for_shinka else "evaluator.py")
    init_p.write_text(init_code, encoding="utf-8")
    worker_p.write_text(worker_code, encoding="utf-8")
    eval_p.write_text(_SHINKA_EVAL_TEMPLATE if for_shinka else _OE_EVAL_TEMPLATE, encoding="utf-8")
    sys_msg = (
        f"Optimize {spec['desc']} on 2 GPUs. Maximize speedup_x = baseline_ms / candidate_ms while preserving "
        f"exact output shape/dtype and rel_l2 <= 0.01 across 5 distinct unseen input trials. "
        f"IMPORTANT: Every timed call receives a distinct unseen input tensor; do NOT cache or memoize outputs."
    )
    return init_p, eval_p, sys_msg


def _run_openevolve(task: str, out_root: Path, api_base: str, api_key: str, model: str, iterations: int,
                    reasoning_effort: str = "max", timeout_s: int = 1200, api_key_env: str = "KC_GLM53_API_KEY") -> dict[str, Any]:
    _patch_openevolve_streaming()
    from openevolve import OpenEvolve
    from openevolve.config import Config

    tdir = out_root / "openevolve" / task
    init_p, eval_p, sys_msg = _materialize_evo_files(task, tdir, for_shinka=False)
    re_line = f'  reasoning_effort: "{reasoning_effort}"\n' if reasoning_effort else ""
    oe_timeout = max(int(timeout_s), 1200) if timeout_s > 0 else 1200
    cfg_yaml = f"""
max_iterations: {iterations}
checkpoint_interval: 4
log_level: INFO
random_seed: 42
diff_based_evolution: true
full_rewrite_probability: 0.5
max_code_length: 45000
enforce_evolve_blocks: true
llm:
  api_base: "{api_base}"
  api_key: "${{{api_key_env}}}"
  models:
    - name: "{model}"
      weight: 1.0
  temperature: 0.5
  max_tokens: 131072
{re_line}  timeout: {oe_timeout}
  retries: 2
prompt:
  system_message: {json.dumps(sys_msg)}
database:
  population_size: 20
  archive_size: 12
  num_islands: 2
evaluator:
  timeout: 220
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
    print(f"[PKB-OE] START {task} (iterations={iterations})", flush=True)
    oe = OpenEvolve(initial_program_path=str(init_p), evaluation_file=str(eval_p), config=oe_cfg, output_dir=str(oe_out))
    best = asyncio.run(oe.run(iterations=iterations))
    dt = round(time.time() - t0, 1)
    bm = getattr(best, "metrics", {}) if best is not None else {}
    bc = getattr(best, "code", "") if best is not None else ""
    if bc:
        (tdir / "best_program.py").write_text(bc, encoding="utf-8")
    return {"task": task, "best_speedup_x": round(float(bm.get("combined_score", 0.0)), 4), "best_metrics": bm, "elapsed_s": dt}


def _run_shinka(task: str, out_root: Path, shinka_model_id: str, generations: int, reasoning_effort: str, timeout_s: int) -> dict[str, Any]:
    _patch_shinka_local_openai()
    if reasoning_effort:
        os.environ["SHINKA_LOCAL_REASONING_EFFORT"] = reasoning_effort
    if timeout_s > 0:
        os.environ["SHINKA_LOCAL_TIMEOUT"] = str(timeout_s)
    from shinka.core import EvolutionConfig, ShinkaEvolveRunner
    from shinka.database import DatabaseConfig
    from shinka.launch import LocalJobConfig

    tdir = out_root / "shinka" / task
    init_p, eval_p, sys_msg = _materialize_evo_files(task, tdir, for_shinka=True)
    res_dir = tdir / "results"
    if res_dir.exists():
        shutil.rmtree(res_dir)
    t0 = time.time()
    print(f"[PKB-SHINKA] START {task} (generations={generations})", flush=True)
    evo_cfg = EvolutionConfig(
        task_sys_msg=sys_msg,
        patch_types=["diff", "full"],
        patch_type_probs=[0.2, 0.8],
        num_generations=generations,
        max_patch_attempts=2,
        max_patch_resamples=1,
        job_type="local",
        language="python",
        llm_models=[shinka_model_id],
        llm_kwargs={"temperatures": [0.4, 0.7], "max_tokens": 65536},
        meta_rec_interval=None,
        embedding_model=None,
        init_program_path=str(init_p),
        results_dir=str(res_dir),
        enable_wandb_logging=False,
        use_text_feedback=True,
    )
    runner = ShinkaEvolveRunner(
        evo_config=evo_cfg,
        job_config=LocalJobConfig(eval_program_path=str(eval_p), time="00:04:00"),
        db_config=DatabaseConfig(num_islands=2, archive_size=12, num_archive_inspirations=2, num_top_k_inspirations=2),
        max_evaluation_jobs=1,
        max_proposal_jobs=1,
        verbose=True,
    )
    try:
        runner.run()
    except Exception as exc:
        print(f"[PKB-SHINKA] ERROR on {task}: {type(exc).__name__}: {exc}", flush=True)
    dt = round(time.time() - t0, 1)
    best_sc, best_gen, best_pub, tot, val = 0.0, None, None, 0, 0
    for mp in sorted(res_dir.glob("gen_*/results/metrics.json")):
        tot += 1
        cp = mp.with_name("correct.json")
        corr = json.loads(cp.read_text()) if cp.is_file() else {}
        m = json.loads(mp.read_text())
        if corr.get("correct"):
            val += 1
            sc = float(m.get("combined_score", 0.0))
            if sc > best_sc:
                best_sc, best_gen, best_pub = sc, mp.parents[1].name, m.get("public", {})
    return {
        "task": task, "total_generations": tot, "valid_generations": val,
        "best_gen": best_gen, "best_speedup_x": round(best_sc, 4),
        "best_public_metrics": best_pub, "elapsed_s": dt,
    }


def _run_kc_or_tv(task: str, method: str, out_root: Path, repo_root: Path, rounds: int, model_override: str, sandbox_cfg: str) -> dict[str, Any]:
    req_p = repo_root / "benchmarks" / "pkb" / task / "request.json"
    prep_dir = out_root / "prepared" / task
    extra_o = [
        "-o", f"opencode.launch_cwd={repo_root}",
        "-o", f"agents.default_model={model_override}",
        "-o", f"opencode.sandbox_config_path={sandbox_cfg}",
    ]
    if not (prep_dir / "prepared.json").is_file():
        if prep_dir.exists():
            shutil.rmtree(prep_dir)
        print(f"[PKB-{method.upper()}] PREPARE {task}", flush=True)
        rc = subprocess.run([
            "kernel-opt", "--config", str(repo_root / "configs/v8_project.yaml"),
            *extra_o, "optimize-project", "--request", str(req_p),
            "--output", str(prep_dir), "--prepare-only",
        ], cwd=str(repo_root)).returncode
        if rc != 0:
            return {"task": task, "status": f"prepare_failed_rc_{rc}"}

    cfg_name = "configs/v8_project.yaml" if method == "kc" else "configs/v8_true_vanilla_noprofiler.yaml"
    run_dir = out_root / method / task
    done_n = len(list((run_dir / "trials").glob("*/result.json"))) if (run_dir / "trials").is_dir() else 0
    if done_n < rounds:
        t0 = time.time()
        print(f"[PKB-{method.upper()}] START {task} (rounds={rounds})", flush=True)
        if done_n > 0 and (run_dir / "prepared.json").is_file():
            cmd = ["kernel-opt", "--config", str(repo_root / cfg_name), *extra_o,
                   "optimize-project", "--resume", str(run_dir), "--rounds", str(rounds - done_n)]
        else:
            if run_dir.exists():
                shutil.rmtree(run_dir)
            cmd = ["kernel-opt", "--config", str(repo_root / cfg_name), *extra_o,
                   "optimize-project", "--request", str(req_p),
                   "--reuse-evaluator", str(prep_dir), "--output", str(run_dir), "--rounds", str(rounds)]
        rc = subprocess.run(cmd, cwd=str(repo_root)).returncode
        print(f"[PKB-{method.upper()}] END {task} rc={rc} elapsed={round(time.time()-t0,1)}s", flush=True)
    return summarize_run(run_dir) if (summarize_run and (run_dir / "trials").is_dir()) else {"task": task, "status": "no_trials"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tasks", nargs="+", default=list(PKB_TASKS.keys()), choices=list(PKB_TASKS.keys()))
    ap.add_argument("--methods", nargs="+", default=["kc", "true_vanilla", "openevolve", "shinka"],
                    choices=["kc", "true_vanilla", "openevolve", "shinka"])
    ap.add_argument("--output-root", type=Path, required=True)
    ap.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--evo-budget", type=int, default=12)
    ap.add_argument("--api-base", default="")
    ap.add_argument("--api-model", default="")
    ap.add_argument("--api-key-env", default="KC_GLM53_API_KEY")
    ap.add_argument("--opencode-model", default="zhipuai/glm-5.3")
    ap.add_argument("--sandbox-config-path", default="/home/ubuntu/.kc-private/opencode-v1-zhipuai.json")
    ap.add_argument("--reasoning-effort", default="max")
    ap.add_argument("--timeout-s", type=int, default=480)
    args = ap.parse_args()

    out_root = args.output_root.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    sum_p = out_root / "pkb_campaign_summary.json"
    summary = json.loads(sum_p.read_text()) if sum_p.is_file() else {"schema_version": "icml2027-pkb-table3.v1", "tasks": {}}
    summary["reasoning_effort"] = args.reasoning_effort
    api_key = os.environ.get(args.api_key_env, "").strip()

    for task in args.tasks:
        summary["tasks"].setdefault(task, {})
        for method in args.methods:
            prev = summary["tasks"][task].get(method) or {}
            if prev.get("best_speedup_x", 0) or prev.get("cumulative_speedup_x"):
                print(f"[PKB] SKIP {task}/{method} (already recorded)", flush=True)
                continue
            try:
                if method in ("kc", "true_vanilla"):
                    res = _run_kc_or_tv(task, method, out_root, args.repo_root.resolve(), args.rounds, args.opencode_model, args.sandbox_config_path)
                elif method == "openevolve":
                    res = _run_openevolve(task, out_root, args.api_base, api_key, args.api_model, args.evo_budget,
                                          reasoning_effort=args.reasoning_effort, timeout_s=args.timeout_s,
                                          api_key_env=args.api_key_env)
                elif method == "shinka":
                    mid = f"local/{args.api_model}@{args.api_base}?api_key_env={args.api_key_env}"
                    res = _run_shinka(task, out_root, mid, args.evo_budget, args.reasoning_effort, args.timeout_s)
                else:
                    raise ValueError(method)
            except Exception as exc:
                res = {"task": task, "error": f"{type(exc).__name__}: {exc}"}
            summary["tasks"][task][method] = res
            sum_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
            print(f"[PKB] SAVED {task}/{method}", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
