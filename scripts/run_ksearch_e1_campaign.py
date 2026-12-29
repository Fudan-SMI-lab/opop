#!/usr/bin/env python3
"""Run K-Search (Co-Evolving Intrinsic World Model, arXiv:2602.19128) across Table 3 E1 PKB & Table 5 AI4S.

Implements `k_search.tasks.task_base.Task` over our exact shared anti-memoization held-out
evaluators (`e1_sota_task_bridge.py`), wrapping K-Search's OpenAI client with SSE streaming +
explicit `reasoning_effort="max"` + `max_tokens=65536` for GLM-5.3-max parity.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
KS_ROOT = Path("/home/ubuntu/external_repos/K-Search")
for p in (str(REPO_ROOT), str(REPO_ROOT / "scripts"), str(KS_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e1_sota_task_bridge import (
    ALL_12_TASKS,
    evaluate_program_via_harness,
    materialize_task_harness,
)
from k_search.kernel_generators.kernel_generator_world_model import WorldModelKernelGeneratorWithBaseline
from k_search.tasks.task_base import (
    BuildSpec,
    EvalResult,
    Solution,
    SourceFile,
    SupportedLanguages,
)


class _SSECompletionsProxy:
    def __init__(self, real_client, reasoning_effort: str = "max", max_tokens: int = 128000, usage_path: Path | None = None, t0: float = 0.0):
        self._real = real_client
        self._effort = reasoning_effort
        self._max_tokens = max_tokens
        self._usage_path = usage_path
        self._t0 = t0 or time.time()
        self._call_idx = 0

    def create(self, **kwargs):
        import httpx

        t_req = time.time()
        call_kw = {k: v for k, v in kwargs.items() if k not in ("stream", "stream_options", "timeout")}
        call_kw["max_tokens"] = max(self._max_tokens, int(call_kw.get("max_tokens") or 0))
        if self._effort:
            eb = dict(call_kw.get("extra_body") or {})
            eb["reasoning_effort"] = self._effort
            call_kw["extra_body"] = eb
        stream = self._real.chat.completions.create(
            **call_kw,
            stream=True,
            stream_options={"include_usage": True},
            timeout=httpx.Timeout(timeout=None, connect=30.0, read=180.0, write=30.0, pool=30.0),
        )
        parts: list[str] = []
        r_parts: list[str] = []
        usage = None
        for ch in stream:
            if getattr(ch, "usage", None) is not None:
                usage = ch.usage
            if ch.choices:
                dl = getattr(ch.choices[0], "delta", None)
                if dl is not None:
                    if getattr(dl, "content", None):
                        parts.append(dl.content)
                    if getattr(dl, "reasoning_content", None):
                        r_parts.append(dl.reasoning_content)
        content = "".join(parts)
        if self._usage_path is not None:
            try:
                self._call_idx += 1
                pt = int(getattr(usage, "prompt_tokens", 0) or 0) if usage is not None else 0
                ct = int(getattr(usage, "completion_tokens", 0) or 0) if usage is not None else 0
                tt = int(getattr(usage, "total_tokens", 0) or (pt + ct)) if usage is not None else 0
                det = getattr(usage, "completion_tokens_details", None) if usage is not None else None
                rt = int(getattr(det, "reasoning_tokens", 0) or (det.get("reasoning_tokens", 0) if isinstance(det, dict) else 0)) if det is not None else 0
                rec = {
                    "ts": time.time(),
                    "elapsed_s": round(time.time() - self._t0, 1),
                    "call_idx": self._call_idx,
                    "call_dur_s": round(time.time() - t_req, 1),
                    "content_chars": len(content),
                    "reasoning_chars": len("".join(r_parts)),
                    "prompt_tokens": pt,
                    "completion_tokens": ct,
                    "reasoning_tokens": rt,
                    "total_tokens": tt,
                }
                with open(self._usage_path, "a", encoding="utf-8") as uf:
                    uf.write(json.dumps(rec) + "\n")
            except Exception:
                pass
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
            usage=usage,
        )


class _SSEClientProxy:
    def __init__(self, real_client, reasoning_effort: str = "max", max_tokens: int = 128000, usage_path: Path | None = None, t0: float = 0.0):
        self._real = real_client
        self.chat = SimpleNamespace(
            completions=_SSECompletionsProxy(real_client, reasoning_effort, max_tokens, usage_path=usage_path, t0=t0)
        )
        self.responses = real_client.responses


class E1UnifiedKSearchTask:
    """K-Search Task protocol adapter for our 12 E1 PKB + AI4S benchmarks."""

    def __init__(self, task: str, work_dir: Path, target_gpu: str = "RTX4090"):
        self._task_name = task
        self._work_dir = work_dir.resolve()
        self._target_gpu = target_gpu
        self._bundle = materialize_task_harness(task, self._work_dir / "harness")
        self._init_code = Path(self._bundle["init_path"]).read_text(encoding="utf-8")
        self._eval_path = self._bundle["eval_path"]
        self._entry_sym = self._bundle["entry_symbol"]
        self._eval_count = 0
        self._valid_count = 0
        self._best_score = 0.0
        self._best_code = self._init_code
        self._best_eval: dict[str, Any] = {}
        self._last_feedback = ""
        self._last_passed = 0
        self._t0 = time.time()
        self._eval_traj_path = self._work_dir / "eval_trajectory.jsonl"
        if self._eval_traj_path.exists():
            self._eval_traj_path.unlink()
        self._solutions: dict[str, Solution] = {}

        # Register base solution
        base_sol = self._make_sol("baseline_initial", self._init_code, "Initial reference wrapper")
        self._solutions["baseline_initial"] = base_sol

    def _make_sol(self, sol_name: str, code: str, desc: str = "") -> Solution:
        return Solution(
            name=sol_name,
            definition=self._task_name,
            author="k_search",
            description=desc,
            spec=BuildSpec(
                language=SupportedLanguages.TRITON,
                target_hardware=[self._target_gpu],
                entry_point=f"solution.py::{self._entry_sym}",
            ),
            sources=[SourceFile(path="solution.py", content=code)],
        )

    @property
    def name(self) -> str:
        return self._task_name

    def get_definition_text(self, language: str | None = None) -> str:
        return (
            f"# Task: {self._task_name}\n"
            f"# Description: {self._bundle['desc']}\n"
            f"# Hardware: {self._bundle['gpus']}x NVIDIA RTX 4090 (PCIe, CUDA 12.8, PyTorch + Triton + CUDA)\n"
            f"# Requirements:\n{self._bundle['sys_msg']}\n\n"
            f"## Reference / Starting Python Module (`solution.py`):\n"
            f"```python\n{self._init_code}\n```\n"
        )

    def get_per_task_requirement_text(self, language: str, target_gpu: str, phase: str = "") -> str:
        return (
            f"Return a COMPLETE, self-contained Python module defining `{self._entry_sym}` "
            f"(same exact signature and return contract as the starting `solution.py`). "
            f"You may use Triton kernels, inline CUDA C++ extensions, torch.compile, CUDA Graphs, "
            f"compute-comm overlap, pinned /dev/shm host-DDR DMA, or mathematical reformulation. "
            f"NEVER cache or memoize outputs across calls. Output ONLY valid Python code inside a ```python block."
        )

    def get_solution(self, solution_name: str) -> Optional[Solution]:
        return self._solutions.get(solution_name)

    def make_solution_from_generated_code(
        self,
        *,
        cleaned_code: Any,
        raw_code: Any,
        round_num: int,
        model_name: str,
        target_gpu: str,
        language: str,
    ) -> Solution:
        code = str(cleaned_code or raw_code or "")
        sol_name = f"ksearch_{self._task_name}_r{round_num}_{self._eval_count}"
        sol = self._make_sol(sol_name, code, f"K-Search round {round_num}")
        self._solutions[sol_name] = sol
        return sol

    def code_for_world_model_from_raw(self, *, raw: Any, language: str) -> str:
        return str(raw or "")

    def seed_eval_for_base_solution(self, *, base_solution: Solution, config: Any = None) -> EvalResult:
        return self.run_benchmark(solution=base_solution, config=config, round_num=0)

    def run_benchmark(
        self,
        *,
        solution: Solution,
        config: Any = None,
        dump_traces: bool = False,
        round_num: int | None = None,
    ) -> EvalResult:
        self._eval_count += 1
        src = solution.get_entry_source()
        code = src.content if src else ""
        cand_dir = self._work_dir / "evals" / f"eval_{self._eval_count:03d}"
        cand_dir.mkdir(parents=True, exist_ok=True)
        cand_p = cand_dir / "solution.py"
        cand_p.write_text(code, encoding="utf-8")

        res = evaluate_program_via_harness(self._eval_path, cand_p, timeout_s=220)
        ok = bool(res.get("correct", False))
        sp = float(res.get("combined_score", 0.0)) if ok else 0.0
        pub = res.get("public") or {}
        cand_ms = pub.get("candidate_ms")
        base_ms = pub.get("baseline_ms")
        fb = str(res.get("feedback", ""))

        self._last_feedback = fb
        self._last_passed = 1 if ok else 0
        if ok:
            self._valid_count += 1
            if sp > self._best_score:
                self._best_score = sp
                self._best_code = code
                self._best_eval = res
                (self._work_dir / "best_program.py").write_text(code, encoding="utf-8")

        try:
            rec_t = {
                "ts": time.time(),
                "elapsed_s": round(time.time() - self._t0, 1),
                "eval_idx": self._eval_count,
                "round_num": round_num,
                "correct": ok,
                "speedup_x": round(sp, 6),
                "best_speedup_x": round(self._best_score, 6),
                "public": pub,
            }
            with open(self._eval_traj_path, "a", encoding="utf-8") as tf:
                tf.write(json.dumps(rec_t) + "\n")
        except Exception:
            pass

        print(
            f"[K-Search:{self._task_name}] eval#{self._eval_count} (r={round_num}): "
            f"status={'passed' if ok else 'failed'} speedup={sp:.4f}x best={self._best_score:.4f}x",
            flush=True,
        )
        return EvalResult(
            status="passed" if ok else "failed",
            latency_ms=float(cand_ms) if isinstance(cand_ms, (int, float)) else None,
            reference_latency_ms=float(base_ms) if isinstance(base_ms, (int, float)) else None,
            mean_vs_baseline_factor=sp if ok else None,
            speedup_factor=sp if ok else None,
            log_excerpt=fb[:3500],
            metrics={"score": sp if ok else -1.0, **({k: float(v) for k, v in pub.items() if isinstance(v, (int, float))})},
        )

    def has_last_round_feedback_trace(self) -> bool:
        return bool(self._last_feedback)

    def get_last_round_trace_logs_for_prompt(self) -> str:
        return self._last_feedback

    def get_last_round_passed_count(self) -> int:
        return self._last_passed

    def get_last_round_total_workloads(self) -> int:
        return 1

    def get_config_for_logging(self) -> Dict[str, Any]:
        return {"task": self._task_name, "kind": self._bundle["kind"], "gpus": self._bundle["gpus"]}

    def run_final_evaluation(
        self,
        *,
        solutions: list[Solution],
        config: Any = None,
        dump_traces: bool = False,
        workload_limit: int | None = None,
    ) -> dict[str, Any]:
        return {"best_speedup_x": self._best_score, "eval_count": self._eval_count, "valid_count": self._valid_count}


def run_one_task(
    task: str,
    out_root: Path,
    api_base: str,
    api_key: str,
    model: str,
    max_opt_rounds: int,
    debug_rounds: int,
    reasoning_effort: str,
) -> dict[str, Any]:
    tdir = out_root / task
    sum_file = tdir / "run_summary.json"
    if sum_file.is_file():
        prev = json.loads(sum_file.read_text(encoding="utf-8"))
        if prev.get("completed") and prev.get("eval_result") is not None:
            print(f"[K-Search] SKIP {task} (already done: {prev.get('best_speedup_x')}x)", flush=True)
            return prev

    tdir.mkdir(parents=True, exist_ok=True)
    ks_task = E1UnifiedKSearchTask(task, tdir, target_gpu="RTX4090")

    gen = WorldModelKernelGeneratorWithBaseline(
        model_name=model,
        language="triton",
        target_gpu="RTX4090",
        api_key=api_key,
        base_url=api_base,
        reasoning_effort=reasoning_effort,
        enable_world_model=True,
        artifacts_dir=str(tdir / "artifacts"),
    )
    t0 = time.time()
    usage_trace_p = tdir / "llm_usage_trace.jsonl"
    if usage_trace_p.exists():
        usage_trace_p.unlink()
    # Inject SSE streaming + explicit reasoning_effort="max" + exact per-call usage trace on BOTH generator and WorldModelManager
    gen.client = _SSEClientProxy(gen.client, reasoning_effort=reasoning_effort, max_tokens=128000, usage_path=usage_trace_p, t0=t0)

    print(f"[K-Search] START {task} (model={model}, rounds={max_opt_rounds}, debug={debug_rounds}, effort={reasoning_effort})", flush=True)
    err_msg = None
    try:
        gen.generate(
            task=ks_task,
            max_opt_rounds=max_opt_rounds,
            baseline_solution="baseline_initial",
            wm_stagnation_window=3,
            num_debug_and_improve_rounds=debug_rounds,
        )
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"
        print(f"[K-Search] ERROR on {task}: {err_msg}", flush=True)
    elapsed_s = round(time.time() - t0, 1)

    tok_sum = {"llm_calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0, "total_tokens": 0}
    if usage_trace_p.is_file():
        for ln in usage_trace_p.read_text(encoding="utf-8", errors="replace").splitlines():
            if ln.strip():
                try:
                    u = json.loads(ln)
                    tok_sum["llm_calls"] += 1
                    for k in ("prompt_tokens", "completion_tokens", "reasoning_tokens", "total_tokens"):
                        tok_sum[k] += int(u.get(k) or 0)
                except Exception:
                    pass

    best_p = tdir / "best_program.py"
    if not best_p.is_file():
        best_p.write_text(ks_task._best_code, encoding="utf-8")

    # Clean isolated final verification
    eval_res = evaluate_program_via_harness(ks_task._eval_path, best_p, timeout_s=240)
    rec = {
        "task": task,
        "kind": ks_task._bundle["kind"],
        "framework": "k_search_world_model",
        "model": model,
        "reasoning_effort": reasoning_effort,
        "max_opt_rounds": max_opt_rounds,
        "eval_count": ks_task._eval_count,
        "valid_count": ks_task._valid_count,
        "completed": err_msg is None or ks_task._eval_count >= 2,
        "error": err_msg,
        "search_best_score": round(ks_task._best_score, 4),
        "correct": bool(eval_res.get("correct", False)),
        "best_speedup_x": round(float(eval_res.get("combined_score", 0.0)), 4) if eval_res.get("correct") else 0.0,
        "best_program_path": str(best_p),
        "tokens": tok_sum,
        "llm_usage_trace": str(usage_trace_p),
        "eval_trajectory": str(ks_task._eval_traj_path),
        "eval_result": eval_res,
        "elapsed_s": elapsed_s,
    }
    sum_file.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(f"[K-Search] END {task}: correct={rec['correct']} speedup={rec['best_speedup_x']}x evals={ks_task._eval_count} valid={ks_task._valid_count} elapsed={elapsed_s}s", flush=True)
    return rec


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tasks", nargs="+", required=True, choices=ALL_12_TASKS)
    ap.add_argument("--output-root", type=Path, required=True)
    ap.add_argument("--api-base", default="https://router.shengsuanyun.com/api/v1")
    ap.add_argument("--api-key-env", default="KC_GLM53_API_KEY")
    ap.add_argument("--model", default="bigmodel/glm-5.3")
    ap.add_argument("--max-opt-rounds", type=int, default=6)
    ap.add_argument("--debug-rounds", type=int, default=2)
    ap.add_argument("--reasoning-effort", default="max")
    args = ap.parse_args()

    api_key = os.environ.get(args.api_key_env, "").strip()
    if not api_key:
        raise RuntimeError(f"Missing API key env: {args.api_key_env}")

    out_root = args.output_root.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    sum_p = out_root / "ksearch_e1_summary.json"
    summary: dict[str, Any] = {
        "schema_version": "icml2027-ksearch-e1.v1",
        "model": args.model,
        "reasoning_effort": args.reasoning_effort,
        "max_opt_rounds": args.max_opt_rounds,
        "debug_rounds": args.debug_rounds,
        "tasks": {},
    }
    if sum_p.is_file():
        try:
            summary["tasks"] = json.loads(sum_p.read_text(encoding="utf-8")).get("tasks", {})
        except Exception:
            pass

    for task in args.tasks:
        summary["tasks"][task] = run_one_task(
            task, out_root, args.api_base, api_key, args.model,
            args.max_opt_rounds, args.debug_rounds, args.reasoning_effort,
        )
        sum_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps({t: {"correct": d["correct"], "speedup_x": d["best_speedup_x"]} for t, d in summary["tasks"].items()}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
