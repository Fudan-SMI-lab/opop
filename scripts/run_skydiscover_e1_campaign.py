#!/usr/bin/env python3
"""Run UC Berkeley SkyDiscover (AdaEvolve) across Table 3 E1 PKB (6 tasks) & Table 5 AI4S (6 tasks).

Uses the exact shared anti-memoization held-out evaluators from `e1_sota_task_bridge.py`,
SSE streaming with explicit `reasoning_effort="max"` and `max_tokens=65536` for GLM-5.3-max parity.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SKY_ROOT = Path("/home/ubuntu/external_repos/skydiscover")
for p in (str(REPO_ROOT), str(REPO_ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)
if str(SKY_ROOT) not in sys.path:
    sys.path.append(str(SKY_ROOT))

from e1_sota_task_bridge import (
    ALL_12_TASKS,
    evaluate_program_via_harness,
    materialize_task_harness,
)


def _patch_skydiscover_sse_streaming(reasoning_effort: str = "max") -> None:
    """Monkey-patch SkyDiscover OpenAILLM._call_api to use SSE streaming + reasoning_effort."""
    import httpx
    from skydiscover.optimize.llm.openai import OpenAILLM

    if getattr(OpenAILLM, "_KC_SSE_PATCHED", False):
        return

    async def _sse_call_api(self, params: dict[str, Any]) -> str:
        loop = asyncio.get_running_loop()

        def _sync_stream() -> str:
            call_p = {k: v for k, v in params.items() if k not in ("stream", "stream_options", "timeout")}
            re_val = call_p.pop("reasoning_effort", None) or reasoning_effort
            if re_val:
                eb = dict(call_p.get("extra_body") or {})
                eb["reasoning_effort"] = re_val
                call_p["extra_body"] = eb
            stream = self.client.chat.completions.create(
                **call_p,
                stream=True,
                stream_options={"include_usage": True},
                timeout=httpx.Timeout(timeout=None, connect=30.0, read=180.0, write=30.0, pool=30.0),
            )
            parts: list[str] = []
            for ch in stream:
                if ch.choices:
                    dl = getattr(ch.choices[0], "delta", None)
                    if dl is not None and getattr(dl, "content", None):
                        parts.append(dl.content)
            return "".join(parts)

        return await loop.run_in_executor(None, _sync_stream)

    OpenAILLM._call_api = _sse_call_api  # type: ignore[method-assign]
    OpenAILLM._KC_SSE_PATCHED = True  # type: ignore[attr-defined]


def _make_sky_evaluator_file(eval_path: str, out_path: Path) -> Path:
    code = f"""#!/usr/bin/env python3
from __future__ import annotations
import json, sys
from pathlib import Path

sys.path.insert(0, "{REPO_ROOT}")
sys.path.insert(0, "{REPO_ROOT / 'scripts'}")
if "{SKY_ROOT}" not in sys.path:
    sys.path.append("{SKY_ROOT}")
from e1_sota_task_bridge import evaluate_program_via_harness
from skydiscover.optimize.evaluation.evaluation_result import EvaluationResult


def evaluate(program_path: str) -> EvaluationResult:
    d = evaluate_program_via_harness("{eval_path}", program_path, timeout_s=220)
    ok = bool(d.get("correct", False))
    sc = float(d.get("combined_score", 0.0)) if ok else 0.0
    return EvaluationResult(
        metrics={{"combined_score": sc, "valid": 1.0 if ok else 0.0}},
        artifacts={{"feedback": str(d.get("feedback", "")), "detail": json.dumps(d.get("public") or {{}})}},
    )
"""
    out_path.write_text(code, encoding="utf-8")
    return out_path


def run_one_task(
    task: str,
    out_root: Path,
    api_base: str,
    api_key: str,
    model: str,
    iterations: int,
    reasoning_effort: str,
    search_algo: str,
) -> dict[str, Any]:
    from skydiscover.optimize.api import run_discovery
    from skydiscover.optimize.config import Config, LLMModelConfig

    tdir = out_root / task
    sum_file = tdir / "run_summary.json"
    if sum_file.is_file():
        prev = json.loads(sum_file.read_text(encoding="utf-8"))
        if prev.get("completed") and prev.get("eval_result") is not None:
            print(f"[SkyDiscover-{search_algo}] SKIP {task} (already done: {prev.get('best_speedup_x')}x)", flush=True)
            return prev

    harness_dir = tdir / "harness"
    bundle = materialize_task_harness(task, harness_dir)
    sky_eval_p = _make_sky_evaluator_file(bundle["eval_path"], tdir / "sky_evaluator.py")
    sky_out = tdir / "sky_out"
    sky_out.mkdir(parents=True, exist_ok=True)

    cfg = Config()
    cfg.max_iterations = iterations
    cfg.search.type = search_algo
    cfg.evaluator.timeout = 260
    cfg.evaluator.max_retries = 0
    cfg.evaluator.cascade_evaluation = False
    m_cfg = LLMModelConfig(
        name=model,
        api_base=api_base,
        api_key=api_key,
        temperature=0.6,
        max_tokens=128000,
        timeout=1200,
        retries=1,
        retry_delay=5,
        reasoning_effort=reasoning_effort,
    )
    cfg.llm.models = [m_cfg]
    cfg.llm.evaluator_models = [m_cfg]
    cfg.llm.guide_models = [m_cfg]
    cfg.llm.api_base = api_base
    cfg.llm.api_key = api_key
    cfg.llm.temperature = 0.6
    cfg.llm.max_tokens = 128000
    cfg.llm.timeout = 1200
    cfg.llm.reasoning_effort = reasoning_effort

    # Ensure single-worker GPU evaluation (no concurrent GPU contention)
    if hasattr(cfg.search, "database"):
        pass
    if hasattr(cfg, "max_parallel_evaluations"):
        cfg.max_parallel_evaluations = 1

    t0 = time.time()
    print(f"[SkyDiscover-{search_algo}] START {task} (model={model}, iters={iterations}, effort={reasoning_effort})", flush=True)
    err_msg = None
    best_code = ""
    raw_score = 0.0
    try:
        res = run_discovery(
            evaluator=str(sky_eval_p),
            initial_program=bundle["init_path"],
            iterations=iterations,
            search=search_algo,
            config=cfg,
            output_dir=str(sky_out),
            system_prompt=bundle["sys_msg"],
            cleanup=False,
        )
        best_code = res.best_solution or ""
        raw_score = float(res.best_score or 0.0)
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"
        print(f"[SkyDiscover-{search_algo}] ERROR on {task}: {err_msg}", flush=True)
    elapsed_s = round(time.time() - t0, 1)

    best_p = tdir / "best_program.py"
    if best_code.strip():
        best_p.write_text(best_code, encoding="utf-8")
    else:
        best_p.write_text(Path(bundle["init_path"]).read_text(encoding="utf-8"), encoding="utf-8")

    # Isolated final verification
    eval_res = evaluate_program_via_harness(bundle["eval_path"], best_p, timeout_s=240)
    rec = {
        "task": task,
        "kind": bundle["kind"],
        "framework": f"skydiscover_{search_algo}",
        "model": model,
        "reasoning_effort": reasoning_effort,
        "iterations": iterations,
        "completed": err_msg is None,
        "error": err_msg,
        "search_best_score": round(raw_score, 4),
        "correct": bool(eval_res.get("correct", False)),
        "best_speedup_x": round(float(eval_res.get("combined_score", 0.0)), 4) if eval_res.get("correct") else 0.0,
        "best_program_path": str(best_p),
        "eval_result": eval_res,
        "elapsed_s": elapsed_s,
    }
    sum_file.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(f"[SkyDiscover-{search_algo}] END {task}: correct={rec['correct']} speedup={rec['best_speedup_x']}x (search={rec['search_best_score']}x) elapsed={elapsed_s}s", flush=True)
    return rec


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tasks", nargs="+", required=True, choices=ALL_12_TASKS)
    ap.add_argument("--output-root", type=Path, required=True)
    ap.add_argument("--api-base", default="https://router.shengsuanyun.com/api/v1")
    ap.add_argument("--api-key-env", default="KC_GLM53_API_KEY")
    ap.add_argument("--model", default="bigmodel/glm-5.3")
    ap.add_argument("--iterations", type=int, default=12)
    ap.add_argument("--search", default="adaevolve", choices=["adaevolve", "evox", "topk"])
    ap.add_argument("--reasoning-effort", default="max")
    args = ap.parse_args()

    api_key = os.environ.get(args.api_key_env, "").strip()
    if not api_key:
        raise RuntimeError(f"Missing API key env: {args.api_key_env}")
    os.environ["OPENAI_API_KEY"] = api_key
    os.environ["OPENAI_BASE_URL"] = args.api_base

    _patch_skydiscover_sse_streaming(args.reasoning_effort)

    out_root = args.output_root.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    sum_p = out_root / f"skydiscover_{args.search}_e1_summary.json"
    summary: dict[str, Any] = {
        "schema_version": "icml2027-skydiscover-e1.v1",
        "search": args.search,
        "model": args.model,
        "reasoning_effort": args.reasoning_effort,
        "iterations": args.iterations,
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
            args.iterations, args.reasoning_effort, args.search,
        )
        sum_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps({t: {"correct": d["correct"], "speedup_x": d["best_speedup_x"]} for t, d in summary["tasks"].items()}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
