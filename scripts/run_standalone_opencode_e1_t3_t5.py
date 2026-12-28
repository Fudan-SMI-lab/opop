#!/usr/bin/env python3
"""Run Standalone Bare OpenCode (GLM-5.3-max) across Table 3 E1 PKB (6 tasks) & Table 5 AI4S (6 tasks).

Gives OpenCode an isolated workspace with:
  - editable `solution.py` (initialized identically to OpenEvolve/ShinkaEvolve initial.py)
  - read-only `eval_public.py` (chmod 444, invokes the exact anti-memoization held-out harness)
  - full bash/Python/PyTorch/Triton/CUDA/nsys access, matched wall-clock budget (1800s PKB / 2100s AI4S)
After OpenCode finishes/times out, snapshots `submitted_solution.py` and runs a clean isolated
final verification via `evaluate_program_via_harness`.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from e1_sota_task_bridge import (
    ALL_12_TASKS,
    ALL_PKB_TASKS,
    evaluate_program_via_harness,
    kill_tagged_descendants,
    materialize_task_harness,
)


def _parse_opencode_jsonl(events_path: Path) -> dict[str, Any]:
    tokens = {"input": 0, "output": 0, "reasoning": 0, "cache_read": 0, "cache_write": 0}
    tool_calls = 0
    step_finishes = 0
    text_tail: list[str] = []
    if not events_path.is_file():
        return {"tokens": tokens, "tool_calls": 0, "step_finishes": 0, "last_text": ""}
    for line in events_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line or not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except Exception:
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


def _make_public_eval_script(eval_path: str) -> str:
    return f"""#!/usr/bin/env python3
import json, sys
from pathlib import Path
sys.path.insert(0, "{REPO_ROOT / 'scripts'}")
from e1_sota_task_bridge import evaluate_program_via_harness

prog = sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).with_name("solution.py"))
res = evaluate_program_via_harness("{eval_path}", prog, timeout_s=220)
print(json.dumps({{
    "correct": res.get("correct"),
    "speedup_x": res.get("combined_score"),
    "public": res.get("public"),
    "feedback": res.get("feedback"),
}}, indent=2))
sys.exit(0 if res.get("correct") else 1)
"""


def run_one_task(
    task: str,
    out_root: Path,
    model: str,
    opencode_config: str,
    timeout_s: int,
) -> dict[str, Any]:
    tdir = out_root / task
    sum_file = tdir / "run_summary.json"
    if sum_file.is_file():
        prev = json.loads(sum_file.read_text(encoding="utf-8"))
        if prev.get("eval_result") is not None and prev.get("elapsed_s", 0) > 10:
            print(f"[Bare-OpenCode] SKIP {task} (already done: {prev.get('best_speedup_x')}x)", flush=True)
            return prev

    harness_dir = tdir / "harness"
    bundle = materialize_task_harness(task, harness_dir)

    work_dir = tdir / "workspace"
    if work_dir.exists():
        for p in work_dir.rglob("*"):
            try:
                p.chmod(0o700 if p.is_dir() else 0o600)
            except OSError:
                pass
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    sol_p = work_dir / "solution.py"
    shutil.copy2(bundle["init_path"], sol_p)
    eval_pub = work_dir / "eval_public.py"
    eval_pub.write_text(_make_public_eval_script(bundle["eval_path"]), encoding="utf-8")
    eval_pub.chmod(0o444)

    prompt = (
        f"You are optimizing `{task}` ({bundle['desc']}) on this Linux GPU workstation "
        f"(2x NVIDIA RTX 4090, PCIe, CUDA 12.8, PyTorch + Triton + CUDA available).\n\n"
        f"Instructions:\n"
        f"{bundle['sys_msg']}\n\n"
        f"Workspace:\n"
        f"- Edit `solution.py` in the current directory (keep its public entry function `{bundle['entry_symbol']}`).\n"
        f"- Run `/home/ubuntu/venvs/v7/bin/python eval_public.py solution.py` to verify exact held-out correctness and measure speedup.\n"
        f"- Do NOT modify `eval_public.py`. NEVER cache or memoize outputs across calls.\n"
        f"- Maximize verified speedup cleanly, and leave your fastest PASSING version saved in `solution.py` before time runs out."
    )

    events_p = tdir / "opencode_events.jsonl"
    stderr_p = tdir / "opencode_stderr.log"

    env = dict(os.environ)
    env["OPENCODE_CONFIG"] = opencode_config
    env["OPENCODE_EXPERIMENTAL_OUTPUT_TOKEN_MAX"] = "131072"
    env.setdefault("CUDA_VISIBLE_DEVICES", "0,1")
    oc_tag = f"kc_oc_{task}_{uuid.uuid4().hex[:8]}"
    env["KC_OPENCODE_TAG"] = oc_tag

    cmd = [
        "opencode", "run",
        "--model", model,
        "--agent", "build",
        "--dir", str(work_dir),
        "--format", "json",
        "--pure",
        "--auto",
        prompt,
    ]

    t0 = time.time()
    timed_out = False
    rc = -1
    print(f"[Bare-OpenCode] START {task} (model={model}, budget={timeout_s}s)", flush=True)
    with open(events_p, "w", encoding="utf-8") as fout, open(stderr_p, "w", encoding="utf-8") as ferr:
        proc = subprocess.Popen(
            cmd, cwd=str(work_dir), env=env,
            stdin=subprocess.DEVNULL, stdout=fout, stderr=ferr, start_new_session=True,
        )
        pgid = proc.pid
        try:
            rc = proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(pgid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            time.sleep(3)
            try:
                os.killpg(pgid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            rc = 124
        finally:
            try:
                os.killpg(pgid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            n_killed = kill_tagged_descendants("KC_OPENCODE_TAG", oc_tag)
            if n_killed:
                print(f"[Bare-OpenCode] Cleaned {n_killed} detached descendant proc(s) after {task}", flush=True)
    elapsed_s = round(time.time() - t0, 1)

    sub_p = tdir / "submitted_solution.py"
    if sol_p.is_file():
        shutil.copy2(sol_p, sub_p)
    init_bytes = Path(bundle["init_path"]).read_bytes()
    modified = (sub_p.read_bytes() != init_bytes) if sub_p.is_file() else False

    # Clean isolated final verification
    eval_res = evaluate_program_via_harness(bundle["eval_path"], sub_p, timeout_s=240) if sub_p.is_file() else {
        "correct": False, "combined_score": 0.0, "feedback": "missing submitted_solution.py", "public": {}
    }
    stats = _parse_opencode_jsonl(events_p)
    rec = {
        "task": task,
        "kind": bundle["kind"],
        "model": model,
        "budget_s": timeout_s,
        "elapsed_s": elapsed_s,
        "timed_out": timed_out,
        "returncode": rc,
        "submitted_file": str(sub_p),
        "file_modified": modified,
        "correct": bool(eval_res.get("correct", False)),
        "best_speedup_x": round(float(eval_res.get("combined_score", 0.0)), 4) if eval_res.get("correct") else 0.0,
        "eval_result": eval_res,
        **stats,
    }
    sum_file.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(f"[Bare-OpenCode] END {task}: correct={rec['correct']} speedup={rec['best_speedup_x']}x elapsed={elapsed_s}s tools={stats['tool_calls']}", flush=True)
    return rec


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tasks", nargs="+", required=True, choices=ALL_12_TASKS)
    ap.add_argument("--output-root", type=Path, required=True)
    ap.add_argument("--model", default="shengsuanyun/glm53")
    ap.add_argument("--opencode-config", default="/home/ubuntu/.kc-private/opencode-v1-shengsuanyun.json")
    ap.add_argument("--pkb-timeout-s", type=int, default=1800)
    ap.add_argument("--ai4s-timeout-s", type=int, default=2100)
    args = ap.parse_args()

    out_root = args.output_root.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    sum_p = out_root / "standalone_opencode_e1_summary.json"
    summary: dict[str, Any] = {
        "schema_version": "icml2027-standalone-opencode-e1.v1",
        "model": args.model,
        "tasks": {},
    }
    if sum_p.is_file():
        try:
            summary["tasks"] = json.loads(sum_p.read_text(encoding="utf-8")).get("tasks", {})
        except Exception:
            pass

    for task in args.tasks:
        budget = args.pkb_timeout_s if task in ALL_PKB_TASKS else args.ai4s_timeout_s
        summary["tasks"][task] = run_one_task(task, out_root, args.model, args.opencode_config, budget)
        sum_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps({t: {"correct": d["correct"], "speedup_x": d["best_speedup_x"]} for t, d in summary["tasks"].items()}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
