#!/usr/bin/env python3
"""Run Meta PyTorch KernelAgent (triton_kernel_agent) across Table 5 1-GPU AI4S tasks (s1_1, s2_1, s3_1).

Uses Meta's official `TritonKernelAgent` + native `RelayProvider` backed by an in-process local
HTTP-to-SSE relay forwarding to Shengsuanyun `bigmodel/glm-5.3` with explicit
`reasoning_effort="max"` and `max_tokens=65536`. Works across multiprocessing workers cleanly
with zero upstream patches and uses a file lock so GPU evaluations never contend.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
KA_ROOT = Path("/home/ubuntu/external_repos/KernelAgent")
for p in (str(REPO_ROOT), str(REPO_ROOT / "scripts"), str(KA_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from e1_sota_task_bridge import (
    ALL_AI4S_1G_TASKS,
    evaluate_program_via_harness,
    materialize_task_harness,
)


def _start_sse_relay(api_base: str, api_key: str, model_name: str, reasoning_effort: str = "max", max_tokens: int = 65536):
    """Start a local HTTP server speaking KernelAgent RelayProvider protocol over SSE streaming."""
    import httpx
    from openai import OpenAI

    client = OpenAI(api_key=api_key, base_url=api_base)

    def _convert_messages(raw_msgs: list[dict[str, Any]]) -> list[dict[str, str]]:
        out = []
        for m in raw_msgs:
            role = m.get("role", "user")
            content = m.get("content", "")
            if isinstance(content, list):
                parts = []
                for item in content:
                    if isinstance(item, dict):
                        parts.append(str(item.get("text") or item.get("content") or ""))
                    else:
                        parts.append(str(item))
                content = "\n".join(parts)
            out.append({"role": role, "content": str(content)})
        return out

    class _RelayHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_POST(self):
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                raw_msgs = body.get("messages") or body.get("input") or []
                msgs = _convert_messages(raw_msgs)
                n = max(1, int(body.get("n", 1)))
                # Always enforce full 65536 output budget so GLM-5.3-max reasoning_content never starves code output!
                eff_max = max(max_tokens, int(body.get("max_tokens") or 0))

                results = []
                for _ in range(n):
                    call_kw: dict[str, Any] = {
                        "model": model_name,
                        "messages": msgs,
                        "max_tokens": eff_max,
                    }
                    if body.get("temperature") is not None:
                        call_kw["temperature"] = float(body["temperature"])
                    if reasoning_effort:
                        call_kw["extra_body"] = {"reasoning_effort": reasoning_effort}
                    stream = client.chat.completions.create(
                        **call_kw,
                        stream=True,
                        stream_options={"include_usage": True},
                        timeout=httpx.Timeout(timeout=None, connect=30.0, read=120.0, write=30.0, pool=30.0),
                    )
                    parts: list[str] = []
                    r_parts: list[str] = []
                    fin = None
                    for ch in stream:
                        if ch.choices:
                            c0 = ch.choices[0]
                            if getattr(c0, "finish_reason", None):
                                fin = c0.finish_reason
                            dl = getattr(c0, "delta", None)
                            if dl is not None:
                                if getattr(dl, "content", None):
                                    parts.append(dl.content)
                                if getattr(dl, "reasoning_content", None):
                                    r_parts.append(dl.reasoning_content)
                    out_txt = "".join(parts)
                    print(f"[KA-Relay] msgs={len(msgs)} eff_max={eff_max} content_chars={len(out_txt)} reasoning_chars={len(''.join(r_parts))} finish={fin}", flush=True)
                    results.append({
                        "output": out_txt,
                        "plugboard_request_id": f"ka-sse-{uuid.uuid4().hex[:12]}",
                    })
                payload = json.dumps(results).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            except Exception as exc:
                err_b = f"{type(exc).__name__}: {exc}".encode("utf-8")
                self.send_response(500)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", str(len(err_b)))
                self.end_headers()
                self.wfile.write(err_b)

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()

    server = ThreadingHTTPServer(("127.0.0.1", port), _RelayHandler)
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    return server, f"http://127.0.0.1:{port}"


def _make_kernelagent_test_code(
    eval_path: str,
    entry_sym: str,
    ledger_path: Path,
    gpu_lock_path: Path,
    target_min_speedup: float,
) -> str:
    return f"""#!/usr/bin/env python3
import fcntl, json, sys, tempfile
from pathlib import Path

sys.path.insert(0, "{REPO_ROOT / 'scripts'}")
from e1_sota_task_bridge import evaluate_program_via_harness

import kernel as _k_mod
assert hasattr(_k_mod, "kernel_function"), "kernel.py must define top-level kernel_function"

k_src = Path(_k_mod.__file__).read_text(encoding="utf-8")
bridge = k_src + "\\n\\nif '{entry_sym}' not in globals():\\n    {entry_sym} = kernel_function\\n"

lock_p = Path("{gpu_lock_path}")
lock_p.parent.mkdir(parents=True, exist_ok=True)
with open(lock_p, "a+", encoding="utf-8") as lf:
    fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
    try:
        with tempfile.TemporaryDirectory(prefix="ka_bridge_") as td:
            cand_p = Path(td) / "cand.py"
            cand_p.write_text(bridge, encoding="utf-8")
            res = evaluate_program_via_harness("{eval_path}", cand_p, timeout_s=220)
    finally:
        fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

ok = bool(res.get("correct", False))
sp = float(res.get("combined_score", 0.0)) if ok else 0.0
fb = str(res.get("feedback", ""))
print(f"[KernelAgent-Eval] correct={{ok}} speedup={{sp:.4f}}x target>={target_min_speedup:.3f}x | {{fb}}", flush=True)

if ok:
    rec = {{"speedup_x": sp, "public": res.get("public") or {{}}, "code": bridge}}
    lp = Path("{ledger_path}")
    lp.parent.mkdir(parents=True, exist_ok=True)
    with open(lp, "a+", encoding="utf-8") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        f.write(json.dumps(rec) + "\\n")
        f.flush()
        fcntl.flock(f.fileno(), fcntl.LOCK_UN)

if ok and sp >= {target_min_speedup}:
    print("PASS")
    sys.exit(0)
if ok:
    print(f"CORRECT BUT BELOW TARGET ({{sp:.4f}}x < {target_min_speedup:.3f}x). Optimize Triton kernels, memory layout, fusion, or CUDA graphs to beat {target_min_speedup:.3f}x!", file=sys.stderr)
sys.exit(1)
"""


def _best_from_ledger(ledger_path: Path) -> tuple[float, str | None, dict[str, Any]]:
    best_sp = 0.0
    best_code = None
    best_pub: dict[str, Any] = {}
    if not ledger_path.is_file():
        return best_sp, best_code, best_pub
    for line in ledger_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
            sp = float(rec.get("speedup_x", 0.0))
            if sp > best_sp and rec.get("code"):
                best_sp = sp
                best_code = rec["code"]
                best_pub = rec.get("public") or {}
        except Exception:
            continue
    return best_sp, best_code, best_pub


def run_one_task(
    task: str,
    out_root: Path,
    model: str,
    num_workers: int,
    max_rounds_per_phase: int,
    reasoning_effort: str,
    skip_phase2: bool = False,
) -> dict[str, Any]:
    from triton_kernel_agent.agent import TritonKernelAgent
    from utils.providers.relay_provider import RelayProvider

    tdir = out_root / task
    sum_file = tdir / "run_summary.json"
    if sum_file.is_file():
        prev = json.loads(sum_file.read_text(encoding="utf-8"))
        if prev.get("completed") and prev.get("eval_result") is not None:
            print(f"[Meta-KernelAgent] SKIP {task} (already done: {prev.get('best_speedup_x')}x)", flush=True)
            return prev

    tdir.mkdir(parents=True, exist_ok=True)
    bundle = materialize_task_harness(task, tdir / "harness")
    init_code = Path(bundle["init_path"]).read_text(encoding="utf-8")
    entry_sym = bundle["entry_symbol"]
    ledger_p = tdir / "valid_candidates.jsonl"
    gpu_lock_p = tdir / "gpu_eval.lock"
    if ledger_p.exists():
        ledger_p.unlink()

    t0 = time.time()
    print(f"[Meta-KernelAgent] START {task} (model={model}, workers={num_workers}, rounds/phase={max_rounds_per_phase})", flush=True)
    notes: list[str] = []

    p1_desc = (
        f"Optimize the PyTorch AI4S workload `{task}` ({bundle['desc']}) on NVIDIA RTX 4090 using Triton kernels "
        f"(and PyTorch/CUDA Graph/fusion where helpful).\n\n"
        f"{bundle['sys_msg']}\n\n"
        f"CRITICAL CONTRACT:\n"
        f"- Define top-level `def kernel_function(...)` with the EXACT same signature and return contract as `{entry_sym}` below.\n"
        f"- You may also alias `{entry_sym} = kernel_function`.\n"
        f"- NEVER cache or memoize outputs across calls.\n\n"
        f"Reference starting code:\n```python\n{init_code}\n```\n"
    )
    try:
        agent1 = TritonKernelAgent(
            num_workers=num_workers,
            max_rounds=max_rounds_per_phase,
            log_dir=str(tdir / "phase1_logs"),
            model_name=model,
            high_reasoning_effort=True,
            preferred_provider=RelayProvider,
            test_timeout_s=240,
        )
        t1_code = _make_kernelagent_test_code(bundle["eval_path"], entry_sym, ledger_p, gpu_lock_p, target_min_speedup=1.05)
        agent1.generate_kernel(problem_description=p1_desc, test_code=t1_code, generate_default_test=False)
    except Exception as exc:
        notes.append(f"phase1: {type(exc).__name__}: {exc}")
        print(f"[Meta-KernelAgent] Phase 1 note on {task}: {exc}", flush=True)

    sp1, code1, pub1 = _best_from_ledger(ledger_p)
    print(f"[Meta-KernelAgent] Phase 1 best on {task}: {sp1:.4f}x ({pub1})", flush=True)

    if not skip_phase2:
        base_for_p2 = code1 if code1 else init_code
        target_p2 = max(1.25, sp1 * 1.15) if sp1 > 0 else 1.10
        p2_desc = (
            f"Further optimize the Triton/GPU implementation of `{task}` ({bundle['desc']}) on NVIDIA RTX 4090.\n"
            f"Current best verified speedup is {sp1:.3f}x ({json.dumps(pub1)}). Target: exceed {target_p2:.3f}x.\n"
            f"Analyze bottlenecks (launch overhead, HBM traffic, fusion opportunities, Tensor Cores, CUDA Graphs) "
            f"and write an improved `def kernel_function(...)` (same exact contract as `{entry_sym}`).\n"
            f"NEVER cache or memoize outputs across calls.\n\n"
            f"Current best implementation:\n```python\n{base_for_p2}\n```\n"
        )
        try:
            agent2 = TritonKernelAgent(
                num_workers=num_workers,
                max_rounds=max_rounds_per_phase,
                log_dir=str(tdir / "phase2_logs"),
                model_name=model,
                high_reasoning_effort=True,
                preferred_provider=RelayProvider,
                test_timeout_s=240,
            )
            t2_code = _make_kernelagent_test_code(bundle["eval_path"], entry_sym, ledger_p, gpu_lock_p, target_min_speedup=target_p2)
            agent2.generate_kernel(problem_description=p2_desc, test_code=t2_code, generate_default_test=False)
        except Exception as exc:
            notes.append(f"phase2: {type(exc).__name__}: {exc}")
            print(f"[Meta-KernelAgent] Phase 2 note on {task}: {exc}", flush=True)

    elapsed_s = round(time.time() - t0, 1)
    best_sp, best_code, _ = _best_from_ledger(ledger_p)
    best_p = tdir / "best_program.py"
    if best_code:
        best_p.write_text(best_code, encoding="utf-8")
    else:
        best_p.write_text(init_code, encoding="utf-8")

    eval_res = evaluate_program_via_harness(bundle["eval_path"], best_p, timeout_s=240)
    rec = {
        "task": task,
        "kind": "ai4s",
        "framework": "meta_pytorch_kernelagent",
        "model": model,
        "reasoning_effort": reasoning_effort,
        "num_workers": num_workers,
        "max_rounds_per_phase": max_rounds_per_phase,
        "completed": True,
        "notes": "; ".join(notes) if notes else None,
        "phase1_best_speedup_x": round(sp1, 4),
        "search_best_speedup_x": round(best_sp, 4),
        "correct": bool(eval_res.get("correct", False)),
        "best_speedup_x": round(float(eval_res.get("combined_score", 0.0)), 4) if eval_res.get("correct") else 0.0,
        "best_program_path": str(best_p),
        "eval_result": eval_res,
        "elapsed_s": elapsed_s,
    }
    sum_file.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(f"[Meta-KernelAgent] END {task}: correct={rec['correct']} speedup={rec['best_speedup_x']}x (p1={sp1:.3f}x, search={best_sp:.3f}x) elapsed={elapsed_s}s", flush=True)
    return rec


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tasks", nargs="+", default=ALL_AI4S_1G_TASKS, choices=ALL_AI4S_1G_TASKS)
    ap.add_argument("--output-root", type=Path, required=True)
    ap.add_argument("--api-base", default="https://router.shengsuanyun.com/api/v1")
    ap.add_argument("--api-key-env", default="KC_GLM53_API_KEY")
    ap.add_argument("--model", default="bigmodel/glm-5.3")
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--max-rounds-per-phase", type=int, default=5)
    ap.add_argument("--reasoning-effort", default="max")
    ap.add_argument("--skip-phase2", action="store_true")
    args = ap.parse_args()

    api_key = os.environ.get(args.api_key_env, "").strip()
    if not api_key:
        raise RuntimeError(f"Missing API key env: {args.api_key_env}")

    server, relay_url = _start_sse_relay(args.api_base, api_key, args.model, args.reasoning_effort, max_tokens=128000)
    os.environ["LLM_RELAY_URL"] = relay_url
    os.environ["LLM_RELAY_TIMEOUT_S"] = "1200"
    print(f"[Meta-KernelAgent] Local SSE Relay listening on {relay_url}", flush=True)

    out_root = args.output_root.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    sum_p = out_root / "kernelagent_ai4s_1g_summary.json"
    summary: dict[str, Any] = {
        "schema_version": "icml2027-meta-kernelagent-ai4s-1g.v1",
        "model": args.model,
        "reasoning_effort": args.reasoning_effort,
        "tasks": {},
    }
    if sum_p.is_file():
        try:
            summary["tasks"] = json.loads(sum_p.read_text(encoding="utf-8")).get("tasks", {})
        except Exception:
            pass

    try:
        for task in args.tasks:
            summary["tasks"][task] = run_one_task(
                task, out_root, args.model,
                args.num_workers, args.max_rounds_per_phase, args.reasoning_effort,
                skip_phase2=args.skip_phase2,
            )
            sum_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    finally:
        server.shutdown()

    print(json.dumps({t: {"correct": d["correct"], "speedup_x": d["best_speedup_x"]} for t, d in summary["tasks"].items()}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
