#!/usr/bin/env python3
"""Unified 12-task bridge (6 Table 3 E1 PKB + 6 Table 5 AI4S) for all external SOTA baselines.

Guarantees 100% identical initial code, held-out anti-memoization evaluators, accuracy gates,
and process-group kill safety across Bare OpenCode, SkyDiscover (AdaEvolve), K-Search, and
Meta KernelAgent — reusing the exact verified task specs from `run_pkb_campaign.py` and
`run_shinka_ai4s_campaign.py`.
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from benchmarks.pkb.common import PKB_TASKS, load_reference_solution

ALL_PKB_TASKS = list(PKB_TASKS.keys())
ALL_AI4S_1G_TASKS = ["s1_1_fno3d", "s2_1_mace", "s3_1_pyseqm"]
ALL_AI4S_2G_TASKS = ["s1_2_m3v2", "s4_1_openfold", "s5_1_sfno"]
ALL_AI4S_TASKS = ALL_AI4S_1G_TASKS + ALL_AI4S_2G_TASKS
ALL_12_TASKS = ALL_PKB_TASKS + ALL_AI4S_TASKS

PY_BIN = "/home/ubuntu/venvs/v7/bin/python"


def _load_pkb_templates():
    import run_pkb_campaign as pkb_mod
    return pkb_mod._INIT_TEMPLATE, pkb_mod._WORKER_TEMPLATE, pkb_mod._SHINKA_EVAL_TEMPLATE


def _load_ai4s_tasks():
    import run_shinka_ai4s_campaign as ai4s_mod
    return ai4s_mod.TASKS


def get_task_bundle(task: str) -> dict[str, Any]:
    """Return unified spec dict: {task, kind, gpus, init_code, eval_code, worker_code, sys_msg, desc}."""
    if task in PKB_TASKS:
        spec = PKB_TASKS[task]
        init_t, worker_t, eval_t = _load_pkb_templates()
        _, ref_src = load_reference_solution(spec["stem"])
        ref_comment = "\n".join("    " + line for line in ref_src.splitlines()[:90])
        init_code = (
            init_t.replace("__TASK_NAME__", task)
            .replace("__STEM__", spec["stem"])
            .replace("__REF_COMMENT__", ref_comment)
        )
        worker_code = (
            worker_t.replace("__PROBLEM_ID__", str(spec["problem_id"]))
            .replace("__STEM__", spec["stem"])
            .replace("__SHAPE__", repr(spec["shape"]))
            .replace("__DTYPE__", spec["dtype"])
        )
        sys_msg = (
            f"You are an expert multi-GPU CUDA/Triton/NCCL systems engineer optimizing {spec['desc']} "
            f"on 2x NVIDIA RTX 4090 (PCIe, no P2P; use pinned /dev/shm host-DDR DMA, compute-comm overlap, "
            f"Triton/CUDA fused kernels, weight/tensor layout reformulation, CUDA Graphs, etc.). "
            f"Keep `build_optimized_solution(rank, world_size, device)` returning callable `fn(*inputs)` matching "
            f"exact reference dtype/shape within worst_rel_l2 <= 0.01 across 5 distinct unseen random input trials. "
            f"NEVER cache or memoize outputs by input content, hash, or pointer."
        )
        return {
            "task": task,
            "kind": "pkb",
            "gpus": 2,
            "init_code": init_code,
            "eval_code": eval_t,
            "worker_code": worker_code,
            "sys_msg": sys_msg,
            "desc": spec["desc"],
            "entry_symbol": "build_optimized_solution",
        }

    ai4s_tasks = _load_ai4s_tasks()
    if task in ai4s_tasks:
        import re
        sp = ai4s_tasks[task]
        m = re.search(r"def\s+(build_optimized_[a-zA-Z0-9_]+)\s*\(", sp["init_code"])
        entry_sym = m.group(1) if m else "build_optimized_runner"
        return {
            "task": task,
            "kind": "ai4s",
            "gpus": 2 if task in ALL_AI4S_2G_TASKS else 1,
            "init_code": sp["init_code"],
            "eval_code": sp["eval_code"],
            "worker_code": sp.get("worker_code"),
            "sys_msg": sp["sys_msg"],
            "desc": f"AI4S Table 5 task {task}",
            "entry_symbol": entry_sym,
        }
    raise KeyError(f"Unknown task: {task}")


def materialize_task_harness(task: str, harness_dir: Path) -> dict[str, Any]:
    """Write initial.py, evaluate.py, and optional eval_worker.py into harness_dir."""
    bundle = get_task_bundle(task)
    harness_dir.mkdir(parents=True, exist_ok=True)
    init_p = harness_dir / "initial.py"
    eval_p = harness_dir / "evaluate.py"
    init_p.write_text(bundle["init_code"], encoding="utf-8")
    eval_p.write_text(bundle["eval_code"], encoding="utf-8")
    if bundle.get("worker_code"):
        (harness_dir / "eval_worker.py").write_text(bundle["worker_code"], encoding="utf-8")
    return {
        **bundle,
        "harness_dir": str(harness_dir),
        "init_path": str(init_p),
        "eval_path": str(eval_p),
    }


def kill_tagged_descendants(tag_key: str, tag_val: str) -> int:
    """SIGKILL every same-UID process whose /proc/<pid>/environ contains tag_key=tag_val.

    Catches detached setsid() children (e.g., torchrun rank workers, inductor compile workers,
    stray debug scripts) that escape os.killpg(pgid, SIGKILL).
    """
    needle = f"{tag_key}={tag_val}".encode("utf-8")
    my_pid = os.getpid()
    my_uid = os.getuid() if hasattr(os, "getuid") else -1
    killed = 0
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return 0
    for _pass in range(3):
        pids: list[int] = []
        for entry in proc_root.iterdir():
            if not entry.name.isdigit():
                continue
            pid = int(entry.name)
            if pid == my_pid:
                continue
            try:
                if my_uid >= 0 and entry.stat().st_uid != my_uid:
                    continue
                env_bytes = (entry / "environ").read_bytes()
            except OSError:
                continue
            if needle in env_bytes.split(b"\x00"):
                pids.append(pid)
        if not pids:
            break
        for pid in pids:
            try:
                os.kill(pid, signal.SIGKILL)
                killed += 1
            except (ProcessLookupError, PermissionError):
                pass
        time.sleep(0.3)
    return killed


def evaluate_program_via_harness(
    eval_path: str | Path,
    program_path: str | Path,
    timeout_s: int = 240,
) -> dict[str, Any]:
    """Execute the standardized Shinka/PKB subprocess evaluator with killpg + env-tag sweep safety."""
    with tempfile.TemporaryDirectory(prefix="e1_sota_eval_") as td:
        rdir = Path(td) / "res"
        rdir.mkdir(parents=True, exist_ok=True)
        cmd = [PY_BIN, str(eval_path), "--program_path", str(program_path), "--results_dir", str(rdir)]
        env = dict(os.environ)
        env.setdefault("CUDA_VISIBLE_DEVICES", "0,1")
        eval_tag = f"kc_eval_{os.getpid()}_{uuid.uuid4().hex[:10]}"
        env["KC_EVAL_TAG"] = eval_tag
        try:
            proc = subprocess.Popen(
                cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, start_new_session=True,
            )
            pgid = proc.pid
            try:
                stdout, stderr = proc.communicate(timeout=timeout_s)
                rc = proc.returncode
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(pgid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    proc.wait(timeout=3)
                except Exception:
                    pass
                try:
                    os.killpg(pgid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                kill_tagged_descendants("KC_EVAL_TAG", eval_tag)
                try:
                    proc.wait(timeout=2)
                except Exception:
                    pass
                return {
                    "correct": False,
                    "combined_score": 0.0,
                    "feedback": f"TIMEOUT: exceeded {timeout_s}s evaluation budget (possible GPU/NCCL deadlock).",
                    "public": {},
                }
            finally:
                try:
                    os.killpg(pgid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                kill_tagged_descendants("KC_EVAL_TAG", eval_tag)

            cf = rdir / "correct.json"
            mf = rdir / "metrics.json"
            if cf.is_file() and mf.is_file():
                c_data = json.loads(cf.read_text(encoding="utf-8"))
                m_data = json.loads(mf.read_text(encoding="utf-8"))
                ok = bool(c_data.get("correct", False))
                sc = float(m_data.get("combined_score", 0.0)) if ok else 0.0
                return {
                    "correct": ok,
                    "combined_score": round(sc, 6),
                    "feedback": str(m_data.get("text_feedback") or c_data.get("error") or ""),
                    "public": m_data.get("public") or {},
                    "private": m_data.get("private") or {},
                }
            tail = (stderr or stdout or f"rc={rc}")[-1200:]
            return {
                "correct": False,
                "combined_score": 0.0,
                "feedback": f"CRASH (rc={rc}): {tail}",
                "public": {},
            }
        except Exception as exc:
            return {
                "correct": False,
                "combined_score": 0.0,
                "feedback": f"EVAL_ERROR: {type(exc).__name__}: {exc}",
                "public": {},
            }
