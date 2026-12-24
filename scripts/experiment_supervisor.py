#!/usr/bin/env python3
"""Zero-token server-side experiment supervisor & watchdog (v8).

Wraps any long-running KernelCompass experiment inside tmux on the GPU server.
Performs local health checks every 30s (0 LLM tokens!) and writes a compact
(<2 KB) terminal summary.json or alert.json plus a sentinel file ONLY when:
  1. The wrapped experiment finishes normally (STATUS_DONE), OR
  2. A hard fault is detected (STATUS_ALERT): non-zero exit, disk < 5 GiB,
     fatal auth/provider error, or sustained stall (no log/run_dir activity
     AND 0% GPU utilization for stall_timeout_s).

Pair with a single blocking SSH completion watcher + sparse 1-2h schedule
backstop so zero tokens are wasted polling healthy runs.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from typing import Any

FATAL_LOG_PATTERNS = (
    "ProviderModelNotFoundError",
    "Invalid API key",
    "invalid_api_key",
    "insufficient_quota",
    "HTTP 401",
    "status 401",
    "status 402",
)


def _gpu_max_util() -> float | None:
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10,
        )
        if proc.returncode != 0:
            return None
        vals = [float(line.strip()) for line in proc.stdout.splitlines() if line.strip()]
        return max(vals) if vals else None
    except Exception:
        return None


def _disk_free_gib(path: Path) -> float:
    usage = shutil.disk_usage(path)
    return round(usage.free / (1024**3), 2)


def _latest_mtime(paths: list[Path]) -> float:
    latest = 0.0
    for root in paths:
        if not root.exists():
            continue
        if root.is_file():
            try:
                latest = max(latest, root.stat().st_mtime)
            except OSError:
                pass
            continue
        for dirpath, _, filenames in os.walk(root):
            try:
                latest = max(latest, os.stat(dirpath).st_mtime)
            except OSError:
                pass
            for fn in filenames:
                try:
                    latest = max(latest, os.stat(os.path.join(dirpath, fn)).st_mtime)
                except OSError:
                    pass
    return latest


def _tail_lines(path: Path, n: int = 40) -> list[str]:
    if not path.is_file():
        return []
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        return lines[-n:]
    except OSError:
        return []


def _scan_fatal_pattern(log_path: Path) -> str | None:
    tail = "\n".join(_tail_lines(log_path, 80))
    for pat in FATAL_LOG_PATTERNS:
        if pat in tail:
            return pat
    return None


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def run_supervised(args: argparse.Namespace) -> int:
    status_dir = args.status_dir.resolve()
    status_dir.mkdir(parents=True, exist_ok=True)
    log_path = status_dir / "experiment.log"
    heartbeat_path = status_dir / "heartbeat.json"
    summary_path = status_dir / "summary.json"
    alert_path = status_dir / "alert.json"
    done_sentinel = status_dir / "STATUS_DONE"
    alert_sentinel = status_dir / "STATUS_ALERT"

    for old in (done_sentinel, alert_sentinel, summary_path, alert_path):
        if old.exists():
            old.unlink()

    started = time.time()
    watch_paths = [log_path]
    if args.run_dir:
        watch_paths.append(args.run_dir.resolve())
    opencode_wal = Path.home() / ".local" / "share" / "opencode" / "opencode.db-wal"
    opencode_db = Path.home() / ".local" / "share" / "opencode" / "opencode.db"
    if opencode_db.parent.exists():
        watch_paths.extend([opencode_wal, opencode_db])

    popen_kwargs: dict[str, Any] = {
        "stdout": None,
        "stderr": subprocess.STDOUT,
        "cwd": str(args.cwd) if args.cwd else None,
    }
    if os.name != "nt":
        popen_kwargs["start_new_session"] = True

    with log_path.open("wb") as log_file:
        popen_kwargs["stdout"] = log_file
        proc = subprocess.Popen(args.cmd, **popen_kwargs)

        last_activity = started
        zero_gpu_since: float | None = None
        alert_reason: str | None = None

        while True:
            rc = proc.poll()
            now = time.time()
            mtime = _latest_mtime(watch_paths)
            if mtime > last_activity:
                last_activity = mtime
            gpu_util = _gpu_max_util()
            if gpu_util is not None and gpu_util > 1.0:
                zero_gpu_since = None
                last_activity = max(last_activity, now)
            elif zero_gpu_since is None:
                zero_gpu_since = now

            free_gib = _disk_free_gib(status_dir)
            _write_json(heartbeat_path, {
                "pid": proc.pid,
                "running": rc is None,
                "elapsed_s": round(now - started, 1),
                "idle_s": round(now - last_activity, 1),
                "gpu_max_util_pct": gpu_util,
                "disk_free_gib": free_gib,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)),
            })

            if rc is not None:
                break

            if free_gib < args.min_disk_gib:
                alert_reason = f"low_disk_space: {free_gib} GiB < {args.min_disk_gib} GiB"
            else:
                fatal = _scan_fatal_pattern(log_path)
                if fatal:
                    alert_reason = f"fatal_log_pattern: {fatal}"
                elif (now - last_activity) >= args.stall_timeout_s and (
                    zero_gpu_since is None or (now - zero_gpu_since) >= min(args.stall_timeout_s, 600)
                ):
                    alert_reason = f"stalled_no_activity_for_{int(now - last_activity)}s"

            if alert_reason:
                try:
                    if os.name != "nt":
                        os.killpg(proc.pid, signal.SIGTERM)
                    else:
                        proc.terminate()
                    proc.wait(timeout=15)
                except Exception:
                    try:
                        if os.name != "nt":
                            os.killpg(proc.pid, signal.SIGKILL)
                        else:
                            proc.kill()
                    except Exception:
                        pass
                break

            time.sleep(args.poll_interval_s)

    elapsed_s = round(time.time() - started, 1)
    rc = proc.returncode

    agent_summary = None
    if args.run_dir and args.run_dir.exists():
        try:
            from kernel_optimizer.project.agent_metrics import summarize_run
            agent_summary = summarize_run(args.run_dir)
        except Exception as exc:
            agent_summary = {"error": f"{type(exc).__name__}: {exc}"}

    if alert_reason or rc != 0:
        payload = {
            "status": "alert",
            "reason": alert_reason or f"nonzero_exit_code:{rc}",
            "returncode": rc,
            "elapsed_s": elapsed_s,
            "disk_free_gib": _disk_free_gib(status_dir),
            "gpu_max_util_pct": _gpu_max_util(),
            "agent_metrics": agent_summary,
            "log_tail": _tail_lines(log_path, 40),
        }
        _write_json(alert_path, payload)
        alert_sentinel.write_text(payload["reason"] + "\n", encoding="utf-8")
        return rc if rc else 2

    payload = {
        "status": "done",
        "returncode": 0,
        "elapsed_s": elapsed_s,
        "disk_free_gib": _disk_free_gib(status_dir),
        "agent_metrics": agent_summary,
        "log_tail": _tail_lines(log_path, 20),
    }
    _write_json(summary_path, payload)
    done_sentinel.write_text("ok\n", encoding="utf-8")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--status-dir", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--cwd", type=Path, default=None)
    parser.add_argument("--poll-interval-s", type=float, default=30.0)
    parser.add_argument("--stall-timeout-s", type=float, default=2400.0)
    parser.add_argument("--min-disk-gib", type=float, default=5.0)
    parser.add_argument("cmd", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.cmd and args.cmd[0] == "--":
        args.cmd = args.cmd[1:]
    if not args.cmd:
        parser.error("supply command after --")
    return run_supervised(args)


if __name__ == "__main__":
    raise SystemExit(main())
