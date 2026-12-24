"""Optional Nsight Systems collector. Clean timing and Torch profiling stay separate.

Supports both legacy module-NVTX capture (module_nvtx_hooks=True) and v8 Pass-2
zero-Python-hook hardware capture (module_nvtx_hooks=False) with auto-probed
high-frequency GPU metrics (10 kHz when PMU access is permitted).
"""
from __future__ import annotations

from pathlib import Path
import re
import sqlite3
import subprocess

from kernel_optimizer.runtime.execution import write_json


def pmu_counter_capability() -> dict:
    """Dynamically probe host GPU PMU profiling permission without host hardcoding."""
    params = Path("/proc/driver/nvidia/params")
    if params.is_file():
        try:
            text = params.read_text(encoding="utf-8", errors="replace")
            match = re.search(r"RmProfilingAdminOnly:\s*(\d+)", text)
            if match:
                admin_only = int(match.group(1))
                if admin_only == 0:
                    return {"status": "available", "rm_profiling_admin_only": 0,
                            "evidence": str(params)}
                return {"status": "permission_denied", "rm_profiling_admin_only": admin_only,
                        "reason": "RmProfilingAdminOnly != 0 restricts non-root GPU PMU counters",
                        "evidence": str(params)}
        except OSError as exc:
            return {"status": "unknown", "reason": f"{type(exc).__name__}: {exc}"}
    return {"status": "unknown", "reason": "/proc/driver/nvidia/params unavailable on this OS/container"}


def command_prefix(tool, *, counters=False, gpu_metrics_frequency=10000):
    result = subprocess.run([tool, "profile", "--help"], capture_output=True, text=True, timeout=20)
    if result.returncode or "--capture-range" not in result.stdout:
        raise ValueError("installed Nsys does not expose the required capture-range interface")
    command = [tool, "profile", "--sample=none", "--cpuctxsw=none", "--trace=cuda,nvtx",
        "--capture-range=cudaProfilerApi", "--capture-range-end=stop", "--wait=all",
        "--output={output}/nsys-rank-{rank}"]
    if "--cuda-graph-trace" in result.stdout:
        command.append("--cuda-graph-trace=node")
    enable_counters = False
    if counters == "auto":
        cap = pmu_counter_capability()
        enable_counters = cap["status"] != "permission_denied" and "--gpu-metrics-devices" in result.stdout
    elif counters:
        if "--gpu-metrics-devices" not in result.stdout:
            raise ValueError("installed Nsys does not support GPU metric collection")
        enable_counters = True
    if enable_counters:
        freq = int(gpu_metrics_frequency)
        if freq < 100 or freq > 200000:
            raise ValueError(f"gpu_metrics_frequency out of valid range: {freq}")
        command += ["--gpu-metrics-devices=all", f"--gpu-metrics-frequency={freq}"]
    return command


def capture(adapter, state, operation, synchronize, *, module_nvtx_hooks=True):
    """Capture one clean workload window under cudaProfilerApi.

    When module_nvtx_hooks=False (v8 Pass-2 zero-hook mode), no per-submodule
    Python forward hooks are registered; only outer project and explicit adapter
    phase NVTX ranges are emitted, eliminating Python dispatch distortion.
    """
    import torch
    from kernel_optimizer.project.discovery import nvtx_phases
    handles = []
    if module_nvtx_hooks:
        for root, model in adapter.models(state).items():
            for path, module in model.named_modules():
                name = root+("."+path if path else "")
                def before(module, args, name=name):
                    torch.cuda.nvtx.range_push("opop.module:"+name)
                def after(module, args, result):
                    torch.cuda.nvtx.range_pop()
                handles.append(module.register_forward_pre_hook(before))
                handles.append(module.register_forward_hook(after, always_call=True))
    try:
        adapter.reset(state)
        if callable(getattr(adapter, "before_run", None)):
            adapter.before_run(state)
        elif torch.distributed.is_initialized():
            torch.distributed.barrier()
        synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        try:
            # Re-synchronize ranks inside profiler window so cudaProfilerStart latency
            # does not create synthetic wait skew on the first collective.
            if torch.distributed.is_initialized():
                torch.distributed.barrier()
            with nvtx_phases(enabled=True):
                with torch.cuda.nvtx.range("opop.project"):
                    operation(); synchronize()
        finally:
            torch.cuda.cudart().cudaProfilerStop()
    finally:
        for handle in handles:
            handle.remove()
    return {"valid": True, "collector": "nsys",
            "module_nvtx_hooks": bool(module_nvtx_hooks),
            "capture_boundary": "complete workload after reset and warmup"
                                + (" (zero per-module Python hooks)" if not module_nvtx_hooks else "")}


def normalize(path):
    path = Path(path)
    with sqlite3.connect(path.resolve().as_uri()+"?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "CUPTI_ACTIVITY_KIND_KERNEL" not in tables:
            return {"status": "unavailable", "reason": "no CUDA kernel table in exported trace", "evidence": str(path)}
        columns = {row[1] for row in db.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_KERNEL)")}
        if not {"start", "end", "demangledName", "deviceId", "streamId"} <= columns or "StringIds" not in tables:
            return {"status": "unavailable", "reason": "unsupported Nsys SQLite kernel schema", "evidence": str(path)}
        rows = [dict(row) for row in db.execute("SELECT k.*, s.value AS name FROM CUPTI_ACTIVITY_KIND_KERNEL k LEFT JOIN StringIds s ON k.demangledName=s.id")]
        communication = [r for r in rows if "nccl" in (r["name"] or "").lower()]
        memcpy = []
        if "CUPTI_ACTIVITY_KIND_MEMCPY" in tables:
            memcpy = [dict(row) for row in db.execute("SELECT * FROM CUPTI_ACTIVITY_KIND_MEMCPY")]
        nvtx_events = []
        if "NVTX_EVENTS" in tables:
            nvtx_cols = {row[1] for row in db.execute("PRAGMA table_info(NVTX_EVENTS)")}
            if {"start", "end"} <= nvtx_cols:
                if "textId" in nvtx_cols and "text" in nvtx_cols:
                    query = ("SELECT n.start, n.end, COALESCE(n.text, s.value) AS text, n.eventType "
                             "FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId=s.id "
                             "WHERE n.start IS NOT NULL AND n.end IS NOT NULL")
                elif "text" in nvtx_cols:
                    query = ("SELECT start, end, text, eventType FROM NVTX_EVENTS "
                             "WHERE start IS NOT NULL AND end IS NOT NULL")
                else:
                    query = None
                if query:
                    nvtx_events = [dict(row) for row in db.execute(query)]
        synchronizations = []
        if "CUPTI_ACTIVITY_KIND_SYNCHRONIZATION" in tables:
            sync_cols = {row[1] for row in db.execute("PRAGMA table_info(CUPTI_ACTIVITY_KIND_SYNCHRONIZATION)")}
            if {"start", "end"} <= sync_cols:
                synchronizations = [dict(row) for row in db.execute("SELECT * FROM CUPTI_ACTIVITY_KIND_SYNCHRONIZATION")]
        metric_tables = sorted(table for table in tables if "GPU_METRICS" in table)
        gpu_metrics_rows = 0
        if "GPU_METRICS" in tables:
            gpu_metrics_rows = int(db.execute("SELECT COUNT(*) FROM GPU_METRICS").fetchone()[0])
        has_gpu_metrics = gpu_metrics_rows > 0
        return {"status": "observed", "evidence": str(path), "sqlite_path": str(path),
            "cuda_kernels": len(rows),
            "nccl_kernels": len(communication), "nccl_kernel_sum_ms": sum(row["end"]-row["start"] for row in communication)/1e6,
            "kernels": rows, "memcpy": memcpy,
            "nvtx_events": nvtx_events, "synchronizations": synchronizations,
            "gpu_metric_tables": metric_tables, "gpu_metrics_rows": gpu_metrics_rows,
            "hardware_traffic_status": "gpu_metrics_sqlite_available" if has_gpu_metrics else "unknown",
            "hardware_traffic_reason": (
                "High-frequency GPU_METRICS hardware samples captured in SQLite; align via hardware_profile"
                if has_gpu_metrics else
                "Memcpy sizes and NCCL logical payload are not PCIe/NVLink traffic counters"),
            "scope": "separate Nsys run; nanosecond SQLite timestamps, no cross-run or cross-rank timestamp subtraction"}


def export(tool, run_directory, ranks):
    result = []
    for rank in ranks:
        report = run_directory/f"nsys-rank-{rank}.nsys-rep"
        database = run_directory/f"nsys-rank-{rank}.sqlite"
        if not report.exists():
            result.append({"status": "unavailable", "reason": "Nsys report missing", "rank": rank})
            continue
        command = [tool, "export", "--type=sqlite", "--output", str(database), str(report)]
        process = subprocess.run(command, capture_output=True, text=True, timeout=120)
        (run_directory/f"nsys-export-{rank}.log").write_text(process.stdout+process.stderr)
        row = normalize(database) if process.returncode == 0 and database.exists() else {
            "status": "unavailable", "reason": "Nsys export failed", "returncode": process.returncode}
        row["rank"] = rank; result.append(row)
    write_json(run_directory/"nsys-normalized.json", result)
    return result
