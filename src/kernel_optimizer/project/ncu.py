"""On-demand Nsight Compute (ncu) kernel microarchitecture collector + cuobjdump fallback.

Uses NCU's architecture-agnostic built-in sections (SpeedOfLight,
ComputeWorkloadAnalysis, MemoryWorkloadAnalysis, WarpStateStats) rather than
brittle single-GPU metric names, with strict launch-count bounds so profiling
top-K critical kernels or newly authored Triton/CUDA kernels takes seconds.
Gracefully degrades to static cuobjdump resource analysis when PMU access is
denied (ERR_NVGPUCTRPERM) or ncu is unavailable.
"""
from __future__ import annotations

import csv
import io
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any

from kernel_optimizer.project.nsys import pmu_counter_capability

DEFAULT_SECTIONS = (
    "SpeedOfLight",
    "ComputeWorkloadAnalysis",
    "MemoryWorkloadAnalysis",
    "WarpStateStats",
    "LaunchStatistics",
    "Occupancy",
)


def infer_top_kernel_regex(hardware_profile: dict[str, Any] | None) -> str | None:
    """Derive a safe demangled kernel regex for the #1 non-NCCL critical-path kernel."""
    if not isinstance(hardware_profile, dict):
        return None
    ranks = (hardware_profile.get("critical_path") or {}).get("ranks") or []
    best_name: str | None = None
    best_ms = -1.0
    for r in ranks:
        for tk in r.get("top_kernels") or []:
            name = str(tk.get("name") or "").strip()
            if not name or "nccl" in name.lower():
                continue
            ms = float(tk.get("total_ms") or 0.0)
            if ms > best_ms:
                best_ms = ms
                best_name = name
    if not best_name:
        return None
    # Strip parameter list and C++ template arguments, then keep the function/method symbol.
    base = best_name.split("(", 1)[0].split("<", 1)[0].strip()
    tokens = [tok for tok in base.split() if tok]
    if not tokens:
        return None
    symbol = tokens[-1].strip("*&")
    if len(symbol) < 4:
        return None
    return re.escape(symbol)


def command_prefix(tool: str, *, kernel_regex: str | None = None,
                   launch_count: int = 2, launch_skip: int = 0,
                   sections: tuple[str, ...] = DEFAULT_SECTIONS) -> list[str]:
    cmd = [
        tool,
        "--profile-from-start", "off",
        "--target-processes", "all",
        "--csv",
        "--log-file", "{output}/ncu-rank-{rank}.csv",
        "--launch-count", str(max(1, int(launch_count))),
    ]
    if int(launch_skip) > 0:
        cmd += ["--launch-skip", str(int(launch_skip))]
    if kernel_regex:
        cmd += ["--kernel-name-base", "demangled", "--kernel-name", f"regex:{kernel_regex}"]
    for sec in sections:
        cmd += ["--section", sec]
    return cmd


def capture(adapter, state, operation, synchronize) -> dict[str, Any]:
    """Run one warmed workload invocation inside cudaProfilerStart/Stop for NCU."""
    import torch
    adapter.reset(state)
    if callable(getattr(adapter, "before_run", None)):
        adapter.before_run(state)
    elif torch.distributed.is_initialized():
        torch.distributed.barrier()
    synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    try:
        operation()
        synchronize()
    finally:
        torch.cuda.cudart().cudaProfilerStop()
    return {"valid": True, "collector": "ncu_kernel",
            "capture_boundary": "single warmed invocation under cudaProfilerApi"}


def _to_float(raw: str | None) -> float | None:
    if raw is None:
        return None
    cleaned = raw.strip().replace(",", "")
    if not cleaned or cleaned.lower() in {"n/a", "nan", "inf", "-inf"}:
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def _duration_to_ms(value: float, unit: str) -> float:
    u = (unit or "").strip().lower()
    if u in {"ns", "nsecond"}:
        return value / 1e6
    if u in {"us", "usecond", "µs"}:
        return value / 1e3
    if u in {"s", "second"}:
        return value * 1e3
    return value


def _classify_bound(compute_sol: float | None, memory_sol: float | None) -> str:
    if compute_sol is None and memory_sol is None:
        return "unknown"
    c = compute_sol or 0.0
    m = memory_sol or 0.0
    if max(c, m) < 35.0:
        return "latency_or_stall_bound"
    if m - c >= 15.0:
        return "memory_bound"
    if c - m >= 15.0:
        return "compute_bound"
    return "balanced"


def parse_csv(text: str) -> dict[str, Any]:
    """Parse NCU --csv output into compact, unit-normalized per-kernel summaries."""
    if "ERR_NVGPUCTRPERM" in text:
        return {"status": "permission_denied", "source": "ncu",
                "reason": "ERR_NVGPUCTRPERM: GPU performance counters restricted by driver/host",
                "kernels": []}

    # Skip NCU banner lines (==PROF== / ==WARNING==) before the CSV header row.
    lines = [line for line in text.splitlines() if line.strip() and not line.lstrip().startswith("==")]
    header_idx = None
    for idx, line in enumerate(lines):
        if "Metric Name" in line and "Metric Value" in line:
            header_idx = idx
            break
    if header_idx is None:
        return {"status": "unavailable", "source": "ncu",
                "reason": "no NCU CSV metric header found in log", "kernels": []}

    reader = csv.DictReader(io.StringIO("\n".join(lines[header_idx:])))
    per_launch: dict[str, dict[str, Any]] = {}
    for row in reader:
        kid = str(row.get("ID") or "0")
        kname = (row.get("Kernel Name") or "unknown").strip()
        mname = (row.get("Metric Name") or "").strip()
        munit = (row.get("Metric Unit") or "").strip()
        mval = _to_float(row.get("Metric Value"))
        if mval is None:
            continue

        entry = per_launch.setdefault(kid, {
            "launch_id": kid,
            "kernel_name": kname,
            "grid": row.get("Grid Size"),
            "block": row.get("Block Size"),
            "duration_ms": None,
            "compute_sol_pct": None,
            "memory_sol_pct": None,
            "memory_throughput_gbps": None,
            "dram_throughput_pct": None,
            "l1_hit_pct": None,
            "l2_hit_pct": None,
            "ipc_active": None,
            "warp_cycles_per_issue": None,
            "achieved_occupancy_pct": None,
            "registers_per_thread": None,
            "shared_mem_kib": None,
            "_stalls": {},
        })

        low = mname.lower()
        unit_low = munit.lower()
        is_pct = "%" in unit_low
        if low == "duration":
            entry["duration_ms"] = round(_duration_to_ms(mval, munit), 5)
        elif "compute (sm) throughput" in low and is_pct:
            entry["compute_sol_pct"] = round(mval, 2)
        elif low == "memory throughput" and is_pct:
            entry["memory_sol_pct"] = round(mval, 2)
        elif low == "memory throughput" and "byte" in unit_low:
            entry["memory_throughput_gbps"] = round(mval / 1e9, 2)
        elif "dram throughput" in low and is_pct:
            entry["dram_throughput_pct"] = round(mval, 2)
        elif "l1/tex hit rate" in low and is_pct:
            entry["l1_hit_pct"] = round(mval, 2)
        elif "l2 hit rate" in low and is_pct:
            entry["l2_hit_pct"] = round(mval, 2)
        elif "executed ipc active" in low:
            entry["ipc_active"] = round(mval, 3)
        elif "warp cycles per issued instruction" in low:
            entry["warp_cycles_per_issue"] = round(mval, 2)
        elif "achieved occupancy" in low and is_pct:
            entry["achieved_occupancy_pct"] = round(mval, 2)
        elif "registers per thread" in low:
            entry["registers_per_thread"] = int(round(mval))
        elif "static shared memory per block" in low or "dynamic shared memory per block" in low:
            kib = mval / 1024.0 if "byte" in unit_low else mval
            entry["shared_mem_kib"] = round((entry["shared_mem_kib"] or 0.0) + kib, 3)
        elif low.startswith("stall "):
            entry["_stalls"][mname] = round(mval, 3)

    kernels = []
    for entry in per_launch.values():
        stalls = entry.pop("_stalls")
        top_stalls = [
            {"reason": k, "value": v}
            for k, v in sorted(stalls.items(), key=lambda kv: kv[1], reverse=True)[:3]
            if v > 0
        ]
        entry["top_warp_stalls"] = top_stalls
        entry["bound_classification"] = _classify_bound(entry["compute_sol_pct"], entry["memory_sol_pct"])
        kernels.append(entry)

    return {
        "status": "observed" if kernels else "unavailable",
        "source": "ncu",
        "reason": None if kernels else "no kernel metrics parsed from NCU CSV",
        "kernels": kernels,
    }


def static_cubin_fallback(cubin_paths: list[Path], *, tool: str | None = None,
                          pmu_reason: str | None = None) -> dict[str, Any]:
    """Zero-permission static fallback via cuobjdump -res-usage."""
    exe = tool or shutil.which("cuobjdump")
    if not exe or not cubin_paths:
        return {
            "status": "unavailable",
            "source": "static_cuobjdump_fallback",
            "reason": pmu_reason or "cuobjdump or compiled cubin artifacts unavailable",
            "kernels": [],
        }
    kernels = []
    for path in cubin_paths:
        if not Path(path).is_file():
            continue
        try:
            proc = subprocess.run([exe, "-res-usage", str(path)], capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.TimeoutExpired):
            continue
        if proc.returncode != 0:
            continue
        current = None
        for line in proc.stdout.splitlines():
            m_func = re.search(r"Function\s+(\S+)\s*:", line)
            if m_func:
                current = m_func.group(1)
                continue
            if current and "REG:" in line:
                regs = re.search(r"REG:(\d+)", line)
                smem = re.search(r"SHARED:(\d+)", line)
                local = re.search(r"LOCAL:(\d+)", line)
                kernels.append({
                    "kernel_name": current,
                    "registers_per_thread": int(regs.group(1)) if regs else None,
                    "shared_mem_kib": round(int(smem.group(1)) / 1024.0, 3) if smem else None,
                    "local_spill_bytes": int(local.group(1)) if local else 0,
                    "bound_classification": "static_capacity_only",
                    "top_warp_stalls": [],
                })
                current = None
    return {
        "status": "observed" if kernels else "unavailable",
        "source": "static_cuobjdump_fallback",
        "reason": pmu_reason or "dynamic PMU unavailable; static cuobjdump resource limits only",
        "kernels": kernels,
    }


def collect_rank_reports(run_directory: Path, ranks: list[int], *,
                         cuobjdump_tool: str | None = None) -> dict[str, Any]:
    """Collect and merge NCU CSV reports across ranks, with static fallback on PMU denial."""
    all_kernels: list[dict[str, Any]] = []
    permission_denied = False
    reasons = []
    for rank in ranks:
        csv_path = run_directory / f"ncu-rank-{rank}.csv"
        if not csv_path.is_file():
            reasons.append(f"rank {rank}: ncu CSV missing")
            continue
        parsed = parse_csv(csv_path.read_text(encoding="utf-8", errors="replace"))
        if parsed["status"] == "permission_denied":
            permission_denied = True
            reasons.append(parsed["reason"])
            continue
        if parsed["status"] == "observed":
            for k in parsed["kernels"]:
                all_kernels.append({"rank": rank, **k})
        elif parsed.get("reason"):
            reasons.append(f"rank {rank}: {parsed['reason']}")

    if all_kernels:
        return {"status": "observed", "source": "ncu", "kernels": all_kernels,
                "pmu_capability": pmu_counter_capability()}

    if permission_denied:
        cubins = list(run_directory.glob("*.cubin"))
        fb = static_cubin_fallback(cubins, tool=cuobjdump_tool, pmu_reason="; ".join(reasons))
        fb["pmu_status"] = "permission_denied"
        return fb

    return {"status": "unavailable", "source": "ncu",
            "reason": "; ".join(reasons) if reasons else "no NCU reports collected",
            "kernels": []}
