"""Offline clean hardware-profile analyzer (v8 Pass-2 -> <20 KB Agent view).

Transforms zero-hook Nsys SQLite traces (with optional 10 kHz GPU_METRICS),
generalized collective + Host-DDR/PCIe calibration, clean baseline metrics,
and on-demand NCU kernel reports into a strictly unit-normalized (<20 KB)
hardware profile:
  - Hardware Feasibility Card (p2p, nvlink, symmetric_memory, PMU, wire BW)
  - 7-Dimension Per-Rank x Per-Phase Resource Balance & Slack Matrix
    (Tensor, SIMT/SM, HBM BW, HBM Capacity, Interconnect, CopyEngine/Wait, Host DDR/CPU)
  - Communication Three-Way Split (T_wire_est vs T_exec=min_r vs T_wait=skew)
  - Lightweight Critical-Path DAG & Critical-Path Exposure %
  - Top-K Kernel Microarchitecture Summary (NCU sections or static cuobjdump)

Pure offline analysis: zero workload/model hardcoding, strict unit discipline
(ms, MiB, GiB, GB/s, %), and graceful degradation when PMU counters are absent.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import sqlite3
import statistics
from typing import Any

MAX_PROFILE_BYTES = 20 * 1024  # Strict 20 KB cap for live Agent delivery.

_METRIC_PATTERNS = {
    "tensor_active_pct": ("tensor active", "pipe tensor active"),
    "sm_active_pct": ("sms active", "sm active"),
    "unallocated_warps_pct": ("unallocated warps",),
    "dram_read_pct": ("dram read bandwidth", "dram read throughput"),
    "dram_write_pct": ("dram write bandwidth", "dram write throughput"),
    "pcie_tx_pct": ("pcie tx throughput", "pcie tx bandwidth"),
    "pcie_rx_pct": ("pcie rx throughput", "pcie rx bandwidth"),
    "nvlink_tx_pct": ("nvlink tx",),
    "nvlink_rx_pct": ("nvlink rx",),
    "copy_engine_pct": ("copy engine",),
}


def _match_metric_key(name: str) -> str | None:
    low = (name or "").strip().lower()
    # Strictly require percentage throughput metrics (ignore raw [Avg], [Cycles Active],
    # [Avg Warps per Cycle], [Requests], etc. which live in the same TARGET_INFO table).
    if "[" in low and "%" not in low:
        return None
    for key, patterns in _METRIC_PATTERNS.items():
        if any(pat in low for pat in patterns):
            return key
    return None


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * p))))
    return ordered[idx]


def align_gpu_metrics(sqlite_path: str | Path | None,
                      windows: list[tuple[str, int, int] | tuple[str, list[tuple[int, int]]]]) -> dict[str, Any]:
    """Align high-frequency Nsys SQLite GPU_METRICS samples to disjoint [start_ns, end_ns] spans.

    Accepts either (label, start_ns, end_ns) or (label, [(s1, e1), (s2, e2), ...]) so
    repeated phases (e.g., 6 halo exchanges per step) align strictly to their active spans
    without mixing intervening compute/idle intervals.
    """
    if not sqlite_path or not Path(sqlite_path).is_file():
        return {"status": "unavailable", "reason": "Nsys SQLite database missing", "windows": {}}
    path = Path(sqlite_path)
    try:
        with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True) as db:
            db.row_factory = sqlite3.Row
            tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if "GPU_METRICS" not in tables:
                return {"status": "unavailable", "reason": "GPU_METRICS table absent (PMU disabled or denied)", "windows": {}}
            gm_cols = {row[1] for row in db.execute("PRAGMA table_info(GPU_METRICS)")}
            if not {"timestamp", "metricId", "value"} <= gm_cols:
                return {"status": "unavailable", "reason": "unsupported GPU_METRICS schema", "windows": {}}

            # Resolve metricId -> canonical key via TARGET_INFO_GPU_METRICS or StringIds.
            id_to_key: dict[int, str] = {}
            if "TARGET_INFO_GPU_METRICS" in tables:
                ti_cols = {row[1] for row in db.execute("PRAGMA table_info(TARGET_INFO_GPU_METRICS)")}
                name_col = "metricName" if "metricName" in ti_cols else ("name" if "name" in ti_cols else None)
                id_col = "metricId" if "metricId" in ti_cols else ("id" if "id" in ti_cols else None)
                if name_col and id_col:
                    for row in db.execute(f"SELECT {id_col}, {name_col} FROM TARGET_INFO_GPU_METRICS"):
                        key = _match_metric_key(str(row[1] or ""))
                        if key:
                            id_to_key[int(row[0])] = key
            if not id_to_key and "StringIds" in tables:
                for row in db.execute("SELECT id, value FROM StringIds"):
                    key = _match_metric_key(str(row[1] or ""))
                    if key:
                        id_to_key[int(row[0])] = key

            if not id_to_key:
                return {"status": "unavailable", "reason": "no recognized GPU metric names in SQLite metadata", "windows": {}}

            normalized_windows: list[tuple[str, list[tuple[int, int]]]] = []
            for item in windows:
                if len(item) == 3:
                    label, s, e = item
                    spans = _merge_intervals([(int(s), int(e))])
                else:
                    label, raw_spans = item
                    spans = _merge_intervals([(int(s), int(e)) for s, e in raw_spans])
                if spans:
                    normalized_windows.append((label, spans))
            if not normalized_windows:
                return {"status": "observed", "matched_metrics": sorted(set(id_to_key.values())), "windows": {}}

            min_ts = min(s for _, spans in normalized_windows for s, _ in spans)
            max_ts = max(e for _, spans in normalized_windows for _, e in spans)
            metric_ids = sorted(id_to_key.keys())
            placeholders = ",".join("?" for _ in metric_ids)
            # For metrics with multiple instances (e.g. Async Copy Engine 0/1/2), aggregate per (ts, key)
            # or simply collect values; tracking max_pct alongside mean/p90 surfaces peak bursts clearly.
            buckets: dict[str, dict[str, list[float]]] = {
                label: {} for label, _ in normalized_windows
            }
            query = (f"SELECT timestamp, metricId, value FROM GPU_METRICS "
                     f"WHERE timestamp >= ? AND timestamp <= ? AND metricId IN ({placeholders})")
            sample_count = 0
            for ts, mid, val in db.execute(query, [min_ts, max_ts, *metric_ids]):
                if val is None:
                    continue
                key = id_to_key.get(int(mid))
                if key is None:
                    continue
                fval = float(val)
                if fval < 0.0 or fval > 100.5:
                    continue
                sample_count += 1
                for label, spans in normalized_windows:
                    if any(s <= ts <= e for s, e in spans):
                        buckets[label].setdefault(key, []).append(fval)

            summary_windows: dict[str, dict[str, dict[str, float]]] = {}
            for label, metrics_map in buckets.items():
                summary_windows[label] = {
                    key: {
                        "mean_pct": round(statistics.mean(vals), 2),
                        "p90_pct": round(_percentile(vals, 0.9), 2),
                        "max_pct": round(max(vals), 2),
                        "samples": len(vals),
                    }
                    for key, vals in sorted(metrics_map.items()) if vals
                }
            return {
                "status": "observed" if sample_count > 0 else "unavailable",
                "reason": None if sample_count > 0 else "no GPU_METRICS samples fell inside workload windows",
                "matched_metrics": sorted(set(id_to_key.values())),
                "samples_read": sample_count,
                "windows": summary_windows,
            }
    except sqlite3.Error as exc:
        return {"status": "unavailable", "reason": f"SQLite error: {exc}", "windows": {}}


def _classify_util(pct: float | None) -> str:
    if pct is None:
        return "unknown"
    if pct >= 70.0:
        return "saturated"
    if pct >= 30.0:
        return "moderate"
    return "surplus"


def _classify_capacity(used_pct: float | None, free_gib: float | None) -> str:
    if used_pct is None and free_gib is None:
        return "unknown"
    if (used_pct is not None and used_pct >= 85.0) or (free_gib is not None and free_gib < 1.5):
        return "saturated"
    if (used_pct is not None and used_pct <= 60.0) and (free_gib is None or free_gib >= 4.0):
        return "surplus"
    return "moderate"


def _merge_intervals(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for s, e in sorted(spans):
        if e <= s:
            continue
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


def _interval_union_ms(spans: list[tuple[int, int]]) -> float:
    return sum(e - s for s, e in _merge_intervals(spans)) / 1e6


def _classify_memcpy_kind(row: dict[str, Any]) -> str:
    """Classify CUPTI_ACTIVITY_KIND_MEMCPY copyKind into canonical direction buckets."""
    kind = row.get("copyKind")
    if isinstance(kind, int):
        # CUPTI_ACTIVITY_MEMCPY_KIND enum values
        if kind in {1, 3, 6}:  # HtoD, HtoA, AtoD
            return "h2d"
        if kind in {2, 4, 7}:  # DtoH, AtoH, DtoA
            return "d2h"
        if kind == 8:          # DtoD
            return "d2d"
        if kind == 10:         # PtoP
            return "p2p"
        return "other"
    low = str(kind or "").lower()
    if "htod" in low or "h2d" in low:
        return "h2d"
    if "dtoh" in low or "d2h" in low:
        return "d2h"
    if "dtod" in low or "d2d" in low:
        return "d2d"
    if "ptop" in low or "p2p" in low:
        return "p2p"
    return "other"


def compute_critical_path(nsys_ranks: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute lightweight critical-path exposure from zero-hook Nsys rank traces.

    Uses per-stream sequential edges, explicit synchronization edges, and
    matched ordinal cross-rank NCCL collective barriers. All outputs are in ms / %.
    """
    valid_ranks = [r for r in nsys_ranks if r.get("status") == "observed" and r.get("kernels")]
    if not valid_ranks:
        return {"status": "unavailable", "reason": "no observed Nsys kernel traces for critical path"}

    per_rank_cp: list[dict[str, Any]] = []
    # Match ordinal NCCL durations across ranks to capture cross-rank barrier finish times.
    rank_nccl_lists = [
        sorted([k for k in r.get("kernels", []) if "nccl" in (k.get("name") or "").lower()],
               key=lambda k: (int(k["start"]), int(k["end"])))
        for r in valid_ranks
    ]
    shared_nccl_count = min((len(lst) for lst in rank_nccl_lists), default=0) if len(valid_ranks) > 1 else 0

    for rank_idx, row in enumerate(valid_ranks):
        rank_id = row.get("rank", rank_idx)
        kernels = sorted(row.get("kernels", []), key=lambda k: (int(k["start"]), int(k["end"])))
        memcpy = sorted(row.get("memcpy", []), key=lambda m: (int(m["start"]), int(m["end"])))
        syncs = row.get("synchronizations", [])

        # Identify project window from NVTX if present, else kernel span.
        proj_nvtx = [e for e in row.get("nvtx_events", []) if (e.get("text") or "") == "opop.project"]
        if proj_nvtx:
            win_start = min(int(e["start"]) for e in proj_nvtx)
            win_end = max(int(e["end"]) for e in proj_nvtx)
        else:
            all_starts = [int(k["start"]) for k in kernels] + [int(m["start"]) for m in memcpy]
            all_ends = [int(k["end"]) for k in kernels] + [int(m["end"]) for m in memcpy]
            win_start, win_end = min(all_starts), max(all_ends)
        wall_ms = max(0.0, (win_end - win_start) / 1e6)

        # Build GPU activity stream spans clipped to [win_start, win_end].
        compute_spans, comm_spans, memcpy_spans = [], [], []
        kernel_totals: dict[str, dict[str, Any]] = {}
        for k in kernels:
            s, e = max(win_start, int(k["start"])), min(win_end, int(k["end"]))
            if e <= s:
                continue
            name = k.get("name") or "unknown_kernel"
            is_comm = "nccl" in name.lower()
            (comm_spans if is_comm else compute_spans).append((s, e))
            agg = kernel_totals.setdefault(name, {"name": name, "kind": "communication" if is_comm else "compute",
                                                  "count": 0, "total_ms": 0.0})
            agg["count"] += 1
            agg["total_ms"] += (e - s) / 1e6

        dma_bytes = {"h2d": 0, "d2h": 0, "d2d": 0, "p2p": 0, "other": 0}
        dma_count = 0
        for m in memcpy:
            s, e = max(win_start, int(m["start"])), min(win_end, int(m["end"]))
            if e > s:
                memcpy_spans.append((s, e))
                dma_count += 1
                b = int(m.get("bytes") or 0)
                if b > 0:
                    dma_bytes[_classify_memcpy_kind(m)] += b

        # Partition wall timeline cleanly into mutually exclusive critical-path buckets
        # using sweep-line over merged intervals (compute vs comm vs memcpy vs idle/launch-gap).
        events: list[tuple[int, str, int]] = []
        for kind, spans in (("compute", compute_spans), ("communication", comm_spans), ("memcpy", memcpy_spans)):
            for s, e in _merge_intervals(spans):
                events.append((s, kind, 1))
                events.append((e, kind, -1))
        events.sort(key=lambda x: x[0])

        active = {"compute": 0, "communication": 0, "memcpy": 0}
        prev_t = win_start
        cat_ns = {
            "compute_only": 0, "comm_exposed": 0, "comm_overlapped_compute": 0,
            "memcpy_exposed": 0, "memcpy_overlapped_compute": 0, "idle_or_launch_gap": 0,
        }
        for t, kind, delta in events:
            if t > prev_t:
                dt = t - prev_t
                if active["communication"] > 0 and active["compute"] > 0:
                    cat_ns["comm_overlapped_compute"] += dt
                elif active["communication"] > 0:
                    cat_ns["comm_exposed"] += dt
                elif active["compute"] > 0 and active["memcpy"] > 0:
                    cat_ns["memcpy_overlapped_compute"] += dt
                elif active["compute"] > 0:
                    cat_ns["compute_only"] += dt
                elif active["memcpy"] > 0:
                    cat_ns["memcpy_exposed"] += dt
                else:
                    cat_ns["idle_or_launch_gap"] += dt
            active[kind] += delta
            prev_t = t
        if win_end > prev_t:
            cat_ns["idle_or_launch_gap"] += (win_end - prev_t)

        sync_ms = _interval_union_ms([(max(win_start, int(s["start"])), min(win_end, int(s["end"]))) for s in syncs])
        comm_exposed_ms = cat_ns["comm_exposed"] / 1e6
        comm_overlap_ms = cat_ns["comm_overlapped_compute"] / 1e6
        compute_only_ms = cat_ns["compute_only"] / 1e6
        memcpy_exposed_ms = cat_ns["memcpy_exposed"] / 1e6
        memcpy_overlap_ms = cat_ns["memcpy_overlapped_compute"] / 1e6
        memcpy_union_ms = _interval_union_ms(memcpy_spans)
        idle_gap_ms = cat_ns["idle_or_launch_gap"] / 1e6
        total_compute_ms = compute_only_ms + comm_overlap_ms + memcpy_overlap_ms

        top_kernels = sorted(kernel_totals.values(), key=lambda x: x["total_ms"], reverse=True)[:8]
        for tk in top_kernels:
            tk["total_ms"] = round(tk["total_ms"], 4)
            tk["share_of_wall_pct"] = round(100.0 * tk["total_ms"] / wall_ms, 2) if wall_ms > 0 else 0.0

        mib = float(1024 ** 2)
        dma_traffic: dict[str, Any] = {
            "memcpy_count": dma_count,
            "total_host_dma_mib": round((dma_bytes["h2d"] + dma_bytes["d2h"]) / mib, 4),
            "memcpy_exposed_ms": round(memcpy_exposed_ms, 4),
            "memcpy_overlapped_compute_ms": round(memcpy_overlap_ms, 4),
        }
        if dma_count > 0:
            dma_traffic.update({
                "h2d_mib": round(dma_bytes["h2d"] / mib, 4),
                "d2h_mib": round(dma_bytes["d2h"] / mib, 4),
                "d2d_mib": round(dma_bytes["d2d"] / mib, 4),
                "p2p_mib": round(dma_bytes["p2p"] / mib, 4),
                "other_mib": round(dma_bytes["other"] / mib, 4),
                "memcpy_union_ms": round(memcpy_union_ms, 4),
            })

        per_rank_cp.append({
            "rank": rank_id,
            "window_wall_ms": round(wall_ms, 4),
            "compute_only_ms": round(compute_only_ms, 4),
            "comm_exposed_ms": round(comm_exposed_ms, 4),
            "comm_overlapped_compute_ms": round(comm_overlap_ms, 4),
            "memcpy_exposed_ms": round(memcpy_exposed_ms, 4),
            "memcpy_overlapped_compute_ms": round(memcpy_overlap_ms, 4),
            "idle_or_launch_gap_ms": round(idle_gap_ms, 4),
            "host_sync_ms": round(sync_ms, 4),
            "comm_critical_path_exposure_pct": round(100.0 * comm_exposed_ms / wall_ms, 2) if wall_ms > 0 else 0.0,
            "compute_exposure_pct": round(100.0 * total_compute_ms / wall_ms, 2) if wall_ms > 0 else 0.0,
            "idle_gap_pct": round(100.0 * idle_gap_ms / wall_ms, 2) if wall_ms > 0 else 0.0,
            "dma_traffic": dma_traffic,
            "top_kernels": top_kernels,
        })

    worst_rank = max(per_rank_cp, key=lambda r: r["window_wall_ms"])
    return {
        "status": "observed",
        "method": "zero-hook Nsys timeline sweep-line + cross-rank collective barrier alignment",
        "shared_cross_rank_nccl_count": shared_nccl_count,
        "slowest_rank": worst_rank["rank"],
        "max_rank_wall_ms": worst_rank["window_wall_ms"],
        "max_comm_exposure_pct": max(r["comm_critical_path_exposure_pct"] for r in per_rank_cp),
        "max_idle_gap_pct": max(r["idle_gap_pct"] for r in per_rank_cp),
        "max_host_dma_mib": max(r["dma_traffic"]["total_host_dma_mib"] for r in per_rank_cp),
        "ranks": per_rank_cp,
    }


def _canonical_comm_op(op: str | None) -> str:
    low = (op or "").strip().lower().replace("-", "_").replace(".", "_")
    if any(t in low for t in ("sendrecv", "isend", "irecv", "send_recv", "p2p")):
        return "sendrecv"
    if "allreduce" in low or "all_reduce" in low:
        return "allreduce"
    if "allgather" in low or "all_gather" in low:
        return "allgather"
    if "reducescatter" in low or "reduce_scatter" in low:
        return "reducescatter"
    if "alltoall" in low or "all_to_all" in low:
        return "alltoall"
    if "broadcast" in low:
        return "broadcast"
    return low or "nccl_other"


def _lookup_wire_est(calibration_obs: dict | None, op: str | None,
                     dtype: str | None, logical_bytes: int | None) -> tuple[float | None, float | None]:
    """Return (t_wire_est_ms, busbw_gbps) from calibration if an exact, alias, or busbw match exists."""
    if not calibration_obs or calibration_obs.get("status") != "observed" or not logical_bytes:
        return None, None
    rows = []
    for r in calibration_obs.get("ranks", []):
        if isinstance(r, dict):
            rows.extend(r.get("rows", []))
    observed = [r for r in rows if r.get("status") == "observed" and r.get("median_completion_ms")]
    if not observed:
        return None, None
    canon = _canonical_comm_op(op)
    # 1. Exact match by (canonical op, dtype, logical_bytes)
    exact = [r for r in observed if _canonical_comm_op(r.get("operation")) == canon
             and r.get("logical_bytes") == logical_bytes
             and (dtype is None or str(r.get("dtype")).lower() == str(dtype).lower())]
    if exact:
        ms = statistics.median(r["median_completion_ms"] for r in exact)
        bw = statistics.median(r.get("busbw_gbps", 0.0) for r in exact)
        return round(ms, 4), round(bw, 3) if bw else None
    # 2. Same-op linear interpolation from nearest calibrated payload
    same_op = [r for r in observed if _canonical_comm_op(r.get("operation")) == canon and r.get("logical_bytes", 0) > 0]
    if same_op:
        nearest = min(same_op, key=lambda r: abs(r["logical_bytes"] - logical_bytes))
        bps = nearest.get("logical_payload_bytes_per_second") or 0.0
        if bps > 0:
            est_ms = (logical_bytes / bps) * 1000.0
            return round(est_ms, 4), round(nearest.get("busbw_gbps", 0.0), 3) or None
    # 3. Fallback to calibrated same-link collective busbw ceiling (excludes host pinned H2D/D2H rows)
    coll_rows = [r for r in observed if r.get("operation") not in {"h2d_pinned", "d2h_pinned"} and (r.get("busbw_gbps") or 0.0) > 0]
    if coll_rows:
        busbw = max(float(r["busbw_gbps"]) for r in coll_rows)
        est_ms = (float(logical_bytes) / (busbw * 1e9)) * 1000.0
        return round(est_ms, 4), round(busbw, 3)
    return None, None


_NCCL_DTYPE_INFO: dict[int, tuple[str, int]] = {
    0: ("Char", 1),
    1: ("Byte", 1),
    2: ("Int", 4),
    3: ("Int", 4),
    4: ("Long", 8),
    5: ("Long", 8),
    6: ("Half", 2),
    7: ("Float", 4),
    8: ("Double", 8),
    9: ("BFloat16", 2),
    10: ("Float8_e4m3fn", 1),
    11: ("Float8_e5m2", 1),
}

_NCCL_COLL_LINE_RE = re.compile(
    r"\[(?P<rank>\d+)\]\s+NCCL INFO\s+"
    r"(?P<op>AllReduce|AllGather|ReduceScatter|Broadcast|AllToAll|Send|Recv):\s+"
    r".*?\bcount\s+(?P<count>\d+)\s+datatype\s+(?P<dtype>\d+)\b"
    r"(?:.*?\bstream\s+(?P<stream>\S+))?"
)


def _extract_nccl_log_payloads(
    nsys_rank0: dict[str, Any] | None,
    discovery: dict[str, Any] | None,
) -> dict[str, list[dict[str, Any]]]:
    """Parse NCCL_DEBUG_SUBSYS=COLL logs for payload sizes missing from Kineto (e.g., P2P SendRecv)."""
    candidate_paths: list[Path] = []
    seen_dirs: set[Path] = set()
    if isinstance(nsys_rank0, dict):
        for key in ("evidence", "sqlite_path"):
            raw = nsys_rank0.get(key)
            if raw:
                parent = Path(str(raw)).parent
                if parent.is_dir() and parent not in seen_dirs:
                    seen_dirs.add(parent)
                    candidate_paths.extend(sorted(parent.glob("nccl.*.log")))
    if not candidate_paths and isinstance(discovery, dict):
        for r in (discovery.get("communication") or {}).get("ranks") or []:
            if not isinstance(r, dict):
                continue
            for ch in (r.get("transport") or {}).get("channels") or []:
                ev = ch.get("evidence") if isinstance(ch, dict) else None
                if ev and Path(str(ev)).is_file():
                    p = Path(str(ev))
                    if p not in candidate_paths:
                        candidate_paths.append(p)
                    break
            if candidate_paths:
                break

    by_op: dict[str, list[dict[str, Any]]] = {}
    for path in candidate_paths:
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        raw_events: list[tuple[str, str, int, str]] = []
        for line in text.splitlines():
            m = _NCCL_COLL_LINE_RE.search(line)
            if not m:
                continue
            if int(m.group("rank")) != 0:
                continue
            op_raw = m.group("op").lower()
            count = int(m.group("count"))
            dtype_name, width = _NCCL_DTYPE_INFO.get(int(m.group("dtype")), ("Float", 4))
            stream = m.group("stream") or ""
            raw_events.append((op_raw, dtype_name, count * width, stream))
        if not raw_events:
            continue
        idx = 0
        while idx < len(raw_events):
            op_raw, dtype_name, nbytes, stream = raw_events[idx]
            if op_raw in {"send", "recv"}:
                # Pair adjacent bidirectional Send+Recv launched inside batch_isend_irecv on the same stream.
                if idx + 1 < len(raw_events):
                    op2, dtype2, nbytes2, stream2 = raw_events[idx + 1]
                    if op2 in {"send", "recv"} and op2 != op_raw and (not stream or not stream2 or stream == stream2):
                        by_op.setdefault("sendrecv", []).append({
                            "operation": "sendrecv",
                            "dtype": dtype_name,
                            "logical_bytes": max(nbytes, nbytes2),
                        })
                        idx += 2
                        continue
                by_op.setdefault("sendrecv", []).append({
                    "operation": "sendrecv",
                    "dtype": dtype_name,
                    "logical_bytes": nbytes,
                })
                idx += 1
            else:
                canon = _canonical_comm_op(op_raw) or op_raw
                by_op.setdefault(canon, []).append({
                    "operation": canon,
                    "dtype": dtype_name,
                    "logical_bytes": nbytes,
                })
                idx += 1
        if by_op:
            break
    return by_op


def compute_communication_accounting(discovery: dict[str, Any],
                                     nsys_ranks: list[dict[str, Any]],
                                     calibration_obs: dict[str, Any] | None) -> dict[str, Any]:
    """Split zero-hook Pass-2 communication into T_wire_est, T_exec (min_r), and T_wait (skew)."""
    valid_ranks = sorted(
        [r for r in nsys_ranks if r.get("status") == "observed"],
        key=lambda r: int(r.get("rank", 0)),
    )
    if not valid_ranks:
        return {"status": "unavailable", "reason": "zero-hook Pass-2 Nsys ranks unavailable"}

    per_rank_nccl: dict[int, list[dict[str, Any]]] = {}
    for row in valid_ranks:
        rid = int(row.get("rank", 0))
        proj_nvtx = [e for e in row.get("nvtx_events", []) if (e.get("text") or "") == "opop.project"]
        win_start = min(int(e["start"]) for e in proj_nvtx) if proj_nvtx else None
        win_end = max(int(e["end"]) for e in proj_nvtx) if proj_nvtx else None
        nccl_k = sorted(
            [k for k in row.get("kernels", [])
             if "nccl" in (k.get("name") or "").lower()
             and (win_start is None or (int(k["end"]) > win_start and int(k["start"]) < win_end))],
            key=lambda k: (int(k["start"]), int(k["end"])),
        )
        per_rank_nccl[rid] = nccl_k

    counts = {rid: len(lst) for rid, lst in per_rank_nccl.items()}
    if not any(counts.values()):
        return {"status": "not_observed", "reason": "no NCCL kernels observed in Pass-2 zero-hook trace"}

    # Extract Pass-1 structural collective specs (op, dtype, logical_bytes) for wire lookup.
    pass1_ranks = (discovery.get("communication") or {}).get("ranks") or []
    pass1_collectives = pass1_ranks[0].get("collectives", []) if pass1_ranks and isinstance(pass1_ranks[0], dict) else []

    rank_ids = sorted(per_rank_nccl.keys())
    min_count = min(len(per_rank_nccl[r]) for r in rank_ids)
    max_count = max(len(per_rank_nccl[r]) for r in rank_ids)
    alignment = "exact" if (min_count == max_count and min_count == len(pass1_collectives)) else (
        "ordinal_matched" if min_count == max_count else "partial_ordinal"
    )

    # Supplement missing Kineto payload metadata (e.g., P2P batch_isend_irecv/SendRecv) from NCCL COLL logs.
    nccl_log_by_op = _extract_nccl_log_payloads(valid_ranks[0], discovery)
    op_counts_in_window: dict[str, int] = {}
    for idx in range(min_count):
        kname = per_rank_nccl[rank_ids[0]][idx].get("name") or "nccl_kernel"
        op_meta = pass1_collectives[idx] if idx < len(pass1_collectives) else {}
        op_k = _canonical_comm_op(op_meta.get("operation") or _infer_op_from_kernel(kname))
        op_counts_in_window[op_k] = op_counts_in_window.get(op_k, 0) + 1
    nccl_log_aligned: dict[str, list[dict[str, Any]]] = {}
    for op_k, need in op_counts_in_window.items():
        rows = nccl_log_by_op.get(op_k) or []
        if rows:
            nccl_log_aligned[op_k] = rows[-need:] if len(rows) >= need else rows
    nccl_log_cursor: dict[str, int] = {}

    total_exec_ms = 0.0
    total_wait_max_ms = 0.0
    total_wire_est_ms = 0.0
    wire_est_coverage = 0
    per_op_summary: dict[str, dict[str, Any]] = {}
    samples_detail: list[dict[str, Any]] = []

    for idx in range(min_count):
        durs = {str(r): (int(per_rank_nccl[r][idx]["end"]) - int(per_rank_nccl[r][idx]["start"])) / 1e6 for r in rank_ids}
        t_exec = min(durs.values())
        waits = {r: round(d - t_exec, 4) for r, d in durs.items()}
        t_wait_max = max(waits.values(), default=0.0)
        kname = per_rank_nccl[rank_ids[0]][idx].get("name") or "nccl_kernel"

        op_meta = pass1_collectives[idx] if idx < len(pass1_collectives) else {}
        op_name = op_meta.get("operation") or _infer_op_from_kernel(kname)
        op_canon = _canonical_comm_op(op_name) or op_name
        dtype = op_meta.get("dtype")
        logical_bytes = op_meta.get("logical_input_bytes")
        if not logical_bytes and op_canon in nccl_log_aligned:
            cur = nccl_log_cursor.get(op_canon, 0)
            log_rows = nccl_log_aligned[op_canon]
            if cur < len(log_rows):
                logical_bytes = log_rows[cur].get("logical_bytes")
                dtype = dtype or log_rows[cur].get("dtype")
                nccl_log_cursor[op_canon] = cur + 1
        t_wire, busbw = _lookup_wire_est(calibration_obs, op_name, dtype, logical_bytes)

        total_exec_ms += t_exec
        total_wait_max_ms += t_wait_max
        if t_wire is not None:
            total_wire_est_ms += t_wire
            wire_est_coverage += 1

        bucket = per_op_summary.setdefault(op_name, {
            "operation": op_name, "count": 0, "total_logical_mib": 0.0,
            "total_t_exec_ms": 0.0, "total_t_wait_max_ms": 0.0, "total_t_wire_est_ms": 0.0,
            "calibrated_count": 0,
        })
        bucket["count"] += 1
        if logical_bytes:
            bucket["total_logical_mib"] += logical_bytes / (1024**2)
        bucket["total_t_exec_ms"] += t_exec
        bucket["total_t_wait_max_ms"] += t_wait_max
        if t_wire is not None:
            bucket["total_t_wire_est_ms"] += t_wire
            bucket["calibrated_count"] += 1

        samples_detail.append({
            "ordinal": idx,
            "operation": op_name,
            "logical_mib": round(logical_bytes / (1024**2), 4) if logical_bytes else None,
            "t_exec_ms": round(t_exec, 4),
            "t_wait_max_ms": round(t_wait_max, 4),
            "t_wire_est_ms": t_wire,
            "wire_vs_exec_ratio": round(t_wire / t_exec, 3) if (t_wire is not None and t_exec > 0) else None,
            "wait_by_rank_ms": waits,
        })

    by_op_list = []
    for item in sorted(per_op_summary.values(), key=lambda x: x["total_t_exec_ms"] + x["total_t_wait_max_ms"], reverse=True):
        by_op_list.append({
            "operation": item["operation"],
            "count": item["count"],
            "total_logical_mib": round(item["total_logical_mib"], 4),
            "total_t_exec_ms": round(item["total_t_exec_ms"], 4),
            "total_t_wait_max_ms": round(item["total_t_wait_max_ms"], 4),
            "total_t_wire_est_ms": round(item["total_t_wire_est_ms"], 4) if item["calibrated_count"] else None,
            "wire_vs_exec_ratio": (
                round(item["total_t_wire_est_ms"] / item["total_t_exec_ms"], 3)
                if item["calibrated_count"] and item["total_t_exec_ms"] > 0 else None
            ),
        })

    # Keep only top-10 heaviest individual collectives in the compact summary.
    top_collectives = sorted(samples_detail, key=lambda x: x["t_exec_ms"] + x["t_wait_max_ms"], reverse=True)[:10]

    return {
        "status": "observed",
        "alignment": alignment,
        "nccl_kernel_count_by_rank": {str(k): v for k, v in counts.items()},
        "matched_collectives": min_count,
        "total_t_exec_ms": round(total_exec_ms, 4),
        "total_t_wait_max_ms": round(total_wait_max_ms, 4),
        "total_t_wire_est_ms": round(total_wire_est_ms, 4) if wire_est_coverage else None,
        "wire_vs_exec_ratio": round(total_wire_est_ms / total_exec_ms, 3) if (wire_est_coverage and total_exec_ms > 0) else None,
        "by_operation": by_op_list,
        "top_collectives": top_collectives,
        "interpretation": (
            "t_exec_ms = min_r(duration_r) isolates actual collective execution; "
            "t_wait_max_ms = max_r(duration_r - t_exec_ms) isolates cross-rank arrival skew; "
            "t_wire_est_ms is calibrated empty-link wire time (ratio ~1.0 indicates wire saturation, <<1.0 indicates launch/protocol overhead)."
        ),
    }


def _infer_op_from_kernel(name: str) -> str:
    low = (name or "").lower()
    for token, op in (
        ("allreduce", "allreduce"), ("allgather", "allgather"), ("reducescatter", "reducescatter"),
        ("alltoall", "alltoall"), ("broadcast", "broadcast"), ("sendrecv", "sendrecv"),
    ):
        if token in low:
            return op
    return "nccl_other"


def _extract_capabilities(discovery: dict[str, Any],
                          calibration_obs: dict[str, Any] | None,
                          baseline_eval: dict[str, Any] | None) -> dict[str, Any]:
    cap_list = (discovery.get("communication") or {}).get("capabilities") or []
    first_cap = cap_list[0] if cap_list and isinstance(cap_list[0], dict) else {}
    tools = first_cap.get("tools") or {}
    fields = first_cap.get("fields") or []

    p2p_values = [f.get("value") for f in fields if isinstance(f, dict) and str(f.get("name", "")).startswith("peer_access.")]
    p2p_available = any(v == 1.0 for v in p2p_values) if p2p_values else False

    nvlink_links = ((tools.get("device_telemetry") or {}).get("nvlink") or {}).get("links") or []
    nvlink_available = len(nvlink_links) > 0

    symm_tool = tools.get("symmetric_memory") or {}
    symm_available = symm_tool.get("status") == "available"

    pmu_tool = tools.get("pmu_counters") or {}
    pmu_available = pmu_tool.get("status") == "available"

    host_sys = tools.get("host_system") or {}
    if not host_sys and calibration_obs:
        for r in calibration_obs.get("ranks", []):
            if isinstance(r, dict) and r.get("host_system"):
                host_sys = r["host_system"]
                break

    # Extract calibrated bandwidths (collective + pinned H2D/D2H)
    cal_rows = []
    if calibration_obs and calibration_obs.get("status") == "observed":
        for r in calibration_obs.get("ranks", []):
            if isinstance(r, dict):
                cal_rows.extend([x for x in r.get("rows", []) if x.get("status") == "observed"])
    h2d_gbps = [r["effective_payload_gbps"] for r in cal_rows if r.get("operation") == "h2d_pinned" and r.get("effective_payload_gbps")]
    d2h_gbps = [r["effective_payload_gbps"] for r in cal_rows if r.get("operation") == "d2h_pinned" and r.get("effective_payload_gbps")]
    coll_busbw = [r["busbw_gbps"] for r in cal_rows if r.get("operation") not in {"h2d_pinned", "d2h_pinned"} and r.get("busbw_gbps")]

    world_size = max(1, len(cap_list) or len((baseline_eval or {}).get("ranks", [])) or 1)
    return {
        "world_size": world_size,
        "p2p_available": p2p_available,
        "nvlink_available": nvlink_available,
        "symmetric_memory_available": symm_available,
        "l3_in_kernel_comm_feasible": bool(p2p_available and (nvlink_available or symm_available)),
        "pmu_available": pmu_available,
        "nsys_available": (tools.get("nsys") or {}).get("status") == "available",
        "ncu_available": (tools.get("ncu") or {}).get("status") == "available",
        "calibrated_collective_busbw_gbps": round(max(coll_busbw), 3) if coll_busbw else None,
        "calibrated_pinned_h2d_gbps": round(statistics.median(h2d_gbps), 3) if h2d_gbps else None,
        "calibrated_pinned_d2h_gbps": round(statistics.median(d2h_gbps), 3) if d2h_gbps else None,
        "host_ddr_total_gib": host_sys.get("ddr_total_gib"),
        "host_ddr_available_gib": host_sys.get("ddr_available_gib"),
        "host_ddr_used_pct": host_sys.get("ddr_used_pct"),
        "host_cpu_count_logical": host_sys.get("cpu_count_logical"),
        "host_cpu_util_pct": host_sys.get("cpu_util_pct"),
        "shm_free_gib": host_sys.get("shm_free_gib"),
    }


def _extract_hbm_by_rank(baseline_eval: dict[str, Any] | None,
                         discovery: dict[str, Any]) -> dict[int, dict[str, float | None]]:
    """Extract per-rank HBM peak allocated & total capacity in GiB."""
    out: dict[int, dict[str, float | None]] = {}
    for row in (baseline_eval or {}).get("ranks", []):
        rid = int(row.get("rank", 0))
        metrics = (row.get("result") or {}).get("metrics") or {}
        peak_b = metrics.get("framework.lifecycle_peak_allocated_bytes") or metrics.get("framework.peak_allocated_bytes")
        total_b = metrics.get("framework.total_memory_bytes")
        peak_gib = round(float(peak_b) / (1024**3), 3) if peak_b is not None else None
        total_gib = round(float(total_b) / (1024**3), 3) if total_b is not None else None
        out[rid] = {"peak_allocated_gib": peak_gib, "total_gib": total_gib}
    # Supplement total/used HBM from capability telemetry if total_gib missing.
    caps = (discovery.get("communication") or {}).get("capabilities") or []
    for idx, cap in enumerate(caps):
        if not isinstance(cap, dict):
            continue
        entry = out.setdefault(idx, {"peak_allocated_gib": None, "total_gib": None})
        for f in cap.get("fields", []):
            if isinstance(f, dict) and f.get("name") == "device.memory_used" and f.get("value") is not None:
                if entry["peak_allocated_gib"] is None:
                    entry["peak_allocated_gib"] = round(float(f["value"]) / (1024**3), 3)
    for entry in out.values():
        if entry["total_gib"] and entry["peak_allocated_gib"] is not None:
            entry["free_gib"] = round(max(0.0, entry["total_gib"] - entry["peak_allocated_gib"]), 3)
            entry["used_pct"] = round(100.0 * entry["peak_allocated_gib"] / entry["total_gib"], 2)
        else:
            entry["free_gib"] = None
            entry["used_pct"] = None
    return out


def build_resource_slack_matrix(nsys_ranks: list[dict[str, Any]],
                                capabilities: dict[str, Any],
                                critical_path: dict[str, Any],
                                comm_accounting: dict[str, Any],
                                hbm_by_rank: dict[int, dict[str, float | None]]) -> list[dict[str, Any]]:
    """Build the 7-Dimension Per-Rank x Per-Phase Resource Balance & Slack Matrix."""
    cp_by_rank = {int(r["rank"]): r for r in critical_path.get("ranks", [])}
    matrix: list[dict[str, Any]] = []

    observed_ranks = [r for r in nsys_ranks if r.get("status") == "observed"]
    rank_iter = observed_ranks if observed_ranks else [{"rank": r, "status": "unavailable"} for r in range(capabilities["world_size"])]

    for row in rank_iter:
        rid = int(row.get("rank", 0))
        kernels = row.get("kernels") or []
        nvtx = row.get("nvtx_events") or []

        windows: list[tuple[str, list[tuple[int, int]]]] = []
        proj = [e for e in nvtx if (e.get("text") or "") == "opop.project"]
        if proj:
            windows.append(("project", [(min(int(e["start"]) for e in proj), max(int(e["end"]) for e in proj))]))
        elif kernels:
            windows.append(("project", [(min(int(k["start"]) for k in kernels), max(int(k["end"]) for k in kernels))]))

        # Add explicit coarse phase windows using their actual disjoint spans (never collapsed across steps!).
        phase_spans: dict[str, list[tuple[int, int]]] = {}
        for e in nvtx:
            txt = str(e.get("text") or "")
            if txt.startswith("opop.phase:"):
                pname = txt.split(":", 1)[1]
                phase_spans.setdefault(pname, []).append((int(e["start"]), int(e["end"])))
        for pname, spans in sorted(phase_spans.items())[:6]:
            windows.append((f"phase:{pname}", spans))

        # Add disjoint NCCL communication intervals (actual kernel spans, not min-to-max across compute).
        nccl_k = [k for k in kernels if "nccl" in (k.get("name") or "").lower()]
        if nccl_k:
            windows.append(("communication_span", [(int(k["start"]), int(k["end"])) for k in nccl_k]))

        aligned = align_gpu_metrics(row.get("sqlite_path"), windows)
        hbm = hbm_by_rank.get(rid, {"peak_allocated_gib": None, "total_gib": None, "free_gib": None, "used_pct": None})
        cp = cp_by_rank.get(rid, {})

        phase_entries = []
        win_names = [w[0] for w in windows] if windows else ["project"]
        for wname in win_names:
            wmetrics = aligned.get("windows", {}).get(wname, {})
            tensor_pct = (wmetrics.get("tensor_active_pct") or {}).get("mean_pct")
            sm_pct = (wmetrics.get("sm_active_pct") or {}).get("mean_pct")
            unalloc_pct = (wmetrics.get("unallocated_warps_pct") or {}).get("mean_pct")
            dram_r = (wmetrics.get("dram_read_pct") or {}).get("mean_pct")
            dram_w = (wmetrics.get("dram_write_pct") or {}).get("mean_pct")
            dram_max = max(v for v in (dram_r, dram_w) if v is not None) if (dram_r is not None or dram_w is not None) else None
            pcie_tx = (wmetrics.get("pcie_tx_pct") or {}).get("mean_pct")
            pcie_rx = (wmetrics.get("pcie_rx_pct") or {}).get("mean_pct")
            pcie_tx_p90 = (wmetrics.get("pcie_tx_pct") or {}).get("p90_pct")
            pcie_rx_p90 = (wmetrics.get("pcie_rx_pct") or {}).get("p90_pct")
            nvl_tx = (wmetrics.get("nvlink_tx_pct") or {}).get("mean_pct")
            nvl_rx = (wmetrics.get("nvlink_rx_pct") or {}).get("mean_pct")
            interconnect_vals = [v for v in (pcie_tx, pcie_rx, pcie_tx_p90, pcie_rx_p90, nvl_tx, nvl_rx) if v is not None]
            interconnect_max = max(interconnect_vals) if interconnect_vals else None
            ce_pct = (wmetrics.get("copy_engine_pct") or {}).get("mean_pct")
            # Dual-reference interconnect saturation (v8.2):
            # 1) Raw physical link PMU utilization vs theoretical line rate (PCIe/NVLink).
            # 2) Active collective transport utilization vs calibrated collective busbw ceiling.
            # On PCIe without P2P, NCCL SHM saturates its ~2.5 GB/s collective busbw while
            # physical PCIe PMU reads only ~14% of theoretical Gen4 line rate; checking both
            # prevents mislabeling a wire-saturated collective path as "not_wire_saturated".
            physical_link_pmu_status = _classify_util(interconnect_max)
            window_comm_exp_pct: float | None = None
            if wname in {"project", "communication_span"}:
                window_comm_exp_pct = cp.get("comm_critical_path_exposure_pct")
            elif wname.startswith("phase:") and nccl_k:
                w_spans = next((sp for lbl, sp in windows if lbl == wname), [])
                w_ms = _interval_union_ms(w_spans)
                if w_ms > 0:
                    nccl_in_phase = []
                    for k in nccl_k:
                        ks, ke = int(k["start"]), int(k["end"])
                        for ps, pe in w_spans:
                            ov_s, ov_e = max(ks, ps), min(ke, pe)
                            if ov_e > ov_s:
                                nccl_in_phase.append((ov_s, ov_e))
                    window_comm_exp_pct = round(100.0 * _interval_union_ms(nccl_in_phase) / w_ms, 2)

            dma_info = cp.get("dma_traffic") or {}
            dma_host_mib = dma_info.get("total_host_dma_mib")
            rank_wait_ms = comm_accounting.get("total_t_wait_max_ms")
            comm_exec_ms = comm_accounting.get("total_t_exec_ms")
            cal_busbw = capabilities.get("calibrated_collective_busbw_gbps")
            pinned_h2d = capabilities.get("calibrated_pinned_h2d_gbps")
            pinned_d2h = capabilities.get("calibrated_pinned_d2h_gbps")
            pinned_dma_gbps = min(v for v in (pinned_h2d, pinned_d2h) if v) if (pinned_h2d or pinned_d2h) else None

            # Estimate transport saturation ratio = achieved_collective_bw / calibrated_busbw
            transport_ratio = comm_accounting.get("wire_vs_exec_ratio")
            if transport_ratio is None and cal_busbw and comm_exec_ms and float(comm_exec_ms) > 0:
                total_mib = sum(float(op.get("total_logical_mib") or 0.0) for op in (comm_accounting.get("by_operation") or []))
                if total_mib > 0:
                    achieved_gbps = (total_mib * (1024 ** 2) / 1e9) / (float(comm_exec_ms) / 1000.0)
                    transport_ratio = round(achieved_gbps / float(cal_busbw), 3)
            transport_busbw_util_pct = round(min(100.0, float(transport_ratio) * 100.0), 1) if transport_ratio is not None else None

            transport_saturated = bool(transport_ratio is not None and float(transport_ratio) >= 0.70)
            wire_bw_status = "saturated" if (physical_link_pmu_status == "saturated" or transport_saturated) else physical_link_pmu_status

            if physical_link_pmu_status == "saturated":
                interconnect_regime = "physical_link_saturated"
            elif transport_saturated and cal_busbw and pinned_dma_gbps and float(pinned_dma_gbps) >= 1.8 * float(cal_busbw):
                interconnect_regime = "collective_transport_saturated_below_dma_ceiling"
            elif transport_saturated:
                interconnect_regime = "transport_wire_saturated"
            elif (rank_wait_ms is not None and comm_exec_ms is not None
                  and float(rank_wait_ms) > 0.5 * max(0.001, float(comm_exec_ms))
                  and float(rank_wait_ms) >= 0.5):
                interconnect_regime = "wait_skew_dominated"
            elif window_comm_exp_pct is not None and float(window_comm_exp_pct) >= 50.0:
                interconnect_regime = "exposure_overhead_or_latency_dominated"
            elif dma_host_mib is not None and float(dma_host_mib) >= 4.0 and float(dma_info.get("memcpy_exposed_ms") or 0.0) >= 0.5:
                interconnect_regime = "dma_host_heavy"
            elif wire_bw_status != "unknown" or window_comm_exp_pct is not None:
                interconnect_regime = "balanced_or_low"
            else:
                interconnect_regime = "unknown"

            interconnect_status = wire_bw_status
            if interconnect_status != "saturated" and window_comm_exp_pct is not None and float(window_comm_exp_pct) >= 50.0:
                interconnect_status = "saturated"

            interconnect_dim = {
                "pcie_tx_pct": pcie_tx, "pcie_rx_pct": pcie_rx,
                "pcie_tx_p90_pct": pcie_tx_p90, "pcie_rx_p90_pct": pcie_rx_p90,
                **({"nvlink_tx_pct": nvl_tx, "nvlink_rx_pct": nvl_rx}
                   if (nvl_tx is not None or nvl_rx is not None) else {}),
                "calibrated_busbw_gbps": cal_busbw,
                "p2p_available": capabilities.get("p2p_available"),
                "physical_link_pmu_status": physical_link_pmu_status,
                **({"transport_busbw_util_pct": transport_busbw_util_pct} if transport_busbw_util_pct is not None else {}),
                "wire_bw_status": wire_bw_status,
                "comm_exposure_pct": window_comm_exp_pct,
                **({"dma_host_mib": dma_host_mib} if (dma_host_mib and float(dma_host_mib) > 0.0) else {}),
                "interconnect_regime": interconnect_regime,
                "status": interconnect_status,
            }
            ce_dim = {
                "copy_engine_pct": ce_pct,
                "comm_wait_max_ms": comm_accounting.get("total_t_wait_max_ms"),
                "comm_cp_exposure_pct": cp.get("comm_critical_path_exposure_pct"),
                **({"memcpy_exposed_ms": dma_info.get("memcpy_exposed_ms"),
                    "memcpy_overlapped_compute_ms": dma_info.get("memcpy_overlapped_compute_ms")}
                   if dma_info.get("memcpy_count") else {}),
                "idle_gap_pct": cp.get("idle_gap_pct"),
                "status": _classify_util(ce_pct),
            }
            dims = {
                "1_tensor_compute": {"mean_pct": tensor_pct, "status": _classify_util(tensor_pct)},
                "2_simt_sm": {"sm_active_pct": sm_pct, "unallocated_warps_pct": unalloc_pct, "status": _classify_util(sm_pct)},
                "3_hbm_bandwidth": {"dram_read_pct": dram_r, "dram_write_pct": dram_w, "dram_max_pct": dram_max, "status": _classify_util(dram_max)},
                "4_hbm_capacity": {**hbm, "status": _classify_capacity(hbm.get("used_pct"), hbm.get("free_gib"))},
                "5_interconnect": interconnect_dim,
                "6_copy_engine_and_wait": ce_dim,
                "7_host_ddr_and_cpu": {
                    "ddr_available_gib": capabilities.get("host_ddr_available_gib"),
                    "ddr_total_gib": capabilities.get("host_ddr_total_gib"),
                    "ddr_used_pct": capabilities.get("host_ddr_used_pct"),
                    "pinned_h2d_gbps": capabilities.get("calibrated_pinned_h2d_gbps"),
                    "pinned_d2h_gbps": capabilities.get("calibrated_pinned_d2h_gbps"),
                    "cpu_util_pct": capabilities.get("host_cpu_util_pct"),
                    "status": _classify_capacity(capabilities.get("host_ddr_used_pct"), capabilities.get("host_ddr_available_gib")),
                },
            }
            bottlenecks = [k for k, v in dims.items() if v.get("status") == "saturated"]
            surpluses = [k for k, v in dims.items() if v.get("status") == "surplus"]
            phase_entries.append({
                "window": wname,
                "pmu_status": aligned.get("status"),
                "dimensions": dims,
                "bottleneck_resources": bottlenecks,
                "surplus_resources": surpluses,
            })

        matrix.append({"rank": rid, "phases": phase_entries})
    return matrix


def summarize_ncu(ncu_obs: dict[str, Any] | None, *, max_kernels: int = 8) -> dict[str, Any]:
    if not ncu_obs:
        return {"status": "not_collected", "kernels": []}
    kernels = list(ncu_obs.get("kernels") or [])
    kernels.sort(key=lambda k: float(k.get("duration_ms") or 0.0), reverse=True)
    return {
        "status": ncu_obs.get("status", "unavailable"),
        "source": ncu_obs.get("source", "ncu"),
        "reason": ncu_obs.get("reason"),
        "kernels": kernels[:max_kernels],
        "omitted_kernels": max(0, len(kernels) - max_kernels),
    }


def _enforce_size_budget(profile: dict[str, Any], max_bytes: int = MAX_PROFILE_BYTES) -> dict[str, Any]:
    """Guarantee pretty-printed hardware-profile.json fits strictly under max_bytes (<20 KB)."""
    def encoded_len(obj: dict[str, Any]) -> int:
        return len(json.dumps(obj, indent=2).encode("utf-8"))

    if encoded_len(profile) <= max_bytes:
        return profile

    # Progressively trim tail diagnostic arrays while keeping core matrices intact.
    comm = profile.get("communication_accounting")
    if isinstance(comm, dict) and isinstance(comm.get("top_collectives"), list):
        while len(comm["top_collectives"]) > 3 and encoded_len(profile) > max_bytes:
            comm["top_collectives"].pop()
            comm["top_collectives_truncated"] = True

    cp = profile.get("critical_path")
    if isinstance(cp, dict) and isinstance(cp.get("ranks"), list):
        for r in cp["ranks"]:
            if isinstance(r.get("top_kernels"), list):
                while len(r["top_kernels"]) > 3 and encoded_len(profile) > max_bytes:
                    r["top_kernels"].pop()

    ncu = profile.get("kernel_microarchitecture")
    if isinstance(ncu, dict) and isinstance(ncu.get("kernels"), list):
        while len(ncu["kernels"]) > 3 and encoded_len(profile) > max_bytes:
            ncu["kernels"].pop()
            ncu["omitted_kernels"] = int(ncu.get("omitted_kernels", 0)) + 1

    # Trim secondary communication_span first (explicit phase:* windows carry richer semantics),
    # then drop rank>0 duplicate phase details if still >20 KB, before ever trimming named phases on rank 0.
    matrix = profile.get("resource_slack_matrix")
    if isinstance(matrix, list) and encoded_len(profile) > max_bytes:
        for r in matrix:
            if isinstance(r.get("phases"), list) and len(r["phases"]) > 2:
                r["phases"] = [p for p in r["phases"] if p.get("window") != "communication_span"]
                if encoded_len(profile) <= max_bytes:
                    return profile

    if isinstance(matrix, list) and len(matrix) > 1 and encoded_len(profile) > max_bytes:
        for r in matrix[1:]:
            if isinstance(r.get("phases"), list) and len(r["phases"]) > 1:
                r["phases"] = r["phases"][:1]
                if encoded_len(profile) <= max_bytes:
                    return profile

    if isinstance(matrix, list) and encoded_len(profile) > max_bytes:
        for r in matrix:
            if isinstance(r.get("phases"), list):
                while len(r["phases"]) > 2 and encoded_len(profile) > max_bytes:
                    r["phases"].pop()

    if isinstance(matrix, list) and len(matrix) > 1 and encoded_len(profile) > max_bytes:
        profile["resource_slack_matrix"] = matrix[:1]
        profile["resource_slack_matrix_ranks_omitted"] = len(matrix) - 1

    return profile


def build_hardware_profile(*, discovery: dict[str, Any],
                           nsys_obs: dict[str, Any] | None = None,
                           calibration_obs: dict[str, Any] | None = None,
                           baseline_eval: dict[str, Any] | None = None,
                           ncu_obs: dict[str, Any] | None = None) -> dict[str, Any]:
    """Build the complete, unit-normalized (<20 KB) v8 hardware-profile.json."""
    nsys_ranks = (nsys_obs or {}).get("ranks") or []
    capabilities = _extract_capabilities(discovery, calibration_obs, baseline_eval)
    critical_path = compute_critical_path(nsys_ranks)
    comm_accounting = compute_communication_accounting(discovery, nsys_ranks, calibration_obs)
    hbm_by_rank = _extract_hbm_by_rank(baseline_eval, discovery)
    slack_matrix = build_resource_slack_matrix(nsys_ranks, capabilities, critical_path, comm_accounting, hbm_by_rank)

    # Extract clean baseline objective / elapsed_ms per rank.
    clean_baseline_ranks = []
    for row in (baseline_eval or {}).get("ranks", []):
        metrics = (row.get("result") or {}).get("metrics") or {}
        clean_baseline_ranks.append({
            "rank": row.get("rank"),
            "elapsed_ms": round(float(metrics["framework.elapsed_ms"]), 4) if "framework.elapsed_ms" in metrics else None,
            "metrics": {k: round(float(v), 4) for k, v in metrics.items()
                        if not k.startswith("framework.") and isinstance(v, (int, float))},
        })

    profile = {
        "schema_version": "hardware-profile.v1",
        "units": {"time": "ms", "payload": "MiB", "capacity": "GiB", "bandwidth": "GB/s", "utilization": "percent (0-100)"},
        "revision": discovery.get("revision"),
        "capabilities": capabilities,
        "clean_baseline": clean_baseline_ranks,
        "resource_slack_matrix": slack_matrix,
        "communication_accounting": comm_accounting,
        "critical_path": critical_path,
        "kernel_microarchitecture": summarize_ncu(ncu_obs),
        "interpretation": (
            "All timings are from zero-hook Pass-2 capture or clean baseline evaluations in ms (never Pass-1 hooked durations). "
            "Use resource_slack_matrix to pair saturated bottleneck resources with surplus resources across all 7 dimensions "
            "(Tensor, SIMT, HBM BW, HBM Capacity, Interconnect, CopyEngine/Wait, Host DDR/CPU) before choosing mechanisms."
        ),
    }
    return _enforce_size_budget(profile, MAX_PROFILE_BYTES)


def profile_delta(before: dict[str, Any] | None, after: dict[str, Any] | None) -> dict[str, Any]:
    """Compute clean Pass-2 per-rank aligned multi-dimensional deltas (before -> after)."""
    if not before or not after:
        return {"status": "unavailable", "reason": "missing before or after hardware profile"}

    def _diff(a, b):
        if a is None or b is None:
            return None
        return round(float(b) - float(a), 4)

    def _rank_phases(prof):
        out: dict[int, dict[str, dict[str, Any]]] = {}
        for idx, row in enumerate(prof.get("resource_slack_matrix") or []):
            rid = int(row.get("rank", idx))
            out[rid] = {str(p.get("window", f"phase_{i}")): p for i, p in enumerate(row.get("phases") or [])}
        return out

    def _rank_cp(prof):
        out: dict[int, dict[str, Any]] = {}
        for idx, row in enumerate((prof.get("critical_path") or {}).get("ranks") or []):
            out[int(row.get("rank", idx))] = row
        return out

    def _slowest_rank(prof):
        cp = prof.get("critical_path") or {}
        if cp.get("slowest_rank") is not None:
            return int(cp["slowest_rank"])
        ranks = cp.get("ranks") or []
        if ranks:
            worst = max(ranks, key=lambda r: float(r.get("window_wall_ms") or 0.0))
            return int(worst.get("rank", 0))
        return None

    def _dims_for(phase_map: dict[str, dict[str, Any]], window: str = "project") -> dict[str, Any]:
        if window in phase_map:
            return phase_map[window].get("dimensions") or {}
        if phase_map:
            return next(iter(phase_map.values())).get("dimensions") or {}
        return {}

    b_cp, a_cp = before.get("critical_path") or {}, after.get("critical_path") or {}
    b_cm, a_cm = before.get("communication_accounting") or {}, after.get("communication_accounting") or {}
    b_mat, a_mat = _rank_phases(before), _rank_phases(after)
    b_cp_by_rank, a_cp_by_rank = _rank_cp(before), _rank_cp(after)

    common_ranks = sorted(set(b_mat.keys()) | set(a_mat.keys()) | set(b_cp_by_rank.keys()) | set(a_cp_by_rank.keys()))
    by_rank: list[dict[str, Any]] = []
    for rid in common_ranks:
        bd = _dims_for(b_mat.get(rid, {}), "project")
        ad = _dims_for(a_mat.get(rid, {}), "project")
        br = b_cp_by_rank.get(rid) or {}
        ar = a_cp_by_rank.get(rid) or {}
        b_dma = br.get("dma_traffic") or {}
        a_dma = ar.get("dma_traffic") or {}
        a_proj = a_mat.get(rid, {}).get("project") or (next(iter(a_mat.get(rid, {}).values())) if a_mat.get(rid) else {})
        by_rank.append({
            "rank": rid,
            "delta_wall_ms": _diff(br.get("window_wall_ms"), ar.get("window_wall_ms")),
            "delta_comm_exposed_ms": _diff(br.get("comm_exposed_ms"), ar.get("comm_exposed_ms")),
            "delta_comm_cp_exposure_pct": _diff(br.get("comm_critical_path_exposure_pct"), ar.get("comm_critical_path_exposure_pct")),
            "delta_memcpy_exposed_ms": _diff(br.get("memcpy_exposed_ms"), ar.get("memcpy_exposed_ms")),
            "delta_memcpy_overlapped_compute_ms": _diff(br.get("memcpy_overlapped_compute_ms"), ar.get("memcpy_overlapped_compute_ms")),
            "delta_dma_host_mib": _diff(b_dma.get("total_host_dma_mib"), a_dma.get("total_host_dma_mib")),
            "delta_idle_gap_pct": _diff(br.get("idle_gap_pct"), ar.get("idle_gap_pct")),
            "delta_tensor_active_pct": _diff((bd.get("1_tensor_compute") or {}).get("mean_pct"),
                                             (ad.get("1_tensor_compute") or {}).get("mean_pct")),
            "delta_sm_active_pct": _diff((bd.get("2_simt_sm") or {}).get("sm_active_pct"),
                                         (ad.get("2_simt_sm") or {}).get("sm_active_pct")),
            "delta_dram_max_pct": _diff((bd.get("3_hbm_bandwidth") or {}).get("dram_max_pct"),
                                        (ad.get("3_hbm_bandwidth") or {}).get("dram_max_pct")),
            "delta_pcie_tx_pct": _diff((bd.get("5_interconnect") or {}).get("pcie_tx_pct"),
                                       (ad.get("5_interconnect") or {}).get("pcie_tx_pct")),
            "delta_pcie_rx_pct": _diff((bd.get("5_interconnect") or {}).get("pcie_rx_pct"),
                                       (ad.get("5_interconnect") or {}).get("pcie_rx_pct")),
            "delta_nvlink_tx_pct": _diff((bd.get("5_interconnect") or {}).get("nvlink_tx_pct"),
                                         (ad.get("5_interconnect") or {}).get("nvlink_tx_pct")),
            "delta_nvlink_rx_pct": _diff((bd.get("5_interconnect") or {}).get("nvlink_rx_pct"),
                                         (ad.get("5_interconnect") or {}).get("nvlink_rx_pct")),
            "delta_hbm_peak_gib": _diff((bd.get("4_hbm_capacity") or {}).get("peak_allocated_gib"),
                                        (ad.get("4_hbm_capacity") or {}).get("peak_allocated_gib")),
            "after_interconnect_regime": (ad.get("5_interconnect") or {}).get("interconnect_regime"),
            "after_bottlenecks": a_proj.get("bottleneck_resources", []),
            "after_surpluses": a_proj.get("surplus_resources", []),
        })

    slowest_before = _slowest_rank(before)
    slowest_after = _slowest_rank(after)
    slowest_switched = (slowest_before is not None and slowest_after is not None and slowest_before != slowest_after)
    anchor_rank = slowest_after if slowest_after in a_mat else (common_ranks[0] if common_ranks else 0)
    anchor_after_proj = a_mat.get(anchor_rank, {}).get("project") or (next(iter(a_mat.get(anchor_rank, {}).values())) if a_mat.get(anchor_rank) else {})

    def _mean_rank_field(field: str) -> float | None:
        vals = [r[field] for r in by_rank if r.get(field) is not None]
        return round(statistics.mean(vals), 4) if vals else None

    return {
        "status": "observed",
        "units": {"time": "ms", "payload": "MiB", "utilization": "percentage_points", "capacity": "GiB"},
        "slowest_rank_before": slowest_before,
        "slowest_rank_after": slowest_after,
        "slowest_rank_switched": slowest_switched,
        "delta_wall_ms": _diff(b_cp.get("max_rank_wall_ms"), a_cp.get("max_rank_wall_ms")),
        "delta_comm_exec_ms": _diff(b_cm.get("total_t_exec_ms"), a_cm.get("total_t_exec_ms")),
        "delta_comm_wait_ms": _diff(b_cm.get("total_t_wait_max_ms"), a_cm.get("total_t_wait_max_ms")),
        "delta_comm_cp_exposure_pct": _diff(b_cp.get("max_comm_exposure_pct"), a_cp.get("max_comm_exposure_pct")),
        "delta_idle_gap_pct": _diff(b_cp.get("max_idle_gap_pct"), a_cp.get("max_idle_gap_pct")),
        "delta_dma_host_mib": _diff(b_cp.get("max_host_dma_mib"), a_cp.get("max_host_dma_mib")),
        "delta_tensor_active_pct": _mean_rank_field("delta_tensor_active_pct"),
        "delta_sm_active_pct": _mean_rank_field("delta_sm_active_pct"),
        "delta_dram_max_pct": _mean_rank_field("delta_dram_max_pct"),
        "delta_pcie_tx_pct": _mean_rank_field("delta_pcie_tx_pct"),
        "delta_pcie_rx_pct": _mean_rank_field("delta_pcie_rx_pct"),
        "delta_hbm_peak_gib": _mean_rank_field("delta_hbm_peak_gib"),
        "after_bottlenecks": anchor_after_proj.get("bottleneck_resources", []),
        "after_surpluses": anchor_after_proj.get("surplus_resources", []),
        "by_rank": by_rank,
    }
