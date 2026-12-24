"""Day 1 CPU unit tests for v8 Pass-1/Pass-2 decoupling, Nsys SQLite normalization,
and generalized collective + Host-DDR/PCIe calibration.
"""
from __future__ import annotations

import sqlite3
from types import SimpleNamespace

import pytest

from kernel_optimizer.project import aggregation, calibration, discovery, nsys


def test_strip_hooked_timings_removes_pass1_distortion_and_preserves_structure():
    raw = {
        "revision": "rev-1",
        "plan": "plan-1",
        "registry": "reg-1",
        "profiled_wall_ms": [3342.5, 3340.1],
        "groups": [
            {"id": "g-ghost", "calls": ["c1"], "semantics": "c10d.allgather", "kind": "functional",
             "invocations": 32, "diagnostic_cuda_us": 2768000.0, "ranks": [0, 1], "targets": ["c10d.allgather"], "phases": ["run"]},
            {"id": "g-real", "calls": ["c2"], "semantics": "torch.mm", "kind": "functional",
             "invocations": 1568, "diagnostic_cuda_us": 50000.0, "ranks": [0, 1], "targets": ["torch.mm"], "phases": ["run"]},
        ],
        "calls": [
            {"id": "c1", "target": "c10d.allgather", "kind": "functional", "phase": "run", "semantics": "c10d.allgather", "count": 32, "parents": []},
            {"id": "c2", "target": "torch.mm", "kind": "functional", "phase": "run", "semantics": "torch.mm", "count": 1568, "parents": []},
        ],
        "call_resources": {
            "c1": {"0": {"cuda_us": 100.0, "cpu_us": 200.0, "count": 32},
                   "1": {"cuda_us": 2768000.0, "cpu_us": 2770000.0, "count": 32}},
        },
        "communication": {
            "ranks": [{
                "rank": 0, "status": "observed",
                "communication_kernel_sum_ms": 2768.0,
                "communication_union_ms": 2760.0,
                "compute_overlap_ms": 12.0,
                "communication_without_compute_ms": 2748.0,
                "collectives": [{
                    "rank": 0, "process_group": "pg0", "sequence": 1, "operation": "allgather",
                    "participants": "[0, 1]", "dtype": "BFloat16", "input_elements": 65536,
                    "logical_input_bytes": 131072, "payload_status": "observed", "calls": ["c1"],
                    "kernels": [{"name": "ncclDevKernel_AllGather_RING_LL", "start_us": 100, "duration_us": 99999, "stream": 7}],
                }],
            }],
        },
    }
    clean = discovery.strip_hooked_timings(raw)
    assert clean["profiling_mode"] == "decoupled_pass1_structure_only"
    assert clean["profiled_wall_ms"] is None
    # Ordered by invocations descending, NOT polluted diagnostic_cuda_us
    assert [g["id"] for g in clean["groups"]] == ["g-real", "g-ghost"]
    assert all("diagnostic_cuda_us" not in g for g in clean["groups"])
    assert all(g["timing_status"] == "withheld_pass1_hooked" for g in clean["groups"])
    assert "cuda_us" not in clean["call_resources"]["c1"]["1"]
    assert clean["call_resources"]["c1"]["1"]["count"] == 32
    rank0 = clean["communication"]["ranks"][0]
    assert "communication_kernel_sum_ms" not in rank0
    assert rank0["timing_status"] == "withheld_pass1_hooked"
    # Structural collective metadata is preserved intact
    coll = rank0["collectives"][0]
    assert coll["logical_input_bytes"] == 131072
    assert coll["operation"] == "allgather"
    assert "duration_us" not in coll["kernels"][0]
    assert coll["kernels"][0]["name"] == "ncclDevKernel_AllGather_RING_LL"

    idx = aggregation.index(clean)
    assert len(idx["families"]) == 2
    assert all("diagnostic_cuda_us" not in fam for fam in idx["families"])


def test_nsys_command_prefix_auto_counters_and_10khz(monkeypatch):
    help_text = "--capture-range --cuda-graph-trace --gpu-metrics-devices --gpu-metrics-frequency"
    monkeypatch.setattr(nsys.subprocess, "run",
                        lambda *a, **k: SimpleNamespace(returncode=0, stdout=help_text, stderr=""))
    monkeypatch.setattr(nsys, "pmu_counter_capability", lambda: {"status": "available", "rm_profiling_admin_only": 0})
    cmd = nsys.command_prefix("nsys", counters="auto", gpu_metrics_frequency=10000)
    assert "--gpu-metrics-devices=all" in cmd
    assert "--gpu-metrics-frequency=10000" in cmd
    assert "--cuda-graph-trace=node" in cmd

    monkeypatch.setattr(nsys, "pmu_counter_capability", lambda: {"status": "permission_denied", "rm_profiling_admin_only": 1})
    cmd_denied = nsys.command_prefix("nsys", counters="auto", gpu_metrics_frequency=10000)
    assert "--gpu-metrics-devices=all" not in cmd_denied


def test_nsys_normalize_reads_nvtx_sync_and_gpu_metrics_count(tmp_path):
    db_path = tmp_path / "nsys-rank-0.sqlite"
    with sqlite3.connect(db_path) as db:
        db.execute("CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT)")
        db.execute("INSERT INTO StringIds VALUES (1, 'ampere_bf16_gemm'), (2, 'ncclDevKernel_AllReduce_Sum_bf16_RING_LL'), (3, 'opop.phase:prefill')")
        db.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INTEGER, end INTEGER, demangledName INTEGER, deviceId INTEGER, streamId INTEGER)")
        db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (1000000, 3000000, 1, 0, 7), (3000000, 7000000, 2, 0, 8)")
        db.execute("CREATE TABLE NVTX_EVENTS (start INTEGER, end INTEGER, text TEXT, textId INTEGER, eventType INTEGER)")
        db.execute("INSERT INTO NVTX_EVENTS VALUES (1000000, 7000000, 'opop.project', NULL, 59), (1000000, 3000000, NULL, 3, 59)")
        db.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_SYNCHRONIZATION (start INTEGER, end INTEGER, streamId INTEGER)")
        db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_SYNCHRONIZATION VALUES (7000000, 7200000, 7)")
        db.execute("CREATE TABLE GPU_METRICS (timestamp INTEGER, metricId INTEGER, value REAL, typeId INTEGER)")
        db.executemany("INSERT INTO GPU_METRICS VALUES (?, ?, ?, ?)", [(1000000 + i * 100000, 1, 50.0, 0) for i in range(10)])
    norm = nsys.normalize(db_path)
    assert norm["status"] == "observed"
    assert norm["sqlite_path"] == str(db_path)
    assert norm["cuda_kernels"] == 2
    assert norm["nccl_kernels"] == 1
    assert norm["gpu_metrics_rows"] == 10
    assert norm["hardware_traffic_status"] == "gpu_metrics_sqlite_available"
    assert {e["text"] for e in norm["nvtx_events"]} == {"opop.project", "opop.phase:prefill"}
    assert len(norm["synchronizations"]) == 1


def test_calibration_generalized_layouts_and_host_pcie():
    collectives = [
        {"operation": "allreduce", "participants": "[0, 1]", "payload_status": "observed",
         "dtype": "BFloat16", "input_elements": 1024, "logical_input_bytes": 2048,
         "process_group": "pg", "sequence": 1, "calls": ["c1"],
         "kernels": [{"name": "ncclDevKernel_AllReduce_Sum_bf16_RING_LL"}]},
        {"operation": "allgather_into_tensor", "participants": "[0, 1]", "payload_status": "observed",
         "dtype": "Half", "input_elements": 2048, "logical_input_bytes": 4096,
         "process_group": "pg", "sequence": 2, "calls": ["c2"],
         "kernels": [{"name": "ncclDevKernel_AllGather_RING_LL"}]},
        {"operation": "reduce_scatter_tensor", "participants": "[0, 1]", "payload_status": "observed",
         "dtype": "Float", "input_elements": 4096, "logical_input_bytes": 16384,
         "process_group": "pg", "sequence": 3, "calls": ["c3"],
         "kernels": [{"name": "ncclDevKernel_ReduceScatter_Sum_f32_RING_LL"}]},
        {"operation": "all_to_all_single", "participants": "[0, 1]", "payload_status": "observed",
         "dtype": "Float", "input_elements": 512, "logical_input_bytes": 2048,
         "process_group": "pg", "sequence": 4, "calls": ["c4"], "kernels": []},
        {"operation": "broadcast", "participants": "[0, 1]", "payload_status": "observed",
         "dtype": "Float", "input_elements": 256, "logical_input_bytes": 1024,
         "process_group": "pg", "sequence": 5, "calls": ["c5"], "kernels": []},
        {"operation": "send", "participants": "[0, 1]", "payload_status": "observed",
         "dtype": "Float", "input_elements": 4194304, "logical_input_bytes": 16777216,
         "process_group": "pg", "sequence": 6, "calls": ["c6"], "kernels": []},
        # Unknown allreduce kernel stays omitted (preserves v6 safety contract)
        {"operation": "allreduce", "participants": "[0, 1]", "payload_status": "observed",
         "dtype": "Float", "input_elements": 17, "logical_input_bytes": 68,
         "process_group": "pg", "sequence": 7, "calls": ["c7"],
         "kernels": [{"name": "opaque_custom_collective"}]},
    ]
    res = calibration.layouts({"communication": {"ranks": [{"collectives": collectives}]}}, 2, include_host_pcie=True)
    ops = [item["operation"] for item in res["layouts"]]
    assert ops == ["allreduce", "allgather", "reducescatter", "alltoall", "broadcast", "sendrecv", "h2d_pinned", "d2h_pinned"]
    assert len(res["omitted"]) == 1
    assert res["omitted"][0]["sequence"] == 7
    # Host PCIe probe matches max observed payload (16 MiB)
    h2d = [item for item in res["layouts"] if item["operation"] == "h2d_pinned"][0]
    assert h2d["logical_bytes"] == 16777216
    assert pytest.approx(h2d["logical_mib"], rel=1e-6) == 16.0
    assert calibration.busbw_factor("allreduce", 2) == 1.0
    assert calibration.busbw_factor("allgather", 2) == 0.5


def test_host_system_snapshot_returns_valid_ddr_and_cpu():
    snap = calibration.host_system_snapshot()
    assert snap["status"] == "observed"
    assert snap["ddr_total_gib"] > 0
    assert snap["ddr_available_gib"] >= 0
    assert snap["cpu_count_logical"] >= 1
