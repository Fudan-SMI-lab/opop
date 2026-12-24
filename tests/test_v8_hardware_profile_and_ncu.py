"""Day 2 CPU unit tests for 7-dim hardware_profile.py and ncu.py (with static fallback)."""
from __future__ import annotations

import json
import sqlite3
from types import SimpleNamespace

import pytest

from kernel_optimizer.project import hardware_profile, ncu, nsys


def _make_nsys_sqlite(path, *, rank: int, nccl_start_ns: int, nccl_end_ns: int,
                      pcie_tx: float, tensor_pct: float, sm_pct: float, dram_r: float):
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT)")
        db.execute("INSERT INTO StringIds VALUES "
                   "(1, 'ampere_bf16_gemm'), "
                   "(2, 'ncclDevKernel_AllReduce_Sum_bf16_RING_LL'), "
                   "(3, 'opop.phase:compute'), "
                   "(4, 'opop.phase:halo_exchange')")
        db.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL "
                   "(start INTEGER, end INTEGER, demangledName INTEGER, deviceId INTEGER, streamId INTEGER)")
        db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, 1, ?, 7)", (1_000_000, 3_000_000, rank))
        db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?, ?, 2, ?, 8)", (nccl_start_ns, nccl_end_ns, rank))
        db.execute("CREATE TABLE NVTX_EVENTS (start INTEGER, end INTEGER, text TEXT, textId INTEGER, eventType INTEGER)")
        db.execute("INSERT INTO NVTX_EVENTS VALUES (1000000, ?, 'opop.project', NULL, 59)", (nccl_end_ns,))
        db.execute("INSERT INTO NVTX_EVENTS VALUES (1000000, 3000000, NULL, 3, 59)")
        db.execute("INSERT INTO NVTX_EVENTS VALUES (?, ?, NULL, 4, 59)", (nccl_start_ns, nccl_end_ns))
        db.execute("CREATE TABLE TARGET_INFO_GPU_METRICS (metricId INTEGER, metricName TEXT)")
        db.executemany("INSERT INTO TARGET_INFO_GPU_METRICS VALUES (?, ?)", [
            (10, "Tensor Active [Throughput %]"),
            (11, "SMs Active [Throughput %]"),
            (12, "Unallocated Warps in Active SMs [Throughput %]"),
            (99, "Unallocated Warps in Active SMs [Avg]"),
            (13, "DRAM Read Bandwidth [Throughput %]"),
            (14, "DRAM Write Bandwidth [Throughput %]"),
            (15, "PCIe TX Throughput [Throughput %]"),
            (16, "PCIe RX Throughput [Throughput %]"),
            (17, "Async Copy Engine Active 0 [Throughput %]"),
            (98, "Async Copy Engine Active 0 [Cycles Active]"),
        ])
        db.execute("CREATE TABLE GPU_METRICS (timestamp INTEGER, typeId INTEGER, metricId INTEGER, value REAL)")
        rows = []
        # Compute window samples
        for ts in range(1_100_000, 3_000_000, 200_000):
            rows += [(ts, rank, 10, 62.0), (ts, rank, 11, 80.0), (ts, rank, 12, 10.0), (ts, rank, 99, 999999.0),
                     (ts, rank, 13, 45.0), (ts, rank, 14, 20.0), (ts, rank, 15, 2.0), (ts, rank, 16, 2.0), (ts, rank, 17, 0.0), (ts, rank, 98, 50000.0)]
        # Halo / PCIe-bound comm window samples
        for ts in range(nccl_start_ns + 100_000, nccl_end_ns, 200_000):
            rows += [(ts, rank, 10, tensor_pct), (ts, rank, 11, sm_pct), (ts, rank, 12, 70.0), (ts, rank, 99, 888888.0),
                     (ts, rank, 13, dram_r), (ts, rank, 14, 10.0), (ts, rank, 15, pcie_tx), (ts, rank, 16, 85.0), (ts, rank, 17, 0.0), (ts, rank, 98, 12345.0)]
        db.executemany("INSERT INTO GPU_METRICS VALUES (?, ?, ?, ?)", rows)
    return nsys.normalize(path)


def test_build_hardware_profile_7dim_slack_comm_split_and_budget(tmp_path):
    # Rank 0 NCCL = 8.0 ms, Rank 1 NCCL = 9.5 ms -> T_exec = 8.0 ms, T_wait = 1.5 ms
    r0 = _make_nsys_sqlite(tmp_path / "r0.sqlite", rank=0, nccl_start_ns=3_000_000, nccl_end_ns=11_000_000,
                           pcie_tx=92.0, tensor_pct=8.0, sm_pct=15.0, dram_r=18.0)
    r0["rank"] = 0
    r1 = _make_nsys_sqlite(tmp_path / "r1.sqlite", rank=1, nccl_start_ns=3_000_000, nccl_end_ns=12_500_000,
                           pcie_tx=90.0, tensor_pct=7.0, sm_pct=14.0, dram_r=17.0)
    r1["rank"] = 1

    discovery = {
        "revision": "rev-clean",
        "communication": {
            "capabilities": [
                {"fields": [{"name": "peer_access.0.1", "value": 0.0}],
                 "tools": {"nsys": {"status": "available"}, "ncu": {"status": "available"},
                           "pmu_counters": {"status": "available"},
                           "symmetric_memory": {"status": "unavailable"},
                           "host_system": {"status": "observed", "ddr_total_gib": 128.0, "ddr_available_gib": 112.0,
                                           "ddr_used_pct": 12.5, "cpu_count_logical": 32, "cpu_util_pct": 8.0, "shm_free_gib": 63.0}}},
                {"fields": [{"name": "peer_access.1.0", "value": 0.0}], "tools": {}},
            ],
            "ranks": [{
                "rank": 0,
                "collectives": [{"operation": "allreduce", "dtype": "BFloat16", "logical_input_bytes": 16 * 1024 * 1024}],
            }],
        },
    }
    calibration_obs = {
        "status": "observed",
        "ranks": [{
            "rows": [
                {"operation": "allreduce", "dtype": "BFloat16", "logical_bytes": 16 * 1024 * 1024,
                 "status": "observed", "median_completion_ms": 7.6, "busbw_gbps": 21.0,
                 "logical_payload_bytes_per_second": (16 * 1024 * 1024) / 0.0076},
                {"operation": "h2d_pinned", "dtype": "Float", "logical_bytes": 16 * 1024 * 1024,
                 "status": "observed", "median_completion_ms": 0.63, "effective_payload_gbps": 26.7, "busbw_gbps": 26.7},
                {"operation": "d2h_pinned", "dtype": "Float", "logical_bytes": 16 * 1024 * 1024,
                 "status": "observed", "median_completion_ms": 0.64, "effective_payload_gbps": 26.3, "busbw_gbps": 26.3},
            ],
        }],
    }
    baseline_eval = {
        "ranks": [
            {"rank": 0, "result": {"metrics": {
                "framework.elapsed_ms": 11.4,
                "framework.lifecycle_peak_allocated_bytes": 4 * 1024**3,
                "framework.total_memory_bytes": 24 * 1024**3,
                "step_ms": 11.4,
            }}},
            {"rank": 1, "result": {"metrics": {
                "framework.elapsed_ms": 11.6,
                "framework.lifecycle_peak_allocated_bytes": 4 * 1024**3,
                "framework.total_memory_bytes": 24 * 1024**3,
                "step_ms": 11.6,
            }}},
        ],
    }

    profile = hardware_profile.build_hardware_profile(
        discovery=discovery,
        nsys_obs={"status": "observed", "ranks": [r0, r1]},
        calibration_obs=calibration_obs,
        baseline_eval=baseline_eval,
    )

    # Strict <20 KB budget (even pretty-printed with indent=2!)
    raw_bytes = len(json.dumps(profile, indent=2).encode("utf-8"))
    assert raw_bytes <= hardware_profile.MAX_PROFILE_BYTES
    # Unallocated warps must strictly stay in [0, 100]% (not [Avg]=888888!) and DRAM Read Bandwidth matched!
    r0_proj = profile["resource_slack_matrix"][0]["phases"][0]["dimensions"]
    assert 0.0 <= r0_proj["2_simt_sm"]["unallocated_warps_pct"] <= 100.0
    assert r0_proj["3_hbm_bandwidth"]["dram_read_pct"] is not None

    # Capabilities Card
    cap = profile["capabilities"]
    assert cap["world_size"] == 2
    assert cap["p2p_available"] is False
    assert cap["l3_in_kernel_comm_feasible"] is False
    assert cap["pmu_available"] is True
    assert cap["calibrated_pinned_h2d_gbps"] == 26.7
    assert cap["host_ddr_available_gib"] == 112.0

    # Communication Three-Way Split: T_exec=8.0, T_wait=1.5, T_wire_est=7.6
    comm = profile["communication_accounting"]
    assert comm["status"] == "observed"
    assert pytest.approx(comm["total_t_exec_ms"], abs=1e-3) == 8.0
    assert pytest.approx(comm["total_t_wait_max_ms"], abs=1e-3) == 1.5
    assert pytest.approx(comm["total_t_wire_est_ms"], abs=1e-3) == 7.6
    assert 0.9 <= comm["wire_vs_exec_ratio"] <= 1.0

    # Critical Path Exposure
    cp = profile["critical_path"]
    assert cp["status"] == "observed"
    assert cp["max_comm_exposure_pct"] > 75.0

    # 7-Dim Slack Matrix on halo_exchange phase exposes PCIe bottleneck + Tensor/HBM/DDR surplus!
    rank0_phases = {p["window"]: p for p in profile["resource_slack_matrix"][0]["phases"]}
    halo = rank0_phases["phase:halo_exchange"]
    assert "5_interconnect" in halo["bottleneck_resources"]
    assert "1_tensor_compute" in halo["surplus_resources"]
    assert "4_hbm_capacity" in halo["surplus_resources"]
    assert "7_host_ddr_and_cpu" in halo["surplus_resources"]
    assert halo["dimensions"]["4_hbm_capacity"]["free_gib"] == 20.0
    assert halo["dimensions"]["7_host_ddr_and_cpu"]["pinned_h2d_gbps"] == 26.7

    # Profile delta computation
    after = json.loads(json.dumps(profile))
    after["communication_accounting"]["total_t_exec_ms"] = 3.0
    after["critical_path"]["max_rank_wall_ms"] = 6.5
    after["resource_slack_matrix"][0]["phases"][0]["dimensions"]["5_interconnect"]["pcie_tx_pct"] = 35.0
    delta = hardware_profile.profile_delta(profile, after)
    assert delta["status"] == "observed"
    assert delta["delta_comm_exec_ms"] == -5.0
    assert delta["delta_pcie_tx_pct"] < 0


def test_ncu_parse_csv_and_permission_denied_fallback(tmp_path, monkeypatch):
    sample_csv = """==PROF== Connected to process 1234
"ID","Process ID","Kernel Name","Grid Size","Block Size","Section Name","Metric Name","Metric Unit","Metric Value"
"0","1234","triton_compress_kernel","(256, 1, 1)","(128, 1, 1)","GPU Speed Of Light Throughput","Duration","usecond","450.0"
"0","1234","triton_compress_kernel","(256, 1, 1)","(128, 1, 1)","GPU Speed Of Light Throughput","Compute (SM) Throughput","%","18.5"
"0","1234","triton_compress_kernel","(256, 1, 1)","(128, 1, 1)","GPU Speed Of Light Throughput","Memory Throughput","%","78.2"
"0","1234","triton_compress_kernel","(256, 1, 1)","(128, 1, 1)","Memory Workload Analysis","Memory Throughput","byte/s","910206840390.88"
"0","1234","triton_compress_kernel","(256, 1, 1)","(128, 1, 1)","GPU Speed Of Light Throughput","DRAM Throughput","%","74.1"
"0","1234","triton_compress_kernel","(256, 1, 1)","(128, 1, 1)","Compute Workload Analysis","Executed Ipc Active","inst/cycle","0.44"
"0","1234","triton_compress_kernel","(256, 1, 1)","(128, 1, 1)","Warp State Statistics","Warp Cycles Per Issued Instruction","cycle","101.86"
"0","1234","triton_compress_kernel","(256, 1, 1)","(128, 1, 1)","Memory Workload Analysis","L1/TEX Hit Rate","%","22.0"
"0","1234","triton_compress_kernel","(256, 1, 1)","(128, 1, 1)","Memory Workload Analysis","L2 Hit Rate","%","41.5"
"0","1234","triton_compress_kernel","(256, 1, 1)","(128, 1, 1)","Launch Statistics","Registers Per Thread","register/thread","64"
"0","1234","triton_compress_kernel","(256, 1, 1)","(128, 1, 1)","Warp State Statistics","Stall Long Scoreboard","inst","12.4"
"0","1234","triton_compress_kernel","(256, 1, 1)","(128, 1, 1)","Warp State Statistics","Stall Wait","inst","3.1"
"0","1234","triton_compress_kernel","(256, 1, 1)","(128, 1, 1)","Warp State Statistics","Stall Barrier","inst","1.2"
"""
    parsed = ncu.parse_csv(sample_csv)
    assert parsed["status"] == "observed"
    assert len(parsed["kernels"]) == 1
    k = parsed["kernels"][0]
    assert k["kernel_name"] == "triton_compress_kernel"
    assert pytest.approx(k["duration_ms"], abs=1e-5) == 0.45
    assert k["memory_sol_pct"] == 78.2
    assert k["memory_throughput_gbps"] == 910.21
    assert k["ipc_active"] == 0.44
    assert k["warp_cycles_per_issue"] == 101.86
    assert k["compute_sol_pct"] == 18.5
    assert k["bound_classification"] == "memory_bound"
    assert k["registers_per_thread"] == 64
    assert k["top_warp_stalls"][0]["reason"] == "Stall Long Scoreboard"

    # infer_top_kernel_regex skips NCCL and extracts the dominant compute/memory kernel symbol
    inferred = ncu.infer_top_kernel_regex({
        "critical_path": {"ranks": [{"top_kernels": [
            {"name": "ncclDevKernel_SendRecv(ncclDevKernelArgsStorage<4096ul>)", "total_ms": 80.0},
            {"name": "void cutlass::Kernel<cutlass_80_tensorop>(Params)", "total_ms": 22.0},
        ]}]}
    })
    assert inferred == "cutlass::Kernel"

    # Permission denied triggers graceful fallback via cuobjdump
    (tmp_path / "ncu-rank-0.csv").write_text("==ERROR== ERR_NVGPUCTRPERM: Permission denied\n")
    cubin = tmp_path / "my_kernel.cubin"
    cubin.write_bytes(b"fake-cubin")
    monkeypatch.setattr(ncu.subprocess, "run", lambda *a, **k: SimpleNamespace(
        returncode=0,
        stdout="Function triton_compress_kernel:\n REG:48 STACK:0 SHARED:8192 LOCAL:0 CONSTANT[0]:384\n",
        stderr="",
    ))
    rep = ncu.collect_rank_reports(tmp_path, [0], cuobjdump_tool="cuobjdump")
    assert rep["status"] == "observed"
    assert rep["source"] == "static_cuobjdump_fallback"
    assert rep["pmu_status"] == "permission_denied"
    assert rep["kernels"][0]["registers_per_thread"] == 48
    assert rep["kernels"][0]["shared_mem_kib"] == 8.0
