"""P0 unit tests:
1. Fixed-partner single-axis slopes & performance vs. resource slope separation.
2. Strict consensus-checked held-out generalization gate negative controls.
3. Hardware profile DMA traffic accounting, disentangled interconnect regime,
   and per-rank aligned profile_delta with slowest-rank switch detection.
4. Table 2 2x2 (S x P) controlled ablation byte-level isolation & no-timing check.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from kernel_optimizer.config import AppConfig
from kernel_optimizer.evaluation.task_eval import TaskEvaluation
from kernel_optimizer.project import (
    evaluation,
    evidence_view,
    hardware_profile,
    nsys,
    optimizer_check,
    project_slopes,
)
from kernel_optimizer.tuning.objective import Objective


def test_fixed_partner_all_pairs_and_performance_vs_resource_slope_split():
    """Non-adjacent observations sharing fixed partners must still pair along each axis,
    and performance_slopes must remain strictly disjoint from resource_slopes.
    """
    objective = Objective(direction="minimize", label="step_ms", unit="ms")
    resource_fields = {
        "comm_mib": {"unit": "MiB", "kind": "volume", "scope": "halo exchange"},
        "peak_hbm_gib": {"unit": "GiB", "kind": "gauge", "scope": "allocator"},
    }
    # Deliberately interleaved Optuna order so fixed-partner neighbors are NOT adjacent!
    observations = [
        {"params": {"own_factor": 2, "peer_factor": 4},
         "result": TaskEvaluation(valid=True, score=40.0, metrics={"step_ms": 40.0, "comm_mib": 16.0, "peak_hbm_gib": 2.0})},
        {"params": {"own_factor": 4, "peer_factor": 4},
         "result": TaskEvaluation(valid=True, score=30.0, metrics={"step_ms": 30.0, "comm_mib": 16.0, "peak_hbm_gib": 1.8})},
        {"params": {"own_factor": 2, "peer_factor": 8},
         "result": TaskEvaluation(valid=True, score=24.0, metrics={"step_ms": 24.0, "comm_mib": 8.0, "peak_hbm_gib": 2.0})},
        {"params": {"own_factor": 2, "peer_factor": 16},
         "result": TaskEvaluation(valid=True, score=18.0, metrics={"step_ms": 18.0, "comm_mib": 4.0, "peak_hbm_gib": 2.0})},
    ]
    responses = project_slopes.compute_single_axis_responses(
        observations, objective=objective, resource_fields=resource_fields, candidate_id="m3-parent",
    )
    # Expect 3 single-axis fixed-partner neighbor pairs:
    # 1) own_factor: 2 -> 4 (with peer_factor=4)
    # 2) peer_factor: 4 -> 8 (with own_factor=2) -- NOT adjacent in original list!
    # 3) peer_factor: 8 -> 16 (with own_factor=2)
    keys = [(r["axis"], r["fixed_partners"], r["a_params"]["values"][r["axis"]], r["b_params"]["values"][r["axis"]])
            for r in responses]
    assert ("own_factor", {"peer_factor": 4}, 2, 4) in keys
    assert ("peer_factor", {"own_factor": 2}, 4, 8) in keys
    assert ("peer_factor", {"own_factor": 2}, 8, 16) in keys
    assert len(responses) == 3

    views = project_slopes.split_slope_views(responses, resource_fields=resource_fields)
    perf = views["performance_slopes"]
    res = views["resource_slopes"]
    assert perf["count"] == 3
    # Zero resource keys leak into performance_slopes
    for row in perf["pairs"]:
        assert "resource_deltas" not in row
        assert "resource_slopes" not in row
        assert "delta_r" not in row
    # Resource slopes accurately compute dJ / d(comm_mib):
    # peer_factor 4->8: dJ = -16.0 ms, d(comm_mib) = -8.0 MiB => slope = +2.0 ms/MiB
    p48 = [r for r in res["pairs"] if r["axis"] == "peer_factor" and r["a_value"] == 4 and r["resource"] == "comm_mib"][0]
    assert pytest.approx(p48["delta_j"], abs=1e-6) == -16.0
    assert pytest.approx(p48["delta_r"], abs=1e-6) == -8.0
    assert pytest.approx(p48["resource_slope_dj_per_dr"], abs=1e-6) == 2.0
    assert p48["unit"] == "MiB"


def test_held_out_validation_strict_negative_controls(tmp_path):
    """When held_out_validation=true, missing callback, empty list, missing ref file,
    count mismatch, or sample_id mismatch MUST all return valid=False (never all([])==True).
    """
    base_req = {
        "source_root": str(tmp_path), "entry": "opop_adapter.py", "files": ["opop_adapter.py"],
        "goal": "minimize latency_ms", "objective": {"name": "latency_ms", "direction": "minimize"},
        "workload": {"n": 4},
        "quality": {"mode": "task_metric", "metric": "nrmse", "max_error": 0.01, "held_out_validation": True},
        "devices": ["cpu"], "communication": "off", "warmup": 0, "repeats": 3, "continuous_steps": 2,
        "lease_dir": str(tmp_path / "leases"),
    }

    def _run(adapter_code: str, action: str, ref_dir: Path, out_dir: Path):
        adapter_path = out_dir / "opop_adapter.py"
        out_dir.mkdir(parents=True, exist_ok=True)
        adapter_path.write_text(adapter_code, encoding="utf-8")
        ctx = {
            "rank": 0, "world_size": 1, "device": "cpu", "output": str(out_dir),
            "binding": {"requested_devices": ["cpu"]},
            "parameters": {"request": base_req, "adapter": str(adapter_path), "action": action,
                           "reference_dir": str(ref_dir), "bundles": []},
        }
        return evaluation.worker_entry(ctx)

    base_adapter = """
import torch, torch.nn as nn
class M(nn.Module):
    def forward(self, x): return x * 2.0
def prepare(ctx, req): return {"model": M(), "x": torch.tensor([1.0, 2.0, 3.0, 4.0])}
def reset(s): pass
def run(s): return s["model"](s["x"])
def observe(s, r): return r
def metrics(s, r, ms): return {"latency_ms": ms}
def models(s): return {"m": s["model"]}
"""
    # 1. Missing callback during controls -> must fail!
    res_no_cb_ctrl = _run(base_adapter, "controls", tmp_path / "c1", tmp_path / "c1")
    assert res_no_cb_ctrl["valid"] is False
    assert res_no_cb_ctrl["failure"] == "missing_held_out_observations_callback"

    # 2. Empty held_out_observations during controls -> must fail!
    empty_adapter = base_adapter + "\ndef held_out_observations(s, fn): return []\n"
    res_empty_ctrl = _run(empty_adapter, "controls", tmp_path / "c2", tmp_path / "c2")
    assert res_empty_ctrl["valid"] is False
    assert res_empty_ctrl["failure"] == "empty_held_out_observations"

    # 3. Valid keyed held_out controls succeeds
    good_adapter = base_adapter + """
def held_out_observations(s, fn):
    return [{"sample_id": "ho_0", "val": s["model"](torch.tensor([5.0, 6.0, 7.0, 8.0]))},
            {"sample_id": "ho_1", "val": s["model"](torch.tensor([-1.0, 2.0, -3.0, 4.0]))}]
"""
    good_ctrl_dir = tmp_path / "c_good"
    res_good_ctrl = _run(good_adapter, "controls", good_ctrl_dir, good_ctrl_dir)
    assert res_good_ctrl["valid"] is True

    # 4. Evaluate with missing held-out reference file -> must fail!
    (good_ctrl_dir / "held-out-reference-rank-0.pt").rename(good_ctrl_dir / "held-out-reference-rank-0.pt.bak")
    res_missing_ref = _run(good_adapter, "evaluate", good_ctrl_dir, tmp_path / "e_missing_ref")
    assert res_missing_ref["valid"] is False
    assert res_missing_ref["held_out_failure"] == "missing_held_out_reference_file"
    (good_ctrl_dir / "held-out-reference-rank-0.pt.bak").rename(good_ctrl_dir / "held-out-reference-rank-0.pt")

    # 5. Evaluate returning empty list -> must fail!
    res_empty_eval = _run(empty_adapter, "evaluate", good_ctrl_dir, tmp_path / "e_empty")
    assert res_empty_eval["valid"] is False
    assert res_empty_eval["held_out_failure"] == "empty_held_out_observations"

    # 6. Evaluate returning wrong count -> must fail!
    short_adapter = base_adapter + """
def held_out_observations(s, fn):
    return [{"sample_id": "ho_0", "val": s["model"](torch.tensor([5.0, 6.0, 7.0, 8.0]))}]
"""
    res_short = _run(short_adapter, "evaluate", good_ctrl_dir, tmp_path / "e_short")
    assert res_short["valid"] is False
    assert "held_out_count_mismatch" in res_short["held_out_failure"]

    # 7. Evaluate returning swapped sample_id -> must fail!
    bad_id_adapter = base_adapter + """
def held_out_observations(s, fn):
    return [{"sample_id": "WRONG_ID", "val": s["model"](torch.tensor([5.0, 6.0, 7.0, 8.0]))},
            {"sample_id": "ho_1", "val": s["model"](torch.tensor([-1.0, 2.0, -3.0, 4.0]))}]
"""
    res_bad_id = _run(bad_id_adapter, "evaluate", good_ctrl_dir, tmp_path / "e_bad_id")
    assert res_bad_id["valid"] is False
    assert res_bad_id["held_out_checks"][0]["passed"] is False

    # 8. Evaluate matching everything -> passes!
    res_ok = _run(good_adapter, "evaluate", good_ctrl_dir, tmp_path / "e_ok")
    assert res_ok["valid"] is True
    assert len(res_ok["held_out_checks"]) == 2
    assert all(c["passed"] for c in res_ok["held_out_checks"])


def test_hardware_profile_dma_traffic_regime_and_multirank_delta(tmp_path):
    """Verify DMA bytes/overlap, exposure vs wire regime separation, and per-rank profile_delta."""
    def _make_rank_db(path: Path, rank: int, wall_end_ns: int, pcie_pct: float, include_dma: bool):
        with sqlite3.connect(path) as db:
            db.execute("CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT)")
            db.execute("INSERT INTO StringIds VALUES (1, 'compute_kernel'), (2, 'ncclDevKernel_AllReduce_Sum')")
            db.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL "
                       "(start INTEGER, end INTEGER, demangledName INTEGER, deviceId INTEGER, streamId INTEGER)")
            db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (1000000, 3000000, 1, ?, 7)", (rank,))
            db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (3000000, ?, 2, ?, 8)", (wall_end_ns, rank))
            db.execute("CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (start INTEGER, end INTEGER, bytes INTEGER, copyKind INTEGER)")
            if include_dma:
                # 8 MiB H2D overlapped with compute [1.5ms, 2.5ms] + 4 MiB D2H exposed [wall_end, wall_end+1ms]
                db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (1500000, 2500000, ?, 1)", (8 * 1024 * 1024,))
                db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (?, ?, ?, 2)", (wall_end_ns, wall_end_ns + 1_000_000, 4 * 1024 * 1024))
            db.execute("CREATE TABLE NVTX_EVENTS (start INTEGER, end INTEGER, text TEXT, textId INTEGER, eventType INTEGER)")
            proj_end = wall_end_ns + (1_000_000 if include_dma else 0)
            db.execute("INSERT INTO NVTX_EVENTS VALUES (1000000, ?, 'opop.project', NULL, 59)", (proj_end,))
            db.execute("CREATE TABLE TARGET_INFO_GPU_METRICS (metricId INTEGER, metricName TEXT)")
            db.executemany("INSERT INTO TARGET_INFO_GPU_METRICS VALUES (?, ?)", [
                (10, "Tensor Active [Throughput %]"),
                (15, "PCIe TX Throughput [Throughput %]"),
            ])
            db.execute("CREATE TABLE GPU_METRICS (timestamp INTEGER, typeId INTEGER, metricId INTEGER, value REAL)")
            db.executemany("INSERT INTO GPU_METRICS VALUES (?, ?, ?, ?)", [
                (2_000_000, rank, 10, 20.0),
                (4_000_000, rank, 15, pcie_pct),
            ])
        row = nsys.normalize(path)
        row["rank"] = rank
        return row

    # Before: rank 1 is slowest (11ms), low PCIe PMU (25%) but high comm exposure (>70%)
    b0 = _make_rank_db(tmp_path / "b0.sqlite", 0, 10_000_000, pcie_pct=25.0, include_dma=False)
    b1 = _make_rank_db(tmp_path / "b1.sqlite", 1, 11_000_000, pcie_pct=25.0, include_dma=False)
    disc = {"revision": "rev-before", "communication": {"capabilities": [{"fields": [], "tools": {}}, {"fields": [], "tools": {}}], "ranks": []}}
    before = hardware_profile.build_hardware_profile(discovery=disc, nsys_obs={"status": "observed", "ranks": [b0, b1]})

    r0_inter = before["resource_slack_matrix"][0]["phases"][0]["dimensions"]["5_interconnect"]
    assert r0_inter["physical_link_pmu_status"] == "surplus"  # 25% raw PCIe PMU
    assert r0_inter["wire_bw_status"] == "surplus"  # No collective calibration proving wire saturation
    assert r0_inter["interconnect_regime"] == "exposure_overhead_or_latency_dominated"
    assert before["critical_path"]["slowest_rank"] == 1

    # Calibrated collective busbw saturation below pinned DMA ceiling (PCIe no-P2P SHM signature):
    # 16 MiB allreduce completing in 7.0 ms (~2.39 GB/s) when calibrated busbw is 2.50 GB/s
    # and pinned DMA is 12.0 GB/s MUST classify as saturated (collective_transport_saturated_below_dma_ceiling),
    # NOT "not_wire_saturated", even when raw physical PCIe PMU is only 15%!
    disc_cal = {
        "revision": "rev-cal",
        "communication": {
            "capabilities": [{"fields": [], "tools": {}}, {"fields": [], "tools": {}}],
            "ranks": [{"rank": 0, "collectives": [{"operation": "batch_isend_irecv", "dtype": "float32", "logical_input_bytes": 16 * 1024 * 1024}]}],
        },
    }
    cal_obs = {
        "status": "observed",
        "ranks": [{
            "rank": 0,
            "rows": [
                {"status": "observed", "operation": "allreduce", "logical_bytes": 16 * 1024 * 1024, "median_completion_ms": 6.7, "busbw_gbps": 2.5},
                {"status": "observed", "operation": "h2d_pinned", "logical_bytes": 16 * 1024 * 1024, "median_completion_ms": 1.3, "effective_payload_gbps": 12.0},
                {"status": "observed", "operation": "d2h_pinned", "logical_bytes": 16 * 1024 * 1024, "median_completion_ms": 1.3, "effective_payload_gbps": 12.0},
            ],
        }],
    }
    c0 = _make_rank_db(tmp_path / "c0.sqlite", 0, 10_000_000, pcie_pct=15.0, include_dma=False)
    c1 = _make_rank_db(tmp_path / "c1.sqlite", 1, 10_000_000, pcie_pct=15.0, include_dma=False)
    cal_prof = hardware_profile.build_hardware_profile(discovery=disc_cal, nsys_obs={"status": "observed", "ranks": [c0, c1]}, calibration_obs=cal_obs)
    cal_inter = cal_prof["resource_slack_matrix"][0]["phases"][0]["dimensions"]["5_interconnect"]
    assert cal_inter["physical_link_pmu_status"] == "surplus"
    assert cal_inter["wire_bw_status"] == "saturated"
    assert cal_inter["interconnect_regime"] == "collective_transport_saturated_below_dma_ceiling"
    assert cal_inter["transport_busbw_util_pct"] >= 85.0

    # After: rank 0 becomes slowest (9ms + 1ms DMA = 10ms vs rank 1 = 8ms + 1ms DMA = 9ms), with 12 MiB Host DMA!
    a0 = _make_rank_db(tmp_path / "a0.sqlite", 0, 9_000_000, pcie_pct=40.0, include_dma=True)
    a1 = _make_rank_db(tmp_path / "a1.sqlite", 1, 8_000_000, pcie_pct=40.0, include_dma=True)
    after = hardware_profile.build_hardware_profile(discovery={**disc, "revision": "rev-after"}, nsys_obs={"status": "observed", "ranks": [a0, a1]})
    dma_r0 = after["critical_path"]["ranks"][0]["dma_traffic"]
    assert dma_r0["h2d_mib"] == 8.0
    assert dma_r0["d2h_mib"] == 4.0
    assert dma_r0["total_host_dma_mib"] == 12.0
    assert dma_r0["memcpy_overlapped_compute_ms"] == 1.0
    assert dma_r0["memcpy_exposed_ms"] == 1.0

    delta = hardware_profile.profile_delta(before, after)
    assert delta["slowest_rank_before"] == 1
    assert delta["slowest_rank_after"] == 0
    assert delta["slowest_rank_switched"] is True
    assert delta["delta_dma_host_mib"] == 12.0
    assert len(delta["by_rank"]) == 2
    assert delta["by_rank"][0]["rank"] == 0 and delta["by_rank"][1]["rank"] == 1


def test_ablation_2x2_byte_level_isolation_and_no_timing_check(tmp_path):
    """Verify Table 2 2x2 (S x P) arms share byte-identical inputs except S and P,
    and optimizer_check refuses paired mode in quality-only ablation.
    """
    base_hp = {
        "schema_version": "hardware-profile.v1",
        "critical_path": {
            "max_rank_wall_ms": 137.0,
            "max_comm_exposure_pct": 85.0,
            "max_idle_gap_pct": 4.0,
            "ranks": [{"rank": 0, "window_wall_ms": 137.0, "comm_exposed_ms": 116.0,
                       "comm_critical_path_exposure_pct": 85.0, "compute_exposure_pct": 11.0, "idle_gap_pct": 4.0}],
        },
        "resource_slack_matrix": [{
            "rank": 0,
            "phases": [{
                "window": "project",
                "dimensions": {
                    "1_tensor_compute": {"mean_pct": 5.0, "status": "surplus"},
                    "5_interconnect": {"pcie_tx_pct": 91.0, "wire_bw_status": "saturated",
                                       "interconnect_regime": "wire_saturated", "status": "saturated"},
                },
                "bottleneck_resources": ["5_interconnect"],
                "surplus_resources": ["1_tensor_compute"],
            }],
        }],
        "interpretation": "Use resource_slack_matrix to pair saturated with surplus.",
    }
    base_inputs = {
        "request.json": '{"goal": "minimize step_ms"}',
        "source/model.py": "def f(x): return x",
        "hardware-profile.json": json.dumps(base_hp, indent=2),
        "performance-slopes.json": json.dumps({"schema_version": "performance-slopes.v1", "pairs": [{"axis": "k", "delta_j": -10.0}]}, indent=2),
        "resource-slopes.json": json.dumps({"schema_version": "resource-slopes.v1", "pairs": [{"axis": "k", "resource": "comm_mib", "resource_slope_dj_per_dr": 2.0}]}, indent=2),
    }

    arms = {}
    for arm_name in (
        "A_raw_perf_slopes",
        "B_slack_only",
        "C_resource_slopes_only",
        "D_slack_and_resource_slopes",
    ):
        cfg = AppConfig.model_validate({"project_defaults": {"ablation_arm": arm_name}})
        out_inp, _ = evidence_view.apply_ablation_arm(cfg, "optimizer", base_inputs, None)
        arms[arm_name] = out_inp

    audit = evidence_view.audit_ablation_isolation(arms)
    assert audit["isolated"] is True
    # Confirm raw numeric readings survived stripping in Arm A/C!
    hp_a = json.loads(arms["A_raw_perf_slopes"]["hardware-profile.json"])
    assert hp_a["resource_slack_matrix"][0]["phases"][0]["dimensions"]["5_interconnect"]["pcie_tx_pct"] == 91.0
    assert "status" not in hp_a["resource_slack_matrix"][0]["phases"][0]["dimensions"]["5_interconnect"]
    assert "bottleneck_resources" not in hp_a["resource_slack_matrix"][0]["phases"][0]

    # Confirm optimizer_check refuses --mode paired when allowed_modes=["quality"]
    ctx_path = tmp_path / "ctx.json"
    ctx_path.write_text(json.dumps({
        "run": str(tmp_path), "parent": "p0", "allowed_scopes": ["joint"],
        "eligible_groups": ["g0"], "allowed_modes": ["quality"], "no_timing": True,
        "request_sha256": "x", "discovery_sha256": "y",
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="disabled for this trial"):
        optimizer_check.check(ctx_path, tmp_path, {}, mode="paired")
