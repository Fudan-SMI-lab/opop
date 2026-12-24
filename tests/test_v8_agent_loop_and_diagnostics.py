"""Day 3a tests for v8 optimizer_diagnostics, joint_optimizer wiring,
mechanism ledger anti-repetition, and raw-vs-v8 ablation isolation.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from kernel_optimizer.config import AppConfig
from kernel_optimizer.project import (
    evidence_view,
    feedback,
    joint_optimizer,
    optimizer_diagnostics,
)
from kernel_optimizer.project.search import ProjectSearch
from kernel_optimizer.store.run_store import RunStore


def _make_v8_search(tmp_path: Path, *, diagnostics: bool = True, ledger: bool = True, decoupled: bool = True):
    from kernel_optimizer.models.contract_common import FileRef
    from kernel_optimizer.models.objective import AggregationSpec, ObjectiveSpec, RequiredMetric
    from kernel_optimizer.models.project import (
        CallSite, ExecutionPlan, GroupRegistry, GroupSpec, ProjectContract, ProjectRevision,
    )
    from kernel_optimizer.project.request import ProjectRequest

    cfg = AppConfig.model_validate({
        "project_defaults": {
            "optimization_mode": "joint",
            "optimizer_diagnostics": diagnostics,
            "optimizer_diagnostics_budget": 2,
            "decoupled_profiling": decoupled,
            "mechanism_ledger": ledger,
        }
    })
    adapter = b"# original adapter\n"
    store = RunStore.create(tmp_path, "runstore", {})
    adapter_ref = store.put_artifact(adapter, "opop_adapter.py")
    parent = ProjectRevision(
        id="parent-v8", parent_id=None, anchor_id="anchor",
        contract_ref="contract-1", plan_ref="plan-1", registry_ref="registry-1",
        files=(FileRef(path="opop_adapter.py", content_ref=adapter_ref,
                       sha256=hashlib.sha256(adapter).hexdigest()),),
    )
    contract = ProjectContract(
        id="contract-1", goal="minimize step_ms",
        objective=ObjectiveSpec(
            name="step_ms", unit="ms", direction="minimize",
            required_metrics=(RequiredMetric(name="step_ms", unit="ms"),),
            aggregation=AggregationSpec(kind="sum"),
        ),
        workload={"batch": 2}, quality={"atol": 1e-4, "rtol": 1e-4},
        completion="run", invariants=("inv-1",), state_protocol="run", world_size=2,
    )
    registry = GroupRegistry(id="registry-1", plan_id="plan-1",
                             groups=(GroupSpec(id="g0", calls=("call-a",), semantics="comm"),))
    plan = ExecutionPlan(id="plan-1",
                         calls=(CallSite(id="call-a", phase="run", kind="functional", target="c10d.allreduce"),))
    models = {ProjectContract: contract, GroupRegistry: registry, ExecutionPlan: plan}

    class Revisions:
        def current(self):
            return parent

        def load(self, ref, model):
            return models[model]

        def bundle(self, ident):
            raise AssertionError(f"unexpected bundle {ident}")

        def stage(self, bundle):
            return parent.model_copy(update={"id": "staged-" + bundle.id, "parent_id": parent.id})

    search = ProjectSearch.__new__(ProjectSearch)
    search.config, search.output, search.store, search.revisions = cfg, tmp_path, store, Revisions()
    search.request = ProjectRequest(
        source_root=tmp_path, entry="run.py", files=["run.py"], goal="minimize step_ms",
        objective={"name": "step_ms", "direction": "minimize"}, workload={"batch": 2},
        quality={"atol": 1e-4, "rtol": 1e-4}, devices=["0", "1"], lease_dir=tmp_path / "leases",
    )
    search.prepared = {"revision": "parent-v8", "evaluation": {"ranks": [
        {"rank": 0, "result": {"metrics": {"step_ms": 12.0}}},
        {"rank": 1, "result": {"metrics": {"step_ms": 12.2}}},
    ]}}
    discovery = {
        "revision": "parent-v8", "plan": "plan-1", "registry": "registry-1",
        "profiling_mode": "decoupled_pass1_structure_only",
        "groups": [{"id": "g0", "calls": ["call-a"], "semantics": "comm", "kind": "functional",
                    "invocations": 4, "ranks": [0, 1], "targets": ["c10d.allreduce"], "phases": ["run"],
                    "timing_status": "withheld_pass1_hooked"}],
        "calls": [{"id": "call-a", "phase": "run", "kind": "functional", "target": "c10d.allreduce",
                   "parents": [], "semantics": "comm", "signatures": [], "attributes": {},
                   "ranks": [0, 1], "count": 4}],
        "coverage": [], "communication": {}, "call_resources": {}, "unknown_dependencies": [],
        "hardware_profile": {
            "schema_version": "hardware-profile.v1",
            "critical_path": {"max_rank_wall_ms": 12.0, "max_comm_exposure_pct": 80.0, "max_idle_gap_pct": 5.0},
            "communication_accounting": {"total_t_exec_ms": 9.0, "total_t_wait_max_ms": 1.0},
            "resource_slack_matrix": [{"rank": 0, "phases": [{"window": "project", "dimensions": {
                "1_tensor_compute": {"mean_pct": 8.0},
                "2_simt_sm": {"sm_active_pct": 14.0},
                "3_hbm_bandwidth": {"dram_max_pct": 20.0},
                "4_hbm_capacity": {"peak_allocated_gib": 4.0},
                "5_interconnect": {"pcie_tx_pct": 92.0, "pcie_rx_pct": 88.0},
            }, "bottleneck_resources": ["5_interconnect"], "surplus_resources": ["1_tensor_compute"]}]}],
        },
    }
    (tmp_path / "request.json").write_text(search.request.model_dump_json(indent=2), encoding="utf-8")
    (tmp_path / "discovery.json").write_text(json.dumps(discovery), encoding="utf-8")
    return search, parent


def test_joint_trial_delivers_v8_hardware_profile_diagnostics_and_ledger(tmp_path, monkeypatch):
    from contextlib import nullcontext

    search, parent = _make_v8_search(tmp_path, diagnostics=True, ledger=True, decoupled=True)
    # Seed one prior rejected trial on axis C so mechanism ledger tracks it.
    prior_dir = tmp_path / "trials" / "joint-prev1"
    prior_dir.mkdir(parents=True)
    (prior_dir / "result.json").write_text(json.dumps({
        "trial": "joint-prev1",
        "bundle": {"id": "joint-prev1", "parent_revision": parent.id},
        "selection": {"scope": "joint", "hypothesis": "async stream overlap"},
        "proposal": {"implementation": "distributed", "resource_axes": ["C_temporal_overlap"]},
        "decision": {"accepted": False, "reasons": ["paired_gain_not_above_noise"]},
        "measurement": {"objective": 11.9, "reference": 12.0, "paired_gains": [0.1, 0.1]},
        "resources": {"hardware_delta": {"delta_comm_wait_ms": -0.5, "delta_pcie_tx_pct": 0.0}},
    }), encoding="utf-8")

    captured = []

    class FakeAgent:
        def __init__(self, runtime, store):
            pass

        def generate(self, role, inputs, instructions, outputs, feedback=None, validator=None):
            d = tmp_path / "gen-out"
            d.mkdir()
            captured.append({"role": role, "inputs": dict(inputs), "prompt": instructions})
            (d / "selection.json").write_text(json.dumps({
                "scope": "joint", "groups": ["g0"], "affected_calls": ["call-a"],
                "rationale": "compress before pcie", "hypothesis": "axis A compute-for-bw",
            }), encoding="utf-8")
            (d / "candidate.py").write_text("def build(context):\n    return {'call-a': context['references']['call-a']}\n", encoding="utf-8")
            (d / "proposal.json").write_text(json.dumps({
                "implementation": "composite", "replacement_calls": ["call-a"],
                "rationale": "fused compress + comm", "setup_work": "none", "quality_risks": [],
                "parameter_space": {}, "resource_axes": ["A_eliminate_compress", "C_temporal_overlap"],
                "hypothesis_portfolio": [
                    {"axis": "A_eliminate_compress", "est_net_gain_ms": 4.2},
                    {"axis": "B_tier_device_shift", "est_net_gain_ms": 0.5},
                ],
            }), encoding="utf-8")
            if validator:
                validator(d)
            return d, {"role": role, "session": "s1", "generations": 1}

    monkeypatch.setattr(joint_optimizer, "Runtime", lambda *a, **k: nullcontext(None))
    monkeypatch.setattr(joint_optimizer, "ProjectAgents", FakeAgent)
    monkeypatch.setattr(search, "_evaluate_generated", lambda bundle, metadata, discovery: (bundle, metadata))

    bundle, metadata = joint_optimizer.joint_trial(search, allowed_scopes=("group", "joint", "region", "execution_plan"), feedback=None)
    assert len(captured) == 1
    inputs = captured[0]["inputs"]
    assert "hardware-profile.json" in inputs
    assert "optimizer-diagnostics.json" in inputs
    assert "optimizer-diagnostics-contract.md" in inputs
    assert "mechanism-ledger.json" in inputs
    assert "optimizer-diagnostics.json" in captured[0]["prompt"]

    ledger = json.loads(inputs["mechanism-ledger.json"])
    assert ledger["tried_axes_on_current_parent"] == ["C_temporal_overlap"]
    assert "A_eliminate_compress" in ledger["unexplored_axes_on_current_parent"]
    assert "C_temporal_overlap" not in ledger["unexplored_axes_on_current_parent"]

    # Raw ablation view cleanly withholds hardware-profile.json
    raw_cfg = AppConfig.model_validate({"project_defaults": {"communication_evidence": "raw"}})
    raw_inputs, _ = evidence_view.role_inputs(raw_cfg, "optimizer", inputs, None)
    assert "hardware-profile.json" not in raw_inputs
    assert "communication-ownership.json" not in raw_inputs


def test_optimizer_diagnostics_enforces_budget_and_non_acceptance(tmp_path, monkeypatch):
    search, parent = _make_v8_search(tmp_path, diagnostics=True)
    trial_root = tmp_path / "trials" / "joint-diag-test"
    trial_root.mkdir(parents=True)
    cap = json.loads(optimizer_diagnostics.capability(
        search, parent, ("group", "joint"), ["g0"], trial_root, max_probes=2))
    context_path = Path(cap["command"][cap["command"].index("--context") + 1])

    cand_dir = tmp_path / "sandbox"
    cand_dir.mkdir()
    (cand_dir / "selection.json").write_text(json.dumps({
        "scope": "joint", "groups": ["g0"], "affected_calls": ["call-a"],
        "rationale": "r", "hypothesis": "h",
    }), encoding="utf-8")
    (cand_dir / "candidate.py").write_text("def build(context):\n    return {'call-a': context['references']['call-a']}\n", encoding="utf-8")
    (cand_dir / "proposal.json").write_text(json.dumps({
        "implementation": "composite", "replacement_calls": ["call-a"],
        "rationale": "r", "setup_work": "none", "quality_risks": [], "parameter_space": {},
    }), encoding="utf-8")

    # Patch ProjectSearch constructor inside diagnose() to return our controlled search
    monkeypatch.setattr("kernel_optimizer.project.search.ProjectSearch", lambda cfg, path: search)
    monkeypatch.setattr(search, "execute", lambda rev, name, action, **kw: {
        "status": "passed",
        "ranks": [{"rank": 0, "result": {"valid": True, "metrics": {"step_ms": 9.0}}},
                  {"rank": 1, "result": {"valid": True, "metrics": {"step_ms": 9.1}}}],
    })
    monkeypatch.setattr("kernel_optimizer.project.collectors.Nsys.collect", lambda self, s, rev, options=None: {
        "status": "observed",
        "ranks": [
            {"rank": 0, "status": "observed", "kernels": [{"start": 0, "end": 5_000_000, "name": "ncclDevKernel_AllReduce_Sum"}], "memcpy": [], "nvtx_events": [], "synchronizations": []},
            {"rank": 1, "status": "observed", "kernels": [{"start": 0, "end": 5_500_000, "name": "ncclDevKernel_AllReduce_Sum"}], "memcpy": [], "nvtx_events": [], "synchronizations": []},
        ],
    })
    monkeypatch.setattr("kernel_optimizer.project.collectors.NcuKernel.collect", lambda self, s, rev, options=None: {
        "status": "observed", "source": "ncu",
        "kernels": [{"kernel_name": "triton_encode", "duration_ms": 0.4, "memory_sol_pct": 81.0, "compute_sol_pct": 19.0,
                     "bound_classification": "memory_bound", "top_warp_stalls": [{"reason": "Stall Long Scoreboard", "value": 10.5}]}],
    })

    # Probe 1: nsys_waveform succeeds with clean delta
    res1 = optimizer_diagnostics.diagnose(context_path, cand_dir, collector="nsys_waveform")
    assert res1["status"] == "observed"
    assert res1["accepted"] is False and res1["published"] is False and res1["current_unchanged"] is True
    assert res1["probes_used"] == 1
    assert res1["hardware_delta"]["delta_comm_exec_ms"] == -4.0

    # Probe 2: ncu_kernel succeeds
    res2 = optimizer_diagnostics.diagnose(context_path, cand_dir, collector="ncu_kernel", kernel_regex="triton_encode")
    assert res2["status"] == "observed"
    assert res2["probes_used"] == 2
    assert res2["kernel_microarchitecture"]["kernels"][0]["kernel_name"] == "triton_encode"

    # Probe 3: strictly refused by budget (2/2)
    res3 = optimizer_diagnostics.diagnose(context_path, cand_dir, collector="nsys_waveform")
    assert res3["status"] == "budget_exhausted"
    assert res3["probes_used"] == 2 and res3["max_probes"] == 2
    assert res3["current_unchanged"] is True
