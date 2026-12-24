"""Day 3b tests for v8_project.yaml, v8 prompts, declarative task_metric + held-out
generalization quality gates, and ICML 2027 real-agent metrics aggregator.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import torch

from kernel_optimizer.config import load_config
from kernel_optimizer.project import agent_metrics, evaluation
from kernel_optimizer.project.prompt_versions import load_prompt


def test_v8_config_and_prompts_load_strictly():
    root = Path(__file__).resolve().parents[1]
    cfg = load_config(root / "configs" / "v8_project.yaml")
    assert cfg.agents.default_model == "zhipuai/glm-5.3"
    assert cfg.project_defaults.optimization_mode == "joint"
    assert cfg.project_defaults.decoupled_profiling is True
    assert cfg.project_defaults.optimizer_evidence_access is True
    assert cfg.project_defaults.optimizer_diagnostics is True
    assert cfg.project_defaults.optimizer_diagnostics_budget == 2
    assert cfg.project_defaults.mechanism_ledger is True

    opt_prompt = load_prompt(cfg, "optimizer")
    assert "A_eliminate_compress" in opt_prompt
    assert "B_tier_device_shift" in opt_prompt
    assert "C_temporal_overlap" in opt_prompt
    assert "D_amortize_overhead" in opt_prompt
    assert "hypothesis_portfolio" in opt_prompt
    assert "hardware-profile.json" in opt_prompt

    plan_prompt = load_prompt(cfg, "collection-planner")
    assert "ncu_kernel" in plan_prompt
    assert "hardware-profile.json" in plan_prompt


def test_declarative_task_metric_compare_modes_and_negative_control():
    ref = torch.linspace(-2.0, 2.0, 256, dtype=torch.float32)
    approx_ok = ref + 0.002 * torch.sin(ref)
    approx_bad = ref + 0.5 * torch.ones_like(ref)

    # relative_l2
    q_l2 = {"mode": "task_metric", "metric": "relative_l2", "max_error": 0.01}
    assert evaluation.compare(approx_ok, ref, q_l2)["passed"] is True
    assert evaluation.compare(approx_bad, ref, q_l2)["passed"] is False
    assert evaluation.compare(evaluation.corrupt(ref), ref, q_l2)["passed"] is False

    # nrmse
    q_nrmse = {"mode": "task_metric", "metric": "nrmse", "max_error": 0.01}
    res_ok = evaluation.compare(approx_ok, ref, q_nrmse)
    assert res_ok["passed"] is True and res_ok["measured_metric"] < 0.01
    assert evaluation.compare(approx_bad, ref, q_nrmse)["passed"] is False
    assert evaluation.compare(evaluation.corrupt(ref), ref, q_nrmse)["passed"] is False

    # cosine_similarity
    q_cos = {"mode": "task_metric", "metric": "cosine_similarity", "min_cosine": 0.999}
    assert evaluation.compare(approx_ok, ref, q_cos)["passed"] is True
    assert evaluation.compare(-ref, ref, q_cos)["passed"] is False

    # External output dtype remains frozen by default even under task_metric
    assert evaluation.compare(approx_ok.to(torch.float16), ref, q_l2)["passed"] is False

    # Discrete int tensors stay exact under task_metric
    ints = torch.tensor([1, 2, 3], dtype=torch.int64)
    assert evaluation.compare(ints.clone(), ints, q_nrmse)["passed"] is True
    assert evaluation.compare(ints + 1, ints, q_nrmse)["passed"] is False

    # scalar_delta (e.g. validation loss / NLL)
    q_scalar = {"mode": "task_metric", "metric": "scalar_delta", "max_delta": 0.02}
    assert evaluation.compare({"val_loss": 2.11}, {"val_loss": 2.10}, q_scalar)["passed"] is True
    assert evaluation.compare({"val_loss": 2.15}, {"val_loss": 2.10}, q_scalar)["passed"] is False


def test_held_out_generalization_gate_catches_fixture_overfitting(tmp_path):
    """Verify controls + evaluate enforce held_out_observations so a candidate
    that memorizes the primary fixture fails on unseen held-out inputs.
    """
    adapter_code = """
import torch
import torch.nn as nn

class TinyModel(nn.Module):
    def forward(self, x):
        return x * 2.0 + 1.0

def prepare(context, request):
    return {"model": TinyModel(), "primary_x": torch.tensor([1.0, 2.0, 3.0, 4.0]),
            "held_out_xs": [torch.tensor([5.0, -1.0, 0.5, 2.5]), torch.tensor([-3.0, 4.0, 1.5, -0.5])]}

def reset(state):
    pass

def run(state):
    return state["model"](state["primary_x"])

def observe(state, result):
    return result

def held_out_observations(state, run_fn):
    outs = []
    saved = state["primary_x"]
    try:
        for hx in state["held_out_xs"]:
            state["primary_x"] = hx
            outs.append(run_fn())
    finally:
        state["primary_x"] = saved
    return outs

def metrics(state, result, elapsed_ms):
    return {"latency_ms": elapsed_ms}

def models(state):
    return {"m": state["model"]}
"""
    adapter_path = tmp_path / "opop_adapter.py"
    adapter_path.write_text(adapter_code, encoding="utf-8")
    controls_dir = tmp_path / "controls"
    controls_dir.mkdir()

    request = {
        "source_root": str(tmp_path), "entry": "opop_adapter.py", "files": ["opop_adapter.py"],
        "goal": "minimize latency_ms", "objective": {"name": "latency_ms", "direction": "minimize"},
        "workload": {"n": 4},
        "quality": {"mode": "task_metric", "metric": "nrmse", "max_error": 0.01},
        "devices": ["cpu"], "communication": "off", "warmup": 0, "repeats": 3, "continuous_steps": 2,
        "lease_dir": str(tmp_path / "leases"),
    }
    base_ctx = {
        "rank": 0, "world_size": 1, "device": "cpu", "output": str(controls_dir),
        "binding": {"requested_devices": ["cpu"]},
        "parameters": {"request": request, "adapter": str(adapter_path), "action": "controls",
                       "reference_dir": str(controls_dir), "bundles": []},
    }
    ctrl = evaluation.worker_entry(base_ctx)
    assert ctrl["valid"] is True
    assert (controls_dir / "held-out-reference-rank-0.pt").is_file()

    # Candidate that memorizes the primary fixture [3, 5, 7, 9] -> passes primary observe, MUST FAIL held_out!
    cheating_cand = tmp_path / "cheat_candidate.py"
    cheating_cand.write_text(
        "import torch\n"
        "def build(context):\n"
        "    return {'m': lambda x: torch.tensor([3.0, 5.0, 7.0, 9.0])}\n",
        encoding="utf-8",
    )
    specs_path = tmp_path / "cheat_candidate.targets.json"
    from kernel_optimizer.project.discovery import tensor_description
    sig = {"args": tensor_description((torch.zeros(4, dtype=torch.float32),)), "kwargs": {}}
    specs_path.write_text(json.dumps([{"id": "m", "kind": "module", "target": "m", "phase": "run", "signatures": [sig]}]), encoding="utf-8")
    eval_dir = tmp_path / "eval_cheat"
    eval_dir.mkdir()
    eval_ctx = {
        **base_ctx, "output": str(eval_dir),
        "parameters": {
            "request": request, "adapter": str(adapter_path), "action": "evaluate",
            "reference_dir": str(controls_dir),
            "bundles": [{"id": "b-cheat", "file": str(cheating_cand), "specs_path": str(specs_path),
                         "parameters": {}, "expected_calls": ["m"], "expected_calls_by_rank": {"0": ["m"]}}],
        },
    }
    cheat_res = evaluation.worker_entry(eval_ctx)
    assert all(c["passed"] for c in cheat_res["checks"])  # primary fixture fooled!
    assert cheat_res["held_out_checks"] and not all(c["passed"] for c in cheat_res["held_out_checks"])
    assert cheat_res["valid"] is False  # Caught by held-out generalization gate!
    assert "setup_total_ms" in cheat_res

    # Legitimate generalizing candidate passes BOTH primary and held-out checks!
    good_cand = tmp_path / "good_candidate.py"
    good_cand.write_text(
        "def build(context):\n"
        "    return {'m': lambda x: x * 2.001 + 1.0}\n",
        encoding="utf-8",
    )
    eval_good_dir = tmp_path / "eval_good"
    eval_good_dir.mkdir()
    good_ctx = {
        **eval_ctx, "output": str(eval_good_dir),
        "parameters": {
            **eval_ctx["parameters"],
            "bundles": [{"id": "b-good", "file": str(good_cand), "specs_path": str(specs_path),
                         "parameters": {}, "expected_calls": ["m"], "expected_calls_by_rank": {"0": ["m"]}}],
        },
    }
    good_res = evaluation.worker_entry(good_ctx)
    assert good_res["valid"] is True
    assert all(c["passed"] for c in good_res["held_out_checks"])


def test_icml_agent_metrics_aggregator(tmp_path):
    (tmp_path / "hardware-profile.json").write_text(json.dumps({
        "critical_path": {"max_comm_exposure_pct": 70.0, "ranks": [{"top_kernels": [{"name": "ncclDevKernel_AllReduce"}]}]}
    }), encoding="utf-8")

    # Trial 1: used optimizer-check + optimizer-diagnostics, revised candidate.py, accepted!
    t1 = tmp_path / "trials" / "joint-t1"
    (t1 / "optimizer-checks" / "jcheck-1").mkdir(parents=True)
    (t1 / "optimizer-diagnostics" / "diag-1").mkdir(parents=True)
    final_code = b"def build(ctx): return {'c': ctx['references']['c']} # revised\n"
    (t1 / "submitted-candidate.py").write_bytes(final_code)
    (t1 / "optimizer-checks" / "jcheck-1" / "result.json").write_text(json.dumps({
        "artifacts": {"candidate.py": hashlib.sha256(b"draft1").hexdigest()},
    }), encoding="utf-8")
    (t1 / "optimizer-diagnostics" / "diag-1" / "result.json").write_text(json.dumps({
        "artifacts": {"candidate.py": hashlib.sha256(b"draft1").hexdigest()},
    }), encoding="utf-8")
    (t1 / "result.json").write_text(json.dumps({
        "trial": "joint-t1",
        "bundle": {"id": "joint-t1", "calls": ["c10d.allreduce"]},
        "selection": {"scope": "joint", "groups": ["g0"], "hypothesis": "compress allreduce"},
        "proposal": {
            "resource_axes": ["A_eliminate_compress", "C_temporal_overlap"],
            "hypothesis_portfolio": [{"axis": "A_eliminate_compress"}, {"axis": "C_temporal_overlap"}],
            "requires": ["prev-bundle"],
        },
        "decision": {"accepted": True, "reasons": []},
        "evaluation": {"feasible": True},
        "measurement": {"reference": 12.0, "objective": 6.0, "paired_gains": [6.0, 5.9]},
        "optimizer_agent": {
            "contract_repairs": 1,
            "usage": {
                "reported_cost": 6.82,
                "tokens": {"input": 5000.0, "output": 1200.0, "reasoning": 3000.0, "cache.read": 42000.0, "cache.write": 0.0},
            },
        },
    }), encoding="utf-8")

    summary = agent_metrics.summarize_run(tmp_path)
    assert summary["total_trials"] == 1
    assert summary["valid_candidate_rate"] == 1.0
    assert summary["accepted_rate"] == 1.0
    assert summary["positive_gain_rate"] == 1.0
    assert summary["best_gain_pct"] == 50.0
    assert summary["bottleneck_targeting_accuracy"] == 1.0
    assert summary["in_session_self_correction_rate"] == 1.0
    assert summary["compositional_stacking_count"] == 1
    assert summary["hypothesis_portfolio_usage_rate"] == 1.0
    assert summary["resource_axes_distribution"]["A_eliminate_compress"] == 1
    assert summary["agent_overhead"]["optimizer_check_probes"] == 1
    assert summary["agent_overhead"]["optimizer_diagnostics_probes"] == 1
    assert summary["agent_overhead"]["tokens"]["reasoning"] == 3000
    assert summary["agent_overhead"]["tokens"]["cache_read"] == 42000
    assert summary["agent_overhead"]["reported_cost"] == 6.82
