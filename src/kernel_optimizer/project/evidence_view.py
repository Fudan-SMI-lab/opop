"""Explicit role-input ablation of structured communication evidence.

This changes delivery, never the frozen request, training collectives, discovery
registry, execution settings, numerical checks, or paired acceptance rules.
Raw kernels, source and original server artifacts remain inspectable.
"""
from __future__ import annotations

import hashlib
import json

_ROLES = {"selection", "candidate", "collection-planner", "optimizer"}
_DEDICATED = {"nccl_tuning", "collective_calibration", "device_telemetry"}
_FIELDS = {
    "communication", "cross_rank", "collectives", "bucket_inventory",
    "gradient_readiness", "gradient_hooks_enabled", "ownership_input",
    "communication_intervals_us", "compute_intervals_us", "compute_overlap_us",
    "communication_after_last_compute_us", "nccl_kernels", "nccl_kernel_sum_ms",
    "hardware_traffic_status", "hardware_traffic_reason",
}


def mode(config):
    value = config.project_defaults.communication_evidence
    if value not in {"structured", "raw"}:
        raise ValueError("communication_evidence must be structured or raw")
    return value


def collector_names(config, names):
    cfg_prof = config.project_defaults.profiling or {}
    drop_ncu = cfg_prof.get("gpu_counters") in {"off", False} or not config.project_defaults.decoupled_profiling
    if mode(config) == "structured" and not (drop_ncu and "ncu_kernel" in names):
        return names
    out = [n for n in names if n not in _DEDICATED] if mode(config) == "raw" else list(names)
    if drop_ncu:
        out = [n for n in out if n != "ncu_kernel"]
    return out


def _without_structured(value):
    if isinstance(value, dict):
        return {k: _without_structured(v) for k, v in value.items()
                if k not in _FIELDS and k not in _DEDICATED}
    if isinstance(value, list):
        return [_without_structured(v) for v in value]
    return value


def _feedback(raw):
    if not raw:
        return raw
    try:
        value = json.loads(raw)
    except (TypeError, ValueError):
        return raw
    # Preserve every numerical decision, fullquality field and failure text.
    if isinstance(value, dict) and "resources" in value:
        value["resources"] = _without_structured(value["resources"])
        return json.dumps(value, indent=2)
    return raw


def role_inputs(config, role, inputs, feedback):
    if role not in _ROLES or mode(config) == "structured":
        return inputs, feedback
    result = dict(inputs)
    result.pop("communication-ownership.json", None)
    result.pop("hardware-profile.json", None)
    structured_files = set()
    # Resource indexes tell us which complete files belong to dedicated
    # communication collectors, including prior-round feedback artifacts.
    def locate(value):
        if isinstance(value, dict):
            for name, child in value.items():
                if name in _DEDICATED and isinstance(child, dict) and "input" in child:
                    structured_files.add(child["input"])
                locate(child)
        elif isinstance(value, list):
            for child in value:
                locate(child)
    for name, raw in inputs.items():
        if name == "resources.json" or name.startswith("observations/"):
            locate(json.loads(raw))
    if feedback:
        try:
            locate(json.loads(feedback))
        except (TypeError, ValueError):
            pass
    for name in structured_files:
        result.pop(name, None)
    for name in list(result):
        if name == "observations.json":
            result[name] = json.dumps({"status": "withheld", "evidence_view": "raw"})
        elif name == "available-collectors.json":
            result[name] = json.dumps(collector_names(config, json.loads(result[name])))
        elif name == "resources.json" or name.startswith("observations/"):
            result[name] = json.dumps(_without_structured(json.loads(result[name])), indent=2)
    feedback = _feedback(feedback)
    # Hashes describe the actual delivered files, not the retained full records.
    def reindex(value):
        if isinstance(value, dict):
            path = value.get("input")
            if isinstance(path, str) and path in result and "sha256" in value:
                raw = result[path]
                data = raw.encode() if isinstance(raw, str) else raw
                value["sha256"] = hashlib.sha256(data).hexdigest()
                value["bytes"] = len(data)
                value["access"] = "Delivered raw evidence view; original server artifact retained"
            for child in value.values():
                reindex(child)
        elif isinstance(value, list):
            for child in value:
                reindex(child)
    if "resources.json" in result:
        value = json.loads(result["resources.json"]); reindex(value)
        result["resources.json"] = json.dumps(value, indent=2)
    if feedback:
        try:
            value = json.loads(feedback); reindex(value)
            feedback = json.dumps(value, indent=2)
        except (TypeError, ValueError):
            pass
    result["evidence-view.json"] = json.dumps({
        "mode": "raw",
        "scope": "Structured communication delivery and dedicated diagnostic availability only",
        "unchanged": "Frozen task, source, adapter, bindings, actual training communication, full numerical checks and acceptance",
        "limits": "Raw kernel names/source/server evidence may reveal communication; this is not a hermetic no-information condition",
    }, indent=2)
    return result, feedback


_ABLATION_ARMS = {
    "A_raw_perf_slopes": (False, False),
    "B_slack_only": (True, False),
    "C_resource_slopes_only": (False, True),
    "D_slack_and_resource_slopes": (True, True),
}

_SLACK_DIM_KEYS = {"status", "wire_bw_status", "physical_link_pmu_status", "transport_busbw_util_pct", "interconnect_regime"}
_SLACK_PHASE_KEYS = {"bottleneck_resources", "surplus_resources"}
_SLACK_CP_KEYS = {"comm_critical_path_exposure_pct", "compute_exposure_pct", "idle_gap_pct",
                  "max_comm_exposure_pct", "max_idle_gap_pct"}


def strip_slack_summary(profile: dict) -> dict:
    """Remove explicit slack/bottleneck labels while retaining EVERY raw numeric reading."""
    out = json.loads(json.dumps(profile))
    out["slack_summary_mode"] = "raw_readings_only"
    if isinstance(out.get("interpretation"), str):
        out["interpretation"] = (
            "All timings are from zero-hook Pass-2 capture or clean baseline evaluations in ms "
            "(raw hardware readings only; slack/bottleneck classifications omitted in this arm)."
        )
    cp = out.get("critical_path")
    if isinstance(cp, dict):
        for k in _SLACK_CP_KEYS:
            cp.pop(k, None)
        for r in cp.get("ranks") or []:
            if isinstance(r, dict):
                for k in _SLACK_CP_KEYS:
                    r.pop(k, None)
    for r in out.get("resource_slack_matrix") or []:
        if not isinstance(r, dict):
            continue
        for ph in r.get("phases") or []:
            if not isinstance(ph, dict):
                continue
            for k in _SLACK_PHASE_KEYS:
                ph.pop(k, None)
            dims = ph.get("dimensions") or {}
            for dim_val in dims.values():
                if isinstance(dim_val, dict):
                    for k in _SLACK_DIM_KEYS:
                        dim_val.pop(k, None)
                    dim_val.pop("comm_cp_exposure_pct", None)
                    dim_val.pop("comm_exposure_pct", None)
                    dim_val.pop("idle_gap_pct", None)
    return out


def apply_ablation_arm(config, role: str, inputs: dict[str, str | bytes], feedback: str | None):
    """Apply strict 2x2 (S x P) controlled ablation delivery on the optimizer role.

    All four arms receive byte-identical source, request, raw hardware measurements,
    fixed-partner performance slopes (`performance-slopes.json`), and strategy prompt.
    Only two orthogonal channels toggle:
      - S (`include_slack`): explicit slack/bottleneck labels in `hardware-profile.json`
      - P (`include_resource_slopes`): paired fixed-partner `resource-slopes.json`
    """
    arm = getattr(config.project_defaults, "ablation_arm", "none")
    if arm == "none" or role not in _ROLES:
        return inputs, feedback
    if arm not in _ABLATION_ARMS:
        raise ValueError(f"unknown ablation_arm: {arm!r}")
    include_slack, include_resource_slopes = _ABLATION_ARMS[arm]
    result = dict(inputs)

    if not include_slack and "hardware-profile.json" in result:
        raw_hp = result["hardware-profile.json"]
        hp_obj = json.loads(raw_hp.decode("utf-8") if isinstance(raw_hp, bytes) else raw_hp)
        result["hardware-profile.json"] = json.dumps(strip_slack_summary(hp_obj), indent=2)

    if not include_resource_slopes:
        result.pop("resource-slopes.json", None)

    result["ablation-view.json"] = json.dumps({
        "arm": arm,
        "include_slack_S": include_slack,
        "include_resource_slopes_P": include_resource_slopes,
        "shared_across_all_arms": [
            "raw_hardware_readings",
            "fixed_partner_performance_slopes",
            "four_axis_strategy_prompt",
            "frozen_quality_and_contract",
        ],
    }, indent=2)
    return result, feedback


def audit_ablation_isolation(arm_inputs_map: dict[str, dict[str, str | bytes]]) -> dict:
    """Verify byte-level isolation across all four 2x2 (S x P) ablation arms."""
    expected_arms = set(_ABLATION_ARMS.keys())
    if set(arm_inputs_map.keys()) != expected_arms:
        raise ValueError(f"audit requires exact 4 arms {sorted(expected_arms)}, got {sorted(arm_inputs_map.keys())}")
    a_keys = set(arm_inputs_map["A_raw_perf_slopes"].keys())
    b_keys = set(arm_inputs_map["B_slack_only"].keys())
    c_keys = set(arm_inputs_map["C_resource_slopes_only"].keys())
    d_keys = set(arm_inputs_map["D_slack_and_resource_slopes"].keys())

    # Key set invariant: A == B (no resource-slopes.json); C == D (with resource-slopes.json)
    assert "resource-slopes.json" not in a_keys and "resource-slopes.json" not in b_keys
    assert "resource-slopes.json" in c_keys and "resource-slopes.json" in d_keys
    assert a_keys == b_keys
    assert c_keys == d_keys
    assert c_keys - a_keys == {"resource-slopes.json"}

    # Byte-identical invariant across all shared files (excluding hardware-profile.json, ablation-view.json)
    variable_files = {"hardware-profile.json", "ablation-view.json", "resource-slopes.json"}
    shared_files = sorted(a_keys - variable_files)
    for fname in shared_files:
        ref_val = arm_inputs_map["A_raw_perf_slopes"][fname]
        for arm_name, inp in arm_inputs_map.items():
            if inp[fname] != ref_val:
                raise AssertionError(f"shared input {fname!r} leaked difference in arm {arm_name}")

    # Pairwise symmetry:
    # - hardware-profile.json MUST match byte-for-byte between A & C (both S=0) and between B & D (both S=1)
    assert arm_inputs_map["A_raw_perf_slopes"]["hardware-profile.json"] == arm_inputs_map["C_resource_slopes_only"]["hardware-profile.json"]
    assert arm_inputs_map["B_slack_only"]["hardware-profile.json"] == arm_inputs_map["D_slack_and_resource_slopes"]["hardware-profile.json"]
    assert arm_inputs_map["A_raw_perf_slopes"]["hardware-profile.json"] != arm_inputs_map["B_slack_only"]["hardware-profile.json"]
    # - resource-slopes.json MUST match byte-for-byte between C & D (both P=1)
    assert arm_inputs_map["C_resource_slopes_only"]["resource-slopes.json"] == arm_inputs_map["D_slack_and_resource_slopes"]["resource-slopes.json"]
    # - performance-slopes.json MUST be present and identical across all 4 arms
    assert "performance-slopes.json" in shared_files
    return {
        "isolated": True,
        "shared_byte_identical_files": len(shared_files),
        "s_only_diff_file": "hardware-profile.json",
        "p_only_diff_file": "resource-slopes.json",
    }
