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
    out = [n for n in names if n not in _DEDICATED] if mode(config) == "raw" else list(names)
    cfg_prof = config.project_defaults.profiling or {}
    if cfg_prof.get("gpu_counters") in {"off", False} or not config.project_defaults.decoupled_profiling:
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
