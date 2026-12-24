"""Observed eager modules and functional dispatch, with explicit partial coverage.

Profiling is a separate invocation, never a substitute for clean project timing.
See PyTorch profiler and extending/Modes documentation; installed behavior is
verified by the captured raw trace and correlation coverage.
"""
from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import json
import math
import time
from pathlib import Path
import weakref

from kernel_optimizer.project.transactions import identity

_phase = ContextVar("project_phase", default="run")
_nvtx_phase_enabled = ContextVar("opop_nvtx_phase_enabled", default=False)


@contextmanager
def nvtx_phases(enabled: bool = True):
    """Enable lightweight NVTX ranges on explicit adapter phase() boundaries."""
    token = _nvtx_phase_enabled.set(bool(enabled))
    try:
        yield
    finally:
        _nvtx_phase_enabled.reset(token)


@contextmanager
def phase(name):
    token = _phase.set(name)
    pushed = False
    if _nvtx_phase_enabled.get():
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.nvtx.range_push(f"opop.phase:{name}")
                pushed = True
        except Exception:
            pushed = False
    try:
        yield
    finally:
        if pushed:
            try:
                import torch
                torch.cuda.nvtx.range_pop()
            except Exception:
                pass
        _phase.reset(token)


def tensor_description(value):
    import torch
    if isinstance(value, torch.Tensor):
        return {"shape": list(value.shape), "stride": list(value.stride()), "dtype": str(value.dtype),
                "device": value.device.type, "requires_grad": value.requires_grad}
    if isinstance(value, (torch.dtype, torch.device, torch.layout, torch.memory_format)):
        return {"type": type(value).__qualname__, "value": str(value)}
    if isinstance(value, (list, tuple)):
        return [tensor_description(v) for v in value]
    if isinstance(value, dict):
        return {str(k): tensor_description(v) for k, v in value.items()}
    if isinstance(value, float) and not math.isfinite(value):
        return {"type": "float", "value": "nan" if math.isnan(value) else "+inf" if value > 0 else "-inf"}
    if isinstance(value, complex):
        return {"type": "complex", "real": tensor_description(value.real), "imag": tensor_description(value.imag)}
    if isinstance(value, (bool, str, int, float)) or value is None:
        return value
    return {"type": type(value).__qualname__}


def tensor_leaves(value):
    import torch
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from tensor_leaves(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from tensor_leaves(item)


from kernel_optimizer.project.trace import associate as _associate


def capture(adapter, state, output: Path, rank: int, operation=None, synchronize=None) -> dict:
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode
    synchronize = synchronize or (torch.cuda.synchronize if torch.cuda.is_available() else lambda: None)
    calls = {}
    events = []
    edges = set()
    handles = []
    producer = {}
    module_stack = []
    open_modules = defaultdict(list)
    parameter_names = {}
    module_call_ids = defaultdict(set)
    for root_name, model in adapter.models(state).items():
        for name, parameter in model.named_parameters(remove_duplicate=False):
            parameter_names.setdefault(id(parameter), (parameter, set()))[1].add(root_name+"."+name)

    def payload_ownership(args, kwargs):
        buffers = list(tensor_leaves((args, kwargs)))
        names = set()
        def span(tensor):
            start = tensor.untyped_storage().data_ptr()+tensor.storage_offset()*tensor.element_size()
            extent = 0 if tensor.numel() == 0 else 1+sum((size-1)*stride for size, stride in zip(tensor.shape, tensor.stride()))
            return start, start+extent*tensor.element_size()
        spans = [(tensor.device, *span(tensor)) for tensor in buffers]
        for parameter, labels in parameter_names.values():
            gradient = parameter.grad
            if gradient is None or not gradient.numel():
                continue
            start, end = span(gradient)
            if any(gradient.device == device and first <= start < end <= last for device, first, last in spans):
                names.update(labels)
        owners = sorted({ident for name in names for ident in module_call_ids[name.rpartition(".")[0]]})
        return {"parameters": sorted(names), "calls": owners,
                "method": "live parameter-gradient byte ranges contained in collective input storage",
                "status": "observed" if names else "unknown"}

    def enter(target, kind, semantics, args, kwargs, attributes=None):
        signature = {"args": tensor_description(args), "kwargs": tensor_description(kwargs or {})}
        key = target + "|" + _phase.get()
        site_parent = module_stack[-1] if kind == "functional" and module_stack else None
        if kind == "functional":
            key += "|" + str(site_parent) + "|" + identity(signature)[:12]
        call_id = hashlib.sha256(key.encode()).hexdigest()[:24]
        if call_id not in calls:
            calls[call_id] = {"id": call_id, "target": target, "kind": kind, "phase": _phase.get(),
                              "semantics": semantics, "attributes": attributes or {}, "signatures": [],
                              "count": 0, "parents": [], "site_parent": site_parent}
        call = calls[call_id]
        if kind == "module":
            module_call_ids[target].add(call_id)
        if signature not in call["signatures"]:
            call["signatures"].append(signature)
        call["count"] += 1
        if module_stack and module_stack[-1] not in call["parents"]:
            call["parents"].append(module_stack[-1])
        sequence = len(events)
        events.append({"sequence": sequence, "call_id": call_id})
        marker = torch.profiler.record_function("opop::"+str(sequence)); marker.__enter__()
        return call_id, marker

    def dependency_inputs(args, call_id):
        for tensor in tensor_leaves(args):
            previous = producer.get(id(tensor))
            if previous and previous[0]() is tensor and previous[1] != call_id:
                edges.add((previous[1], call_id, "data"))

    def dependency_outputs(outputs, call_id):
        for tensor in tensor_leaves(outputs):
            producer[id(tensor)] = (weakref.ref(tensor), call_id)

    class CaptureMode(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            call_id, marker = enter(str(func), "functional", str(getattr(func, "_schema", func)), args, kwargs)
            if str(func).startswith(("c10d.", "_c10d_functional.")):
                try:
                    events[-1]["payload_ownership"] = payload_ownership(args, kwargs)
                except (RuntimeError, NotImplementedError) as exc:
                    events[-1]["payload_ownership"] = {"status": "unknown", "parameters": [], "calls": [], "reason": str(exc)}
            dependency_inputs((args, kwargs), call_id)
            try:
                result = func(*args, **(kwargs or {}))
                dependency_outputs(result, call_id)
                return result
            finally:
                marker.__exit__(None, None, None)

    seen = set()
    for root_name, model in adapter.models(state).items():
        for name, module in model.named_modules():
            if id(module) in seen:
                continue
            seen.add(id(module))
            target = root_name + ("." + name if name else "")
            semantics = type(module).__module__ + "." + type(module).__qualname__
            attributes = {key: tensor_description(value) for key, value in vars(module).items()
                          if not key.startswith("_") and isinstance(value, (str, int, float, bool, tuple))}
            # Parameter values are per-instance data; shared implementation groups retain each instance.
            attributes["parameter_shapes"] = {key: tensor_description(value) for key, value in module.named_parameters(recurse=False)}
            def before(mod, args, kwargs, target=target, semantics=semantics, attributes=attributes):
                call_id, marker = enter(target, "module", semantics, args, kwargs, attributes)
                open_modules[id(mod)].append((call_id, marker)); module_stack.append(call_id)
                dependency_inputs((args, kwargs), call_id)
            def after(mod, args, kwargs, result):
                if open_modules[id(mod)]:
                    call_id, marker = open_modules[id(mod)].pop()
                    dependency_outputs(result, call_id)
                    module_stack.pop(); marker.__exit__(None, None, None)
            handles.append(module.register_forward_pre_hook(before, with_kwargs=True))
            handles.append(module.register_forward_hook(after, with_kwargs=True, always_call=True))
    adapter.reset(state)
    if callable(getattr(adapter, "before_run", None)):
        adapter.before_run(state)
    elif torch.distributed.is_initialized():
        torch.distributed.barrier()
    synchronize()
    try:
        activities = [torch.profiler.ProfilerActivity.CPU]
        if torch.cuda.is_available():
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        with torch.profiler.profile(activities=activities,
                                    record_shapes=True, profile_memory=False) as prof:
            with CaptureMode():
                call_id, marker = enter("project.invoke", "project", "complete workload", (), {})
                module_stack.append(call_id)
                try:
                    started = time.perf_counter_ns()
                    (operation or (lambda: adapter.run(state)))()
                    synchronize()
                    profiled_wall_ms = (time.perf_counter_ns()-started)/1e6
                finally:
                    module_stack.pop(); marker.__exit__(None, None, None)
        trace_path = output / f"trace-rank-{rank}.json"
        prof.export_chrome_trace(str(trace_path))
    finally:
        for handle in handles:
            handle.remove()
    trace = json.loads(trace_path.read_text())
    association = _associate(trace, events, calls)
    groups = defaultdict(list)
    for call in calls.values():
        signature = {"kind": call["kind"], "semantics": call["semantics"],
                     "attributes": call["attributes"], "signatures": call["signatures"]}
        groups[identity(signature)[:20]].append(call["id"])
    return {"schema_version": 2, "site_identity": "functional context + phase + signature; module path + phase",
            "rank": rank, "calls": list(calls.values()), "events": events,
            "profiled_wall_ms": profiled_wall_ms,
            "dependencies": [{"producer": a, "consumer": b, "kind": kind} for a, b, kind in sorted(edges)],
            "groups": [{"id": ident, "calls": values} for ident, values in groups.items()],
            "trace": str(trace_path), "trace_sha256": hashlib.sha256(trace_path.read_bytes()).hexdigest(),
            "unknown_dependencies": ["Alias, persistent state and cross-stream/collective dependencies need additional evidence; data edges alone do not authorize reordering"],
            **association}


_HOOKED_TIMING_KEYS = {
    "cuda_us", "cpu_us", "self_cuda_us", "self_cpu_us", "duration_us", "start_us",
    "diagnostic_cuda_us", "communication_kernel_sum_ms", "communication_union_ms",
    "compute_overlap_ms", "communication_without_compute_ms",
}


def strip_hooked_timings(discovery_result: dict) -> dict:
    """Remove TorchDispatchMode-polluted timings from Pass-1 discovery views.

    Retains 100% of structural call sites, groups, dependencies, signatures,
    collective identities/shapes/ownership, capabilities, and transport logs,
    so Agent selection/reasoning relies on clean Pass-2 hardware profiles
    instead of hook-distorted Pass-1 durations.
    """
    from copy import deepcopy
    sanitized = deepcopy(discovery_result)
    sanitized["profiling_mode"] = "decoupled_pass1_structure_only"
    sanitized["profiled_wall_ms"] = None
    sanitized["pass1_timing_policy"] = (
        "Pass-1 TorchDispatchMode timings are intentionally withheld to prevent "
        "profiler-induced skew distortion; consult hardware-profile.json (Pass 2) "
        "and clean baseline/paired measurements for actual durations.")

    # Sanitize group summaries and order deterministically by structural invocation count.
    clean_groups = []
    for group in sanitized.get("groups", []):
        row = {k: v for k, v in group.items() if k not in _HOOKED_TIMING_KEYS}
        row["timing_status"] = "withheld_pass1_hooked"
        clean_groups.append(row)
    clean_groups.sort(key=lambda g: (-int(g.get("invocations", 0)), str(g.get("id", ""))))
    sanitized["groups"] = clean_groups

    # Sanitize per-call resources (keep structural counts/status only).
    clean_resources = {}
    for call_id, by_rank in (sanitized.get("call_resources") or {}).items():
        if isinstance(by_rank, dict):
            clean_resources[call_id] = {
                rank_key: {
                    **{k: v for k, v in val.items() if k not in _HOOKED_TIMING_KEYS and k != "kernels"},
                    "timing_status": "withheld_pass1_hooked",
                } if isinstance(val, dict) else val
                for rank_key, val in by_rank.items()
            }
        else:
            clean_resources[call_id] = by_rank
    sanitized["call_resources"] = clean_resources

    # Sanitize Pass-1 communication timing aggregates while retaining structural collective specs.
    comm = sanitized.get("communication")
    if isinstance(comm, dict) and isinstance(comm.get("ranks"), list):
        clean_ranks = []
        for rank_obs in comm["ranks"]:
            if not isinstance(rank_obs, dict):
                clean_ranks.append(rank_obs)
                continue
            cleaned = {k: v for k, v in rank_obs.items() if k not in _HOOKED_TIMING_KEYS}
            cleaned["timing_status"] = "withheld_pass1_hooked"
            if isinstance(cleaned.get("collectives"), list):
                new_collectives = []
                for item in cleaned["collectives"]:
                    c = dict(item)
                    if isinstance(c.get("kernels"), list):
                        c["kernels"] = [
                            {k: v for k, v in kern.items() if k not in _HOOKED_TIMING_KEYS}
                            for kern in c["kernels"]
                        ]
                    new_collectives.append(c)
                cleaned["collectives"] = new_collectives
            clean_ranks.append(cleaned)
        comm["ranks"] = clean_ranks
    return sanitized
