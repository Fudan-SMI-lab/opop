"""Fixed evaluation mechanics around an agent-generated task adapter."""
from __future__ import annotations

import importlib.util
from contextlib import ExitStack
import math
from pathlib import Path
import statistics
import sys
import time
from typing import Any


def math_policy_snapshot():
    """Read the configured precision API without coercing or changing it.

    A valid per-operator cuDNN policy may not have a single legacy allow_tf32
    value. Reading that legacy property can itself raise on recent PyTorch.
    Keep parent and operator settings so inherited policy changes remain visible.
    """
    import torch
    try:
        precision = {"api": "fp32_precision", "global": torch.backends.fp32_precision,
            "matmul": torch.backends.cuda.matmul.fp32_precision,
            "cudnn": torch.backends.cudnn.fp32_precision,
            "cudnn_conv": torch.backends.cudnn.conv.fp32_precision,
            "cudnn_rnn": torch.backends.cudnn.rnn.fp32_precision}
    except AttributeError:
        # Capability fallback only; a failing supported getter must not be hidden.
        precision = {"api": "allow_tf32", "matmul": torch.backends.cuda.matmul.allow_tf32,
                     "cudnn": torch.backends.cudnn.allow_tf32}
    return {**precision, "default_dtype": str(torch.get_default_dtype())}


def load_adapter(path: Path):
    spec = importlib.util.spec_from_file_location("opop_generated_adapter", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    for name in ("prepare", "reset", "run", "observe", "metrics", "models"):
        if not callable(getattr(module, name, None)):
            raise ValueError(f"adapter missing callable {name}")
    return module


def load_bundle_specs(bundle):
    """Keep old inline requests readable; new requests reference the frozen snapshot."""
    if "specs" in bundle:
        return bundle["specs"]
    import json
    return json.loads(Path(bundle["specs_path"]).read_text(encoding="utf-8"))


def snapshot(value: Any) -> Any:
    import torch
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: snapshot(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(snapshot(item) for item in value)
    if isinstance(value, (float, int, str, bool)) or value is None:
        return value
    raise TypeError(f"unsupported quality observation: {type(value).__name__}")


def compare(actual: Any, expected: Any, quality: dict, path: str = "output") -> dict:
    """Compare observed candidate output against frozen reference.

    Supports two general modes:
      - mode="tensor_exact" (default, legacy v6/v7): elementwise assert_close
        on floats/complex and exact equality on ints/bools/strings.
      - mode="task_metric" (v8 declarative quality gate): supports general
        numeric quality metrics (relative_l2, nrmse, max_abs_error,
        cosine_similarity, scalar_delta) across arbitrary tensor/scalar trees,
        while preserving exact matching for discrete int/bool/str outputs.
    """
    import torch
    mode = str(quality.get("mode", "tensor_exact"))
    if mode not in {"tensor_exact", "task_metric"}:
        raise ValueError(f"unsupported quality comparison mode: {mode}")
    metric_name = str(quality.get("metric", "relative_l2")) if mode == "task_metric" else None
    eps = float(quality.get("eps", 1e-12))

    maximum = 0.0
    count = 0
    current_path = path
    worst_metric_val: float | None = None

    def _check_float_tensor_metric(a_t, b_t, name):
        nonlocal worst_metric_val
        if a_t.shape != b_t.shape:
            raise AssertionError(f"{name}: tensor shape changed ({tuple(a_t.shape)} vs {tuple(b_t.shape)})")
        if a_t.dtype != b_t.dtype and quality.get("strict_output_dtype", True):
            raise AssertionError(f"{name}: external output dtype changed ({a_t.dtype} vs {b_t.dtype})")
        if not b_t.numel():
            return
        af = a_t.detach().cpu().to(torch.float64)
        bf = b_t.detach().cpu().to(torch.float64)
        if not torch.isfinite(af).all():
            raise AssertionError(f"{name}: non-finite values in candidate output")
        diff = af - bf
        if metric_name == "relative_l2":
            denom = max(float(torch.linalg.vector_norm(bf).item()), eps)
            val = float(torch.linalg.vector_norm(diff).item()) / denom
            limit = float(quality["max_error"])
            worst_metric_val = val if worst_metric_val is None else max(worst_metric_val, val)
            if val > limit:
                raise AssertionError(f"{name}: relative_l2={val:.6g} exceeds max_error={limit:.6g}")
        elif metric_name == "nrmse":
            rmse = float(torch.sqrt(torch.mean(diff * diff)).item())
            scale = float(torch.std(bf).item()) if bf.numel() > 1 else 0.0
            if scale <= eps:
                scale = max(float(torch.sqrt(torch.mean(bf * bf)).item()), eps)
            val = rmse / scale
            limit = float(quality["max_error"])
            worst_metric_val = val if worst_metric_val is None else max(worst_metric_val, val)
            if val > limit:
                raise AssertionError(f"{name}: nrmse={val:.6g} exceeds max_error={limit:.6g}")
        elif metric_name == "max_abs_error":
            val = float(diff.abs().max().item())
            limit = float(quality["max_error"])
            worst_metric_val = val if worst_metric_val is None else max(worst_metric_val, val)
            if val > limit:
                raise AssertionError(f"{name}: max_abs_error={val:.6g} exceeds max_error={limit:.6g}")
        elif metric_name == "cosine_similarity":
            na = float(torch.linalg.vector_norm(af).item())
            nb = float(torch.linalg.vector_norm(bf).item())
            val = float(torch.sum(af * bf).item()) / max(na * nb, eps)
            min_cos = float(quality["min_cosine"])
            worst_metric_val = val if worst_metric_val is None else min(worst_metric_val, val)
            if val < min_cos:
                raise AssertionError(f"{name}: cosine_similarity={val:.6g} below min_cosine={min_cos:.6g}")
        else:
            raise ValueError(f"unsupported tensor task_metric: {metric_name}")

    def visit(a, b, name):
        nonlocal maximum, count, current_path, worst_metric_val
        current_path = name
        if isinstance(b, torch.Tensor):
            if not isinstance(a, torch.Tensor):
                raise AssertionError(f"{name}: tensor structure changed")
            if b.numel() and a.shape == b.shape and (b.is_floating_point() or b.is_complex()):
                error = float((a.detach().cpu() - b).abs().max())
                maximum = max(maximum, error) if math.isfinite(error) and maximum is not None else None
            count += b.numel()
            if not b.is_floating_point() and not b.is_complex():
                if a.dtype != b.dtype or not torch.equal(a.detach().cpu(), b):
                    raise AssertionError(f"{name}: integer/bool tensors must match exactly")
            elif mode == "task_metric" and metric_name != "scalar_delta":
                _check_float_tensor_metric(a, b, name)
            else:
                torch.testing.assert_close(a.detach().cpu(), b, atol=float(quality.get("atol", 0)),
                                           rtol=float(quality.get("rtol", 0)), equal_nan=False)
        elif isinstance(b, dict):
            if not isinstance(a, dict) or set(a) != set(b):
                raise AssertionError(f"{name}: dictionary keys changed")
            for key in b:
                visit(a[key], b[key], f"{name}.{key}")
        elif isinstance(b, (tuple, list)):
            if type(a) is not type(b) or len(a) != len(b):
                raise AssertionError(f"{name}: sequence structure changed")
            for index, (x, y) in enumerate(zip(a, b, strict=True)):
                visit(x, y, f"{name}[{index}]")
        elif isinstance(b, float):
            if not isinstance(a, (int, float)) or not math.isfinite(a) or not math.isfinite(b):
                raise AssertionError(f"{name}: scalar non-finite or wrong type")
            delta = float(a) - float(b)
            abs_delta = abs(delta)
            if mode == "task_metric" and metric_name == "scalar_delta":
                if "max_delta" in quality:
                    limit = float(quality["max_delta"])
                    worst_metric_val = delta if worst_metric_val is None else max(worst_metric_val, delta)
                    if delta > limit:
                        raise AssertionError(f"{name}: scalar delta={delta:.6g} exceeds max_delta={limit:.6g}")
                else:
                    limit = float(quality.get("max_abs_delta", quality.get("max_error", 0.0)))
                    worst_metric_val = abs_delta if worst_metric_val is None else max(worst_metric_val, abs_delta)
                    if abs_delta > limit:
                        raise AssertionError(f"{name}: |scalar delta|={abs_delta:.6g} exceeds limit={limit:.6g}")
            elif mode == "task_metric" and metric_name in {"max_abs_error", "relative_l2", "nrmse"}:
                limit = float(quality["max_error"])
                val = abs_delta if metric_name == "max_abs_error" else abs_delta / max(abs(float(b)), eps)
                worst_metric_val = val if worst_metric_val is None else max(worst_metric_val, val)
                if val > limit:
                    raise AssertionError(f"{name}: scalar {metric_name}={val:.6g} exceeds max_error={limit:.6g}")
            elif not math.isclose(a, b, abs_tol=quality.get("atol", 0), rel_tol=quality.get("rtol", 0)):
                raise AssertionError(f"{name}: scalar differs")
            count += 1
            if maximum is not None:
                maximum = max(maximum, abs_delta)
        elif a != b or type(a) is not type(b):
            raise AssertionError(f"{name}: exact value differs")
        else:
            count += 1

    extra = {"mode": mode, **({"metric": metric_name, "measured_metric": worst_metric_val} if mode == "task_metric" else {})}
    try:
        visit(actual, expected, path)
        if mode == "task_metric":
            extra["measured_metric"] = worst_metric_val
        return {"passed": True, "compared_elements": count, "max_abs_error": maximum, **extra}
    except AssertionError as exc:
        if mode == "task_metric":
            extra["measured_metric"] = worst_metric_val
        return {"passed": False, "compared_elements": count, "max_abs_error": maximum, **extra,
                "observation_path": current_path, "atol": quality.get("atol", 0), "rtol": quality.get("rtol", 0),
                "failure_scope": "first failing observation in comparison traversal, not earliest execution divergence",
                "error": str(exc)[:2000]}


def corrupt(value: Any) -> Any:
    import torch
    changed = False
    def visit(item):
        nonlocal changed
        if isinstance(item, torch.Tensor):
            copy = item.clone()
            if not changed and copy.numel():
                copy = copy.contiguous()
                if copy.dtype == torch.bool:
                    copy.view(-1)[0] = ~copy.view(-1)[0]
                elif copy.is_floating_point() or copy.is_complex():
                    copy.view(-1)[0] += copy.view(-1)[0].abs() * 10 + 1
                else:
                    copy.view(-1)[0] += 1
                changed = True
            return copy
        if isinstance(item, dict):
            return {key: visit(v) for key, v in item.items()}
        if isinstance(item, (list, tuple)):
            return type(item)(visit(v) for v in item)
        if not changed and isinstance(item, float):
            changed = True
            return item + abs(item)*10 + 1
        if not changed and isinstance(item, (int, bool)):
            changed = True
            return not item if isinstance(item, bool) else item+1
        return item
    result = visit(value)
    if not changed:
        raise ValueError("quality negative control needs a numeric observation")
    return result


FAILED_OBSERVATION_FORMAT = "opop.failed-observation-evidence.v1"


def retained_observation(value: Any) -> dict:
    """Lossless evidence copy of an already-produced observation.

    An unsupported tree stays honestly described instead of being fabricated,
    rounded or silently replaced by a later value; the comparison verdict never
    depends on this copy.
    """
    try:
        return {"retained": True, "observation": snapshot(value)}
    except TypeError as exc:
        return {"retained": False, "reason": f"complete observation not retained: {exc}"}


def failed_observation_record(rank: int, phase: str, kind: str, step: int,
                              comparison: dict, expected: Any, actual: Any) -> dict:
    """Pair one failed comparison with its expected reference and actual observation."""
    return {"rank": rank, "phase": phase, "kind": kind, "continuous_step": step,
            "comparison": comparison, "expected_reference": retained_observation(expected),
            "actual_observation": retained_observation(actual)}


def failed_evidence_destination(base: Path) -> Path:
    """Never overwrite an earlier reference or evidence artifact."""
    candidate, ordinal = base, 0
    while candidate.exists():
        ordinal += 1
        candidate = base.with_name(f"{base.stem}-{ordinal}{base.suffix}")
    return candidate


def persist_failed_observations(records: list, path: Path, *, rank: int, reference_path: Path) -> dict:
    """Publish complete failed-comparison observations through the lossless store.

    The summary carries explicit artifact provenance instead of tensor or text
    bodies. A retention fault surfaces in the provenance instead of raising past
    an already-failed comparison: persistence can never turn a failed comparison
    into success, and failure, process completion, quality validity and
    acceptance stay separate. A saved artifact is review evidence only, not a
    new execution, a quality pass, performance acceptance or a causal diagnosis.
    """
    from kernel_optimizer.project.reference_store import save_reference
    provenance = {"artifact": str(path), "saved": False, "rank": rank,
                  "expected_reference": str(reference_path),
                  "records": [{"phase": record["phase"], "kind": record["kind"],
                               "continuous_step": record["continuous_step"],
                               "actual_retained": record["actual_observation"]["retained"]}
                              for record in records],
                  "scope": "review evidence only: complete already-produced failed-comparison "
                           "observations, not a new execution, quality pass, performance "
                           "acceptance or causal diagnosis"}
    try:
        save_reference({"schema": FAILED_OBSERVATION_FORMAT, "records": records}, path)
    except Exception as exc:
        # Chosen error behavior: keep the failed verdict and report the retention
        # fault instead of crashing the worker or masking the comparison failure.
        provenance["persistence_error"] = f"{type(exc).__name__}: {exc}"
        return provenance
    provenance["saved"] = True
    return provenance


def worker_entry(context: dict) -> dict:
    if context["parameters"].get("action") != "candidate_diagnostics":
        return _worker_entry(context)
    from kernel_optimizer.project.candidate_diagnostics import CandidateTrace
    from kernel_optimizer.runtime.execution import write_json
    trace = CandidateTrace(context["parameters"].get("bundles", []))
    try:
        with trace:
            result = _worker_entry(context, candidate_trace=trace)
        return {**result, "candidate_diagnostics": trace.report()}
    finally:
        write_json(Path(context["output"])/f"candidate-diagnostics-rank-{context['rank']}.json", trace.report())


def _worker_entry(context: dict, *, candidate_trace=None) -> dict:
    # Bindings own patches, hooks and references into adapter state. Unwind
    # every installed/partially installed bundle before leaving this entry;
    # the outer worker destroys its process group only after entry returns.
    from kernel_optimizer.project.resource_lifecycle import ResourceCleanupStack
    from kernel_optimizer.project import execution_policy
    import torch
    with ResourceCleanupStack() as resources:
        scope = execution_policy.attach(context, context["parameters"]["request"],
                                        resources, torch_module=torch)
        try:
            result = _evaluate_entry(context, resources, candidate_trace=candidate_trace, scope=scope)
        finally:
            if scope is not None:
                scope.observe("before_cleanup")
    if scope is not None:
        # One validation consensus after ALL cleanup and outside every clean
        # sample. No workload call, timing barrier or device synchronize added.
        # Late policy drift on one rank cannot leave another rank valid.
        policy_valid = scope.ok
        if torch.distributed.is_initialized():
            flag = torch.tensor(int(policy_valid), device=context["device"], dtype=torch.int32)
            torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MIN)
            policy_valid = bool(flag.item())
        result["execution_policy"] = scope.summary()
        result["execution_policy"]["final_rank_consensus_valid"] = policy_valid
        if not policy_valid and not result.get("failure"):
            result["failure"] = ("execution_policy_baseline_violated"
                if not context["parameters"].get("bundles") else "execution_policy_violated")
        result["valid"] = bool(result.get("valid", False)) and policy_valid
    return result


def _evaluate_entry(context: dict, resources, *, candidate_trace=None, scope=None) -> dict:
    import torch
    parameters = context["parameters"]
    request = parameters["request"]
    action = parameters.get("action", "controls")
    ablation = parameters.get("collector_options", {}) if action in {
        "binding_ablation", "python_runtime_profile", "execution_timeline"} else {}
    passthrough = set(ablation.get("passthrough_bundles", []))
    if passthrough - {b["id"] for b in parameters.get("bundles", [])}:
        raise ValueError("diagnostic passthrough references an absent bundle")
    if ablation.get("direct") and parameters.get("bundles"):
        raise ValueError("direct adapter ablation requires an unmodified revision")
    # Read the real worker's public algorithm-policy state BEFORE the adapter
    # import, apply the frozen contract's explicit baselines (inherit never
    # writes) and register the restore/persist cleanup first so it unwinds
    # last, after every binding close. A request without the contract keeps
    # the exact previous behaviour (scope is None).

    def policy_boundary(stage):
        # Pure reads of the four public booleans at a phase boundary; never
        # inside a timed region, no device sync, no collective of its own.
        if scope is not None:
            scope.observe(stage)

    adapter = load_adapter(Path(parameters["adapter"]))
    policy_boundary("adapter_import")
    state = adapter.prepare(context, request)
    policy_boundary("adapter_prepare")

    def release_state():
        # Tracebacks/import machinery can retain this frame after return.
        # Drop the evaluator's reference after all binding callbacks unwind;
        # do not mutate or guess how to shut down adapter-owned resources.
        nonlocal state
        state = None

    resources.callback(release_state)
    cuda = str(context["device"]).startswith("cuda")
    lifecycle_allocated_peak = torch.cuda.max_memory_allocated() if cuda else 0
    lifecycle_reserved_peak = torch.cuda.max_memory_reserved() if cuda else 0
    policies = math_policy_snapshot()
    bindings = []
    setup = []
    for bundle in parameters.get("bundles", []):
        from kernel_optimizer.project.binding import BindingSession
        specs = load_bundle_specs(bundle)
        cuda = str(context["device"]).startswith("cuda")
        if cuda:
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter_ns()
        expected = bundle.get("expected_calls_by_rank", {}).get(str(context["rank"]), bundle["expected_calls"])
        binding = BindingSession(adapter, state, specs, rank=context["rank"], world_size=context["world_size"],
                                 bundle_id=bundle["id"],
                                 backend=ablation.get("binding_backend", request.get("binding_backend", "legacy")))
        resources.callback(binding.close)
        binding.tracking = False
        passthrough_bundle = bundle["id"] in passthrough
        # The evaluator passes its already-derived rank-local declaration
        # through unchanged: no choosing, expanding, reducing or reordering of
        # the frozen scope. install() validates it BEFORE importing/building
        # the candidate and checks the returned mapping's exact key set before
        # installing anything; the comparison below remains the unchanged
        # exact-acceptance backstop for every bundle.
        installed = binding.install(Path(bundle["file"]), bundle.get("parameters", {}),
                                    diagnostic_passthrough=passthrough_bundle,
                                    passthrough_calls=expected,
                                    expected_calls=expected)
        bundle = {**bundle, "expected_calls": expected}
        if set(installed) != set(expected):
            raise ValueError("installed candidate sites differ from the declared bundle")
        if cuda:
            torch.cuda.synchronize()
        setup.append({"bundle": bundle["id"], "binding": binding.execution_plan,
                      "elapsed_ms": (time.perf_counter_ns()-started)/1e6,
                      "allocated_bytes": torch.cuda.memory_allocated() if cuda else None,
                      "reserved_bytes": torch.cuda.memory_reserved() if cuda else None,
                      "peak_allocated_bytes": torch.cuda.max_memory_allocated() if cuda else None,
                      "scope": "installation after model prepare; separate from the declared warm-model score"})
        if cuda:
            lifecycle_allocated_peak = max(lifecycle_allocated_peak, torch.cuda.max_memory_allocated())
            lifecycle_reserved_peak = max(lifecycle_reserved_peak, torch.cuda.max_memory_reserved())
        bindings.append((bundle, binding))
        # Candidate code first became reachable inside install(); boundaries
        # from here on are candidate-phase. A passthrough installation runs no
        # candidate code, so those stay original-phase.
        if scope is not None and not passthrough_bundle:
            scope.enter_candidate_window()
        policy_boundary(f"binding_install:{bundle['id']}")
    if sum(binding._mode is not None for _, binding in bindings) > 1:
        for _, binding in bindings:
            binding.use_legacy("multiple functional bundles require existing global dispatch precedence")
    if candidate_trace is not None:
        candidate_trace.phase = "run"
    quality = request["quality"]
    reference_path = Path(parameters.get("reference_dir", context["output"])) / f"reference-rank-{context['rank']}.pt"
    # A borrowed expected reference keeps its directory an input. Newly
    # produced failed-observation evidence, with its local tensor-objects
    # support directory, belongs to this execution's own output; the same
    # output remains the destination when no reference is borrowed.
    failed_evidence_path = Path(context["output"]) / f"failed-observations-rank-{context['rank']}.pt"

    adapter_reset = adapter.reset

    def reset(state):
        # Every original reset is a policy boundary: adapter-owned reset logic
        # runs first, then the public booleans are sampled (outside timing).
        adapter_reset(state)
        policy_boundary("reset")

    def mode(name):
        if callable(getattr(adapter, "set_mode", None)):
            adapter.set_mode(state, name)

    mode("quality")

    distributed = torch.distributed.is_initialized()

    def synchronize():
        if str(context["device"]).startswith("cuda"):
            devices = range(torch.cuda.device_count()) if context["world_size"] == 1 else [torch.cuda.current_device()]
            for device in devices:
                torch.cuda.synchronize(device)

    def consensus(local):
        if not distributed:
            return local
        flag = torch.tensor(int(local), device=context["device"], dtype=torch.int32)
        torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MIN)
        return bool(flag.item())

    def operation(*, track=False):
        if ablation.get("direct"):
            return adapter.run(state)
        try:
            with ExitStack() as stack:
                for _, binding in bindings:
                    binding.tracking = track
                    stack.enter_context(binding.activate())
                return adapter.run(state)
        finally:
            for _, binding in bindings:
                binding.tracking = False

    def invoke(*, track=False):
        nonlocal lifecycle_allocated_peak, lifecycle_reserved_peak
        if cuda:
            lifecycle_allocated_peak = max(lifecycle_allocated_peak, torch.cuda.max_memory_allocated())
            lifecycle_reserved_peak = max(lifecycle_reserved_peak, torch.cuda.max_memory_reserved())
        if callable(getattr(adapter, "before_run", None)):
            adapter.before_run(state)
        elif distributed:
            torch.distributed.barrier()
        synchronize()
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        started = time.perf_counter_ns()
        result = operation(track=track)
        synchronize()
        elapsed = (time.perf_counter_ns()-started)/1e6
        metrics = adapter.metrics(state, result, elapsed)
        if not isinstance(metrics, dict) or any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in metrics.values()):
            raise ValueError("adapter metrics must be finite numeric values")
        metrics["framework.elapsed_ms"] = elapsed
        if cuda:
            lifecycle_allocated_peak = max(lifecycle_allocated_peak, torch.cuda.max_memory_allocated())
            lifecycle_reserved_peak = max(lifecycle_reserved_peak, torch.cuda.max_memory_reserved())
            metrics.update({"framework.peak_allocated_bytes": float(torch.cuda.max_memory_allocated()),
                            "framework.peak_reserved_bytes": float(torch.cuda.max_memory_reserved()),
                            "framework.allocated_bytes": float(torch.cuda.memory_allocated()),
                            "framework.reserved_bytes": float(torch.cuda.memory_reserved()),
                            "framework.lifecycle_peak_allocated_bytes": float(lifecycle_allocated_peak),
                            "framework.lifecycle_peak_reserved_bytes": float(lifecycle_reserved_peak),
                            "framework.total_memory_bytes": float(torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory)})
        policy_boundary("invoke")
        return result, metrics

    def summarize(samples):
        metrics = {name: statistics.median(sample[name] for sample in samples) for name in samples[0]}
        metric_samples, diagnostics = {}, {}
        if request["objective"].get("source"):
            from kernel_optimizer.project.collectors import configured
            mode("profile")
            source = request["objective"]["source"]
            diagnostics = configured(request.get("profiling", {})).resolve(source["collector"]).metric(
                adapter, state, operation, synchronize, context, source, int(request.get("profiling", {}).get("metric_repeats", 3)))
            metric_samples[request["objective"]["name"]] = diagnostics["values"]
            metrics[request["objective"]["name"]] = statistics.median(diagnostics["values"])
        secondary = {}
        if request.get("diagnostic_metrics"):
            from kernel_optimizer.project.metric_diagnostics import collect
            mode("profile")
            secondary = collect(request, adapter, state, operation, synchronize, context, metrics, metric_samples)
        if request["objective"]["name"] not in metrics:
            raise ValueError(f"evaluator omitted objective {request['objective']['name']}")
        return {"metrics": metrics, "metric_samples": metric_samples, "diagnostics": diagnostics,
                **({"diagnostic_metrics": secondary} if secondary else {})}

    def measure_once():
        # Keep the current result alive through metrics(), then release the
        # evaluator's reference before the next invocation. Adapter-owned state
        # is untouched. Legacy requests retain their original lifetime below.
        result, metrics = invoke()
        return metrics

    invocation_lifetime = request.get("measurement_lifetime", "legacy") == "invocation"

    if action == "candidate_diagnostics":
        reset(state)
        for _ in range(request["continuous_steps"]):
            invoke(track=True)
        return {"valid": True, "coverage": {
            bundle["id"]: {"counts": dict(binding.counts), "fallbacks": dict(binding.fallbacks),
                           **binding.path_telemetry()} for bundle, binding in bindings},
                "fast_path_audit": {bundle["id"]: binding.fast_path_audit() for bundle, binding in bindings},
                "scope": "Diagnostic execution only; no quality or performance acceptance"}
    if action == "collective_calibration":
        from kernel_optimizer.project.calibration import capture as calibrate
        return calibrate(context, parameters["collector_options"])
    if action == "nccl_tuning":
        mode("profile")
        for _ in range(request["warmup"] + 1):
            reset(state)
            invoke()
        return {"valid": True, "scope": "Tuning-log diagnostic only; no quality or performance acceptance"}
    if action == "telemetry_profile":
        from kernel_optimizer.project.telemetry import capture as telemetry_capture
        mode("profile")
        for _ in range(request["warmup"]):
            reset(state); invoke()
        return telemetry_capture(adapter, state, operation, synchronize, context, request)
    if action == "nsys_profile":
        from kernel_optimizer.project.nsys import capture as nsys_capture
        mode("profile")
        for _, binding in bindings:
            binding.tracking = False
        for _ in range(request["warmup"]):
            reset(state); invoke()
        options = parameters.get("collector_options") or {}
        module_nvtx_hooks = bool(options.get("module_nvtx_hooks", True))
        return nsys_capture(adapter, state, operation, synchronize, module_nvtx_hooks=module_nvtx_hooks)
    if action == "ncu_profile":
        from kernel_optimizer.project.ncu import capture as ncu_capture
        mode("profile")
        for _, binding in bindings:
            binding.tracking = False
        for _ in range(request["warmup"]):
            reset(state); invoke()
        return ncu_capture(adapter, state, operation, synchronize)
    if action == "execution_timeline":
        from kernel_optimizer.project.timeline import capture
        mode("measure")
        for _ in range(request["warmup"]):
            reset(state); invoke()
        return capture(adapter, state, operation, synchronize, context)
    if action == "python_runtime_profile":
        from kernel_optimizer.project.python_profile import capture
        mode("measure")
        for _ in range(request["warmup"]):
            reset(state); invoke()
        return capture(adapter, state, operation, synchronize, context)
    if action == "profile":
        mode("profile")
        from kernel_optimizer.project.discovery import capture
        from kernel_optimizer.runtime.execution import write_json
        for _, binding in bindings:
            binding.tracking = False
        for _ in range(request["warmup"]):
            reset(state); invoke()
        try:
            for _, binding in bindings:
                binding.diagnostic = True
            observed = capture(adapter, state, Path(context["output"]), context["rank"], operation, synchronize)
        finally:
            for _, binding in bindings:
                binding.diagnostic = False
        from kernel_optimizer.project.communication import probe, normalize, transports, available_fields
        import json
        policy = request.get("communication", "auto")
        manifest = probe(context, policy, request.get("tools"))
        observed["capabilities"] = manifest.model_dump(mode="json")
        applicable = policy != "off" and (context["world_size"] > 1 or torch.cuda.device_count() > 1)
        if applicable:
            observed["communication"] = normalize(json.loads(Path(observed["trace"]).read_text()), observed, context["rank"])
            observed["communication"]["transport"] = transports(Path(context["output"]).glob("nccl.*.log"))
            from kernel_optimizer.project.communication import bucket_inventory, attach_bucket_candidates
            attach_bucket_candidates(observed["communication"], bucket_inventory(adapter, state, observed))
        else:
            observed["communication"] = {"status": "not_applicable", "reason": "disabled" if policy == "off" else "single-device task"}
        if policy == "required":
            required = set(request.get("required_observations") or ["nccl_kernel_duration"])-{"cross_rank_collectives"}
            available = available_fields(observed["communication"]) | {field.name for field in manifest.fields if field.status == "observed"}
            if required-available:
                raise ValueError(f"required communication observations unavailable: {sorted(required-available)}")
        destination = Path(context["output"]) / f"discovery-rank-{context['rank']}.json"
        write_json(destination, observed)
        return {"valid": True, "discovery": str(destination), "coverage": observed["coverage"],
                "call_sites": len(observed["calls"]), "groups": len(observed["groups"])}
    if action in {"evaluate", "evaluate_quality_only", "binding_ablation"}:
        import warnings as _warnings
        from kernel_optimizer.project.reference_store import load_reference
        reference = load_reference(reference_path)
        reset(state)
        checks = []
        failed_records = []
        captured_warnings: list[str] = []
        with _warnings.catch_warnings(record=True) as _caught_w:
            _warnings.simplefilter("always")
            for index in range(request["continuous_steps"]):
                result, _ = invoke(track=True)
                observed = adapter.observe(state, result)
                check = compare(observed, reference[index], quality)
                checks.append({"continuous_step": index, **check})
                if not check["passed"]:
                    # Copy at observation time so a later invocation cannot turn
                    # this evidence into a later value; review evidence only.
                    failed_records.append(failed_observation_record(
                        context["rank"], "evaluate", "failed_quality_comparison", index,
                        check, reference[index], observed))
        seen_w: set[str] = set()
        for w in _caught_w:
            msg = f"{getattr(w.category, '__name__', 'Warning')}: {str(w.message)[:200]}"
            if msg not in seen_w:
                seen_w.add(msg)
                captured_warnings.append(msg)
                if len(captured_warnings) >= 10:
                    break
        # Strict consensus-checked held-out multi-input generalization gate (prevents
        # fixture overfitting when candidates fit auxiliary transforms/codecs, and never
        # silently passes when held_out_validation=true has missing/empty/asymmetric data).
        held_out_checks = []
        held_out_failure = None
        held_out_required = bool(quality.get("held_out_validation"))
        held_out_ref_path = Path(parameters.get("reference_dir", context["output"])) / f"held-out-reference-rank-{context['rank']}.pt"
        has_ho_callback = callable(getattr(adapter, "held_out_observations", None))
        has_ho_ref = held_out_ref_path.is_file()
        any_ho_present = not consensus(not (has_ho_callback or has_ho_ref))
        can_run_ho = consensus(has_ho_callback and has_ho_ref)
        if can_run_ho:
            expected_ho = load_reference(held_out_ref_path)
            expected_ho_valid = isinstance(expected_ho, (list, tuple)) and len(expected_ho) > 0
            if consensus(expected_ho_valid):
                actual_ho = adapter.held_out_observations(state, lambda: operation(track=False))
                if not isinstance(actual_ho, (list, tuple)) or len(actual_ho) == 0:
                    held_out_failure = "empty_held_out_observations"
                elif len(actual_ho) != len(expected_ho):
                    held_out_failure = f"held_out_count_mismatch: got {len(actual_ho)}, expected {len(expected_ho)}"
                else:
                    for ho_idx, (act_item, exp_item) in enumerate(zip(actual_ho, expected_ho, strict=True)):
                        # Verify explicit sample IDs when held-out entries are keyed dicts.
                        id_mismatch = None
                        if isinstance(exp_item, dict):
                            for id_key in ("sample_id", "id"):
                                if id_key in exp_item:
                                    if not isinstance(act_item, dict) or act_item.get(id_key) != exp_item.get(id_key):
                                        id_mismatch = f"held_out[{ho_idx}].{id_key}: got {act_item.get(id_key) if isinstance(act_item, dict) else None!r}, expected {exp_item.get(id_key)!r}"
                                        break
                        if id_mismatch is not None:
                            ho_check = {"passed": False, "reason": id_mismatch}
                        else:
                            ho_check = compare(act_item, exp_item, quality, path=f"held_out[{ho_idx}]")
                        held_out_checks.append({"held_out_index": ho_idx, **ho_check})
                        if not ho_check["passed"]:
                            failed_records.append(failed_observation_record(
                                context["rank"], "evaluate_held_out", "failed_held_out_generalization", ho_idx,
                                ho_check, exp_item, act_item))
            else:
                held_out_failure = "empty_held_out_reference"
        elif held_out_required or any_ho_present:
            if not has_ho_callback:
                held_out_failure = "missing_held_out_observations_callback"
            elif not has_ho_ref:
                held_out_failure = "missing_held_out_reference_file"
            else:
                held_out_failure = "asymmetric_held_out_setup_across_ranks"
        observed = None
        coverage = {bundle["id"]: {"counts": dict(binding.counts), "fallbacks": dict(binding.fallbacks),
                                   "required": bundle["expected_calls"], **binding.path_telemetry()} for bundle, binding in bindings}
        fast_path_audit = {bundle["id"]: binding.fast_path_audit() for bundle, binding in bindings}
        covered = all(set(bundle["expected_calls"]) <= set(binding.counts) for bundle, binding in bindings)
        unchanged = policies == math_policy_snapshot()
        # Policy violations join the SAME consensus boundary as the existing
        # gates: every rank reaches this collective, so no rank leaves early
        # for a policy mismatch while another enters the next one.
        policy_ok = scope.ok if scope is not None else True
        if held_out_required or any_ho_present:
            held_out_ok = (can_run_ho and held_out_failure is None
                           and len(held_out_checks) > 0
                           and all(c["passed"] for c in held_out_checks))
        else:
            held_out_ok = True
        valid = consensus(all(check["passed"] for check in checks) and held_out_ok and covered and unchanged and policy_ok)
        samples = []
        if valid and action != "evaluate_quality_only":
            if invocation_lifetime:
                result = None
            mode("measure")
            for _, binding in bindings:
                binding.tracking = False
            for _ in range(request["warmup"]):
                reset(state); invoke()
            for _ in range(request["repeats"]):
                reset(state)
                if invocation_lifetime:
                    samples.append(measure_once())
                else:
                    _, metrics = invoke()
                    samples.append(metrics)
        # Timing invocations are boundaries too: a late, undeclared change
        # still invalidates this rank's result instead of hiding behind the
        # already-computed verdict. No new collective is introduced; every
        # rank completes the same symmetric path and its own verdict reflects
        # its own evidence.
        policy_final = scope.ok if scope is not None else True
        evaluation_result = {"valid": valid and policy_final, "checks": checks,
                             **({"held_out_checks": held_out_checks} if held_out_checks else {}),
                             **({"held_out_failure": held_out_failure} if held_out_failure is not None else {}),
                             "coverage": coverage,
                             "fast_path_audit": fast_path_audit,
                             **({"runtime_warnings": captured_warnings} if captured_warnings else {}),
                             "math_policy_unchanged": unchanged,
                             "math_policy_initial": policies,
                             **({"failure": "execution_policy_violated"}
                                if scope is not None and valid and not policy_final else {}),
                             **({"execution_policy": scope.summary()} if scope is not None else {}),
                             "setup": setup,
                             "setup_total_ms": round(sum(float(s.get("elapsed_ms") or 0.0) for s in setup), 4),
                             "samples": samples, **(summarize(samples) if samples else {"metrics": {}}),
                             **({"diagnostic_ablation": {"options": ablation, "scope":
                                 "Quality-checked diagnostic; no candidate acceptance. Passthrough omits candidate build and computation; measures site binding, not a deployable candidate."}}
                                if action == "binding_ablation" else {}),
                             "bundle_hashes": context.get("revision", {}).get("bundle_hashes", {})}
        if failed_records:
            evaluation_result["failed_observation_evidence"] = persist_failed_observations(
                failed_records, failed_evidence_destination(failed_evidence_path),
                rank=context["rank"], reference_path=reference_path)
        return evaluation_result
    if action != "controls":
        raise ValueError(f"unsupported evaluator action: {action}")
    reset(state)
    reference = []
    for _ in range(request["continuous_steps"]):
        result, _ = invoke()
        reference.append(snapshot(adapter.observe(state, result)))
    from kernel_optimizer.project.reference_store import save_reference
    save_reference(reference, reference_path)
    held_out_required = bool(quality.get("held_out_validation"))
    has_ho_callback = callable(getattr(adapter, "held_out_observations", None))
    all_have_ho = consensus(has_ho_callback)
    any_have_ho = not consensus(not has_ho_callback)
    if held_out_required and not all_have_ho:
        return {"valid": False, "failure": "missing_held_out_observations_callback",
                **({"execution_policy": scope.summary()} if scope is not None else {})}
    if any_have_ho and not all_have_ho:
        return {"valid": False, "failure": "asymmetric_held_out_observations_callback",
                **({"execution_policy": scope.summary()} if scope is not None else {})}
    if all_have_ho:
        raw_ho = adapter.held_out_observations(state, lambda: operation(track=False))
        ho_nonempty = isinstance(raw_ho, (list, tuple)) and len(raw_ho) > 0
        if not consensus(ho_nonempty):
            return {"valid": False, "failure": "empty_held_out_observations",
                    **({"execution_policy": scope.summary()} if scope is not None else {})}
        held_out_ref = [snapshot(item) for item in raw_ho]
        held_out_ref_path = Path(parameters.get("reference_dir", context["output"])) / f"held-out-reference-rank-{context['rank']}.pt"
        save_reference(held_out_ref, held_out_ref_path)
    reset(state)
    reset_checks = []
    reset_records = []
    for index in range(request["continuous_steps"]):
        result, _ = invoke()
        observed = adapter.observe(state, result)
        check = compare(observed, reference[index], quality)
        reset_checks.append(check)
        if not check["passed"]:
            # Copy at observation time so a later invocation cannot turn this
            # evidence into a later value; review evidence only.
            reset_records.append(failed_observation_record(
                context["rank"], "reset", "failed_control_comparison", index,
                check, reference[index], observed))
    observed = None
    if not consensus(all(check["passed"] for check in reset_checks)):
        reset_failure = {"valid": False, "failure": "state_reset_or_reference_instability", "checks": reset_checks,
                         **({"execution_policy": scope.summary()} if scope is not None else {})}
        if reset_records:
            reset_failure["failed_observation_evidence"] = persist_failed_observations(
                reset_records, failed_evidence_destination(failed_evidence_path),
                rank=context["rank"], reference_path=reference_path)
        return reset_failure
    original = adapter.run
    calls = 0
    def identity(state):
        nonlocal calls
        calls += 1
        return original(state)
    adapter.run = identity
    reset(state)
    result, _ = invoke()
    observed = snapshot(adapter.observe(state, result))
    identity_check = compare(observed, reference[0], quality)
    wrong_observation = corrupt(observed)
    wrong_output = compare(wrong_observation, reference[0], quality)
    identity_covered = calls > 0
    adapter.run = original
    calls = 0
    reset(state)
    result, _ = invoke()
    uncovered = adapter.observe(state, result)
    uncovered_quality = compare(uncovered, reference[0], quality)
    missing_coverage_rejected = calls == 0 and uncovered_quality["passed"]
    controls_local_ok = (identity_check["passed"] and identity_covered
                         and not wrong_output["passed"] and missing_coverage_rejected)
    # The frozen policy conditions join the existing symmetric consensus: a
    # baseline change at an original boundary fails the controls with the
    # specific field/stage/rank detail retained in the summary and evidence.
    controls_valid = consensus(controls_local_ok and (scope.ok if scope is not None else True))
    if not controls_valid:
        control_records = []
        if not identity_check["passed"]:
            control_records.append(failed_observation_record(
                context["rank"], "identity", "failed_control_comparison", 0,
                identity_check, reference[0], observed))
        if wrong_output["passed"]:
            # The negative control was expected to be rejected; keep what was
            # actually compared, marked as a mismatch rather than a failed control.
            control_records.append(failed_observation_record(
                context["rank"], "negative_control", "expected_negative_control_mismatch", 0,
                wrong_output, reference[0], wrong_observation))
        if not uncovered_quality["passed"]:
            control_records.append(failed_observation_record(
                context["rank"], "missing_coverage", "failed_control_comparison", 0,
                uncovered_quality, reference[0], uncovered))
        control_failure = {"valid": False,
                           "failure": ("execution_policy_baseline_violated" if scope is not None and not scope.ok
                                       else "identity_or_negative_control_failed_on_a_rank"),
                           "identity": identity_check, "wrong_output": wrong_output, "coverage": missing_coverage_rejected,
                           **({"execution_policy": scope.summary()} if scope is not None else {})}
        if control_records:
            control_failure["failed_observation_evidence"] = persist_failed_observations(
                control_records, failed_evidence_destination(failed_evidence_path),
                rank=context["rank"], reference_path=reference_path)
        return control_failure
    observed = None
    wrong_observation = None
    uncovered = None
    if invocation_lifetime:
        result = None
    mode("measure")
    for _ in range(request["warmup"]):
        reset(state); invoke()
    samples = []
    for _ in range(request["repeats"]):
        reset(state)
        if invocation_lifetime:
            metrics = measure_once()
        else:
            _, metrics = invoke()
        samples.append(metrics)
    metric_names = set(samples[0])
    if any(set(sample) != metric_names for sample in samples):
        raise ValueError("metric schema changes across repeated runs")
    # Late boundaries (warmup/timed repeats) fold into this rank's own verdict
    # after every rank has completed the same symmetric path.
    return {"valid": controls_valid and (scope is None or scope.ok),
            "math_policy_initial": policies,
            "controls": {"reset": reset_checks, "identity": identity_check, "identity_covered": identity_covered,
                         "wrong_output_rejected": not wrong_output["passed"], "missing_coverage_rejected": missing_coverage_rejected},
            "samples": samples, **summarize(samples),
            **({"execution_policy": scope.summary()} if scope is not None else {}),
            "reference": str(reference_path), "models": list(adapter.models(state))}
