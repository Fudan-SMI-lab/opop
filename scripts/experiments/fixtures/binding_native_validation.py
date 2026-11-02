"""Generic native BindingSession compatibility validation for the supplied framework revision."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace
import weakref

import torch
import torch.distributed as dist

from kernel_optimizer.project.binding import BindingSession
from kernel_optimizer.project.discovery import phase, tensor_description

CUSTOM_NAMESPACE = "nbv_native_validation"
PROJECT_RUN_SCOPE = hashlib.sha256(b"project.invoke|run").hexdigest()[:24]
MEMORY_BUDGET_BYTES = 64 * 1024 * 1024

_OPERATOR_STATE: dict = {}

LIMITATIONS = [
    "Correctness-only native regression: no timing thresholds, performance comparison, speedup or "
    "acceptance-policy claims; every recorded elapsed_ms value is context information only and is never asserted.",
    "Communication checks cover all_reduce(SUM) on the worker-owned default NCCL process group in three modes "
    "(eager unbound, eager inside the bound workload, captured inside a per-rank CUDA graph); other collectives, "
    "subgroups, backends and multi-node topologies are not exercised.",
    "The captured-communication check verifies only graph-captured all_reduce replay, and the eager checks verify "
    "only eager execution; success of one mode is explicitly not claimed as proof of the other.",
    "Profiler label evidence records CPU-side Python annotations emitted by the binding wrapper; GPU kernel "
    "completion is established by exact current-output comparisons, never by labels, counters, checksums or pointers.",
    "Fixtures are small float64 tensors with integer (exactly representable) values on the worker-assigned CUDA "
    "device; no pretrained model, vLLM, compiler tuning or task adapter is used.",
    "Graph checks use one small local-kernel graph and one small all_reduce graph per rank; arbitrary stream "
    "topologies, nested graphs, concurrent capture and injected device or collective faults are out of scope.",
    "The deterministic exception checks raise synchronous Python exceptions from a replacement and from workload "
    "code; no device fault or mismatched collective call is injected.",
    "Lifecycle release checks rely on immediate reference-count reclamation after close() (gc.collect is not "
    "called); reference cycles introduced by other code would not be observed.",
]


def _shift_kernel(value, amount):
    return value + amount


def _shift_operator():
    if "op" not in _OPERATOR_STATE:
        library = torch.library.Library(CUSTOM_NAMESPACE, "DEF")
        library.define("shift(Tensor value, float amount) -> Tensor")
        library.impl("shift", _shift_kernel, "CPU")
        library.impl("shift", _shift_kernel, "CUDA")
        _OPERATOR_STATE["library"] = library
        _OPERATOR_STATE["op"] = getattr(torch.ops, CUSTOM_NAMESPACE).shift.default
    return _OPERATOR_STATE["op"]


def _py_relu(value):
    return value if value > 0 else 0.0


def _sig(args, kwargs=None):
    return {"args": tensor_description(args), "kwargs": tensor_description(kwargs or {})}


def _scope(root, path, phase_name):
    target = root + ("." + path if path else "")
    return hashlib.sha256((target + "|" + phase_name).encode()).hexdigest()[:24]


def _positive(seed, count, salt):
    return [float((seed + salt * (7 + i)) % 997 + 1) for i in range(count)]


def _signed(seed, count, salt):
    return [float((seed + salt * (11 + i)) % 997 - 498) for i in range(count)]


def _tensor(values, device):
    return torch.tensor(values, dtype=torch.float64, device=device)


def _tolist(tensor):
    return tensor.detach().clone().cpu().tolist()


def _new_record(name):
    return {"name": name, "status": "passed", "assertions": [], "coverage": {}, "evidence": {}}


def _record_assertion(record, claim, expected, observed):
    if expected != observed:
        raise AssertionError(f"{claim}: expected {expected!r}, observed {observed!r}")
    record["assertions"].append({"claim": claim, "expected": expected, "observed": observed,
                                 "comparison": "exact equality"})


def _record_tensor_assertion(record, claim, actual_tensor, expected_list):
    observed = _tolist(actual_tensor)
    _record_assertion(record, claim, expected_list, observed)


def _plan_evidence(binding):
    plan = binding.execution_plan
    return {"requested": plan.get("requested"), "effective": plan.get("effective"),
            "reason": plan.get("reason"), "scope_enabled": binding.scope_enabled,
            "functional_sites": plan.get("functional_sites"), "scope_ids": plan.get("scope_ids")}


def _assert_plan(record, binding, effective, scope_enabled):
    _record_assertion(record, "execution_plan effective backend", effective,
                      binding.execution_plan["effective"])
    _record_assertion(record, "scope_enabled flag", scope_enabled, binding.scope_enabled)


def _record_operator_identity(record, binding, ident, live_overload):
    reference = binding.references[ident]
    _record_assertion(record, f"{ident} reference is the live registered operator object", True,
                      reference is live_overload)
    record["evidence"].setdefault("live_operator_identity", {})[ident] = {
        "reference_str": str(reference), "is_live_overload": reference is live_overload}


def _candidate_file(env, filename, body):
    path = env.cand_dir / filename
    path.write_text(body, encoding="utf-8")
    return path


def _close_and_assert(record, binding, label):
    binding.close()
    binding.close()
    _record_assertion(record, f"{label}: owned adapter reference released", None, binding.adapter)
    _record_assertion(record, f"{label}: owned state reference released", None, binding.state)
    _record_assertion(record, f"{label}: references cleared", {}, dict(binding.references))
    _record_assertion(record, f"{label}: modules cleared", {}, dict(binding.modules))
    _record_assertion(record, f"{label}: functionals cleared", {}, dict(binding.functionals))
    _record_assertion(record, f"{label}: restore list cleared", [], list(binding.restores))
    _record_assertion(record, f"{label}: hook handles cleared", [], list(binding.handles))
    _record_assertion(record, f"{label}: models mapping dropped without emptying owner", {}, binding.models)


def _synchronize_boundary(env, tag):
    torch.cuda.synchronize()
    if dist.is_available() and dist.is_initialized():
        dist.barrier()
    env.boundaries.append(tag)
    env.boundary_count += 1


def _mirror_round(xv, av, bv):
    return {
        "replaced": [_py_relu(v) + 7.0 for v in xv],
        "inplace": [_py_relu(v) for v in xv],
        "other": [xv[i] - bv[i] for i in range(len(xv))],
        "matched": [av[i] + 2.0 * bv[i] + 11.0 for i in range(len(av))],
        "matched_original": [av[i] + 2.0 * bv[i] for i in range(len(av))],
        "wrong_alpha": [av[i] + 3.0 * bv[i] for i in range(len(av))],
        "no_kwargs": [av[i] + bv[i] for i in range(len(av))],
    }


def _check_functional_identity_and_kwargs(env):
    record = _new_record("functional_operator_identity_signatures_and_kwargs_legacy")
    seed, device = env.seed, env.device
    xv, av, bv = _signed(seed, 4, 1), _positive(seed, 4, 2), _positive(seed, 4, 3)
    x, a, b = _tensor(xv, device), _tensor(av, device), _tensor(bv, device)
    state = {"x": x, "a": a, "b": b}

    def workload(current):
        return (torch.relu(current["x"]),
                torch.relu_(current["x"].clone()),
                torch.sub(current["x"], current["b"]),
                torch.add(current["a"], current["b"], alpha=2.0),
                torch.add(current["a"], current["b"], alpha=3.0),
                torch.add(current["a"], current["b"]))

    adapter = SimpleNamespace(models=lambda current: {}, reset=lambda current: None, run=workload)
    sites = [{"id": "relu_site", "kind": "functional", "target": "aten.relu.default",
              "phase": "run", "site_parent": None, "signatures": [_sig((x,))]},
             {"id": "add_site", "kind": "functional", "target": "aten.add.Tensor",
              "phase": "run", "site_parent": None, "signatures": [_sig((a, b), {"alpha": 2.0})]}]
    file = _candidate_file(env, "identity_candidate.py",
                           "def build(c):\n"
                           "    refs = c['references']\n"
                           "    def relu_replacement(t):\n"
                           "        return refs['relu_site'](t) + 7.0\n"
                           "    def add_replacement(left, right, alpha=2.0):\n"
                           "        return refs['add_site'](left, right, alpha=alpha) + 11.0\n"
                           "    return {'relu_site': relu_replacement, 'add_site': add_replacement}\n")
    binding = BindingSession(adapter, state, sites, rank=env.rank, world_size=env.world,
                             bundle_id="identity")
    _record_operator_identity(record, binding, "relu_site", torch.ops.aten.relu.default)
    _record_operator_identity(record, binding, "add_site", torch.ops.aten.add.Tensor)
    installed = binding.install(file, {"seed": seed})
    _record_assertion(record, "installed replacement sites", ["add_site", "relu_site"],
                      sorted(installed))

    rounds = env.warmups + env.repeats
    round_evidence = []
    for index in range(rounds):
        xv = [v + (index + 1) for v in xv]
        av = [v + 2.0 * (index + 1) for v in av]
        x.add_(float(index + 1))
        a.add_(2.0 * float(index + 1))
        expected = _mirror_round(xv, av, bv)
        replaced, inplace, other, matched, wrong_alpha, no_kwargs = binding.invoke()
        _record_tensor_assertion(record, f"round {index}: declared operator+signature executes replacement",
                                 replaced, expected["replaced"])
        _record_tensor_assertion(record, f"round {index}: other overload aten.relu_.default not replaced",
                                 inplace, expected["inplace"])
        _record_tensor_assertion(record, f"round {index}: other operator aten.sub.Tensor not replaced",
                                 other, expected["other"])
        _record_tensor_assertion(record, f"round {index}: kwargs signature matched and kwargs forwarded",
                                 matched, expected["matched"])
        _record_tensor_assertion(record, f"round {index}: different alpha kwarg does not match",
                                 wrong_alpha, expected["wrong_alpha"])
        _record_tensor_assertion(record, f"round {index}: missing kwarg does not match",
                                 no_kwargs, expected["no_kwargs"])
        round_evidence.append({"round": index, "stage": "warmup" if index < env.warmups else "measured",
                               "inputs": {"x": xv, "a": av, "b": bv}, "expected": expected,
                               "observed": [replaced.tolist(), inplace.tolist(), other.tolist(),
                                            matched.tolist(), wrong_alpha.tolist(), no_kwargs.tolist()]})
    _record_assertion(record, "replacement coverage counts after rounds",
                      {"relu_site": rounds, "add_site": rounds}, dict(binding.counts))
    _record_assertion(record, "reference invocation counts after rounds",
                      {"relu_site": rounds, "add_site": rounds}, dict(binding.reference_calls))
    _record_assertion(record, "functional nonmatching calls produce no module fallback counters",
                      {}, dict(binding.fallbacks))

    binding.tracking = False
    expected = _mirror_round(xv, av, bv)
    replaced, inplace, other, matched, wrong_alpha, no_kwargs = binding.invoke()
    _record_tensor_assertion(record, "tracking disabled: replacements still execute", replaced,
                             expected["replaced"])
    _record_assertion(record, "tracking disabled: counters do not advance",
                      {"relu_site": rounds, "add_site": rounds}, dict(binding.counts))
    binding.tracking = True
    record["evidence"]["plan_receipt"] = _plan_evidence(binding)
    record["evidence"]["rounds"] = round_evidence
    _close_and_assert(record, binding, "identity session")
    x_total = float(sum(index + 1 for index in range(rounds)))
    a_total = 2.0 * x_total
    baseline = _mirror_round([v - x_total for v in xv], [v - a_total for v in av], bv)
    state["x"].sub_(x_total)
    state["a"].sub_(a_total)
    post = adapter.run(state)
    _record_tensor_assertion(record, "original behavior restored after close", post[0], baseline["inplace"])
    _record_tensor_assertion(record, "original kwargs behavior restored after close", post[3],
                             baseline["matched_original"])
    record["coverage"] = {"replaced_sites": dict(binding.counts), "backends": ["legacy"],
                          "operators": ["aten.relu.default", "aten.relu_.default", "aten.sub.Tensor",
                                        "aten.add.Tensor"],
                          "nonmatching_cases": ["other_overload", "other_operator", "different_alpha_kwarg",
                                                "missing_kwarg"],
                          "kwargs_forwarded": True, "tracking_toggle_checks": True}
    return record


class _ShiftLeaf(torch.nn.Module):
    def __init__(self, operator):
        super().__init__()
        self.operator = operator

    def forward(self, x):
        return self.operator(x, 3.0) + torch.relu(x)


class _ShiftRoot(torch.nn.Module):
    def __init__(self, leaf):
        super().__init__()
        self.leaf = leaf

    def forward(self, x):
        return torch.relu(x) + self.leaf(x)


def _shift_mirror(xv, custom_delta=0.0, leaf_relu_delta=0.0, root_relu_delta=0.0):
    leaf = [(v + 3.0 + custom_delta + _py_relu(v) + leaf_relu_delta) for v in xv]
    return [(_py_relu(v) + root_relu_delta) + leaf[i] for i, v in enumerate(xv)]


def _check_nearest_module_custom_operator(env):
    record = _new_record("nearest_module_phase_signature_matching_legacy_and_scoped")
    seed, device, operator = env.seed, env.device, env.op
    xv = _signed(seed, 4, 5)
    x = _tensor(xv, device)
    x_other_vals = _signed(seed, 6, 6)
    leaf_scope_run = _scope("model", "leaf", "run")
    root_scope_run = _scope("model", "", "run")
    leaf_scope_decode = _scope("model", "leaf", "decode")

    def fresh():
        model = _ShiftRoot(_ShiftLeaf(operator))
        holder = {"x": _tensor(xv, device)}
        adapter = SimpleNamespace(models=lambda current, m=model: {"model": m},
                                  reset=lambda current: None,
                                  run=lambda current, m=model: m(current["x"]))
        return model, holder, adapter

    three_sites = [{"id": "custom_site", "kind": "functional", "target": str(operator),
                    "phase": "run", "site_parent": leaf_scope_run, "signatures": [_sig((x, 3.0))]},
                   {"id": "leaf_relu", "kind": "functional", "target": "aten.relu.default",
                    "phase": "run", "site_parent": leaf_scope_run, "signatures": [_sig((x,))]},
                   {"id": "root_relu", "kind": "functional", "target": "aten.relu.default",
                    "phase": "run", "site_parent": root_scope_run, "signatures": [_sig((x,))]}]
    ancestor_site = [dict(three_sites[2])]
    decode_sites = [dict(three_sites[1]),
                    {"id": "custom_decode", "kind": "functional", "target": str(operator),
                     "phase": "decode", "site_parent": leaf_scope_decode, "signatures": [_sig((x, 3.0))]}]

    file_three = _candidate_file(env, "nearest_three.py",
                                 "def build(c):\n"
                                 "    refs = c['references']\n"
                                 "    def custom_replacement(value, amount):\n"
                                 "        return refs['custom_site'](value, amount) + 11.0\n"
                                 "    def leaf_relu_replacement(t):\n"
                                 "        return refs['leaf_relu'](t) + 5.0\n"
                                 "    def root_relu_replacement(t):\n"
                                 "        return refs['root_relu'](t) + 9.0\n"
                                 "    return {'custom_site': custom_replacement, 'leaf_relu': leaf_relu_replacement,\n"
                                 "            'root_relu': root_relu_replacement}\n")
    file_ancestor = _candidate_file(env, "nearest_ancestor.py",
                                    "def build(c):\n"
                                    "    refs = c['references']\n"
                                    "    def root_relu_replacement(t):\n"
                                    "        return refs['root_relu'](t) + 9.0\n"
                                    "    return {'root_relu': root_relu_replacement}\n")
    file_decode = _candidate_file(env, "nearest_decode.py",
                                  "def build(c):\n"
                                  "    refs = c['references']\n"
                                  "    def leaf_relu_replacement(t):\n"
                                  "        return refs['leaf_relu'](t) + 5.0\n"
                                  "    def custom_replacement(value, amount):\n"
                                  "        return refs['custom_decode'](value, amount) + 13.0\n"
                                  "    return {'leaf_relu': leaf_relu_replacement, 'custom_decode': custom_replacement}\n")

    expected_three = _shift_mirror(xv, custom_delta=11.0, leaf_relu_delta=5.0, root_relu_delta=9.0)
    expected_ancestor = _shift_mirror(xv, root_relu_delta=9.0)
    expected_run_only = _shift_mirror(xv, leaf_relu_delta=5.0)
    expected_decode = _shift_mirror(xv, custom_delta=13.0)

    for backend in ("legacy", "scoped"):
        model, holder, adapter = fresh()
        binding = BindingSession(adapter, holder, three_sites, rank=env.rank, world_size=env.world,
                                 bundle_id="nearest-three-" + backend, backend=backend)
        _record_operator_identity(record, binding, "custom_site", operator)
        _record_operator_identity(record, binding, "leaf_relu", torch.ops.aten.relu.default)
        binding.install(file_three, {"seed": seed})
        _assert_plan(record, binding, "scoped" if backend == "scoped" else "legacy",
                     backend == "scoped")
        got = binding.invoke()
        _record_tensor_assertion(record, f"{backend}: nearest-module matching fires all three sites", got,
                                 expected_three)
        _record_assertion(record, f"{backend}: per-site coverage counts",
                          {"custom_site": 1, "leaf_relu": 1, "root_relu": 1}, dict(binding.counts))
        record["evidence"].setdefault("plan_receipts", {})[f"three_sites_{backend}"] = _plan_evidence(binding)
        _close_and_assert(record, binding, f"three-sites session {backend}")

        model, holder, adapter = fresh()
        binding = BindingSession(adapter, holder, ancestor_site, rank=env.rank, world_size=env.world,
                                 bundle_id="nearest-ancestor-" + backend, backend=backend)
        binding.install(file_ancestor, {"seed": seed})
        _assert_plan(record, binding, "scoped" if backend == "scoped" else "legacy",
                     backend == "scoped")
        got = binding.invoke()
        _record_tensor_assertion(
            record, f"{backend}: ancestor site does not fire for descendant module's nearest site", got,
            expected_ancestor)
        _record_assertion(record, f"{backend}: only ancestor site counted", {"root_relu": 1},
                          dict(binding.counts))
        _close_and_assert(record, binding, f"ancestor session {backend}")

        model, holder, adapter = fresh()
        binding = BindingSession(adapter, holder, decode_sites, rank=env.rank, world_size=env.world,
                                 bundle_id="nearest-decode-" + backend, backend=backend)
        binding.install(file_decode, {"seed": seed})
        _assert_plan(record, binding, "scoped" if backend == "scoped" else "legacy",
                     backend == "scoped")
        got = binding.invoke()
        _record_tensor_assertion(record, f"{backend}: run phase does not match decode-phase site", got,
                                 expected_run_only)
        with phase("decode"):
            got = binding.invoke()
        _record_tensor_assertion(record, f"{backend}: decode phase matches decode-phase site only", got,
                                 expected_decode)
        _record_assertion(record, f"{backend}: phase transition coverage counts",
                          {"leaf_relu": 1, "custom_decode": 1}, dict(binding.counts))
        record["evidence"].setdefault("plan_receipts", {})[f"decode_sites_{backend}"] = _plan_evidence(binding)
        _close_and_assert(record, binding, f"decode session {backend}")

    x_other = _tensor(x_other_vals, device)
    module_specs = [{"id": "run_site", "kind": "module", "target": "model", "phase": "run",
                     "signatures": [_sig((x_other,))]},
                    {"id": "warm_site", "kind": "module", "target": "model", "phase": "warm",
                     "signatures": [_sig((x,))]}]
    file_module = _candidate_file(env, "nearest_module_guards.py",
                                  "def build(c):\n"
                                  "    def make(ident, delta):\n"
                                  "        ref = c['references'][ident]\n"
                                  "        return lambda t: ref(t) + delta\n"
                                  "    return {name: make(name, 3.0 if name == 'run_site' else 6.0)\n"
                                  "            for name in c['targets']}\n")
    model, holder, adapter = fresh()
    binding = BindingSession(adapter, holder, module_specs, rank=env.rank, world_size=env.world,
                             bundle_id="module-guards")
    binding.install(file_module, {"seed": seed})
    base_x = _shift_mirror(xv)
    base_other = _shift_mirror(x_other_vals)
    got = binding.invoke()
    _record_tensor_assertion(record, "module signature guard: undeclared live signature falls back", got, base_x)
    holder["x"] = x_other
    got = binding.invoke()
    _record_tensor_assertion(record, "module signature guard: declared signature replaced", got,
                             [v + 3.0 for v in base_other])
    with phase("warm"):
        got = binding.invoke()
    _record_tensor_assertion(record, "module phase+signature guard: wrong shape in warm phase falls back",
                             got, base_other)
    holder["x"] = x
    with phase("warm"):
        got = binding.invoke()
    _record_tensor_assertion(record, "module phase+signature guard: warm site replaced", got,
                             [v + 6.0 for v in base_x])
    with phase("other"):
        got = binding.invoke()
    _record_tensor_assertion(record, "module phase guard: unknown phase uses original", got, base_x)
    _record_assertion(record, "module fallback counters",
                      {"run_site": 1, "warm_site": 1}, dict(binding.fallbacks))
    _record_assertion(record, "module replacement coverage counts", {"run_site": 1, "warm_site": 1},
                      dict(binding.counts))
    _close_and_assert(record, binding, "module guards session")
    _record_tensor_assertion(record, "model forward restored and usable after close",
                             adapter.run({"x": x}), base_x)
    record["coverage"] = {"replaced_sites": {"custom_site": 2, "leaf_relu": 4, "root_relu": 4,
                                             "custom_decode": 2, "run_site": 1, "warm_site": 1},
                          "backends": ["legacy", "scoped"], "spec_kinds": ["functional", "module"],
                          "phases": ["run", "decode", "warm", "other"],
                          "operators": [str(operator), "aten.relu.default"],
                          "nearest_module_cases": ["ancestor_only", "leaf_only", "both_levels"],
                          "signature_fallbacks": {"run_site": 1, "warm_site": 1}}
    return record


def _check_project_scope_and_unscoped_global(env):
    record = _new_record("project_scope_unscoped_global_and_phase_delegation")
    seed, device = env.seed, env.device
    av, bv = _positive(seed, 4, 7), _positive(seed, 4, 8)
    xv = _signed(seed, 4, 9)
    a, b, x = _tensor(av, device), _tensor(bv, device), _tensor(xv, device)

    class ReluModule(torch.nn.Module):
        def forward(self, value):
            return torch.relu(value)

    model = ReluModule()

    def workload(current):
        top = torch.mul(current["a"], current["b"])
        inner = model(current["x"])
        return top + inner

    state = {"a": a, "b": b, "x": x}
    adapter = SimpleNamespace(models=lambda current: {"model": model}, reset=lambda current: None,
                              run=workload)
    site = {"id": "top_mul", "kind": "functional", "target": "aten.mul.Tensor", "phase": "decode",
            "site_parent": PROJECT_RUN_SCOPE, "signatures": [_sig((a, b))]}
    file = _candidate_file(env, "project_scope_candidate.py",
                           "def build(c):\n"
                           "    ref = c['references']['top_mul']\n"
                           "    def replacement(left, right):\n"
                           "        return ref(left, right) + 4.0\n"
                           "    return {'top_mul': replacement}\n")
    binding = BindingSession(adapter, state, [site], rank=env.rank, world_size=env.world,
                             bundle_id="project-scope")
    _record_operator_identity(record, binding, "top_mul", torch.ops.aten.mul.Tensor)
    binding.install(file, {"seed": seed})
    plain = [av[i] * bv[i] + _py_relu(xv[i]) for i in range(4)]
    replaced_top = [av[i] * bv[i] + 4.0 + _py_relu(xv[i]) for i in range(4)]
    got = binding.invoke()
    _record_tensor_assertion(record, "run phase: project-scope decode site does not match", got, plain)
    _record_assertion(record, "run phase: no coverage counted", {}, dict(binding.counts))
    with phase("decode"):
        got = binding.invoke()
    _record_tensor_assertion(record, "decode phase: top-level call matches project scope; module call untouched",
                             got, replaced_top)
    _record_assertion(record, "decode phase: exactly the top-level call counted", {"top_mul": 1},
                      dict(binding.counts))
    record["evidence"]["plan_receipt"] = _plan_evidence(binding)
    _close_and_assert(record, binding, "project scope session")
    with phase("decode"):
        got = adapter.run(state)
    _record_tensor_assertion(record, "original behavior restored after close", got, plain)

    def workload_global(current):
        top = torch.relu(current["x"])
        return top + model(current["x"])

    state2 = {"x": _tensor(xv, device)}
    adapter2 = SimpleNamespace(models=lambda current: {"model": model}, reset=lambda current: None,
                               run=workload_global)
    global_site = {"id": "any_relu", "kind": "functional", "target": "aten.relu.default",
                   "phase": "run", "site_parent": None, "signatures": [_sig((x,))]}
    file2 = _candidate_file(env, "unscoped_global_candidate.py",
                            "def build(c):\n"
                            "    ref = c['references']['any_relu']\n"
                            "    def replacement(t):\n"
                            "        return ref(t) + 7.0\n"
                            "    return {'any_relu': replacement}\n")
    binding2 = BindingSession(adapter2, state2, [global_site], rank=env.rank, world_size=env.world,
                              bundle_id="unscoped-global", backend="scoped")
    binding2.install(file2, {"seed": seed})
    _assert_plan(record, binding2, "legacy", False)
    got = binding2.invoke()
    _record_tensor_assertion(record, "unscoped site stays global inside modules and at top level", got,
                             [_py_relu(v) + 7.0 + _py_relu(v) + 7.0 for v in xv])
    _record_assertion(record, "unscoped site coverage counts", {"any_relu": 2}, dict(binding2.counts))
    record["evidence"]["unscoped_plan_receipt"] = _plan_evidence(binding2)
    _close_and_assert(record, binding2, "unscoped global session")
    _record_tensor_assertion(record, "original global workload restored", adapter2.run(state2),
                             [_py_relu(v) + _py_relu(v) for v in xv])
    record["coverage"] = {"replaced_sites": {"top_mul": 1, "any_relu": 2}, "backends": ["legacy", "scoped"],
                          "spec_kinds": ["functional"], "phases": ["run", "decode"],
                          "operators": ["aten.mul.Tensor", "aten.relu.default"],
                          "project_scope_cases": ["phase_mismatch", "phase_match"],
                          "unscoped_global_fallback_to_legacy": True}
    return record


def _check_current_input_mutations(env):
    record = _new_record("current_input_mutations_and_live_object_identity")
    seed, device = env.seed, env.device
    xv, av, bv = _signed(seed, 4, 10), _positive(seed, 4, 11), _positive(seed, 4, 12)
    x, a, b = _tensor(xv, device), _tensor(av, device), _tensor(bv, device)
    state = {"x": x, "a": a, "b": b, "identity_log": []}

    def workload(current):
        return torch.add(current["x"], current["b"], alpha=2.0)

    adapter = SimpleNamespace(models=lambda current: {}, reset=lambda current: None, run=workload)
    site = {"id": "mut_add", "kind": "functional", "target": "aten.add.Tensor", "phase": "run",
            "site_parent": None, "signatures": [_sig((x, b), {"alpha": 2.0})]}
    file = _candidate_file(env, "mutation_candidate.py",
                           "def build(c):\n"
                           "    ref = c['references']['mut_add']\n"
                           "    state = c['state']\n"
                           "    def replacement(left, right, alpha=2.0):\n"
                           "        state['identity_log'].append(left is state['x'])\n"
                           "        return ref(left, right, alpha=alpha) + 5.0\n"
                           "    return {'mut_add': replacement}\n")
    binding = BindingSession(adapter, state, [site], rank=env.rank, world_size=env.world,
                             bundle_id="mutations")
    binding.install(file, {"seed": seed})
    rounds = env.warmups + env.repeats
    round_evidence = []
    for index in range(rounds):
        xv = [v + 3.0 * (index + 1) for v in xv]
        bv = [v + 1.0 for v in bv]
        x.add_(3.0 * float(index + 1))
        b.add_(1.0)
        expected = [xv[i] + 2.0 * bv[i] + 5.0 for i in range(4)]
        got = binding.invoke()
        _record_tensor_assertion(record, f"round {index}: replacement executes on current mutated inputs",
                                 got, expected)
        round_evidence.append({"round": index, "stage": "warmup" if index < env.warmups else "measured",
                               "expected": expected, "observed": got.tolist()})
    _record_assertion(record, "replacement received the caller's live tensor objects by reference",
                      [True] * rounds, state["identity_log"])
    _record_assertion(record, "caller tensor identity preserved (no copies)", True, state["x"] is x)
    _record_assertion(record, "mutation rounds coverage counts", {"mut_add": rounds}, dict(binding.counts))
    record["evidence"]["rounds"] = round_evidence
    _close_and_assert(record, binding, "mutation session")
    record["coverage"] = {"replaced_sites": {"mut_add": rounds}, "backends": ["legacy"],
                          "spec_kinds": ["functional"], "operators": ["aten.add.Tensor"],
                          "mutation_rounds": rounds, "live_object_identity_checks": rounds}
    return record


def _check_rank_specific_specs(env):
    record = _new_record("rank_selection_and_rank_spec_overrides")
    seed, device = env.seed, env.device
    short = _signed(seed, 4, 13)
    long_vals = _signed(seed, 6, 14)
    short_t, long_t = _tensor(short, device), _tensor(long_vals, device)
    c_short, c_long = _tensor([2.0] * 4, device), _tensor([2.0] * 6, device)

    def workload(current):
        return torch.add(current["x"], current["c"])

    holder = {"x": short_t, "c": c_short}
    adapter = SimpleNamespace(models=lambda current: {}, reset=lambda current: None, run=workload)
    spec = {"id": "rank_add", "kind": "functional", "target": "aten.add.Tensor", "phase": "run",
            "site_parent": None, "signatures": [_sig((long_t, c_long))], "ranks": [0, 1],
            "rank_specs": {"0": {"signatures": [_sig((short_t, c_short))]},
                           "1": {"signatures": [_sig((long_t, c_long))]}}}
    file = _candidate_file(env, "rank_candidate.py",
                           "def build(c):\n"
                           "    ref = c['references']['rank_add']\n"
                           "    def replacement(left, right):\n"
                           "        return ref(left, right) + 5.0\n"
                           "    return {'rank_add': replacement}\n")
    binding = BindingSession(adapter, holder, [spec], rank=env.rank, world_size=env.world,
                             bundle_id="rank-specs")
    _record_assertion(record, "all_specs keeps the whole declared bundle",
                      ["rank_add"], sorted(binding.all_specs))
    binding.install(file, {"seed": seed})
    own_shape_replaced = env.rank == 0
    got = binding.invoke()
    _record_tensor_assertion(record, "own rank's overridden signature selects replacement", got,
                             [v + 2.0 + 5.0 for v in short] if own_shape_replaced
                             else [v + 2.0 for v in short])
    holder["x"], holder["c"] = long_t, c_long
    got = binding.invoke()
    _record_tensor_assertion(record, "other rank's signature does not match here", got,
                             [v + 2.0 for v in long_vals] if own_shape_replaced
                             else [v + 2.0 + 5.0 for v in long_vals])
    _record_assertion(record, "rank-specific coverage counts", {"rank_add": 1}, dict(binding.counts))
    _record_assertion(record, "rank identity recorded", env.rank, binding.rank)
    _close_and_assert(record, binding, "rank spec session")
    record["coverage"] = {"replaced_sites": {"rank_add": 1}, "backends": ["legacy"],
                          "spec_kinds": ["functional"], "operators": ["aten.add.Tensor"],
                          "ranks_exercised": [env.rank], "rank_spec_overrides": True}
    record["evidence"]["rank"] = env.rank
    return record


def _check_composed_bundles_and_routes(env):
    record = _new_record("composed_bindings_phases_routes_and_multi_bundle_precedence")
    seed, device = env.seed, env.device
    xv = _signed(seed, 4, 15)
    cv = _positive(seed, 4, 16)
    x, c = _tensor(xv, device), _tensor(cv, device)
    factor = 3.0

    class ScaleModule(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.factor = _tensor([factor], device)

        def forward(self, value):
            return torch.mul(value, self.factor)

    model = ScaleModule()
    state = {"x": x, "c": c}

    def workload(current):
        scaled = model(current["x"])
        summed = torch.add(scaled, current["c"])
        diff = torch.sub(scaled, current["c"])
        return summed, diff

    adapter = SimpleNamespace(models=lambda current: {"model": model}, reset=lambda current: None,
                              run=workload)
    original_run = adapter.run
    scaled_sample = model(x)
    module_spec = {"id": "scale_site", "kind": "module", "target": "model", "phase": "run",
                   "signatures": [_sig((x,))]}
    add_spec = {"id": "composed_add", "kind": "functional", "target": "aten.add.Tensor", "phase": "run",
                "site_parent": None, "signatures": [_sig((scaled_sample, c))]}
    sub_spec = {"id": "composed_sub", "kind": "functional", "target": "aten.sub.Tensor", "phase": "run",
                "site_parent": None, "signatures": [_sig((scaled_sample, c))]}

    file_parent = _candidate_file(env, "composed_parent.py",
                                  "def build(c):\n"
                                  "    ref = c['references']['scale_site']\n"
                                  "    return {'scale_site': lambda t: ref(t) + 2.0}\n")
    file_add = _candidate_file(env, "composed_add.py",
                               "def build(c):\n"
                               "    ref = c['references']['composed_add']\n"
                               "    record = c['record_route']\n"
                               "    def replacement(left, right):\n"
                               "        result = ref(left, right) + 5.0\n"
                               "        record('composed_add', 'add_after_reference')\n"
                               "        return result\n"
                               "    return {'composed_add': replacement}\n")
    file_sub = _candidate_file(env, "composed_sub.py",
                               "def build(c):\n"
                               "    ref = c['references']['composed_sub']\n"
                               "    return {'composed_sub': lambda left, right: ref(left, right) + 4.0}\n")
    parent = BindingSession(adapter, state, [module_spec], rank=env.rank, world_size=env.world,
                            bundle_id="composed-parent")
    parent.install(file_parent, {"seed": seed})
    child_add = BindingSession(adapter, state, [add_spec], rank=env.rank, world_size=env.world,
                               bundle_id="composed-add")
    child_add.install(file_add, {"seed": seed})
    child_sub = BindingSession(adapter, state, [sub_spec], rank=env.rank, world_size=env.world,
                               bundle_id="composed-sub")
    child_sub.install(file_sub, {"seed": seed})

    def composed_expected(delta_scale=2.0):
        scaled = [v * factor + delta_scale for v in xv]
        return {"summed": [scaled[i] + cv[i] + 5.0 for i in range(4)],
                "diff": [scaled[i] - cv[i] + 4.0 for i in range(4)]}

    from contextlib import ExitStack
    with ExitStack() as stack:
        for binding in (parent, child_add, child_sub):
            stack.enter_context(binding.activate())
        summed, diff = adapter.run(state)
    _record_tensor_assertion(record, "composed module+functional replacements produce combined sum",
                             summed, composed_expected()["summed"])
    _record_tensor_assertion(record, "composed module+functional replacements produce combined difference",
                             diff, composed_expected()["diff"])
    _record_assertion(record, "composed per-session coverage counts",
                      {"parent": {"scale_site": 1}, "add": {"composed_add": 1}, "sub": {"composed_sub": 1}},
                      {"parent": dict(parent.counts), "add": dict(child_add.counts),
                       "sub": dict(child_sub.counts)})
    _record_assertion(record, "composed per-session reference counts",
                      {"parent": {"scale_site": 1}, "add": {"composed_add": 1}, "sub": {"composed_sub": 1}},
                      {"parent": dict(parent.reference_calls), "add": dict(child_add.reference_calls),
                       "sub": dict(child_sub.reference_calls)})

    for binding in (child_add, child_sub):
        binding.use_legacy("multiple functional bundles require existing global dispatch precedence")
        _record_assertion(record, "use_legacy keeps global precedence policy", "legacy",
                          binding.execution_plan["effective"])
        _record_assertion(record, "use_legacy disables scoped activation", False, binding.scope_enabled)
    with ExitStack() as stack:
        for binding in (parent, child_add, child_sub):
            stack.enter_context(binding.activate())
        summed, diff = adapter.run(state)
    _record_tensor_assertion(record, "composed replacements identical after use_legacy policy", summed,
                             composed_expected()["summed"])
    _record_tensor_assertion(record, "composed difference identical after use_legacy policy", diff,
                             composed_expected()["diff"])

    telemetry = child_add.path_telemetry()
    _record_assertion(record, "declared route telemetry recorded per replacement call",
                      [{"call": "composed_add", "route": "add_after_reference", "count": 2}],
                      telemetry["candidate_declared_routes"])
    _record_assertion(record, "reference invocation telemetry",
                      {"composed_add": 2}, telemetry["reference_invocations"])
    child_add.tracking = False
    child_add.record_route("composed_add", "must_not_record")
    _record_assertion(record, "route telemetry suppressed when tracking disabled",
                      [{"call": "composed_add", "route": "add_after_reference", "count": 2}],
                      child_add.path_telemetry()["candidate_declared_routes"])
    child_add.tracking = True
    try:
        child_add.record_route("undeclared", "nope")
        raise AssertionError("record_route accepted an undeclared call")
    except ValueError as exc:
        _record_assertion(record, "undeclared route telemetry rejected",
                          "route telemetry requires a declared call and a nonempty path label", str(exc))
    record["evidence"]["telemetry"] = telemetry
    record["evidence"]["plan_receipts"] = {"parent": _plan_evidence(parent), "add": _plan_evidence(child_add),
                                           "sub": _plan_evidence(child_sub)}
    child_sub.close()
    child_add.close()
    parent.close()
    _record_assertion(record, "adapter.run restored to the original callable", True, adapter.run is original_run)
    summed, diff = adapter.run(state)
    _record_tensor_assertion(record, "workload back to original behavior after closes", summed,
                             [xv[i] * factor + cv[i] for i in range(4)])
    _record_tensor_assertion(record, "original difference restored after closes", diff,
                             [xv[i] * factor - cv[i] for i in range(4)])
    record["coverage"] = {"replaced_sites": {"scale_site": 2, "composed_add": 2, "composed_sub": 2},
                          "backends": ["legacy"], "spec_kinds": ["module", "functional"],
                          "operators": ["aten.mul.Tensor", "aten.add.Tensor", "aten.sub.Tensor"],
                          "routes": {"composed_add": {"add_after_reference": 2}},
                          "multi_functional_bundle_policy": "use_legacy"}
    return record


class _FailingLeaf(torch.nn.Module):
    def __init__(self, holder):
        super().__init__()
        self.holder = holder

    def forward(self, x):
        out = torch.relu(x)
        if self.holder["fail_candidate"] or self.holder["fail_workload"]:
            raise RuntimeError("nbv workload failed")
        return out


class _FailingRoot(torch.nn.Module):
    def __init__(self, leaf):
        super().__init__()
        self.leaf = leaf

    def forward(self, x):
        return self.leaf(x) + torch.relu(x)


def _check_exception_unwinding(env):
    record = _new_record("synchronous_exception_propagation_and_context_unwinding")
    seed, device = env.seed, env.device
    xv = _signed(seed, 4, 17)
    cv = _positive(seed, 4, 18)
    x, c = _tensor(xv, device), _tensor(cv, device)

    def fresh():
        holder = {"x": x, "c": c, "fail_candidate": False, "fail_workload": False}
        model = _FailingRoot(_FailingLeaf(holder))
        adapter = SimpleNamespace(models=lambda current, m=model: {"model": m},
                                  reset=lambda current: None,
                                  run=lambda current, m=model: m(current["x"]))
        return holder, model, adapter

    leaf_scope = _scope("model", "leaf", "run")
    site = {"id": "leaf_relu", "kind": "functional", "target": "aten.relu.default", "phase": "run",
            "site_parent": leaf_scope, "signatures": [_sig((x,))]}
    file = _candidate_file(env, "exception_candidate.py",
                           "def build(c):\n"
                           "    ref = c['references']['leaf_relu']\n"
                           "    state = c['state']\n"
                           "    def replacement(t):\n"
                           "        if state['fail_candidate']:\n"
                           "            raise RuntimeError('nbv deliberate synchronous candidate failure')\n"
                           "        return ref(t) + 7.0\n"
                           "    return {'leaf_relu': replacement}\n")
    ok_expected = [(_py_relu(v) + 7.0) + _py_relu(v) for v in xv]

    for backend in ("legacy", "scoped"):
        holder, model, adapter = fresh()
        binding = BindingSession(adapter, holder, [site], rank=env.rank, world_size=env.world,
                                 bundle_id="exception-" + backend, backend=backend)
        binding.install(file, {"seed": seed})
        got = binding.invoke()
        _record_tensor_assertion(record, f"{backend}: healthy invocation before failure", got, ok_expected)
        holder["fail_candidate"] = True
        try:
            binding.invoke()
            raise AssertionError("candidate exception did not propagate")
        except RuntimeError as exc:
            _record_assertion(record, f"{backend}: candidate exception preserved as RuntimeError",
                              "nbv deliberate synchronous candidate failure", str(exc))
        _record_assertion(record, f"{backend}: active module stack unwound", (), binding.active_modules.get())
        _record_assertion(record, f"{backend}: scope depth unwound", 0, binding._scope_depth.get())
        _record_assertion(record, f"{backend}: scope frames unwound", (), binding._scope_frames.get())
        holder["fail_candidate"] = False
        got = binding.invoke()
        _record_tensor_assertion(record, f"{backend}: session still correct after unwound failure", got,
                                 ok_expected)
        holder["fail_workload"] = True
        try:
            binding.invoke()
            raise AssertionError("workload exception did not propagate")
        except RuntimeError as exc:
            _record_assertion(record, f"{backend}: workload exception preserved unchanged",
                              "nbv workload failed", str(exc))
        _record_assertion(record, f"{backend}: contexts unwound after workload failure", (),
                          binding.active_modules.get())
        holder["fail_workload"] = False
        got = binding.invoke()
        _record_tensor_assertion(record, f"{backend}: session correct after workload failure", got,
                                 ok_expected)
        _record_assertion(record, f"{backend}: coverage counts include raising calls", {"leaf_relu": 5},
                          dict(binding.counts))
        _record_assertion(record, f"{backend}: references reached on every non-raising replacement call",
                          {"leaf_relu": 4}, dict(binding.reference_calls))
        _close_and_assert(record, binding, f"exception session {backend}")

    holder, model, adapter = fresh()
    sub_spec = {"id": "helper_sub", "kind": "functional", "target": "aten.sub.Tensor", "phase": "run",
                "site_parent": None, "signatures": [_sig((x, c))]}
    file_helper = _candidate_file(env, "exception_helper.py",
                                  "def build(c):\n"
                                  "    ref = c['references']['helper_sub']\n"
                                  "    return {'helper_sub': lambda left, right: ref(left, right) + 4.0}\n")

    def composed_workload(current):
        return model(current["x"]) + torch.sub(current["x"], current["c"])

    adapter_composed = SimpleNamespace(models=lambda current: {"model": model},
                                       reset=lambda current: None, run=composed_workload)
    main = BindingSession(adapter_composed, holder, [site], rank=env.rank, world_size=env.world,
                          bundle_id="composed-exception-main", backend="scoped")
    main.install(file, {"seed": seed})
    helper = BindingSession(adapter_composed, holder, [sub_spec], rank=env.rank, world_size=env.world,
                            bundle_id="composed-exception-helper")
    helper.install(file_helper, {"seed": seed})
    composed_ok = [ok_expected[i] + (xv[i] - cv[i] + 4.0) for i in range(4)]
    from contextlib import ExitStack
    with ExitStack() as stack:
        for binding in (main, helper):
            stack.enter_context(binding.activate())
        got = adapter_composed.run(holder)
    _record_tensor_assertion(record, "composed activation healthy invocation", got, composed_ok)
    holder["fail_candidate"] = True
    try:
        with ExitStack() as stack:
            for binding in (main, helper):
                stack.enter_context(binding.activate())
            adapter_composed.run(holder)
        raise AssertionError("composed exception did not propagate")
    except RuntimeError as exc:
        _record_assertion(record, "composed activation preserves the candidate failure",
                          "nbv deliberate synchronous candidate failure", str(exc))
    _record_assertion(record, "main session contexts unwound in composed activation", (),
                      main.active_modules.get())
    _record_assertion(record, "helper session contexts unwound in composed activation", (),
                      helper.active_modules.get())
    holder["fail_candidate"] = False
    with ExitStack() as stack:
        for binding in (main, helper):
            stack.enter_context(binding.activate())
        got = adapter_composed.run(holder)
    _record_tensor_assertion(record, "composed sessions still correct after unwound failure", got,
                             composed_ok)
    _record_assertion(record, "helper coverage unaffected by main failure", {"helper_sub": 2},
                      dict(helper.counts))
    record["evidence"]["failure_modes"] = ["candidate_raise", "workload_raise", "composed_candidate_raise"]
    helper.close()
    main.close()
    record["coverage"] = {"replaced_sites": {"leaf_relu": 10, "helper_sub": 2},
                          "backends": ["legacy", "scoped"], "spec_kinds": ["functional"],
                          "operators": ["aten.relu.default", "aten.sub.Tensor"],
                          "exception_paths": ["candidate_raise", "workload_raise", "composed_raise"],
                          "context_unwind_checks": 10}
    return record


def _check_diagnostic_labels(env):
    record = _new_record("diagnostic_candidate_labels_are_cpu_side_evidence")
    seed, device, operator = env.seed, env.device, env.op
    xv = _signed(seed, 4, 19)
    x = _tensor(xv, device)
    leaf_scope = _scope("model", "leaf", "run")

    class ShiftLeaf(torch.nn.Module):
        def forward(self, value):
            return operator(value, 3.0)

    class Root(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.leaf = ShiftLeaf()

        def forward(self, value):
            return self.leaf(value)

    model = Root()
    state = {"x": x}
    adapter = SimpleNamespace(models=lambda current: {"model": model}, reset=lambda current: None,
                              run=lambda current: model(current["x"]))
    site = {"id": "diag_shift", "kind": "functional", "target": str(operator), "phase": "run",
            "site_parent": leaf_scope, "signatures": [_sig((x, 3.0))]}
    file = _candidate_file(env, "diagnostic_candidate.py",
                           "def build(c):\n"
                           "    ref = c['references']['diag_shift']\n"
                           "    return {'diag_shift': lambda value, amount: ref(value, amount) + 4.0}\n")
    binding = BindingSession(adapter, state, [site], rank=env.rank, world_size=env.world,
                             bundle_id="diag-bundle", backend="scoped")
    binding.install(file, {"seed": seed})
    binding.diagnostic = True
    current = list(xv)
    observed_outputs = []
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        for _ in range(2):
            got = binding.invoke()
            observed_outputs.append(_tolist(got))
            x.add_(10.0)
            current = [v + 10.0 for v in current]
    labels = []
    for event in profile.events():
        if event.name.startswith("opop_candidate::"):
            labels.append(json.loads(bytes.fromhex(event.name.split("::", 1)[1])))
    _record_assertion(record, "profiler labels decode to exact bundle/call/phase payloads",
                      [{"bundle": "diag-bundle", "call": "diag_shift", "phase": "run"}] * 2, labels)
    expected_outputs = [[v + 3.0 + 4.0 for v in (_signed(seed, 4, 19) if index == 0 else
                                                [w + 10.0 for w in _signed(seed, 4, 19)])]
                        for index in range(2)]
    _record_assertion(record, "labelled invocations produce exact current outputs on the device",
                      expected_outputs, observed_outputs)
    _record_assertion(record, "diagnostic invocation coverage", {"diag_shift": 2}, dict(binding.counts))
    _record_assertion(record, "diagnostic reference coverage", {"diag_shift": 2},
                      dict(binding.reference_calls))
    record["evidence"]["labels"] = labels
    record["evidence"]["interpretation"] = (
        "Profiler labels are CPU-side Python annotations emitted by the binding wrapper around each "
        "replacement call; they do not by themselves prove GPU kernel completion. GPU execution is "
        "established by the exact current-output comparisons above, not by the labels or counters.")
    binding.diagnostic = False
    _close_and_assert(record, binding, "diagnostic session")
    record["coverage"] = {"replaced_sites": {"diag_shift": 2}, "backends": ["scoped"],
                          "spec_kinds": ["functional"], "operators": [str(operator)],
                          "profiler_label_payloads": 2, "labels_prove_gpu_completion": False}
    return record


def _check_lifecycle_cleanup(env):
    record = _new_record("lifecycle_cleanup_owner_restoration_and_release")
    seed, device = env.seed, env.device
    xv = _positive(seed, 4, 20)

    class _State(dict):
        pass

    class PlusOne(torch.nn.Module):
        def forward(self, value):
            return value + 1.0

    model = PlusOne()
    state_holder = [_State({"x": _tensor(xv, device)})]
    state_ref = weakref.ref(state_holder[0])

    def run_plain(current):
        return model(current["x"])

    adapter = SimpleNamespace(models=lambda current: {"model": model}, reset=lambda current: None,
                              run=run_plain)
    original_run = adapter.run
    project_spec = {"id": "invoke", "kind": "project", "target": "project.invoke", "phase": "run"}
    file_project = _candidate_file(env, "release_project.py",
                                   "def build(c):\n"
                                   "    parent = c['references']['invoke']\n"
                                   "    return {'invoke': lambda actual: parent(actual) + 10.0}\n")
    binding = BindingSession(adapter, state_holder[0], [project_spec], rank=env.rank,
                             world_size=env.world, bundle_id="release-project")
    binding.install(file_project, {"seed": seed})
    got = binding.invoke()
    _record_tensor_assertion(record, "project replacement runs before release check", got,
                             [v + 11.0 for v in xv])
    _record_assertion(record, "project owner attribute replaced during installation", True,
                      adapter.run is not original_run)
    _close_and_assert(record, binding, "project release session")
    _record_assertion(record, "adapter.run restored to the original function object", True,
                      adapter.run is original_run)
    state_holder.clear()
    _record_assertion(record, "owned state released by close() via reference counting (no gc.collect)",
                      None, state_ref())

    relu_state_holder = [_State({"x": _tensor(xv, device)})]
    relu_state_ref = weakref.ref(relu_state_holder[0])

    def run_relu(current):
        return torch.relu(current["x"])

    adapter_relu = SimpleNamespace(models=lambda current: {}, reset=lambda current: None, run=run_relu)
    relu_spec = {"id": "release_relu", "kind": "functional", "target": "aten.relu.default", "phase": "run",
                 "site_parent": None, "signatures": [_sig((_tensor(xv, device),))]}
    file_relu = _candidate_file(env, "release_functional.py",
                                "def build(c):\n"
                                "    ref = c['references']['release_relu']\n"
                                "    return {'release_relu': lambda t: ref(t) + 3.0}\n")
    binding_relu = BindingSession(adapter_relu, relu_state_holder[0], [relu_spec], rank=env.rank,
                                  world_size=env.world, bundle_id="release-functional")
    binding_relu.install(file_relu, {"seed": seed})
    got = binding_relu.invoke()
    _record_tensor_assertion(record, "functional replacement runs before release check", got,
                             [_py_relu(v) + 3.0 for v in xv])
    _close_and_assert(record, binding_relu, "functional release session")
    relu_state_holder.clear()
    _record_assertion(record, "functional session owned state released after close", None,
                      relu_state_ref())

    owned_models = {"model": model}
    adapter_owner = SimpleNamespace(models=lambda current: owned_models, reset=lambda current: None,
                                    run=run_plain)
    binding_owner = BindingSession(adapter_owner, {"x": 1}, [], rank=env.rank, world_size=env.world,
                                   bundle_id="owned-mapping")
    binding_owner.close()
    _record_assertion(record, "adapter-owned models mapping preserved after close",
                      [{"key": "model", "same_object": True}],
                      [{"key": key, "same_object": owned_models[key] is model} for key in owned_models])

    module_model = PlusOne()
    module_state = {"x": _tensor(xv, device)}
    adapter_module = SimpleNamespace(models=lambda current: {"model": module_model},
                                     reset=lambda current: None,
                                     run=lambda current: module_model(current["x"]))
    module_spec = {"id": "forward", "kind": "module", "target": "model", "phase": "run",
                   "signatures": [_sig((_tensor(xv, device),))]}
    file_module = _candidate_file(env, "forward_owner.py",
                                  "def build(c):\n"
                                  "    parent = c['references']['forward']\n"
                                  "    return {'forward': lambda value: parent(value) + 2.0}\n")
    _record_assertion(record, "module forward starts as class attribute", False,
                      "forward" in module_model.__dict__)
    binding_module = BindingSession(adapter_module, module_state, [module_spec], rank=env.rank,
                                    world_size=env.world, bundle_id="forward-owner")
    binding_module.install(file_module, {"seed": seed})
    _record_assertion(record, "module forward introduced as instance attribute", True,
                      "forward" in module_model.__dict__)
    got = binding_module.invoke()
    _record_tensor_assertion(record, "module replacement executes while bound", got, [v + 3.0 for v in xv])
    binding_module.close()
    _record_assertion(record, "introduced instance attribute removed by close", False,
                      "forward" in module_model.__dict__)
    _record_tensor_assertion(record, "borrowed module owner usable after close",
                             module_model(_tensor(xv, device)), [v + 1.0 for v in xv])
    _record_tensor_assertion(record, "borrowed adapter owner usable after close", adapter.run(module_state),
                             [v + 1.0 for v in xv])
    record["coverage"] = {"replaced_sites": {"invoke": 1, "release_relu": 1, "forward": 1},
                          "backends": ["legacy"], "spec_kinds": ["project", "functional", "module"],
                          "release_checks": ["project_state", "functional_state"],
                          "ownership_checks": ["instance_attribute_introduced_and_removed",
                                               "adapter_run_identity_restored",
                                               "adapter_owned_models_mapping_preserved"],
                          "borrowed_owner_usable": True}
    return record


CORE_TESTS = (
    _check_functional_identity_and_kwargs,
    _check_nearest_module_custom_operator,
    _check_project_scope_and_unscoped_global,
    _check_current_input_mutations,
    _check_rank_specific_specs,
    _check_composed_bundles_and_routes,
    _check_exception_unwinding,
    _check_diagnostic_labels,
    _check_lifecycle_cleanup,
)


def _check_eager_nccl_communication(env):
    record = _new_record("eager_two_rank_nccl_allreduce_unbound_and_bound_workload")
    rank, device, seed = env.rank, env.device, env.seed
    rounds = env.warmups + env.repeats
    _record_assertion(record, "worker-initialized default process group rank matches context", rank,
                      dist.get_rank())

    def local_values(round_index):
        return [float(seed + 101 * (i + 1) + 7 * round_index + 1001 * rank) for i in range(4)]

    def expected_sum(round_index):
        left = [float(seed + 101 * (i + 1) + 7 * round_index) for i in range(4)]
        right = [float(seed + 101 * (i + 1) + 7 * round_index + 1001) for i in range(4)]
        return [left[i] + right[i] for i in range(4)]

    unbound_rounds = []
    for round_index in range(rounds):
        payload = _tensor(local_values(round_index), device)
        dist.all_reduce(payload, op=dist.ReduceOp.SUM)
        torch.cuda.synchronize()
        _record_tensor_assertion(record, f"unbound eager all_reduce round {round_index} depends on both ranks",
                                 payload, expected_sum(round_index))
        env.collective_log.append({"call": "eager_unbound_allreduce", "round": round_index})
        unbound_rounds.append({"round": round_index, "stage": "warmup" if round_index < env.warmups else "measured",
                               "local_input": local_values(round_index),
                               "reference": expected_sum(round_index), "actual": _tolist(payload)})

    x = _tensor(local_values(0), device)
    c = _tensor([17.0] * 4, device)
    state = {"x": x, "c": c}

    def workload(current):
        summed = torch.add(current["x"], current["c"])
        dist.all_reduce(summed, op=dist.ReduceOp.SUM)
        return summed.clone()

    adapter = SimpleNamespace(models=lambda current: {}, reset=lambda current: None, run=workload)
    site = {"id": "comm_add", "kind": "functional", "target": "aten.add.Tensor", "phase": "run",
            "site_parent": None, "signatures": [_sig((x, c))]}
    file = _candidate_file(env, "communication_candidate.py",
                           "def build(c):\n"
                           "    ref = c['references']['comm_add']\n"
                           "    record = c['record_route']\n"
                           "    def replacement(left, right):\n"
                           "        result = ref(left, right) + 5.0\n"
                           "        record('comm_add', 'replaced_add_then_eager_allreduce')\n"
                           "        return result\n"
                           "    return {'comm_add': replacement}\n")
    binding = BindingSession(adapter, state, [site], rank=rank, world_size=env.world,
                             bundle_id="eager-communication")
    binding.install(file, {"seed": seed})
    bound_rounds = []
    for round_index in range(rounds):
        x.copy_(_tensor(local_values(round_index), device))
        got = binding.invoke()
        expected = [value + 44.0 for value in expected_sum(round_index)]
        _record_tensor_assertion(
            record, f"bound workload round {round_index}: output depends on both ranks' current inputs",
            got, expected)
        env.collective_log.append({"call": "eager_bound_allreduce", "round": round_index})
        bound_rounds.append({"round": round_index,
                             "stage": "warmup" if round_index < env.warmups else "measured",
                             "local_input": local_values(round_index), "reference": expected,
                             "actual": _tolist(got), "route": "replaced_add_then_eager_allreduce"})
    telemetry = binding.path_telemetry()
    _record_assertion(record, "bound workload replacement coverage", {"comm_add": rounds},
                      dict(binding.counts))
    _record_assertion(record, "bound workload reference coverage", {"comm_add": rounds},
                      telemetry["reference_invocations"])
    _record_assertion(record, "bound workload declared route coverage",
                      [{"call": "comm_add", "route": "replaced_add_then_eager_allreduce", "count": rounds}],
                      telemetry["candidate_declared_routes"])
    record["evidence"]["unbound_rounds"] = unbound_rounds
    record["evidence"]["bound_rounds"] = bound_rounds
    record["evidence"]["telemetry"] = telemetry
    record["evidence"]["communication_mode"] = "eager"
    record["evidence"]["attribution_note"] = (
        "These are correctness checks of real communication under the declared fixture and quality on "
        "both endpoints; no performance or missing-communication attribution is derived from them.")
    _close_and_assert(record, binding, "eager communication session")
    payload = _tensor(local_values(rounds - 1), device)
    dist.all_reduce(payload, op=dist.ReduceOp.SUM)
    torch.cuda.synchronize()
    _record_tensor_assertion(record, "eager communication still exact after session cleanup", payload,
                             expected_sum(rounds - 1))
    env.collective_log.append({"call": "eager_unbound_allreduce_after_cleanup", "round": rounds})
    record["coverage"] = {"replaced_sites": {"comm_add": rounds}, "backends": ["legacy"],
                          "spec_kinds": ["functional"], "operators": ["aten.add.Tensor"],
                          "communication": {"eager_unbound_allreduce_calls": rounds + 1,
                                            "eager_bound_allreduce_calls": rounds,
                                            "collective": "all_reduce(SUM)",
                                            "group": "worker default NCCL group"},
                          "routes": {"comm_add": {"replaced_add_then_eager_allreduce": rounds}}}
    return record


def _check_graph_local_replay(env):
    record = _new_record("cuda_graph_local_capture_replay_and_dispatch_counter_separation")
    device, seed = env.device, env.seed
    rounds = env.warmups + env.repeats
    b = [3.0, 5.0, 7.0, 9.0]

    def round_values(round_index):
        return [float(seed + 7 * (i + 1) + 13 * round_index) for i in range(4)]

    def expected_for(values):
        return [(values[i] + b[i] + 7.0) * 2.0 for i in range(4)]

    static_a = _tensor(round_values(0), device)
    const_b = _tensor(b, device)
    two = _tensor([2.0] * 4, device)
    state = {"a": static_a, "b": const_b, "two": two}

    def workload(current):
        return torch.mul(torch.add(current["a"], current["b"]), current["two"])

    adapter = SimpleNamespace(models=lambda current: {}, reset=lambda current: None, run=workload)
    site = {"id": "graph_add", "kind": "functional", "target": "aten.add.Tensor", "phase": "run",
            "site_parent": None, "signatures": [_sig((static_a, const_b))]}
    file = _candidate_file(env, "graph_candidate.py",
                           "def build(c):\n"
                           "    ref = c['references']['graph_add']\n"
                           "    return {'graph_add': lambda left, right: ref(left, right) + 7.0}\n")
    binding = BindingSession(adapter, state, [site], rank=env.rank, world_size=env.world,
                             bundle_id="graph-local")
    binding.install(file, {"seed": seed})

    warm_stream = torch.cuda.Stream()
    warm_stream.wait_stream(torch.cuda.current_stream())
    current_values = round_values(0)
    with torch.cuda.stream(warm_stream):
        with binding.activate():
            for warmup in range(env.warmups):
                got = workload(state)
                torch.cuda.synchronize()
                _record_tensor_assertion(record, f"side-stream warmup {warmup} exact", got,
                                         expected_for(current_values))
    torch.cuda.current_stream().wait_stream(warm_stream)
    torch.cuda.synchronize()
    counts_after_warmup = dict(binding.counts)
    _record_assertion(record, "warmup replacement coverage counts", {"graph_add": env.warmups},
                      counts_after_warmup)

    graph = torch.cuda.CUDAGraph()
    with binding.activate():
        with torch.cuda.graph(graph):
            static_out = workload(state)
    torch.cuda.synchronize()
    counts_after_capture = dict(binding.counts)
    _record_assertion(record, "capture runs the Python interceptor exactly once more",
                      {"graph_add": env.warmups + 1}, counts_after_capture)

    replay_evidence = []
    previous_observed = None
    for round_index in range(rounds):
        values = round_values(rounds + round_index)
        static_a.copy_(_tensor(values, device))
        graph.replay()
        torch.cuda.synchronize()
        got = static_out.clone()
        _record_tensor_assertion(record, f"replay {round_index} executes captured kernels on current inputs",
                                 got, expected_for(values))
        observed = _tolist(got)
        if previous_observed is not None:
            _record_assertion(record, f"replay {round_index} output differs from previous replay with new inputs",
                              True, observed != previous_observed)
        previous_observed = observed
        env.graph_log.append({"graph": "local_replaced_kernels", "replay": round_index})
        replay_evidence.append({"round": round_index,
                                "stage": "warmup" if round_index < env.warmups else "measured",
                                "static_input": values, "reference": expected_for(values),
                                "actual": observed})
    counts_after_replays = dict(binding.counts)
    _record_assertion(record, "replays do not re-run the Python dispatch interceptor",
                      counts_after_capture, counts_after_replays)
    record["evidence"]["dispatch_counters"] = {"after_warmup": counts_after_warmup,
                                               "after_capture": counts_after_capture,
                                               "after_replays": counts_after_replays}
    record["evidence"]["replays"] = replay_evidence
    record["evidence"]["counter_interpretation"] = (
        "Binding dispatch counters advance during eager warmup iterations and once during graph capture; "
        "they do not advance on replay, so the Python interceptor is not claimed to run on each replay. "
        "Fresh exact outputs per replay, recomputed from persistent inputs mutated before each replay, "
        "establish that the captured native kernels (including the replaced add) executed again.")
    record["evidence"]["reference_computation"] = (
        "Reference outputs are computed with plain Python integer arithmetic outside the binding and "
        "outside the graph, never from the graph's internal buffers.")
    _close_and_assert(record, binding, "graph local session")
    static_a.copy_(_tensor(round_values(0), device))
    _record_tensor_assertion(record, "original eager behavior restored after close",
                             workload(state), [(round_values(0)[i] + b[i]) * 2.0 for i in range(4)])
    record["coverage"] = {"replaced_sites": {"graph_add": env.warmups + 1}, "backends": ["legacy"],
                          "spec_kinds": ["functional"], "operators": ["aten.add.Tensor", "aten.mul.Tensor"],
                          "cuda_graph_captures": 1, "cuda_graph_replays": rounds,
                          "capture_time_dispatch_counts": counts_after_capture,
                          "replay_dispatch_counts": counts_after_replays}
    return record


def _check_graph_collective_replay(env):
    record = _new_record("cuda_graph_captured_allreduce_replay_with_current_inputs")
    rank, device, seed = env.rank, env.device, env.seed
    rounds = env.warmups + env.repeats

    def local_values(round_index):
        return [float(seed + 53 * (i + 1) + 11 * round_index + 1009 * rank) for i in range(4)]

    def expected_sum(round_index):
        left = [float(seed + 53 * (i + 1) + 11 * round_index) for i in range(4)]
        right = [float(seed + 53 * (i + 1) + 11 * round_index + 1009) for i in range(4)]
        return [left[i] + right[i] for i in range(4)]

    buffer = _tensor(local_values(0), device)
    warm_stream = torch.cuda.Stream()
    warm_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warm_stream):
        for warmup in range(env.warmups):
            buffer.copy_(_tensor(local_values(warmup), device))
            dist.all_reduce(buffer, op=dist.ReduceOp.SUM)
            torch.cuda.synchronize()
            _record_tensor_assertion(record, f"captured-communication warmup {warmup} exact", buffer,
                                     expected_sum(warmup))
            env.collective_log.append({"call": "eager_warmup_allreduce", "round": warmup})
    torch.cuda.current_stream().wait_stream(warm_stream)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        dist.all_reduce(buffer, op=dist.ReduceOp.SUM)
    torch.cuda.synchronize()

    replay_evidence = []
    previous_observed = None
    for round_index in range(rounds):
        values = local_values(rounds + round_index)
        buffer.copy_(_tensor(values, device))
        graph.replay()
        torch.cuda.synchronize()
        got = buffer.clone()
        _record_tensor_assertion(record, f"captured all_reduce replay {round_index} uses both ranks' current inputs",
                                 got, expected_sum(rounds + round_index))
        observed = _tolist(got)
        if previous_observed is not None:
            _record_assertion(record, f"captured replay {round_index} output differs from previous replay",
                              True, observed != previous_observed)
        previous_observed = observed
        env.graph_log.append({"graph": "captured_allreduce", "replay": round_index})
        replay_evidence.append({"round": round_index,
                                "stage": "warmup" if round_index < env.warmups else "measured",
                                "local_input": values, "reference": expected_sum(rounds + round_index),
                                "actual": observed})
    record["evidence"]["replays"] = replay_evidence
    record["evidence"]["communication_mode"] = "captured"
    record["evidence"]["eager_vs_captured"] = {
        "eager_unbound": "see eager_two_rank_nccl_allreduce_unbound_and_bound_workload unbound rounds",
        "eager_inside_bound_workload": "see eager_two_rank_nccl_allreduce_unbound_and_bound_workload bound rounds",
        "captured_in_cuda_graph": "this check",
        "note": ("Each check verifies its own execution mode only; success of the eager checks does not "
                 "prove captured communication and vice versa.")}
    record["coverage"] = {"replaced_sites": {}, "backends": ["legacy"], "spec_kinds": [],
                          "communication": {"captured_allreduce_replays": rounds,
                                            "collective": "all_reduce(SUM)",
                                            "group": "worker default NCCL group"},
                          "cuda_graph_captures": 1, "cuda_graph_replays": rounds}
    return record


def _check_process_group_alive_after_cleanup(env):
    record = _new_record("default_process_group_usable_after_all_binding_cleanup")
    rank, device, seed = env.rank, env.device, env.seed
    _record_assertion(record, "default process group still initialized after cleanup", True,
                      dist.is_initialized())
    payload = _tensor([float(seed + 1000 * rank)], device)
    dist.all_reduce(payload, op=dist.ReduceOp.SUM)
    torch.cuda.synchronize()
    _record_tensor_assertion(record, "collective exact after all sessions closed", payload,
                             [float(2 * seed + 1000)])
    env.collective_log.append({"call": "post_cleanup_allreduce", "round": 0})
    record["evidence"]["teardown_order"] = (
        "Every BindingSession was closed inside this validation run, before returning to the worker; the "
        "worker owns the default process group teardown. No gc.collect or application shutdown API is used.")
    record["coverage"] = {"replaced_sites": {}, "communication": {"post_cleanup_allreduce_calls": 1},
                          "cleanup_before_default_group_teardown": True}
    return record


GPU_TESTS = (
    _check_eager_nccl_communication,
    _check_graph_local_replay,
    _check_graph_collective_replay,
    _check_process_group_alive_after_cleanup,
)


def run(context):
    started = time.perf_counter()
    rank = int(context["rank"])
    world = int(context["world_size"])
    device_string = str(context["device"])
    device = torch.device(device_string)
    parameters = dict(context.get("parameters") or {})
    seed = int(parameters["seed"])
    warmups = int(parameters["warmups"])
    repeats = int(parameters["repeats"])
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("native validation requires the worker-assigned CUDA device")
    if not (dist.is_available() and dist.is_initialized()):
        raise RuntimeError("the worker must own an initialized default process group")
    if dist.get_backend() != "nccl":
        raise RuntimeError(f"expected the worker NCCL backend, found {dist.get_backend()!r}")
    if world < 2:
        raise RuntimeError("this native validation requires the two-rank NCCL job")
    operator = _shift_operator()
    output_dir = Path(context["output"])
    candidate_dir = output_dir / f"rank-{rank}-candidates"
    candidate_dir.mkdir(parents=True, exist_ok=True)
    env = SimpleNamespace(rank=rank, world=world, device=device_string, seed=seed, warmups=warmups,
                          repeats=repeats, cand_dir=candidate_dir, op=operator, collective_log=[],
                          graph_log=[], boundaries=[], boundary_count=0)
    evidence = {"rank": rank, "world_size": world, "device": device_string,
                "distributed_backend": dist.get_backend(), "seed": seed, "warmups": warmups,
                "repeats": repeats, "torch_version_context_only": torch.__version__,
                "custom_operator": str(operator),
                "binding_import": "kernel_optimizer.project.binding from the checkout selected by the worker",
                "parameters_used_verbatim": True}
    torch.cuda.reset_peak_memory_stats(device)
    _synchronize_boundary(env, "validation_start")
    tests = []
    for test in (*CORE_TESTS, *GPU_TESTS):
        test_started = time.perf_counter()
        record = test(env)
        record["elapsed_ms_context_only"] = round((time.perf_counter() - test_started) * 1e3, 3)
        tests.append(record)
        _synchronize_boundary(env, "after_" + record["name"])
    torch.cuda.synchronize()
    peak_bytes = torch.cuda.max_memory_allocated(device)
    if peak_bytes >= MEMORY_BUDGET_BYTES:
        raise AssertionError(f"peak allocated GPU memory {peak_bytes} bytes exceeds the {MEMORY_BUDGET_BYTES} byte budget")
    replaced_sites = {}
    for test in tests:
        for site, count in test["coverage"].get("replaced_sites", {}).items():
            replaced_sites[site] = replaced_sites.get(site, 0) + count
    coverage = {
        "tests": {test["name"]: test["coverage"] for test in tests},
        "assertion_count": sum(len(test["assertions"]) for test in tests),
        "replaced_sites_total": replaced_sites,
        "spec_kinds_exercised": ["functional", "module", "project"],
        "backends_exercised": ["legacy", "scoped"],
        "phases_exercised": ["run", "decode", "warm", "other"],
        "operators_exercised": ["aten.relu.default", "aten.relu_.default", "aten.add.Tensor",
                                "aten.sub.Tensor", "aten.mul.Tensor", str(operator),
                                "c10d.allreduce_.default"],
        "communication": {
            "collective": "all_reduce(SUM) on the worker default NCCL group",
            "eager_unbound_allreduce_calls_per_rank":
                sum(1 for entry in env.collective_log if entry["call"].startswith("eager_unbound")),
            "eager_bound_allreduce_calls_per_rank":
                sum(1 for entry in env.collective_log if entry["call"] == "eager_bound_allreduce"),
            "eager_warmup_allreduce_calls_per_rank":
                sum(1 for entry in env.collective_log if entry["call"] == "eager_warmup_allreduce"),
            "captured_allreduce_replays_per_rank":
                sum(1 for entry in env.graph_log if entry["graph"] == "captured_allreduce"),
            "post_cleanup_allreduce_calls_per_rank":
                sum(1 for entry in env.collective_log if entry["call"] == "post_cleanup_allreduce")},
        "cuda_graphs": {"captures_per_rank": len(set(entry["graph"] for entry in env.graph_log)),
                        "local_replay_replays_per_rank":
                            sum(1 for entry in env.graph_log if entry["graph"] == "local_replaced_kernels"),
                        "captured_allreduce_replays_per_rank":
                            sum(1 for entry in env.graph_log if entry["graph"] == "captured_allreduce")},
        "synchronization_boundaries_per_rank": env.boundary_count,
        "peak_allocated_gpu_bytes_per_rank": peak_bytes,
        "rank_specific_candidate_files": sorted(p.name for p in candidate_dir.iterdir()),
    }
    evidence["tests"] = tests
    evidence["coverage"] = coverage
    evidence["boundaries"] = env.boundaries
    evidence["graph_log"] = env.graph_log
    evidence["collective_log"] = env.collective_log
    evidence["peak_allocated_gpu_bytes"] = peak_bytes
    evidence["total_elapsed_ms_context_only"] = round((time.perf_counter() - started) * 1e3, 3)
    (output_dir / f"rank-{rank}-native-evidence.json").write_text(
        json.dumps(evidence, indent=2, allow_nan=False), encoding="utf-8")
    return {"status": "passed", "tests": tests, "coverage": coverage, "limitations": LIMITATIONS}
