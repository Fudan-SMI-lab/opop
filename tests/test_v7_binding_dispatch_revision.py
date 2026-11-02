"""Focused regression tests for the BindingSession dispatch revision.

The revision only removes avoidable dispatch bookkeeping (per-call digests,
per-call operator stringification, per-call guard re-indexing). These tests pin
the surrounding execution semantics on CPU so that any behavioral drift is
caught: legacy versus scoped activation and fallback, operator/phase/
nearest-module/signature/rank identity, kwargs and mutable inputs, nested and
concurrent contexts, composed bindings, diagnostics, exception propagation and
teardown. They pass against the original implementation by construction.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import hashlib
from types import SimpleNamespace

import pytest
import torch

from kernel_optimizer.project.binding import BindingSession
from kernel_optimizer.project.discovery import phase, tensor_description

# Same stable identifier the framework assigns to functional sites observed
# outside every module (discovery: "project.invoke" during phase "run").
PROJECT_SCOPE = hashlib.sha256(b"project.invoke|run").hexdigest()[:24]


def scope_id(target, phase_name="run"):
    return hashlib.sha256((target + "|" + phase_name).encode()).hexdigest()[:24]


def sig(args, kwargs=None):
    return {"args": tensor_description(args), "kwargs": tensor_description(kwargs or {})}


def make_adapter(model, run=None):
    return SimpleNamespace(models=lambda state: {"model": model}, reset=lambda state: None,
                           run=run or (lambda state: model(state["x"])))


def candidate(tmp_path, name, body):
    path = tmp_path / name
    path.write_text(body)
    return path


def test_only_the_declared_operator_and_signature_match(tmp_path):
    class Model(torch.nn.Module):
        def forward(self, x):
            return torch.relu(x), torch.relu_(x.clone()), torch.tanh(x)

    model, x = Model(), torch.tensor([-1.0, 2.0])
    adapter = make_adapter(model)
    site = {"id": "relu_site", "kind": "functional", "target": "aten.relu.default",
            "phase": "run", "site_parent": None, "signatures": [sig((x,))]}
    file = candidate(tmp_path, "cand.py",
                     "def build(c):\n k = next(iter(c['targets']))\n ref = c['references'][k]\n"
                     " return {k: lambda t: ref(t) + 7}\n")
    binding = BindingSession(adapter, {"x": x}, [site])
    binding.install(file, {})
    replaced, in_place, tanh_out = binding.invoke()
    assert replaced.tolist() == [7.0, 9.0]                 # declared operator + signature
    assert in_place.tolist() == [0.0, 2.0]                 # aten.relu_.default: other overload
    assert torch.equal(tanh_out, torch.tanh(x))            # other operator
    assert dict(binding.counts) == {"relu_site": 1}
    binding.tracking = False
    assert torch.equal(binding.invoke()[0], replaced)      # replacement still active
    assert dict(binding.counts) == {"relu_site": 1}        # untracked calls are not counted
    binding.close()
    assert torch.equal(adapter.run({"x": x})[0], torch.relu(x))


@pytest.mark.parametrize("backend", ["legacy", "scoped"])
def test_descendant_module_does_not_match_ancestor_site(tmp_path, backend):
    class Inner(torch.nn.Module):
        def forward(self, x):
            return torch.relu(x)

    class Outer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.inner = Inner()

        def forward(self, x):
            return self.inner(x) + torch.relu(x)

    model, x = Outer(), torch.tensor([-2.0, 3.0])
    adapter = make_adapter(model)
    ancestor = {"id": "outer_relu", "kind": "functional", "target": "aten.relu.default",
                "phase": "run", "site_parent": scope_id("model"), "signatures": [sig((x,))]}
    leaf = {"id": "inner_relu", "kind": "functional", "target": "aten.relu.default",
            "phase": "run", "site_parent": scope_id("model.inner"), "signatures": [sig((x,))]}
    file = candidate(tmp_path, "cand.py",
                     "DELTAS = {'outer_relu': 5.0, 'inner_relu': 9.0}\n"
                     "def build(c):\n"
                     " return {k: (lambda t, ref=c['references'][k], d=d: ref(t) + d)\n"
                     "         for k, d in DELTAS.items() if k in c['targets']}\n")

    only_ancestor = BindingSession(adapter, {"x": x}, [ancestor], backend=backend)
    only_ancestor.install(file, {})
    assert only_ancestor.execution_plan["effective"] == ("scoped" if backend == "scoped" else "legacy")
    result = only_ancestor.invoke()
    # The relu inside Inner must stay untouched: the nearest module is Inner,
    # so the ancestor's site may not fire even though the mode covers it.
    assert torch.equal(result, torch.relu(x) + (torch.relu(x) + 5.0))
    assert dict(only_ancestor.counts) == {"outer_relu": 1}
    only_ancestor.close()

    both = BindingSession(adapter, {"x": x}, [ancestor, leaf], backend=backend)
    both.install(file, {})
    result = both.invoke()
    assert torch.equal(result, (torch.relu(x) + 9.0) + (torch.relu(x) + 5.0))
    assert dict(both.counts) == {"outer_relu": 1, "inner_relu": 1}
    both.close()
    assert torch.equal(adapter.run({"x": x}), torch.relu(x) + torch.relu(x))


def test_project_scope_site_matches_only_top_level_calls_of_its_phase(tmp_path):
    class Leaf(torch.nn.Module):
        def forward(self, x):
            return torch.relu(x)

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.leaf = Leaf()

    model, x = Model(), torch.tensor([-1.0, 2.0])

    def workload(state):                                   # relu outside every module
        return model.leaf(state["x"]) + torch.relu(state["x"])

    adapter = SimpleNamespace(models=lambda state: {"model": model}, reset=lambda state: None,
                              run=workload)
    site = {"id": "top_relu", "kind": "functional", "target": "aten.relu.default",
            "phase": "decode", "site_parent": PROJECT_SCOPE, "signatures": [sig((x,))]}
    file = candidate(tmp_path, "cand.py",
                     "def build(c):\n k = next(iter(c['targets']))\n ref = c['references'][k]\n"
                     " return {k: lambda t: ref(t) + 4}\n")
    binding = BindingSession(adapter, {"x": x}, [site])
    binding.install(file, {})
    assert torch.equal(binding.invoke(), torch.relu(x) + torch.relu(x))   # phase "run": no match
    assert dict(binding.counts) == {}
    with phase("decode"):
        result = binding.invoke()
    # Only the call outside every module sees the project scope; the leaf's own
    # relu keeps its nearest-module parent and stays untouched.
    assert torch.equal(result, torch.relu(x) + (torch.relu(x) + 4.0))
    assert dict(binding.counts) == {"top_relu": 1}
    binding.close()


def test_signature_kwargs_identity_and_kwarg_forwarding(tmp_path):
    a, b = torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0])

    def workload(state):
        return (torch.add(a, b, alpha=2.0), torch.add(a, b, alpha=3.0), torch.add(a, b))

    adapter = SimpleNamespace(models=lambda state: {}, reset=lambda state: None, run=workload)
    site = {"id": "add_site", "kind": "functional", "target": "aten.add.Tensor",
            "phase": "run", "site_parent": None,
            "signatures": [sig((a, b), {"alpha": 2.0})]}
    file = candidate(tmp_path, "cand.py",
                     "def build(c):\n k = next(iter(c['targets']))\n ref = c['references'][k]\n"
                     " return {k: lambda *args, **kwargs: ref(*args, **kwargs) + 1.0}\n")
    binding = BindingSession(adapter, None, [site])
    binding.install(file, {})
    matched, other_alpha, no_kwargs = binding.invoke()
    assert torch.equal(matched, torch.add(a, b, alpha=2.0) + 1.0)   # kwargs forwarded to reference
    assert torch.equal(other_alpha, torch.add(a, b, alpha=3.0))     # different signature
    assert torch.equal(no_kwargs, torch.add(a, b))                  # missing kwargs: different signature
    assert dict(binding.counts) == {"add_site": 1}
    binding.close()


def test_mutable_inputs_are_passed_by_reference_and_owned_objects_are_borrowed(tmp_path):
    class Model(torch.nn.Module):
        def forward(self, x):
            return x + 1

    model = Model()
    x = torch.tensor([1.0])
    state = {"x": x, "seen": []}
    adapter = SimpleNamespace(models=lambda state: {"model": model}, reset=lambda state: None,
                              run=lambda state: model(state["x"]))
    module_site = {"id": "model_site", "kind": "module", "target": "model", "phase": "run",
                   "signatures": [sig((x,))]}
    module_binding = BindingSession(adapter, state, [module_site], bundle_id="module_bundle")
    module_binding.install(candidate(tmp_path, "module_cand.py",
        "def build(c):\n parent = c['references']['model_site']\n state = c['state']\n"
        " def replacement(value):\n"
        "     assert value is state['x']\n"
        "     state['seen'].append('module')\n"
        "     return parent(value) + 10.0\n"
        " return {'model_site': replacement}\n"), {})
    project_site = {"id": "invoke", "kind": "project", "target": "project.invoke", "phase": "run"}
    project_binding = BindingSession(adapter, state, [project_site], bundle_id="project_bundle")
    project_binding.install(candidate(tmp_path, "project_cand.py",
        "def build(c):\n parent = c['references']['invoke']\n state = c['state']\n"
        " def replacement(actual):\n"
        "     assert actual is state\n"
        "     result = parent(actual)\n"
        "     state['seen'].append('project')\n"
        "     return result\n"
        " return {'invoke': replacement}\n"), {})
    with ExitStack() as stack:
        for binding in (module_binding, project_binding):
            stack.enter_context(binding.activate())
        result = adapter.run(state)
    assert torch.equal(result, x + 11.0)
    assert set(state["seen"]) == {"module", "project"}      # caller-owned mutation is visible
    assert state["x"] is x                                   # no copy of mutable inputs
    assert dict(module_binding.counts) == {"model_site": 1}
    assert dict(project_binding.counts) == {"invoke": 1}
    project_binding.close()
    module_binding.close()
    assert torch.equal(adapter.run(state), x + 1.0)


@pytest.mark.parametrize("tracking", [True, False])
def test_module_site_phase_and_signature_guards(tmp_path, tracking):
    model = torch.nn.Linear(3, 2)
    x, x_other = torch.randn(2, 3), torch.randn(4, 3)
    adapter = make_adapter(model)
    plain = torch.nn.functional.linear                           # captured before any patching
    base, base_other = plain(x, model.weight, model.bias), plain(x_other, model.weight, model.bias)
    specs = [{"id": "run_site", "kind": "module", "target": "model", "phase": "run",
              "signatures": [sig((x,))]},
             {"id": "warm_site", "kind": "module", "target": "model", "phase": "warm",
              "signatures": [sig((x,))]}]
    file = candidate(tmp_path, "cand.py",
                     "def build(c):\n"
                     " return {k: (lambda t, ref=c['references'][k], d=3.0 if s['phase'] == 'run' else 6.0: ref(t) + d)\n"
                     "         for k, s in c['targets'].items()}\n")
    state = {"x": x}
    binding = BindingSession(adapter, state, specs)
    binding.install(file, {})
    assert torch.equal(binding.invoke(), base + 3.0)
    with phase("warm"):
        assert torch.equal(binding.invoke(), base + 6.0)
    with phase("other"):
        assert torch.equal(binding.invoke(), base)           # phase guard: no fallback either
    assert dict(binding.fallbacks) == {}
    binding.tracking = tracking
    state["x"] = x_other                                     # live signature no longer declared
    assert torch.equal(binding.invoke(), base_other)
    assert dict(binding.fallbacks) == ({"run_site": 1} if tracking else {})
    assert dict(binding.counts) == {"run_site": 1, "warm_site": 1}   # replacement calls only
    state["x"] = x
    binding.close()
    assert torch.equal(model(x), base)


def test_unscoped_site_is_global_but_operator_isolated(tmp_path):
    class Leaf(torch.nn.Module):
        def forward(self, x):
            return torch.relu(x)

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.leaf = Leaf()

        def forward(self, x):
            return self.leaf(x) + torch.relu(x) + (x + x)

    model, x = Model(), torch.tensor([-1.0, 2.0])
    adapter = make_adapter(model)
    site = {"id": "any_relu", "kind": "functional", "target": "aten.relu.default",
            "phase": "run", "site_parent": None, "signatures": [sig((x,))]}
    file = candidate(tmp_path, "cand.py",
                     "def build(c):\n k = next(iter(c['targets']))\n ref = c['references'][k]\n"
                     " return {k: lambda t: ref(t) + 7}\n")
    binding = BindingSession(adapter, {"x": x}, [site], backend="scoped")
    binding.install(file, {})
    assert not binding.scope_enabled                            # unscoped site: legacy fallback
    assert binding.execution_plan["effective"] == "legacy"
    assert binding.execution_plan["reason"] == "functional sites include an unscoped or unresolved boundary"
    result = binding.invoke()
    both = torch.relu(x) + 7.0
    assert torch.equal(result, both + both + (x + x))           # inside modules and at top level
    assert dict(binding.counts) == {"any_relu": 2}
    binding.close()
    assert torch.equal(adapter.run({"x": x}), torch.relu(x) + torch.relu(x) + (x + x))


@pytest.mark.parametrize("backend", ["legacy", "scoped"])
def test_replacement_exception_propagates_and_unwinds_context(tmp_path, backend):
    class Leaf(torch.nn.Module):
        def forward(self, x):
            out = torch.relu(x)
            if state["fail"]:
                raise RuntimeError("workload failed")
            return out

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.leaf = Leaf()

        def forward(self, x):
            return self.leaf(x) + torch.relu(x)

    model = Model()
    x = torch.tensor([-1.0, 2.0])
    state = {"x": x, "fail": False}
    adapter = make_adapter(model)
    site = {"id": "leaf_relu", "kind": "functional", "target": "aten.relu.default",
            "phase": "run", "site_parent": scope_id("model.leaf"), "signatures": [sig((x,))]}
    file = candidate(tmp_path, "cand.py",
                     "def build(c):\n k = next(iter(c['targets']))\n ref = c['references'][k]\n"
                     " state = c['state']\n"
                     " def replacement(t):\n"
                     "     if state['fail']:\n"
                     "         raise RuntimeError('candidate failed')\n"
                     "     return ref(t) + 7\n"
                     " return {k: replacement}\n")
    binding = BindingSession(adapter, state, [site], backend=backend)
    binding.install(file, {})
    assert torch.equal(binding.invoke(), (torch.relu(x) + 7.0) + torch.relu(x))
    state["fail"] = True
    with pytest.raises(RuntimeError, match="candidate failed"):
        binding.invoke()
    assert binding.active_modules.get() == ()
    assert binding._scope_depth.get() == 0
    assert binding._scope_frames.get() == ()
    state["fail"] = False
    assert torch.equal(binding.invoke(), (torch.relu(x) + 7.0) + torch.relu(x))
    # The raising invocation still counts: coverage is observed at call entry.
    assert dict(binding.counts) == {"leaf_relu": 3}
    binding.close()


@pytest.mark.parametrize("backend", ["legacy", "scoped"])
def test_concurrent_invocations_remain_isolated(tmp_path, backend):
    class Leaf(torch.nn.Module):
        def forward(self, x):
            return torch.relu(x)

    model = torch.nn.Sequential(Leaf())
    x = torch.tensor([-1.0, 2.0])
    state = {"x": x}
    adapter = make_adapter(model)
    site = {"id": "leaf_relu", "kind": "functional", "target": "aten.relu.default",
            "phase": "run", "site_parent": scope_id("model.0"), "signatures": [sig((x,))]}
    file = candidate(tmp_path, "cand.py",
                     "def build(c):\n k = next(iter(c['targets']))\n ref = c['references'][k]\n"
                     " return {k: lambda t: ref(t) + 7}\n")
    binding = BindingSession(adapter, state, [site], backend=backend)
    binding.install(file, {})
    expected = torch.relu(x) + 7.0

    def invoke(_):
        result = binding.invoke()
        assert binding.active_modules.get() == ()
        assert binding._scope_depth.get() == 0
        return result

    with ThreadPoolExecutor(max_workers=2) as pool:
        outputs = list(pool.map(invoke, range(8)))
    assert all(torch.equal(out, expected) for out in outputs)
    assert dict(binding.counts) == {"leaf_relu": 8}
    binding.close()


def test_composed_bindings_count_references_and_routes_per_session(tmp_path):
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = torch.nn.Linear(3, 3)

        def forward(self, x):
            return torch.relu(self.fc(x))

    model = Model()
    x = torch.randn(2, 3)
    state = {"x": x}
    adapter = make_adapter(model)
    fc_out = torch.nn.functional.linear(x, model.fc.weight, model.fc.bias)   # captured pre-install
    module_spec = {"id": "fc_site", "kind": "module", "target": "model.fc", "phase": "run",
                   "signatures": [sig((x,))]}
    functional_spec = {"id": "relu_site", "kind": "functional", "target": "aten.relu.default",
                       "phase": "run", "site_parent": None, "signatures": [sig((fc_out,))]}
    parent = BindingSession(adapter, state, [module_spec], bundle_id="parent")
    parent.install(candidate(tmp_path, "parent.py",
        "def build(c):\n k = next(iter(c['targets']))\n ref = c['references'][k]\n"
        " return {k: lambda t: ref(t) + 2}\n"), {})
    child = BindingSession(adapter, state, [functional_spec], bundle_id="child")
    child.install(candidate(tmp_path, "child.py",
        "def build(c):\n k = next(iter(c['targets']))\n ref = c['references'][k]\n"
        " return {k: lambda t: ref(t) + 5}\n"), {})
    with ExitStack() as stack:
        for binding in (parent, child):
            stack.enter_context(binding.activate())
        result = adapter.run(state)
    assert torch.equal(result, torch.relu(fc_out + 2.0) + 5.0)
    assert dict(parent.counts) == {"fc_site": 1} and dict(child.counts) == {"relu_site": 1}
    assert dict(parent.reference_calls) == {"fc_site": 1}
    assert dict(child.reference_calls) == {"relu_site": 1}
    child.record_route("relu_site", "add_after_reference")
    child.tracking = False
    child.record_route("relu_site", "must_not_record")
    telemetry = child.path_telemetry()
    assert telemetry["candidate_declared_routes"] == [
        {"call": "relu_site", "route": "add_after_reference", "count": 1}]
    assert telemetry["reference_invocations"] == {"relu_site": 1}
    child.tracking = True
    with pytest.raises(ValueError, match="route telemetry"):
        child.record_route("undeclared", "nope")
    child.close()
    parent.close()
    assert torch.equal(adapter.run(state), torch.relu(fc_out))


def test_multiple_functional_modes_retain_global_precedence_after_use_legacy(tmp_path):
    class Model(torch.nn.Module):
        def forward(self, x):
            return torch.relu(x) + torch.tanh(x)

    model, x = Model(), torch.tensor([-1.0, 0.5])
    state = {"x": x}
    adapter = make_adapter(model)
    relu_site = {"id": "relu_site", "kind": "functional", "target": "aten.relu.default",
                 "phase": "run", "site_parent": None, "signatures": [sig((x,))]}
    tanh_site = {"id": "tanh_site", "kind": "functional", "target": "aten.tanh.default",
                 "phase": "run", "site_parent": None, "signatures": [sig((x,))]}
    first = BindingSession(adapter, state, [relu_site], bundle_id="first")
    first.install(candidate(tmp_path, "first.py",
        "def build(c):\n k = next(iter(c['targets']))\n ref = c['references'][k]\n"
        " return {k: lambda t: ref(t) + 3}\n"), {})
    second = BindingSession(adapter, state, [tanh_site], bundle_id="second")
    second.install(candidate(tmp_path, "second.py",
        "def build(c):\n k = next(iter(c['targets']))\n ref = c['references'][k]\n"
        " return {k: lambda t: ref(t) + 4}\n"), {})
    assert first._mode is not None and second._mode is not None
    for binding in (first, second):                      # evaluator policy for coexisting modes
        binding.use_legacy("multiple functional bundles require existing global dispatch precedence")
        assert binding.execution_plan["effective"] == "legacy"
        assert not binding.scope_enabled
    with ExitStack() as stack:
        for binding in (first, second):
            stack.enter_context(binding.activate())
        result = adapter.run(state)
    assert torch.equal(result, (torch.relu(x) + 3.0) + (torch.tanh(x) + 4.0))
    assert dict(first.counts) == {"relu_site": 1} and dict(second.counts) == {"tanh_site": 1}
    second.close()
    first.close()
    assert torch.equal(adapter.run(state), torch.relu(x) + torch.tanh(x))


def test_rank_selection_and_rank_spec_overrides(tmp_path):
    class Model(torch.nn.Module):
        def forward(self, x):
            return torch.relu(x)

    model = Model()
    x, x_other = torch.tensor([-1.0, 2.0]), torch.tensor([1.0, -2.0, 3.0, -4.0])
    adapter = make_adapter(model)
    spec = {"id": "ranked_relu", "kind": "functional", "target": "aten.relu.default",
            "phase": "run", "site_parent": None, "signatures": [sig((x,))],
            "ranks": [0, 1],
            "rank_specs": {"0": {"signatures": [sig((x_other,))]},
                            "1": {"signatures": [sig((x,))]}}}
    file = candidate(tmp_path, "cand.py",
                     "def build(c):\n k = next(iter(c['targets']))\n ref = c['references'][k]\n"
                     " return {k: lambda t: ref(t) + 5}\n")
    rank_zero = BindingSession(adapter, {"x": x}, [spec], rank=0, world_size=2, bundle_id="r0")
    rank_zero.install(file, {})
    assert torch.equal(rank_zero.invoke(), torch.relu(x))            # base signature overridden
    rank_zero.state["x"] = x_other
    assert torch.equal(rank_zero.invoke(), torch.relu(x_other) + 5.0)
    assert dict(rank_zero.counts) == {"ranked_relu": 1}
    assert set(rank_zero.all_specs) == {"ranked_relu"}
    rank_zero.close()

    rank_one = BindingSession(adapter, {"x": x}, [spec], rank=1, world_size=2, bundle_id="r1")
    rank_one.install(file, {})
    assert torch.equal(rank_one.invoke(), torch.relu(x) + 5.0)       # rank 1 keeps its signature
    rank_one.state["x"] = x_other
    assert torch.equal(rank_one.invoke(), torch.relu(x_other))
    rank_one.close()
