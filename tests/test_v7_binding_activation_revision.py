"""Same-session activation semantics of BindingSession, pinned on CPU.

Entering the same session's activation scope again -- including invoke() inside
its already-active scope -- must apply each matched replacement exactly once
per operation and leave the coverage, reference and route counters unaerated;
the inner exit preserves the outer active scope. Distinct sessions keep their
existing order and composition, and activations in other threads or copied
contexts stay isolated. These are the same executable tests for the original
and the revised implementation: pure CPU tensors, exact small expected values,
no mocks of BindingSession and no implementation-internal flags.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import contextvars
import hashlib
from types import SimpleNamespace
import threading

import pytest
import torch

from kernel_optimizer.project.binding import BindingSession
from kernel_optimizer.project.discovery import tensor_description


# Same digest scheme discovery assigns to functional sites inside a module.
def scope_id(target, phase_name="run"):
    return hashlib.sha256((target + "|" + phase_name).encode()).hexdigest()[:24]


def sig(args, kwargs=None):
    return {"args": tensor_description(args), "kwargs": tensor_description(kwargs or {})}


def candidate(tmp_path, name, body):
    path = tmp_path / name
    path.write_text(body)
    return path


def add_site(ident, signature):
    return {"id": ident, "kind": "functional", "target": "aten.add.Tensor",
            "phase": "run", "site_parent": None, "signatures": [signature]}


def test_invoke_inside_own_active_scope_applies_each_replacement_once(tmp_path):
    x, one, two = torch.tensor([1.0, 2.0]), torch.tensor([10.0]), torch.tensor([20.0])
    state = {"x": x, "one": one, "two": two}

    def workload(state):
        first = torch.add(state["x"], state["one"])
        return torch.add(first, state["two"])

    adapter = SimpleNamespace(models=lambda s: {}, reset=lambda s: None, run=workload)
    file = candidate(tmp_path, "cand.py",
                     "def build(c):\n"
                     " k = next(iter(c['targets']))\n"
                     " ref = c['references'][k]\n"
                     " record = c['record_route']\n"
                     " def replacement(*args, **kwargs):\n"
                     "     record(k, 'reference_plus_offset')\n"
                     "     return ref(*args, **kwargs) + 100.0\n"
                     " return {k: replacement}\n")
    binding = BindingSession(adapter, state, [add_site("add_site", sig((x, one)))],
                             bundle_id="same-session")
    binding.install(file, {})
    once = torch.add(torch.add(x, one) + 100.0, two) + 100.0        # [231.0, 232.0]
    assert torch.equal(binding.invoke(), once)
    assert dict(binding.counts) == {"add_site": 2}
    assert dict(binding.reference_calls) == {"add_site": 2}
    assert binding.path_telemetry()["candidate_declared_routes"] == [
        {"call": "add_site", "route": "reference_plus_offset", "count": 2}]
    # invoke() inside the session's already-active scope: exactly once again.
    with binding.activate():
        assert torch.equal(binding.invoke(), once)
    assert dict(binding.counts) == {"add_site": 4}
    assert dict(binding.reference_calls) == {"add_site": 4}
    assert binding.path_telemetry()["candidate_declared_routes"] == [
        {"call": "add_site", "route": "reference_plus_offset", "count": 4}]
    binding.close()
    assert torch.equal(adapter.run(state), torch.add(torch.add(x, one), two))


def test_nested_activation_scopes_and_inner_exit_preserve_outer(tmp_path):
    x, one = torch.tensor([1.0, 2.0]), torch.tensor([10.0])
    adapter = SimpleNamespace(models=lambda s: {}, reset=lambda s: None,
                              run=lambda s: torch.add(s["x"], s["one"]))
    file = candidate(tmp_path, "cand.py",
                     "def build(c):\n k = next(iter(c['targets']))\n ref = c['references'][k]\n"
                     " return {k: lambda *a, **kw: ref(*a, **kw) + 5.0}\n")
    binding = BindingSession(adapter, {"x": x, "one": one}, [add_site("add_once", sig((x, one)))])
    binding.install(file, {})
    once = torch.tensor([16.0, 17.0])                                 # raw [11, 12] + one offset
    with binding.activate():
        first = torch.add(x, one)
        with binding.activate():
            second = torch.add(x, one)
            with binding.activate():
                third = torch.add(x, one)
        after_inner = torch.add(x, one)
    assert torch.equal(first, once)
    assert torch.equal(second, once)                                  # re-entry: still one offset
    assert torch.equal(third, once)
    assert torch.equal(after_inner, once)                             # inner exit kept the outer scope
    assert dict(binding.counts) == {"add_once": 4}
    assert torch.equal(binding.invoke(), once)                        # ordinary invoke unchanged
    assert dict(binding.counts) == {"add_once": 5}
    binding.close()
    assert torch.equal(torch.add(x, one), torch.tensor([11.0, 12.0]))


def test_exception_from_reactivated_scope_unwinds_and_session_is_reusable(tmp_path):
    x, one = torch.tensor([1.0, 2.0]), torch.tensor([10.0])
    state = {"x": x, "one": one, "fail": False}

    def workload(state):
        first = torch.add(state["x"], state["one"])
        second = torch.add(state["x"], state["one"])
        if state["fail"]:
            raise RuntimeError("workload failed")
        return first + second

    adapter = SimpleNamespace(models=lambda s: {}, reset=lambda s: None, run=workload)
    file = candidate(tmp_path, "cand.py",
                     "def build(c):\n k = next(iter(c['targets']))\n ref = c['references'][k]\n"
                     " return {k: lambda *a, **kw: ref(*a, **kw) + 8.0}\n")
    binding = BindingSession(adapter, state, [add_site("add_site", sig((x, one)))])
    binding.install(file, {})
    once = torch.tensor([19.0, 20.0])                                 # raw [11, 12] + 8
    assert torch.equal(binding.invoke(), once + once)                 # [38.0, 40.0]
    assert dict(binding.counts) == {"add_site": 2}
    state["fail"] = True
    with binding.activate():
        with pytest.raises(RuntimeError, match="workload failed"):
            binding.invoke()                                          # re-entrant activation exits via the raise
        # Each executed operation of the raising invocation counted once.
        assert dict(binding.counts) == {"add_site": 4}
        still_active = torch.add(x, one)                              # outer scope survived the inner exit
    assert torch.equal(still_active, once)
    assert dict(binding.counts) == {"add_site": 5}
    state["fail"] = False
    assert torch.equal(binding.invoke(), once + once)                 # session fully reusable
    assert dict(binding.counts) == {"add_site": 7}
    binding.close()


def test_distinct_sessions_compose_once_including_a_reactivated_one(tmp_path):
    x, one = torch.tensor([1.0, 2.0]), torch.tensor([10.0])
    state = {"x": x, "one": one}
    adapter = SimpleNamespace(models=lambda s: {}, reset=lambda s: None,
                              run=lambda s: torch.add(s["x"], s["one"]))
    outer = BindingSession(adapter, state, [add_site("outer_add", sig((x, one)))], bundle_id="outer")
    outer.install(candidate(tmp_path, "outer.py",
                   "def build(c):\n ref = c['references']['outer_add']\n"
                   " return {'outer_add': lambda *a, **kw: ref(*a, **kw) + 1.0}\n"), {})
    inner = BindingSession(adapter, state, [add_site("inner_add", sig((x, one)))], bundle_id="inner")
    inner.install(candidate(tmp_path, "inner.py",
                   "def build(c):\n ref = c['references']['inner_add']\n"
                   " return {'inner_add': lambda *a, **kw: ref(*a, **kw) + 2.0}\n"), {})
    with ExitStack() as stack:
        stack.enter_context(outer.activate())
        stack.enter_context(inner.activate())
        composed = torch.tensor([14.0, 15.0])                         # raw [11, 12] + 1 + 2
        assert torch.equal(adapter.run(state), composed)              # distinct sessions: both once
        with outer.activate():                                        # re-activate one of them
            assert torch.equal(adapter.run(state), composed)          # composition unchanged
    assert dict(outer.counts) == {"outer_add": 2}
    assert dict(inner.counts) == {"inner_add": 2}
    assert dict(outer.reference_calls) == {"outer_add": 2}
    assert dict(inner.reference_calls) == {"inner_add": 2}
    inner.close()
    outer.close()
    assert torch.equal(adapter.run(state), torch.tensor([11.0, 12.0]))


def test_thread_and_copied_context_activations_stay_isolated(tmp_path):
    x, one = torch.tensor([1.0, 2.0]), torch.tensor([10.0])
    state = {"x": x, "one": one}
    adapter = SimpleNamespace(models=lambda s: {}, reset=lambda s: None,
                              run=lambda s: torch.add(s["x"], s["one"]))
    file = candidate(tmp_path, "cand.py",
                     "def build(c):\n k = next(iter(c['targets']))\n ref = c['references'][k]\n"
                     " return {k: lambda *a, **kw: ref(*a, **kw) + 7.0}\n")
    binding = BindingSession(adapter, state, [add_site("add_site", sig((x, one)))])
    binding.install(file, {})
    once = torch.tensor([18.0, 19.0])                                 # raw [11, 12] + 7

    def invoke(_):
        return binding.invoke()

    with ThreadPoolExecutor(max_workers=2) as pool:                   # concurrent threads
        outputs = list(pool.map(invoke, range(8)))
    assert all(torch.equal(out, once) for out in outputs)
    assert dict(binding.counts) == {"add_site": 8}
    assert dict(binding.reference_calls) == {"add_site": 8}

    spawned = {}

    def from_new_thread():
        spawned["result"] = binding.invoke()

    with binding.activate():                                          # a thread begun inside the active scope
        outside = contextvars.copy_context()
        thread = threading.Thread(target=from_new_thread)
        thread.start()
        thread.join()
        direct = torch.add(x, one)                                    # this thread keeps one application
    assert torch.equal(spawned["result"], once)
    assert torch.equal(direct, once)
    assert dict(binding.counts) == {"add_site": 10}
    with binding.activate():                                          # a context copied before the scope
        outside.run(lambda: torch.add(x, one))                        # independent context: once
    assert dict(binding.counts) == {"add_site": 11}
    with binding.activate():                                          # a context copied inside the scope
        inside = contextvars.copy_context()
        inside.run(binding.invoke)                                    # nested same-session: once
    assert dict(binding.counts) == {"add_site": 12}
    assert dict(binding.reference_calls) == {"add_site": 12}
    binding.close()
    assert torch.equal(adapter.run(state), torch.tensor([11.0, 12.0]))


@pytest.mark.parametrize("backend", ["legacy", "scoped"])
def test_module_parented_sites_stay_exactly_once_under_reactivation(tmp_path, backend):
    class Model(torch.nn.Module):
        def forward(self, x):
            return torch.relu(x)

    model, x = Model(), torch.tensor([-1.0, 2.0])
    state = {"x": x}
    adapter = SimpleNamespace(models=lambda s: {"model": model}, reset=lambda s: None,
                              run=lambda s: model(s["x"]))
    site = {"id": "relu_site", "kind": "functional", "target": "aten.relu.default",
            "phase": "run", "site_parent": scope_id("model"), "signatures": [sig((x,))]}
    file = candidate(tmp_path, f"cand_{backend}.py",
                     "def build(c):\n k = next(iter(c['targets']))\n ref = c['references'][k]\n"
                     " return {k: lambda t: ref(t) + 3.0}\n")
    binding = BindingSession(adapter, state, [site], backend=backend)
    binding.install(file, {})
    once = torch.relu(x) + 3.0
    assert torch.equal(binding.invoke(), once)
    with binding.activate():                                          # module boundaries unchanged
        assert torch.equal(binding.invoke(), once)
        assert torch.equal(binding.invoke(), once)
    assert dict(binding.counts) == {"relu_site": 3}
    assert dict(binding.reference_calls) == {"relu_site": 3}
    binding.close()
    assert torch.equal(adapter.run(state), torch.relu(x))
