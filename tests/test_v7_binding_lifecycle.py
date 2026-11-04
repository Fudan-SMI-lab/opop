"""Candidate-owned references must end before the worker's distributed teardown."""
import gc
from types import SimpleNamespace
import weakref

import pytest

from kernel_optimizer.project import evaluation
from kernel_optimizer.project.binding import BindingSession
from kernel_optimizer.project.discovery import tensor_description


class Model:
    def forward(self, value):
        return value + 1


class State:
    def __init__(self):
        self.model = Model()


def context_and_adapter(tmp_path, monkeypatch, *, failure=None):
    references, calls = [], []

    def prepare(context, request):
        state = State()
        references.append(weakref.ref(state))
        return state

    def run(state):
        calls.append("run")
        if failure == "run":
            raise RuntimeError("workload failed")
        return state.model.forward(3)

    adapter = SimpleNamespace(prepare=prepare, run=run, reset=lambda state: None,
        models=lambda state: {"model": state.model}, observe=lambda state, result: result,
        metrics=lambda state, result, elapsed: {"time_ms": elapsed})
    monkeypatch.setattr(evaluation, "load_adapter", lambda path: adapter)
    from kernel_optimizer.project import reference_store
    monkeypatch.setattr(reference_store, "load_reference", lambda path: [4, 4])
    candidate = tmp_path / "candidate.py"
    candidate.write_text('''def build(context):
    parent = context['references']['invoke']
    state = context['state']
    def replacement(actual):
        assert actual is state
        return parent(actual)
    return {'invoke': replacement}
''')
    bundles = [{"id": name, "file": str(candidate), "parameters": {},
                "expected_calls": ["invoke"],
                "specs": [{"id": "invoke", "kind": "project", "target": "project.invoke", "phase": "run"}]}
               for name in ("parent", "child")]
    if failure == "install":
        # A valid declaration with an incomplete build result still exercises
        # unwind after build. Unknown declarations now fail before build.
        bundles[-1]["expected_calls"] = ["invoke", "missing"]
        bundles[-1]["specs"].append({"id": "missing", "kind": "project",
                                   "target": "project.invoke", "phase": "run"})
    request = {"quality": {"atol": 0, "rtol": 0}, "objective": {"name": "time_ms"},
               "continuous_steps": 2, "warmup": 2, "repeats": 3, "measurement_lifetime": "invocation"}
    context = {"device": "cpu", "rank": 0, "world_size": 1, "output": str(tmp_path),
               "parameters": {"adapter": str(tmp_path / "adapter.py"), "request": request,
                              "action": "evaluate", "bundles": bundles}}
    return context, adapter, references, calls


def test_evaluation_restores_composed_bindings_and_releases_state_before_return(tmp_path, monkeypatch):
    context, adapter, refs, calls = context_and_adapter(tmp_path, monkeypatch)
    original = adapter.run
    was_enabled = gc.isenabled()
    gc.disable()  # Ref-count release, not a later interpreter/GC finalizer.
    try:
        result = evaluation.worker_entry(context)
        assert result["valid"] and len(result["samples"]) == 3
        assert all(c["passed"] for c in result["checks"])
        assert [v["counts"] for v in result["coverage"].values()] == [{"invoke": 2}] * 2
        assert calls == ["run"] * 7
        assert adapter.run is original
        assert refs[0]() is None
    finally:
        if was_enabled:
            gc.enable()


@pytest.mark.parametrize("failure", ["install", "run"])
def test_partial_install_and_workload_failure_unwind_in_reverse_order(tmp_path, monkeypatch, failure):
    context, adapter, refs, calls = context_and_adapter(tmp_path, monkeypatch, failure=failure)
    original = adapter.run
    closed = []
    close = BindingSession.close

    def record_close(binding):
        closed.append(binding.bundle_id)
        return close(binding)

    monkeypatch.setattr(BindingSession, "close", record_close)
    with pytest.raises((RuntimeError, ValueError), match="workload failed|installed candidate sites"):
        evaluation.worker_entry(context)
    assert adapter.run is original
    assert closed == ["child", "parent"]


@pytest.mark.parametrize("instance_override", [False, True])
def test_close_restores_attribute_ownership_and_drops_model_references(tmp_path, instance_override):
    state = State()
    model_ref = weakref.ref(state.model)
    adapter = SimpleNamespace(models=lambda state: {"model": state.model}, run=lambda state: None)
    original = lambda value: value + 2
    if instance_override:
        state.model.forward = original
    specs = [{"id": "forward", "kind": "module", "target": "model", "phase": "run",
              "signatures": [{"args": tensor_description((3,)), "kwargs": tensor_description({})}]}]
    path = tmp_path / "candidate.py"
    path.write_text("def build(context):\n    parent=context['references']['forward']\n"
                    "    return {'forward':lambda value: parent(value)}\n")
    binding = BindingSession(adapter, state, specs)
    binding.install(path, {})
    assert state.model.forward(3) == (5 if instance_override else 4)
    binding.close()
    binding.close()  # Idempotent, including ownership restoration.
    assert ("forward" in state.model.__dict__) is instance_override
    if instance_override:
        assert state.model.forward is original
    del state
    assert model_ref() is None  # The closed binding may remain referenced by its caller.


def test_close_restores_methods_even_when_hook_removal_fails(tmp_path):
    state = State()
    adapter = SimpleNamespace(models=lambda state: {}, run=lambda state: 4)
    original = adapter.run
    path = tmp_path / "candidate.py"
    path.write_text("def build(context):\n    return {'invoke':lambda state: 4}\n")
    binding = BindingSession(adapter, state,
        [{"id": "invoke", "kind": "project", "target": "project.invoke", "phase": "run"}])
    binding.install(path, {})

    class BrokenHandle:
        def remove(self):
            raise RuntimeError("hook removal failed")

    binding.handles.append(BrokenHandle())
    with pytest.raises(RuntimeError, match="hook removal failed"):
        binding.close()
    assert adapter.run is original
    assert binding.state is None


def test_close_preserves_adapter_owned_model_mapping():
    state = State()
    models = {"model": state.model}
    adapter = SimpleNamespace(models=lambda state: models, run=lambda state: None)
    binding = BindingSession(adapter, state, [])
    binding.close()
    assert models == {"model": state.model}


def _gloo_lifecycle_rank(rank, rendezvous, work_root):
    """Real CPU subgroup ownership, with the outer worker's teardown order."""
    from datetime import timedelta
    import json
    from pathlib import Path
    import torch
    import torch.distributed as dist

    path = Path(work_root) / str(rank)
    path.mkdir()
    events = []

    class GroupState(State):
        def __init__(self):
            super().__init__()
            self.group = dist.new_group(backend="gloo", timeout=timedelta(seconds=20))

        def __del__(self):
            # Record exceptions explicitly: Python otherwise hides __del__ errors.
            events.append({"default_group_alive": dist.is_initialized()})
            try:
                dist.destroy_process_group(self.group)
                events.append("subgroup_closed")
            except Exception as exc:
                events.append({"error": type(exc).__name__})

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=20))
    try:
        with pytest.MonkeyPatch.context() as monkeypatch:
            context, adapter, refs, calls = context_and_adapter(path, monkeypatch)
            monkeypatch.setitem(globals(), "State", GroupState)
            context.update(rank=rank, world_size=2)
            original = adapter.run
            was_enabled = gc.isenabled()
            gc.disable()
            try:
                result = evaluation.worker_entry(context)
                assert result["valid"] and len(result["checks"]) == 2
                assert calls == ["run"] * 7 and adapter.run is original
                assert refs[0]() is None
                assert events == [{"default_group_alive": True}, "subgroup_closed"]
                assert not torch.cuda.is_initialized()
            finally:
                if was_enabled:
                    gc.enable()
        dist.barrier()  # Default group still usable after adapter-owned subgroup teardown.
    finally:
        dist.destroy_process_group()
    events.append("default_group_closed")
    (path / "lifecycle.json").write_text(json.dumps(events))


def test_two_cpu_ranks_release_owned_subgroups_before_default_group(tmp_path):
    import json
    import time
    import torch.distributed as dist
    import torch.multiprocessing as mp

    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("CPU Gloo unavailable")
    processes = mp.spawn(_gloo_lifecycle_rank,
                         args=((tmp_path / "rendezvous").as_uri(), str(tmp_path)),
                         nprocs=2, join=False)
    deadline = time.monotonic() + 60
    try:
        while not processes.join(timeout=1):
            if time.monotonic() >= deadline:
                pytest.fail("CPU subgroup lifecycle test timed out")
    finally:
        for process in processes.processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=10)
    for rank in range(2):
        assert json.loads((tmp_path / str(rank) / "lifecycle.json").read_text()) == [
            {"default_group_alive": True}, "subgroup_closed", "default_group_closed"]
