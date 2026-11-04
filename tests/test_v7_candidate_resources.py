"""Candidate-owned resource lifecycle: public registration, unwind and delivery.

CPU API and ordering evidence through the real BindingSession
install/invoke/close path and the actual evaluator entry boundary, using tiny
CPU-owned resources (temporary files, plain objects). Not CUDA, process-group,
NCCL, timing or performance proof. The contract-delivery tests use a
controlled provider response, never a fake worker execution.
"""
import gc
import hashlib
from pathlib import Path
from types import SimpleNamespace
import weakref

import pytest

from kernel_optimizer.project import agents as agents_module
from kernel_optimizer.project import evaluation
from kernel_optimizer.project.binding import BindingSession
from kernel_optimizer.project.generation_snapshot import load
from kernel_optimizer.project.resource_lifecycle import ResourceCleanupError, SessionResources

RESOURCE_CONTRACT = Path(agents_module.__file__).with_name("candidate_resource_contract.md")
BINDING_CONTRACT = Path(agents_module.__file__).with_name("binding_contract.md")

BUILD_TIME = '''def build(context):
    resources = context['resources']
    parameters = context['parameters']
    events, refs, name = parameters['events'], parameters['refs'], parameters['name']
    parent = context['references']['invoke']
    path = parameters['root'] / (name + '-owned.txt')
    path.write_text('owned')
    events.append(('created:' + name, True))
    def release():
        events.append(('close:' + name, path.exists(), refs[0]() is not None))
        path.unlink()
    resources.register(release, label='owned-' + name)
    return {'invoke': lambda actual: parent(actual)}
'''

LAZY_TIME = '''def build(context):
    resources = context['resources']
    events = context['parameters']['events']
    parent = context['references']['invoke']
    name = context['parameters']['name']
    started = []
    def replacement(actual):
        if not started:
            started.append(name)
            resources.register(lambda: events.append(('lazy:' + name, True)),
                               label='lazy-' + name)
        return parent(actual)
    return {'invoke': replacement}
'''

FAILING_CLEANUP = '''def build(context):
    resources = context['resources']
    events = context['parameters']['events']
    parent = context['references']['invoke']
    name = context['parameters']['name']
    def healthy():
        events.append(('healthy:' + name, True))
    def broken():
        events.append(('broken:' + name, True))
        raise RuntimeError('owned cleanup failed: ' + name)
    resources.register(healthy, label='healthy-' + name)
    resources.register(broken, label='broken-' + name)
    return {'invoke': lambda actual: parent(actual)}
'''

BUILD_FAILS = '''def build(context):
    resources = context['resources']
    events = context['parameters']['events']
    name = context['parameters']['name']
    path = context['parameters']['root'] / (name + '-owned.txt')
    path.write_text('owned')
    def release():
        events.append(('close:' + name, path.exists()))
        path.unlink()
    resources.register(release, label='owned-' + name)
    raise RuntimeError('candidate build failed: ' + name)
'''

LEGACY = '''def build(context):
    parent = context['references']['invoke']
    state = context['state']
    def replacement(actual):
        assert actual is state
        return parent(actual)
    return {'invoke': replacement}
'''


class Model:
    def forward(self, value):
        return value + 1


class State:
    def __init__(self):
        self.model = Model()


def make_context(tmp_path, monkeypatch, candidate, *, names=("parent", "child"),
                 reference=(4, 4), failure=None):
    """Real evaluator entry context with in-process observation channels.

    The bundle parameters carry the shared event list and the test's weakref to
    the adapter state, so candidate cleanups can report public ordering facts
    (files still present, evaluator state not yet released) as they run.
    """
    refs, events = [], []

    def prepare(context, request):
        state = State()
        refs.append(weakref.ref(state))
        return state

    def run(state):
        events.append("run")
        if failure == "run":
            raise RuntimeError("workload failed")
        return state.model.forward(3)

    adapter = SimpleNamespace(prepare=prepare, run=run, reset=lambda state: None,
        models=lambda state: {"model": state.model}, observe=lambda state, result: result,
        metrics=lambda state, result, elapsed: {"time_ms": elapsed})
    monkeypatch.setattr(evaluation, "load_adapter", lambda path: adapter)
    from kernel_optimizer.project import reference_store
    monkeypatch.setattr(reference_store, "load_reference", lambda path: list(reference))
    files = {}
    bundles = []
    for name in names:
        source = BUILD_FAILS if (failure == "build" and name == names[-1]) else candidate
        if source not in files:
            path = tmp_path / ("candidate-%d.py" % len(files))
            path.write_text(source)
            files[source] = str(path)
        bundles.append({"id": name, "file": files[source],
                        "parameters": {"events": events, "refs": refs, "root": tmp_path, "name": name},
                        "expected_calls": ["invoke"],
                        "specs": [{"id": "invoke", "kind": "project", "target": "project.invoke",
                                   "phase": "run"}]})
    if failure == "install":
        # Keep the after-build resource-unwind path: the declared observed
        # site is valid, but the candidate omits it from its result mapping.
        bundles[-1]["expected_calls"] = ["invoke", "missing"]
        bundles[-1]["specs"].append({"id": "missing", "kind": "project",
                                   "target": "project.invoke", "phase": "run"})
    request = {"quality": {"atol": 0, "rtol": 0}, "objective": {"name": "time_ms"},
               "continuous_steps": 2, "warmup": 2, "repeats": 3, "measurement_lifetime": "invocation"}
    context = {"device": "cpu", "rank": 0, "world_size": 1, "output": str(tmp_path),
               "parameters": {"adapter": str(tmp_path / "adapter.py"), "request": request,
                              "action": "evaluate", "bundles": bundles}}
    return context, adapter, refs, events


def session_binding(tmp_path, source, name="candidate.py", *, bundle_id=None):
    adapter = SimpleNamespace(models=lambda state: {}, run=lambda state: 4)
    state = State()
    path = tmp_path / name
    path.write_text(source)
    specs = [{"id": "invoke", "kind": "project", "target": "project.invoke", "phase": "run"}]
    return BindingSession(adapter, state, specs, bundle_id=bundle_id), adapter, path


def chain_texts(error):
    texts, seen, current = [], set(), error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        texts.append(f"{type(current).__name__}: {current}")
        current = current.__cause__ or current.__context__
    return texts


# -- the registry's own public semantics ----------------------------------


def test_registry_runs_cleanups_in_reverse_order_exactly_once():
    resources = SessionResources(scope="probe session")
    order = []
    resources.register(lambda: order.append(1), label="one")
    resources.register(lambda: order.append(2))
    assert resources.closed is False
    resources.close()
    assert order == [2, 1] and resources.closed is True
    resources.close()  # Once more: a plain no-op.
    assert order == [2, 1]
    with pytest.raises(RuntimeError, match="already closed"):
        resources.register(lambda: None)  # Never silently leaked.
    with pytest.raises(TypeError):
        resources.register("not callable")
    with pytest.raises(ValueError):
        resources.register(lambda: None, label="")


def test_registry_attempts_every_cleanup_and_aggregates_failures():
    resources = SessionResources()
    ran = []

    def broken():
        ran.append("broken")
        raise RuntimeError("owned cleanup failed")

    resources.register(lambda: ran.append("a"))
    resources.register(broken, label="broken")
    resources.register(lambda: ran.append("c"))
    with pytest.raises(ResourceCleanupError) as excinfo:
        resources.close()
    error = excinfo.value
    assert isinstance(error, RuntimeError)
    assert ran == ["c", "broken", "a"]  # Reverse order, all attempted.
    assert [label for label, _ in error.failures] == ["broken"]
    assert "owned cleanup failed" in str(error) and "[broken]" in str(error)
    assert isinstance(error.__cause__, RuntimeError)
    assert resources.closed is True


# -- registration during build -------------------------------------------


def test_build_time_registration_closes_after_final_invocation_before_state_release(tmp_path, monkeypatch):
    context, adapter, refs, events = make_context(tmp_path, monkeypatch, BUILD_TIME)
    original = adapter.run
    was_enabled = gc.isenabled()
    gc.disable()  # Refcount evidence only, no forced finalizers.
    try:
        result = evaluation.worker_entry(context)
        assert result["valid"] and len(result["samples"]) == 3
        assert refs[0]() is None  # Adapter state released after the unwind.
    finally:
        if was_enabled:
            gc.enable()
    runs = [index for index, event in enumerate(events) if event == "run"]
    closes = [event for event in events if isinstance(event, tuple) and event[0].startswith("close:")]
    created = [event for event in events if isinstance(event, tuple) and event[0].startswith("created:")]
    assert len(runs) == 7  # 2 quality steps + 2 warmups + 3 repeats, no extra run for cleanup.
    assert [event[0] for event in created] == ["created:parent", "created:child"]
    assert max(runs) < events.index(closes[0])  # Cleanup follows the final invocation.
    assert [event[0] for event in closes] == ["close:child", "close:parent"]  # Composed unwind order.
    assert all(event[1] for event in closes)  # Each resource was still whole at its own cleanup.
    assert all(event[2] for event in closes)  # Evaluator state alive at cleanup, released only later.
    assert not (tmp_path / "parent-owned.txt").exists() and not (tmp_path / "child-owned.txt").exists()
    assert adapter.run is original


def test_lazy_registration_during_invocation_uses_the_same_session_registry(tmp_path, monkeypatch):
    context, adapter, refs, events = make_context(tmp_path, monkeypatch, LAZY_TIME)
    result = evaluation.worker_entry(context)
    assert result["valid"]
    lazy = [event for event in events if isinstance(event, tuple) and event[0].startswith("lazy:")]
    assert len([event for event in events if event == "run"]) == 7
    assert [event[0] for event in lazy] == ["lazy:child", "lazy:parent"]  # Registered once, run once.


def test_registration_during_cleanup_drain_joins_the_same_unwind(tmp_path):
    binding, adapter, path = session_binding(tmp_path,
        "def build(context):\n    parent = context['references']['invoke']\n"
        "    return {'invoke': lambda actual: parent(actual)}\n")
    binding.install(path, {})
    events = []

    def outer():
        events.append("outer")
        binding.resources.register(lambda: events.append("inner"), label="inner")

    binding.resources.register(outer, label="outer")
    binding.close()
    assert events == ["outer", "inner"]


# -- failure paths still unwind owned resources ---------------------------


@pytest.mark.parametrize("failure", ["build", "install"])
def test_partial_failure_still_releases_registered_resources(tmp_path, monkeypatch, failure):
    context, adapter, refs, events = make_context(tmp_path, monkeypatch, BUILD_TIME, failure=failure)
    original = adapter.run
    expected_error = RuntimeError if failure == "build" else ValueError
    with pytest.raises(expected_error, match="candidate build failed|installed candidate sites"):
        evaluation.worker_entry(context)
    closes = [event for event in events if isinstance(event, tuple) and event[0].startswith("close:")]
    assert [event[0] for event in closes] == ["close:child", "close:parent"]
    assert not (tmp_path / "parent-owned.txt").exists() and not (tmp_path / "child-owned.txt").exists()
    assert adapter.run is original
    # The propagating failure's traceback keeps the evaluator frame alive, so a
    # state weakref is not refcount evidence on this path; release is asserted
    # on the success and cleanup-failure-only paths instead.


def test_workload_failure_runs_cleanup_and_keeps_the_primary_error(tmp_path, monkeypatch):
    context, adapter, refs, events = make_context(tmp_path, monkeypatch, BUILD_TIME, failure="run")
    original = adapter.run
    with pytest.raises(RuntimeError, match="workload failed"):
        evaluation.worker_entry(context)
    closes = [event for event in events if isinstance(event, tuple) and event[0].startswith("close:")]
    assert [event[0] for event in closes] == ["close:child", "close:parent"]
    assert not (tmp_path / "parent-owned.txt").exists()
    assert adapter.run is original


def test_quality_failure_still_unwinds_owned_resources(tmp_path, monkeypatch):
    context, adapter, refs, events = make_context(tmp_path, monkeypatch, BUILD_TIME,
                                                  reference=(9, 4))
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        result = evaluation.worker_entry(context)
    finally:
        if was_enabled:
            gc.enable()
    assert result["valid"] is False and result["samples"] == []
    closes = [event for event in events if isinstance(event, tuple) and event[0].startswith("close:")]
    assert [event[0] for event in closes] == ["close:child", "close:parent"]
    assert not (tmp_path / "child-owned.txt").exists() and refs[0]() is None


# -- cleanup failures stay failures ---------------------------------------


def test_cleanup_failure_attempts_all_cleanups_and_restores_the_binding(tmp_path, monkeypatch):
    context, adapter, refs, events = make_context(tmp_path, monkeypatch, FAILING_CLEANUP,
                                                  names=("solo",))
    original = adapter.run
    with pytest.raises(ResourceCleanupError) as excinfo:
        evaluation.worker_entry(context)
    error = excinfo.value
    assert isinstance(error, RuntimeError)
    attempted = [event for event in events if isinstance(event, tuple)]
    assert [event[0] for event in attempted] == ["broken:solo", "healthy:solo"]  # Every cleanup ran.
    labels = [label for label, _ in error.failures]
    assert labels == ["broken-solo"]
    assert "owned cleanup failed: solo" in str(error)
    assert adapter.run is original  # The failing cleanup did not skip restoration.
    assert refs[0]() is None


def test_cleanup_failure_never_masks_or_becomes_the_primary_failure(tmp_path, monkeypatch):
    context, adapter, refs, events = make_context(tmp_path, monkeypatch, FAILING_CLEANUP,
                                                  names=("solo",), failure="run")
    original = adapter.run
    with pytest.raises(ResourceCleanupError) as excinfo:
        evaluation.worker_entry(context)
    texts = " || ".join(chain_texts(excinfo.value))
    assert "owned cleanup failed: solo" in texts  # The cleanup failure stays visible.
    assert "workload failed" in texts  # ...and so does the primary execution failure.
    attempted = [event for event in events if isinstance(event, tuple)]
    assert [event[0] for event in attempted] == ["broken:solo", "healthy:solo"]
    assert adapter.run is original


LABELED_FAILURES = '''def build(context):
    events = context['parameters']['events']
    def healthy():
        events.append('healthy')
    def broken():
        events.append('broken')
        raise RuntimeError('owned cleanup failed')
    context['resources'].register(healthy, label='healthy')
    context['resources'].register(broken, label='broken')
    parent = context['references']['invoke']
    return {'invoke': lambda actual: parent(actual)}
'''


def test_close_reports_hook_restoration_and_cleanup_failures_together(tmp_path):
    binding, adapter, path = session_binding(tmp_path, LABELED_FAILURES, bundle_id="solo")
    original = adapter.run
    events = []
    binding.install(path, {"events": events})

    class BrokenHandle:
        def remove(self):
            raise RuntimeError("hook removal failed")

    binding.handles.append(BrokenHandle())
    with pytest.raises(ResourceCleanupError) as excinfo:
        binding.close()
    error = excinfo.value
    assert [label for label, _ in error.failures] == ["module hook 0", "broken"]
    assert "hook removal failed" in str(error) and "owned cleanup failed" in str(error)
    assert isinstance(error.__cause__, RuntimeError) and "hook removal failed" in str(error.__cause__)
    assert events == ["broken", "healthy"]  # Everything was still attempted.
    assert adapter.run is original
    assert binding.state is None and binding.adapter is None
    binding.close()  # Once-only even after a failing close.
    assert events == ["broken", "healthy"]


# -- once-only, reentrancy and late registration --------------------------


def test_close_is_once_only_reentrant_and_rejects_late_registration(tmp_path):
    binding, adapter, path = session_binding(tmp_path,
        "def build(context):\n    parent = context['references']['invoke']\n"
        "    return {'invoke': lambda actual: parent(actual)}\n")
    original = adapter.run
    binding.install(path, {})
    events = []
    binding.resources.register(lambda: events.append("first"))

    def reentrant():
        binding.close()  # Re-entered from inside a cleanup callback.
        events.append("reentrant-close-was-a-noop")

    binding.resources.register(reentrant, label="reentrant")
    binding.resources.register(lambda: events.append("last"))
    assert binding.resources.closed is False
    binding.close()
    binding.close()
    assert events == ["last", "reentrant-close-was-a-noop", "first"]
    assert binding.resources.closed is True
    assert adapter.run is original
    with pytest.raises(RuntimeError, match="already closed"):
        binding.resources.register(lambda: None)


def test_registry_ownership_is_bound_to_its_own_session(tmp_path):
    source = ("def build(context):\n"
              "    context['parameters']['capture'](context['resources'])\n"
              "    parent = context['references']['invoke']\n"
              "    return {'invoke': lambda actual: parent(actual)}\n")
    binding_a, adapter_a, path_a = session_binding(tmp_path, source, name="owned-a.py", bundle_id="a")
    binding_b, adapter_b, path_b = session_binding(tmp_path, source, name="owned-b.py", bundle_id="b")
    handles = []
    binding_a.install(path_a, {"capture": handles.append})
    binding_b.install(path_b, {"capture": handles.append})
    handle_a = handles[0]
    assert handle_a is binding_a.resources and handle_a.closed is False
    assert handle_a is not binding_b.resources  # Each session owns its registry.
    released = []
    handle_a.register(lambda: released.append("a"), label="a")
    binding_b.close()
    assert released == []  # An unrelated session's close never runs A's cleanups.
    binding_a.close()
    assert released == ["a"]


# -- reference release ----------------------------------------------------


def test_close_drops_callback_closures_without_forced_gc(tmp_path):
    source = ('class Buffer:\n'
              '    def __init__(self):\n'
              '        self.payload = bytearray(64)\n'
              '\n'
              'def build(context):\n'
              '    import weakref\n'
              '    parent = context[\'references\'][\'invoke\']\n'
              '    buffer = Buffer()\n'
              '    context[\'parameters\'][\'capture\'](weakref.ref(buffer))\n'
              '    def release():\n'
              '        buffer.payload = bytearray(0)\n'
              '    context[\'resources\'].register(release, label=\'buffer\')\n'
              '    return {\'invoke\': lambda actual: parent(actual)}\n')
    binding, adapter, path = session_binding(tmp_path, source, name="buffer.py")
    captured = []
    binding.install(path, {"capture": captured.append})
    buffer_ref = captured[0]
    assert buffer_ref() is not None  # Held by the pending callback's closure.
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        binding.close()
        assert buffer_ref() is None  # Refcount-only release, no gc.collect().
    finally:
        if was_enabled:
            gc.enable()


# -- legacy compatibility --------------------------------------------------


def test_legacy_candidates_and_passthrough_installations_stay_compatible(tmp_path, monkeypatch):
    context, adapter, refs, events = make_context(tmp_path, monkeypatch, LEGACY)
    original = adapter.run
    result = evaluation.worker_entry(context)
    assert result["valid"] and len(result["samples"]) == 3
    assert adapter.run is original and refs[0]() is None
    assert not [event for event in events if isinstance(event, tuple)]  # Zero registrations, zero events.
    binding, adapter2, path = session_binding(tmp_path, "raise RuntimeError('must not load')\n",
                                              name="unused.py")
    binding.install(path, {}, diagnostic_passthrough=True)  # No build, nothing registered.
    binding.close()
    assert binding.resources.closed is True


# -- contract delivery, snapshots and replay ------------------------------


def controlled_agents(tmp_path):
    """The real ProjectAgents boundary with a controlled provider response."""
    from kernel_optimizer.config import AppConfig
    from kernel_optimizer.project.agents import ProjectAgents
    from kernel_optimizer.store.run_store import RunStore
    config = AppConfig()
    config.opencode.launch_cwd = str(tmp_path)
    prompts = []
    counter = iter(range(20))

    class Client:
        def create_session(self, directory, title):
            return "session-%d" % next(counter)

        def prompt(self, session, prompt, *, directory, **kwargs):
            prompts.append(prompt)
            (directory / "candidate.py").write_text("def build(context):\n    return {}\n",
                                                    encoding="utf-8")
            (directory / "selection.json").write_text('{"scope": "group"}', encoding="utf-8")
            return SimpleNamespace(error=None, message_id="m%d" % next(counter))

        def collect_usage(self, session, directory):
            return {}

    store = RunStore.create(tmp_path, "run", {})
    agents = ProjectAgents(SimpleNamespace(cfg=config, client=Client()), store)
    return agents, prompts


def test_candidate_and_optimizer_roles_receive_the_resource_contract(tmp_path):
    agents, prompts = controlled_agents(tmp_path)
    for index, role in enumerate(("candidate", "optimizer")):
        sandbox, receipt = agents.generate(role, {"facts.txt": "source facts"},
                                           "Write candidate.py", ("candidate.py",))
        assert receipt["role"] == role and receipt["contract_repairs"] == 0
        assert (sandbox / "inputs" / "candidate-resource-contract.md").read_bytes() \
            == RESOURCE_CONTRACT.read_bytes()
        # The existing binding contract stays byte-identical alongside it.
        assert (sandbox / "inputs" / "binding-contract.md").read_bytes() == BINDING_CONTRACT.read_bytes()
        assert "candidate-resource-contract.md" in prompts[index]


def test_roles_that_do_not_implement_build_do_not_receive_the_contract(tmp_path):
    agents, prompts = controlled_agents(tmp_path)
    sandbox, _ = agents.generate("probe", {"facts.txt": "facts"}, "Write candidate.py", ("candidate.py",))
    assert not (sandbox / "inputs" / "candidate-resource-contract.md").exists()
    sandbox, _ = agents.generate("selection", {"facts.txt": "facts"},
                                 "Write selection.json", ("selection.json",))
    assert not (sandbox / "inputs" / "candidate-resource-contract.md").exists()
    assert (sandbox / "inputs" / "binding-contract.md").exists()  # Selection keeps its own contract.
    assert not any("candidate-resource-contract" in prompt for prompt in prompts)


def test_resource_contract_enters_generation_snapshots_and_replay_uses_saved_inputs(tmp_path):
    agents, prompts = controlled_agents(tmp_path)
    sandbox, receipt = agents.generate("candidate", {"facts.txt": "source facts"},
                                       "Write candidate.py", ("candidate.py",))
    snapshot = Path(receipt["generation_snapshots"][0])
    saved, _, files = load(snapshot)
    contract = RESOURCE_CONTRACT.read_bytes()
    assert files["inputs/candidate-resource-contract.md"] == contract
    assert saved["files"]["inputs/candidate-resource-contract.md"]["sha256"] \
        == hashlib.sha256(contract).hexdigest()
    replay_root, replay_receipt = agents.replay_snapshot(snapshot)
    assert (replay_root / "inputs" / "candidate-resource-contract.md").read_bytes() == contract
    assert prompts[0] == prompts[1]  # Exact captured prompt, not today's annotation.
    _, _, replay_files = load(Path(replay_receipt["generation_snapshots"][0]))
    assert replay_files["inputs/candidate-resource-contract.md"] == contract


def test_replaying_an_old_snapshot_is_not_injected_with_the_new_contract(tmp_path):
    from kernel_optimizer.project.generation_snapshot import capture
    agents, _ = controlled_agents(tmp_path)
    sb = agents.sandboxes.create("candidate-old")
    sb.write_input("inputs/facts.txt", "facts only")
    snapshot = capture(agents.store, sb.root, role="candidate", session="old-session",
                       prompt="Write candidate.py.", outputs=("candidate.py",),
                       config=agents.runtime.cfg, fresh=True)
    replay_root, receipt = agents.replay_snapshot(snapshot)
    assert (replay_root / "inputs" / "facts.txt").read_text() == "facts only"
    assert not (replay_root / "inputs" / "candidate-resource-contract.md").exists()
    assert not (replay_root / "inputs" / "worker-environment.json").exists()
    assert receipt["outputs"] == ["candidate.py"]
    assert not (replay_root / "inputs" / "binding-contract.md").exists()


def test_registration_from_another_thread_during_cleanup_is_drained():
    from threading import Event, Thread
    resources = SessionResources()
    entered, registered = Event(), Event()
    events, failures = [], []

    def blocking_cleanup():
        entered.set()
        assert registered.wait(5), "registration thread did not run"
        events.append("outer")

    def register_later():
        try:
            assert entered.wait(5), "cleanup did not start"
            resources.register(lambda: events.append("later"))
        except BaseException as error:
            failures.append(error)
        finally:
            registered.set()

    resources.register(blocking_cleanup)
    thread = Thread(target=register_later)
    thread.start()
    resources.close()
    thread.join(5)
    assert not thread.is_alive() and not failures
    assert events == ["outer", "later"] and resources.closed
    with pytest.raises(RuntimeError, match="already closed"):
        resources.register(lambda: events.append("too late"))


def test_close_preserves_hook_order_and_state_until_owned_cleanup(tmp_path):
    binding, adapter, path = session_binding(tmp_path, LEGACY)
    binding.install(path, {})
    state_ref = weakref.ref(binding.state)
    events = []

    class Handle:
        def __init__(self, name):
            self.name = name

        def remove(self):
            events.append(self.name)

    binding.handles.extend([Handle("first hook"), Handle("second hook")])

    def release():
        assert state_ref() is not None
        events.append("owned cleanup")

    binding.resources.register(release)
    binding.close()
    assert events == ["first hook", "second hook", "owned cleanup"]
    assert state_ref() is None


@pytest.mark.parametrize("failure", [None, "run"])
def test_all_composed_cleanup_errors_and_primary_failure_remain_inspectable(tmp_path, monkeypatch, failure):
    context, adapter, refs, events = make_context(
        tmp_path, monkeypatch, FAILING_CLEANUP, failure=failure)
    original = adapter.run
    with pytest.raises(ResourceCleanupError) as caught:
        evaluation.worker_entry(context)

    def leaves(error):
        for _, nested in error.failures:
            if isinstance(nested, ResourceCleanupError):
                yield from leaves(nested)
            else:
                yield nested

    assert [str(error) for error in leaves(caught.value)] == [
        "owned cleanup failed: child", "owned cleanup failed: parent"]
    assert [event[0] for event in events if isinstance(event, tuple)] == [
        "broken:child", "healthy:child", "broken:parent", "healthy:parent"]
    primary = caught.value.primary_failure
    if failure:
        assert isinstance(primary, RuntimeError) and str(primary) == "workload failed"
        assert caught.value.__cause__ is primary
    else:
        assert primary is None
    assert adapter.run is original
