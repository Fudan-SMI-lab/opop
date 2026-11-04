"""Explicit frozen rank-local replacement declarations and pre-install validation.

CPU evidence through the real BindingSession install path, the actual
evaluator worker entry and one real LocalExecutor worker run, on small generic
CPU fixtures. The provider Client in the delivery tests is a controlled double,
labeled as such: it is not a real GLM optimization and no token, time or
communication gain is measured or claimed. Nothing here is CUDA, NCCL,
process-group or performance proof, and a passing process alone does not
establish full quality.
"""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import weakref

import pytest
import torch

from kernel_optimizer.config import AppConfig, load_config
from kernel_optimizer.project import agents as agents_module
from kernel_optimizer.project import evaluation
from kernel_optimizer.project.binding import BindingSession
from kernel_optimizer.project.discovery import tensor_description
from kernel_optimizer.project.generation_snapshot import load
from kernel_optimizer.project.resource_lifecycle import ResourceCleanupError
from kernel_optimizer.runtime.execution import ExecutionRequest, LocalExecutor
from pydantic import ValidationError

CONTRACT = Path(agents_module.__file__).with_name("candidate_target_contract.md")
BINDING_CONTRACT = Path(agents_module.__file__).with_name("binding_contract.md")
RESOURCE_CONTRACT = Path(agents_module.__file__).with_name("candidate_resource_contract.md")

# Builds exactly the frozen declaration it observes, recording the context it
# received so the test can inspect what the candidate actually saw.
DECLARED_BUILD = '''def build(context):
    calls = context["replacement_calls"]
    context["parameters"]["records"].append({
        "replacement_calls": None if calls is None else list(calls),
        "replacement_calls_is_tuple": isinstance(calls, tuple),
        "replacement_targets": None if context["replacement_targets"] is None
            else sorted(context["replacement_targets"]),
        "replacement_target_kind": None if not calls else context["replacement_targets"][calls[0]]["kind"],
        "replacement_target_is_target_metadata":
            None if not calls else context["replacement_targets"][calls[0]] is context["targets"][calls[0]],
        "targets": sorted(context["targets"]),
        "all_targets": sorted(context["all_targets"]),
        "modules": sorted(context["modules"]),
        "references": sorted(context["references"]),
        "models": sorted(context["models"]),
        "parameters": sorted(context["parameters"]),
        "rank": context["rank"],
        "world_size": context["world_size"],
        "has_state": context["state"] is not None,
        "record_route": callable(context["record_route"]),
        "resources": context["resources"] is not None,
    })
    if calls is None:
        return {}
    return {ident: context["references"][ident] for ident in calls}
'''

# Legacy direct-caller candidate: no declaration supplied, so the candidate
# freely chooses a subset (here the functional descendant) of the same closure.
LEGACY_FUNCTIONAL_SUBSET = '''def build(context):
    context["parameters"]["records"].append({
        "replacement_calls": context["replacement_calls"],
        "replacement_targets": context["replacement_targets"],
        "targets": sorted(context["targets"]),
    })
    parent = context["references"]["relu"]
    return {"relu": lambda value: parent(value)}
'''

EMPTY_BUILD = "def build(context):\n    return {}\n"

MISSING_BUILD = EMPTY_BUILD

EXTRA_BUILD = '''def build(context):
    return {"root": context["references"]["root"],
            "relu": context["references"]["relu"]}
'''

NONCALLABLE_BUILD = "def build(context):\n    return {'root': 42}\n"

MUTATING_BUILD = '''def build(context):
    events = context["parameters"]["events"]
    context["replacement_calls"] = ("root", "relu")  # rebinding the exposed field
    try:
        context["replacement_targets"]["relu"] = context["targets"]["relu"]
        events.append("proxy-mutation-accepted")
    except TypeError:
        events.append("proxy-read-only")
    context["targets"]["fake"] = dict(context["targets"]["root"])  # widening the exposed context
    events.append("targets-widened")
    return {"root": context["references"]["root"], "relu": context["references"]["relu"]}
'''

APPEND_BUILD = '''def build(context):
    context["replacement_calls"].append("relu")
    return {}
'''

PROXY_BUILD = '''def build(context):
    events = context["parameters"]["events"]
    try:
        context["replacement_targets"]["root"] = context["targets"]["root"]
        events.append("assign-accepted")
    except TypeError:
        events.append("assign-rejected")
    context["replacement_targets"]["root"]["signatures"][0]["args"].clear()
    events.append("nested-copy-edited")
    parent = context["references"]["root"]
    return {"root": lambda value: parent(value)}
'''


def module_closure():
    """A wider observed effect closure: a module site and its functional descendant.

    Generic CPU fixture: a tiny Sequential whose ReLU stage is the contextual
    descendant of the enclosing module boundary.
    """
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.ReLU())
    x = torch.tensor([[1.0, -2.0]])
    signatures = {"args": tensor_description((x,)), "kwargs": {}}
    functional_signature = {"args": tensor_description((model[0](x),)), "kwargs": {}}
    specs = [
        {"id": "root", "kind": "module", "target": "model", "phase": "run",
         "signatures": [signatures]},
        {"id": "relu", "kind": "functional", "target": "aten.relu.default", "phase": "run",
         "signatures": [functional_signature]},
    ]
    return model, x, specs


def session_adapter(model):
    return SimpleNamespace(models=lambda state: {"model": model}, reset=lambda state: None,
                           run=lambda state: model(state))


def nothing_installed(binding, model):
    """Session state and live module identity, not just an error string."""
    assert binding.restores == [] and binding.functionals == {} and binding._mode is None
    assert dict(binding.counts) == {}
    assert "forward" not in model.__dict__


# -- the declared subset of a wider closure --------------------------------


def test_declared_subset_is_exposed_and_installed_from_a_wider_closure(tmp_path):
    model, x, specs = module_closure()
    expected = model(x).detach().clone()
    adapter = session_adapter(model)
    records = []
    path = tmp_path / "candidate.py"
    path.write_text(DECLARED_BUILD)
    binding = BindingSession(adapter, x, specs, bundle_id="subset")
    installed = binding.install(path, {"records": records}, expected_calls=["root"])
    assert installed == ["root"]
    record = records[0]
    assert record["replacement_calls"] == ["root"]
    assert record["replacement_calls_is_tuple"] is True
    assert record["replacement_targets"] == ["root"]
    assert record["replacement_target_kind"] == "module"
    assert record["replacement_target_is_target_metadata"] is False  # detached metadata
    assert record["targets"] == ["relu", "root"]  # the full closure stays available
    assert record["all_targets"] == ["relu", "root"]
    assert record["modules"] == ["root"] and record["references"] == ["relu", "root"]
    assert record["models"] == ["model"] and record["parameters"] == ["records"]
    assert record["rank"] == 0 and record["world_size"] == 1
    assert record["has_state"] and record["record_route"] and record["resources"]
    # The functional descendant is context-only here: no dispatch mode exists.
    assert binding._mode is None and not binding.functionals
    torch.testing.assert_close(binding.invoke(), expected)  # normal numerical behavior
    assert dict(binding.counts) == {"root": 1}  # and normal coverage of the installed site
    assert dict(binding.reference_calls) == {"root": 1}
    binding.close()
    torch.testing.assert_close(adapter.run(x), expected)


def test_replacement_targets_view_is_detached_and_read_only(tmp_path):
    model, x, specs = module_closure()
    expected = model(x).detach().clone()
    adapter = session_adapter(model)
    events = []
    path = tmp_path / "candidate.py"
    path.write_text(PROXY_BUILD)
    binding = BindingSession(adapter, x, specs, bundle_id="proxy")
    installed = binding.install(path, {"events": events}, expected_calls=["root"])
    assert installed == ["root"]
    assert events == ["assign-rejected", "nested-copy-edited"]
    assert binding.specs["root"]["signatures"][0]["args"] == tensor_description((x,))
    torch.testing.assert_close(binding.invoke(), expected)
    binding.close()


def test_explicit_empty_declaration_installs_nothing_on_this_rank(tmp_path):
    model, x, specs = module_closure()
    expected = model(x).detach().clone()
    adapter = session_adapter(model)
    records = []
    path = tmp_path / "candidate.py"
    path.write_text(DECLARED_BUILD)
    binding = BindingSession(adapter, x, specs, bundle_id="empty-rank")
    installed = binding.install(path, {"records": records}, expected_calls=[])
    assert installed == []
    record = records[0]
    assert record["replacement_calls"] == []  # explicit empty declaration, delivered as empty
    assert record["replacement_targets"] == []
    assert record["targets"] == ["relu", "root"]  # wider context still present
    nothing_installed(binding, model)
    torch.testing.assert_close(binding.invoke(), expected)  # normal unmodified invocation
    binding.close()
    torch.testing.assert_close(adapter.run(x), expected)


def test_legacy_omission_keeps_the_direct_caller_case(tmp_path):
    model, x, specs = module_closure()
    expected = model(x).detach().clone()
    adapter = session_adapter(model)
    records = []
    path = tmp_path / "candidate.py"
    path.write_text(LEGACY_FUNCTIONAL_SUBSET)
    binding = BindingSession(adapter, x, specs)
    installed = binding.install(path, {"records": records})  # no expected_calls at all
    assert installed == ["relu"]
    record = records[0]
    assert record["replacement_calls"] is None  # explicitly undeclared, not "everything"
    assert record["replacement_targets"] is None
    assert record["targets"] == ["relu", "root"]
    assert binding._mode is not None  # the candidate's own choice was installed
    torch.testing.assert_close(binding.invoke(), expected)
    assert dict(binding.counts) == {"relu": 1}
    binding.close()


def test_rank_specific_targets_accept_local_and_reject_nonlocal_ids(tmp_path):
    def ranked_specs():
        return [{"id": "only-0", "kind": "project", "target": "project.invoke",
                 "phase": "run", "ranks": [0]},
                {"id": "only-1", "kind": "project", "target": "project.invoke",
                 "phase": "run", "ranks": [1]}]

    original_run = lambda state: 4
    adapter = SimpleNamespace(models=lambda state: {}, run=original_run)
    path = tmp_path / "candidate.py"
    path.write_text("def build(c):\n    ident = c['replacement_calls'][0]\n"
                    "    return {ident: c['references'][ident]}\n")
    marker = tmp_path / "executed.marker"
    reject = tmp_path / "reject.py"
    reject.write_text("from pathlib import Path\nPath(%r).write_text('executed')\n"
                      "def build(context):\n    return {}\n" % str(marker))
    binding = BindingSession(adapter, None, ranked_specs(), rank=1, world_size=2,
                             bundle_id="ranked")
    assert set(binding.specs) == {"only-1"}  # this rank observed only its own target
    installed = binding.install(path, {}, expected_calls=["only-1"])
    assert installed == ["only-1"] and adapter.run is not original_run
    assert binding.invoke() == 4
    binding.close()
    assert adapter.run is original_run
    with pytest.raises(ValueError, match="absent from this rank's observed targets") as excinfo:
        BindingSession(adapter, None, ranked_specs(), rank=1, world_size=2,
                       bundle_id="ranked").install(reject, {}, expected_calls=["only-0"])
    message = str(excinfo.value)
    assert "bundle 'ranked' rank 1" in message and "absent_from_rank=['only-0']" in message
    assert not marker.exists()  # rejected without executing any candidate code
    with pytest.raises(ValueError, match="absent from this rank's observed targets") as mixed:
        BindingSession(adapter, None, ranked_specs(), rank=1, world_size=2,
                       bundle_id="ranked").install(reject, {}, expected_calls=["only-0", "only-1"])
    assert "absent_from_rank=['only-0']" in str(mixed.value)  # complete offending list


# -- invalid declarations never execute candidate code ---------------------


@pytest.mark.parametrize("declaration,fragments", [
    (["root", 7], ["malformed", "(1, 7)"]),
    (["root", ""], ["malformed"]),
    ("root", ["must be a list or tuple"]),
    ({"root"}, ["must be a list or tuple"]),
    (["root", "relu", "root"], ["duplicate", "'root'"]),
])
def test_invalid_declarations_are_rejected_before_any_candidate_code(tmp_path, declaration, fragments):
    model, x, specs = module_closure()
    adapter = session_adapter(model)
    marker = tmp_path / "executed.marker"
    path = tmp_path / "candidate.py"
    path.write_text("from pathlib import Path\nPath(%r).write_text('imported')\n"
                    "def build(context):\n    Path(%r).write_text('built')\n    return {}\n"
                    % (str(marker), str(marker)))
    binding = BindingSession(adapter, x, specs, bundle_id="decl-check", rank=3)
    with pytest.raises(ValueError) as excinfo:
        binding.install(path, {}, expected_calls=declaration)
    message = str(excinfo.value)
    assert "bundle 'decl-check' rank 3" in message  # deterministic error context
    for fragment in fragments:
        assert fragment in message
    assert not marker.exists()  # counter evidence: neither import nor build ran
    nothing_installed(binding, model)


def test_unknown_declared_ids_are_rejected_before_candidate_import(tmp_path):
    """Unknown IDs are declaration errors, before candidate side effects."""
    model, x, specs = module_closure()
    adapter = session_adapter(model)
    marker = tmp_path / "executed.marker"
    path = tmp_path / "candidate.py"
    path.write_text("from pathlib import Path\nPath(%r).write_text('imported')\n"
                    "def build(context):\n    Path(%r).write_text('built')\n"
                    "    return {ident: context['references'][ident] for ident in context['targets']}\n"
                    % (str(marker), str(marker)))
    binding = BindingSession(adapter, x, specs, bundle_id="unknown")
    with pytest.raises(ValueError) as excinfo:
        binding.install(path, {}, expected_calls=["root", "ghost"])
    message = str(excinfo.value)
    assert "bundle 'unknown' rank 0" in message
    assert "unknown=['ghost']" in message and "absent_from_rank=[]" in message
    assert not marker.exists()
    nothing_installed(binding, model)
    binding.close()


# -- missing/extra/noncallable results fail before anything is installed ----


def test_missing_sites_fail_before_any_installation(tmp_path):
    model, x, specs = module_closure()
    expected = model(x).detach().clone()
    adapter = session_adapter(model)
    path = tmp_path / "candidate.py"
    path.write_text(MISSING_BUILD)
    binding = BindingSession(adapter, x, specs, bundle_id="miss", rank=2, world_size=3)
    with pytest.raises(ValueError) as excinfo:
        binding.install(path, {}, expected_calls=["root", "relu"])
    message = str(excinfo.value)
    assert "bundle 'miss' rank 2" in message  # bundle and rank in every diagnostic
    assert "missing=['root', 'relu']" in message and "extra=[]" in message  # complete lists
    nothing_installed(binding, model)
    torch.testing.assert_close(binding.invoke(), expected)  # session still usable, unpatched
    binding.close()


def test_extra_sites_fail_before_any_installation(tmp_path):
    model, x, specs = module_closure()
    adapter = session_adapter(model)
    path = tmp_path / "candidate.py"
    path.write_text(EXTRA_BUILD)
    binding = BindingSession(adapter, x, specs, bundle_id="extra")
    with pytest.raises(ValueError) as excinfo:
        binding.install(path, {}, expected_calls=["root"])
    message = str(excinfo.value)
    assert "missing=[]" in message and "extra=['relu']" in message
    nothing_installed(binding, model)
    binding.close()


def test_noncallable_replacement_fails_before_any_installation(tmp_path):
    model, x, specs = module_closure()
    adapter = session_adapter(model)
    path = tmp_path / "candidate.py"
    path.write_text(NONCALLABLE_BUILD)
    binding = BindingSession(adapter, x, specs, bundle_id="callcheck")
    with pytest.raises(TypeError, match="replacement must be callable"):
        binding.install(path, {}, expected_calls=["root"])
    nothing_installed(binding, model)
    binding.close()


def test_missing_and_unknown_extra_results_keep_complete_diagnostics(tmp_path):
    model, x, specs = module_closure()
    binding = BindingSession(session_adapter(model), x, specs, bundle_id="bad-result")
    path = tmp_path / "candidate.py"
    path.write_text("def build(c):\n    return {'ghost': c['references']['root'], 9: None}\n")
    with pytest.raises(ValueError) as excinfo:
        binding.install(path, {}, expected_calls=["root", "relu"])
    message = str(excinfo.value)
    assert "bundle 'bad-result' rank 0" in message
    assert "missing=['root', 'relu']" in message and "extra=['ghost', 9]" in message
    nothing_installed(binding, model)
    binding.close()


def test_noncallable_mapping_cannot_partially_install_valid_entries(tmp_path):
    model, x, specs = module_closure()
    binding = BindingSession(session_adapter(model), x, specs, bundle_id="partly-callable")
    path = tmp_path / "candidate.py"
    path.write_text("def build(c):\n    return {'root': c['references']['root'], 'relu': 9}\n")
    with pytest.raises(TypeError) as excinfo:
        binding.install(path, {}, expected_calls=["root", "relu"])
    assert "bundle 'partly-callable' rank 0" in str(excinfo.value)
    assert "noncallable=['relu']" in str(excinfo.value)
    nothing_installed(binding, model)
    binding.close()


def test_non_dict_result_keeps_its_original_error(tmp_path):
    model, x, specs = module_closure()
    adapter = session_adapter(model)
    path = tmp_path / "candidate.py"
    path.write_text("def build(context):\n    return [context['references']['root']]\n")
    binding = BindingSession(adapter, x, specs)
    with pytest.raises(ValueError, match="must return a call_id -> callable mapping"):
        binding.install(path, {}, expected_calls=["root"])
    nothing_installed(binding, model)
    binding.close()


def test_mutating_the_exposed_context_cannot_relax_the_frozen_declaration(tmp_path):
    model, x, specs = module_closure()
    adapter = session_adapter(model)
    events = []
    path = tmp_path / "candidate.py"
    path.write_text(MUTATING_BUILD)
    binding = BindingSession(adapter, x, specs, bundle_id="frozen")
    with pytest.raises(ValueError) as excinfo:
        binding.install(path, {"events": events}, expected_calls=["root"])
    message = str(excinfo.value)
    assert "extra=['relu']" in message and "missing=[]" in message
    assert events == ["proxy-read-only", "targets-widened"]  # both mutations were attempted
    nothing_installed(binding, model)
    # The candidate's edit to the exposed targets dict persists (pre-existing
    # exposure, unchanged by this contract); the frozen declaration still
    # rejected the extra site regardless of that wider view.
    assert "fake" in binding.specs and sorted(binding.specs) == ["fake", "relu", "root"]
    binding.close()


def test_declaration_tuple_rejects_in_place_mutation(tmp_path):
    model, x, specs = module_closure()
    adapter = session_adapter(model)
    path = tmp_path / "candidate.py"
    path.write_text(APPEND_BUILD)
    binding = BindingSession(adapter, x, specs)
    # The candidate's own AttributeError propagates unchanged: original errors
    # and tracebacks are retained, never swallowed or rewritten.
    with pytest.raises(AttributeError):
        binding.install(path, {}, expected_calls=["root"])
    nothing_installed(binding, model)
    binding.close()


# -- valid module/project/functional and diagnostic passthrough -------------


def test_project_replacement_keeps_its_semantics_under_a_declaration(tmp_path):
    class State:
        pass

    original = lambda state: 4
    adapter = SimpleNamespace(models=lambda state: {}, run=original)
    specs = [{"id": "invoke", "kind": "project", "target": "project.invoke", "phase": "run"}]
    path = tmp_path / "candidate.py"
    path.write_text("def build(c):\n    parent = c['references']['invoke']\n"
                    "    return {'invoke': lambda state: parent(state) + 1}\n")
    binding = BindingSession(adapter, State(), specs, bundle_id="project")
    installed = binding.install(path, {}, expected_calls=["invoke"])
    assert installed == ["invoke"] and adapter.run is not original
    assert binding.invoke() == 5
    assert dict(binding.counts) == {"invoke": 1}
    binding.close()
    assert adapter.run is original


@pytest.mark.parametrize("backend", ["legacy", "scoped"])
def test_functional_replacement_works_on_both_backends(tmp_path, backend):
    model, x, specs = module_closure()
    expected = model(x).detach().clone()
    adapter = session_adapter(model)
    path = tmp_path / "candidate.py"
    path.write_text("def build(c):\n    parent = c['references']['relu']\n"
                    "    return {'relu': lambda value: parent(value)}\n")
    binding = BindingSession(adapter, x, specs, backend=backend, bundle_id="functional")
    installed = binding.install(path, {}, expected_calls=["relu"])
    assert installed == ["relu"]
    assert binding._mode is not None and not binding.scope_enabled  # unscoped site stays global
    torch.testing.assert_close(binding.invoke(), expected)
    assert dict(binding.counts) == {"relu": 1}
    binding.close()
    torch.testing.assert_close(adapter.run(x), expected)


def test_diagnostic_passthrough_follows_the_frozen_declared_sites(tmp_path):
    model, x, specs = module_closure()
    expected = model(x).detach().clone()
    adapter = session_adapter(model)
    path = tmp_path / "must-not-load.py"
    path.write_text("raise RuntimeError('candidate code must not run in passthrough')\n")
    binding = BindingSession(adapter, x, specs, bundle_id="pass")
    installed = binding.install(path, {}, diagnostic_passthrough=True,
                                expected_calls=["root"], passthrough_calls=["root"])
    assert installed == ["root"]  # not the wider closure, not the descendant
    assert binding._mode is None
    torch.testing.assert_close(binding.invoke(), expected)
    assert dict(binding.counts) == {"root": 1} and dict(binding.reference_calls) == {"root": 1}
    binding.close()
    torch.testing.assert_close(adapter.run(x), expected)
    # A declaration alone still governs the passthrough when calls are omitted.
    binding2 = BindingSession(adapter, x, specs, bundle_id="pass")
    assert binding2.install(path, {}, diagnostic_passthrough=True, expected_calls=[]) == []
    binding2.close()
    # Contradictory passthrough/declaration pairs are refused up front.
    binding3 = BindingSession(adapter, x, specs, bundle_id="pass")
    with pytest.raises(ValueError, match="differ from the frozen rank-local") as excinfo:
        binding3.install(path, {}, diagnostic_passthrough=True,
                         expected_calls=["root"], passthrough_calls=["relu"])
    message = str(excinfo.value)
    assert "declared=['root']" in message and "passthrough=['relu']" in message
    assert not binding3.restores and binding3._mode is None
    binding3.close()


# -- evaluator integration: the actual declaration reaches build ------------


class Model:
    def forward(self, value):
        return value + 1


class State:
    def __init__(self):
        self.model = Model()


EVALUATOR_VALID = '''def build(context):
    context['parameters']['records'].append(
        (list(context['replacement_calls']), sorted(context['replacement_targets'])))
    parent = context['references']['invoke']
    return {'invoke': lambda actual: parent(actual)}
'''

EVALUATOR_WRONG_MAPPING = '''def build(context):
    resources = context['resources']
    events = context['parameters']['events']
    name = context['parameters']['name']
    path = context['parameters']['root'] / (name + '-owned.txt')
    path.write_text('owned')
    def release():
        events.append(('close:' + name, path.exists()))
        path.unlink()
    resources.register(release, label='owned-' + name)
    parent = context['references']['invoke']
    RETURNED
'''

EVALUATOR_BROKEN_CLEANUP = '''def build(context):
    resources = context['resources']
    events = context['parameters']['events']
    name = context['parameters']['name']
    def release():
        events.append(('broken:' + name, True))
        raise RuntimeError('owned cleanup failed: ' + name)
    resources.register(release, label='broken-' + name)
    return {}
'''


def worker_context(tmp_path, monkeypatch, candidate, *, returned=None, reference=(4, 4)):
    """Real evaluator entry with a rank-local declaration in the frozen bundle.

    ``returned`` substitutes the RETURNED line of the wrong-mapping candidate.
    """
    refs, events, records = [], [], []

    def prepare(context, request):
        state = State()
        refs.append(weakref.ref(state))
        return state

    def run(state):
        events.append("run")
        return state.model.forward(3)

    adapter = SimpleNamespace(prepare=prepare, run=run, reset=lambda state: None,
        models=lambda state: {"model": state.model}, observe=lambda state, result: result,
        metrics=lambda state, result, elapsed: {"time_ms": elapsed})
    monkeypatch.setattr(evaluation, "load_adapter", lambda path: adapter)
    from kernel_optimizer.project import reference_store
    monkeypatch.setattr(reference_store, "load_reference", lambda path: list(reference))
    path = tmp_path / "candidate.py"
    path.write_text(candidate.replace("    RETURNED", "    " + returned) if returned else candidate)
    specs = [{"id": "invoke", "kind": "project", "target": "project.invoke", "phase": "run"},
             {"id": "helper", "kind": "project", "target": "project.invoke", "phase": "run"}]
    request = {"quality": {"atol": 0, "rtol": 0}, "objective": {"name": "time_ms"},
               "continuous_steps": 2, "warmup": 2, "repeats": 3, "measurement_lifetime": "invocation"}
    context = {"device": "cpu", "rank": 0, "world_size": 1, "output": str(tmp_path),
               "parameters": {"adapter": str(tmp_path / "adapter.py"), "request": request,
                              "action": "evaluate",
                              "bundles": [{"id": "declared", "file": str(path),
                                           "parameters": {"events": events, "records": records,
                                                          "root": tmp_path, "name": "declared"},
                                           "expected_calls": ["invoke"],
                                           "expected_calls_by_rank": {"0": ["invoke"]},
                                           "specs": specs}]}}
    return context, adapter, refs, events, records


def chain_texts(error):
    texts, seen, current = [], set(), error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        texts.append(f"{type(current).__name__}: {current}")
        current = current.__cause__ or current.__context__
    return texts


def test_evaluator_declaration_reaches_build_and_governs_installation(tmp_path, monkeypatch):
    import gc
    context, adapter, refs, events, records = worker_context(tmp_path, monkeypatch, EVALUATOR_VALID)
    original = adapter.run
    was_enabled = gc.isenabled()
    gc.disable()  # refcount release evidence only, no forced finalizers
    try:
        result = evaluation.worker_entry(context)
        assert result["valid"] and len(result["samples"]) == 3
        assert refs[0]() is None  # adapter state released after the unwind
    finally:
        if was_enabled:
            gc.enable()
    assert records == [(["invoke"], ["invoke"])]  # the bundle's rank declaration reached build
    assert result["coverage"]["declared"]["required"] == ["invoke"]
    assert result["coverage"]["declared"]["counts"] == {"invoke": 2}
    assert adapter.run is original
    assert refs[0]() is None


@pytest.mark.parametrize("returned,fragment", [
    ("return {}", "missing=['invoke']"),
    ("return {'invoke': parent, 'helper': context['references']['helper']}", "extra=['helper']"),
])
def test_wrong_mapping_fails_in_the_evaluator_before_installation(tmp_path, monkeypatch, returned, fragment):
    context, adapter, refs, events, records = worker_context(tmp_path, monkeypatch,
                                                             EVALUATOR_WRONG_MAPPING, returned=returned)
    original = adapter.run
    with pytest.raises(ValueError, match="does not match the frozen rank-local") as excinfo:
        evaluation.worker_entry(context)
    assert fragment in str(excinfo.value)
    closes = [event for event in events if isinstance(event, tuple) and event[0].startswith("close:")]
    assert closes == [("close:declared", True)]  # owned resource unwound exactly once
    assert not (tmp_path / "declared-owned.txt").exists()
    assert adapter.run is original


def test_simultaneous_cleanup_failure_does_not_hide_the_primary_error(tmp_path, monkeypatch):
    context, adapter, refs, events, records = worker_context(tmp_path, monkeypatch,
                                                             EVALUATOR_BROKEN_CLEANUP)
    original = adapter.run
    with pytest.raises(ResourceCleanupError) as excinfo:
        evaluation.worker_entry(context)
    error = excinfo.value
    assert isinstance(error.primary_failure, ValueError)  # the mapping failure stays primary
    assert error.__cause__ is error.primary_failure
    assert "does not match the frozen rank-local" in str(error.primary_failure)
    assert [label for label, _ in error.failures] == ["broken-declared"]
    texts = " || ".join(chain_texts(error))
    assert "owned cleanup failed: declared" in texts  # the cleanup failure stays visible too
    broken = [event for event in events if isinstance(event, tuple) and event[0].startswith("broken:")]
    assert broken == [("broken:declared", True)]  # cleanup attempted exactly once
    assert adapter.run is original


# -- one real CPU LocalExecutor worker run ---------------------------------


def executor_entry(tmp_path):
    entry = tmp_path / "entry.py"
    entry.write_text('''
from pathlib import Path
import json
import torch
from kernel_optimizer.project.evaluation import worker_entry
from kernel_optimizer.project.discovery import tensor_description

def run(context):
    mode = context["parameters"]["mode"]
    root = Path(context["output"])
    adapter = root / "adapter.py"
    adapter.write_text(
        "import torch\\n"
        "def prepare(c, r): return {'x': torch.tensor([1., 2.]), 'm': torch.nn.ReLU()}\\n"
        "def reset(s): pass\\n"
        "def run(s): return s['m'](s['x'])\\n"
        "def observe(s, r): return r\\n"
        "def metrics(s, r, t): return {'latency_ms': t}\\n"
        "def models(s): return {'model': s['m']}\\n")
    request = {"quality": {"atol": 0, "rtol": 0}, "objective": {"name": "latency_ms"},
               "warmup": 1, "repeats": 3, "continuous_steps": 2}
    context["parameters"] = {"adapter": str(adapter), "request": request, "action": "controls"}
    controls = worker_entry(context)
    (root / "controls-result.json").write_text(json.dumps(controls))
    assert controls["valid"]  # ordinary original controls first
    signature = {"args": tensor_description((torch.tensor([1., 2.]),)), "kwargs": {}}
    specs = [{"id": "mod", "kind": "module", "target": "model", "phase": "run",
              "signatures": [signature]},
             {"id": "invoke", "kind": "project", "target": "project.invoke", "phase": "run"}]
    candidate = root / "candidate.py"
    if mode == "unknown":
        candidate.write_text("from pathlib import Path\\n"
                             "Path(%r).write_text('imported')\\n"
                             "def build(c): return {}\\n" % str(root / "candidate-imported.txt"))
    elif mode == "invalid":
        candidate.write_text("def build(c):\\n"
                             "    return {'mod': c['references']['mod'],\\n"
                             "            'invoke': c['references']['invoke']}\\n")
    else:
        candidate.write_text("import json\\n"
                             "from pathlib import Path\\n"
                             "def build(c):\\n"
                             "    (Path(c['parameters']['output']) / 'candidate-context.json').write_text(json.dumps(list(c['replacement_calls'])))\\n"
                             "    return {ident: c['references'][ident] for ident in c['replacement_calls']}\\n")
    declared = ["mod", "unknown-site"] if mode == "unknown" else ["mod"]
    context["parameters"] = {"adapter": str(adapter), "request": request, "action": "evaluate",
        "bundles": [{"id": "declared-bundle", "file": str(candidate),
                     "parameters": {"output": str(root)},
                     "expected_calls": declared, "expected_calls_by_rank": {"0": declared},
                     "specs": specs}]}
    result = worker_entry(context)
    (root / "evaluation-result.json").write_text(json.dumps(result))
    assert result["valid"]
    assert result["coverage"]["declared-bundle"]["required"] == ["mod"]
    assert result["coverage"]["declared-bundle"]["counts"] == {"mod": 2}
    return {"mode": mode, "counts": result["coverage"]["declared-bundle"]["counts"]}
''')
    return entry


def run_local(tmp_path, mode):
    output = tmp_path / ("run-" + mode)
    receipt = LocalExecutor().run(ExecutionRequest(
        entry=executor_entry(tmp_path), cwd=tmp_path, output=output,
        lease_dir=tmp_path / "leases", worker_timeout_s=120, parameters={"mode": mode}))
    return output, receipt


def test_real_cpu_worker_accepts_a_valid_declared_mapping(tmp_path):
    output, receipt = run_local(tmp_path, "valid")
    assert receipt["status"] == "passed", receipt
    rank = receipt["ranks"][0]
    assert rank["status"] == "passed" and rank["result"]["mode"] == "valid"
    assert rank["result"]["counts"] == {"mod": 2}
    # The worker request, raw rank record, receipt, logs and candidate view of
    # the declaration are all retained for review.
    assert json.loads((output / "request.json").read_text())["parameters"]["mode"] == "valid"
    assert json.loads((output / "rank-0.json").read_text())["status"] == "passed"
    assert (output / "rank-0.log").is_file() and (output / "receipt.json").is_file()
    assert json.loads((output / "candidate-context.json").read_text()) == ["mod"]


def test_real_cpu_worker_rejects_an_invalid_declared_mapping(tmp_path):
    output, receipt = run_local(tmp_path, "invalid")
    assert receipt["status"] == "failed" and receipt["failure"] == "rank_failed"
    record = json.loads((output / "rank-0.json").read_text())
    assert record["status"] == "failed" and record["error_type"] == "ValueError"
    error = record["error"]
    assert "bundle 'declared-bundle' rank 0" in error
    assert "missing=[]" in error and "extra=['invoke']" in error  # complete deterministic IDs
    assert record["traceback"]
    assert (output / "rank-0.log").is_file() and (output / "request.json").is_file()
    assert not (output / "candidate-context.json").exists()  # mapping never installed anything


def test_real_cpu_worker_rejects_unknown_declaration_without_candidate_import(tmp_path):
    output, receipt = run_local(tmp_path, "unknown")
    assert receipt["status"] == "failed" and receipt["worker_pids_reaped"]
    raw = json.loads((output / "rank-0.json").read_text())
    assert raw["error_type"] == "ValueError" and raw["traceback"]
    assert "unknown=['unknown-site']" in raw["error"]
    assert "bundle 'declared-bundle' rank 0" in raw["error"]
    assert json.loads((output / "controls-result.json").read_text())["valid"]
    assert not (output / "candidate-imported.txt").exists()
    assert not (output / "evaluation-result.json").exists()


# -- same-agent contract delivery (controlled provider doubles) ------------


def controlled_agents(tmp_path, *, flag):
    """The real ProjectAgents delivery boundary with a controlled provider double.

    The Client below fabricates a provider response; it is not a real GLM
    optimization, and no token, time or communication benefit is measured.
    """
    from kernel_optimizer.project.agents import ProjectAgents
    from kernel_optimizer.store.run_store import RunStore
    config = AppConfig()
    config.opencode.launch_cwd = str(tmp_path)
    config.project_defaults.candidate_target_contract = flag
    prompts = []
    counter = iter(range(20))

    class Client:
        def create_session(self, directory, title):
            return "session-%d" % next(counter)

        def prompt(self, session, prompt, *, directory, **kwargs):
            prompts.append(prompt)
            (directory / "candidate.py").write_text("def build(context):\n    return {}\n",
                                                    encoding="utf-8")
            (directory / "selection.json").write_text("{}", encoding="utf-8")
            return SimpleNamespace(error=None, message_id="m%d" % next(counter))

        def collect_usage(self, session, directory):
            return {}

    store = RunStore.create(tmp_path, "run", {})
    agents = ProjectAgents(SimpleNamespace(cfg=config, client=Client()), store)
    return agents, prompts


def test_flag_defaults_off_and_only_accepts_real_keys():
    assert AppConfig().project_defaults.candidate_target_contract is False
    enabled = load_config(overrides=["project_defaults.candidate_target_contract=true"])
    assert enabled.project_defaults.candidate_target_contract is True
    with pytest.raises(ValidationError):  # a typo is still an error, not a silent default
        load_config(overrides=["project_defaults.candidate_target_contrct=true"])


def test_disabled_flag_adds_no_input_and_no_prompt_text(tmp_path):
    agents, prompts = controlled_agents(tmp_path, flag=False)
    for role in ("candidate", "optimizer"):
        sandbox, receipt = agents.generate(role, {"facts.txt": "source facts"},
                                           "Write candidate.py", ("candidate.py",))
        assert receipt["contract_repairs"] == 0
        assert not (sandbox / "inputs" / "candidate-target-contract.md").exists()
        assert (sandbox / "inputs" / "candidate-resource-contract.md").exists()  # unchanged old set
    assert not any("candidate-target-contract" in prompt for prompt in prompts)
    assert not any("replacement_calls" in prompt for prompt in prompts)


def test_enabled_flag_delivers_the_contract_to_the_same_sessions(tmp_path):
    agents, prompts = controlled_agents(tmp_path, flag=True)
    for index, role in enumerate(("candidate", "optimizer")):
        sandbox, receipt = agents.generate(role, {"facts.txt": "source facts"},
                                           "Write candidate.py", ("candidate.py",))
        assert receipt["role"] == role and receipt["contract_repairs"] == 0
        assert (sandbox / "inputs" / "candidate-target-contract.md").read_bytes() \
            == CONTRACT.read_bytes()
        assert "candidate-target-contract.md" in prompts[index]
        assert "replacement_calls" in prompts[index]
        # The pre-existing contracts stay byte-for-byte alongside the new one.
        assert (sandbox / "inputs" / "binding-contract.md").read_bytes() == BINDING_CONTRACT.read_bytes()
        assert (sandbox / "inputs" / "candidate-resource-contract.md").read_bytes() \
            == RESOURCE_CONTRACT.read_bytes()
    sandbox, _ = agents.generate("selection", {"facts.txt": "facts"},
                                 "Write selection.json", ("selection.json",))
    assert not (sandbox / "inputs" / "candidate-target-contract.md").exists()
    assert (sandbox / "inputs" / "binding-contract.md").exists()  # selection keeps its own contract
    assert not any("candidate-target-contract" in prompt for prompt in prompts[2:])


def test_contract_enters_immutable_snapshots_and_replay_uses_the_captured_prompt(tmp_path):
    agents, prompts = controlled_agents(tmp_path, flag=True)
    sandbox, receipt = agents.generate("candidate", {"facts.txt": "source facts"},
                                       "Write candidate.py", ("candidate.py",))
    snapshot = Path(receipt["generation_snapshots"][0])
    saved, _, files = load(snapshot)
    contract = CONTRACT.read_bytes()
    assert files["inputs/candidate-target-contract.md"] == contract
    assert saved["files"]["inputs/candidate-target-contract.md"]["sha256"] \
        == hashlib.sha256(contract).hexdigest()
    replay_root, replay_receipt = agents.replay_snapshot(snapshot)
    assert (replay_root / "inputs" / "candidate-target-contract.md").read_bytes() == contract
    assert prompts[0] == prompts[1]  # exact captured prompt, not today's annotation
    _, _, replay_files = load(Path(replay_receipt["generation_snapshots"][0]))
    assert replay_files["inputs/candidate-target-contract.md"] == contract


def test_replaying_an_old_snapshot_never_gains_the_new_contract(tmp_path):
    from kernel_optimizer.project.generation_snapshot import capture
    agents, prompts = controlled_agents(tmp_path, flag=True)  # the flag is on TODAY
    sb = agents.sandboxes.create("candidate-old")
    sb.write_input("inputs/facts.txt", "facts only")
    snapshot = capture(agents.store, sb.root, role="candidate", session="old-session",
                       prompt="Write candidate.py.", outputs=("candidate.py",),
                       config=agents.runtime.cfg, fresh=True)
    replay_root, receipt = agents.replay_snapshot(snapshot)
    assert (replay_root / "inputs" / "facts.txt").read_text() == "facts only"
    assert not (replay_root / "inputs" / "candidate-target-contract.md").exists()
    assert not (replay_root / "inputs" / "candidate-resource-contract.md").exists()
    assert not any("candidate-target-contract" in prompt for prompt in prompts)
