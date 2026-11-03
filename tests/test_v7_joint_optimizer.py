"""Joint optimization mode: one optimizer generation, dynamic-scope leased checks.

These are CPU orchestration tests at the public config/ProjectSearch/generation/
artifact/check/recovery boundaries, with controlled provider and worker responses.
They prove orchestration, byte preservation and endpoint order only; they are not
GPU, timing or performance evidence.
"""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from kernel_optimizer.config import AppConfig, load_config
from kernel_optimizer.project import joint_optimizer, optimizer_check, recovery
from kernel_optimizer.project.evidence_view import role_inputs
from kernel_optimizer.project.prompt_versions import load_prompt
from kernel_optimizer.project.search import ProjectSearch
from kernel_optimizer.store.run_store import RunStore

CODE = "def build(context):\n    return {'call-a': context['references']['call-a']}\n"
SELECTION = {"scope": "joint", "groups": ["g0"], "affected_calls": ["call-a"],
             "rationale": "communication and computation restructured together",
             "hypothesis": "one boundary removes exposed synchronization"}
PROPOSAL = {"implementation": "composite", "replacement_calls": ["call-a"],
            "rationale": "joint boundary", "setup_work": "none", "quality_risks": [],
            "parameter_space": {}}


def make_discovery():
    return {"revision": "parent", "plan": "plan-1", "registry": "registry-1",
            "groups": [{"id": "g0", "calls": ["call-a"], "semantics": "add", "kind": "functional",
                        "invocations": 2, "diagnostic_cuda_us": 5, "ranks": [0],
                        "targets": ["torch.add"], "phases": ["run"]}],
            "calls": [{"id": "call-a", "phase": "run", "kind": "functional", "target": "torch.add",
                       "parents": [], "semantics": "add", "signatures": [], "attributes": {},
                       "ranks": [0], "count": 2}],
            "coverage": [], "communication": {}, "call_resources": {},
            "unknown_dependencies": []}


def make_search(tmp_path, config):
    from kernel_optimizer.models.contract_common import FileRef
    from kernel_optimizer.models.objective import AggregationSpec, ObjectiveSpec, RequiredMetric
    from kernel_optimizer.models.project import (
        CallSite, ExecutionPlan, GroupRegistry, GroupSpec, ProjectContract, ProjectRevision,
    )
    from kernel_optimizer.project.request import ProjectRequest
    adapter = b"# original adapter"
    store = RunStore.create(tmp_path, "runstore", {})
    adapter_ref = store.put_artifact(adapter, "opop_adapter.py")
    parent = ProjectRevision(id="parent", parent_id=None, anchor_id="anchor", contract_ref="contract-1",
                             plan_ref="plan-1", registry_ref="registry-1",
                             files=(FileRef(path="opop_adapter.py", content_ref=adapter_ref,
                                            sha256=hashlib.sha256(adapter).hexdigest()),))
    contract = ProjectContract(id="contract-1", goal="train",
        objective=ObjectiveSpec(name="latency_ms", unit="ms", direction="minimize",
            required_metrics=(RequiredMetric(name="latency_ms", unit="ms"),),
            aggregation=AggregationSpec(kind="sum")),
        workload={"batch": 1}, quality={"atol": 0}, completion="run", invariants=("inv-1",),
        state_protocol="run", world_size=1)
    registry = GroupRegistry(id="registry-1", plan_id="plan-1",
                             groups=(GroupSpec(id="g0", calls=("call-a",), semantics="add"),))
    plan = ExecutionPlan(id="plan-1",
                         calls=(CallSite(id="call-a", phase="run", kind="functional", target="torch.add"),))
    models = {ProjectContract: contract, GroupRegistry: registry, ExecutionPlan: plan}

    class Revisions:
        def current(self):
            return parent

        def load(self, ref, model):
            assert ref in {"contract-1", "registry-1", "plan-1"}
            return models[model]

        def bundle(self, ident):
            raise AssertionError(f"no installed bundle expected, got {ident}")

    search = ProjectSearch.__new__(ProjectSearch)
    search.config, search.output, search.store, search.revisions = config, tmp_path, store, Revisions()
    search.request = ProjectRequest(source_root=tmp_path, entry="train.py", files=["train.py"],
        goal="train", objective={"name": "latency_ms", "direction": "minimize"}, workload={"batch": 1},
        quality={"atol": 0, "rtol": 0}, devices=["0"], lease_dir=tmp_path / "leases")
    search.prepared = {"revision": "parent", "evaluation": {"ranks": [
        {"rank": 0, "result": {"metrics": {"latency_ms": 12.0}}}]}}
    (tmp_path / "request.json").write_text(search.request.model_dump_json(indent=2), encoding="utf-8")
    (tmp_path / "discovery.json").write_text(json.dumps(make_discovery()), encoding="utf-8")
    return search, parent


def install_controlled_generation(monkeypatch, tmp_path, log, outputs):
    """One real generation boundary with a controlled provider API response."""
    from contextlib import nullcontext

    class Agent:
        def __init__(self, runtime, store):
            pass

        def generate(self, role, inputs, instructions, outputs_spec, feedback=None, validator=None):
            directory = tmp_path / f"generated-{len(log)}"
            directory.mkdir()
            for name, content in inputs.items():
                target = directory / "inputs" / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(content if isinstance(content, str) else content.decode())
            (directory / "selection.json").write_text(json.dumps(outputs["selection"]), encoding="utf-8")
            (directory / "candidate.py").write_text(outputs["code"], encoding="utf-8")
            (directory / "proposal.json").write_text(json.dumps(outputs["proposal"]), encoding="utf-8")
            session = "controlled-session-%d" % len(log)
            log.append({"role": role, "outputs": tuple(outputs_spec), "prompt": instructions,
                        "feedback": feedback, "inputs": dict(inputs), "sandbox": str(directory),
                        "session": session})
            if validator:
                validator(directory)
            return directory, {"role": role, "session": session, "generations": 1}

    monkeypatch.setattr(joint_optimizer, "Runtime", lambda *a, **k: nullcontext(None))
    monkeypatch.setattr(joint_optimizer, "ProjectAgents", Agent)


def joint_config():
    return load_config(overrides=["project_defaults.optimization_mode=joint"])


# -- configuration and dispatch -------------------------------------------


def test_default_is_staged_and_unknown_mode_is_rejected():
    assert AppConfig().project_defaults.optimization_mode == "staged"
    assert load_config(overrides=["project_defaults.optimization_mode=staged"]).project_defaults.optimization_mode == "staged"
    with pytest.raises(ValidationError):
        load_config(overrides=["project_defaults.optimization_mode=both"])


def test_staged_default_and_explicit_staged_keep_the_ordinary_dispatch(tmp_path, monkeypatch):
    captured = []
    monkeypatch.setattr(ProjectSearch, "_trial", lambda self, **kw: captured.append(kw))
    joint_calls = []
    install_controlled_generation(monkeypatch, tmp_path, joint_calls, {})
    for index, config in enumerate((AppConfig(), load_config(overrides=["project_defaults.optimization_mode=staged"]))):
        search, _ = make_search(tmp_path / f"staged-{index}", config)
        search.trial(selection_strategy="local_time")
        assert captured[-1]["selection_strategy"] == "local_time"
    assert not joint_calls


def test_joint_mode_rejects_the_deterministic_local_time_control_explicitly(tmp_path, monkeypatch):
    search, _ = make_search(tmp_path, joint_config())
    log = []
    install_controlled_generation(monkeypatch, tmp_path, log, {
        "selection": SELECTION, "code": CODE, "proposal": PROPOSAL})
    with pytest.raises(ValueError, match="local_time"):
        search.trial(selection_strategy="local_time")
    with pytest.raises(ValueError, match="selection policy"):
        search.trial(selection_strategy="unknown-control")
    assert not log
    # The deterministic experiment control itself stays available in staged mode.
    captured = []
    monkeypatch.setattr(ProjectSearch, "_trial", lambda self, **kw: captured.append(kw))
    search.config = AppConfig()
    search.trial(selection_strategy="local_time")
    assert captured[-1]["selection_strategy"] == "local_time"


def test_optimizer_prompt_is_versioned_and_legacy_prompts_stay_available():
    config = AppConfig()
    text = load_prompt(config, "optimizer")
    assert "selection.json, candidate.py and proposal.json" in text
    assert "falsifiable" in text and "legitimate outcomes" in text
    assert load_prompt(load_config(overrides=[
        "project_defaults.prompt_versions.optimizer=v7_joint"]), "optimizer") == text
    config.project_defaults.prompt_versions["optimizer"] = "v6"
    with pytest.raises(ValueError, match="[Pp]rompt version"):
        load_prompt(config, "optimizer")
    # Legacy role defaults are untouched by the new role.
    for role in ("selection", "candidate"):
        assert "optimizer-check.json" not in load_prompt(AppConfig(), role)


def test_optimizer_role_receives_the_structured_or_raw_evidence_policy():
    inputs = {"request.json": b'{"frozen": true}', "adapter.py": b"adapter",
              "communication-ownership.json": '{"buckets": [1]}',
              "resources.json": json.dumps({"communication": {"ranks": [1]}, "coverage": []}),
              "observations.json": json.dumps({"ranks": [{"collectives": [1]}]})}
    structured, feedback = role_inputs(AppConfig(), "optimizer", inputs, None)
    assert structured is inputs and feedback is None
    raw, _ = role_inputs(load_config(overrides=["project_defaults.communication_evidence=raw"]),
                         "optimizer", inputs, None)
    assert "communication-ownership.json" not in raw
    assert json.loads(raw["resources.json"])["coverage"] == []
    assert "communication" not in json.loads(raw["resources.json"])
    assert json.loads(raw["observations.json"]) == {"status": "withheld", "evidence_view": "raw"}
    assert raw["request.json"] == inputs["request.json"] and raw["adapter.py"] == inputs["adapter.py"]


def test_optimizer_generation_receives_worker_environment_and_binding_contract(tmp_path):
    from kernel_optimizer.project.agents import ProjectAgents
    config = AppConfig()
    config.opencode.launch_cwd = str(tmp_path)
    counter = iter(range(10))

    class Client:
        def create_session(self, directory, title):
            return "session-opt"

        def prompt(self, session, prompt, *, directory, **kwargs):
            (directory / "selection.json").write_text(json.dumps(SELECTION), encoding="utf-8")
            (directory / "candidate.py").write_text(CODE, encoding="utf-8")
            (directory / "proposal.json").write_text(json.dumps(PROPOSAL), encoding="utf-8")
            return SimpleNamespace(error=None, message_id="m%d" % next(counter))

        def collect_usage(self, session, directory):
            return {}

    store = RunStore.create(tmp_path, "run", {})
    agents = ProjectAgents(SimpleNamespace(cfg=config, client=Client()), store)
    sandbox, receipt = agents.generate("optimizer", {"facts.txt": "source facts"},
        "Write the three files.", ("selection.json", "candidate.py", "proposal.json"))
    assert receipt["role"] == "optimizer" and receipt["contract_repairs"] == 0
    environment = json.loads((sandbox / "inputs" / "worker-environment.json").read_text())
    assert environment["framework_import_root"].endswith("src")
    contract = Path(joint_optimizer.__file__).with_name("binding_contract.md")
    assert (sandbox / "inputs" / "binding-contract.md").read_bytes() == contract.read_bytes()


# -- the joint trial ------------------------------------------------------


@pytest.fixture
def joint_harness(tmp_path, monkeypatch):
    search, parent = make_search(tmp_path, joint_config())
    evaluated = []
    search._evaluate_generated = lambda bundle, metadata, discovery: evaluated.append(
        (bundle, metadata, discovery)) or {"trial": metadata["trial"], "status": "captured"}
    log = []
    outputs = {"selection": SELECTION, "code": CODE, "proposal": PROPOSAL}

    def run_trial(override_outputs=None):
        install_controlled_generation(monkeypatch, tmp_path, log, override_outputs or outputs)
        before = len(evaluated)
        result = search.trial()
        return result, log, evaluated[before:]

    return SimpleNamespace(search=search, parent=parent, run=run_trial, log=log,
                           evaluated=evaluated, store=search.store)


def test_joint_trial_is_exactly_one_generation_with_the_shared_evaluation_entry(joint_harness):
    result, log, evaluated = joint_harness.run()
    assert len(log) == 1 and len(evaluated) == 1
    call = log[0]
    assert call["role"] == "optimizer"
    assert call["outputs"] == ("selection.json", "candidate.py", "proposal.json")
    assert call["prompt"] == load_prompt(joint_config(), "optimizer")
    inputs = call["inputs"]
    # Ordinary evidence/source/contracts reach the single session unchanged.
    assert inputs["adapter.py"] == b"# original adapter"
    assert "selection.schema.json" in inputs and "proposal.schema.json" in inputs
    assert "parameter-space.schema.json" in inputs and "groups.json" in inputs and "calls.json" in inputs
    assert json.loads(inputs["project.json"])["current_revision"] == "parent"
    assert json.loads(inputs["search.json"])["optimization_mode"] == "joint"
    assert json.loads(inputs["search.json"])["eligible_groups"] == ["g0"]
    advertised = json.loads(inputs["optimizer-check.json"])
    assert advertised["command"][-2:] == ["--candidate", "."]
    context = json.loads(Path(advertised["command"][-3]).read_text())
    assert context["parent"] == "parent"
    assert context["allowed_scopes"] == ["group", "joint", "region", "execution_plan"]
    assert context["eligible_groups"] == ["g0"]
    assert context["request_sha256"] == hashlib.sha256(
        (joint_harness.search.output / "request.json").read_bytes()).hexdigest()
    assert context["discovery_sha256"] == hashlib.sha256(
        (joint_harness.search.output / "discovery.json").read_bytes()).hexdigest()
    # Same final evaluation entry as staged trials, on exactly one generation.
    bundle, metadata, discovery = evaluated[0]
    assert bundle.parent_revision == "parent"
    assert bundle.groups == ("g0",) and bundle.calls == ("call-a",)
    assert metadata["generations"] == 1
    assert metadata["optimizer_agent"]["session"] == call["session"]
    assert "selection_agent" not in metadata and "candidate_agent" not in metadata
    assert metadata["experiment_policy"]["optimization_mode"] == "joint"
    saved = json.loads((joint_harness.search.output / "trials" / metadata["trial"] / "generated.json").read_text())
    assert saved["generations"] == 1 and saved["optimizer_agent"]["role"] == "optimizer"
    assert saved["bundle"]["id"] == bundle.id
    assert joint_harness.store.get_artifact(saved["bundle"]["edits"][0]["content_ref"]) == CODE.encode()
    assert discovery["revision"] == "parent"


def test_joint_trials_record_distinct_saved_attempt_identities(joint_harness):
    _, _, first = joint_harness.run()
    _, _, second = joint_harness.run(override_outputs={
        "selection": SELECTION, "code": CODE + "# second distinct implementation\n", "proposal": PROPOSAL})
    bundle_first, bundle_second = first[0][0], second[0][0]
    assert bundle_first.id != bundle_second.id
    assert bundle_first.edits[0].content_ref != bundle_second.edits[0].content_ref
    assert joint_harness.store.get_artifact(bundle_second.edits[0].content_ref).endswith(
        b"second distinct implementation\n")
    root = joint_harness.search.output / "trials"
    saved = {row["bundle"]["id"]: row for row in
             (json.loads((path / "generated.json").read_text()) for path in root.iterdir())}
    assert set(saved) == {bundle_first.id, bundle_second.id}
    assert saved[bundle_second.id]["bundle"]["edits"][0]["content_ref"] == bundle_second.edits[0].content_ref


def test_joint_generation_validates_the_dynamic_selection_before_execution(tmp_path, monkeypatch):
    search, _ = make_search(tmp_path, joint_config())
    search._evaluate_generated = lambda *a: pytest.fail("invalid outputs must never reach evaluation")
    log = []
    install_controlled_generation(monkeypatch, tmp_path, log, {
        "selection": {**SELECTION, "groups": ["g0", "not-a-group"]}, "code": CODE, "proposal": PROPOSAL})
    with pytest.raises(ValueError, match="eligible groups"):
        search.trial()
    install_controlled_generation(monkeypatch, tmp_path, log, {
        "selection": {**SELECTION, "scope": "execution_plan", "affected_calls": ["call-a"]},
        "code": CODE, "proposal": {**PROPOSAL, "replacement_calls": ["call-z"]}})
    with pytest.raises(ValueError, match="effect closure"):
        search.trial()


# -- the public optimizer check ------------------------------------------


def endpoint(value, *, tail=None, valid=True, status="passed"):
    samples = [{"latency_ms": value - 0.1}, {"latency_ms": value}, {"latency_ms": value + 0.1}]
    if tail is not None:
        samples.append({"latency_ms": tail})
    return {"status": status, "failure": None if status == "passed" else "rank_failed",
            "wall_s": 3.0, "lease_wait_s": 0.1,
            "ranks": [{"rank": 0, "status": status, "exit_code": 0 if status == "passed" else 1,
                       "result": {"valid": valid, "metrics": {"latency_ms": value} if valid else {},
                                  "checks": [{"passed": valid}], "samples": samples}}]}


@pytest.fixture
def check_harness(tmp_path, monkeypatch):
    from kernel_optimizer.project import search as search_module
    output = tmp_path / "run"
    output.mkdir()
    (output / "request.json").write_text('{"frozen": true}', encoding="utf-8")
    (output / "discovery.json").write_text(json.dumps(make_discovery()), encoding="utf-8")
    (output / "prepared.json").write_text(json.dumps({"status": "prepared",
        "evaluation": endpoint(12.0)}), encoding="utf-8")
    generated = tmp_path / "sandbox"
    generated.mkdir()
    for name, payload in (("selection.json", json.dumps(SELECTION)), ("candidate.py", CODE),
                          ("proposal.json", json.dumps(PROPOSAL))):
        (generated / name).write_text(payload, encoding="utf-8")
    parent = SimpleNamespace(id="parent", bundles=())
    state = {"runs_by_role": {}, "quality_run": None, "calls": [], "events": []}

    class Revisions:
        def current(self):
            return parent

        def stage(self, bundle):
            state["calls"].append(("stage", bundle))
            return SimpleNamespace(id="staged-revision")

        def bundle(self, ident):
            raise AssertionError(f"no installed bundle expected, got {ident}")

    class Search:
        def __init__(self, config, path):
            assert path == output
            self.output = output
            self.revisions = Revisions()
            self.request = SimpleNamespace(objective={"name": "latency_ms", "direction": "minimize"})
            self.store = SimpleNamespace(append=lambda *a: state["events"].append(a))

        def bundle_from_outputs(self, directory, selection, selected_parent, discovery, ident):
            state["calls"].append(("bundle", ident))
            assert (directory / "candidate.py").read_bytes() == (generated / "candidate.py").read_bytes()
            assert (directory / "selection.json").read_bytes() == (generated / "selection.json").read_bytes()
            assert selected_parent is parent and discovery["revision"] == parent.id
            return SimpleNamespace(model_copy=lambda update: SimpleNamespace(
                id="bundle", parent_revision=parent.id, parameters=update.get("parameters", {}))), None

        def execute(self, revision, name, action):
            assert action == "evaluate"
            state["calls"].append(("execute", name, revision.id))
            if "-pair-" in name:
                return state["runs_by_role"][name.rsplit("-", 1)[1]]
            return state["quality_run"]

    monkeypatch.setattr(search_module, "ProjectSearch", Search)
    advertised = json.loads(optimizer_check.capability(
        Search(None, output), parent, ("joint", "region"), ["g0"], output / "trials" / "joint-1"))
    context = Path(advertised["command"][-3])

    def run_check(mode="quality", *, runs_by_role=None, quality_run=None, files=None):
        # Every invocation starts from the optimizer's freshly saved defaults;
        # a files entry replaces exactly one artifact for that attempt.
        for name, payload in (("selection.json", json.dumps(SELECTION)), ("candidate.py", CODE),
                              ("proposal.json", json.dumps(PROPOSAL))):
            (generated / name).write_text(payload, encoding="utf-8")
        state["runs_by_role"] = runs_by_role or {}
        state["quality_run"] = quality_run
        if files:
            for name, payload in files.items():
                (generated / name).write_text(payload, encoding="utf-8")
        result = optimizer_check.check(context, generated, {}, mode)
        return SimpleNamespace(result=result, calls=state["calls"], events=state["events"],
                               generated=generated, output=output)

    return run_check, state, generated, output, context, parent


def test_quality_mode_uses_the_leased_evaluate_endpoint_once(check_harness):
    run_check, _, _, output, _, _ = check_harness
    done = run_check("quality", quality_run=endpoint(9.0, tail=41.5))
    result = done.result
    executes = [c for c in done.calls if c[0] == "execute"]
    assert len(executes) == 1 and executes[0][1].startswith("jcheck-")
    assert result["mode"] == "quality" and result["status"] == "passed"
    assert result["quality_valid"] is True
    assert result["accepted"] is False and result["published"] is False and result["exploratory"] is True
    row = result["ranks"][0]
    assert [s["latency_ms"] for s in row["samples"]] == [8.9, 9.0, 9.1, 41.5]
    assert row["metrics"] == {"latency_ms": 9.0}
    assert result["artifacts"]["candidate.py"] == hashlib.sha256(CODE.encode()).hexdigest()
    assert result["current_unchanged"] is True
    assert [e[0] for e in done.events] == ["PROJECT_OPTIMIZER_CHECK_STARTED", "PROJECT_OPTIMIZER_CHECK_FINISHED"]
    assert not (output / "latest-feedback.json").exists()
    assert json.loads((output / "request.json").read_text()) == {"frozen": True}


def test_paired_mode_runs_ab_then_ba_against_the_same_parent_and_stays_exploratory(check_harness):
    run_check, state, _, output, _, _ = check_harness
    done = run_check("paired", runs_by_role={
        "parent": endpoint(10.0), "candidate": endpoint(8.0, tail=47.5)})
    result = done.result
    executes = [c for c in done.calls if c[0] == "execute"]
    assert [(name.rsplit("-pair-", 1)[1], revision) for _, name, revision in executes] == [
        ("0-parent", "parent"), ("0-candidate", "staged-revision"),
        ("1-candidate", "staged-revision"), ("1-parent", "parent")]
    assert result["mode"] == "paired" and result["endpoints_complete"] is True
    assert result["quality_valid"] is True
    assert [c[0] for c in state["calls"]].count("stage") == 1
    measurement = result["measurement"]
    assert measurement["valid"] is True and measurement["paired_gains"] == [2, 2]
    assert measurement["reference"] == 10 and measurement["objective"] == 8
    # A passing measured criterion is still never an acceptance or publication.
    assert result["accepted"] is False and result["published"] is False and result["exploratory"] is True
    assert result["current_unchanged"] is True
    assert [pair["order"] for pair in result["pairs"]] == [["parent", "candidate"], ["candidate", "parent"]]
    candidate_row = result["pairs"][0]["candidate"]["ranks"][0]
    assert candidate_row["samples"][-1]["latency_ms"] == 47.5
    parent_row = result["pairs"][1]["parent"]["ranks"][0]
    assert parent_row["metrics"] == {"latency_ms": 10.0}
    assert result["pairs"][0]["candidate"]["execution"] == {"failure": None, "wall_s": 3.0, "lease_wait_s": 0.1}
    persisted = json.loads(Path(result["result_path"]).read_text())
    assert persisted == {k: v for k, v in result.items() if k != "result_path"}
    assert not (output / "latest-feedback.json").exists()


def test_paired_mode_stops_on_the_first_failed_endpoint_and_keeps_partials(check_harness):
    run_check, _, _, output, _, _ = check_harness
    failed = endpoint(8.0, valid=False, status="failed")
    done = run_check("paired", runs_by_role={"parent": endpoint(10.0), "candidate": failed})
    result = done.result
    executes = [c for c in done.calls if c[0] == "execute"]
    assert len(executes) == 2 and executes[-1][1].endswith("-0-candidate")
    assert result["endpoints_complete"] is False and result["quality_valid"] is False
    assert result["failed_endpoint"] == {"pair": 0, "role": "candidate", "status": "failed"}
    assert result["measurement"]["reasons"] == ["paired_endpoint_failed"]
    assert result["measurement"]["objective"] is None
    assert result["accepted"] is False and result["published"] is False
    assert result["current_unchanged"] is True
    assert result["pairs"][0]["parent"]["ranks"][0]["metrics"] == {"latency_ms": 10.0}
    assert result["pairs"][0]["candidate"]["status"] == "failed"
    assert result["pairs"][0]["candidate"]["ranks"][0]["samples"] == failed["ranks"][0]["result"]["samples"]
    assert not (output / "latest-feedback.json").exists()


def test_unknown_check_mode_is_an_explicit_error(check_harness):
    run_check, _, generated, _, context, _ = check_harness
    with pytest.raises(ValueError, match="quality"):
        optimizer_check.check(context, generated, {}, "unpaired")


@pytest.mark.parametrize("worker_status", ["passed", "failed"])
def test_last_paired_endpoint_failure_is_not_a_success(check_harness, monkeypatch, worker_status):
    from kernel_optimizer.project import search as search_module
    run_check, state, _, _, _, _ = check_harness
    execute = search_module.ProjectSearch.execute
    calls = []
    failed = endpoint(10.0, valid=False, status=worker_status)

    def last_failure(self, revision, name, action):
        run = execute(self, revision, name, action)
        calls.append(name)
        return failed if len(calls) == 4 else run

    monkeypatch.setattr(search_module.ProjectSearch, "execute", last_failure)
    result = run_check("paired", runs_by_role={
        "parent": endpoint(10.0), "candidate": endpoint(8.0)}).result
    assert len(calls) == 4 and calls[-1].endswith("pair-1-parent")
    assert result["quality_valid"] is False and result["status"] == "failed"
    assert result["endpoints_complete"] is False
    assert result["failed_endpoint"] == {"pair": 1, "role": "parent", "status": worker_status}
    assert result["measurement"]["reasons"] == ["paired_endpoint_failed"]
    assert result["accepted"] is False and result["published"] is False
    assert result["pairs"][1]["parent"]["ranks"][0]["checks"] == failed["ranks"][0]["result"]["checks"]
    persisted = json.loads(Path(result["result_path"]).read_bytes())
    assert persisted["quality_valid"] is False
    assert state["events"][-1][0] == "PROJECT_OPTIMIZER_CHECK_FINISHED"
    assert state["events"][-1][1]["quality_valid"] is False


def test_stale_parent_or_frozen_context_never_reaches_a_worker(check_harness):
    run_check, state, generated, output, context, parent = check_harness
    parent.id = "moved-on"
    with pytest.raises(ValueError, match="parent changed"):
        optimizer_check.check(context, generated, {}, "quality")
    parent.id = "parent"
    original = (output / "request.json").read_bytes()
    (output / "request.json").write_text('{"frozen": false}', encoding="utf-8")
    with pytest.raises(ValueError, match="frozen request.json changed"):
        optimizer_check.check(context, generated, {}, "quality")
    (output / "request.json").write_bytes(original)
    (output / "discovery.json").write_text(json.dumps({**make_discovery(), "revision": "other"}), encoding="utf-8")
    with pytest.raises(ValueError, match="frozen discovery.json changed"):
        optimizer_check.check(context, generated, {}, "quality")
    assert not [c for c in state["calls"] if c[0] == "execute"]


def test_dynamic_selection_validation_precedes_worker_execution(check_harness):
    run_check, state, _, output, _, _ = check_harness
    unknown_group = run_check("quality", quality_run=endpoint(9.0),
                              files={"selection.json": json.dumps({**SELECTION, "groups": ["g0", "ghost"]})})
    assert unknown_group.result["status"] == "failed"
    assert "eligible groups" in unknown_group.result["error"]
    uncovered = run_check("quality", quality_run=endpoint(9.0),
                          files={"selection.json": json.dumps({**SELECTION, "affected_calls": ["call-b"]})})
    assert "affected_calls must cover" in uncovered.result["error"]
    inherited = run_check("quality", quality_run=endpoint(9.0),
                          files={"proposal.json": json.dumps({**PROPOSAL, "replaces": ["ghost-bundle"]})})
    assert "installed bundles" in inherited.result["error"]
    domains = run_check("quality", quality_run=endpoint(9.0), files={
        "proposal.json": json.dumps({**PROPOSAL, "parameter_space": {
            "params": [{"name": "tiles", "kind": "int", "choices": [1, 2]}], "constraints": []}})})
    assert "declared domains" in domains.result["error"]
    assert not [c for c in state["calls"] if c[0] == "execute"]
    for row in (unknown_group, uncovered, inherited, domains):
        assert row.result["accepted"] is False and row.result["current_unchanged"] is True
        assert Path(row.result["result_path"]).parent.joinpath("candidate.py").exists()


def test_same_bytes_with_different_frozen_scopes_are_never_silently_reused(tmp_path, check_harness):
    run_check, state, generated, output, _, parent = check_harness
    from kernel_optimizer.project import search as search_module
    Search = search_module.ProjectSearch
    group_only = json.loads(optimizer_check.capability(
        Search(None, output), parent, ("group",), ["g0"], output / "trials" / "joint-2"))
    refused = optimizer_check.check(Path(group_only["command"][-3]), generated, {}, "quality")
    assert refused["status"] == "failed" and "allowed scopes" in refused["error"]
    accepted = run_check("quality", quality_run=endpoint(9.0)).result
    assert accepted["status"] == "passed"
    assert refused["id"] != accepted["id"]
    assert len([c for c in state["calls"] if c[0] == "execute"]) == 1


def test_each_check_records_exact_bytes_and_a_unique_immutable_result(check_harness):
    run_check, state, generated, output, _, _ = check_harness
    first = run_check("quality", quality_run=endpoint(9.0)).result
    second = run_check("quality", quality_run=endpoint(9.0),
                       files={"candidate.py": CODE + "# revised implementation\n"}).result
    third = run_check("quality", quality_run=endpoint(9.0)).result
    assert len({first["id"], second["id"], third["id"]}) == 3
    assert first["artifacts"]["candidate.py"] == hashlib.sha256(CODE.encode()).hexdigest()
    assert second["artifacts"]["candidate.py"] == hashlib.sha256(
        (CODE + "# revised implementation\n").encode()).hexdigest()
    # Identical bytes still get a fresh identity and never reuse an earlier result.
    assert third["artifacts"] == first["artifacts"] and third["id"] != first["id"]
    roots = [Path(r["result_path"]).parent for r in (first, second, third)]
    assert all((root / "result.json").is_file() and (root / "candidate.py").is_file() for root in roots)
    assert len({root.name for root in roots}) == 3
    assert len([c for c in state["calls"] if c[0] == "execute"]) == 3


def test_advertised_command_binds_the_controller_checkout_from_a_foreign_cwd(tmp_path):
    import os
    import subprocess
    output = tmp_path / "run"
    output.mkdir()
    for name in ("request.json", "discovery.json"):
        (output / name).write_text("{}", encoding="utf-8")
    advertised = json.loads(optimizer_check.capability(SimpleNamespace(output=output),
        SimpleNamespace(id="parent"), ("joint",), ["g0"], output / "trial"))
    command = advertised["command"]
    assert command[-2:] == ["--candidate", "."]
    foreign = tmp_path / "old checkout"
    package = foreign / "kernel_optimizer"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("raise RuntimeError('wrong checkout imported')\n", encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": str(foreign), "PYTHONNOUSERSITE": "1"}
    actual = subprocess.run([*command, "--help"], cwd=foreign, env=env, capture_output=True, text=True)
    assert actual.returncode == 0, actual.stderr
    assert "--mode" in actual.stdout and "quality" in actual.stdout
    assert not (output / "trial" / "optimizer-checks").exists()


# -- explicit joint recovery ---------------------------------------------


def test_joint_generation_recovery_continues_the_saved_session(tmp_path, monkeypatch):
    from contextlib import nullcontext
    directory = tmp_path / "sandboxes" / "optimizer-abc123"
    (directory / "inputs").mkdir(parents=True)
    (directory / "inputs" / "project.json").write_text(json.dumps({"current_revision": "parent"}), encoding="utf-8")
    (directory / "inputs" / "search.json").write_text(json.dumps({
        "allowed_scopes": ["joint", "region"], "leaf_groups_only": False, "selection_strategy": "agent",
        "feedback_view": "full", "optimization_mode": "joint"}), encoding="utf-8")
    (directory / "selection.json").write_text(json.dumps(SELECTION), encoding="utf-8")
    (directory / "candidate.py").write_text(CODE, encoding="utf-8")
    (directory / "proposal.json").write_text(json.dumps(PROPOSAL), encoding="utf-8")
    search, _ = make_search(tmp_path, AppConfig())
    search.store.append("PROJECT_AGENT_STARTED", {"role": "optimizer", "session": "original-session",
                                                  "sandbox": str(directory)})
    evaluated = []
    search._evaluate_generated = lambda bundle, metadata, discovery: evaluated.append(
        (bundle, metadata)) or {"trial": metadata["trial"]}
    completed = []

    class Agent:
        def __init__(self, runtime, store):
            pass

        def _complete(self, role, sandbox, session, prompt, outputs, validator, feedback):
            completed.append((role, session, tuple(outputs)))
            validator(sandbox.root)
            return sandbox.root, {"role": role, "session": session, "continued": True}

        def generate(self, *a, **k):
            raise AssertionError("joint recovery must not spawn a separate candidate generation")

    monkeypatch.setattr(recovery, "Runtime", lambda *a, **k: nullcontext(None))
    monkeypatch.setattr(recovery, "ProjectAgents", Agent)
    recovery.resume_generation(search, directory)
    assert completed == [("optimizer", "original-session",
                          ("selection.json", "candidate.py", "proposal.json"))]
    bundle, metadata = evaluated[0]
    assert bundle.parent_revision == "parent" and bundle.calls == ("call-a",)
    assert metadata["optimization_mode"] == "joint" and metadata["generations"] == 1
    assert metadata["optimizer_agent"]["session"] == "original-session"
    assert "selection_agent" not in metadata and "candidate_agent" not in metadata
    saved = json.loads((tmp_path / "trials" / metadata["trial"] / "generated.json").read_text())
    assert saved["generation_recovery"]["role"] == "optimizer"
    assert saved["bundle"]["edits"][0]["content_ref"] == bundle.edits[0].content_ref


def test_joint_recovery_blocks_a_stale_parent(tmp_path):
    directory = tmp_path / "sandboxes" / "optimizer-old"
    (directory / "inputs").mkdir(parents=True)
    (directory / "inputs" / "project.json").write_text(json.dumps({"current_revision": "earlier"}), encoding="utf-8")
    (directory / "inputs" / "search.json").write_text(json.dumps({"allowed_scopes": ["joint"]}), encoding="utf-8")
    search, _ = make_search(tmp_path, AppConfig())
    search.store.append("PROJECT_AGENT_STARTED", {"role": "optimizer", "session": "s",
                                                  "sandbox": str(directory)})
    with pytest.raises(ValueError, match="another parent"):
        recovery.resume_generation(search, directory)


def test_finished_joint_generation_cannot_restart_the_session_or_evaluation(tmp_path):
    directory = tmp_path / "sandboxes" / "optimizer-finished"
    directory.mkdir(parents=True)
    search, _ = make_search(tmp_path, AppConfig())
    for kind in ["PROJECT_AGENT_STARTED", "PROJECT_AGENT_FINISHED"]:
        search.store.append(kind, {"role": "optimizer", "session": "finished-session",
                                  "sandbox": str(directory)})
    search._evaluate_generated = lambda *a: pytest.fail("completed generation must not evaluate again")
    with pytest.raises(ValueError, match="already finished"):
        recovery.resume_generation(search, directory)
