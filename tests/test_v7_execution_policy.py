"""Frozen execution-policy contract: declaration, delivery and real worker scope.

Coverage map (CPU only, no GPU/process-group/performance claims):
  * strict typed contract validation, unknown fields, real booleans only;
  * default-off preservation of old inputs, prompts and portable request bytes;
  * enabled intake -> frozen ProjectRequest, evaluator/candidate/optimizer
    delivery through the ordinary inputs and REAL generation snapshots;
  * the actual evaluation.worker_entry policy scope: entry read before the
    adapter import, explicit baseline application, import/prepare/reset drift,
    allowed and forbidden candidate changes, restore-on-exit and durable
    evidence on success, quality-failure and exception paths;
  * one real LocalExecutor CPU worker endpoint executing both a predefined
    success endpoint and a predefined policy-violation endpoint in fresh
    worker processes (real entry state, no assumed defaults).

Controlled doubles cover only orchestration boundaries (provider client,
executor at the launch boundary, torch stand-ins for unsupported/read-error
APIs) and are named as such; they are not native distributed, CUDA or
performance evidence.
"""
from contextlib import nullcontext
import json
from pathlib import Path
from types import SimpleNamespace
import uuid

import pytest
from pydantic import ValidationError

from kernel_optimizer.config import AppConfig
from kernel_optimizer.project import evaluator_check
from kernel_optimizer.project import evaluation
from kernel_optimizer.project import execution_policy
from kernel_optimizer.project import intake
from kernel_optimizer.project import workflow
from kernel_optimizer.project.agents import ProjectAgents
from kernel_optimizer.project.execution_policy import (
    ExecutionPolicyContract, ExecutionPolicyError, ExecutionPolicyScope,
)
from kernel_optimizer.project.request import ProjectRequest, ProjectUnderstanding
from kernel_optimizer.runtime.execution import ExecutionRequest, LocalExecutor
from kernel_optimizer.store.run_store import RunStore

CONTRACT_MD = Path(execution_policy.__file__).with_name("execution_policy_contract.md")
OLD_REQUEST_FIELDS = {"schema_version", "source_root", "entry", "files", "goal", "objective",
                      "workload", "quality", "assets", "devices", "distributed_backend",
                      "communication", "required_observations", "tools",
                      "profiling", "binding_backend", "measurement_lifetime", "warmup",
                      "repeats", "continuous_steps", "worker_timeout_s", "lease_dir", "notes"}


def make_contract(baselines=None, permissions=(), *, status="declared", questions=()):
    """A complete, honestly-grounded declaration; no task values are invented."""
    fields = tuple(
        execution_policy.PolicyFieldDeclaration(
            field=name,
            baseline=(baselines or {}).get(name, "inherit"),
            basis="contract-test fixture grounds every field in the same declared source text")
        for name in execution_policy.POLICY_FIELDS)
    if status != "declared":
        fields = ()
    return ExecutionPolicyContract(
        status=status, fields=fields,
        optimizer_permissions=tuple(
            execution_policy.PolicyPermission(field=field, values=tuple(values))
            for field, values in permissions),
        unresolved_questions=tuple(questions))


def source_with_entry(tmp_path, name="source"):
    source = tmp_path / name
    source.mkdir(exist_ok=True)
    (source / "entry.py").write_text("def main(): return 1\n")
    return source


def make_request(source, *, execution_policy_field=None, **overrides):
    values = dict(source_root=source, entry="entry.py", files=["entry.py"],
                  goal="Reduce full invocation latency",
                  objective={"name": "latency", "unit": "ms", "direction": "minimize"},
                  workload={"items": 3}, quality={"atol": 0, "rtol": 0}, devices=["cpu"],
                  lease_dir=source.parent / "leases")
    values.update(overrides)
    if execution_policy_field is not None:
        values["execution_policy"] = execution_policy_field
    return ProjectRequest(**values)


# -- configuration and the typed contract ------------------------------------


def test_flag_is_default_off_and_strictly_loaded():
    assert AppConfig().project_defaults.execution_policy_contract is False
    enabled = AppConfig.model_validate({"project_defaults": {"execution_policy_contract": True}})
    assert enabled.project_defaults.execution_policy_contract is True
    with pytest.raises(ValidationError):
        AppConfig.model_validate({"project_defaults": {"execution_policy_contarct": True}})


def test_contract_requires_each_field_once_with_a_basis():
    contract = make_contract(baselines={"cudnn_benchmark": True})
    assert contract.status == "declared"
    assert {item.field for item in contract.fields} == set(execution_policy.POLICY_FIELDS)
    assert contract.explicit_baselines() == {"cudnn_benchmark": True}
    partial = make_contract().model_dump(mode="json")
    partial["fields"] = partial["fields"][:3]
    with pytest.raises(ValidationError):
        ExecutionPolicyContract.model_validate(partial)
    basisless = make_contract().model_dump(mode="json")
    basisless["fields"][0]["basis"] = ""
    with pytest.raises(ValidationError):
        ExecutionPolicyContract.model_validate(basisless)


@pytest.mark.parametrize("mutation", ["unknown_field", "string_baseline", "int_baseline",
                                      "int_permission", "duplicate_field", "duplicate_permission",
                                      "empty_values", "unknown_permission_field"])
def test_contract_rejects_unknown_fields_and_non_boolean_values(mutation):
    data = make_contract(permissions=(("cudnn_benchmark", (True,)),)).model_dump(mode="json")
    if mutation == "unknown_field":
        data["cudnn_benchmark"] = True
    elif mutation == "string_baseline":
        data["fields"][0]["baseline"] = "true"
    elif mutation == "int_baseline":
        data["fields"][1]["baseline"] = 1
    elif mutation == "int_permission":
        data["optimizer_permissions"][0]["values"] = [1]
    elif mutation == "duplicate_field":
        data["fields"].append(data["fields"][0])
    elif mutation == "duplicate_permission":
        data["optimizer_permissions"].append(dict(data["optimizer_permissions"][0]))
    elif mutation == "empty_values":
        data["optimizer_permissions"][0]["values"] = []
    else:
        data["optimizer_permissions"][0]["field"] = "allow_tf32"
    with pytest.raises(ValidationError):
        ExecutionPolicyContract.model_validate(data)


def test_unresolved_contracts_carry_questions_and_freeze_nothing():
    unresolved = make_contract(status="unresolved", questions=["Which cuDNN policy does the source require?"])
    assert unresolved.unresolved_questions and unresolved.fields == ()
    with pytest.raises(ValidationError):
        ExecutionPolicyContract.model_validate(
            {**make_contract(status="unresolved").model_dump(mode="json"),
             "unresolved_questions": []})
    with pytest.raises(ValidationError):
        ExecutionPolicyContract(status="unresolved", fields=make_contract().fields,
                                unresolved_questions=["question?"])
    with pytest.raises(ValidationError):
        ExecutionPolicyContract(status="unresolved", unresolved_questions=["question?"],
                                optimizer_permissions=(execution_policy.PolicyPermission(
                                    field="cudnn_benchmark", values=(True,)),))


def test_contract_document_is_delivered_verbatim_and_honest():
    text = execution_policy.contract_text()
    assert text == CONTRACT_MD.read_text(encoding="utf-8")
    for phrase in ("inherit", "optimizer_permissions", "never auto-repaired",
                   "cannot prove a value was never changed briefly", "generic environment-variable"):
        assert phrase in text


# -- request bytes: old requests stay byte-identical --------------------------


def test_portable_request_keeps_the_exact_old_structure_without_a_contract(tmp_path):
    request = make_request(source_with_entry(tmp_path))
    portable = request.portable()
    assert set(portable) == OLD_REQUEST_FIELDS  # nothing silently appended
    assert ProjectRequest.model_fields["execution_policy"].default is None
    assert ProjectRequest.model_validate_json(json.dumps(portable)).execution_policy is None


def test_portable_request_carries_the_contract_and_roundtrips(tmp_path):
    contract = make_contract(baselines={"deterministic_algorithms": True},
                             permissions=(("cudnn_benchmark", (True,)),))
    portable = make_request(source_with_entry(tmp_path), execution_policy_field=contract).portable()
    assert portable["execution_policy"]["status"] == "declared"
    assert set(portable) == OLD_REQUEST_FIELDS | {"execution_policy"}
    restored = ProjectRequest.model_validate_json(json.dumps(portable))
    assert restored.execution_policy == contract
    # strict revalidation at the worker boundary: an unknown key cannot widen it
    with pytest.raises(ValidationError):
        ExecutionPolicyContract.model_validate({**portable["execution_policy"], "allow_tf32": True})


def test_evaluator_understanding_cannot_redefine_the_policy(tmp_path):
    request = make_request(source_with_entry(tmp_path))
    understanding = {"goal": request.goal, "entrypoint": request.entry,
                     "completion": "Return the complete output",
                     "state_protocol": "Reset inputs outside the invocation",
                     "invariants": ["Retain all input owners"], "objective": request.objective,
                     "workload": request.workload, "quality": request.quality,
                     "missing_information": [], "assumptions": []}
    evaluator_check.validate_understanding(request, json.dumps(understanding).encode())
    hijacked = {**understanding, "execution_policy": {"status": "declared", "fields": []}}
    with pytest.raises(ValidationError, match="cannot redefine"):
        ProjectUnderstanding.model_validate(hijacked)
    with pytest.raises(Exception, match="cannot redefine"):
        evaluator_check.validate_understanding(request, json.dumps(hijacked).encode())


# -- intake: freeze or ask, before any authoring ------------------------------


def base_description(execution_policy_field=None):
    description = {"entry": "entry.py", "files": ["entry.py"], "invocation": "one complete call",
                   "objective": {"name": "elapsed_ms", "unit": "ms", "direction": "minimize"},
                   "workload": {"engine": "cpu"}, "quality": {"atol": 0, "rtol": 0},
                   "device_count": 0, "notes": []}
    if execution_policy_field is not None:
        description["execution_policy"] = execution_policy_field
    return description


def intake_environment(tmp_path, *, enabled):
    environment = {"devices": [], "lease_dir": str(tmp_path / "leases"), "tools": {}, "profiling": {},
                   "worker_timeout_s": 600, "process_group": {"backends": {}}}
    if enabled:
        environment["execution_policy_contract"] = True
    return environment


def test_deployment_publishes_the_capability_only_when_enabled():
    disabled = intake.deployment(AppConfig())
    assert "execution_policy_contract" not in disabled  # old deployment bytes preserved
    enabled = intake.deployment(
        AppConfig.model_validate({"project_defaults": {"execution_policy_contract": True}}))
    assert enabled["execution_policy_contract"] is True


def test_resolve_request_freezes_a_declared_contract_before_authoring(tmp_path):
    source = source_with_entry(tmp_path)
    contract = make_contract(baselines={"cudnn_benchmark": False},
                             permissions=(("cudnn_benchmark", (True,)),))
    proposal = intake.PolicyIntakeProposal(status="ready",
        description=intake.PolicyDescription(**base_description(contract)),
        evidence={}, assumptions=[], questions=[])
    request = intake.resolve_request(proposal, source, "goal", intake_environment(tmp_path, enabled=True))
    assert request.execution_policy == contract
    assert request.portable()["execution_policy"]["status"] == "declared"


def test_enabled_intake_requires_a_declared_policy_or_needs_input(tmp_path):
    source = source_with_entry(tmp_path)
    environment = intake_environment(tmp_path, enabled=True)
    missing = intake.PolicyIntakeProposal(status="ready",
        description=intake.PolicyDescription(**base_description()), evidence={}, assumptions=[], questions=[])
    with pytest.raises(ValueError, match="ready requires description.execution_policy"):
        intake.resolve_request(missing, source, "goal", environment)
    unresolved = make_contract(status="unresolved", questions=["Which policy does the source set?"])
    ready_but_unresolved = intake.PolicyIntakeProposal(status="ready",
        description=intake.PolicyDescription(**base_description(unresolved)),
        evidence={}, assumptions=[], questions=[])
    with pytest.raises(ValueError, match="unresolved execution_policy requires a needs_input"):
        intake.resolve_request(ready_but_unresolved, source, "goal", environment)
    unresolved_needs_input = intake.PolicyIntakeProposal(status="needs_input", description=None,
        evidence={}, assumptions=[], questions=["Which policy does the source set?"])
    assert intake.resolve_request(unresolved_needs_input, source, "goal", environment) is None


def test_unresolved_policy_questions_must_reach_the_proposal_questions(tmp_path):
    source = source_with_entry(tmp_path)
    unresolved = make_contract(status="unresolved", questions=["Does the launcher set cudnn flags?"])
    proposal = intake.PolicyIntakeProposal(status="needs_input",
        description=intake.PolicyDescription(**base_description(unresolved)),
        evidence={}, assumptions=[], questions=["An unrelated semantic question"])
    with pytest.raises(ValueError, match="must also appear in the proposal questions"):
        intake.resolve_request(proposal, source, "goal", intake_environment(tmp_path, enabled=True))


def test_disabled_intake_rejects_a_declared_policy_and_keeps_old_semantics(tmp_path):
    source = source_with_entry(tmp_path)
    environment = intake_environment(tmp_path, enabled=False)
    plain = intake.IntakeProposal(status="ready", description=intake.Description(**base_description()),
                                  evidence={}, assumptions=[], questions=[])
    request = intake.resolve_request(plain, source, "goal", environment)
    assert request.execution_policy is None and "execution_policy" not in request.portable()
    with pytest.raises(ValueError, match="requires project_defaults.execution_policy_contract"):
        intake.resolve_request(
            intake.PolicyIntakeProposal(status="ready",
                description=intake.PolicyDescription(**base_description(make_contract())),
                evidence={}, assumptions=[], questions=[]),
            source, "goal", environment)


def controlled_intake_agents(tmp_path, monkeypatch):
    """Real prepare_request boundaries with a controlled generation response."""
    project = source_with_entry(tmp_path, "project")

    def deployment(config):
        return intake_environment(tmp_path, enabled=config.project_defaults.execution_policy_contract)

    monkeypatch.setattr(intake, "deployment", deployment)
    monkeypatch.setattr(intake, "Runtime", lambda *a, **k: nullcontext(None))
    captured = []

    class Agents:
        def __init__(self, runtime, store):
            self.root = store.run_dir

        def generate(self, role, inputs, prompt, outputs, feedback=None, validator=None):
            captured.append({"inputs": dict(inputs), "prompt": prompt, "feedback": feedback})
            sandbox = self.root / "sandbox"
            sandbox.mkdir(exist_ok=True)
            proposal = self.proposal()
            (sandbox / "intake.json").write_text(proposal.model_dump_json())
            validator(sandbox)
            return sandbox, {"role": role, "contract_repairs": 0}

    monkeypatch.setattr(intake, "ProjectAgents", Agents)
    return project, captured, Agents


def test_disabled_prepare_request_keeps_the_previous_input_set(tmp_path, monkeypatch):
    project, captured, agents = controlled_intake_agents(tmp_path, monkeypatch)
    agents.proposal = staticmethod(lambda: intake.IntakeProposal(
        status="ready", description=intake.Description(**base_description()),
        evidence={}, assumptions=[], questions=[]))
    result = intake.prepare_request(AppConfig(), project=str(project), goal="g",
                                    command="python entry.py", context=[], output=tmp_path / "out")
    assert result["status"] == "ready"
    inputs = captured[0]["inputs"]
    assert set(inputs) == {"intent.json", "repository.json", "deployment.json", "intake.schema.json"}
    assert json.loads(inputs["intake.schema.json"]) == intake.IntakeProposal.model_json_schema()
    assert "execution_policy" not in json.loads(Path(result["request"]).read_text())
    assert "execution policy" not in captured[0]["prompt"].lower()


def test_enabled_prepare_request_delivers_contract_and_freezes_the_request(tmp_path, monkeypatch):
    contract = make_contract(baselines={"cudnn_benchmark": False},
                             permissions=(("cudnn_benchmark", (True,)),))
    project, captured, agents = controlled_intake_agents(tmp_path, monkeypatch)
    agents.proposal = staticmethod(lambda: intake.PolicyIntakeProposal(
        status="ready", description=intake.PolicyDescription(**base_description(contract)),
        evidence={}, assumptions=[], questions=[]))
    config = AppConfig.model_validate({"project_defaults": {"execution_policy_contract": True}})
    result = intake.prepare_request(config, project=str(project), goal="g", command="python entry.py",
                                    context=[], output=tmp_path / "out")
    assert result["status"] == "ready"
    inputs = captured[0]["inputs"]
    assert set(inputs) == {"intent.json", "repository.json", "deployment.json", "intake.schema.json",
                           "execution-policy.schema.json", "execution-policy-contract.md"}
    assert inputs["execution-policy-contract.md"] == execution_policy.contract_text()
    assert json.loads(inputs["execution-policy.schema.json"]) == ExecutionPolicyContract.model_json_schema()
    assert json.loads(inputs["intake.schema.json"]) == intake.PolicyIntakeProposal.model_json_schema()
    assert captured[0]["prompt"].endswith(execution_policy.INTAKE_INSTRUCTION)
    # a real RunStore directory was created and the intake finished on it
    root = Path(result["intake"])
    assert (root / "events.jsonl").is_file()
    assert any(event.type == "PROJECT_INTAKE_FINISHED" for event in RunStore.open(root).iter_events())
    frozen = json.loads((root / "resolved-request.json").read_text())
    assert frozen["execution_policy"] == contract.model_dump(mode="json")
    manifest = json.loads((root / "source-manifest.json").read_text())
    assert manifest["files"][0]["path"] == "entry.py"


def test_enabled_needs_input_intake_publishes_no_request(tmp_path, monkeypatch):
    project, _, agents = controlled_intake_agents(tmp_path, monkeypatch)

    def proposal():
        unresolved = make_contract(status="unresolved", questions=["Which flags does the launcher set?"])
        return intake.PolicyIntakeProposal(status="needs_input",
            description=intake.PolicyDescription(**base_description(unresolved)),
            evidence={}, assumptions=[], questions=["Which flags does the launcher set?"])

    agents.proposal = staticmethod(proposal)
    config = AppConfig.model_validate({"project_defaults": {"execution_policy_contract": True}})
    result = intake.prepare_request(config, project=str(project), goal="g", command="python entry.py",
                                    context=[], output=tmp_path / "out")
    assert result["status"] == "needs_input" and "request" not in result
    assert not (Path(result["intake"]) / "resolved-request.json").exists()


# -- workflow delivery to the evaluator generation ----------------------------


def preparation_harness(tmp_path, monkeypatch, *, config, request, output_name="run"):
    calls = []
    outcome = {"valid": True}

    class Agents:
        def __init__(self, runtime, store):
            self.store = store

        def generate(self, role, inputs, prompt, outputs, feedback, *, validator):
            calls.append(("generate", dict(inputs), prompt))
            sandbox = tmp_path / f"generated-{len(calls)}"
            sandbox.mkdir()
            (sandbox / "inputs").mkdir()
            for name, raw in inputs.items():
                (sandbox / "inputs" / name).parent.mkdir(parents=True, exist_ok=True)
                (sandbox / "inputs" / name).write_bytes(raw.encode() if isinstance(raw, str) else raw)
            (sandbox / "adapter.py").write_text("# generated evaluator\n")
            understanding = dict(goal=request.goal, entrypoint=request.entry,
                completion="Return complete output", state_protocol="Reset inputs outside the invocation",
                invariants=["Retain all input owners"], objective=request.objective,
                workload=request.workload, quality=request.quality, missing_information=[], assumptions=[])
            (sandbox / "understanding.json").write_text(json.dumps(understanding))
            validator(sandbox)
            self.store.append("PROJECT_AGENT_FINISHED", {"role": role, "sandbox": str(sandbox)})
            outcome["sandbox"] = sandbox
            return sandbox, {"role": role}

    class Executor:
        def run(self, execution_request):
            calls.append(("controls", dict(execution_request.parameters), execution_request.output))
            assert execution_request.parameters["request"] == request.portable()
            return {"status": "passed", "ranks": [{"result": {"valid": outcome["valid"]}}]}

    monkeypatch.setattr(workflow, "Runtime", lambda *a, **k: nullcontext(None))
    monkeypatch.setattr(workflow, "ProjectAgents", Agents)
    monkeypatch.setattr(workflow, "LocalExecutor", Executor)
    return workflow.ProjectWorkflow(config, request, tmp_path / output_name), calls, outcome


@pytest.mark.parametrize("case", ["flag_off", "flag_on_without_contract"])
def test_disabled_or_contractless_preparations_keep_the_previous_inputs(tmp_path, monkeypatch, case):
    if case == "flag_off":
        config, request = AppConfig(), make_request(source_with_entry(tmp_path, "src-a"))
    else:
        config = AppConfig.model_validate({"project_defaults": {"execution_policy_contract": True}})
        request = make_request(source_with_entry(tmp_path, "src-b"))
    flow, calls, _ = preparation_harness(tmp_path, monkeypatch, config=config, request=request,
                                         output_name=f"run-{case}")
    result = flow.prepare()
    assert result["status"] == "prepared"
    assert set(calls[0][1]) == {"request.json", "understanding.schema.json", "source/entry.py"}
    assert calls[0][2] == workflow.load_prompt(flow.config, "project-evaluator")
    assert json.loads((flow.output / "request.json").read_text()) == request.portable()


@pytest.mark.parametrize("flag", [False, True])
def test_enabled_preparation_delivers_the_contract_as_plain_inputs(tmp_path, monkeypatch, flag):
    contract = make_contract(baselines={"cudnn_deterministic": True},
                             permissions=(("cudnn_benchmark", (True,)),))
    request = make_request(source_with_entry(tmp_path), execution_policy_field=contract)
    config = AppConfig.model_validate({"project_defaults": {"execution_policy_contract": flag}})
    flow, calls, outcome = preparation_harness(tmp_path, monkeypatch, config=config, request=request)
    result = flow.prepare()
    inputs = calls[0][1]
    assert set(inputs) == {"request.json", "understanding.schema.json", "source/entry.py",
                           "execution-policy-contract.md", "execution-policy.json"}
    assert inputs["execution-policy-contract.md"] == execution_policy.contract_text()
    assert json.loads(inputs["execution-policy.json"]) == contract.model_dump(mode="json")
    assert json.loads(inputs["request.json"])["execution_policy"]["status"] == "declared"
    assert calls[0][2] == workflow.load_prompt(flow.config, "project-evaluator") \
        + execution_policy.EVALUATOR_INSTRUCTION
    assert [c[0] for c in calls] == ["generate", "controls"] and result["status"] == "prepared"
    # the delivered inputs enter the REAL generation snapshot of this run
    from kernel_optimizer.project.generation_snapshot import capture, load
    sandbox = outcome["sandbox"]
    (sandbox / "opencode.json").write_text("{}")
    store = RunStore.open(flow.output)
    path = capture(store, sandbox, role="project-evaluator", session="controlled",
                   prompt=calls[0][2], outputs=(), config=flow.config, fresh=True)
    _, prompt, files = load(path)
    assert prompt == calls[0][2]
    assert files["inputs/execution-policy-contract.md"] == execution_policy.contract_text().encode()
    assert json.loads(files["inputs/execution-policy.json"]) == contract.model_dump(mode="json")


def test_preparation_resume_still_requires_the_same_frozen_request(tmp_path, monkeypatch):
    contract = make_contract()
    request = make_request(source_with_entry(tmp_path), execution_policy_field=contract)
    config = AppConfig.model_validate({"project_defaults": {"execution_policy_contract": True}})
    flow, calls, _ = preparation_harness(tmp_path, monkeypatch, config=config, request=request)
    flow.prepare()
    assert [c[0] for c in calls] == ["generate", "controls"]
    changed = request.model_copy(update={"execution_policy": make_contract(baselines={"cudnn_benchmark": True})})
    with pytest.raises(ValueError, match="cannot change the frozen request"):
        workflow.ProjectWorkflow(config, changed, flow.output).prepare(resume=True)


# -- agents: candidate/optimizer contract delivery and snapshot replay --------


def controlled_agents(tmp_path, *, flag):
    config = AppConfig()
    if flag:
        config = config.model_copy(update={"project_defaults": config.project_defaults.model_copy(
            update={"execution_policy_contract": True})})
    config.opencode.launch_cwd = str(tmp_path)
    prompts = []
    counter = iter(range(20))

    class Client:
        def create_session(self, directory, title):
            return "session-%d" % next(counter)

        def prompt(self, session, prompt, *, directory, **kwargs):
            prompts.append(prompt)
            (directory / "candidate.py").write_text("def build(context):\n    return {}\n")
            (directory / "selection.json").write_text("{}")
            return SimpleNamespace(error=None, message_id="m%d" % next(counter))

        def collect_usage(self, session, directory):
            return {}

    store = RunStore.create(tmp_path, "run", {})
    agents = ProjectAgents(SimpleNamespace(cfg=config, client=Client()), store)
    return agents, prompts


def test_candidate_and_optimizer_roles_receive_the_contract_when_enabled(tmp_path):
    agents, prompts = controlled_agents(tmp_path, flag=True)
    from kernel_optimizer.project.generation_snapshot import load
    for index, role in enumerate(("candidate", "optimizer")):
        sandbox, receipt = agents.generate(role, {"facts.txt": "facts"}, "Write candidate.py",
                                           ("candidate.py",))
        assert (sandbox / "inputs" / "execution-policy-contract.md").read_bytes() \
            == CONTRACT_MD.read_bytes()
        assert "execution-policy-contract.md" in prompts[index]
        assert receipt["contract_repairs"] == 0
        # the delivered contract is inside the real generation snapshot
        _, _, files = load(Path(receipt["generation_snapshots"][0]))
        assert files["inputs/execution-policy-contract.md"] == CONTRACT_MD.read_bytes()


def test_disabled_runs_and_selection_roles_do_not_receive_the_contract(tmp_path):
    agents, prompts = controlled_agents(tmp_path, flag=False)
    sandbox, _ = agents.generate("candidate", {"facts.txt": "facts"}, "Write candidate.py",
                                 ("candidate.py",))
    assert not (sandbox / "inputs" / "execution-policy-contract.md").exists()
    assert not any("execution-policy-contract" in prompt for prompt in prompts)
    enabled, _ = controlled_agents(tmp_path, flag=True)
    sandbox, _ = enabled.generate("selection", {"facts.txt": "facts"}, "Write selection.json",
                                  ("selection.json",))
    assert not (sandbox / "inputs" / "execution-policy-contract.md").exists()


def test_replaying_an_old_snapshot_is_not_injected_with_the_contract(tmp_path):
    from kernel_optimizer.project.generation_snapshot import capture
    agents, _ = controlled_agents(tmp_path, flag=True)
    sb = agents.sandboxes.create("candidate-old")
    sb.write_input("inputs/facts.txt", "facts only")
    snapshot = capture(agents.store, sb.root, role="candidate", session="old-session",
                       prompt="Write candidate.py.", outputs=("candidate.py",),
                       config=agents.runtime.cfg, fresh=True)
    replay_root, receipt = agents.replay_snapshot(snapshot)
    assert (replay_root / "inputs" / "facts.txt").read_text() == "facts only"
    assert not (replay_root / "inputs" / "execution-policy-contract.md").exists()
    assert receipt["outputs"] == ["candidate.py"]


# -- the worker-side scope: entry state, drift, candidates, restore ------------


@pytest.fixture
def real_flags():
    import torch
    saved = (torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark,
             torch.are_deterministic_algorithms_enabled(),
             torch.is_deterministic_algorithms_warn_only_enabled())
    # A known, fully readable entry state so every drift is a real change; the
    # saved values are restored afterwards regardless of what a test did.
    torch.use_deterministic_algorithms(False, warn_only=False)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = False
    yield torch
    torch.use_deterministic_algorithms(saved[2], warn_only=saved[3])
    torch.backends.cudnn.deterministic = saved[0]
    torch.backends.cudnn.benchmark = saved[1]


def entry_values(torch_module):
    return {field: state["value"] for field, state
            in execution_policy.read_policy_state(torch_module).items()
            if state["status"] == "ok"}


def entry_projection(evidence):
    return {field: state["value"] for field, state in evidence["entry_state"].items()
            if state["status"] == "ok"}


def worker_context(tmp_path, adapter_text, request, *, action="controls", bundles=None):
    output = tmp_path / f"out-{uuid.uuid4().hex[:8]}"
    output.mkdir()
    adapter = tmp_path / f"adapter-{uuid.uuid4().hex[:8]}.py"
    adapter.write_text(adapter_text)
    parameters = {"adapter": str(adapter), "request": request, "action": action}
    if bundles is not None:
        parameters["bundles"] = bundles
    return {"device": "cpu", "rank": 0, "world_size": 1, "output": str(output),
            "parameters": parameters}, output


def worker_request(contract=None, **overrides):
    request = {"quality": {"atol": 0, "rtol": 0}, "objective": {"name": "elapsed_ms"},
               "continuous_steps": 2, "warmup": 0, "repeats": 3}
    if contract is not None:
        request["execution_policy"] = contract.model_dump(mode="json")
    request.update(overrides)
    return request


CLEAN_ADAPTER = '''import torch
def prepare(context, request):
    return {}
def reset(state):
    pass
def run(state):
    return torch.tensor([1., 2.])
def observe(state, result):
    return result
def metrics(state, result, elapsed_ms):
    return {"elapsed_ms": elapsed_ms,
            "det_algorithms": float(torch.are_deterministic_algorithms_enabled()),
            "cudnn_det": float(torch.backends.cudnn.deterministic)}
def models(state):
    return {}
'''

DRIFT_PREPARE = CLEAN_ADAPTER.replace(
    "def prepare(context, request):\n    return {}",
    "def prepare(context, request):\n    torch.backends.cudnn.benchmark = True\n    return {}")

DRIFT_IMPORT = "import torch\ntorch.backends.cudnn.deterministic = True\n" + CLEAN_ADAPTER[len("import torch\n"):]

DRIFT_RESET = CLEAN_ADAPTER.replace(
    "def reset(state):\n    pass",
    "def reset(state):\n    torch.use_deterministic_algorithms(True, warn_only=False)")

RAISING_PREPARE = CLEAN_ADAPTER.replace(
    "def prepare(context, request):\n    return {}",
    "def prepare(context, request):\n    raise RuntimeError('prepare failed before any reset')")

CANDIDATE_SETTER = '''def build(context):
    import torch
    field, value = context["parameters"]["policy"]
    if field == "cudnn_benchmark":
        torch.backends.cudnn.benchmark = value
    elif field == "cudnn_deterministic":
        torch.backends.cudnn.deterministic = value
    elif field == "deterministic_algorithms":
        torch.use_deterministic_algorithms(value, warn_only=False)
    parent = context["references"]["invoke"]
    return {"invoke": lambda actual: parent(actual)}
'''


def bundle_for(tmp_path, policy, bundle_id="cand"):
    path = tmp_path / f"candidate-{uuid.uuid4().hex[:6]}.py"
    path.write_text(CANDIDATE_SETTER)
    return {"id": bundle_id, "file": str(path), "expected_calls": ["invoke"],
            "parameters": {"policy": policy},
            "specs": [{"id": "invoke", "kind": "project", "target": "project.invoke", "phase": "run"}]}


def test_request_without_contract_keeps_the_previous_worker_behaviour(tmp_path):
    context, output = worker_context(tmp_path, CLEAN_ADAPTER, worker_request())
    result = evaluation.worker_entry(context)
    assert result["valid"] is True
    assert "execution_policy" not in result
    assert not (output / "execution-policy-rank-0.json").exists()


def test_explicit_baseline_is_applied_before_the_adapter_import(tmp_path, real_flags):
    contract = make_contract(baselines={"deterministic_algorithms": True, "cudnn_deterministic": True})
    context, output = worker_context(tmp_path, CLEAN_ADAPTER, worker_request(contract))
    result = evaluation.worker_entry(context)
    assert result["valid"] is True
    # the workload itself observed the framework-applied conditions
    assert result["samples"][0]["det_algorithms"] == 1.0
    assert result["samples"][0]["cudnn_det"] == 1.0
    evidence = json.loads((output / "execution-policy-rank-0.json").read_text())
    applied = {item["field"]: item for item in evidence["applied_baselines"]}
    assert applied["deterministic_algorithms"]["value"] is True
    assert applied["deterministic_algorithms"]["readback"] == "matched"
    assert applied["deterministic_algorithms_warn_only"]["origin"] == "pair-companion"
    assert evidence["restore"]["failures"] == []
    assert result["execution_policy"]["status"] == "ok"
    # explicit application is unwound to the real entry state on exit
    restored = {field: state["value"] for field, state
                in evidence["restore"]["state_after_restore"].items() if state["status"] == "ok"}
    assert entry_values(real_flags) == entry_projection(evidence) == restored == {
        "cudnn_deterministic": False, "cudnn_benchmark": False,
        "deterministic_algorithms": False, "deterministic_algorithms_warn_only": False}


@pytest.mark.parametrize("adapter, stage, field", [
    (DRIFT_IMPORT, "adapter_import", "cudnn_deterministic"),
    (DRIFT_PREPARE, "adapter_prepare", "cudnn_benchmark"),
    (DRIFT_RESET, "reset", "deterministic_algorithms"),
])
def test_original_stage_drift_invalidates_the_result_with_full_detail(
        tmp_path, real_flags, adapter, stage, field):
    contract = make_contract()  # everything inherits the real worker entry values
    context, output = worker_context(tmp_path, adapter, worker_request(contract))
    result = evaluation.worker_entry(context)
    assert result["valid"] is False
    assert result["failure"] == "execution_policy_baseline_violated"
    violation = result["execution_policy"]["violations"][0]
    assert violation["stage"] == stage and violation["phase"] == "original" and violation["rank"] == 0
    assert violation["field"] == field
    assert violation["expected"] is False and violation["actual"] is True
    assert violation["error"]
    evidence = json.loads((output / "execution-policy-rank-0.json").read_text())
    assert evidence["violations"] == result["execution_policy"]["violations"]
    assert Path(result["execution_policy"]["path"]) == output / "execution-policy-rank-0.json"
    assert entry_values(real_flags) == entry_projection(evidence)


def test_partial_baseline_application_restores_original_entry(tmp_path):
    class Flags:
        deterministic = False
        _benchmark = False

        @property
        def benchmark(self):
            return self._benchmark

        @benchmark.setter
        def benchmark(self, value):
            if value:
                raise RuntimeError("second setter refused")
            self._benchmark = value

    flags = Flags()
    fake = fake_torch(flags)
    contract = make_contract(baselines={"cudnn_deterministic": True, "cudnn_benchmark": True})
    with pytest.raises(ExecutionPolicyError, match="second setter refused"):
        execution_policy.attach(scope_context(tmp_path), {"execution_policy": contract.model_dump()},
                                None, torch_module=fake)
    evidence = json.loads((tmp_path / "execution-policy-rank-0.json").read_text())
    assert evidence["entry_state"]["cudnn_deterministic"]["value"] is False
    assert evidence["restore"]["state_before_restore"]["cudnn_deterministic"]["value"] is True
    assert evidence["restore"]["state_after_restore"]["cudnn_deterministic"]["value"] is False
    assert flags.deterministic is False and evidence["entry_failure"]
    assert not evidence["restore"]["failures"]


def test_diagnostic_path_cannot_ignore_baseline_drift(tmp_path, real_flags):
    context, output = worker_context(tmp_path, DRIFT_PREPARE, worker_request(make_contract()),
                                     action="candidate_diagnostics")
    result = evaluation.worker_entry(context)
    assert result["valid"] is False
    assert result["execution_policy"]["violations"][0]["stage"] == "adapter_prepare"
    assert (output / "candidate-diagnostics-rank-0.json").is_file()


def test_resource_cleanup_drift_invalidates_previously_valid_quality(tmp_path, real_flags, monkeypatch):
    evaluate_reference(monkeypatch)
    bundle = bundle_for(tmp_path, ("cudnn_benchmark", False))
    Path(bundle["file"]).write_text('''def build(context):
    import torch
    def cleanup():
        torch.backends.cudnn.benchmark = True
    context["resources"].register(cleanup, label="owned-test-cleanup")
    parent = context["references"]["invoke"]
    return {"invoke": lambda actual: parent(actual)}
''')
    context, output = worker_context(tmp_path, CLEAN_ADAPTER, worker_request(make_contract()),
                                     action="evaluate", bundles=[bundle])
    result = evaluation.worker_entry(context)
    assert all(check["passed"] for check in result["checks"])
    assert result["valid"] is False
    assert result["execution_policy"]["violations"][0]["stage"] == "cleanup"
    assert real_flags.backends.cudnn.benchmark is False


def test_direct_request_opt_in_reaches_candidate_with_default_config(tmp_path):
    agents, prompts = controlled_agents(tmp_path, flag=False)
    request = make_request(source_with_entry(tmp_path), execution_policy_field=make_contract())
    sandbox, receipt = agents.generate("candidate", {"request.json": request.model_dump_json()},
                                       "Write candidate.py", ("candidate.py",))
    assert (sandbox / "inputs/execution-policy-contract.md").read_bytes() == CONTRACT_MD.read_bytes()
    assert "execution-policy-contract.md" in prompts[0]


def test_prepare_exception_keeps_the_original_error_and_persists_evidence(tmp_path, real_flags):
    contract = make_contract(baselines={"cudnn_benchmark": True})
    before = entry_values(real_flags)
    context, output = worker_context(tmp_path, RAISING_PREPARE, worker_request(contract))
    with pytest.raises(RuntimeError, match="prepare failed before any reset") as caught:
        evaluation.worker_entry(context)
    assert type(caught.value) is RuntimeError  # original exception type unchanged
    assert caught.value.execution_policy_evidence == str(output / "execution-policy-rank-0.json")
    evidence = json.loads((output / "execution-policy-rank-0.json").read_text())
    assert evidence["samples"][0]["stage"] == "adapter_import"
    assert evidence["violations"] == []  # the adapter failed; no policy verdict is invented
    assert {item["field"] for item in evidence["applied_baselines"]} == {"cudnn_benchmark"}
    assert evidence["restore"]["failures"] == []
    assert entry_values(real_flags) == before  # the applied baseline was unwound to entry


def test_binding_install_exception_still_leaves_policy_evidence(tmp_path, real_flags):
    contract = make_contract()
    context, output = worker_context(
        tmp_path, CLEAN_ADAPTER, worker_request(contract), action="evaluate",
        bundles=[{"id": "broken", "file": str(tmp_path / "missing-candidate.py"),
                  "expected_calls": ["invoke"],
                  "specs": [{"id": "invoke", "kind": "project", "target": "project.invoke", "phase": "run"}]}])
    before = entry_values(real_flags)
    with pytest.raises(Exception):
        evaluation.worker_entry(context)
    evidence = json.loads((output / "execution-policy-rank-0.json").read_text())
    assert [sample["stage"] for sample in evidence["samples"]] == [
        "adapter_import", "adapter_prepare", "before_cleanup", "cleanup"]
    assert evidence["violations"] == []
    assert entry_values(real_flags) == before


def evaluate_reference(monkeypatch):
    from kernel_optimizer.project import reference_store
    import torch
    reference = [torch.tensor([1., 2.]), torch.tensor([1., 2.])]
    monkeypatch.setattr(reference_store, "load_reference", lambda path: reference)


def test_permitted_candidate_change_stays_valid_and_records_the_window(
        tmp_path, real_flags, monkeypatch):
    contract = make_contract(permissions=(("cudnn_benchmark", (True,)),))
    evaluate_reference(monkeypatch)
    context, output = worker_context(tmp_path, CLEAN_ADAPTER, worker_request(contract),
                                     action="evaluate", bundles=[bundle_for(tmp_path, ("cudnn_benchmark", True))])
    result = evaluation.worker_entry(context)
    assert result["valid"] is True and result["execution_policy"]["status"] == "ok"
    evidence = json.loads((output / "execution-policy-rank-0.json").read_text())
    install = next(sample for sample in evidence["samples"] if sample["stage"].startswith("binding_install"))
    assert install["phase"] == "candidate"
    assert install["values"]["cudnn_benchmark"]["value"] is True
    invoke = next(sample for sample in evidence["samples"] if sample["stage"] == "invoke")
    assert invoke["phase"] == "candidate"
    assert not evidence["violations"]
    # entry state restored although the candidate left the flag changed
    assert entry_values(real_flags) == entry_projection(evidence)


@pytest.mark.parametrize("policy, kind, field", [
    (("cudnn_deterministic", True), "undeclared_candidate_change", "cudnn_deterministic"),
    (("cudnn_benchmark", False), "candidate_value_not_permitted", "cudnn_benchmark"),
])
def test_undeclared_candidate_change_invalidates_despite_passing_quality(
        tmp_path, real_flags, monkeypatch, policy, kind, field):
    contract = make_contract(baselines={"cudnn_benchmark": True},
                             permissions=(("cudnn_benchmark", (True,)),))
    evaluate_reference(monkeypatch)
    context, output = worker_context(tmp_path, CLEAN_ADAPTER, worker_request(contract),
                                     action="evaluate", bundles=[bundle_for(tmp_path, policy)])
    result = evaluation.worker_entry(context)
    assert all(check["passed"] for check in result["checks"])  # numbers alone do not mask it
    assert result["valid"] is False
    assert result["failure"] == "execution_policy_violated"
    violation = result["execution_policy"]["violations"][0]
    assert violation["kind"] == kind and violation["phase"] == "candidate"
    assert violation["field"] == field and violation["actual"] == policy[1]
    evidence = json.loads((output / "execution-policy-rank-0.json").read_text())
    assert evidence["violations"] == result["execution_policy"]["violations"]
    assert entry_values(real_flags) == entry_projection(evidence)


def broken_setter(monkeypatch, torch_module):
    def unavailable(*args, **kwargs):
        raise RuntimeError("setter unavailable in this worker")
    monkeypatch.setattr(torch_module, "use_deterministic_algorithms", unavailable)


def test_restore_failure_without_primary_error_is_visible(tmp_path, real_flags, monkeypatch):
    from kernel_optimizer.project.resource_lifecycle import ResourceCleanupError
    broken_setter(monkeypatch, real_flags)
    contract = make_contract()
    context, output = worker_context(tmp_path, CLEAN_ADAPTER, worker_request(contract))
    with pytest.raises(ResourceCleanupError) as caught:
        evaluation.worker_entry(context)
    error = caught.value
    assert error.primary_failure is None  # the controls had returned, not raised
    assert "setter unavailable" in str(error)
    evidence = json.loads((output / "execution-policy-rank-0.json").read_text())
    assert evidence["restore"]["failures"]
    assert not evidence["violations"]  # this fault is restoration, not fabricated policy drift


def test_restore_failure_never_masks_a_primary_exception(tmp_path, real_flags, monkeypatch):
    from kernel_optimizer.project.resource_lifecycle import ResourceCleanupError
    broken_setter(monkeypatch, real_flags)
    contract = make_contract()
    before = entry_values(real_flags)
    context, output = worker_context(tmp_path, RAISING_PREPARE, worker_request(contract))
    with pytest.raises(ResourceCleanupError) as caught:
        evaluation.worker_entry(context)
    error = caught.value
    assert isinstance(error.primary_failure, RuntimeError)
    assert "prepare failed before any reset" in str(error.primary_failure)
    assert "setter unavailable" in str(error)
    assert error.__cause__ is error.primary_failure
    evidence = json.loads((output / "execution-policy-rank-0.json").read_text())
    assert evidence["restore"]["failures"] and evidence["samples"]
    assert real_flags.backends.cudnn.deterministic == before["cudnn_deterministic"]
    assert real_flags.backends.cudnn.benchmark == before["cudnn_benchmark"]
    # the pair restore failed; its entry value is honestly NOT claimed restored
    assert evidence["restore"]["state_after_restore"]["deterministic_algorithms"]["value"] is False


# -- unsupported and failing public getters stay distinct from real False ------


def scope_context(tmp_path):
    return {"rank": 0, "world_size": 1, "output": str(tmp_path),
            "parameters": {"action": "controls"}}


def test_unsupported_public_apis_are_recorded_not_defaulted_to_false(tmp_path):
    fake = SimpleNamespace(backends=SimpleNamespace())  # no cudnn module, no methods
    scope = ExecutionPolicyScope(context=scope_context(tmp_path), contract=make_contract(),
                                 torch_module=fake)
    scope.observe("adapter_prepare")
    assert scope.ok
    values = scope.samples[-1]["values"]
    assert all(state["status"] == "unsupported" for state in values.values())
    assert not any(state.get("value") is False for state in values.values())  # not real False
    scope.finalize()  # nothing was touched, nothing to restore; evidence persists
    evidence = json.loads((tmp_path / "execution-policy-rank-0.json").read_text())
    assert evidence["restore"]["skipped"] and not evidence["restore"]["failures"]
    assert not evidence["applied_baselines"]


class BrokenCudnn:
    def __init__(self, fail_after=None):
        self.fail_after = fail_after
        self.reads = 0
        self._deterministic = False
        self._benchmark = False

    @property
    def deterministic(self):
        return self._deterministic

    @deterministic.setter
    def deterministic(self, value):
        self._deterministic = value

    @property
    def benchmark(self):
        self.reads += 1
        if self.fail_after is not None and self.reads > self.fail_after:
            raise RuntimeError("unreadable policy")
        return self._benchmark

    @benchmark.setter
    def benchmark(self, value):
        self._benchmark = value


def fake_torch(cudnn):
    return SimpleNamespace(
        backends=SimpleNamespace(cudnn=cudnn),
        are_deterministic_algorithms_enabled=lambda: False,
        is_deterministic_algorithms_warn_only_enabled=lambda: False,
        use_deterministic_algorithms=lambda *a, **k: None)


def test_explicit_baseline_on_an_unreadable_field_is_refused(tmp_path):
    fake = fake_torch(BrokenCudnn(fail_after=0))
    contract = make_contract(baselines={"cudnn_benchmark": True})
    with pytest.raises(ExecutionPolicyError, match="read_error.*never treated as satisfied"):
        execution_policy.attach(scope_context(tmp_path), {"execution_policy": contract.model_dump()},
                                None, torch_module=fake)
    # the refusal itself leaves a durable record; nothing defaulted, nothing applied
    record = json.loads((tmp_path / "execution-policy-rank-0.json").read_text())
    assert record["entry_failure"]
    assert record["entry_state"]["cudnn_benchmark"]["status"] == "read_error"
    assert "value" not in record["entry_state"]["cudnn_benchmark"]

    unsupported = fake_torch(SimpleNamespace())
    with pytest.raises(ExecutionPolicyError, match="unsupported"):
        execution_policy.attach(
            scope_context(tmp_path),
            {"execution_policy": make_contract(baselines={"cudnn_deterministic": True}).model_dump()},
            None, torch_module=unsupported)


def test_inherit_on_an_unreadable_field_records_it_without_inventing_a_value(tmp_path):
    fake = fake_torch(BrokenCudnn(fail_after=0))
    scope = ExecutionPolicyScope(context=scope_context(tmp_path), contract=make_contract(),
                                 torch_module=fake)
    scope.observe("adapter_import")
    assert scope.ok  # nothing to compare against; the honest record keeps the read error
    sample = scope.samples[-1]["values"]
    assert sample["cudnn_benchmark"]["status"] == "read_error"
    assert "value" not in sample["cudnn_benchmark"]
    scope.finalize()
    assert (tmp_path / "execution-policy-rank-0.json").is_file()


def test_field_readable_at_entry_then_failing_is_a_violation_not_silence(tmp_path):
    fake = fake_torch(BrokenCudnn(fail_after=1))
    scope = ExecutionPolicyScope(context=scope_context(tmp_path), contract=make_contract(),
                                 torch_module=fake)
    scope.observe("adapter_import")  # the second read of benchmark fails
    assert not scope.ok
    violation = scope.violations[0]
    assert violation["kind"] == "policy_read_error" and violation["expected"] is False
    assert violation["actual"] is None and "unreadable" in violation["error"]


def test_unresolved_contract_in_a_frozen_request_is_refused_at_the_worker(tmp_path):
    unresolved = make_contract(status="unresolved", questions=["?"]).model_dump(mode="json")
    with pytest.raises(ValueError, match="unresolved execution_policy"):
        execution_policy.attach(scope_context(tmp_path), {"execution_policy": unresolved},
                                None, torch_module=SimpleNamespace())


# -- one real CPU LocalExecutor worker endpoint --------------------------------

REAL_ENTRY = r'''
import json
from pathlib import Path

ADAPTER_CLEAN = """import torch
def prepare(context, request):
    return {}
def reset(state):
    pass
def run(state):
    return torch.tensor([1., 2.])
def observe(state, result):
    return result
def metrics(state, result, elapsed_ms):
    return {"elapsed_ms": elapsed_ms,
            "det_algorithms": float(torch.are_deterministic_algorithms_enabled())}
def models(state):
    return {}
"""

ADAPTER_DRIFT = """import torch
def prepare(context, request):
    torch.backends.cudnn.benchmark = True
    return {}
def reset(state):
    pass
def run(state):
    return torch.tensor([1., 2.])
def observe(state, result):
    return result
def metrics(state, result, elapsed_ms):
    return {"elapsed_ms": elapsed_ms}
def models(state):
    return {}
"""

def run(context):
    from kernel_optimizer.project.evaluation import worker_entry
    root = Path(context["output"])
    scenario = context["parameters"]["scenario"]
    contract = json.loads(context["parameters"]["contract"])
    adapter = root / ("adapter-%s.py" % scenario)
    adapter.write_text(ADAPTER_CLEAN if scenario == "clean" else ADAPTER_DRIFT)
    request = {"quality": {"atol": 0, "rtol": 0}, "objective": {"name": "elapsed_ms"},
               "continuous_steps": 2, "warmup": 0, "repeats": 3,
               "execution_policy": contract}
    inner = {"device": "cpu", "rank": context["rank"], "world_size": 1, "output": str(root),
             "parameters": {"adapter": str(adapter), "request": request, "action": "controls"}}
    return worker_entry(inner)
'''


def test_real_cpu_worker_endpoint_runs_success_and_violation_endpoints(tmp_path):
    """Two predefined endpoints through the actual LocalExecutor CPU worker.

    A fresh worker process gives a REAL entry state (no assumed defaults): the
    violation's expected value is read back from that process's own evidence.
    CPU semantics only; not CUDA, process-group or performance evidence.
    """
    entry = tmp_path / "entry.py"
    entry.write_text(REAL_ENTRY)
    outcomes = {}
    for scenario, contract in (
            ("clean", make_contract(baselines={"deterministic_algorithms": True},
                                    permissions=(("cudnn_benchmark", (True,)),))),
            ("drift", make_contract())):
        run = tmp_path / f"run-{scenario}"
        receipt = LocalExecutor().run(ExecutionRequest(
            entry=entry, cwd=tmp_path, output=run, lease_dir=tmp_path / "leases",
            worker_timeout_s=240, parameters={"scenario": scenario,
                                              "contract": contract.model_dump_json()}))
        assert receipt["status"] == "passed", receipt
        rank = json.loads((run / "rank-0.json").read_text())
        assert rank["status"] == "passed"
        result = rank["result"]
        evidence = json.loads((run / "execution-policy-rank-0.json").read_text())
        assert evidence["rank"] == 0 and evidence["action"] == "controls"
        outcomes[scenario] = (result, evidence)

    result, evidence = outcomes["clean"]
    assert result["valid"] is True
    assert result["execution_policy"]["status"] == "ok"
    assert result["samples"][0]["det_algorithms"] == 1.0  # workload saw the applied baseline
    applied = {item["field"]: item for item in evidence["applied_baselines"]}
    assert applied["deterministic_algorithms"]["value"] is True
    assert evidence["restore"]["failures"] == []
    restored = {field: state["value"] for field, state
                in evidence["restore"]["state_after_restore"].items() if state["status"] == "ok"}
    assert restored == {field: state["value"] for field, state
                        in evidence["entry_state"].items() if state["status"] == "ok"}

    result, evidence = outcomes["drift"]
    assert result["valid"] is False
    assert result["failure"] == "execution_policy_baseline_violated"
    violation = result["execution_policy"]["violations"][0]
    assert violation["field"] == "cudnn_benchmark"
    assert violation["stage"] == "adapter_prepare" and violation["rank"] == 0
    # inherit means the REAL worker entry value, read from this process's record
    assert violation["expected"] == evidence["entry_state"]["cudnn_benchmark"]["value"]
    assert violation["expected"] is not None and violation["actual"] is True
    assert evidence["violations"] == result["execution_policy"]["violations"]


def test_two_rank_cpu_cleanup_violation_reaches_both_verdicts(tmp_path):
    """Real Gloo processes; no GPU, fake receipt or simulated consensus."""
    import subprocess
    import sys
    adapter = tmp_path / "adapter.py"
    adapter.write_text(CLEAN_ADAPTER)
    candidate = tmp_path / "candidate.py"
    candidate.write_text('''def build(context):
    import torch
    if context["rank"] == 1:
        context["resources"].register(
            lambda: setattr(torch.backends.cudnn, "benchmark", True), label="rank-one-test")
    parent = context["references"]["invoke"]
    return {"invoke": lambda actual: parent(actual)}
''')
    (tmp_path / "contract.json").write_text(make_contract(
        baselines={"cudnn_benchmark": False}).model_dump_json())
    program = tmp_path / "ranks.py"
    program.write_text('''import json,sys
from pathlib import Path
from datetime import timedelta
import torch
from kernel_optimizer.project.evaluation import worker_entry
root=Path(sys.argv[1]);rank=int(sys.argv[2]);out=root/f"rank-{rank}";out.mkdir()
torch.distributed.init_process_group("gloo",init_method="file://"+str(root/"rendezvous"),
    rank=rank,world_size=2,timeout=timedelta(seconds=30))
try:
    request={"quality":{"atol":0,"rtol":0},"objective":{"name":"elapsed_ms"},
        "warmup":0,"repeats":3,"continuous_steps":2,
        "execution_policy":json.loads((root/"contract.json").read_text())}
    bundle={"id":"cleanup","file":str(root/"candidate.py"),"parameters":{},
        "expected_calls":["invoke"],"specs":[{"id":"invoke","kind":"project",
        "target":"project.invoke","phase":"run"}]}
    result=worker_entry({"rank":rank,"world_size":2,"device":"cpu","output":str(out),
        "parameters":{"action":"candidate_diagnostics","adapter":str(root/"adapter.py"),
        "request":request,"bundles":[bundle]}})
    probe=torch.tensor(rank+1);torch.distributed.all_reduce(probe)
    assert probe.item()==3
    (out/"result.json").write_text(json.dumps(result))
finally:
    torch.distributed.destroy_process_group()
''')
    processes = []
    with (tmp_path / "rank-0.log").open("wb") as a, (tmp_path / "rank-1.log").open("wb") as b:
        try:
            for rank, log in enumerate((a, b)):
                processes.append(subprocess.Popen([sys.executable, "-B", str(program), str(tmp_path), str(rank)],
                    stdout=log, stderr=subprocess.STDOUT))
            for process in processes:
                assert process.wait(timeout=60) == 0
        finally:
            for process in processes:
                if process.poll() is None:
                    process.kill()
                process.wait()
    results = [json.loads((tmp_path / f"rank-{rank}/result.json").read_text()) for rank in range(2)]
    assert all(result["valid"] is False for result in results)
    assert not results[0]["execution_policy"]["violations"]
    assert results[1]["execution_policy"]["violations"][0]["stage"] == "cleanup"
    assert all(result["execution_policy"]["final_rank_consensus_valid"] is False for result in results)
