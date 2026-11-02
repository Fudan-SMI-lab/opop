"""Authoring checks must use saved code and the ordinary worker without accepting it."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from kernel_optimizer.project.candidate_check import capability, check


@pytest.fixture
def harness(tmp_path, monkeypatch):
    from kernel_optimizer.project import search, measurement
    output = tmp_path / "run"; output.mkdir()
    (output / "request.json").write_text('{"frozen": true}')
    (output / "discovery.json").write_text('{"revision": "parent"}')
    generated = tmp_path / "candidate"; generated.mkdir()
    (generated / "candidate.py").write_text('def build(context):\n    return {}\n')
    (generated / "proposal.json").write_text(json.dumps({
        "implementation": "library", "replacement_calls": ["call"], "rationale": "actual implementation",
        "setup_work": "none", "quality_risks": [], "parameter_space": {}}))
    parent = SimpleNamespace(id="parent"); calls=[]; events=[]
    class Bundle:
        def model_copy(self, *, update):
            calls.append(("parameters", update)); return self
    class Revisions:
        def current(self): return parent
        def stage(self, bundle):
            calls.append(("stage", bundle)); return SimpleNamespace(id="staged")
    class Search:
        def __init__(self, config, path):
            assert path == output
            self.output=output; self.revisions=Revisions()
            self.store=SimpleNamespace(append=lambda *a: events.append(a))
        def bundle_from_outputs(self, directory, selection, selected_parent, discovery, ident):
            assert directory != generated
            assert (directory/"candidate.py").read_bytes() == (generated/"candidate.py").read_bytes()
            assert selection["affected_calls"] == ["call"]
            assert selected_parent is parent and discovery["revision"] == parent.id
            calls.append(("bundle", ident)); return Bundle(), {}
        def execute(self, revision, name, action):
            calls.append(("execute", action))
            return {"status": "failed", "ranks": [{"rank": 0, "status": "failed", "error": "real binding failure"}]}
    monkeypatch.setattr(search, "ProjectSearch", Search)
    monkeypatch.setattr(measurement, "valid_run", lambda run: run["status"] == "passed")
    instance=Search(None, output)
    selection={"scope":"region","groups":["g"],"affected_calls":["call"]}
    advertised=json.loads(capability(instance, parent, selection, output/"trials"/"t"))
    context=Path(advertised["command"][-3])
    return generated, context, calls, events, parent


def test_failure_is_saved_without_publication_or_retry(harness):
    generated, context, calls, events, _ = harness
    result=check(context, generated, {})
    assert result["status"] == "failed" and not result["accepted"]
    assert result["current_unchanged"] and not result["quality_valid"]
    assert [c for c in calls if c[0] == "execute"] == [("execute", "evaluate")]
    assert result["artifacts"]["candidate.py"] == hashlib.sha256((generated/"candidate.py").read_bytes()).hexdigest()
    assert json.loads(Path(result["worker_result"]).read_text())["ranks"][0]["error"] == "real binding failure"
    assert [e[0] for e in events] == ["PROJECT_CANDIDATE_CHECK_STARTED", "PROJECT_CANDIDATE_CHECK_FINISHED"]


def test_passing_worker_is_not_an_acceptance(harness, monkeypatch):
    from kernel_optimizer.project.search import ProjectSearch
    generated, context, _, _, _=harness
    monkeypatch.setattr(ProjectSearch,"execute",lambda *args:{"status":"passed","ranks":[]})
    result=check(context,generated,{})
    assert result["quality_valid"] and result["current_unchanged"]
    assert result["accepted"] is False


def test_stale_parent_never_runs_worker(harness):
    generated, context, calls, _, parent=harness
    parent.id="different"
    with pytest.raises(ValueError,match="parent changed"):
        check(context,generated,{})
    assert not calls


def test_undeclared_parameters_preserve_failed_artifacts(harness):
    generated, context, calls, _, _=harness
    result=check(context,generated,{"invented": 3})
    assert result["status"] == "failed" and "declared domains" in result["error"]
    assert not calls
    assert Path(result["result_path"]).with_name("candidate.py").exists()


def test_syntax_failure_is_retained_before_gpu(harness):
    generated, context, calls, _, _=harness
    (generated/"candidate.py").write_text("def invalid syntax")
    result=check(context,generated,{})
    assert result["status"] == "failed" and "SyntaxError" in result["error"]
    assert not calls


def test_advertised_command_uses_controller_checkout_from_foreign_sandbox(tmp_path):
    """Exercise the delivered argv, including a conflicting cwd and PYTHONPATH."""
    output = tmp_path / "run with spaces"
    output.mkdir()
    for name in ("request.json", "discovery.json"):
        (output / name).write_text("{}")
    foreign = tmp_path / "old checkout"
    package = foreign / "kernel_optimizer"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("raise RuntimeError('wrong checkout imported')\n")
    advertised = json.loads(capability(SimpleNamespace(output=output),
                                      SimpleNamespace(id="parent"), {}, output / "trial"))
    command = advertised["command"]
    # The old -m command resolves this foreign package instead of v7.
    env = {**os.environ, "PYTHONPATH": str(foreign), "PYTHONNOUSERSITE": "1"}
    failed = subprocess.run([sys.executable, "-m", "kernel_optimizer.project.candidate_check", "--help"],
                            cwd=foreign, env=env, capture_output=True, text=True)
    assert failed.returncode != 0 and "wrong checkout imported" in failed.stderr
    actual = subprocess.run([*command, "--help"], cwd=foreign, env=env,
                            capture_output=True, text=True)
    assert actual.returncode == 0, actual.stderr
    assert "--context" in actual.stdout and "--candidate" in actual.stdout
    # There is no shell interpretation; saved-candidate cwd and argv survive.
    assert command[-2:] == ["--candidate", "."]
    assert not (output / "trial" / "candidate-checks").exists()
