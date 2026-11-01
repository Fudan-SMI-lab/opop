"""Explicit complete-version validation must not start resource discovery."""
import argparse
import json
from types import SimpleNamespace

import pytest

from kernel_optimizer import project_cli
from kernel_optimizer.config import AppConfig
from kernel_optimizer.project import search, versioning
from kernel_optimizer.project.request import ProjectRequest


@pytest.fixture
def cli_run(tmp_path, monkeypatch):
    output = tmp_path / "run"
    output.mkdir()
    request = ProjectRequest(source_root=tmp_path, entry="entry.py", files=["entry.py"],
        goal="Reduce complete invocation latency", workload={"items": 7},
        objective={"name": "latency", "unit": "ms", "direction": "minimize"},
        quality={"atol": 1e-5, "rtol": 1e-5}, devices=["cpu"], lease_dir=tmp_path / "leases")
    path = output / "request.json"
    path.write_text(json.dumps(request.portable()), encoding="utf-8")
    events = []
    state = SimpleNamespace(id="frozen-parent")

    class Workflow:
        def __init__(self, config, actual, directory):
            assert actual == request and directory == output

        def prepare(self, *, feedback, resume):
            assert resume and feedback is None
            events.append("reuse-prepared")
            return {"status": "prepared", "revision": state.id}

    class Search:
        def __init__(self, config, directory):
            assert directory == output
            self.revisions = SimpleNamespace(current=lambda: state,
                recover=lambda: events.append("recover"))

        def discover(self):
            events.append("discover")
            state.id = "discovered-parent"

        def trial(self, **kwargs):
            events.append("trial")

    monkeypatch.setattr(project_cli, "load_config", lambda *args: AppConfig())
    monkeypatch.setattr(project_cli, "ProjectWorkflow", Workflow)
    monkeypatch.setattr(search, "ProjectSearch", Search)

    def args(*extra):
        parser = argparse.ArgumentParser()
        parser.add_argument("--config")
        parser.add_argument("--override", action="append", default=[])
        project_cli.add_project_parser(parser)
        return parser.parse_args(["--request", str(path), "--output", str(output), *extra])

    return output, events, state, args


@pytest.mark.parametrize("discovery", [None, {"revision": "outdated"}])
def test_promotion_uses_frozen_parent_without_discovery(cli_run, monkeypatch, discovery):
    output, events, state, args = cli_run
    if discovery is not None:
        (output / "discovery.json").write_text(json.dumps(discovery), encoding="utf-8")
    before = {p.name: p.read_bytes() for p in output.iterdir()}
    donor = output.parent / "accepted"

    def promote(actual, source, revision):
        assert source == donor and revision == "accepted-version"
        assert actual.revisions.current().id == "frozen-parent"
        events.append("original-promotion")

    monkeypatch.setattr(versioning, "promote_version", promote)
    assert project_cli.cmd_optimize_project(args("--promote-from", str(donor),
        "--promote-revision", "accepted-version")) == 0
    assert events == ["reuse-prepared", "recover", "original-promotion"]
    assert state.id == "frozen-parent"
    assert {p.name: p.read_bytes() for p in output.iterdir()} == before


def test_promotion_validation_error_is_not_repaired_by_discovery(cli_run, monkeypatch):
    output, events, _, args = cli_run

    def reject(*unused):
        events.append("original-promotion")
        raise ValueError("complete versions must share the same original anchor and frozen contract")

    monkeypatch.setattr(versioning, "promote_version", reject)
    with pytest.raises(ValueError, match="anchor and frozen contract"):
        project_cli.cmd_optimize_project(args("--promote-from", str(output.parent / "other-task")))
    assert events == ["reuse-prepared", "recover", "original-promotion"]


def test_ordinary_search_still_discovers_before_candidate_round(cli_run):
    _, events, state, args = cli_run
    assert project_cli.cmd_optimize_project(args("--resume", "--rounds", "1")) == 0
    assert events == ["reuse-prepared", "recover", "discover", "trial"]
    assert state.id == "discovered-parent"
