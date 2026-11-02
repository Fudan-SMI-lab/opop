import copy
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from kernel_optimizer.agents.sandbox import SandboxFactory
from kernel_optimizer.config import AppConfig
from kernel_optimizer.project.generation_snapshot import capture
from kernel_optimizer.runtime.execution import write_json
from kernel_optimizer.store.run_store import RunStore
from scripts.experiments import v7_continue_interrupted_fidelity as module


@pytest.fixture
def setup(tmp_path, monkeypatch):
    # No real credentials, provider calls, installed model imports or CUDA.
    monkeypatch.setattr(module, "framework_source", lambda: {"fixture": "same-source"})
    monkeypatch.setattr("kernel_optimizer.project.generation_snapshot.framework_source", module.framework_source)
    config = AppConfig()
    config.agents.default_model = "fixture/test"
    config.opencode.launch_cwd = str(tmp_path)
    config.opencode.sandbox_extra_config = {"provider": {"fixture": {
        "options": {"apiKey": "old-test-value", "baseURL": "https://fixture.invalid/v1"},
        "models": {"test": {"limit": {"output": 100}}}}}}
    store = RunStore.create(tmp_path, "original", {})
    sb = SandboxFactory(store.run_dir / "sandboxes", config.opencode.sandbox_extra_config).create("assessment")
    sb.write_input("inputs/request.json", '{"frozen": true}')
    sb.write_input("inputs/worker-environment.json", '{"python": "fixture-python"}')
    snapshot = capture(store, sb.root, role="project-fidelity", session="original-session",
        prompt="Original unchanged report request", outputs=("fidelity.json",), config=config, fresh=True)
    source = tmp_path / "adapter.py"
    source.write_text("unchanged baseline")
    write_json(store.run_dir / "fidelity-protocol.json", {"critical_before": {str(source): module.digest(source)}})
    write_json(store.run_dir / "preservation.json", {"all_unchanged": True})
    config.opencode.sandbox_extra_config["provider"]["fixture"]["options"]["apiKey"] = "new-test-value"
    return SimpleNamespace(config=config, assessment=store.run_dir, sb=sb.root, source=source,
        snapshot=snapshot, output=tmp_path / "continued")


def history(status=401, session="original-session", retryable=False):
    return [{"info": {"id": "failed-message", "sessionID": session, "role": "assistant",
        "error": {"data": {"statusCode": status, "isRetryable": retryable,
            "responseHeaders": {"secret": "must-not-be-returned"}, "responseBody": "private"}}}}]


def test_preflight_requires_actual_credential_change_without_any_requests(setup):
    config = setup.config
    saved, sb, _, updated, providers = module.preflight(setup.assessment, config)
    assert saved["session"] == "original-session" and sb == setup.sb and providers == ["fixture"]
    assert module.read(sb / "opencode.json")["provider"]["fixture"]["options"]["apiKey"] == "old-test-value"
    config.opencode.sandbox_extra_config["provider"]["fixture"]["options"]["apiKey"] = "old-test-value"
    with pytest.raises(ValueError, match="unchanged"):
        module.preflight(setup.assessment, config)
    assert not setup.output.exists()
    assert not (setup.assessment / "fidelity-continuation-claim.json").exists()


@pytest.mark.parametrize("mutation", ["endpoint", "model", "tools", "source", "input", "draft", "core"])
def test_continuation_rejects_changed_experiment_before_submission(setup, mutation, monkeypatch):
    if mutation == "endpoint":
        setup.config.opencode.sandbox_extra_config["provider"]["fixture"]["options"]["baseURL"] = "https://other.invalid"
    elif mutation == "model":
        setup.config.agents.default_model = "another/model"
    elif mutation == "tools":
        config = module.read(setup.sb / "opencode.json")
        config["permission"] = {"*": "deny"}
        write_json(setup.sb / "opencode.json", config)
    elif mutation == "source":
        setup.source.write_text("modified")
    elif mutation == "input":
        (setup.sb / "inputs/request.json").write_text("changed")
    elif mutation == "draft":
        (setup.sb / "fidelity.json").write_text("draft")
    elif mutation == "core":
        monkeypatch.setattr(module, "framework_source", lambda: {"fixture": "changed"})
    with pytest.raises(ValueError):
        module.continue_assessment(setup.assessment, setup.output, setup.config)
    assert not setup.output.exists()


@pytest.mark.parametrize("facts", [history(429), history(401, "different"), history(401, retryable=True), [], [{"info": {"role": "user"}}]])
def test_only_latest_same_session_authentication_failure_is_eligible(facts):
    with pytest.raises(ValueError):
        module.authentication_failure(facts, "original-session")
    assert module.authentication_failure(history(), "original-session") == {
        "message": "failed-message", "status": 401, "is_retryable": False}


def fake_runtime(setup, monkeypatch, *, fail=False):
    calls = []

    class Client:
        base_url = "http://fixture.invalid"

        def create_session(self, *args):
            raise AssertionError("Must reuse original session")

        def prompt(self, session, prompt, *, directory, **kwargs):
            calls.append((session, prompt, directory))
            if fail:
                return SimpleNamespace(error="private-provider-error", provider_failure={"status": 401})
            write_json(directory / "fidelity.json", {"verdict": "unresolved", "findings": [
                {"dimension": name, "status": "unresolved", "evidence": ["fixture only"], "rationale": "Not live evidence"}
                for name in sorted(module.validate.__globals__["DIMENSIONS"])], "limitations": ["CPU fixture"]})
            return SimpleNamespace(error=None, message_id="continued-message")

        def collect_usage(self, *args):
            return {}

    class Runtime:
        def __init__(self, config, **kwargs):
            self.cfg, self.client = config, Client()

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    class HTTP:
        def __init__(self, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def get(self, path, **kwargs):
            assert path == "/session/original-session/message"
            return SimpleNamespace(raise_for_status=lambda: None, json=lambda: history())

    monkeypatch.setattr(module, "Runtime", Runtime)
    monkeypatch.setattr(module.httpx, "Client", HTTP)
    return calls


def test_same_session_continuation_preserves_original_and_frozen_bytes(setup, monkeypatch):
    calls = fake_runtime(setup, monkeypatch)
    original_config = (setup.sb / "opencode.json").read_bytes()
    original_snapshot = setup.snapshot.read_bytes()
    assert module.continue_assessment(setup.assessment, setup.output, setup.config) == "unresolved"
    assert calls == [("original-session", module.CONTINUATION, setup.sb)]
    assert setup.snapshot.read_bytes() == original_snapshot
    assert setup.source.read_text() == "unchanged baseline"
    assert module.read(setup.output / "preservation.json")["all_unchanged"]
    assert not (setup.assessment / "fidelity-result.json").exists()
    protocol = module.read(setup.output / "continuation-protocol.json")
    store = RunStore.open(setup.output)
    assert store.get_artifact(protocol["original_config_ref"]) == original_config
    receipt = module.read(setup.output / "fidelity-result.json")["agent"]
    assert receipt["session"] == "original-session" and receipt["contract_repairs"] == 0
    snapshot = module.read(Path(receipt["generation_snapshots"][0]))
    assert not snapshot["fresh_session"] and snapshot["history_status"] == "recorded"


def test_second_auth_failure_is_not_retried_or_called_a_result(setup, monkeypatch):
    calls = fake_runtime(setup, monkeypatch, fail=True)
    with pytest.raises(RuntimeError, match="preserved private failure"):
        module.continue_assessment(setup.assessment, setup.output, setup.config)
    assert len(calls) == 1
    assert not (setup.output / "fidelity-result.json").exists()
    assert (setup.assessment / "fidelity-continuation-claim.json").exists()
    failure = module.read(setup.output / "continuation-failure.json")
    assert "private-provider-error" not in json.dumps(failure)
    assert RunStore.open(setup.output).get_artifact(failure["private_error_ref"]) == b"private-provider-error"


def test_existing_claim_prevents_second_submission(setup, monkeypatch):
    calls = fake_runtime(setup, monkeypatch)
    (setup.assessment / "fidelity-continuation-claim.json").write_text("existing claim")
    with pytest.raises(FileExistsError):
        module.continue_assessment(setup.assessment, setup.output, setup.config)
    assert not calls and not setup.output.exists()


def test_atomic_credential_replacement_does_not_modify_shared_inode(tmp_path):
    original = tmp_path / "shared.json"
    original.write_text('{"value": "old"}')
    link = tmp_path / "sandbox.json"
    os.link(original, link)
    module.replace_private_config(link, {"value": "new"})
    assert module.read(original) == {"value": "old"}
    assert module.read(link) == {"value": "new"}
    assert original.stat().st_ino != link.stat().st_ino


def auth_receipt(setup):
    options = setup.config.opencode.sandbox_extra_config["provider"]["fixture"]["options"]
    value = {"schema_version": "provider-authentication-check.v1",
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "model": setup.config.agents.default_model,
        "base_url_sha256": hashlib.sha256(options["baseURL"].encode()).hexdigest(),
        "credential_sha256": hashlib.sha256(options["apiKey"].encode()).hexdigest(),
        "http_status": 200, "completion_received": True}
    path = setup.assessment / "auth-check.json"
    write_json(path, value)
    return path


def test_explicit_successful_auth_check_allows_same_key_without_config_write(setup, monkeypatch):
    setup.config.opencode.sandbox_extra_config["provider"]["fixture"]["options"]["apiKey"] = "old-test-value"
    check = auth_receipt(setup)
    before = (setup.sb / "opencode.json").read_bytes()
    inode = (setup.sb / "opencode.json").stat().st_ino
    calls = fake_runtime(setup, monkeypatch)
    assert module.continue_assessment(setup.assessment, setup.output, setup.config, check) == "unresolved"
    assert len(calls) == 1 and calls[0][0] == "original-session"
    assert (setup.sb / "opencode.json").read_bytes() == before
    assert (setup.sb / "opencode.json").stat().st_ino == inode
    protocol = module.read(setup.output / "continuation-protocol.json")
    assert protocol["credential_providers"] == []
    assert protocol["authentication_check"]["sha256"] == module.digest(check)


@pytest.mark.parametrize("change", ["key", "model", "endpoint", "expired", "future", "failed", "no_completion"])
def test_auth_receipt_cannot_bypass_deployment_or_result_checks(setup, change):
    check = auth_receipt(setup)
    value = module.read(check)
    if change in {"key", "endpoint"}:
        value["credential_sha256" if change == "key" else "base_url_sha256"] = "wrong"
    elif change == "model":
        value["model"] = "other/model"
    elif change in {"expired", "future"}:
        value["recorded_at"] = (datetime.now(timezone.utc) + timedelta(seconds=-901 if change == "expired" else 10)).isoformat()
    elif change == "failed":
        value["http_status"] = 401
    elif change == "no_completion":
        value["completion_received"] = False
    write_json(check, value)
    with pytest.raises(ValueError, match="Authentication check"):
        module.continue_assessment(setup.assessment, setup.output, setup.config, check)
    assert not setup.output.exists()
