"""Explicit same-session continuation of an authentication-interrupted fidelity report.

No automatic retry, model/provider fallback, fresh generation, or evaluator rewrite.
All private artifacts and the existing session must remain on the deployment server.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile

import httpx

from kernel_optimizer.agents.sandbox import Sandbox
from kernel_optimizer.config import load_config
from kernel_optimizer.project.agents import ProjectAgents
from kernel_optimizer.project.generation_snapshot import load, public_settings
from kernel_optimizer.project.runtime_config import project_agent_config
from kernel_optimizer.runtime.execution import write_json
from kernel_optimizer.runtime.provenance import framework_source
from kernel_optimizer.store.run_store import RunStore
from kernel_optimizer.wiring import Runtime, _sandbox_extra_config
from scripts.experiments.v7_review_prepared_fidelity import digest, validate

CONTINUATION = (
    "The provider interrupted the previous response with an authentication error. "
    "Continue the original report-only assessment in this same session and directory, "
    "using the existing inspected evidence and files. Preserve the original instructions, "
    "frozen inputs, output schema and scope. Do not restart completed work, repair the "
    "evaluator, change the task, or run GPU work. No new semantic feedback is supplied."
)


def read(path):
    return json.loads(path.read_bytes())


def credential_update(old, current, *, authentication_restored=False):
    """Allow only existing provider options.apiKey values to change, never routing/tools."""
    candidate = copy.deepcopy(old)
    candidate["provider"] = copy.deepcopy(current.get("provider", {}))
    stripped = copy.deepcopy(candidate)
    changes = []
    for provider, value in old.get("provider", {}).items():
        old_key = value.get("options", {}).get("apiKey")
        new_key = candidate.get("provider", {}).get(provider, {}).get("options", {}).get("apiKey")
        if old_key != new_key:
            if not all(isinstance(key, str) and key and not key.startswith("{") for key in (old_key, new_key)):
                raise ValueError("Continuation requires an explicit inline credential replacement")
            stripped["provider"][provider]["options"]["apiKey"] = old_key
            changes.append(provider)
    if stripped != old:
        raise ValueError("Provider, model, tools or other settings changed beyond credentials")
    if not changes and not authentication_restored:
        raise ValueError("Credentials are unchanged; do not retry the failed authentication")
    return candidate, changes


def validate_authentication_check(path, config, current):
    """An explicit recent successful check can establish recovery without key rotation.

    This receipt is operator evidence, not an independent signature or a future
    availability guarantee. It is hashed into the new continuation protocol.
    """
    value = read(path)
    provider = config.agents.default_model.split("/", 1)[0]
    options = current.get("provider", {}).get(provider, {}).get("options", {})
    checked = datetime.fromisoformat(value["recorded_at"])
    if checked.tzinfo is None:
        raise ValueError("Authentication check timestamp needs a timezone")
    age = (datetime.now(timezone.utc) - checked).total_seconds()
    expected = {
        "schema_version": "provider-authentication-check.v1",
        "model": config.agents.default_model,
        "base_url_sha256": hashlib.sha256(options.get("baseURL", "").rstrip("/").encode()).hexdigest(),
        "credential_sha256": hashlib.sha256(options.get("apiKey", "").encode()).hexdigest(),
        "http_status": 200, "completion_received": True,
    }
    if not options.get("apiKey") or not -5 <= age <= 900 or any(value.get(k) != v for k, v in expected.items()):
        raise ValueError("Authentication check is stale, unsuccessful or for different deployment credentials")


def preflight(assessment, config, auth_check=None):
    if (assessment / "fidelity-result.json").exists():
        raise ValueError("Assessment already has a result")
    snapshots = list((assessment / "generation-snapshots").glob("*.json"))
    if len(snapshots) != 1:
        raise ValueError("This continuation requires one original generation snapshot")
    saved, _, files = load(snapshots[0])
    if saved["role"] != "project-fidelity" or saved["outputs"] != ["fidelity.json"] or not saved["fresh_session"]:
        raise ValueError("Not an original report-only fidelity generation")
    if saved["framework_source"] != framework_source():
        raise ValueError("Framework source changed")
    if (saved["model"], saved["agent"]) != (config.agents.default_model, config.opencode.agent):
        raise ValueError("Model or agent changed")
    sb = Path(saved["sandbox"])
    if not sb.resolve().is_relative_to((assessment / "sandboxes").resolve()):
        raise ValueError("Sandbox is outside the original assessment")
    if (sb / "fidelity.json").exists():
        raise ValueError("A draft report exists; review it before any continuation")
    for name, raw in files.items():
        if (sb / name).read_bytes() != raw:
            raise ValueError("Frozen input changed: " + name)
    protocol = read(assessment / "fidelity-protocol.json")
    if read(assessment / "preservation.json")["all_unchanged"] is not True:
        raise ValueError("Original preservation check failed")
    for name, sha in protocol["critical_before"].items():
        if digest(Path(name)) != sha:
            raise ValueError("Protected input changed: " + name)
    old = read(sb / "opencode.json")
    if public_settings(old) != saved["tool_model_settings"]:
        raise ValueError("Original sandbox settings changed")
    current = _sandbox_extra_config(config)
    if auth_check is not None:
        validate_authentication_check(auth_check, config, current)
    updated, providers = credential_update(old, current, authentication_restored=auth_check is not None)
    return saved, sb, protocol, updated, providers


def authentication_failure(history, session):
    """Check the live session's last message, without exposing response bodies/headers."""
    if not isinstance(history, list) or not history:
        raise ValueError("Original session history unavailable")
    info = history[-1].get("info", {})
    error = info.get("error") or {}
    data = error.get("data") or {}
    if info.get("sessionID") != session or info.get("role") != "assistant":
        raise ValueError("Original session identity or latest message changed")
    if data.get("statusCode") not in (401, 403) or data.get("isRetryable") is not False:
        raise ValueError("Latest session result is not a non-retryable authentication failure")
    return {"message": info.get("id"), "status": data["statusCode"], "is_retryable": False}


def replace_private_config(path, value):
    # Atomic replace also splits a possible hardlink; never overwrite its shared inode.
    descriptor, temporary = tempfile.mkstemp(prefix=".credential-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def continue_assessment(assessment, output, config, auth_check=None):
    saved, sb, protocol, updated, providers = preflight(assessment, config, auth_check)
    if output.exists():
        raise FileExistsError("Use a fresh continuation output")
    # One claim prevents concurrent or accidental repeat submissions. Never clear it
    # after an exception: a timeout may have occurred after the provider received work.
    claim = assessment / "fidelity-continuation-claim.json"
    with claim.open("x", encoding="utf-8") as stream:
        json.dump({"output": str(output), "session": saved["session"]}, stream)
    store = RunStore.create(output.parent, output.name, {"kind": "fidelity-authentication-continuation"})
    original_config = (sb / "opencode.json").read_bytes()
    old_config_ref = store.put_artifact(original_config)
    write_json(output / "continuation-protocol.json", {
        "original_assessment": str(assessment), "session": saved["session"], "sandbox": str(sb),
        "original_snapshot": saved["id"], "framework_source": saved["framework_source"],
        "original_config_ref": old_config_ref, "credential_providers": providers,
        "authentication_check": {"path": str(auth_check), "sha256": digest(auth_check)} if auth_check else None,
        "continuation_prompt_sha256": hashlib.sha256(CONTINUATION.encode()).hexdigest(),
        "scope": "One same-session report continuation after credential replacement or explicitly verified authentication recovery; no fresh generation, semantic feedback, GPU or acceptance change.",
    })
    try:
        if providers:
            replace_private_config(sb / "opencode.json", updated)
        with Runtime(config, log_dir=output) as runtime:
            with httpx.Client(base_url=runtime.client.base_url, timeout=15) as client:
                response = client.get(f"/session/{saved['session']}/message", params={"directory": str(sb)})
                response.raise_for_status()
                history = response.json()
            failure = authentication_failure(history, saved["session"])
            history_ref = store.put_artifact(json.dumps(history))
            store.append("FIDELITY_SESSION_CONTINUED", {"original_snapshot": saved["id"],
                "session": saved["session"], "history_ref": history_ref, "failure": failure})
            agents = ProjectAgents(runtime, store)
            directory, receipt = agents._complete(
                "project-fidelity", Sandbox(sb), saved["session"], CONTINUATION,
                ("fidelity.json",), lambda path: validate(path / "fidelity.json"), False,
                fresh_session=False, prepared_prompt=True)
        decision = validate(directory / "fidelity.json")
        write_json(output / "fidelity-result.json", {"decision": decision.model_dump(), "agent": receipt})
        return decision.verdict
    except Exception as error:
        # The actual exception stays private; public receipts contain no provider body.
        error_ref = store.put_artifact(str(error))
        write_json(output / "continuation-failure.json", {"error_type": type(error).__name__, "private_error_ref": error_ref})
        raise RuntimeError("Fidelity continuation failed; preserved private failure receipt") from None
    finally:
        unchanged = {name: digest(Path(name)) == sha for name, sha in protocol["critical_before"].items()}
        for name, entry in saved["files"].items():
            unchanged[str(sb / name)] = digest(sb / name) == entry["sha256"]
        write_json(output / "preservation.json", {"files": unchanged, "all_unchanged": all(unchanged.values())})
        if not all(unchanged.values()):
            raise ValueError("Continuation changed protected inputs")


def main():
    parser = argparse.ArgumentParser(__doc__)
    for name in ("assessment", "config", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--override", action="append", default=[])
    parser.add_argument("--auth-check", type=Path)
    args = parser.parse_args()
    config = project_agent_config(load_config(args.config, args.override))
    if config.usage.mode == "disabled":
        config.usage.mode = "observe_only"
    verdict = continue_assessment(args.assessment, args.output, config, args.auth_check)
    print(json.dumps({"status": "assessment_recorded", "verdict": verdict}))


if __name__ == "__main__":
    main()
