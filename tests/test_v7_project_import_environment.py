"""Project agent subprocesses must import the controller's actual framework.

Every test runs a REAL fresh interpreter from a foreign working directory with
a competing framework importable on PYTHONPATH -- the observed failure, where
the owned agent server carried a configured PYTHONPATH into another checkout
and role subprocesses inspected the wrong framework. Nothing here mocks path
construction: the child either imports the right package or it does not, and
failed child output is kept in the assertion message rather than discarded.
"""
import json
import os
from pathlib import Path
import subprocess
import sys

from kernel_optimizer.config import AppConfig
from kernel_optimizer.project.runtime_config import (
    framework_import_root,
    project_agent_config,
    worker_environment,
)

_PROBE_FRAMEWORK = (
    "import json, sys\n"
    "import kernel_optimizer\n"
    "print(json.dumps({'kernel_optimizer': kernel_optimizer.__file__,"
    " 'executable': sys.executable}))\n"
)
_PROBE_WITH_DEPENDENCY = (
    "import json, sys\n"
    "import kernel_optimizer\n"
    "import probe_dependency\n"
    "print(json.dumps({'kernel_optimizer': kernel_optimizer.__file__,"
    " 'executable': sys.executable, 'dependency': probe_dependency.IDENTITY}))\n"
)


def _make_foreign_framework(directory: Path) -> Path:
    """A competing kernel_optimizer package that fails loudly when imported."""
    package = directory / "kernel_optimizer"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(
        f"raise RuntimeError('wrong checkout imported: {directory.name}')\n", encoding="utf-8")
    return directory


def _make_dependency(directory: Path) -> Path:
    (directory / "probe_dependency").mkdir(parents=True)
    (directory / "probe_dependency" / "__init__.py").write_text(
        "IDENTITY = 'dependency-preserved'\n", encoding="utf-8")
    return directory


def _run_probe(pythonpath: str, cwd: Path, code: str) -> subprocess.CompletedProcess:
    # Layer the configured value over the inherited environment exactly the way
    # OpencodeServer.start builds the owned server's environment.
    env = {**os.environ, "PYTHONPATH": pythonpath}
    return subprocess.run([sys.executable, "-c", code], cwd=str(cwd), env=env,
                          capture_output=True, text=True, timeout=120)


def _report(result: subprocess.CompletedProcess) -> str:
    return f"rc={result.returncode}\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}"


def _imported_root(result: subprocess.CompletedProcess) -> Path:
    return Path(json.loads(result.stdout)["kernel_optimizer"]).resolve().parent.parent


def test_foreign_sandbox_subprocess_imports_controller_framework_not_configured_competitor(tmp_path):
    foreign = _make_foreign_framework(tmp_path / "old checkout")
    sandbox = tmp_path / "foreign sandbox"
    sandbox.mkdir()
    original = AppConfig()
    original.opencode.server_env["PYTHONPATH"] = os.pathsep.join([str(foreign), str(foreign)])
    configured = project_agent_config(original)

    # Control: the configured competing path alone really does capture the import.
    unfixed = _run_probe(str(foreign), sandbox, _PROBE_FRAMEWORK)
    assert unfixed.returncode != 0 and "wrong checkout imported" in unfixed.stderr

    fixed = _run_probe(configured.opencode.server_env["PYTHONPATH"], sandbox, _PROBE_FRAMEWORK)
    assert fixed.returncode == 0, _report(fixed)
    assert _imported_root(fixed) == framework_import_root()
    payload = json.loads(fixed.stdout)
    assert payload["executable"] == sys.executable
    assert configured.opencode.server_env["OPOP_WORKER_PYTHON"] == sys.executable
    # The caller's configured value is untouched; unrelated guarantees survive.
    assert original.opencode.server_env["PYTHONPATH"] == os.pathsep.join([str(foreign), str(foreign)])
    assert configured.opencode.sandbox_extra_config["permission"]["webfetch"] == "allow"
    assert configured.opencode.server_env["CUDA_VISIBLE_DEVICES"] == ""


def test_inherited_competing_pythonpath_is_bound_without_dropping_it(tmp_path, monkeypatch):
    foreign = _make_foreign_framework(tmp_path / "inherited checkout")
    sandbox = tmp_path / "another sandbox"
    sandbox.mkdir()
    monkeypatch.setenv("PYTHONPATH", str(foreign))
    configured = project_agent_config(AppConfig())
    entries = configured.opencode.server_env["PYTHONPATH"].split(os.pathsep)
    assert str(foreign) in entries  # inherited path preserved, only preceded
    result = _run_probe(configured.opencode.server_env["PYTHONPATH"], sandbox, _PROBE_FRAMEWORK)
    assert result.returncode == 0, _report(result)
    assert _imported_root(result) == framework_import_root()


def test_configured_pythonpath_supplies_entries_over_inherited_ones(tmp_path, monkeypatch):
    configured_dir = _make_foreign_framework(tmp_path / "configured checkout")
    dependency = _make_dependency(tmp_path / "deps")
    monkeypatch.setenv("PYTHONPATH", str(_make_foreign_framework(tmp_path / "inherited checkout")))
    original = AppConfig()
    original.opencode.server_env["PYTHONPATH"] = os.pathsep.join([str(configured_dir), str(dependency)])
    entries = project_agent_config(original).opencode.server_env["PYTHONPATH"].split(os.pathsep)
    assert entries == [str(framework_import_root()), str(configured_dir), str(dependency)]


def test_relative_duplicate_and_empty_entries_resolve_dedupe_and_stay_importable(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # controller cwd when the configuration is built
    dependency = _make_dependency(tmp_path / "deps")
    foreign = _make_foreign_framework(tmp_path / "foreign checkout")
    sandbox = tmp_path / "foreign sandbox"
    sandbox.mkdir()
    original = AppConfig()
    original.opencode.server_env["PYTHONPATH"] = os.pathsep.join(
        ["deps", "", str(dependency), "deps", str(foreign)])

    configured = project_agent_config(original)
    entries = configured.opencode.server_env["PYTHONPATH"].split(os.pathsep)
    assert all(Path(entry).is_absolute() for entry in entries)
    assert entries.count(str(dependency)) == 1 and str(foreign) in entries
    assert entries[0] == str(framework_import_root())
    assert str(tmp_path) in entries  # the empty component is the controller cwd, frozen

    # From a DIFFERENT cwd, the resolved dependency still imports and the
    # framework still binds: relative semantics survived the cwd change.
    result = _run_probe(configured.opencode.server_env["PYTHONPATH"], sandbox, _PROBE_WITH_DEPENDENCY)
    assert result.returncode == 0, _report(result)
    payload = json.loads(result.stdout)
    assert payload["dependency"] == "dependency-preserved"
    assert _imported_root(result) == framework_import_root()


def test_repeat_configuration_is_idempotent_with_a_single_binding(tmp_path):
    foreign = _make_foreign_framework(tmp_path / "repeat checkout")
    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    original = AppConfig()
    original.opencode.server_env["PYTHONPATH"] = str(foreign)
    once = project_agent_config(original)
    twice = project_agent_config(once)
    again = project_agent_config(original)
    assert once.opencode.server_env == twice.opencode.server_env == again.opencode.server_env
    entries = twice.opencode.server_env["PYTHONPATH"].split(os.pathsep)
    assert entries.count(str(framework_import_root())) == 1
    assert twice.opencode.server_env["PATH"].split(os.pathsep).count(str(Path(sys.executable).parent)) == 1
    result = _run_probe(twice.opencode.server_env["PYTHONPATH"], sandbox, _PROBE_FRAMEWORK)
    assert result.returncode == 0, _report(result)
    assert _imported_root(result) == framework_import_root()


def test_caller_config_and_process_environment_are_not_mutated(tmp_path, monkeypatch):
    foreign = _make_foreign_framework(tmp_path / "caller checkout")
    monkeypatch.setenv("PYTHONPATH", str(foreign))
    original = AppConfig()
    original.opencode.server_env["PATH"] = "/unrelated/python"
    before = original.model_dump(mode="json")
    configured = project_agent_config(original)
    assert configured is not original
    assert original.model_dump(mode="json") == before
    assert os.environ["PYTHONPATH"] == str(foreign)
    assert "PYTHONPATH" not in original.opencode.server_env


def test_worker_environment_names_framework_source_without_leaking_environment_values(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", "/sentinel/not-for-reports")
    facts = worker_environment()
    assert facts["framework_import_root"] == str(framework_import_root())
    assert (Path(facts["framework_import_root"]) / "kernel_optimizer").is_dir()
    assert set(facts) == {"executor", "python", "python_version", "prefix", "platform",
                          "framework_import_root", "packages", "inspection_policy"}
    assert not any("sentinel" in str(value) for value in facts.values())
    json.dumps(facts)  # serializes into inputs/worker-environment.json unchanged
    # Behavioral: the named root alone reproduces the same framework import.
    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    result = _run_probe(facts["framework_import_root"], sandbox, _PROBE_FRAMEWORK)
    assert result.returncode == 0, _report(result)
    assert _imported_root(result) == framework_import_root()


def test_external_server_url_keeps_the_local_dictionary_uniform(tmp_path):
    """server_env reaches only a server the harness launches itself.

    An externally supplied server keeps whatever environment its own operator
    started it with; this local dictionary cannot reconfigure that process.
    The honest claim pinned here is the weaker one: the built dictionary stays
    uniform, so an owned (re)start or replacement server inherits the binding.
    """
    foreign = _make_foreign_framework(tmp_path / "external checkout")
    owned_cfg = AppConfig()
    external_cfg = AppConfig()
    external_cfg.opencode.server_url = "http://127.0.0.1:1"
    for cfg in (owned_cfg, external_cfg):
        cfg.opencode.server_env["PYTHONPATH"] = str(foreign)
    owned = project_agent_config(owned_cfg)
    external = project_agent_config(external_cfg)
    assert external.opencode.server_env == owned.opencode.server_env
