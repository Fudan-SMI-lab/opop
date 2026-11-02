"""Project role configuration; actual GPU work belongs to UUID-bound workers."""
import importlib.metadata
import os
from pathlib import Path
import platform
import sys


def framework_import_root() -> Path:
    """Root of the framework package THIS process actually imports.

    Identity comes from the imported module's own file, never a configured,
    inherited or guessed checkout path: this module IS
    ``kernel_optimizer/project/runtime_config.py``, so its grandparent holds the
    ``kernel_optimizer`` package that is really serving imports here. A source
    checkout (``<checkout>/src``), a wheel installed into ``site-packages`` and
    an editable install all resolve correctly with no hardcoded paths --
    ``runtime/execution.py`` and ``project/candidate_check.py`` already use this
    same anchor for their subprocess bindings.
    """
    return Path(__file__).resolve().parents[2]


def _agent_import_binding(configured: str) -> str:
    """PYTHONPATH that keeps the server's python subprocesses on this framework.

    The owned agent server can inherit or be configured with a PYTHONPATH that
    points at a DIFFERENT framework checkout (observed: session
    ses_e627b8695ffeBcGJrjl3o48AW4 imported kernel_optimizer.project.binding
    from opop-v6 while the controller ran on opop-v7). Supplying the worker
    executable alone does not fix module resolution: PYTHONPATH precedes
    site-packages, so a python launched from a sandbox keeps importing the
    foreign tree and then inspects and tests the wrong framework. Prepending
    the actually-imported root makes this controller's framework win for every
    python the server launches, from any working directory.

    Every other entry is preserved, never replaced: unrelated dependency paths
    on a configured or inherited PYTHONPATH must stay importable. Relative
    entries -- including the empty component, which means the current directory
    -- are resolved against THIS process's cwd at configuration time, because
    the server and its role subprocesses run with other working directories
    and a relative entry would silently change meaning there. Duplicates
    collapse, first occurrence first, which is what makes repeated
    configuration idempotent.
    """
    entries = [str(framework_import_root())]
    entries.extend(str(Path(entry or ".").resolve())
                   for entry in (configured.split(os.pathsep) if configured else []))
    return os.pathsep.join(dict.fromkeys(entries))


def worker_environment():
    """LocalExecutor uses this interpreter; do not inspect another system env."""
    return {"executor": "LocalExecutor", "python": sys.executable, "python_version": platform.python_version(),
            "prefix": sys.prefix, "platform": platform.platform(),
            "framework_import_root": str(framework_import_root()),
            "packages": dict(sorted((d.metadata["Name"], d.version) for d in importlib.metadata.distributions()
                                    if d.metadata.get("Name"))),
            "inspection_policy": "Use this Python for CPU/API/source inspection. GPU measurements remain in the framework's leased workers."}


def project_agent_config(config):
    """Project-only server configuration; the caller's config and process env are untouched.

    Explicit permissions still take precedence over the inherited permission
    block, GPU visibility stays hidden by default, and legacy callers that
    never use this function see no change at all.

    BOUNDARY, stated truthfully rather than claimed fixed: these settings reach
    only a server the harness itself launches -- OpencodeServer.start layers
    ``server_env`` onto the child process environment. When
    ``opencode.server_url`` points at an externally supplied server, that
    process was started by someone else and this dictionary cannot reconfigure
    it; the operator owning that server must export the same interpreter and
    import binding there. The dictionary is still built uniformly, so an owned
    restart or replacement server inherits the binding.
    """
    result = config.model_copy(deep=True)
    # Project agents inspect unfamiliar libraries; inherit legacy execution/read
    # permissions without inheriting its blanket web-documentation denial.
    # Explicit deployment overrides still take precedence; legacy callers do not
    # use this project-only configuration function.
    from kernel_optimizer.agents.sandbox import PERMISSION_CONFIG
    permissions = result.opencode.sandbox_extra_config.get("permission", {})
    if isinstance(permissions, dict):
        result.opencode.sandbox_extra_config["permission"] = {
            **PERMISSION_CONFIG["permission"], "webfetch": "allow", **permissions}
    result.opencode.server_env.setdefault("CUDA_VISIBLE_DEVICES", "")
    interpreter_dir = str(Path(sys.executable).parent)
    current_path = result.opencode.server_env.get("PATH", os.environ.get("PATH", ""))
    if current_path.split(os.pathsep)[0] != interpreter_dir:
        result.opencode.server_env["PATH"] = interpreter_dir + os.pathsep + current_path
    # Same layering as PATH above: a configured PYTHONPATH supplies the entries,
    # an inherited one is used when nothing is configured, and both are only
    # ever PRECEDED by the framework root this controller actually imports --
    # never truncated, so unrelated dependency paths keep working.
    current_pythonpath = result.opencode.server_env.get("PYTHONPATH", os.environ.get("PYTHONPATH", ""))
    result.opencode.server_env["PYTHONPATH"] = _agent_import_binding(current_pythonpath)
    result.opencode.server_env["OPOP_WORKER_PYTHON"] = sys.executable
    if sys.prefix != sys.base_prefix:
        result.opencode.server_env["VIRTUAL_ENV"] = sys.prefix
    return result
