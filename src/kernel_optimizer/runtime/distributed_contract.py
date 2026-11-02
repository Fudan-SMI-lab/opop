"""Describe and validate the worker's process-group API without creating a group."""
from __future__ import annotations

import sys


DESCRIPTION = (
    "The backend passed by the framework worker to torch.distributed.init_process_group "
    "before importing the project adapter. This is a process-group transport, not the "
    "source application's launcher or engine-executor option; preserve those in workload. "
    "Null means the framework does not create a distributed worker group. Consult the "
    "actual deployment process_group facts; availability is not execution or quality proof."
)


def _distributed():
    import torch.distributed
    return torch.distributed


def process_group_capabilities() -> dict:
    try:
        dist = _distributed()
    except ImportError as error:
        return {"python": sys.executable, "description": DESCRIPTION,
                "available": False, "error_type": type(error).__name__, "backends": {}}
    available = dist.is_available()
    return {"python": sys.executable, "description": DESCRIPTION, "available": available,
            "backends": {str(name): bool(dist.is_backend_available(str(name)))
                         for name in dist.Backend.backend_list} if available else {},
            "scope": "Installed registry and availability only; no process group, CUDA work or model is initialized."}


def validate_process_group_backend(backend: str | None) -> None:
    if backend is None:
        return
    facts = process_group_capabilities()
    if facts["available"]:
        # Use PyTorch's own parser, including registered plugins and composite
        # device:backend syntax. Do not maintain an application/backend alias map.
        try:
            if _distributed().is_backend_available(backend):
                return
        except (ValueError, TypeError) as error:
            raise ValueError(f"Invalid worker process-group backend {backend!r}: {error}") from error
    available = sorted(name for name, enabled in facts["backends"].items() if enabled)
    raise ValueError(
        f"distributed_backend={backend!r} is unavailable for the worker's "
        f"torch.distributed.init_process_group in {facts['python']}. "
        f"Registered available names: {available}. {DESCRIPTION} No substitute was selected."
    )
