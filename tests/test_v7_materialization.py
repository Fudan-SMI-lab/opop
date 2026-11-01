import errno
import hashlib
from pathlib import Path

import pytest

from kernel_optimizer.agents.sandbox import Sandbox
from kernel_optimizer.project.agents import ProjectAgents
from kernel_optimizer.store.materialization import materialize
from kernel_optimizer.store.run_store import RunStore


def test_shared_cache_and_sandbox_writes_are_independent(tmp_path, monkeypatch):
    cache = tmp_path / "shared"
    monkeypatch.setenv("KERNEL_OPT_ARTIFACT_CACHE", str(cache))
    raw = b"original evidence\n" * 4096
    a = RunStore.create(tmp_path, "a", {})
    b = RunStore.create(tmp_path, "b", {})
    ref = a.put_artifact(raw)
    assert b.put_artifact(raw) == ref
    target = tmp_path / "sandbox" / "inputs" / "evidence.json"
    a.materialize_artifact(ref, target)
    paths = [cache / ref[7:], a.artifacts_dir / ref[7:], b.artifacts_dir / ref[7:], target]
    assert all(p.read_bytes() == raw for p in paths)
    assert len({p.stat().st_ino for p in paths[:-1]}) == 1
    assert paths[-1].stat().st_ino != paths[0].stat().st_ino
    with target.open("r+b") as stream:
        stream.write(b"changed!")
    assert all(p.read_bytes() == raw for p in paths[:-1])
    assert len(list(cache.iterdir())) == 1


def test_project_agent_inputs_use_exact_artifact_bytes(tmp_path):
    store = RunStore.create(tmp_path, "run", {})
    agent = object.__new__(ProjectAgents)
    agent.store = store
    sandbox = Sandbox(tmp_path / "sandbox")
    raw = "Unicode 通信 evidence\n".encode()
    agent._write_input(sandbox, "inputs/request.json", raw)
    path = sandbox.root / "inputs/request.json"
    ref = "sha256:" + hashlib.sha256(raw).hexdigest()
    assert path.read_bytes() == store.get_artifact(ref) == raw
    with pytest.raises(ValueError, match="escapes sandbox"):
        agent._write_input(sandbox, "../escape", raw)


def test_unsupported_reflink_copies_without_aliasing(tmp_path, monkeypatch):
    fcntl = pytest.importorskip("fcntl")
    def unsupported(*args):
        raise OSError(errno.EOPNOTSUPP, "not supported")
    monkeypatch.setattr(fcntl, "ioctl", unsupported)
    source = tmp_path / "source"; source.write_bytes(b"evidence")
    target = tmp_path / "target"
    assert materialize(source, target) == "copy"
    target.write_bytes(b"new")
    assert source.read_bytes() == b"evidence"


def test_disk_failure_preserves_existing_destination(tmp_path, monkeypatch):
    fcntl = pytest.importorskip("fcntl")
    def full(*args):
        raise OSError(errno.ENOSPC, "full")
    monkeypatch.setattr(fcntl, "ioctl", full)
    source = tmp_path / "source"; source.write_bytes(b"new")
    target = tmp_path / "target"; target.write_bytes(b"old")
    with pytest.raises(OSError) as error:
        materialize(source, target)
    assert error.value.errno == errno.ENOSPC
    assert target.read_bytes() == b"old"
    assert not list(tmp_path.glob(".materialize-*"))
