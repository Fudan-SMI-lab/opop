import argparse
import hashlib
import importlib.util
import os
from pathlib import Path

import pytest

from kernel_optimizer.store.materialization import read_blob, store_blob, link_immutable_blob


def module():
    source = Path(__file__).resolve().parents[1] / 'scripts/experiments/v7_compress_reference_cache.py'
    spec = importlib.util.spec_from_file_location('reference_migration', source)
    value = importlib.util.module_from_spec(spec); spec.loader.exec_module(value)
    return value


def setup(tmp_path, monkeypatch):
    m = module()
    root = tmp_path / 'audit'; root.mkdir()
    cache = tmp_path / 'cache'; aliases = tmp_path / 'controls'
    raw = bytes(range(256)) * 1024
    source = store_blob(cache, raw); alias = aliases / source.name
    link_immutable_blob(source, alias)
    metadata = tmp_path / 'reference.pt'; metadata.write_bytes(b'frozen manifest')
    monkeypatch.setattr(m.subprocess, 'check_output', lambda *a, **k: '')
    # A full data mount requires durable bootstrap. Reclamation becomes visible
    # after old aliases are atomically replaced, as on a quota-backed filesystem.
    def capacity(path):
        free = 128 * 1024 * 1024 if path != cache or source.is_symlink() else 0
        return {'size_bytes': 128 * 1024 * 1024, 'available_bytes': free, 'used_bytes': 0}
    monkeypatch.setattr(m, 'disk', capacity)
    args = argparse.Namespace(root=root, cache=cache, aliases=[aliases],
                              bootstrap_dir=tmp_path/'bootstrap', protect=[metadata])
    return m, args, source, alias, metadata, raw


def test_bootstrap_migration_retains_paths_exact_bytes_and_shared_inode(tmp_path, monkeypatch):
    m, args, source, alias, metadata, raw = setup(tmp_path, monkeypatch)
    result = m.migrate(args)
    assert result['changed'] == 1 and result['protected_unchanged'] == 1
    assert read_blob(source) == read_blob(alias) == raw
    assert not source.is_symlink() and not alias.is_symlink()
    assert source.stat().st_ino == alias.stat().st_ino
    assert metadata.read_bytes() == b'frozen manifest'
    assert not args.bootstrap_dir.exists()


def test_interrupted_bootstrap_retains_every_alias_and_durable_recovery(tmp_path, monkeypatch):
    m, args, source, alias, metadata, raw = setup(tmp_path, monkeypatch)
    publish = m.publish
    def interrupt(staged, aliases, *, symlink=False):
        publish(staged, aliases, symlink=symlink)
        if symlink:
            raise RuntimeError('interruption after durable alias publication')
    monkeypatch.setattr(m, 'publish', interrupt)
    with pytest.raises(RuntimeError, match='interruption'):
        m.migrate(args)
    assert source.is_symlink() and alias.is_symlink()
    assert source.resolve().is_relative_to(args.bootstrap_dir)
    assert read_blob(source) == read_blob(alias) == raw
    assert metadata.read_bytes() == b'frozen manifest'
    assert (args.root/'RESTORE.md').exists() and (args.root/'plan.json').exists()
    assert 'prepared' in (args.root/'journal.jsonl').read_text()
