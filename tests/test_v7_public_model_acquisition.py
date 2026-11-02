import hashlib
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location('model_acquisition', Path(__file__).resolve().parents[1] / 'scripts/experiments/v7_acquire_public_model_assets.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


@pytest.mark.parametrize('lfs', [False, True])
def test_streamed_identity_matches_complete_archive(tmp_path, lfs):
    data = bytes(range(256)) * 40000  # Cross the 8 MiB streaming boundary.
    path = tmp_path / 'asset'
    path.write_bytes(data)
    entry = {'path': 'asset', 'size': len(data), 'oid': hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest()}
    if lfs:
        entry['lfs'] = {'size': len(data), 'oid': hashlib.sha256(data).hexdigest()}
    assert module.identity(path, entry)['sha256'] == hashlib.sha256(data).hexdigest()
    path.write_bytes(b'!' + data[1:])
    with pytest.raises(ValueError, match='content identity'):
        module.identity(path, entry)


@pytest.mark.parametrize('name', ['../escape', '/outside', 'a/../escape'])
def test_inventory_rejects_paths_outside_target(name):
    plan = {'repo': 'Public/Model', 'revision': 'a' * 40,
            'inventory': [{'path': name, 'size': 1, 'oid': 'b' * 40}]}
    with pytest.raises(ValueError, match='inventory path'):
        module.declared_entries(plan)
