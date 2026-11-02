"""Acquire one declared public model inventory with streaming identity checks.

No model execution, package installation, alternate versions or transport retry.
Existing files are verified; interrupted prefixes remain for explicit review.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
from urllib.parse import quote


def identity(path: Path, entry: dict) -> dict:
    size = path.stat().st_size
    if size != entry['size']:
        raise ValueError('Pinned file size mismatch')
    sha = hashlib.sha256()
    git = hashlib.sha1(b'blob ' + str(size).encode() + b'\0')
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b''):
            sha.update(block)
            git.update(block)
    if entry.get('lfs'):
        expected = entry['lfs']['oid']
        actual = sha.hexdigest()
        if entry['lfs']['size'] != size:
            raise ValueError('LFS size differs from inventory')
        kind = 'published_lfs_sha256'
    else:
        expected, actual = entry['oid'], git.hexdigest()
        kind = 'published_git_blob_sha1'
    if actual != expected:
        raise ValueError('Pinned content identity mismatch')
    return {'bytes': size, 'sha256': sha.hexdigest(),
            'published_identity': {'kind': kind, 'value': actual}}


def declared_entries(plan: dict) -> list[dict]:
    if not re.fullmatch(r'[\w.-]+/[\w.-]+', plan['repo']):
        raise ValueError('Invalid public repository ID')
    if not re.fullmatch(r'[0-9a-f]{40}', plan['revision']):
        raise ValueError('An exact revision is required')
    entries = plan['inventory']
    names = set()
    for entry in entries:
        name = entry['path']
        p = PurePosixPath(name)
        if p.is_absolute() or '..' in p.parts or str(p) != name or name in names:
            raise ValueError('Invalid or duplicated inventory path')
        names.add(name)
        if not isinstance(entry['size'], int) or entry['size'] < 0:
            raise ValueError('Invalid declared size')
        expected = (entry.get('lfs') or {}).get('oid', entry['oid'])
        if not re.fullmatch(r'[0-9a-f]{64}' if entry.get('lfs') else r'[0-9a-f]{40}', expected):
            raise ValueError('Invalid published content identity')
    if not entries:
        raise ValueError('Empty inventory')
    return entries


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--target', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--download-environment', type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_bytes())
    entries = declared_entries(plan)
    settings = json.loads(args.download_environment.read_bytes())
    allowed = {'http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'NO_PROXY', 'no_proxy'}
    if not settings.keys() <= allowed or not all(isinstance(v, str) for v in settings.values()):
        raise ValueError('Only proxy environment keys are accepted')
    args.output.mkdir(parents=True, exist_ok=False)
    record = {'started_at': datetime.now(timezone.utc).isoformat(), 'status': 'started',
              'repo': plan['repo'], 'revision': plan['revision'],
              'plan_sha256': hashlib.sha256(args.plan.read_bytes()).hexdigest(), 'artifacts': [],
              'model_execution': False, 'package_installation': False,
              'transport': 'system curl TLS verification; zero retries; one request per missing declared file'}
    try:
        for entry in entries:
            target = args.target / entry['path']
            target.parent.mkdir(parents=True, exist_ok=True)
            reused = target.exists()
            if reused:
                checked = identity(target, entry)
            else:
                partial = target.with_name(target.name + '.partial')
                url = f"https://huggingface.co/{plan['repo']}/resolve/{plan['revision']}/{quote(entry['path'])}"
                # Exclusive creation preserves any earlier interrupted prefix.
                with partial.open('xb') as stream:
                    completed = subprocess.run([
                        '/usr/bin/curl', '--silent', '--show-error', '--location', '--fail',
                        '--retry', '0', '--connect-timeout', '30', '--max-time', '1800',
                        '--speed-limit', '1024', '--speed-time', '120',
                        '--proto', '=https', '--proto-redir', '=https', url],
                        env={**os.environ, **settings}, stdin=subprocess.DEVNULL,
                        stdout=stream, stderr=subprocess.PIPE)
                    stream.flush()
                    os.fsync(stream.fileno())
                (args.output / (target.name + '.download.log')).write_bytes(completed.stderr)
                if completed.returncode:
                    record.update(status='transport_failed_partial_retained',
                                  failed_path=entry['path'], curl_returncode=completed.returncode,
                                  partial_bytes=partial.stat().st_size)
                    return completed.returncode
                checked = identity(partial, entry)
                os.link(partial, target)  # Never replace a published immutable file.
                partial.unlink()
            record['artifacts'].append({'path': str(target), 'reused': reused, **checked})
            (args.output / 'progress.json').write_text(json.dumps(record, indent=2))
        record['status'] = 'complete_pinned_inventory_verified'
        return 0
    except Exception as exc:
        record.update(status='failed', error_type=type(exc).__name__)
        raise
    finally:
        record['finished_at'] = datetime.now(timezone.utc).isoformat()
        (args.output / 'result.json').write_text(json.dumps(record, indent=2))


if __name__ == '__main__':
    raise SystemExit(main())
