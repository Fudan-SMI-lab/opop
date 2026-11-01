"""Fetch explicitly selected missing files from a fixed public model revision.

No model imports, dependency installation, source changes, or version retries.
Hub Git blob IDs verify small non-LFS files; LFS SHA256 verifies LFS files.
Existing files are verified and never replaced. Interrupted partials remain.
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

import requests


def now():
    return datetime.now(timezone.utc).isoformat()


def fetch(url: str, output: Path, download_env: dict | None, log: Path):
    if download_env is None:
        with output.open('xb') as stream:
            with requests.get(url, stream=True, timeout=(15, 30)) as response:
                response.raise_for_status()
                for block in response.iter_content(1024 * 1024):
                    stream.write(block)
            stream.flush()
            os.fsync(stream.fileno())
    else:
        with output.open('xb') as stream:
            result = subprocess.run(['/usr/bin/curl', '--silent', '--show-error',
                '--location', '--fail', '--retry', '0', '--connect-timeout', '15',
                '--max-time', '60', '--proto', '=https', '--proto-redir', '=https', url],
                env=download_env, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.PIPE)
            stream.flush()
            os.fsync(stream.fileno())
        log.write_bytes(result.stderr)
        if result.returncode:
            raise RuntimeError(f'Public asset transport failed: curl exit {result.returncode}')


def verify(data: bytes, entry: dict):
    if len(data) != entry['size']:
        raise ValueError('Pinned asset size mismatch')
    sha = hashlib.sha256(data).hexdigest()
    git = hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest()
    if entry.get('lfs'):
        if sha != entry['lfs']['oid']:
            raise ValueError('LFS SHA256 mismatch')
        identity = {'kind': 'published_lfs_sha256', 'value': sha}
    else:
        if git != entry['oid']:
            raise ValueError('Git blob identity mismatch')
        identity = {'kind': 'published_git_blob_sha1', 'value': git}
    return {'bytes': len(data), 'sha256': sha, 'published_identity': identity}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', required=True)
    parser.add_argument('--revision', required=True)
    parser.add_argument('--target', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--files', nargs='+', required=True)
    parser.add_argument('--download-environment', type=Path,
                        help='Server-only proxy keys, applied only to native curl public downloads.')
    args = parser.parse_args()
    if not re.fullmatch(r'[0-9a-f]{40}', args.revision):
        raise ValueError('Use an exact commit')
    if not re.fullmatch(r'[\w.-]+/[\w.-]+', args.repo):
        raise ValueError('Invalid public repository ID')
    for name in args.files:
        p = PurePosixPath(name)
        if p.is_absolute() or '..' in p.parts or str(p) != name:
            raise ValueError('Asset must be a relative repository path')
    args.output.mkdir(parents=True, exist_ok=False)
    record = {'started_at': now(), 'repo': args.repo, 'revision': args.revision,
              'artifacts': [], 'model_execution': False, 'status': 'started'}
    try:
        download_env = None
        if args.download_environment:
            settings = json.loads(args.download_environment.read_bytes())
            allowed = {'http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'NO_PROXY', 'no_proxy'}
            if not settings.keys() <= allowed or not all(isinstance(v, str) for v in settings.values()):
                raise ValueError('Only explicit proxy environment keys are supported')
            download_env = {**os.environ, **settings}
            record['download_environment_sha256'] = hashlib.sha256(args.download_environment.read_bytes()).hexdigest()
            record['transport'] = 'native curl, system TLS verification, zero retries, public downloads only'
        base = 'https://huggingface.co/' + args.repo
        index_url = 'https://huggingface.co/api/models/' + args.repo + '/tree/' + args.revision + '?recursive=true'
        index_path = args.output / 'official-tree.json'
        fetch(index_url, index_path, download_env, args.output / 'tree-download.log')
        index = index_path.read_bytes()
        record['tree_sha256'] = hashlib.sha256(index).hexdigest()
        entries = {x['path']: x for x in json.loads(index) if x['type'] == 'file'}
        # Validate the entire declared selection before changing any asset path.
        selected = [entries[n] for n in args.files]
        for entry in selected:
            name = entry['path']
            target = args.target / name
            if target.exists():
                info = verify(target.read_bytes(), entry)
                info['reused'] = True
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                partial = target.with_name(target.name + '.partial')
                url = base + '/resolve/' + args.revision + '/' + quote(name)
                fetch(url, partial, download_env, args.output / (target.name + '.download.log'))
                info = verify(partial.read_bytes(), entry)
                os.link(partial, target)
                partial.unlink()
                info['reused'] = False
            info['path'] = str(target)
            record['artifacts'].append(info)
            (args.output / 'progress.json').write_text(json.dumps(record, indent=2))
        record['status'] = 'selected_original_assets_verified'
        return 0
    except Exception as error:
        record.update(status='failed', error_type=type(error).__name__)
        raise
    finally:
        record['finished_at'] = now()
        (args.output / 'result.json').write_text(json.dumps(record, indent=2))


if __name__ == '__main__':
    raise SystemExit(main())
