"""Acquire one explicitly selected official wheel and plan, but never install, a replacement.

The plan names a single wheel/build chosen before execution. All other installed
versions are constrained. No version fallback, import probe, model execution,
environment mutation or automatic retry is performed.
"""
from __future__ import annotations

import argparse
import base64
import csv
from datetime import datetime, timezone
from email.parser import BytesParser
import hashlib
from html.parser import HTMLParser
import importlib.metadata as md
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from urllib.parse import urljoin, urlparse, unquote, parse_qs
import zipfile

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


class Links(HTMLParser):
    def __init__(self):
        super().__init__(); self.links = []

    def handle_starttag(self, tag, attrs):
        if tag == 'a':
            self.links.extend(v for k, v in attrs if k == 'href')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--plan', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    spec = json.loads(args.plan.read_bytes())
    args.output.mkdir(parents=True, exist_ok=False)
    result = {'started_at': datetime.now(timezone.utc).isoformat(), 'installation': False,
              'model_execution': False, 'plan_sha256': digest(args.plan)}
    try:
        name = canonicalize_name(spec['name'])
        distributions = {canonicalize_name(d.metadata['Name']): d for d in md.distributions()}
        versions = {n: d.version for n, d in distributions.items()}
        assert versions[name] == spec['previous_version']
        metadata = {n: hashlib.sha256(d.read_text('METADATA').encode()).hexdigest()
                    for n, d in distributions.items()}
        (args.output / 'installed-before.json').write_text(json.dumps({'versions': versions, 'metadata': metadata}, indent=2))
        base = urlparse(spec['index_url'])
        assert base.scheme == 'https' and base.hostname == spec['official_host'] and not base.query
        env = {**os.environ, 'PYTHONPATH': '', 'PYTHONNOUSERSITE': '1', 'CUDA_VISIBLE_DEVICES': ''}
        assert not any(env.get(k) for k in ['http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'LD_LIBRARY_PATH'])
        def acquire(url, path):
            assert not path.exists()
            with (args.output / 'download.log').open('ab') as log:
                rc = subprocess.run(['/usr/bin/curl', '--fail', '--silent', '--show-error', '--location',
                                     '--proto', '=https', '--proto-redir', '=https', '--retry', '0',
                                     '--connect-timeout', '30', '--max-time', '900', '--output', str(path), url],
                                    env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT).returncode
            if rc:
                raise RuntimeError(f'Public artifact transfer failed: curl {rc}')
        index = args.output / 'official-index.html'
        acquire(spec['index_url'], index)
        parser = Links(); parser.feed(index.read_text())
        links = [urljoin(spec['index_url'], x) for x in parser.links
                 if unquote(urlparse(x).path).rsplit('/', 1)[-1] == spec['filename']]
        assert len(links) == 1, 'Exact declared wheel absent or ambiguous; no fallback'
        url = urlparse(links[0]); assert url.scheme == 'https' and url.hostname == spec['official_host'] and not url.query
        published = parse_qs(url.fragment).get('sha256', [None])[0]
        target = Path(spec['artifact_directory']) / spec['filename']
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_suffix(target.suffix + '.partial')
        assert not target.exists() and not partial.exists(), 'Inspect existing artifact/partial before continuation'
        acquire(url._replace(fragment='').geturl(), partial)
        actual = digest(partial)
        if published:
            assert actual == published, 'Published SHA256 mismatch'
        with zipfile.ZipFile(partial) as archive:
            assert archive.testzip() is None
            meta_paths = [x for x in archive.namelist() if x.endswith('.dist-info/METADATA')]
            assert len(meta_paths) == 1
            wheel_metadata = BytesParser().parsebytes(archive.read(meta_paths[0]))
            assert canonicalize_name(wheel_metadata['Name']) == name and wheel_metadata['Version'] == spec['version']
            record = meta_paths[0].rsplit('/', 1)[0] + '/RECORD'
            verified = 0
            for member, checksum, size in csv.reader(io.StringIO(archive.read(record).decode())):
                if not checksum:
                    assert member == record
                    continue
                algorithm, encoded = checksum.split('=', 1)
                data = archive.read(member)
                assert len(data) == int(size)
                assert base64.urlsafe_b64encode(hashlib.new(algorithm, data).digest()).decode().rstrip('=') == encoded
                verified += 1
            expanded = sum(x.file_size for x in archive.infolist())
            requirements = wheel_metadata.get_all('Requires-Dist', [])
        with partial.open('rb') as f:
            os.fsync(f.fileno())
        os.link(partial, target); partial.unlink()
        result['artifact'] = {'path': str(target), 'bytes': target.stat().st_size, 'sha256': actual,
                              'published_sha256': published, 'record_entries': verified, 'expanded_bytes': expanded,
                              'url': url._replace(fragment='').geturl(),
                              'provenance': 'Official HTTPS exact index link; local SHA/CRC/RECORD are not an independent signature.'}
        projected = {**versions, name: spec['version']}
        reverse = []
        for n, dist in distributions.items():
            for raw in dist.requires or []:
                req = Requirement(raw)
                if canonicalize_name(req.name) == name and (req.marker is None or req.marker.evaluate({'extra': ''})):
                    assert spec['version'] in req.specifier, f'Reverse requirement conflict: {n}: {raw}'
                    reverse.append({'distribution': n, 'requirement': raw})
        constraints = args.output / 'constraints.txt'
        constraints.write_text(''.join(f'{n}=={v}\n' for n, v in sorted(projected.items())))
        report = args.output / 'dependency-plan.json'
        cmd = [sys.executable, '-m', 'pip', 'install', '--dry-run', '--no-index', '--report', str(report),
               '--constraint', str(constraints), str(target)]
        with (args.output / 'dependency-resolution.log').open('wb') as log:
            rc = subprocess.run(cmd, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT).returncode
        result.update(returncode=rc, wheel_requirements=requirements, reverse_requirements=reverse)
        if rc == 0:
            planned = json.loads(report.read_bytes())['install']
            assert [(canonicalize_name(x['metadata']['name']), x['metadata']['version']) for x in planned] == [(name, spec['version'])]
        after = {canonicalize_name(d.metadata['Name']): (d.version, hashlib.sha256(d.read_text('METADATA').encode()).hexdigest()) for d in md.distributions()}
        assert after == {n: (versions[n], metadata[n]) for n in versions}, 'Installed metadata changed during dry-run'
        result.update(status='resolved_one_replacement_not_installed' if rc == 0 else 'dependency_resolution_failed',
                      unchanged_installed_packages=len(after), report_sha256=digest(report) if report.exists() else None)
        return rc
    except Exception as error:
        result.update(status='failed', error_type=type(error).__name__)
        raise
    finally:
        result['finished_at'] = datetime.now(timezone.utc).isoformat()
        (args.output / 'result.json').write_text(json.dumps(result, indent=2))


if __name__ == '__main__':
    sys.exit(main())
