"""Resolve one public model revision and inventory its assets without weights.

This is acquisition planning, not an inference, environment or quality check.
The existing pinned-asset transport retains normal system TLS verification.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re

from v7_complete_pinned_model_assets import fetch, verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--download-environment', type=Path, required=True)
    args = parser.parse_args()
    if not re.fullmatch(r'[\w.-]+/[\w.-]+', args.repo):
        raise ValueError('Invalid public model ID')
    args.output.mkdir(parents=True, exist_ok=False)
    result = {'repo': args.repo, 'started_at': datetime.now(timezone.utc).isoformat(),
              'status': 'started', 'weights_downloaded': False,
              'model_executed': False, 'dependencies_changed': False}
    try:
        settings = json.loads(args.download_environment.read_bytes())
        allowed = {'http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY',
                   'ALL_PROXY', 'NO_PROXY', 'no_proxy'}
        if not settings.keys() <= allowed or not all(isinstance(v, str) for v in settings.values()):
            raise ValueError('Only proxy environment keys are accepted')
        env = {**os.environ, **settings}
        info_path = args.output / 'official-model-info.json'
        fetch('https://huggingface.co/api/models/' + args.repo, info_path, env,
              args.output / 'model-info-download.log')
        info = json.loads(info_path.read_bytes())
        revision = info['sha']
        if not re.fullmatch(r'[0-9a-f]{40}', revision):
            raise ValueError('Model API did not return an exact revision')
        result['revision'] = revision
        tree_path = args.output / 'official-tree.json'
        fetch(f'https://huggingface.co/api/models/{args.repo}/tree/{revision}?recursive=true',
              tree_path, env, args.output / 'tree-download.log')
        entries = [x for x in json.loads(tree_path.read_bytes()) if x['type'] == 'file']
        # Reject an incomplete tree instead of treating its partial size as a budget.
        expected = {x['rfilename'] for x in info['siblings']}
        if expected != {x['path'] for x in entries}:
            raise ValueError('Pinned tree differs from the model file inventory')
        config_entry = next(x for x in entries if x['path'] == 'config.json')
        config_path = args.output / 'config.json'
        fetch(f'https://huggingface.co/{args.repo}/resolve/{revision}/config.json',
              config_path, env, args.output / 'config-download.log')
        config_identity = verify(config_path.read_bytes(), config_entry)
        config = json.loads(config_path.read_bytes())
        result.update(status='revision_and_inventory_verified_no_weights',
                      inventory=[{k: x[k] for k in ('path', 'size', 'oid', 'lfs') if k in x}
                                 for x in entries],
                      all_file_bytes=sum(x['size'] for x in entries),
                      safetensors_bytes=sum(x['size'] for x in entries if x['path'].endswith('.safetensors')),
                      config_identity=config_identity, model_type=config.get('model_type'),
                      architectures=config.get('architectures'),
                      info_sha256=hashlib.sha256(info_path.read_bytes()).hexdigest(),
                      tree_sha256=hashlib.sha256(tree_path.read_bytes()).hexdigest(),
                      limits='Public metadata and Git/LFS content identities; no native ABI, GPU capacity, quality or speed proof.')
        return 0
    except Exception as exc:
        result.update(status='failed', error_type=type(exc).__name__)
        raise
    finally:
        result['finished_at'] = datetime.now(timezone.utc).isoformat()
        (args.output / 'result.json').write_text(json.dumps(result, indent=2))


if __name__ == '__main__':
    raise SystemExit(main())
