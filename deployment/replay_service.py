"""Deployment-only, manifest-allowlisted replay service. No inference."""
import hashlib
import json
import os
from pathlib import Path
import re

from starlette.applications import Starlette
from starlette.responses import FileResponse, PlainTextResponse
from starlette.routing import Route

MIME = {'.html': 'text/html', '.mp4': 'video/mp4', '.webm': 'video/webm',
        '.css': 'text/css', '.js': 'text/javascript'}


def safe_name(name):
    if not isinstance(name, str) or not name or len(name) > 500:
        raise ValueError('Invalid replay path')
    if not all(re.fullmatch(r'[A-Za-z0-9_-][A-Za-z0-9_. -]*', p) and p not in ('.', '..') for p in name.split('/')):
        raise ValueError('Unsafe replay path')
    if Path(name).suffix.lower() not in MIME:
        raise ValueError('Unsupported replay file type')
    return name


def regular_file(root, name):
    p = root
    for part in name.split('/'):
        p = p / part
        if p.is_symlink():
            raise ValueError('Symlinks are not allowed in replay assets')
    if not p.is_file() or not p.resolve().is_relative_to(root):
        raise ValueError('Replay asset missing or outside root')
    return p


def sha256(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def create_app(root=None, manifest_path=None):
    root = Path(root or os.environ['COURTVISION_RESEARCH_ROOT']).resolve(strict=True)
    manifest_path = Path(manifest_path or os.environ['COURTVISION_REPLAY_MANIFEST'])
    if not root.is_dir() or manifest_path.is_symlink() or not manifest_path.is_file():
        raise ValueError('Invalid replay root or manifest')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest.get('schema') != 'courtvision_deployment_replay_v1' or not isinstance(manifest.get('files'), list):
        raise ValueError('Invalid replay manifest')
    allowed = {}
    for entry in manifest['files']:
        name = safe_name(entry['path'])
        if name in allowed or not re.fullmatch(r'[0-9a-f]{64}', entry['sha256']):
            raise ValueError('Duplicate path or invalid checksum')
        p = regular_file(root, name)
        if sha256(p) != entry['sha256']:
            raise ValueError('Replay asset checksum mismatch')
        allowed[name] = entry['sha256']

    async def health(request):
        return PlainTextResponse('ok', headers={'Cache-Control': 'no-store'})

    async def replay(request):
        name = request.path_params['name']
        if name not in allowed:
            return PlainTextResponse('Not found', status_code=404)
        try:
            p = regular_file(root, name)
        except (OSError, ValueError):
            return PlainTextResponse('Not found', status_code=404)
        return FileResponse(p, media_type=MIME[p.suffix.lower()], headers={
            'Cache-Control': 'private, no-store', 'X-Content-Type-Options': 'nosniff',
        })

    return Starlette(routes=[Route('/_health', health), Route('/{name:path}', replay, methods=['GET', 'HEAD'])])
