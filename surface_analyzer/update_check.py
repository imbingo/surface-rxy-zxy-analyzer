"""Read the stable host release manifest without downloading an installer."""

import json
import re
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

RELEASES_URL = 'https://github.com/imbingo/surface-rxy-zxy-analyzer/releases'
MANIFEST_URL = f'{RELEASES_URL}/latest/download/update_manifest.json'
MAX_MANIFEST_BYTES = 64 * 1024


def version_parts(version):
    match = re.fullmatch(r'V?(\d+)\.(\d+)\.(\d+)(?:\.(\d+))?', str(version), re.ASCII | re.IGNORECASE)
    if not match:
        raise ValueError('版本号格式无效。')
    major, minor, patch, trial = match.groups()
    return (int(major), int(minor), int(patch), int(trial) if trial is not None else 0)


def _manifest_version():
    request = Request(MANIFEST_URL, headers={'User-Agent': 'Surface-Rxy-ZXY-Analyzer'})
    with urlopen(request, timeout=8) as response:
        payload = response.read(MAX_MANIFEST_BYTES + 1)
    if len(payload) > MAX_MANIFEST_BYTES:
        raise ValueError('更新清单超过预期大小。')
    manifest = json.loads(payload.decode('utf-8-sig'))
    if (not isinstance(manifest, dict) or manifest.get('schema_version') != 1
            or manifest.get('product') != 'Surface Rxy ZXY Analyzer'
            or manifest.get('channel') != 'stable'
            or manifest.get('artifact_type') != 'full_installer'):
        raise ValueError('无法识别正式版更新清单。')
    return version_parts(manifest.get('version'))


def _release_page_version():
    request = Request(f'{RELEASES_URL}/latest', headers={'User-Agent': 'Surface-Rxy-ZXY-Analyzer'})
    with urlopen(request, timeout=5) as response:
        target = urlsplit(response.geturl())
    release_path = urlsplit(RELEASES_URL).path
    match = re.fullmatch(rf'{re.escape(release_path)}/tag/v([0-9]+\.[0-9]+\.[0-9]+)', target.path)
    if target.scheme != 'https' or target.netloc != 'github.com' or not match:
        raise ValueError('无法识别 GitHub 最新正式版页面。')
    return version_parts(match.group(1))


def check_stable_version(current):
    try:
        latest = _manifest_version()
    except HTTPError as exc:
        if exc.code not in (403, 404, 429, 500, 502, 503, 504):
            raise
        latest = _release_page_version()
    except OSError:
        latest = _release_page_version()
    installed = version_parts(current)
    label_parts = latest[:3] if latest[3] == 0 else latest
    label = '.'.join(map(str, label_parts))
    return latest > installed, f'V{label}', f'{RELEASES_URL}/tag/v{label}'
