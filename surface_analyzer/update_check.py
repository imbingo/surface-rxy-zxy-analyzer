"""Read the stable host release manifest without downloading an installer."""

import json
import re
from urllib.request import Request, urlopen

RELEASES_URL = 'https://github.com/imbingo/surface-rxy-zxy-analyzer/releases'
MANIFEST_URL = f'{RELEASES_URL}/latest/download/update_manifest.json'
MAX_MANIFEST_BYTES = 64 * 1024


def version_parts(version):
    match = re.fullmatch(r'V?(\d+)\.(\d+)\.(\d+)', str(version), re.ASCII | re.IGNORECASE)
    if not match:
        raise ValueError('版本号格式无效。')
    return tuple(map(int, match.groups()))


def check_stable_version(current):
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
    latest = version_parts(manifest.get('version'))
    installed = version_parts(current)
    label = '.'.join(map(str, latest))
    return latest > installed, f'V{label}', f'{RELEASES_URL}/tag/v{label}'
