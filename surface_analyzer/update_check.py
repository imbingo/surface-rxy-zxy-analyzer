"""Read the stable host release manifest without downloading an installer."""

import json
import re
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

RELEASES_URL = 'https://github.com/imbingo/surface-rxy-zxy-analyzer/releases'
MANIFEST_URL = f'{RELEASES_URL}/latest/download/update_manifest.json'
MAX_MANIFEST_BYTES = 64 * 1024


def is_trial_version(version):
    match = re.fullmatch(r'V?(\d+)\.(\d+)\.(\d+)(?:\.(\d+))?', str(version), re.ASCII | re.IGNORECASE)
    if not match:
        raise ValueError('版本号格式无效。')
    return match.group(4) is not None


def version_parts(version):
    match = re.fullmatch(r'V?(\d+)\.(\d+)\.(\d+)(?:\.(\d+))?', str(version), re.ASCII | re.IGNORECASE)
    if not match:
        raise ValueError('版本号格式无效。')
    major, minor, patch, trial = match.groups()
    return (int(major), int(minor), int(patch), int(trial) if trial is not None else 0)


def _valid_release_url(url):
    if not isinstance(url, str) or not url.strip():
        return None
    parsed = urlsplit(url.strip())
    release_path = urlsplit(RELEASES_URL).path
    if parsed.scheme == 'https' and parsed.netloc == 'github.com' and parsed.path.startswith(release_path):
        return url.strip()
    return None


def _manifest_version(channel='stable', manifest_url=MANIFEST_URL):
    request = Request(manifest_url, headers={'User-Agent': 'Surface-Rxy-ZXY-Analyzer'})
    with urlopen(request, timeout=8) as response:
        payload = response.read(MAX_MANIFEST_BYTES + 1)
    if len(payload) > MAX_MANIFEST_BYTES:
        raise ValueError('更新清单超过预期大小。')
    manifest = json.loads(payload.decode('utf-8-sig'))
    if (not isinstance(manifest, dict) or manifest.get('schema_version') != 1
            or manifest.get('product') != 'Surface Rxy ZXY Analyzer'
            or manifest.get('channel') != channel
            or manifest.get('artifact_type') != 'full_installer'):
        raise ValueError('无法识别正式版更新清单。' if channel == 'stable' else '无法识别试用版更新清单。')
    raw_version = manifest.get('version')
    trial_flag = is_trial_version(raw_version)
    if channel == 'stable' and trial_flag:
        raise ValueError('正式版更新清单不能包含四位试用版本号。')
    if channel == 'trial' and not trial_flag:
        raise ValueError('试用版更新清单必须包含四位试用版本号。')
    return version_parts(raw_version), _valid_release_url(manifest.get('release_url'))


def _release_page_version():
    request = Request(f'{RELEASES_URL}/latest', headers={'User-Agent': 'Surface-Rxy-ZXY-Analyzer'})
    with urlopen(request, timeout=5) as response:
        target = urlsplit(response.geturl())
    release_path = urlsplit(RELEASES_URL).path
    match = re.fullmatch(rf'{re.escape(release_path)}/tag/v([0-9]+\.[0-9]+\.[0-9]+)', target.path)
    if target.scheme != 'https' or target.netloc != 'github.com' or not match:
        raise ValueError('无法识别 GitHub 最新正式版页面。')
    return version_parts(match.group(1)), f'{RELEASES_URL}/tag/v{match.group(1)}'


def check_stable_version(current):
    try:
        latest, release_url = _manifest_version(channel='stable')
    except HTTPError as exc:
        if exc.code not in (403, 404, 429, 500, 502, 503, 504):
            raise
        latest, release_url = _release_page_version()
    except OSError:
        latest, release_url = _release_page_version()
    installed = version_parts(current)
    label = '.'.join(map(str, latest[:3]))
    return latest > installed, f'V{label}', release_url or f'{RELEASES_URL}/tag/v{label}'


def check_trial_version(current, *, manifest_url=MANIFEST_URL):
    latest, release_url = _manifest_version(channel='trial', manifest_url=manifest_url)
    installed = version_parts(current)
    label = '.'.join(map(str, latest))
    return latest > installed, f'V{label}', release_url or RELEASES_URL
