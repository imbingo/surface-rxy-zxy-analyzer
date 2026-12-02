import io
import json
from unittest.mock import MagicMock, patch
from urllib.error import URLError

import pytest

from surface_analyzer.update_check import RELEASES_URL, check_stable_version


@pytest.mark.parametrize(('current', 'available'), [('V5.0.9', True), ('V5.0.10', False), ('V5.0.12', False)])
def test_check_stable_version_compares_numeric_components(current, available):
    manifest = {'schema_version': 1, 'product': 'Surface Rxy ZXY Analyzer',
                'channel': 'stable', 'artifact_type': 'full_installer', 'version': '5.0.10'}
    with patch('surface_analyzer.update_check.urlopen', return_value=io.BytesIO(json.dumps(manifest).encode())):
        assert check_stable_version(current) == (available, 'V5.0.10', f'{RELEASES_URL}/tag/v5.0.10')


def test_check_stable_version_rejects_unrecognized_manifest():
    with patch('surface_analyzer.update_check.urlopen', return_value=io.BytesIO(b'{"version":"9.9.9"}')):
        with pytest.raises(ValueError, match='正式版更新清单'):
            check_stable_version('V5.0.12')

@pytest.mark.parametrize('target, expected', [
    (f'{RELEASES_URL}/tag/v5.0.14', (True, 'V5.0.14', f'{RELEASES_URL}/tag/v5.0.14')),
    (f'{RELEASES_URL}/tag/generic-plane-fit-v1.4.0', None),
    (f'{RELEASES_URL}/tag/v5.0.14-rc.1', None),
    ('https://example.com/imbingo/surface-rxy-zxy-analyzer/releases/tag/v5.0.14', None),
])
def test_check_stable_version_falls_back_to_github_release_page(target, expected):
    response = MagicMock()
    response.__enter__.return_value.geturl.return_value = target
    with patch('surface_analyzer.update_check.urlopen',
               side_effect=[URLError(PermissionError(10013, 'socket access denied')), response]) as request:
        if expected:
            assert check_stable_version('V5.0.13') == expected
        else:
            with pytest.raises(ValueError, match='最新正式版页面'):
                check_stable_version('V5.0.13')
        assert request.call_args.args[0].full_url == f'{RELEASES_URL}/latest'
