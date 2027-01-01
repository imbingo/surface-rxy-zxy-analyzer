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


def test_trial_and_stable_channel_isolation():
    from surface_analyzer.update_check import check_trial_version

    # Local V5.2.0.1 vs remote stable V5.2.0 -> no upgrade
    stable_520 = {'schema_version': 1, 'product': 'Surface Rxy ZXY Analyzer',
                  'channel': 'stable', 'artifact_type': 'full_installer', 'version': '5.2.0'}
    with patch('surface_analyzer.update_check.urlopen', return_value=io.BytesIO(json.dumps(stable_520).encode())):
        assert check_stable_version('V5.2.0.1') == (False, 'V5.2.0', f'{RELEASES_URL}/tag/v5.2.0')

    # Local V5.2.0.1 vs remote stable V5.2.1 (with explicit release_url) -> upgrade
    stable_521 = {'schema_version': 1, 'product': 'Surface Rxy ZXY Analyzer',
                  'channel': 'stable', 'artifact_type': 'full_installer', 'version': '5.2.1',
                  'release_url': f'{RELEASES_URL}/tag/v5.2.1-build-99'}
    with patch('surface_analyzer.update_check.urlopen', return_value=io.BytesIO(json.dumps(stable_521).encode())):
        assert check_stable_version('V5.2.0.1') == (True, 'V5.2.1', f'{RELEASES_URL}/tag/v5.2.1-build-99')

    # Local V5.2.0 vs remote 4-part trial on stable channel -> rejected
    bad_stable_trial = {'schema_version': 1, 'product': 'Surface Rxy ZXY Analyzer',
                        'channel': 'stable', 'artifact_type': 'full_installer', 'version': '5.2.0.1'}
    with patch('surface_analyzer.update_check.urlopen', return_value=io.BytesIO(json.dumps(bad_stable_trial).encode())):
        with pytest.raises(ValueError, match='四位试用版本号'):
            check_stable_version('V5.2.0')

    # Local V5.2.0.1 vs remote trial V5.2.0.2 on explicit trial channel -> upgrade
    trial_5202 = {'schema_version': 1, 'product': 'Surface Rxy ZXY Analyzer',
                  'channel': 'trial', 'artifact_type': 'full_installer', 'version': '5.2.0.2'}
    with patch('surface_analyzer.update_check.urlopen', return_value=io.BytesIO(json.dumps(trial_5202).encode())):
        assert check_trial_version('V5.2.0.1') == (True, 'V5.2.0.2', RELEASES_URL)

