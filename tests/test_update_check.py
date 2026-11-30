import io
import json
from unittest.mock import patch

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
