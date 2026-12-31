import numpy as np
import pytest

from surface_analyzer.module_extensions import ModuleHost


@pytest.mark.parametrize('order', [1, 2, 3])
def test_physical_terms(order):
    host = ModuleHost(None, 'test-sdk')
    assert 'polynomial_fit_v1' in host.capabilities
    x, y = np.mgrid[198:203:11j, -105:-95:13j].reshape(2, -1)
    expected = {(0, 0): .01, (1, 0): .002, (0, 1): -.003}
    if order >= 2:
        expected.update({(2, 0): .0001, (1, 1): -.0003, (0, 2): .0002})
    if order == 3:
        expected[2, 1] = 1e-7
    z = sum(v*x**i*y**j for (i, j), v in expected.items())
    model = host.fit_polynomial(x, y, z, order)
    for key, value in model['physical_coefficients'].items():
        assert value == pytest.approx(expected.get(key, 0), abs=1e-7)
    dx, dy = x-model['x_center'], y-model['y_center']
    centered = sum(v*dx**i*dy**j for (i, j), v in model['centered_coefficients'].items())
    np.testing.assert_allclose(centered, z, rtol=0, atol=1e-11)
    np.testing.assert_allclose(host.evaluate_polynomial(model, x, y), z, rtol=0, atol=1e-11)


def test_degenerate():
    with pytest.raises(ValueError):
        ModuleHost.fit_polynomial(*([np.arange(12.)]*3), 2)


def test_cli_factory(tmp_path):
    from pathlib import Path
    import json
    import shutil
    from surface_analyzer.cli import main
    root = tmp_path/'hello-layer'
    shutil.copytree(Path(__file__).parents[1]/'sdk/template/hello-layer', root)
    with (root/'__init__.py').open('a') as f:
        f.write("""
def create_module(host):
    assert issubclass(host.TaskCancelled, Exception)
    m = host.fit_polynomial([0,0,1], [0,1,0], [0,1,1], 1)
    assert abs(host.evaluate_polynomial(m, [1], [1])[0]-2) < 1e-10
    return Overview(host)
""")
    out = tmp_path/'check.json'
    assert main(['--check-module-extension', str(root), '--output-json', str(out)]) == 0
    assert json.loads(out.read_text())['ok']


def test_api_validation():
    m = ModuleHost.fit_polynomial([0,0,1,1], [0,1,0,1], [0,0,0,1], 1)
    assert m['sse_mm2'] == pytest.approx(.25)
    assert m['point_count'] == 4
    assert not m['coefficients'].flags.writeable
    for x in ([[1]], [np.nan], [1,2]):
        with pytest.raises(ValueError, match='求值'):
            ModuleHost.evaluate_polynomial(m, x, [1])


def test_modes_host_and_export(tmp_path):
    from pathlib import Path
    from threading import Event
    from openpyxl import load_workbook
    from surface_analyzer.module_extensions import ModuleExtensionRegistry
    registry = ModuleExtensionRegistry(Path(__file__).parents[1]/'sdk/examples')
    x, y = np.mgrid[-3:4, -2:3].reshape(2, -1).astype(float)
    z = (.003*x*x - .002*x*y + .001*y*y)
    class Source:
        def _current_gap_record(self):
            return dict(x=x.copy(), y=y.copy(), z=z.copy(), sampled=True)
    host = ModuleHost(Source(), 'quadratic-modes')
    entry, = registry.entries()
    assert registry.load(entry, host)
    package = entry['_package']
    data = host.processed_layer_snapshot()
    assert not data['z'].flags.writeable
    row = package.analyze(host, data, 'A', '磨削', 1e-8, lambda *args: None, Event())
    assert row['Bow (µm/mm²)'] == pytest.approx(2)
    assert row['θ (°)'] == pytest.approx(157.5)
    assert row['二阶新增解释率 (%)'] == pytest.approx(100)
    assert row['采样'] == '抽样'
    package.write_rows(tmp_path/'out.csv', [row], 'csv')
    assert '磨削' in (tmp_path/'out.csv').read_text(encoding='utf-8-sig')
    package.write_rows(tmp_path/'out.xlsx', [row, row], 'xlsx')
    assert load_workbook(tmp_path/'out.xlsx').active.max_row == 3


def test_static_guard_rejects_host_import(tmp_path):
    from surface_analyzer.plugin_checks import check_imports
    (tmp_path/'entry.py').write_text('from surface_analyzer import api')
    with pytest.raises(ValueError, match='未开放'):
        check_imports(tmp_path)


def test_static_chinese_diagnostic(tmp_path):
    from surface_analyzer.plugin_checks import check_imports
    (tmp_path/'bad.py').write_bytes(b'\xff')
    with pytest.raises(ValueError, match='bad.py:1'):
        check_imports(tmp_path)


def test_format_check_and_safe_mode(tmp_path, monkeypatch):
    from surface_analyzer.cli import main
    from surface_analyzer.format_extensions import FormatRegistry
    from surface_analyzer.module_extensions import ModuleExtensionRegistry
    import json
    import shutil
    from pathlib import Path
    monkeypatch.setenv('SURFACE_ANALYZER_PROFILE_ROOT', str(tmp_path))
    root = tmp_path/'format_extensions/test-reader'
    root.mkdir(parents=True)
    (root/'extension.json').write_text(json.dumps(dict(id=root.name, name='test',
        entrypoint='reader.py', suffixes=['.abc'], api_version=1, version='1.0.0',
        minimum_app_version='5.0.0')))
    file = root/'reader.py'
    file.write_text('import surface_analyzer')
    output = tmp_path/'result.json'
    args = ['--check-format-extension', str(root), '--output-json', str(output)]
    assert main(args) != 0
    file.write_text('raise RuntimeError()')
    assert main(args) == 0
    assert json.loads(output.read_text(encoding='utf8'))['static_only']
    shutil.copytree(Path(__file__).parents[1]/'sdk/template/hello-layer',
                    tmp_path/'module_extensions/hello-layer')
    monkeypatch.setenv('SURFACE_SAFE_MODE','1')
    assert not ModuleExtensionRegistry().entries()
    assert not FormatRegistry().entries()
