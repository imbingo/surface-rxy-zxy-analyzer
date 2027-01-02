import json
import os
from pathlib import Path
import subprocess
import sys
import threading

import numpy as np
import pandas as pd
import pytest

from surface_analyzer.composite_recipe import build_composite
from surface_analyzer.recipe_engine import run_recipe
from surface_analyzer.recipe_library import atomic_json
from surface_analyzer.task_control import TaskCancelled


@pytest.fixture
def case(tmp_path):
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    from PyQt6.QtWidgets import QApplication
    from PyQt6.QtCore import QSettings
    from surface_analyzer.app import SurfaceAnalyzerPro
    app = QApplication.instance() or QApplication([])
    window = SurfaceAnalyzerPro(settings=QSettings(str(tmp_path/'app.ini'), QSettings.Format.IniFormat))
    window._automation_mode = True
    recipe = window._current_recipe_dict()
    recipe['column_mapping'] = dict(x_col='X', y_col='Y', z_col='Z')
    recipe['units'] = dict(x_unit='mm', y_unit='mm', z_unit='µm')
    recipe['input'].update(encoding='utf-8-sig', layout_mode='point_table')
    recipe['large_file']['auto_sample'] = False
    recipe['transform_pipeline'] = ['ORIGIN(0,0)', 'RZ(15,0,0)']
    recipe['roi'] = dict(enabled=True, shapes=[
        dict(type='circle', view='XY', cx=0., cy=0., radius=3., enabled=True)])
    x, y = np.indices((9, 8)).reshape(2, -1)
    z = 20.*x + 30.*y + .5*x*y
    z[36] += 60.
    for i in range(3):
        pd.DataFrame(dict(X=x, Y=y, Z=z+1000*i)).to_csv(tmp_path/f'{i}.csv', index=False)
    try:
        yield window, recipe
    finally:
        window.close()
        window.deleteLater()
        app.processEvents()


def test_desktop_parity(case, tmp_path):
    window, recipe = case
    path = tmp_path/'0.csv'
    assert window.load_path(path)
    for mode in range(5):
        recipe['filter']['mode_index'] = mode
        window.apply_recipe(recipe, remap_current_data=True, show_message=False)
        job = run_recipe(recipe, {'single': path})
        record = job.records['single']
        np.testing.assert_array_equal(record['source_indices'], window.active_idx)
        np.testing.assert_allclose(record['z'], window._analysis_z_full[window.active_idx])
        for key in ('rx', 'ry', 'pv', 'ttv', 'rms', 'mean_z'):
            assert record['metrics'][key] == pytest.approx(window.last_metrics[key], abs=1e-8)


def test_cli_without_gui(case, tmp_path):
    _, recipe = case
    for module, roles in [('single', ['single']), ('parallelism', ['base', 'measure']),
                          ('thickness', ['stack', 'base1', 'base2'])]:
        data = recipe
        if module != 'single':
            registration = dict(mode='none', offsets=dict(base1=[0,0], base2=[0,0]),
                                tolerance_mm=.01) if module == 'thickness' else {}
            data = build_composite(module, {r:dict(single_recipe=recipe) for r in roles},
                                   module, include_base2=len(roles)==3, registration=registration)
        atomic_json(tmp_path/'r.json', data)
        args = ['--headless', '--recipe', str(tmp_path/'r.json'),
                '--output-json', str(tmp_path/'out.json')]
        for i, role in enumerate(roles):
            path = str(tmp_path/f'{i}.csv')
            args.extend(['--input', path] if module == 'single' else ['--role', role+'='+path])
        subprocess.run([sys.executable, '-c', """
import sys
for name in ('PyQt6', 'matplotlib', 'surface_analyzer.app', 'surface_analyzer.mixins'):
    sys.modules[name] = None
from surface_analyzer.cli import main
sys.exit(main())
""", *args], cwd=Path(__file__).resolve().parents[1], check=True, timeout=60)
        report = json.loads((tmp_path/'out.json').read_text(encoding='utf8'))
        assert report['module'] == module
        if module == 'single':
            assert report['p97_half_basis']==report['layers']['single']['p97_half_basis']
            assert report['mean_z_rule']==report['layers']['single']['mean_z_rule']
        if module == 'parallelism':
            assert report['metrics']['step_height'] == pytest.approx(1.)
        if module == 'thickness':
            assert report['matched_points'] == report['layers']['stack']['fitted_points']
            assert report['metrics']['mean_z'] == pytest.approx(-3-report['layers']['stack']['metrics']['mean_z'])


def test_fail_closed(case, tmp_path):
    _, recipe = case
    files = {'single': tmp_path/'0.csv'}
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(TaskCancelled):
        run_recipe(recipe, files, cancel_event=cancel)
    with pytest.raises(ValueError, match='角色'):
        run_recipe(recipe, {})
    recipe['manual_deletion']['operations'] = [{}]
    with pytest.raises(ValueError, match='手动删点'):
        run_recipe(recipe, files)
    recipe['manual_deletion']['operations'] = []
    recipe['column_mapping']['x_col'] = 'unknown'
    with pytest.raises(ValueError, match='缺少列'):
        run_recipe(recipe, files)


def test_empty_workspace_recipe_first(case, tmp_path):
    window, recipe = case
    path = tmp_path/'0.csv'
    window.apply_recipe(recipe, remap_current_data=False, show_message=False)
    assert window.load_path(path)
    record = run_recipe(recipe, {'single': path}).records['single']
    np.testing.assert_array_equal(record['source_indices'], window.active_idx)
    np.testing.assert_allclose(record['z'], window._analysis_z_full[window.active_idx])


def test_column_order_missing_and_report_guard(case, tmp_path):
    from surface_analyzer.cli import main
    _, recipe = case
    recipe['roi']['enabled'] = False
    recipe['transform_pipeline'] = []
    path = tmp_path/'0.csv'
    data = pd.read_csv(path)
    data.loc[2, 'Z'] = np.nan
    data[['Z', 'Y', 'X']].to_csv(path, index=False, na_rep='NoData')
    record = run_recipe(recipe, {'single': path}).records['single']
    np.testing.assert_array_equal(record['source_indices'], np.delete(np.arange(len(data)), 2))
    np.testing.assert_allclose(record['z'], data['Z'].dropna().to_numpy()*.001)
    atomic_json(tmp_path/'recipe.json', recipe)
    original = path.read_bytes()
    assert main(['--headless', '--recipe', str(tmp_path/'recipe.json'), '--input', str(path),
                 '--output-json', str(path)]) != 0
    assert path.read_bytes() == original


def test_view_union_and_intersection():
    from surface_analyzer.roi_geometry import ManualRegions
    x, y = np.indices((6, 7)).reshape(2, -1)
    shapes = [dict(type='rect', view='XY', cx=c, cy=3, width=1, height=9)
              for c in (1, 4)]
    shapes.append(dict(type='rect', view='XZ', cx=2, cy=3, width=9, height=1))
    mask = ManualRegions()._manual_roi_domain_mask(x, y, y, shapes)
    np.testing.assert_array_equal(mask, ((x == 1) | (x == 4)) & (y == 3))
