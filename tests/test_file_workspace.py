"""Round trip of grouped source files through the real single-layer workspace."""
import json
import os
import time
import zipfile

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import numpy as np
import pytest
from PyQt6.QtCore import QSettings
from PyQt6.QtWidgets import QApplication, QFileDialog

from surface_analyzer.app import SurfaceAnalyzerPro
from surface_analyzer.file_workspace import read_group


def wait_for_window(qt, window):
    deadline = time.monotonic() + 20
    while window._task_thread is not None and time.monotonic() < deadline:
        qt.processEvents()
        time.sleep(.01)
    assert window._task_thread is None
    qt.processEvents()


def write_sample(path, z_unit):
    x, y = np.meshgrid(np.arange(7.), np.arange(6.))
    z = (.4 + .03 * x + .012 * y) * (1000 if z_unit == 'um' else 1)
    np.savetxt(path, np.column_stack((x.ravel(), y.ravel(), z.ravel())), delimiter=',',
               header=f'X (mm),Y (mm),Z ({z_unit})', comments='')


def test_workspace_switch_replace_archive_import_and_clear(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    window = SurfaceAnalyzerPro(settings=QSettings(str(tmp_path / 'app.ini'), QSettings.Format.IniFormat))
    window.resize(1280, 850)
    first, second, third = (tmp_path / name for name in ('first.csv', 'second.csv', 'third.csv'))
    write_sample(first, 'mm')
    write_sample(second, 'um')
    write_sample(third, 'mm')
    try:
        window.append_workspace_files((first, second, first))
        wait_for_window(app, window)
        assert [entry.path for entry in window._workspace_files] == [first, second]
        assert window._workspace_active == 0
        assert window.cb_z_unit.currentText() == 'mm'
        window.transform_pipeline = ['ROT180']
        window.update_analysis()

        window._switch_workspace_item(window._workspace_list.item(1))
        wait_for_window(app, window)
        assert window.cb_z_unit.currentText() == 'µm'
        assert window.transform_pipeline == []
        window.parallel_base = window._current_parallel_record()

        window.open_workspace_file(third)
        wait_for_window(app, window)
        assert [entry.path for entry in window._workspace_files] == [first, third]
        window._switch_workspace_item(window._workspace_list.item(0))
        wait_for_window(app, window)
        assert window.transform_pipeline == ['ROT180']
        assert window.cb_z_unit.currentText() == 'mm'

        package = tmp_path / 'workspace.zip'
        monkeypatch.setattr(QFileDialog, 'getSaveFileName', lambda *a: (str(package), ''))
        monkeypatch.setattr(window, '_workspace_export_options', lambda: (True, True))
        window.export_file_workspace()
        wait_for_window(app, window)
        assert package.is_file()
        with zipfile.ZipFile(package) as archive:
            manifest = json.loads(archive.read('workspace.json'))
            assert 'summary.csv' in archive.namelist()
            assert archive.read('reports/001-first.png').startswith(b'\x89PNG')
            assert archive.read('reports/002-third.png').startswith(b'\x89PNG')
            assert manifest['active'] == 0
            assert manifest['files'][0]['recipe']['transform_pipeline'] == ['ROT180']

        monkeypatch.setattr(window, '_confirm_workspace_change', lambda *args: True)
        window.clear_file_workspace()
        assert window.df_raw is None
        assert window.parallel_base is not None

        monkeypatch.setattr(QFileDialog, 'getOpenFileName', lambda *a: (str(package), ''))
        window.import_file_workspace()
        wait_for_window(app, window)
        assert [entry.path.name for entry in window._workspace_files] == ['first.csv', 'third.csv']
        assert window.transform_pipeline == ['ROT180']
        assert window._workspace_active == 0
        assert window.parallel_base is not None
        window.remove_workspace_file(0)
        wait_for_window(app, window)
        assert window.current_source_name == 'third.csv'
        assert len(window._workspace_files) == 1
        assert first.exists()
    finally:
        window.close()
        window.deleteLater()
        app.processEvents()


@pytest.mark.parametrize('name', ['../bad.csv', 'C:bad.csv', 'CON.csv', 'good.csv'])
def test_workspace_rejects_unsafe_names_or_invalid_checksum(tmp_path, name):
    package = tmp_path / 'broken.zip'
    manifest = {'format': 'SurfaceAnalyzerFileWorkspace', 'version': 1, 'active': 0,
                'files': [{'name': name, 'sha256': '0' * 64, 'recipe': None}]}
    with zipfile.ZipFile(package, 'w') as archive:
        archive.writestr('workspace.json', json.dumps(manifest))
        archive.writestr(f'data/0/{name}', b'invalid content')
    with pytest.raises(ValueError):
        read_group(package, {'.csv'})
