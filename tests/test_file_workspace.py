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
from surface_analyzer.composite_dialog import LayerFolderDialog
from surface_analyzer.composite_recipe import ROLE_LABELS
from surface_analyzer.file_workspace import read_group, write_group
from surface_analyzer.workers import sha256_file


def wait_for_window(qt, window):
    deadline = time.monotonic() + 20
    while (window._task_thread is not None or window._pending_sigma_reanalysis
           or getattr(window, '_workspace_append_queue', None)
           or getattr(window, '_workspace_append_inflight', None)) and time.monotonic() < deadline:
        qt.processEvents()
        time.sleep(.01)
    assert window._task_thread is None and not window._pending_sigma_reanalysis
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
        assert window._workspace_active == 1
        assert window.current_source_name == second.name
        window._switch_workspace_item(window._workspace_list.item(0))
        wait_for_window(app, window)
        assert window.cb_z_unit.currentText() == 'mm'
        window.roi_enabled = True
        window.roi_shapes = [dict(type='rect', view='XY', cx=2., cy=2., width=4., height=4., enabled=True)]
        window.update_analysis()
        operation = window._build_manual_delete_operation('XY', .8, .8, 1.2, 1.2)
        operation['source_sha256'] = sha256_file(first)
        selected = window._manual_delete_mask_for_operation(operation, window.manual_mask)
        assert selected.sum() == 1
        operation['selected_count'] = 1
        window.manual_delete_operations = [operation]
        window.manual_mask &= ~selected
        window.cb_filter.setCurrentIndex(3)
        wait_for_window(app, window)
        window.transform_pipeline = ['ROT180']
        window.roi_shapes[0].update(cx=4., cy=3.)
        window.update_analysis()
        wait_for_window(app, window)
        retained = window.active_idx.copy()
        window.set_single_metric_config({'visible':['rms'], 'limits':{'rms':0}})

        window._switch_workspace_item(window._workspace_list.item(1))
        wait_for_window(app, window)
        assert window.cb_z_unit.currentText() == 'µm'
        assert window._single_metric_config()['limits']['rms'] == 0
        assert window.transform_pipeline == []
        window.parallel_base = window._current_parallel_record()

        window.open_workspace_file(third)
        wait_for_window(app, window)
        assert [entry.path for entry in window._workspace_files] == [first, third]
        window._switch_workspace_item(window._workspace_list.item(0))
        wait_for_window(app, window)
        assert window.transform_pipeline == ['ROT180']
        assert window.cb_z_unit.currentText() == 'mm'
        np.testing.assert_array_equal(window.active_idx, retained)
        assert window.roi_enabled and window.cb_filter.currentIndex() == 3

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

        from PyQt6.QtCore import QMimeData, QPointF, Qt, QUrl
        from PyQt6.QtGui import QDropEvent
        mime = QMimeData()
        mime.setUrls([QUrl.fromLocalFile(str(package))])
        drop = QDropEvent(QPointF(), Qt.DropAction.CopyAction, mime,
                          Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
        window.dropEvent(drop)
        assert drop.isAccepted()
        wait_for_window(app, window)
        assert [entry.path.name for entry in window._workspace_files] == ['first.csv', 'third.csv']
        assert window.transform_pipeline == ['ROT180']
        assert window._workspace_active == 0
        assert window.parallel_base is not None
        assert window._last_deletion_replay['status'] == 'ok'
        np.testing.assert_array_equal(window.active_idx, retained)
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


@pytest.mark.parametrize('module, pairs, slot_names', [
    ('thickness', (('stack', '三层'), ('base1', '两层'), ('base2', '单层')),
     ('data_stack', 'data_base1', 'data_base2')),
    ('parallelism', (('base', '基准'), ('measure', '测量')),
     ('parallel_base', 'parallel_measure')),
])
def test_scan_writes_slots_and_opens_labeled_workspace_group(
        tmp_path, monkeypatch, module, pairs, slot_names):
    app = QApplication.instance() or QApplication([])
    window = SurfaceAnalyzerPro(settings=QSettings(str(tmp_path / 'app.ini'), QSettings.Format.IniFormat))
    existing = tmp_path / 'existing.csv'
    write_sample(existing, 'mm')
    root = tmp_path / 'batch'
    sample = root / 'sample-a'
    sample.mkdir(parents=True)
    paths = []
    for index, (_, keyword) in enumerate(pairs):
        path = sample / f'{keyword}.csv'
        write_sample(path, 'um' if index % 2 else 'mm')
        if index == 0:
            # Also exercise an unlabelled file using the main workspace's mm fallback.
            path.write_text(path.read_text().replace('Z (mm)', 'Z'), encoding='utf-8')
        paths.append(path)

    def choose_preview(dialog):
        assert not dialog.write_preview.isEnabled()
        if module == 'thickness':
            dialog.include_base2.setChecked(True)
        dialog._scan()
        assert dialog.write_preview.isEnabled()
        dialog.write_preview.click()
        return dialog.result()

    monkeypatch.setattr(QFileDialog, 'getExistingDirectory', lambda *args: str(root))
    monkeypatch.setattr('surface_analyzer.dialog_paths.remember_dialog_path', lambda *a, **kw: None)
    monkeypatch.setattr(LayerFolderDialog, 'exec', choose_preview)
    try:
        window.open_workspace_file(existing)
        wait_for_window(app, window)
        window._workspace_fold.setChecked(True)
        window.tabs.setCurrentIndex(1 if module == 'thickness' else 2)
        window.scan_layer_folder(module)
        wait_for_window(app, window)
        assert window.tabs.currentIndex() == 0
        assert not window._workspace_fold.isChecked()
        assert window._workspace_active == 1
        assert [entry.path for entry in window._workspace_files] == [existing, *paths]
        entries = window._workspace_files[1:]
        assert len({entry.group for entry in entries}) == 1
        assert 'sample-a' in entries[0].group
        slots = [getattr(window, name) for name in slot_names]
        for index, ((role, _), slot) in enumerate(zip(pairs, slots), start=1):
            item = window._workspace_list.item(index)
            assert ROLE_LABELS[role] in item.text()
            window._switch_workspace_item(item)
            wait_for_window(app, window)
            assert window.current_source_name == paths[index - 1].name
            assert window.import_info['mapped_xyz_units'] == slot['import_info']['mapped_xyz_units']
            np.testing.assert_allclose(window.get_final_transformed_data(window.df_raw)[2][window.active_idx],
                                       slot['z'])
        assert all(getattr(window, name) is slot for name, slot in zip(slot_names, slots))
        package = tmp_path / 'scanned.zip'
        write_group(package, entries, 0)
        restored, _ = read_group(package, {'.csv'})
        assert [(e.group, e.role) for e in restored] == [(e.group, e.role) for e in entries]
    finally:
        window.close()
        window.deleteLater()
        app.processEvents()


def test_workspace_results_roundtrip_points_default_and_clear(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    window = SurfaceAnalyzerPro(settings=QSettings(str(tmp_path / 'app.ini'), QSettings.Format.IniFormat))
    notices = []
    monkeypatch.setattr(window, '_workflow_notice', lambda *args: notices.append(args))
    first, second = tmp_path / 'first.csv', tmp_path / 'second.csv'
    write_sample(first, 'mm')
    write_sample(second, 'mm')
    try:
        window.open_workspace_file(first)
        wait_for_window(app, window)
        assert window.canvas.xy_mode.currentData() == 'points'
        window.canvas.xy_mode.setCurrentIndex(window.canvas.xy_mode.findData('height'))
        window._workspace_fold.setChecked(True)
        window.tabs.setCurrentIndex(1)
        window.append_workspace_files((second, first))
        wait_for_window(app, window)
        assert window.current_source_name == second.name
        assert window.tabs.currentIndex() == 0 and not window._workspace_fold.isChecked()
        assert window._workspace_list.currentRow() == 1
        assert window._workspace_files[0].recipe['display']['xy_mode'] == 'height'
        assert window.canvas.xy_mode.currentData() == 'points'
        x, y, z = (window.df_raw[axis].to_numpy(copy=True) for axis in 'XYZ')
        window.parallel_base = window._current_parallel_record()
        window.parallel_measure = window._current_parallel_record()
        window._apply_parallel_result(window._compute_parallel_result())
        entry = window._workspace_files[-1]
        assert entry.result['metadata']['metrics']['angle'] == 0
        assert entry.result['metadata']['z_definition']
        window.append_workspace_result(x, y, z, name='测试结果',
                                       quality={'estimated': True},
                                       metadata={'result_type': '测试', 'coefficients': np.array([1., 2.])},
                                       columns={'Extra_mm': z})
        window._switch_workspace_item(window._workspace_list.item(3))
        wait_for_window(app, window)
        assert not notices, notices
        assert window._workspace_active == 3
        assert window.import_info['memory_provenance']['coefficients'] == [1., 2.]
        assert window._current_metric_quality()['estimated']
        np.testing.assert_allclose(window.df_raw['Z'], z)
        window._workspace_fold.click()
        assert '测试结果.csv' in window._workspace_fold.toolTip()
        assert window._workspace_list.isHidden()
        package = tmp_path / 'results.zip'
        write_group(package, window._workspace_files, 3)
        restored, active = read_group(package, {'.csv'})
        assert active == 3 and 'Extra_mm' in restored[3].path.read_text()
        assert restored[3].result == window._workspace_files[3].result

        monkeypatch.setattr(window, '_confirm_workspace_change', lambda *args: True)
        window._workspace_clear.trigger()
        assert not window._workspace_files and window.df_raw is None and window.last_metrics is None
        assert window.xy_raster.source is None and window.canvas.shared_colorbar is None
        for axis in (window.canvas.ax_xy, window.canvas.ax_xz, window.canvas.ax_yz, window.canvas.ax3d):
            assert not axis.collections and not axis.images and not axis.lines
        monkeypatch.setattr(QFileDialog, 'getOpenFileName', lambda *args: (str(package), ''))
        window.import_file_workspace()
        wait_for_window(app, window)
        assert not notices, notices
        assert window._workspace_active == 3
        assert window.import_info['memory_provenance']['coefficients'] == [1., 2.]
        np.testing.assert_allclose(window.df_raw['Z'], z)
    finally:
        window.close()
        window.deleteLater()
        app.processEvents()


def test_write_group_uses_readable_role_and_stem_folder_names(tmp_path):
    from surface_analyzer.file_workspace import WorkspaceFile, fingerprint

    f_mid = tmp_path / 'scan_mid.csv'
    f_two = tmp_path / 'scan_two.csv'
    f_gap2 = tmp_path / '两层膜厚.csv'
    f_custom = tmp_path / '自定义测量面.csv'
    for p in (f_mid, f_two, f_gap2, f_custom):
        p.write_text('X,Y,Z\n0,0,1\n1,0,1\n0,1,1\n', encoding='utf-8')
    entries = [
        WorkspaceFile(f_mid, None, fingerprint(f_mid), group='M01', role='mid'),
        WorkspaceFile(f_two, None, fingerprint(f_two), group='M01', role='two'),
        WorkspaceFile(f_gap2, None, fingerprint(f_gap2), group='M01', role='gap2'),
        WorkspaceFile(f_custom, None, fingerprint(f_custom)),
    ]
    package = tmp_path / 'readable.zip'
    write_group(package, entries, 0)
    with zipfile.ZipFile(package) as archive:
        names = set(archive.namelist())
    assert 'data/mid/scan_mid.csv' in names
    assert 'data/2层数据/scan_two.csv' in names
    assert 'data/2层膜厚/两层膜厚.csv' in names
    assert 'data/自定义测量面/自定义测量面.csv' in names
    restored, active = read_group(package, {'.csv'})
    assert active == 0
    assert [e.path.name for e in restored] == ['scan_mid.csv', 'scan_two.csv', '两层膜厚.csv', '自定义测量面.csv']
    assert [e.role for e in restored] == ['mid', 'two', 'gap2', '']

