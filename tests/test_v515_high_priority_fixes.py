"""Regression tests for V5.1.5 high-priority bug fixes."""
import os
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import numpy as np
import pandas as pd
import pytest
import time
from PyQt6.QtCore import QEvent, QSettings
from PyQt6.QtWidgets import QApplication

from surface_analyzer.app import SurfaceAnalyzerPro
from surface_analyzer.file_workspace import WorkspaceFile, fingerprint, read_group, write_group


def _wait(app, window):
    deadline = time.monotonic() + 20
    while window._workspace_busy():
        assert time.monotonic() < deadline
        app.processEvents()
        time.sleep(0.005)
    app.processEvents()


@pytest.fixture
def main_window(tmp_path):
    app = QApplication.instance() or QApplication([])
    window = SurfaceAnalyzerPro(
        settings=QSettings(str(tmp_path / 'settings.ini'), QSettings.Format.IniFormat))
    window._workflow_notice = lambda *args: None
    yield app, window
    _wait(app, window)
    window.close()
    app.processEvents()
    window.deleteLater()
    app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()


def test_stale_gap_result_guard_marks_edited_copy_stale(main_window):
    _, w = main_window
    x, y = np.meshgrid(np.linspace(-1, 1, 5), np.linspace(-1, 1, 5))
    x, y = x.ravel(), y.ravel()
    z = np.full_like(x, 0.1)
    w.gap_result = {
        'name': 'GAP(stack-base1)',
        'x': x, 'y': y, 'z': z,
        'layers': {'stack': 's', 'base1': 'b1'},
        'tolerance': 0.05,
        'reports': {},
        'details': {
            'stack_z': z + 0.2,
            'base1_index': np.arange(len(x)),
            'base1_x': x, 'base1_y': y, 'base1_z': np.full_like(x, 0.2),
            'base1_distance': np.zeros_like(x),
        },
    }
    w.current_source_name = 'GAP(stack-base1)（膜厚编辑副本）'
    w.import_info = {'source_format': '膜厚扣减结果'}
    w._invalidate_gap_result('容差已修改')
    assert w.import_info.get('gap_result_stale') is True
    assert '[配准已变更，旧结果]' in w.lbl_source.text()


def test_read_group_resolves_temp_root_and_captures_edits(main_window, tmp_path, monkeypatch):
    _, w = main_window
    real_dir = tmp_path / 'real_temp'
    real_dir.mkdir()
    link_dir = tmp_path / 'link_temp'
    link_dir.symlink_to(real_dir)

    csv_path = tmp_path / 'sample.csv'
    x, y = np.meshgrid(np.linspace(0, 2, 4), np.linspace(0, 2, 4))
    pd.DataFrame({'X': x.ravel(), 'Y': y.ravel(), 'Z': 0.01 * x.ravel()}).to_csv(csv_path, index=False)
    archive_path = tmp_path / 'group.zip'
    entry = WorkspaceFile(csv_path.resolve(), None, fingerprint(csv_path))
    write_group(archive_path, [entry], 0)

    class SymlinkTempDir:
        def __init__(self, prefix=''):
            self.name = str(link_dir)
        def cleanup(self):
            pass

    monkeypatch.setattr('surface_analyzer.file_workspace.tempfile.TemporaryDirectory', SymlinkTempDir)
    entries, active = read_group(archive_path, {'.csv'})
    assert active == 0
    assert entries[0].path == entries[0].path.resolve()

    # Also verify _capture_workspace_file matches even when an entry holds an unresolved symlink path.
    assert w.load_path(entries[0].path)
    rel_member = entries[0].path.relative_to(real_dir.resolve())
    w._workspace_files = [WorkspaceFile(link_dir / rel_member, None, fingerprint(entries[0].path))]
    w._workspace_active = 0
    w.transform_pipeline = ['ROT180']
    monkeypatch.setattr('tempfile.gettempdir', lambda: str(link_dir))
    w._capture_workspace_file()
    assert w._workspace_files[0].recipe is not None
    assert w._workspace_files[0].recipe['transform_pipeline'] == ['ROT180']


def test_render_workspace_attachments_isolates_per_entry_state(main_window, tmp_path):
    _, w = main_window
    x, y = np.meshgrid(np.linspace(0, 2, 5), np.linspace(0, 2, 5))
    f1 = tmp_path / 'raw_layer.csv'
    f2 = tmp_path / 'calc_result.csv'
    for path, slope in ((f1, 0.001), (f2, 0.002)):
        pd.DataFrame({'X': x.ravel(), 'Y': y.ravel(), 'Z': slope * x.ravel()}).to_csv(path, index=False)

    custom_recipe = w._current_recipe_dict()
    custom_recipe['column_mapping'] = {'x_col': 'X', 'y_col': 'Y', 'z_col': 'Z'}
    custom_recipe['units'] = {'x_unit': 'mm', 'y_unit': 'mm', 'z_unit': 'mm'}
    custom_recipe['display']['color_scale_mode'] = 'global'
    custom_recipe['single_metrics'] = deepcopy(w._single_metric_config())
    custom_recipe['single_metrics']['visible'] = ['mean_z', 'std3', 'rx', 'ry']
    custom_recipe['single_metrics']['limits']['pv'] = 0.123
    # Report attachments use the host's current profile across files.
    w.set_single_metric_config({'visible':['pv','rms'], 'limits':{'pv':0.456}})

    entries = [
        WorkspaceFile(f1.resolve(), custom_recipe, fingerprint(f1)),
        WorkspaceFile(f2.resolve(), None, fingerprint(f2)),
    ]
    out_dir = tmp_path / 'attachments'
    out_dir.mkdir()
    updated, _ = w._render_workspace_attachments(
        entries, out_dir, reports=False, summary=True, report_progress=lambda *_: None)
    assert updated[0].recipe['display']['color_scale_mode'] == 'global'
    assert updated[1].recipe['display']['color_scale_mode'] == 'auto'
    for entry in updated:
        assert entry.recipe['single_metrics']['visible'] == ['pv', 'rms']
        assert entry.recipe['single_metrics']['limits']['pv'] == pytest.approx(0.456)
    assert custom_recipe['single_metrics']['limits']['pv'] == pytest.approx(0.123)


def test_spatial_gaussian_over_250k_defers_cleanly_during_active_task(main_window):
    _, w = main_window
    n = 250_010
    w.df_raw = pd.DataFrame({
        'X': np.linspace(0.0, 10.0, n),
        'Y': np.linspace(0.0, 10.0, n) % 5.0,
        'Z': np.zeros(n),
    })
    w.manual_mask = np.ones(n, dtype=bool)
    w.temp_selected_mask = np.zeros(n, dtype=bool)
    w.cb_filter.blockSignals(True)
    w.cb_filter.setCurrentIndex(4)
    w.cb_filter.blockSignals(False)
    w._task_thread = object()
    w._pending_sigma_reanalysis = False
    w._import_mapping_ready = False
    try:
        w.isVisible = lambda: True
        w.update_analysis()
        assert w._pending_sigma_reanalysis is True
        assert w._import_mapping_ready is True
    finally:
        w._task_thread = None
        w._pending_sigma_reanalysis = False


def test_manual_deletion_replay_preserves_mode4_and_xy_scope(main_window, tmp_path):
    _, w = main_window
    x, y = np.meshgrid(np.linspace(0, 4, 5), np.linspace(0, 4, 5))
    csv_path = tmp_path / 'del.csv'
    pd.DataFrame({'X': x.ravel(), 'Y': y.ravel(), 'Z': 0.01 * x.ravel()}).to_csv(csv_path, index=False)
    assert w.load_path(csv_path)

    # Enable Spatial Gaussian (mode 4) and an ROI covering only x in [0, 2], y in [0, 2].
    w.cb_filter.setCurrentIndex(4)
    w.roi_enabled = True
    w.roi_shapes = [{'type': 'rect', 'view': 'XY', 'cx': 1.0, 'cy': 1.0, 'width': 2.0, 'height': 2.0, 'enabled': True}]
    w.update_analysis()

    # Interactive XY deletion covering points OUTSIDE the ROI (x in [2.5, 4.5], y in [2.5, 4.5]).
    w.selection_mode = 'delete'
    w.on_select(SimpleNamespace(xdata=2.5, ydata=2.5), SimpleNamespace(xdata=4.5, ydata=4.5), 'XY')
    op = w.pending_delete_operation
    assert op is not None
    assert op['selected_count'] == 4

    cleaned = w._clean_manual_delete_operations([op])
    assert cleaned[0]['filter']['mode_index'] == 4

    replayed_mask = w._manual_delete_mask_for_operation(cleaned[0])
    assert int(replayed_mask.sum()) == op['selected_count']


def test_batch_process_applies_pixel_xy_pitch_and_origin(main_window, tmp_path):
    _, w = main_window
    px, py = np.meshgrid(np.arange(1, 6, dtype=int), np.arange(2, 7, dtype=int))
    pitch_x_um, pitch_y_um = 50.0, 100.0
    origin_x, origin_y = 1.0, 2.0
    x_mm = (px - origin_x) * pitch_x_um / 1000.0
    y_mm = (py - origin_y) * pitch_y_um / 1000.0
    # Plane Z = 0.002 * X_mm - 0.003 * Y_mm (mm) -> Ry = -atan(0.002) = -2000 urad, Rx = atan(-0.003) = -3000 urad
    z_mm = 0.002 * x_mm - 0.003 * y_mm
    f1 = tmp_path / 'pix.csv'
    pd.DataFrame({'PX': px.ravel(), 'PY': py.ravel(), 'Z': z_mm.ravel()}).to_csv(f1, index=False)

    w.input_layout_mode = 'pixel_xy'
    w.height_matrix_pitch_x_um = pitch_x_um
    w.height_matrix_pitch_y_um = pitch_y_um
    w.pixel_origin_x = origin_x
    w.pixel_origin_y = origin_y
    assert w.load_path(f1)
    w.cb_x_col.setCurrentText('PX')
    w.cb_y_col.setCurrentText('PY')
    w.cb_z_col.setCurrentText('Z')
    w.cb_x_unit.setCurrentText('mm')
    w.cb_y_unit.setCurrentText('mm')
    w.cb_z_unit.setCurrentText('mm')
    w.apply_mapping()

    params = w._capture_batch_params()
    out_dir = tmp_path / 'batch_out'
    out_dir.mkdir()
    payload = w._run_batch([str(f1)], str(out_dir), params)
    assert payload['results'][0]['status'] == 'ok'
    summary = pd.read_csv(payload['summary_path'])
    # Expected: Rx = -3000 urad, Ry = -2000 urad (or matching sign convention with main window)
    assert summary['Rx_urad'].iloc[0] == pytest.approx(w.last_metrics['rx'], rel=1e-3)
    assert summary['Ry_urad'].iloc[0] == pytest.approx(w.last_metrics['ry'], rel=1e-3)


def test_sparse_points_increment_analysis_revision(main_window, tmp_path):
    _, w = main_window
    x, y = np.meshgrid(np.linspace(0, 2, 4), np.linspace(0, 2, 4))
    csv_path = tmp_path / 'sparse.csv'
    pd.DataFrame({'X': x.ravel(), 'Y': y.ravel(), 'Z': 0.01 * x.ravel()}).to_csv(csv_path, index=False)
    assert w.load_path(csv_path)
    rev_before = w._analysis_revision
    w.manual_mask[:] = False
    w.manual_mask[0] = True
    w.update_analysis()
    assert w._analysis_revision > rev_before
    assert len(w.active_idx) == 1


def test_reopen_modified_inactive_workspace_file_succeeds(main_window, tmp_path):
    app, w = main_window
    x, y = np.meshgrid(np.linspace(0, 2, 4), np.linspace(0, 2, 4))
    f1 = tmp_path / 'a.csv'
    f2 = tmp_path / 'b.csv'
    pd.DataFrame({'X': x.ravel(), 'Y': y.ravel(), 'Z': np.zeros(x.size)}).to_csv(f1, index=False)
    pd.DataFrame({'X': x.ravel(), 'Y': y.ravel(), 'Z': np.ones(x.size) * 0.01}).to_csv(f2, index=False)
    assert w.open_workspace_file(f1)
    _wait(app, w)
    w.append_workspace_files([f2])
    _wait(app, w)
    assert len(w._workspace_files) == 2
    # Switch to f2 so its fingerprint is recorded, then back to f1.
    w._open_workspace_item(list(w._workspace_files), 1)
    _wait(app, w)
    w._open_workspace_item(list(w._workspace_files), 0)
    _wait(app, w)
    # Modify f2 on disk (also change file size so fingerprint definitely changes).
    pd.DataFrame({'X': x.ravel(), 'Y': y.ravel(), 'Z': np.ones(x.size) * 0.05123456}).to_csv(f2, index=False)
    # Explicit open_workspace_file (「更换文件」) must succeed instead of looping on stale fingerprint.
    assert w.open_workspace_file(f2)
    _wait(app, w)
    assert w._workspace_active == 1


def test_rotated_anisotropic_matrix_spatial_gaussian_uses_correct_pitches(main_window):
    _, w = main_window
    rows, cols = np.meshgrid(np.arange(15), np.arange(15), indexing='ij')
    rr, cc = rows.ravel(), cols.ravel()
    # Original: pitch_col = 0.02 mm along X, pitch_row = 0.20 mm along Y (10:1 anisotropy)
    x_orig = cc * 0.02
    y_orig = rr * 0.20
    rng = np.random.default_rng(7)
    z = rng.normal(0.0, 0.01, size=rr.size)
    out_orig = w.spatial_gaussian_filter(x_orig, y_orig, z, sigma_mm=0.1, matrix_rc=(rr, cc))
    # Rotate 90 degrees (SWAP X and Y without transposing rr/cc): result must be identical!
    out_rot = w.spatial_gaussian_filter(y_orig, x_orig, z, sigma_mm=0.1, matrix_rc=(rr, cc))
    np.testing.assert_allclose(out_rot, out_orig, atol=1e-12)


def test_generic_plane_fit_163_ux_and_isolation_fixes(tmp_path, monkeypatch):
    import shutil
    from surface_analyzer.widgets import NoWheelComboBox
    from surface_analyzer.plotting import DEFAULT_3D_AZIMUTH, DEFAULT_3D_ELEVATION

    local = tmp_path / 'local'
    ext_src = Path(__file__).resolve().parents[1] / 'extensions' / 'generic-plane-fit'
    shutil.copytree(ext_src, local / 'SurfaceRxyZxyAnalyzer' / 'module_extensions' / 'generic-plane-fit')
    monkeypatch.setenv('LOCALAPPDATA', str(local))

    app = QApplication.instance() or QApplication([])
    w = SurfaceAnalyzerPro(settings=QSettings(str(tmp_path / 's.ini'), QSettings.Format.IniFormat))
    w._workflow_notice = lambda *args: None
    try:
        module = next(m for m in w._extension_modules if m.key == 'generic-plane-fit')
        for combo in (module.kind, module.unit, module.construct_kind, module.origin, module.view,
                      *module.operands, *module.sources, *module.axes):
            assert isinstance(combo, NoWheelComboBox)
        assert (module.ax.elev, module.ax.azim) == (DEFAULT_3D_ELEVATION, DEFAULT_3D_AZIMUTH)

        # Add 3 points -> construct plane & line, plus an unrelated point P_extra
        module.add_coordinate_point('P1', [0.0, 0.0, 0.0])
        module.add_coordinate_point('P2', [2.0, 0.0, 0.0])
        module.add_coordinate_point('P3', [0.0, 2.0, 0.0])
        module.add_coordinate_point('P_extra', [5.0, 5.0, 1.0])
        module.construct_kind.setCurrentText('三点平面')
        for combo, name in zip(module.operands, ('P1', 'P2', 'P3')):
            combo.setCurrentText(name)
        module.construct_name.setText('BasePlane')
        module.construct_button.click()

        # Build frame from BasePlane + P1
        module.workflow.setCurrentIndex(1)
        module.sources[0].setCurrentText('BasePlane')
        module.origin.setCurrentText('P1')
        module.frame_name.setText('Frame1')
        module.build_frame()
        assert module.frame is not None and module.frame['name'] == 'Frame1'

        # Typing a new frame name must NOT wipe the active saved frame
        module.frame_name.setText('Frame2')
        assert module.frame is not None and module.frame['name'] == 'Frame1'

        # Removing an UNRELATED feature (P_extra) must NOT wipe the active saved frame
        module.table.clearSelection()
        for row in range(module.table.rowCount()):
            if module.table.item(row, 0).text() == 'P_extra':
                module.table.selectRow(row)
                break
        module.remove_selected()
        assert 'P_extra' not in module.records
        assert module.frame is not None and module.frame['name'] == 'Frame1'

        # Point feature shows '—' (not '不可定义') for Rx/Ry in results table
        module.table.clearSelection()
        module.table.selectRow(0)  # P1
        module.workflow.setCurrentIndex(2)
        assert module.results.item(0, 1).text() == '—'
        assert module.results.item(0, 2).text() == '—'

        # Reset view restores unified (45, -135) camera
        module.ax.view_init(elev=10, azim=20)
        module.reset_view()
        assert (module.ax.elev, module.ax.azim) == (DEFAULT_3D_ELEVATION, DEFAULT_3D_AZIMUTH)
    finally:
        w.close()
        w.deleteLater()
        app.processEvents()



def test_preverified_commit_no_ui_resolve(main_window, tmp_path, monkeypatch):
    import threading
    app, w = main_window
    for invalid in ('~', '~/', '~' + chr(92), ' ~notarealaccount/test.csv'):
        assert w._sanitize_recent_path(invalid) is None
        assert not w.open_workspace_file(invalid)
        assert not w.load_path(invalid)
    path = (tmp_path / 'probe.csv').resolve()
    path.write_text('X,Y,Z\n0,0,1\n0,1,2\n1,0,2\n1,1,3\n')
    fp = fingerprint(path)
    calls = []
    for name in ('resolve', 'stat', 'is_file', 'exists'):
        original = getattr(Path, name)
        def guard(self, *args, _fn=original, **kwargs):
            if self == path and threading.current_thread() is threading.main_thread():
                calls.append(_fn.__name__)
            return _fn(self, *args, **kwargs)
        monkeypatch.setattr(Path, name, guard)
    assert w.open_workspace_file(path, _preverified_fingerprint=fp)
    _wait(app, w)
    assert w.df_raw is not None
    assert not calls
