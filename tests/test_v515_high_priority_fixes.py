"""Regression tests for V5.1.5 high-priority bug fixes."""
import os
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import numpy as np
import pandas as pd
import pytest
from PyQt6.QtCore import QSettings
from PyQt6.QtWidgets import QApplication

from surface_analyzer.app import SurfaceAnalyzerPro
from surface_analyzer.file_workspace import WorkspaceFile, fingerprint, read_group, write_group


@pytest.fixture
def main_window(tmp_path):
    app = QApplication.instance() or QApplication([])
    window = SurfaceAnalyzerPro(
        settings=QSettings(str(tmp_path / 'settings.ini'), QSettings.Format.IniFormat))
    window._workflow_notice = lambda *args: None
    yield app, window
    window.close()
    window.deleteLater()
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
    w._workspace_files = [WorkspaceFile(link_dir / 'data/0/sample.csv', None, fingerprint(entries[0].path))]
    w._workspace_active = 0
    w.transform_pipeline = ['ROT180']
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

    entries = [
        WorkspaceFile(f1.resolve(), custom_recipe, fingerprint(f1)),
        WorkspaceFile(f2.resolve(), None, fingerprint(f2)),
    ]
    out_dir = tmp_path / 'attachments'
    out_dir.mkdir()
    updated, _ = w._render_workspace_attachments(
        entries, out_dir, reports=False, summary=True, report_progress=lambda *_: None)
    assert updated[0].recipe['display']['color_scale_mode'] == 'global'
    assert updated[0].recipe['single_metrics']['visible'] == ['mean_z', 'rx', 'ry', 'std3']
    assert updated[0].recipe['single_metrics']['limits']['pv'] == pytest.approx(0.123)
    assert updated[1].recipe['display']['color_scale_mode'] == 'auto'
    assert updated[1].recipe['single_metrics']['limits']['pv'] is None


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
