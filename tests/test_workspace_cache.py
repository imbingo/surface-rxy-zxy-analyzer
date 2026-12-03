"""Cache restoration must skip parsing and analysis while preserving file-local edits."""
import os
import time
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import numpy as np
from PyQt6.QtCore import QSettings
from PyQt6.QtWidgets import QApplication

from surface_analyzer.app import SurfaceAnalyzerPro
from surface_analyzer.workspace_cache import WorkspaceCache


def wait(app, window):
    deadline = time.monotonic() + 20
    while window._task_thread is not None or window._pending_sigma_reanalysis:
        assert time.monotonic() < deadline
        app.processEvents()
        time.sleep(.005)
    app.processEvents()


def test_switch_restores_processed_points_without_reading_or_refitting(tmp_path):
    app = QApplication.instance() or QApplication([])
    window = SurfaceAnalyzerPro(settings=QSettings(str(tmp_path/'cache.ini'), QSettings.Format.IniFormat))
    window._workspace_cache.max_entries = 1
    window.resize(1530, 960)
    window.show()
    app.processEvents()
    x, y = np.meshgrid(np.arange(10.), np.arange(9.))
    paths = [tmp_path/'first.csv', tmp_path/'second.csv']
    for index, path in enumerate(paths):
        np.savetxt(path, np.column_stack((x.ravel(), y.ravel(), (.01*x+.02*y+index).ravel())),
                   delimiter=',', header='X (mm),Y (mm),Z (mm)', comments='')
    try:
        window.append_workspace_files(paths)
        wait(app, window)
        window._switch_workspace_item(window._workspace_list.item(0))
        wait(app, window)
        window.transform_pipeline = ['ORIGIN(0,0)']
        window.roi_enabled = True
        window.roi_shapes = [dict(type='rect', view='XY', cx=0, cy=0, width=6, height=6, enabled=True)]
        window.manual_mask[45] = False
        window.cb_filter.setCurrentIndex(1)
        window.update_analysis()
        wait(app, window)
        indices = window.active_idx.copy()
        filtered = window._analysis_z_full.copy()
        metrics = dict(window.last_metrics)
        window.canvas.ax_xy.set_xlim(-2, 2)
        window._switch_workspace_item(window._workspace_list.item(1))
        wait(app, window)
        with patch.object(window, '_read_table', side_effect=AssertionError('unexpected file read')),              patch.object(window, 'update_analysis', side_effect=AssertionError('unexpected refit')):
            window._switch_workspace_item(window._workspace_list.item(0))
            wait(app, window)
        np.testing.assert_array_equal(window.active_idx, indices)
        np.testing.assert_array_equal(window._analysis_z_full, filtered)
        assert window.last_metrics == metrics
        assert not window.manual_mask[45]
        assert window.cb_filter.currentIndex() == 1
        assert window.transform_pipeline == ['ORIGIN(0,0)']
        np.testing.assert_allclose(window.canvas.ax_xy.get_xlim(), [-2, 2])
        assert window._point_selection_ready
        if directory := os.environ.get('FEATURE_QA_SCREENSHOTS'):
            from pathlib import Path
            Path(directory).mkdir(parents=True, exist_ok=True)
            # Raster drawing has its own queued completion outside the analysis worker.
            for _ in range(30):
                app.processEvents()
                time.sleep(.01)
            assert window.grab().save(str(Path(directory)/'workspace-cache.png'))
        # A real edit recomputes normally after restoration.
        with patch.object(window, 'update_analysis', wraps=window.update_analysis) as analyze:
            window.cb_filter.setCurrentIndex(0)
            wait(app, window)
            assert analyze.called
    finally:
        window.close()


def test_cache_budget_evicts_oldest_and_prune_releases_files():
    cache = WorkspaceCache(budget_bytes=1000, max_entries=2)
    cache.put('a', np.zeros(50))
    cache.put('b', np.zeros(50))
    cache.put('c', np.zeros(50))
    assert cache.take('a') is None
    assert cache.take('b') is not None
    cache.put('huge', np.zeros(200))
    assert cache.take('huge') is None
    assert cache.size_bytes <= cache.budget_bytes
    cache.prune(set())
    assert cache.size_bytes == 0 and not cache.entries
