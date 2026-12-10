"""Regression tests for V5.1.8 stability, async offloading, cache fingerprint, and UX upgrades."""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PyQt6.QtCore import QSettings, QTimer
from PyQt6.QtWidgets import QApplication

from surface_analyzer.app import SurfaceAnalyzerPro
from surface_analyzer.mixins.analysis import AnalysisMixin
from surface_analyzer.rendering.raster import build_xy_raster, raster_rgba
from surface_analyzer.vig_automation import scan_material_folder
from surface_analyzer.vig_automation_dialog import VigAutomationDialog
from surface_analyzer.workers import (
    TaskCancelled,
    TaskTimedOut,
    run_in_subprocess,
    sha256_file_dialog,
)


def _sleep_subprocess(seconds, value):
    import time as _t
    _t.sleep(seconds)
    return value


def _make_window(tmp_path):
    app = QApplication.instance() or QApplication([])
    settings = QSettings(str(tmp_path / 'settings.ini'), QSettings.Format.IniFormat)
    w = SurfaceAnalyzerPro(settings=settings)
    return app, w


def _load_synthetic_df(w, n=400, *, with_outliers=False):
    rng = np.random.default_rng(42)
    side = int(np.ceil(np.sqrt(n)))
    gx, gy = np.meshgrid(np.linspace(0.0, 10.0, side), np.linspace(0.0, 10.0, side))
    x = gx.ravel()[:n].astype(float)
    y = gy.ravel()[:n].astype(float)
    z = 0.002 * x - 0.001 * y + 1.0 + rng.normal(0.0, 1e-4, size=n)
    if with_outliers and n >= 20:
        z[:5] += 0.5  # obvious 500 um spikes
    df = pd.DataFrame({'X': x, 'Y': y, 'Z': z})
    w.df_raw = df
    w.absolute_raw_df = df.copy()
    w.manual_mask = np.ones(n, dtype=bool)
    w.temp_selected_mask = np.zeros(n, dtype=bool)
    w._df_version += 1
    w._trans_cache_key = None
    w._trans_cache_data = None
    w._sigma_async_result = None
    w._local_median_async_result = None
    w._spatial_async_result = None
    w.import_info = {'mapped_point_frame': True, 'input_semantics': 'xyz_physical'}
    return df


def _pump_until(app, predicate, timeout_s=10.0):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            return True
        time.sleep(0.01)
    app.processEvents()
    return bool(predicate())


# ---------------------------------------------------------------------------
# 1. Unified background task close, cancel, timeout, and subprocess isolation
# ---------------------------------------------------------------------------

def test_close_window_while_background_task_running_cancels_safely(tmp_path):
    app, w = _make_window(tmp_path)
    started = threading.Event()
    cancelled_seen = threading.Event()
    stale_success_called = {'flag': False}

    def long_work(progress, cancel_event):
        started.set()
        for step in range(200):
            if cancel_event.is_set():
                cancelled_seen.set()
                raise TaskCancelled()
            progress(min(99, step), f'步骤 {step}')
            time.sleep(0.01)
        return 'should-not-deliver'

    w.show()
    app.processEvents()
    ok = w._run_background_task(
        '测试长任务', long_work,
        on_success=lambda _res: stale_success_called.__setitem__('flag', True),
    )
    assert ok
    assert started.wait(timeout=3.0)

    # Closing while task is running must defer close, trigger immediate cancel, and NOT crash.
    w.close()
    assert w._closing_after_task is True
    assert cancelled_seen.wait(timeout=2.0)
    assert _pump_until(app, lambda: w._window_destroyed and not w._retaining_threads, timeout_s=5.0)
    assert stale_success_called['flag'] is False


def test_sha256_file_dialog_cancel_is_immediate(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    big = tmp_path / 'large.bin'
    big.write_bytes(b'\xab' * (128 * 1024))

    from PyQt6.QtWidgets import QProgressDialog, QPushButton
    import surface_analyzer.workers as workers_mod

    orig_sha = workers_mod.sha256_file

    def slow_sha(path, progress=None, cancel_event=None, chunk_size=4 * 1024 * 1024, deadline=None):
        def slowed_progress(pct, msg):
            if progress is not None:
                progress(pct, msg)
            time.sleep(0.05)
        return orig_sha(path, progress=slowed_progress, cancel_event=cancel_event,
                        chunk_size=4096, deadline=deadline)

    monkeypatch.setattr(workers_mod, 'sha256_file', slow_sha)

    def trigger_cancel():
        for widget in app.topLevelWidgets():
            if isinstance(widget, QProgressDialog):
                btn = widget.findChild(QPushButton)
                if btn is not None:
                    btn.click()
                else:
                    widget.canceled.emit()
                return

    QTimer.singleShot(80, trigger_cancel)
    started = time.monotonic()
    with pytest.raises(TaskCancelled):
        sha256_file_dialog(None, big)
    elapsed = time.monotonic() - started
    assert elapsed < 2.0


def test_background_task_timeout_reports_clear_error(tmp_path):
    app, w = _make_window(tmp_path)
    errors = []
    try:
        def slow_work(progress, cancel_event):
            for _ in range(100):
                if cancel_event.is_set():
                    raise TaskCancelled()
                progress(20, '等待超时测试')
                time.sleep(0.02)
            return 'done'

        ok = w._run_background_task(
            '超时测试任务', slow_work,
            on_success=lambda _r: None,
            on_error=lambda msg: errors.append(msg),
            timeout_s=0.15,
        )
        assert ok
        assert _pump_until(app, lambda: bool(errors) and w._task_thread is None, timeout_s=5.0)
        assert any('超时' in e for e in errors)
    finally:
        w.close()
        _pump_until(app, lambda: w._window_destroyed, timeout_s=3.0)


def test_run_in_subprocess_success_cancel_and_timeout():
    # Normal completion
    assert run_in_subprocess(_sleep_subprocess, args=(0.02, 123), timeout_s=5.0) == 123

    # Cooperative cancel terminates subprocess quickly
    ev = threading.Event()
    t = threading.Timer(0.15, ev.set)
    t.start()
    try:
        t0 = time.monotonic()
        with pytest.raises(TaskCancelled):
            run_in_subprocess(_sleep_subprocess, args=(10.0, 0), timeout_s=10.0, cancel_event=ev)
        assert (time.monotonic() - t0) < 3.0
    finally:
        t.cancel()

    # Timeout terminates subprocess with TaskTimedOut
    t0 = time.monotonic()
    with pytest.raises(TaskTimedOut):
        run_in_subprocess(_sleep_subprocess, args=(10.0, 0), timeout_s=0.2, stage='隔离测试')
    assert (time.monotonic() - t0) < 3.0


# ---------------------------------------------------------------------------
# 2. Collision-resistant sigma/local-median cache key & stale rejection
# ---------------------------------------------------------------------------

def test_sigma_cache_key_distinguishes_260k_same_sum_deletions_and_z_edits(tmp_path):
    app, w = _make_window(tmp_path)
    try:
        n = 260_000
        x = np.linspace(0.0, 100.0, n, dtype=float)
        y = np.sin(x) * 10.0
        z = 0.001 * x + 0.002 * y + 1.0
        # Only [101, 102] are outliers while [100, 103] are normal inliers,
        # so deleting [100, 103] vs deleting [101, 102] yields distinct active point sets.
        z[101] -= 5.0
        z[102] -= 5.0
        df = pd.DataFrame({'X': x, 'Y': y, 'Z': z})
        w.df_raw = df
        w.absolute_raw_df = df.copy()
        w.manual_mask = np.ones(n, dtype=bool)
        w._df_version += 1

        mask_a = np.ones(n, dtype=bool)
        mask_a[[100, 103]] = False
        idx_a = np.where(mask_a)[0]

        mask_b = np.ones(n, dtype=bool)
        mask_b[[101, 102]] = False
        idx_b = np.where(mask_b)[0]

        # Sanity check: old naive key components are IDENTICAL!
        assert len(idx_a) == len(idx_b)
        assert int(idx_a[0]) == int(idx_b[0])
        assert int(idx_a[-1]) == int(idx_b[-1])
        assert int(idx_a.sum()) == int(idx_b.sum())

        # New collision-resistant cache key MUST distinguish them!
        key_a = w._build_sigma_cache_key(idx_a, x, y, z, 3.0, 5, 'order1', 1)
        key_b = w._build_sigma_cache_key(idx_b, x, y, z, 3.0, 5, 'order1', 1)
        assert key_a != key_b

        # Changing Z values alone (same _df_version and same idx_a) MUST also invalidate!
        z_mod = z.copy()
        z_mod[500] += 0.123
        key_a_zmod = w._build_sigma_cache_key(idx_a, x, y, z_mod, 3.0, 5, 'order1', 1)
        assert key_a != key_a_zmod

        # Verify actual filter results match independent recomputation and cache reuses validly
        w.cb_filter.blockSignals(True)
        w.cb_filter.setCurrentIndex(3)
        w.cb_filter.blockSignals(False)

        w.manual_mask = mask_a.copy()
        w.update_analysis()
        active_a = w.active_idx.copy()
        expected_keep_a = AnalysisMixin.filter_keep_mask(
            x[idx_a], y[idx_a], z[idx_a], 3, sigma_k=w.spin_sigma.value(),
            sigma_iters=w.spin_sigma_iter.value(), sigma_residual_order='order1', detrend_order=1)
        np.testing.assert_array_equal(active_a, idx_a[expected_keep_a])

        # Switch to mask_b (same count/first/last/sum!) -> MUST recompute, NOT reuse mask_a!
        w.manual_mask = mask_b.copy()
        w.update_analysis()
        active_b = w.active_idx.copy()
        expected_keep_b = AnalysisMixin.filter_keep_mask(
            x[idx_b], y[idx_b], z[idx_b], 3, sigma_k=w.spin_sigma.value(),
            sigma_iters=w.spin_sigma_iter.value(), sigma_residual_order='order1', detrend_order=1)
        np.testing.assert_array_equal(active_b, idx_b[expected_keep_b])
        assert not np.array_equal(active_a, active_b)

        # Legitimate cache reuse: calling update_analysis again with identical state reuses cache!
        calls = {'n': 0}
        orig_filter = w.filter_keep_mask

        def counted_filter(*args, **kwargs):
            calls['n'] += 1
            return orig_filter(*args, **kwargs)

        w.filter_keep_mask = counted_filter
        w.update_analysis()
        assert calls['n'] == 0, 'Expected legitimate sigma cache hit without recomputation'
    finally:
        w.close()
        _pump_until(app, lambda: w._window_destroyed, timeout_s=3.0)


# ---------------------------------------------------------------------------
# 3. Heavy operations off UI thread: local median, ROI rebuild, async scan
# ---------------------------------------------------------------------------

def test_local_median_runs_async_and_matches_sync_exact(tmp_path):
    app, w = _make_window(tmp_path)
    try:
        df = _load_synthetic_df(w, n=110_000, with_outliers=True)
        w.show()
        app.processEvents()

        heartbeats = {'count': 0}
        hb = QTimer()
        hb.setInterval(15)
        hb.timeout.connect(lambda: heartbeats.__setitem__('count', heartbeats['count'] + 1))
        hb.start()

        w.cb_filter.setCurrentIndex(2)  # 局部中位数滤波
        assert w._task_thread is not None or w._local_median_async_result is not None
        assert _pump_until(app, lambda: w._task_thread is None and w.last_metrics is not None, timeout_s=20.0)
        hb.stop()

        # Verify exact match with synchronous local_median_filter
        x = df['X'].to_numpy(dtype=float)
        y = df['Y'].to_numpy(dtype=float)
        z = df['Z'].to_numpy(dtype=float)
        expected_keep = AnalysisMixin.filter_keep_mask(
            x, y, z, 2, k=w.spin_k.value(), threshold_mm=w.spin_thresh.value() * 1e-3)
        np.testing.assert_array_equal(w.active_idx, np.where(expected_keep)[0])
        assert heartbeats['count'] > 0
    finally:
        w.close()
        _pump_until(app, lambda: w._window_destroyed, timeout_s=5.0)


def test_local_median_cancel_works_between_chunks():
    n = 120_000
    rng = np.random.default_rng(7)
    x = rng.uniform(0, 10, n)
    y = rng.uniform(0, 10, n)
    resids = rng.normal(0, 1e-4, n)
    ev = threading.Event()
    ev.set()
    with pytest.raises(TaskCancelled):
        AnalysisMixin.local_median_filter(x, y, resids, k=12, threshold_mm=0.005, cancel_event=ev)


def test_vig_async_scan_does_not_block_ui_and_handles_share_errors(tmp_path, monkeypatch):
    app, w = _make_window(tmp_path)
    try:
        mat = tmp_path / 'MAT_ASYNC'
        mat.mkdir()
        (mat / '束区_mid.csv').write_text('X,Y,Z\n0,0,1\n1,0,1\n0,1,1\n', encoding='utf-8')

        dlg = VigAutomationDialog(w)
        dlg.root.setText(str(tmp_path))
        dlg.code.setText('MAT_ASYNC')
        dlg.folder = mat
        dlg.material_queue = [mat]
        dlg.running = True
        dlg.plans = {k: None for k in ('gap2', 'gap3', 'gap2_pre', 'gap3_pre')}
        dlg.angle_recipes = {}
        dlg.vig_config = None
        dlg.gap_tolerance_mm = 0.5
        dlg.normalize_xy = False
        dlg.reader = None
        dlg.show()
        app.processEvents()

        # Simulate slow network share read_state inside background thread
        def slow_state(target):
            time.sleep(0.15)
            return {
                'version': 1, 'sources': {}, 'plans': {k: None for k in ('gap2', 'gap3', 'gap2_pre', 'gap3_pre')},
                'gap_tolerances_mm': {}, 'reports_included': False, 'source_report_version': 4, 'done': {},
            }

        monkeypatch.setattr('surface_analyzer.vig_automation_dialog.read_state', slow_state)
        heartbeats = {'count': 0}
        hb = QTimer()
        hb.setInterval(15)
        hb.timeout.connect(lambda: heartbeats.__setitem__('count', heartbeats['count'] + 1))
        hb.start()

        dlg.scan_locked()
        assert dlg._scan_thread is not None
        assert _pump_until(app, lambda: dlg._scan_thread is None, timeout_s=5.0)
        hb.stop()
        assert heartbeats['count'] >= 2, 'UI heartbeat must stay alive during network scan'
        assert dlg.table.item(0, 1).text() == '束区_mid.csv'

        # Verify scan_material_folder handles disconnected/inaccessible folder gracefully
        bad_dir = tmp_path / 'MISSING_DIR'
        snap = scan_material_folder(bad_dir, dlg.keywords, dlg.enabled_roles)
        assert snap['exists'] is False

        dlg.close()
        _pump_until(app, lambda: not dlg._scan_retaining_threads, timeout_s=3.0)
    finally:
        w.close()
        _pump_until(app, lambda: w._window_destroyed, timeout_s=3.0)


def test_combined_workflow_import_filter_roi_delete_undo_redo_switch_close(tmp_path):
    app, w = _make_window(tmp_path)
    try:
        # 1. Import synthetic data
        _load_synthetic_df(w, n=400, with_outliers=True)
        w.update_analysis()
        assert w.last_metrics is not None
        base_count = len(w.active_idx)
        assert base_count == 400

        # 2. Filter (MAD)
        w.cb_filter.setCurrentIndex(1)
        assert w.n_filtered >= 5
        filtered_count = len(w.active_idx)
        assert filtered_count < base_count

        # 3. ROI
        w.roi_enabled = True
        w.roi_shapes = [{'id': 1, 'name': 'ROI 1', 'type': 'rect', 'view': 'XY',
                         'cx': 5.0, 'cy': 5.0, 'width': 6.0, 'height': 6.0, 'enabled': True}]
        w.update_analysis()
        roi_count = len(w.active_idx)
        assert 3 <= roi_count < filtered_count

        # 4. Delete points + Undo / Redo
        w.temp_selected_mask = np.zeros(400, dtype=bool)
        w.temp_selected_mask[w.active_idx[:5]] = True
        w.apply_manual_deletion()
        after_del = len(w.active_idx)
        assert after_del == roi_count - 5

        w.undo_processing()
        assert len(w.active_idx) == roi_count

        w.redo_processing()
        assert len(w.active_idx) == after_del

        # 5. Switch file (load new dataset)
        _load_synthetic_df(w, n=250, with_outliers=False)
        w.roi_enabled = False
        w.roi_shapes = []
        w.cb_filter.setCurrentIndex(0)
        w.update_analysis()
        assert len(w.active_idx) == 250
        assert w.last_metrics is not None
    finally:
        # 6. Close cleanly
        w.close()
        assert _pump_until(app, lambda: w._window_destroyed, timeout_s=3.0)


# ---------------------------------------------------------------------------
# 4. UX & Feature Regressions (XY filtered overlay, Thickness clear, VIG Profiles)
# ---------------------------------------------------------------------------

def test_xy_filtered_points_dimmed_hide_raw_and_raster(tmp_path):
    app, w = _make_window(tmp_path)
    try:
        _load_synthetic_df(w, n=400, with_outliers=True)
        w.cb_filter.setCurrentIndex(1)  # MAD removes the 5 spikes
        assert w.n_filtered >= 5
        assert not w.canvas.btn_xy_filtered_toggle.isHidden()
        assert '灰显' in w.canvas.btn_xy_filtered_toggle.text()

        # Default dimmed mode passes filtered boolean mask to xy_raster
        assert w.xy_raster.source is not None
        assert w.xy_raster.source[4] is not None
        assert int(np.sum(w.xy_raster.source[4])) == w.n_filtered

        # Cycle to hide -> filtered points excluded from xy_raster source
        w._cycle_xy_filtered_display_mode()
        assert w.xy_filtered_display_mode == 'hide'
        assert len(w.xy_raster.source[0]) == len(w.active_idx)
        assert w.xy_raster.source[4] is None

        # Cycle to raw -> all points colored normally without filtered mask
        w._cycle_xy_filtered_display_mode()
        assert w.xy_filtered_display_mode == 'raw'
        assert len(w.xy_raster.source[0]) == 400
        assert w.xy_raster.source[4] is None

        # Raster height mode renders filtered-only pixels as translucent gray without polluting z_mean
        x = np.array([0.0, 1.0, 2.0])
        y = np.array([0.0, 1.0, 2.0])
        z = np.array([1.0, 2.0, 100.0])
        filt = np.array([False, False, True])
        r = build_xy_raster(x, y, z, (-0.5, 2.5, -0.5, 2.5), (3, 3), filtered=filt)
        rgba = raster_rgba(r, 'height', (1.0, 2.0), cmap='turbo')
        assert np.isclose(r.z_limits[1], 2.0)
        assert np.allclose(rgba[2, 2], (0.58, 0.64, 0.72, 0.38))
    finally:
        w.close()
        _pump_until(app, lambda: w._window_destroyed, timeout_s=3.0)


def test_thickness_clear_buttons_for_stack_and_base1(tmp_path):
    app, w = _make_window(tmp_path)
    try:
        _load_synthetic_df(w, n=100)
        w.update_analysis()

        assert not w.btn_clear_gap_stack.isEnabled()
        assert not w.btn_clear_gap_base1.isEnabled()

        w.set_memory_slot('stack')
        w.set_memory_slot('base1')
        w.set_memory_slot('base2')
        assert w.btn_clear_gap_stack.isEnabled()
        assert w.btn_clear_gap_base1.isEnabled()
        assert w.btn_clear_gap_base2.isEnabled()

        # Clearing base1 while base1 is active falls back to base2
        w.gap_active_layer = 'base1'
        w.btn_clear_gap_base1.click()
        assert w.data_base1 is None
        assert not w.btn_clear_gap_base1.isEnabled()
        assert w.gap_active_layer == 'base2'

        # Clearing stack clears data_stack and disables button
        w.btn_clear_gap_stack.click()
        assert w.data_stack is None
        assert not w.btn_clear_gap_stack.isEnabled()
    finally:
        w.close()
        _pump_until(app, lambda: w._window_destroyed, timeout_s=3.0)


def test_vig_automation_multi_profile_crud_and_isolation(tmp_path):
    app, w = _make_window(tmp_path)
    try:
        pl_dir = tmp_path / 'PL_ROOT'
        cl_dir = tmp_path / 'CL_ROOT'
        pl_dir.mkdir()
        cl_dir.mkdir()

        dlg = VigAutomationDialog(w)
        # Default profile uses legacy vig_auto/* keys
        assert dlg.active_profile_id == 'default'
        dlg.root.setText(str(tmp_path))
        dlg.code.setText('DEF001')

        # Create PL profile (cloned) and customize
        pl_id = dlg.create_profile('PL', clone_current=True)
        dlg.root.setText(str(pl_dir))
        dlg.code.setText('PL001')
        dlg.keywords['mid'] = 'PL_mid 束区'
        dlg._save_current_profile_ui()

        # Create CL profile (blank) and customize
        cl_id = dlg.create_profile('CL', clone_current=False)
        assert dlg.root.text() == ''
        dlg.root.setText(str(cl_dir))
        dlg.code.setText('CL001')
        dlg.keywords['mid'] = 'CL_mid 束区'
        dlg._save_current_profile_ui()

        # Switch back to PL -> PL settings restored
        dlg.switch_profile(pl_id)
        assert dlg.root.text() == str(pl_dir)
        assert dlg.code.text() == 'PL001'
        assert dlg.keywords['mid'] == 'PL_mid 束区'

        # Switch back to default -> legacy default settings intact
        dlg.switch_profile('default')
        assert dlg.root.text() == str(tmp_path)
        assert dlg.code.text() == 'DEF001'

        # Rename CL -> CL_V2, reopen dialog and verify persistence
        assert dlg.rename_profile(cl_id, 'CL_V2') is True
        dlg.switch_profile(cl_id)
        dlg.close()

        dlg2 = VigAutomationDialog(w)
        assert dlg2.active_profile_id == cl_id
        assert dlg2.profile_combo.currentText() == 'CL_V2'
        assert dlg2.root.text() == str(cl_dir)
        assert dlg2.code.text() == 'CL001'

        # Cannot delete default; deleting CL_V2 falls back cleanly
        assert dlg2.delete_profile('default') is False
        assert dlg2.delete_profile(cl_id) is True
        assert dlg2.active_profile_id == 'default'
        dlg2.close()
    finally:
        w.close()
        _pump_until(app, lambda: w._window_destroyed, timeout_s=3.0)
