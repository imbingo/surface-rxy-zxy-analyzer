"""Tests for V5.1.8 VIG z_low coupling (slot + 3-layer Z-Down fallback) and Delete key shortcut."""

import importlib.util
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PyQt6.QtCore import Qt, QEvent, QSettings
from PyQt6.QtGui import QKeyEvent
from PyQt6.QtWidgets import QApplication, QLineEdit

from surface_analyzer.app import SurfaceAnalyzerPro
from surface_analyzer.composite_runner import save_snapshot, load_snapshot


def _load_vig_engine():
    ext_dir = Path(__file__).resolve().parents[1] / 'extensions' / 'vig-image'
    spec = importlib.util.spec_from_file_location(
        'vig_ext_v518_pkg', ext_dir / '__init__.py',
        submodule_search_locations=[str(ext_dir)],
    )
    pkg = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = pkg
    spec.loader.exec_module(pkg)
    return importlib.import_module('vig_ext_v518_pkg.engine')


@pytest.fixture(scope='module')
def qapp():
    return QApplication.instance() or QApplication([])


def _grid_xy():
    xs, ys = np.meshgrid(np.linspace(-4.0, 4.0, 4), np.linspace(-3.0, 3.0, 3))
    return xs.ravel(), ys.ravel()


def test_vig_zlow_slot_matches_reference_formula():
    engine = _load_vig_engine()
    x, y = _grid_xy()
    # Two-layer & three-layer thicknesses in mm (realistic ~440 um and ~740 um)
    two_z = (440.0 + 0.25 * x - 0.15 * y) * 1e-3
    three_z = (740.0 + 0.35 * x - 0.10 * y) * 1e-3
    # z_low in mm with strong 1st-order tilt + quadratic warpage (high-order residual)
    z_low_um_raw = 120.0 + 18.0 * x - 12.0 * y + 0.6 * (x ** 2) - 0.4 * (y ** 2)
    z_low_mm = z_low_um_raw * 1e-3

    two_rec = {'x': x, 'y': y, 'z': two_z, 'name': 'two.csv'}
    three_rec = {'x': x, 'y': y, 'z': three_z, 'name': 'three.csv'}
    z_low_rec = {'x': x, 'y': y, 'z': z_low_mm, 'name': 'z_low.csv'}
    thickness = {'up': 150.0, 'mid': 150.0, 'low': 150.0}

    baseline = engine.compute_vig_image(two_rec, three_rec, thickness)
    assert baseline['z_low_source'] == 'zero'
    np.testing.assert_allclose(baseline['z_low'], 0.0, atol=1e-12)
    np.testing.assert_allclose(baseline['z_img'], baseline['z_img2low'], atol=1e-12)
    np.testing.assert_allclose(baseline['image'], -baseline['z_img'], atol=1e-12)

    coupled = engine.compute_vig_image(two_rec, three_rec, thickness, z_low=z_low_rec)
    assert coupled['z_low_source'] == 'slot'

    # Expected 1st-order detrended z_low residual
    expected_z_low_resid = engine._detrend_z_low_um(x, y, z_low_um_raw)
    np.testing.assert_allclose(coupled['z_low'], expected_z_low_resid, rtol=0, atol=1e-9)
    np.testing.assert_allclose(coupled['z_img2low'], baseline['z_img2low'], rtol=0, atol=1e-9)
    np.testing.assert_allclose(coupled['z_img'], baseline['z_img2low'] + expected_z_low_resid, rtol=0, atol=1e-9)
    np.testing.assert_allclose(coupled['image'], -coupled['z_img'], rtol=0, atol=1e-9)

    # Because z_low has quadratic warpage, RMS / 3σ of z_img must differ from baseline
    assert not np.isclose(coupled['plane']['rms'], baseline['plane']['rms'], rtol=1e-3)


def test_three_layer_z_down_auto_extract_snapshot_and_fallback(qapp):
    engine = _load_vig_engine()
    x, y = _grid_xy()
    z_down_um = 80.0 + 10.0 * x - 8.0 * y + 0.5 * (x ** 2) - 0.3 * (y ** 2)
    three_thickness_um = 740.0 + 0.35 * x - 0.10 * y
    two_thickness_um = 440.0 + 0.25 * x - 0.15 * y

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        three_csv = tmp_path / 'three_layer_dual_probe.csv'
        pd.DataFrame({
            'X': x,
            'Y': y,
            'Z-Up': 200.0 + 0.1 * x,
            'I-Up': np.full(len(x), 95.0),
            'Z-Down': z_down_um,
            'I-Down': np.full(len(x), 92.0),
            'Thickness': three_thickness_um,
        }).to_csv(three_csv, index=False)

        settings = QSettings(str(tmp_path / 'ui.ini'), QSettings.Format.IniFormat)
        w = SurfaceAnalyzerPro(settings=settings)
        try:
            assert w.load_path(str(three_csv))
            # Map Z to Thickness (µm)
            w.cb_z_col.setCurrentText('Thickness')
            w.cb_z_unit.setCurrentText('µm')
            w.cb_x_unit.setCurrentText('mm')
            w.cb_y_unit.setCurrentText('mm')
            w.apply_mapping()
            three_rec = w._current_gap_record()
            assert 'z_down' in three_rec
            np.testing.assert_allclose(three_rec['z_down'], z_down_um * 1e-3, rtol=0, atol=1e-9)

            # Verify snapshot roundtrip preserves z_down
            snap_dir = tmp_path / 'snap'
            snap_dir.mkdir()
            two_rec = {'x': x.copy(), 'y': y.copy(), 'z': two_thickness_um * 1e-3, 'name': 'two.csv',
                       'offset_x': 0.0, 'offset_y': 0.0, 'registration_mode': 'none'}
            up_rec = {'x': x.copy(), 'y': y.copy(), 'z': np.full(len(x), 0.150), 'name': 'up.csv',
                      'offset_x': 0.0, 'offset_y': 0.0, 'registration_mode': 'none'}
            import threading
            gap_payload = w._compute_gap_payload(
                three_rec, two_rec, up_rec, 0.01, lambda *_: None, threading.Event()
            )
            records = {'stack': three_rec, 'base1': two_rec, 'base2': up_rec}
            save_snapshot(snap_dir, {'records': records, 'correspondence': gap_payload['correspondence']})
            loaded = load_snapshot(snap_dir)
            assert 'z_down' in loaded['records']['stack']

            # Reuse thickness inputs propagates z_down into inputs['three']
            reused = engine.reuse_thickness_inputs(loaded['records'], loaded['correspondence'])
            assert 'z_down' in reused['three']

            # Compute VIG without explicit z_low slot -> auto-uses three['z_down']
            res_auto = engine.compute_vig_image(
                reused['two'], reused['three'],
                {'up': reused['up'], 'mid': 150.0, 'low': 150.0},
            )
            assert res_auto['z_low_source'] == 'three_z_down'
            expected_resid = engine._detrend_z_low_um(x, y, z_down_um)
            np.testing.assert_allclose(res_auto['z_low'], expected_resid, rtol=0, atol=1e-9)

            # Explicit z_low slot overrides three['z_down']
            override_um = 50.0 + 0.9 * (x ** 2)
            override_rec = {'x': x.copy(), 'y': y.copy(), 'z': override_um * 1e-3, 'name': 'custom_zlow.csv'}
            res_override = engine.compute_vig_image(
                reused['two'], reused['three'],
                {'up': reused['up'], 'mid': 150.0, 'low': 150.0},
                z_low=override_rec,
            )
            assert res_override['z_low_source'] == 'slot'
            np.testing.assert_allclose(
                res_override['z_low'], engine._detrend_z_low_um(x, y, override_um), rtol=0, atol=1e-9
            )
        finally:
            w.close()


def test_delete_key_shortcut_deletes_selected_points_and_respects_line_edit(qapp):
    x, y = _grid_xy()
    z = (300.0 + 0.5 * x - 0.3 * y) * 1e-3

    with tempfile.TemporaryDirectory() as tmp:
        settings = QSettings(str(Path(tmp) / 'ui.ini'), QSettings.Format.IniFormat)
        w = SurfaceAnalyzerPro(settings=settings)
        try:
            w.show()
            qapp.setActiveWindow(w)
            w.load_memory_result(x, y, z, name='shortcut_test.csv')
            qapp.processEvents()
            n_total = len(w.df_raw)
            assert int(w.manual_mask.sum()) == n_total

            # Select 2 points
            w.temp_selected_mask = np.zeros(n_total, dtype=bool)
            w.temp_selected_mask[:2] = True

            # 1) When focus is inside a QLineEdit, Delete must NOT delete points
            edit = QLineEdit(w)
            edit.show()
            edit.setFocus()
            qapp.processEvents()
            ev_edit = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Delete, Qt.KeyboardModifier.NoModifier)
            handled = w._processing_keys.eventFilter(edit, ev_edit)
            assert not handled
            assert int(w.manual_mask.sum()) == n_total

            # 2) When focus is on canvas (non-text widget), Delete deletes the selected points
            w.canvas._canvases[0].setFocus()
            qapp.processEvents()
            ev_canvas = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Delete, Qt.KeyboardModifier.NoModifier)
            handled = w._processing_keys.eventFilter(w.canvas._canvases[0], ev_canvas)
            assert handled
            assert int(w.manual_mask.sum()) == n_total - 2
            assert not np.any(w.temp_selected_mask)

            # 3) Ctrl+Z undo restores the deleted points
            w.undo_processing()
            assert int(w.manual_mask.sum()) == n_total
        finally:
            w.close()


def test_vig_composite_execute_group_with_and_without_zlow_slot(qapp):
    """Regression test: execute_group must not raise KeyError: 'z_low' and must support optional z_low role."""
    from unittest.mock import patch
    from surface_analyzer.composite_recipe import build_composite, required_roles
    from surface_analyzer.composite_runner import execute_group

    repo_extensions = Path(__file__).resolve().parents[1] / 'extensions'
    engine = _load_vig_engine()
    x, y = _grid_xy()
    two_um = 440.0 + 0.25 * x - 0.15 * y
    three_um = 740.0 + 0.35 * x - 0.10 * y
    z_down_um = 90.0 + 8.0 * x - 5.0 * y + 0.7 * (x ** 2) - 0.4 * (y ** 2)
    z_low_override_um = 40.0 + 1.1 * (x ** 2) + 0.3 * (y ** 2)

    with tempfile.TemporaryDirectory() as tmp, patch(
        'surface_analyzer.module_extensions.module_extension_root', return_value=repo_extensions
    ):
        tmp_path = Path(tmp)
        two_csv = tmp_path / 'sample1_two.csv'
        three_csv = tmp_path / 'sample1_three.csv'
        zlow_csv = tmp_path / 'sample1_zlow.csv'

        pd.DataFrame({'X': x, 'Y': y, 'Thickness': two_um}).to_csv(two_csv, index=False)
        pd.DataFrame({
            'X': x, 'Y': y,
            'Z-Up': np.full(len(x), 100.0),
            'Z-Down': z_down_um,
            'Thickness': three_um,
        }).to_csv(three_csv, index=False)
        pd.DataFrame({'X': x, 'Y': y, 'Z': z_low_override_um}).to_csv(zlow_csv, index=False)

        settings = QSettings(str(tmp_path / 'ui.ini'), QSettings.Format.IniFormat)
        w = SurfaceAnalyzerPro(settings=settings)
        try:
            def snap(csv_path, z_col):
                assert w.load_path(str(csv_path))
                w.cb_x_unit.setCurrentText('mm')
                w.cb_y_unit.setCurrentText('mm')
                w.cb_z_col.setCurrentText(z_col)
                w.cb_z_unit.setCurrentText('µm')
                w.apply_mapping()
                return w._current_gap_record()

            two_rec = snap(two_csv, 'Thickness')
            three_rec = snap(three_csv, 'Thickness')
            zlow_rec = snap(zlow_csv, 'Z')

            electrodes = {
                'up': {'mode': 'fixed', 'value_um': 150.0},
                'mid': {'mode': 'fixed', 'value_um': 150.0},
                'low': {'mode': 'fixed', 'value_um': 150.0},
            }

            # Case 1: No explicit z_low slot -> auto-fallback to 3-layer Z-Down, no KeyError
            recipe_auto = build_composite(
                'vig', {'two': two_rec, 'three': three_rec}, 'vig_auto_zdown',
                electrodes=electrodes, calculation={'tolerance_mm': 0.01},
                export={'csv': True, 'report': False}, app_version=w.APP_VERSION,
                z_low_mode='auto',
            )
            assert required_roles(recipe_auto) == ('two', 'three')
            out_auto = tmp_path / 'out_auto'
            res_auto = execute_group(
                recipe_auto, {'two': str(two_csv), 'three': str(three_csv)}, out_auto
            )
            manual_auto = engine.compute_vig_image(
                two_rec, three_rec, {'up': 150.0, 'mid': 150.0, 'low': 150.0}
            )
            assert manual_auto['z_low_source'] == 'three_z_down'
            assert res_auto['metrics']['rx_urad'] == pytest.approx(manual_auto['plane']['rx'] * 1e6, abs=1e-6)
            assert res_auto['metrics']['rms_um'] == pytest.approx(manual_auto['plane']['rms'] * 1e6, abs=1e-6)

            # Case 2: Explicit z_low slot in VIG composite recipe
            recipe_slot = build_composite(
                'vig', {'two': two_rec, 'three': three_rec, 'z_low': zlow_rec}, 'vig_explicit_zlow',
                electrodes=electrodes, calculation={'tolerance_mm': 0.01},
                export={'csv': True, 'report': False}, app_version=w.APP_VERSION,
                z_low_mode='file',
            )
            assert required_roles(recipe_slot) == ('two', 'three', 'z_low')
            out_slot = tmp_path / 'out_slot'
            res_slot = execute_group(
                recipe_slot,
                {'two': str(two_csv), 'three': str(three_csv), 'z_low': str(zlow_csv)},
                out_slot,
            )
            manual_slot = engine.compute_vig_image(
                two_rec, three_rec, {'up': 150.0, 'mid': 150.0, 'low': 150.0},
                z_low=zlow_rec,
            )
            assert manual_slot['z_low_source'] == 'slot'
            assert res_slot['metrics']['rms_um'] == pytest.approx(manual_slot['plane']['rms'] * 1e6, abs=1e-6)
            assert not np.isclose(res_slot['metrics']['rms_um'], res_auto['metrics']['rms_um'], rtol=1e-3)
        finally:
            w.close()


def test_legacy_v517_gap3_snapshot_invalidation_only_when_three_has_z_down():
    from surface_analyzer.vig_automation import changed_stages

    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        with_zdown = folder / '3层_束区_dual.csv'
        without_zdown = folder / '3层_束区_xyz.csv'
        with_zdown.write_text('X,Y,Z-Up,Z-Down,Thickness\n0,0,10,20,740\n', encoding='utf-8')
        without_zdown.write_text('X,Y,Z\n0,0,740\n', encoding='utf-8')

        legacy_done = {
            'gap3': {
                'dependencies': ['three', 'two', 'up'],
                'zero_xy': True,
                'xy_origin_method': 'scan_bbox_center',
                'correspondence_version': 1,
                # Legacy V5.1.7 state lacks 'z_down_checked'
            },
            'vig': {
                'dependencies': ['three', 'two', 'up'],
                'vig_config': {'tol': 0.01},
                # Legacy V5.1.7 state lacks 'vig_engine_version'
            },
        }

        # 1) Legacy state + 3-layer file WITH Z-Down -> must mark gap3 & vig dirty
        state_with = {
            'sources': {'three': {'name': with_zdown.name, 'relative': with_zdown.name}},
            'done': {k: dict(v) for k, v in legacy_done.items()},
            'plans': {},
            'gap_tolerances_mm': {'gap3': 0.0004},
        }
        dirty_with = changed_stages(
            state_with, set(), {}, 0.0004, {'tol': 0.01}, True, {}, folder=folder
        )
        assert {'gap3', 'vig'} <= dirty_with

        # 2) Legacy state + 3-layer file WITHOUT Z-Down (pure XYZ) -> must NOT trigger pointless recompute
        state_without = {
            'sources': {'three': {'name': without_zdown.name, 'relative': without_zdown.name}},
            'done': {k: dict(v) for k, v in legacy_done.items()},
            'plans': {},
            'gap_tolerances_mm': {'gap3': 0.0004},
        }
        dirty_without = changed_stages(
            state_without, set(), {}, 0.0004, {'tol': 0.01}, True, {}, folder=folder
        )
        assert 'gap3' not in dirty_without
        assert 'vig' not in dirty_without


def test_z_down_unit_metadata_gaussian_filter_and_nan_diagnostics(qapp):
    engine = _load_vig_engine()
    xs, ys = np.meshgrid(np.linspace(-4.0, 4.0, 7), np.linspace(-3.0, 3.0, 5))
    x, y = xs.ravel(), ys.ravel()
    z_down_um = 100.0 + 0.5 * x - 0.3 * y
    z_down_spiky = z_down_um.copy()
    z_down_spiky[len(x) // 2] += 80.0  # Inject sharp spike

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        csv_inferred = tmp_path / 'inferred_unit.csv'
        pd.DataFrame({
            'X': x, 'Y': y, 'Z-Down': z_down_spiky, 'Thickness': 740.0 + 0.1 * x,
        }).to_csv(csv_inferred, index=False)

        csv_explicit = tmp_path / 'explicit_unit.csv'
        pd.DataFrame({
            'X': x, 'Y': y, 'Z-Down (mm)': z_down_um * 1e-3, 'Thickness': 740.0 + 0.1 * x,
        }).to_csv(csv_explicit, index=False)

        settings = QSettings(str(tmp_path / 'ui.ini'), QSettings.Format.IniFormat)
        w = SurfaceAnalyzerPro(settings=settings)
        try:
            # Explicit unit in header
            assert w.load_path(str(csv_explicit))
            w.cb_z_col.setCurrentText('Thickness')
            w.cb_z_unit.setCurrentText('µm')
            w.apply_mapping()
            assert w.import_info['z_down_unit'] == 'mm'
            assert w.import_info['z_down_unit_inferred'] is False

            # Inferred unit + Gaussian low-pass filter on Z also smooths z_down
            assert w.load_path(str(csv_inferred))
            w.cb_z_col.setCurrentText('Thickness')
            w.cb_z_unit.setCurrentText('µm')
            w.apply_mapping()
            assert w.import_info['z_down_unit'] == 'µm'
            assert w.import_info['z_down_unit_inferred'] is True

            raw_rec = w._current_gap_record()
            assert not raw_rec.get('z_down_filtered', False)
            raw_spike = float(raw_rec['z_down'][len(x) // 2])

            w.cb_filter.setCurrentIndex(4)  # Gaussian low-pass
            w.spin_gaussian_sigma.setValue(1.5)
            w.update_analysis()
            filt_rec = w._current_gap_record()
            assert filt_rec.get('z_down_filtered') is True
            assert float(filt_rec['z_down'][len(x) // 2]) < raw_spike - 0.02  # spike smoothed in mm
        finally:
            w.close()

    # NaN in z_low diagnostics
    gx, gy = _grid_xy()
    two_rec = {'x': gx, 'y': gy, 'z': np.full(len(gx), 0.440), 'name': 'two.csv'}
    z_down_nan = np.full(len(gx), 0.100)
    z_down_nan[0] = np.nan
    three_rec = {'x': gx, 'y': gy, 'z': np.full(len(gx), 0.740), 'z_down': z_down_nan, 'name': 'three.csv'}
    res = engine.compute_vig_image(two_rec, three_rec, {'up': 150.0, 'mid': 150.0, 'low': 150.0})
    assert res['n_points'] == len(gx) - 1
    assert res['matching_diagnostic']['z_low_nan_dropped'] == 1
    assert 'NaN' in res['matching_diagnostic']['z_low_warning']
    assert any('z_low' in err['message'] and 'NaN' in err['message'] for err in res['errors'])


def test_vig_automation_dialog_no_wheel_enabled_roles_and_multi_material_failure_advance(qapp):
    from PyQt6.QtCore import QPointF
    from PyQt6.QtGui import QWheelEvent
    from surface_analyzer.vig_automation_dialog import VigAutomationDialog

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        settings = QSettings(str(tmp_path / 'ui.ini'), QSettings.Format.IniFormat)
        w = SurfaceAnalyzerPro(settings=settings)
        try:
            dlg = VigAutomationDialog(w)
            try:
                # 1) Wheel event must NOT alter spinbox / combobox values
                before_tol = dlg.gap_tolerance.value()
                wheel_ev = QWheelEvent(
                    QPointF(5, 5), QPointF(5, 5),
                    Qt.ScrollPhase.NoScrollPhase if False else QPointF(0, 0).toPoint(),
                    QPointF(0, 120).toPoint(),
                    Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
                    Qt.ScrollPhase.NoScrollPhase, False,
                )
                QApplication.sendEvent(dlg.gap_tolerance, wheel_ev)
                assert dlg.gap_tolerance.value() == before_tol

                before_policy = dlg.candidate_policy.currentIndex()
                QApplication.sendEvent(dlg.candidate_policy, wheel_ev)
                assert dlg.candidate_policy.currentIndex() == before_policy

                # 2) Multi-material queue advances past material 1 when material 1 fails VIG
                mat1 = tmp_path / 'MAT001'
                mat2 = tmp_path / 'MAT002'
                mat1.mkdir()
                mat2.mkdir()
                dlg.material_queue = [mat1, mat2]
                dlg.material_index = 0
                dlg.folder = mat1
                dlg.running = True
                dlg.watch_mode.setChecked(True)  # Even if watch_mode checked, multi-material must advance!
                dlg.plans = {}
                dlg.angle_recipes = {}
                dlg.vig_config = {'tol': 0.01}
                dlg.gap_tolerance_mm = 0.0004
                dlg.normalize_xy = True
                dlg.reader = None
                # Simulate material 1 having failed VIG stage
                dlg.failed_stages[(mat1, 'vig')] = 'VIG 计算失败'
                # Also disable pre roles via enabled_roles
                for k in list(dlg.enabled_roles):
                    if k.endswith('_pre'):
                        dlg.enabled_roles[k] = False

                dlg.scan_locked()
                # Material 1 has no runnable stages left -> must advance to MAT002!
                assert dlg.material_index == 1
                assert dlg.folder == mat2
                assert any('MAT001' in s and '失败' in s for s in dlg.material_summaries)
                assert '已跳过（依赖角色未勾选）' in dlg.progress.text()
                dlg.stop()
            finally:
                dlg.close()
        finally:
            w.close()


def test_dense_wli_zlow_bbox_precrop_automation_skip_draw_and_role_recipe_dirty(qapp):
    from surface_analyzer.vig_automation import DEFAULT_DISABLED_ROLES, changed_stages
    from surface_analyzer.vig_automation_dialog import VigAutomationDialog

    engine = _load_vig_engine()
    x, y = _grid_xy()
    two_rec = {'x': x, 'y': y, 'z': (440.0 + 0.2 * x) * 1e-3, 'name': 'two.csv'}
    three_rec = {'x': x, 'y': y, 'z': (740.0 + 0.3 * x) * 1e-3, 'name': 'three.csv'}

    # Dense WLI / Fizeau cloud: 12,100 points covering a much larger area [-12, 12] x [-10, 10]
    wx_g, wy_g = np.meshgrid(np.linspace(-12.0, 12.0, 110), np.linspace(-10.0, 10.0, 110))
    wx, wy = wx_g.ravel(), wy_g.ravel()
    # Include exact assembly xy points inside the dense cloud so distance == 0
    wx = np.concatenate([wx, x])
    wy = np.concatenate([wy, y])
    wz_um = 50.0 + 5.0 * wx - 3.0 * wy + 0.4 * (wx ** 2) - 0.25 * (wy ** 2)
    dense_zlow = {'x': wx, 'y': wy, 'z': wz_um * 1e-3, 'name': 'wli_zlow.xyz'}

    res = engine.compute_vig_image(
        two_rec, three_rec, {'up': 150.0, 'mid': 150.0, 'low': 150.0},
        tolerance_mm=0.01, z_low=dense_zlow,
    )
    assert res['n_points'] == len(x)
    assert res['z_low_source'] == 'slot'
    z_step = next(s for s in res['matching_diagnostic']['steps'] if s['role'] == 'z_low')
    assert z_step['mode'] == 'dense_bbox_nearest'
    assert z_step['cropped_points'] < len(wx)

    # Verify _automation_mode skips draw_plots while keeping full numerical metrics
    with tempfile.TemporaryDirectory() as tmp:
        settings = QSettings(str(Path(tmp) / 'ui.ini'), QSettings.Format.IniFormat)
        w = SurfaceAnalyzerPro(settings=settings)
        try:
            w._automation_mode = True
            w.load_memory_result(x, y, (300.0 + 0.5 * x) * 1e-3, name='auto_fast.csv')
            assert w.last_metrics is not None
            rec = w._current_gap_record()
            assert rec['n'] == len(x)

            # Verify dialog defaults z_low roles to unchecked and exposes registration_mode
            dlg = VigAutomationDialog(w)
            try:
                for z_role in DEFAULT_DISABLED_ROLES:
                    assert dlg.enabled_roles[z_role] is False
                assert dlg.enabled_roles['two'] is True
                assert dlg.registration_mode.currentData() == 'none'
            finally:
                dlg.close()
        finally:
            w.close()

    # Verify changed_stages tracks role_recipes, registration_mode, and z_low_active_roles
    state = {
        'sources': {},
        'done': {
            'gap2': {
                'dependencies': ['two', 'mid', 'low'],
                'zero_xy': False,
                'role_recipes': {},
                'registration_mode': 'none',
            },
            'vig': {
                'dependencies': ['three', 'two', 'up'],
                'vig_config': {'tol': 0.01},
                'vig_engine_version': 2,
                'z_low_role_used': False,
            },
        },
        'plans': {},
        'gap_tolerances_mm': {'gap2': 0.0004},
    }
    assert not changed_stages(
        state, set(), {}, 0.0004, {'tol': 0.01}, False, {},
        role_recipes={}, registration_mode='none', z_low_active_roles=set(),
    )
    dirty_reg = changed_stages(
        state, set(), {}, 0.0004, {'tol': 0.01}, False, {},
        role_recipes={}, registration_mode='auto', z_low_active_roles=set(),
    )
    assert 'gap2' in dirty_reg
    dirty_zlow = changed_stages(
        state, set(), {}, 0.0004, {'tol': 0.01}, False, {},
        role_recipes={}, registration_mode='none', z_low_active_roles={'z_low'},
    )
    assert 'vig' in dirty_zlow
