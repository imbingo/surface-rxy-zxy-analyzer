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
