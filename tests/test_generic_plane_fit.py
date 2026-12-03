"""Orthogonal fitting and the real main-window point selection workflow."""

import importlib
import json
import os
from pathlib import Path
import shutil
import time
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from matplotlib.backend_bases import MouseEvent
import numpy as np
import pytest
from PyQt6.QtCore import QSettings
from PyQt6.QtWidgets import QApplication, QPushButton

from surface_analyzer.app import SurfaceAnalyzerPro
from surface_analyzer.mixins.analysis import AnalysisMixin
from surface_analyzer.module_extensions import ModuleExtensionRegistry


EXTENSION = Path(__file__).parents[1] / 'extensions' / 'generic-plane-fit'
fit_plane = importlib.import_module('extensions.generic-plane-fit.engine').fit_plane
angle_difference = importlib.import_module('extensions.generic-plane-fit.engine').angle_difference


def _grid(a, b):
    return np.array(np.meshgrid(a, b)).reshape(2, -1)


def _planes():
    y, z = _grid(np.linspace(-3, 3, 13), np.linspace(-5, -2, 9))
    near = np.column_stack([0.012 * (z + 3.5) + 0.15 * y, y, z])
    y, z = _grid(np.linspace(-3, 3, 11), np.linspace(1, 5, 12))
    vertical = np.column_stack([np.zeros(len(y)), y, z])
    return near, vertical


def _load_points(path, xyz):
    # Mixed physical units exercise the real column mapping.
    np.savetxt(path, xyz * [1, 1, 1000], fmt='%.12g', delimiter=',',
               header='X (mm),Y (mm),Z (um)', comments='')


def _wait_for_work(qt, window):
    deadline = time.monotonic() + 12
    while window._task_thread is not None and time.monotonic() < deadline:
        qt.processEvents()
        time.sleep(.01)
    assert window._task_thread is None, window.statusBar().currentMessage()
    qt.processEvents()


def _select(window, view, start, end):
    window.clear_rois()
    window.cb_roi_shape.setCurrentIndex(0)
    window.btn_roi_mouse.click()
    window.on_select(SimpleNamespace(xdata=start[0], ydata=start[1]),
                     SimpleNamespace(xdata=end[0], ydata=end[1]), view)


def _write(window, slot):
    button = next(item for item in window.tabs.currentWidget().findChildren(QPushButton)
                  if item.text() == '写入当前数据'
                  and item.parentWidget().title() == ('基准面 A', '测量面 B')[slot])
    button.click()


def test_horizontal_and_sloped_angles_match_legacy_sign():
    x, y = _grid(np.linspace(-2, 2, 9), np.linspace(-3, 3, 13))
    for a, b in ((0, 0), (.24, -.4), (-1.2, .2)):
        z = a * x + b * y + 7
        points = np.column_stack([x, y, z])
        fit = fit_plane(points)
        normal = np.array([-a, -b, 1.])
        np.testing.assert_allclose(abs(np.dot(fit.normal, normal) / np.linalg.norm(normal)), 1)
        legacy = AnalysisMixin.compute_plane_metrics(x, y, z)
        assert fit.rx_deg == pytest.approx(np.degrees(legacy['rx'] / 1e6))
        assert fit.ry_deg == pytest.approx(np.degrees(legacy['ry'] / 1e6))
        np.testing.assert_allclose(points @ fit.normal + fit.offset_mm, 0, atol=1e-12)


def test_steep_and_vertical_sign_projection_and_delta():
    near, vertical = _planes()
    a, b = map(fit_plane, (near, vertical))
    assert a.ry_deg < -89 and a.rx_deg < -80
    np.testing.assert_array_equal(b.normal, [1, 0, 0])
    assert b.rx_deg is None
    assert b.ry_deg == -90
    assert angle_difference(b.rx_deg, a.rx_deg) is None
    assert angle_difference(b.ry_deg, a.ry_deg) == pytest.approx(-.687516, abs=1e-6)
    assert angle_difference(a.ry_deg, b.ry_deg) == pytest.approx(.687516, abs=1e-6)
    assert angle_difference(-89, 89) == 2
    assert angle_difference(89, -89) == -2
    assert angle_difference(-90, 0) == -90
    assert angle_difference(np.nextafter(-90., -np.inf), 0) == -90
    assert 'Rx 不可定义' in b.warnings[0]
    other_vertical = fit_plane(vertical[:, [1, 0, 2]])
    assert other_vertical.rx_deg == -90
    assert other_vertical.ry_deg is None
    nearly_singular = vertical.copy()
    nearly_singular[:, 0] = 1e-5 * vertical[:, 2]
    fit = fit_plane(nearly_singular)
    assert fit.rx_deg is not None
    assert any('对测点噪声敏感' in warning for warning in fit.warnings)
    for scale in (-1e-9, 0, 1e-9):
        points = vertical.copy()
        points[:, 0] = scale * points[:, 2]
        assert fit_plane(points).normal[0] > .999999


def test_base_frame_projection_and_degenerate_reference():
    compare = importlib.import_module('extensions.generic-plane-fit.engine').compare_in_base_frame
    base = fit_plane([[5, 0, 0], [5, 2, 0], [5, 0, 3]])
    measure = fit_plane([[5, 0, 0], [4, 2, 0], [4, 0, 3]])
    local = compare(base, measure, None)
    assert local['resolved_reference_axis'] == 'Y'
    basis = local['basis_rows_in_source']
    np.testing.assert_allclose(basis @ basis.T, np.eye(3))
    assert np.linalg.det(basis) == pytest.approx(1)
    assert local['base_rx_ry_deg'] == (0, 0)
    assert local['delta_rx_ry_deg'] == pytest.approx((-np.degrees(np.arctan(1/3)),
                                                     np.degrees(np.arctan(1/2))))
    with pytest.raises(ValueError, match='投影过短'):
        compare(base, measure, 0)
    perpendicular = fit_plane([[0, 0, 0], [2, 0, 0], [0, 0, 3]])
    assert compare(base, perpendicular, None)['delta_rx_ry_deg'] == (None, -90)


def test_noise_repeated_measurements_and_order_invariance():
    a, _ = _planes()
    rng = np.random.default_rng(142)
    a += rng.normal(0, .015, a.shape)
    a += [3e5, 5e5, -4e5]
    points = np.vstack([a, a[:7]])
    order = rng.permutation(len(points))
    fit = fit_plane(points)
    shuffled = fit_plane(points[order])
    np.testing.assert_array_equal(fit.normal, shuffled.normal)
    np.testing.assert_array_equal(fit.signed_distances_mm[order], shuffled.signed_distances_mm)
    reference = np.linalg.svd(points - points.mean(axis=0), full_matrices=False)
    assert fit.rms_mm == pytest.approx(reference.S[-1] / np.sqrt(len(points)))
    assert fit.max_abs_mm == np.max(np.abs(fit.signed_distances_mm))
    assert fit.unique_points == len(a)
    assert '完全重复' in fit.warnings[0]


@pytest.mark.parametrize(('points', 'message'), [
    ([[0, 0, 0], [1, 0, 0]], '至少 3'),
    ([[0, 0, 0], [1, 0, 0], [0, 1, np.nan]], '非有限'),
    ([[0, 0, 0], [1, 0, 0], [0, 1, np.inf]], '非有限'),
    ([[0, 0, 0], [1, 0, 0], [0, 0, 0]], '不同的点'),
    ([[0, 0, 0], [1, 1, 1], [2, 2, 2]], '近共线'),
    ([[0, 0, 0], [1, 1, 1], [2, 2, 2.00000001]], '近共线'),
    (np.vstack([np.eye(3), -np.eye(3)]), '奇异值'),
])
def test_bad_clouds_fail_explainably(points, message):
    with pytest.raises(ValueError, match=message):
        fit_plane(points)


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    qt = QApplication.instance() or QApplication([])
    local = tmp_path / 'local'
    root = local / 'SurfaceRxyZxyAnalyzer' / 'module_extensions'
    root.mkdir(parents=True)
    shutil.copytree(EXTENSION, root / EXTENSION.name)
    monkeypatch.setenv('LOCALAPPDATA', str(local))
    window = SurfaceAnalyzerPro(settings=QSettings(str(tmp_path / 'settings.ini'),
                                                   QSettings.Format.IniFormat))
    notices = []
    window._workflow_notice = lambda *args: notices.append(args)
    yield qt, window, window._extension_modules[0], notices
    _wait_for_work(qt, window)
    window.set_theme_preference('light', persist=False)
    window.close()
    window.deleteLater()
    qt.processEvents()






def test_published_host_fails_with_explicit_capability_reason():
    registry = ModuleExtensionRegistry(EXTENSION.parent)
    entry = next(item for item in registry.entries() if item['id'] == EXTENSION.name)
    assert entry['status'] == 'ready'
    legacy_host = SimpleNamespace(api_version=1, app_version='V5.0.8')
    assert registry.load(entry, legacy_host) is None
    assert 'xyz_selection_v1' in entry['status']
    with patch('surface_analyzer.module_extensions.CAPABILITIES', frozenset()):
        entry = next(item for item in registry.refresh() if item['id'] == EXTENSION.name)
        assert 'xyz_selection_v1' in entry['status']






def test_two_plane_and_ordered_three_point_geometry():
    from scipy.spatial.transform import Rotation

    engine = importlib.import_module('extensions.generic-plane-fit.engine')
    rotation = Rotation.from_euler('xyz', [9, -17, 25], degrees=True).as_matrix()
    origin = np.array([8, -3, 4])
    for offset in (0, .23):
        xyz = np.array([[-2, 0, 0], [2, 0, 0], [offset, 3, 0]]) @ rotation.T + origin
        actual = engine.three_point_frame(xyz)
        np.testing.assert_allclose(actual['basis_rows_in_source'], rotation.T, atol=1e-12)
        np.testing.assert_allclose(actual['origin_mm_in_source'], origin)
        reverse = engine.three_point_frame(xyz[[1, 0, 2]])
        np.testing.assert_allclose(reverse['basis_rows_in_source'],
                                   np.diag([-1, 1, -1]) @ rotation.T)
        matrix, angle = engine.frame_rotation(np.eye(3), actual['basis_rows_in_source'])
        np.testing.assert_allclose(matrix, rotation, atol=1e-12)
        assert angle == pytest.approx(np.degrees(Rotation.from_matrix(rotation).magnitude()))
    with pytest.raises(ValueError, match='共线'):
        engine.three_point_frame([[0, 0, 0], [1, 0, 0], [3, 0, 0]])
    with pytest.raises(ValueError, match='重复'):
        engine.three_point_frame([[0, 0, 0], [0, 0, 0], [3, 0, 0]])
    first = np.array([1., 0, 0])
    second = np.array([np.sin(np.deg2rad(.2)), np.cos(np.deg2rad(.2)), 0.])
    with pytest.raises(ValueError, match='平行'):
        engine.two_plane_frame(first, first, 'equal')
    for policy, x_angle in (('equal', -.1), ('x', 0), ('y', -.2)):
        result = engine.two_plane_frame(first, second, policy)
        basis = result['basis_rows_in_source']
        np.testing.assert_allclose(basis @ basis.T, np.eye(3), atol=1e-12)
        assert np.linalg.det(basis) == pytest.approx(1)
        assert np.degrees(np.arctan2(basis[0, 1], basis[0, 0])) == pytest.approx(x_angle)
        assert result['perpendicularity_error_deg'] == pytest.approx(.2)
        np.testing.assert_allclose(basis[2], [0, 0, 1])




def test_outlier_rejection_is_orthogonal_and_skips_three_points():
    engine = importlib.import_module('extensions.generic-plane-fit.engine')
    x, y = _grid(np.linspace(-3, 3, 12), np.linspace(-2, 2, 10))
    z = .001 * np.sin(np.arange(len(x)))
    z[[2, 16, 73]] += [.18, -.2, .25]
    xyz = np.column_stack((x, y, z))
    for points in (xyz, xyz[:, [2, 0, 1]]):
        fit, trace = engine.fit_plane_with_outlier_rejection(points)
        np.testing.assert_array_equal(trace['rejected_positions'], [2, 16, 73])
        assert fit.rms_mm < .001
        assert trace['original_rms_mm'] > .02
    points = [[0, 0, 0], [3, 0, 0], [1, 2, 0]]
    fit, trace = engine.fit_plane_with_outlier_rejection(points)
    assert len(fit.signed_distances_mm) == 3
    assert len(trace['rejected_positions']) == 0
    assert '跳过' in trace['note']
    crowded = np.column_stack((x, y, np.where(np.arange(len(x)) % 4 == 0, .3, 0)))
    fit, trace = engine.fit_plane_with_outlier_rejection(crowded)
    assert '候选剔除过多' in trace['note']
    assert len(fit.signed_distances_mm) == len(crowded)




def test_two_plane_normal_flips_and_non_orthogonal_warning():
    engine = importlib.import_module('extensions.generic-plane-fit.engine')
    first = np.array([1.0, 0.0, 0.0])
    second = np.array([0.0, 1.0, 0.0])

    base = engine.two_plane_frame(first, second, 'equal')
    assert base['warnings'] == []
    assert base['flip_first'] is False and base['flip_second'] is False
    np.testing.assert_allclose(base['basis_rows_in_source'], np.eye(3), atol=1e-12)

    flipped_a = engine.two_plane_frame(first, second, 'equal', flip_first=True)
    assert flipped_a['flip_first'] is True
    basis_a = flipped_a['basis_rows_in_source']
    np.testing.assert_allclose(basis_a @ basis_a.T, np.eye(3), atol=1e-12)
    assert np.linalg.det(basis_a) == pytest.approx(1.0)
    np.testing.assert_allclose(basis_a[0], [-1.0, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(basis_a[2], [0.0, 0.0, -1.0], atol=1e-12)

    flipped_both = engine.two_plane_frame(first, second, 'x', flip_first=True, flip_second=True)
    basis_both = flipped_both['basis_rows_in_source']
    np.testing.assert_allclose(basis_both[2], [0.0, 0.0, 1.0], atol=1e-12)
    np.testing.assert_allclose(basis_both[0], [-1.0, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(basis_both[1], [0.0, -1.0, 0.0], atol=1e-12)

    oblique = np.array([np.cos(np.deg2rad(60.0)), np.sin(np.deg2rad(60.0)), 0.0])
    warned = engine.two_plane_frame(first, oblique, 'equal')
    assert warned['perpendicularity_error_deg'] == pytest.approx(30.0)
    assert any('偏离直角' in text for text in warned['warnings'])



def test_feature_centers_reject_radial_outliers_and_unreliable_geometry():
    engine = importlib.import_module('extensions.generic-plane-fit.engine')
    rng = np.random.default_rng(32)
    directions = rng.normal(size=(120, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    center = np.array([230., -212., 11.])
    radii = np.full(len(directions), 2.5)
    radii[37] += .4
    fitted = engine.fit_center(center + radii[:, None] * directions, 'sphere', 3)
    np.testing.assert_allclose(fitted['center_mm'], center, atol=1e-9)
    assert fitted['radius_mm'] == pytest.approx(2.5)
    assert fitted['rejected_positions'].tolist() == [37]
    assert fitted['center_shift_mm'] > 0

    theta = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    circle = center + np.column_stack([np.cos(theta), np.zeros(len(theta)), np.sin(theta)])
    result = engine.fit_center(circle, 'circle')
    np.testing.assert_allclose(result['center_mm'], center, atol=1e-9)
    assert result['diameter_mm'] == pytest.approx(2)
    noisy_circle = circle.copy()
    noisy_circle[7] += .2 * (circle[7] - center)
    result = engine.fit_center(noisy_circle, 'circle', 3)
    assert result['rejected_positions'].tolist() == [7]
    np.testing.assert_allclose(result['center_mm'], center, atol=1e-9)
    polar = np.linspace(.005, .03, len(theta))
    cap = np.column_stack((np.sin(polar) * np.cos(theta),
                           np.sin(polar) * np.sin(theta), np.cos(polar)))
    with pytest.raises(ValueError, match='覆盖'):
        engine.fit_center(center + cap, 'sphere')
    with pytest.raises(ValueError, match='跨度'):
        engine.fit_center(
            center + np.column_stack([np.cos(theta / 100), np.zeros(len(theta)), np.sin(theta / 100)]),
            'circle')
    with pytest.raises(ValueError, match='同一截面'):
        engine.fit_center(np.vstack((circle, circle + [0, .5, 0])), 'circle')






def test_matrix_leveling_runs_as_extension_and_exports_complete_xyz(tmp_path):
    from threading import Event

    run_leveling = importlib.import_module('extensions.generic-plane-fit.matrix_leveling').run_leveling
    matrix = np.arange(300, dtype=float).reshape(12, 25) * 0.01
    path = tmp_path / 'heights.csv'
    np.savetxt(path, matrix, delimiter=',')
    out = tmp_path / 'result'
    out.mkdir()
    spec = dict(path=str(path), rows=12, cols=25, start_row=1, pitch_um=[20., 30.],
                z_unit='mm', origin_mm=[0., .33, 0.], roi_mm=None, y_sign=-1)
    job = dict(coordinate_mode='alignment', axis=0, basis=np.eye(3).tolist(),
               origin_point=[0., 0., 0.], B=spec)
    result = run_leveling(job, out, lambda *_: None, Event())
    csv = np.loadtxt(out / '转换测点.csv', delimiter=',', skiprows=1, encoding='utf-8-sig')
    assert csv.shape == (matrix.size, 5)
    np.testing.assert_allclose(csv[:, 2], matrix.ravel())
    assert result['maximum']['xyz_mm'][2] == pytest.approx(matrix.max())
    assert result['minimum']['xyz_mm'][2] == pytest.approx(matrix.min())

