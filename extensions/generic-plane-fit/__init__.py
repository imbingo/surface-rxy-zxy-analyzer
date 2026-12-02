"""Optional orthogonal XYZ plane analysis."""

import numpy as np

from .engine import fit_center, fit_plane


def create_module(host):
    # Published V5.0.8 ignores unfamiliar manifest fields.
    if 'xyz_selection_v1' not in getattr(host, 'capabilities', ()):
        raise ValueError('主程序缺少 XYZ 点集快照接口，请使用支持 xyz_selection_v1 的版本。')
    from .module import GenericPlaneFitModule

    return GenericPlaneFitModule(host)


def self_check():
    fit = fit_plane([[2, 0, 0], [2, 3, 0], [2, 0, 4]])
    offsets = np.vstack((np.eye(3), -np.eye(3)))
    center = np.array([3., -2., 5.])
    sphere = fit_center(center + offsets, 'sphere')
    circle = fit_center(center + offsets[[0, 1, 3, 4]], 'circle')
    sphere_ok = bool(np.allclose(sphere['center_mm'], center) and np.isclose(sphere['radius_mm'], 1))
    circle_ok = bool(np.allclose(circle['center_mm'], center) and np.isclose(circle['radius_mm'], 1))
    return {'ok': fit.rx_deg is None and fit.ry_deg == -90.0 and sphere_ok and circle_ok,
            'normal': fit.normal.tolist(), 'sphere_center_ok': sphere_ok, 'circle_center_ok': circle_ok}
