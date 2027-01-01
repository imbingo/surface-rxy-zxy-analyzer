import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from surface_analyzer.generic_fit.engine import ANGLE_MODES, fit_plane, ordered_angles


@pytest.mark.parametrize('order,mode', list(zip(('xy', 'yx'), ANGLE_MODES[1:])))
@pytest.mark.parametrize('angles', [(0.01,0.01), (10,20), (30,30), (45,-45), (60,30), (89.99,10), (-5,-89.99)])
def test_known_fixed_axes_in_tilted_frame(order, mode, angles):
    frame = Rotation.from_euler('xyz', [40, -23, 63], degrees=True).as_matrix()
    rotation = Rotation.from_euler(order, angles if order == 'xy' else angles[::-1], degrees=True)
    local = rotation.apply([[0,0,0],[1,0,0],[0,2,0],[1,2,0]])
    normal = fit_plane(local @ frame + [1,2,3]).normal
    for sign in (1,-1):
        np.testing.assert_allclose(ordered_angles(frame @ (sign * normal), mode), angles, atol=1e-8, rtol=0)


@pytest.mark.parametrize('mode', ANGLE_MODES[1:])
def test_vertical_is_ambiguous(mode):
    for n in ([0,1,0],[1,0,0]):
        assert ordered_angles(n, mode) == (None,None)


@pytest.mark.parametrize('mode', ANGLE_MODES[1:])
def test_boundary_warning(mode):
    from surface_analyzer.generic_fit.module import GenericPlaneFitModule
    def solve(x, y, z):
        return ordered_angles([x,y,z] if mode == ANGLE_MODES[1] else [-y,-x,z], mode)
    assert solve(1e-11, -1, 2e-12) == (None, None)
    for angles in (solve(.5,-.866024,.0009), solve(.01,-.999949,.001)):
        assert GenericPlaneFitModule.rotation_warning(angles, mode)
