import numpy as np
from surface_analyzer.generic_fit.multisurface import prepare, offset


def test_layer_coordinates_and_pv():
    x, y = np.meshgrid(np.arange(51.), np.arange(51.))
    pts = np.c_[x.ravel(), y.ravel(), (3+x*.01+y*.02+(x-25)*(y-25)*1e-5).ravel()]
    before = pts.copy()
    layer = prepare(pts)
    np.testing.assert_allclose(layer['limits'], [-.00625, .00625])
    assert offset(layer, 0, 7) == 0
    assert offset(layer, 1, -1) == -1
    assert offset(layer, 2, -.5) + layer['mean'] == -.5
    np.testing.assert_array_equal(pts, before)


def test_degenerate_and_empty_cells():
    assert prepare(np.ones((10, 3))) is None
    assert prepare(np.arange(30.).reshape(10, 3)) is None
    data = np.random.default_rng(3).random((100000, 3))
    layer = prepare(data[abs(data[:, 0]-.5) > .1])
    assert np.isnan(layer['grid'][23:27]).all()
    assert layer['grid'].shape == (50, 50, 4)
