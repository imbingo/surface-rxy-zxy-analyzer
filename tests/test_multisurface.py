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


def test_shared_and_independent_scales():
    from surface_analyzer.generic_fit.multisurface import scale_limits
    x, y = np.meshgrid(np.arange(8.), np.arange(8.))
    a = prepare(np.c_[x.ravel(), y.ravel(), (x*y*.001).ravel()])
    b = prepare(np.c_[x.ravel(), y.ravel(), (x*y*.002).ravel()])
    layers = [('A', a, .5), ('B', b, 1.)]
    for group, span in [(layers, 24.5), (layers[:1], 12.25)]:
        _, norm = scale_limits(group, 0, dict(mode='auto'))
        np.testing.assert_allclose([norm.vmin, norm.vmax], [-span, span])
    _, norm = scale_limits(layers, 2, dict(mode='auto'))
    np.testing.assert_allclose([norm.vmin, norm.vmax], [.5, 1.098])
    _, norm = scale_limits(layers, 0, dict(mode='custom', min=-1., max=2.))
    assert (norm.vmin, norm.vmax) == (-1., 2.)
