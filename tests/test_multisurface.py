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


def test_projection_z_and_residual_bounds():
    from surface_analyzer.generic_fit.multisurface import projection_height
    x, y = np.meshgrid(np.arange(420.), np.arange(330.))
    pts = np.c_[x.ravel(), y.ravel(), (.01*x-.001*y).ravel()]
    pts[70013, 2] = 14.
    pts[132312, 2] = -8.
    layer = prepare(pts)
    assert len(layer['preview']) <= 44096
    z = projection_height(layer, .5, 0, 100, 2.)
    assert (min(z), max(z)) == (-7.5, 14.5)
    r = projection_height(layer, .5, 1, 100, 2.)
    np.testing.assert_allclose([r.min(), r.max()], np.array(layer['limits'])*1000)
    np.testing.assert_allclose(projection_height(layer, .5, 2, 100, 2.), z+99*r/1000-2.)


def test_container_sources_are_never_replayed_as_text():
    from surface_analyzer.generic_fit.module import replayable
    for source in ('sensofar_plux', 'fizeau_asc', 'fizeau_datx'):
        assert not replayable(dict(import_info=dict(sampled=True, height_matrix=True,
                                                     builtin_instrument=source)))
