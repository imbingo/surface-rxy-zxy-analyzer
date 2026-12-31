import numpy as np
import pytest

from surface_analyzer.module_extensions import ModuleHost


@pytest.mark.parametrize('order', [1, 2, 3])
def test_physical_terms(order):
    host = ModuleHost(None, 'test-sdk')
    assert 'polynomial_fit_v1' in host.capabilities
    x, y = np.mgrid[198:203:11j, -105:-95:13j].reshape(2, -1)
    expected = {(0, 0): .01, (1, 0): .002, (0, 1): -.003}
    if order >= 2:
        expected.update({(2, 0): .0001, (1, 1): -.0003, (0, 2): .0002})
    if order == 3:
        expected[2, 1] = 1e-7
    z = sum(v*x**i*y**j for (i, j), v in expected.items())
    model = host.fit_polynomial(x, y, z, order)
    for key, value in model['physical_coefficients'].items():
        assert value == pytest.approx(expected.get(key, 0), abs=1e-7)
    dx, dy = x-model['x_center'], y-model['y_center']
    centered = sum(v*dx**i*dy**j for (i, j), v in model['centered_coefficients'].items())
    np.testing.assert_allclose(centered, z, rtol=0, atol=1e-11)
    np.testing.assert_allclose(host.evaluate_polynomial(model, x, y), z, rtol=0, atol=1e-11)


def test_degenerate():
    with pytest.raises(ValueError):
        ModuleHost.fit_polynomial(*([np.arange(12.)]*3), 2)
