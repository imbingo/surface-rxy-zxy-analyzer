import numpy as np
import pytest
from surface_analyzer.native_plane import NativeMatrixSource
from surface_analyzer.display_metrics import display_metrics, judge_single
from surface_analyzer.judgment_core import judge_measurements
from test_generic_feature_workspace import workspace


def test_p97_modes():
    y,x = np.indices((21,31))
    z = np.random.default_rng(5).normal(size=x.shape) + x
    z[1,2] = np.nan
    plane = NativeMatrixSource(z,.25,.25)
    plane.batch = 4
    out = plane.measure([],None,lambda *_:None,p97=True)
    valid = np.isfinite(z)
    args = x[valid],y[valid],z[valid]/1000
    expected = np.ptp(np.nanpercentile(z,[1.5,98.5]))/2
    assert out['p97_half'] == pytest.approx(expected)
    raw = display_metrics(*args)
    assert raw['p97_half'] == pytest.approx(expected)
    assert display_metrics(*args,'residual_1')['p97_half'] < expected
    limit = {'p97_half':expected/2}
    assert judge_single(raw,{'limits':limit})['verdict']=='fail'
    assert judge_measurements(raw,limit,'surface')['verdict']=='unset'
    assert judge_measurements(raw,limit,'surface',keys=['p97_half'])['verdict']=='fail'


def test_fit_settings(workspace):
    from surface_analyzer.generic_fit.module import GenericPlaneFitModule
    app,window,module = workspace
    assert not window.all_modules.icon().isNull()
    window.spin_cutoff.setValue(.25)
    assert window._current_recipe_dict()['filter']['gaussian_sigma_mm']==.046848
    window.spin_gaussian_sigma.setValue(.05)
    assert window.spin_cutoff.value()==pytest.approx(.26682,abs=.00001)
    module.frame_name.setText('对准')
    module.apply.click()
    restored = GenericPlaneFitModule(module.host)
    assert restored.frame is None
    np.testing.assert_allclose(restored.frames['对准']['basis'],np.eye(3))
    module.delete_frame()
    assert not GenericPlaneFitModule(module.host).frames
