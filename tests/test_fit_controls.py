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
    args = x[valid]*.25,y[valid]*.25,z[valid]/1000
    design = np.c_[x[valid],y[valid],np.ones(valid.sum())]
    coef = np.linalg.lstsq(design,z[valid],rcond=None)[0]
    residual = (z[valid]-design@coef)/np.sqrt(1+np.sum((coef[:2]/250)**2))
    expected = np.ptp(np.percentile(residual,[1.5,98.5]))/2
    assert out['p97_half'] == pytest.approx(expected)
    raw = display_metrics(*args)
    assert raw['p97_half'] == pytest.approx(expected)
    assert display_metrics(*args,'residual_1')['p97_half'] > expected
    limit = {'p97_half':expected/2}
    assert judge_single(raw,{'limits':limit})['verdict']=='pending'
    assert judge_single(raw,{'limits':limit,'p97_half_basis':'plane_normal_residual'})['verdict']=='fail'
    assert judge_single({'mean_z':-5},{'limits':{'mean_z':.05},'mean_z_rule':'absolute'})['verdict']=='fail'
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


def test_confirm_checked_and_ignore_stale_range(workspace,monkeypatch):
    from PyQt6.QtWidgets import QMessageBox
    app,window,m = workspace
    m.check_range(0,4,True)
    for i,name in enumerate(('Low','Upper')):
        m.add_coordinate_point(name,[0.,0.,float(i)])
    m.check_range(-1,0,True)
    m.check_range(0,2,True)
    assert m.selected()==['Upper']
    m.table.show_detail('Low')
    calls=[]
    def cancel(box):
        calls.append(box.text())
        assert box.defaultButton()==box.button(QMessageBox.StandardButton.Cancel)
        return QMessageBox.StandardButton.Cancel
    monkeypatch.setattr(QMessageBox,'exec',cancel)
    m.delete_key.activated.emit()
    assert 'Upper' in calls[-1] and 'Low' not in calls[-1]
    assert len(m.records)==2
    m.table.selectAll()
    m.delete_key.activated.emit()
    assert all(n in calls[-1] for n in m.records)
    monkeypatch.setattr(QMessageBox,'exec',lambda box: QMessageBox.StandardButton.Yes)
    m.delete_key.activated.emit()
    assert not m.records


def test_recipe_frame_is_temporary(workspace):
    from copy import deepcopy
    from surface_analyzer.generic_fit.module import GenericPlaneFitModule
    app,window,m = workspace
    m.apply.click()
    frame = deepcopy(m.frame)
    frame['origin'] = np.array([1.,2.,3.])
    m.apply_workflow_result(dict(frame=frame, records={}, converted={}))
    assert '流程临时' in m.frame['name']
    m.save_frames()
    stored = GenericPlaneFitModule(m.host).frames
    assert list(stored)==[frame['name']]
    np.testing.assert_array_equal(stored[frame['name']]['origin'],np.zeros(3))


@pytest.mark.parametrize('slope', [0.002, np.tan(np.deg2rad(10)), np.tan(np.deg2rad(30))])
def test_offset_normal_projection(slope):
    y,x = np.indices((21,31))*.25
    noise = np.zeros_like(x) if slope==.002 else np.cos(y)*.25
    z = slope*x*1000 + noise
    plane = NativeMatrixSource(z,.25,.25,origin=(10000.,0.))
    native = plane.measure([],None,lambda *_:None,p97=True)
    raw = display_metrics(x.ravel()+10000,y.ravel(),z.ravel()/1000)
    assert abs(native['p97_half']-raw['p97_half']) < 1e-9
    if slope==.002:
        assert raw['p97_half'] < 1e-9


def test_zoom_without_reset(workspace,tmp_path):
    from PyQt6.QtTest import QTest
    app,w,_=workspace
    y,x=np.indices((20,20))
    path=tmp_path/'plate.csv'
    np.savetxt(path,np.c_[x.ravel(),y.ravel(),np.sin(x.ravel())*.001],delimiter=',',header='X,Y,Z',comments='')
    w.resize(1600,900)
    assert w.load_path(path)
    from test_generic_feature_workspace import wait
    wait(app,w)
    QTest.qWait(800)
    base=w._last_3d_fitted_zoom
    for reset in [False,True]:
        w.resize(1366,768)
        QTest.qWait(200)
        w.canvas.set_focused_view('3D')
        QTest.qWait(80)
        w.resize(1600,900)
        QTest.qWait(100)
        w.canvas.set_focused_view(None)
        if reset:
            w.canvas.reset_layout()
        QTest.qWait(200)
        sizes=[(d.width(),d.height()) for d in w.canvas._docks.values()]
        print(reset,sizes,base,w._last_3d_fitted_zoom)
        assert np.ptp(sizes,axis=0).max()<15
        assert abs(w._last_3d_fitted_zoom/base-1)<=.10


def test_review_help_and_metadata():
    from surface_analyzer.display_metrics import metric_help,metric_metadata
    config={'limits':{'p97_half':2,'mean_z':.05}}
    meta=metric_metadata(config,'raw')
    assert meta=={'mean_z_rule':'review','p97_half_basis':'review'}
    assert '待复核' in metric_help('p97_half','raw','review',meta['p97_half_basis'])
    assert metric_metadata({},'residual_2')['p97_half_basis']=='vertical_residual_2'
