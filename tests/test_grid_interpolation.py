import numpy as np
import pytest
from surface_analyzer.generic_fit.grid import interpolate, layout
from test_generic_feature_workspace import workspace, add_points, wait


def test_linear():
    a = np.array([[0.,0.,1.],[.3,0.,1.3],[0.,.6,2.2]])
    xyz,z,state,bounds = interpolate(a,(.1,.2))
    assert bounds == (0,0,3,3)
    assert np.isnan(z[-1,-1]) and state[-1,-1]==0
    assert (state==1).sum()==3
    np.testing.assert_allclose(xyz[:,2],1+xyz[:,0]+2*xyz[:,1])
    with pytest.raises(ValueError,match='无有效'):
        interpolate(a,(.1,.2),boxes=[(.01,.01,.02,.02)])
    with pytest.raises(ValueError,match='重复'):
        interpolate(np.vstack((a,[0,0,3])),(.1,.2))
    with pytest.raises(ValueError,match='共线'):
        interpolate(np.arange(9.).reshape(3,3),(1,1))
    with pytest.raises(ValueError,match='上限'):
        layout(a[:,:2],(.00001,.00001))


def test_grid_dialog(workspace,tmp_path,monkeypatch):
    from PyQt6.QtWidgets import QDialog
    app, window, module = workspace
    add_points(app,window,module,tmp_path,'plane',np.array([[0,0,0],[2,0,.1],[0,2,.2],[2,2,.3]]))
    module.change_step(2)
    monkeypatch.setattr(QDialog,'exec',lambda self: 1)
    module.grid_button.click()
    wait(app,window)
    assert len(module.records)==2, module.note.text()
    record = module.records[module.selected()[0]]
    meta,z,state = record['grid']
    assert z.shape==(3,3) and state[1,1]==2
    path=tmp_path/'output.csv'
    monkeypatch.setattr(type(module.host),'save_path',lambda *args:str(path))
    module.export_grid()
    wait(app,window)
    np.testing.assert_allclose(np.loadtxt(path,delimiter=','),z)
    assert path.with_suffix('.grid.json').exists()
    module.preview_current()
    wait(app,window)
    assert len(window.df_raw)==9


def test_template_clip_and_cancel():
    p = np.array([[-1.,-1.,1.],[1.,-1.,2.],[0.,1.,3.]])
    xyz,z,status,bounds = interpolate(p,(.5,1.),(-3,-2,3,2))
    assert z.shape==(5,7)
    assert not status[0].any() and not status[-1].any()
    assert not status[:,0].any() and not status[:,-1].any()
    assert len(xyz) == np.count_nonzero(status)
    def stop():
        raise InterruptedError()
    with pytest.raises(InterruptedError):
        interpolate(p,(.5,1.),check=stop)

def test_rotated_large_origin_bounds():
    angle = np.deg2rad(30)
    basis = np.array([[np.cos(angle), np.sin(angle),0],
                      [-np.sin(angle), np.cos(angle),0],[0,0,1]])
    origin = np.array([123.456,-789.012,5.])
    points = np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[1.,1.,0.]])
    restored = ((points @ basis + origin)-origin) @ basis.T
    assert layout(restored[:,:2],(.5,.5)) == ((0,0,2,2),3,3)
    # A genuinely interior endpoint must still exclude the next grid line.
    assert layout(np.array([[0.,0.],[1.-1e-6,1.]]),(.5,.5))[0] == (0,0,1,2)
