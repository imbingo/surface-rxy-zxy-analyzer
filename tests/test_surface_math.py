import numpy as np
import pytest
from surface_analyzer.generic_fit.grid import METHODS, combine, transfer, interpolate
from test_generic_feature_workspace import workspace, add_points, wait, select


def surface(step):
    x,y=np.mgrid[-2:2.01:step,-2:2.01:step].reshape(2,-1)
    return np.c_[x,y,1+.01*x+.02*y]


@pytest.mark.parametrize('method',METHODS)
def test_interpolation_methods(method):
    b = surface(1)
    pts, _, status, _ = interpolate(b,(.5,.5),method=method)
    assert np.sum(status==1)==25
    if method!=METHODS[-1]:
        np.testing.assert_allclose(pts[:,2],1+.01*pts[:,0]+.02*pts[:,1],atol=1e-6)
    else:
        assert np.isin(pts[:,2],b[:,2]).all()
    a = np.vstack((surface(.5),[5,5,4]))
    out, idx = combine(a,b,method=method)
    assert len(out)==81 and idx[-1]==80


def test_sign_transfer():
    a,b=surface(.5),surface(.25)
    c=surface(1)
    c=c[np.max(abs(c[:,:2]),axis=1)<2]
    coef=np.array([.001,-.002,.1])
    c[:,2]+=c[:,:2]@coef[:2]+coef[2]
    out, ids, stats=transfer(a,b,c,.6)
    assert len(ids)==25 and stats['loo_rms_um']<1e-8
    np.testing.assert_allclose(stats['abc'],coef)
    np.testing.assert_allclose(out[:,2],a[ids,2]+out[:,:2]@coef[:2]+coef[2])
    np.testing.assert_allclose(combine(a,b,subtract=True)[0][:,2],0,atol=1e-12)
    np.testing.assert_allclose(combine(a,b,c)[0][:,2],a[ids,2]-out[:,:2]@coef[:2]-coef[2])
    with pytest.raises(ValueError):
        transfer(a,b,c,.01)


def test_results_ui(workspace,tmp_path,monkeypatch):
    from PyQt6.QtWidgets import QDialog
    app,window,m=workspace
    for name,step in [('A',.5),('B',.25),('C',1)]:
        add_points(app,window,m,tmp_path,name,surface(step),'测点集')
    m.workflow.setCurrentIndex(2)
    monkeypatch.setattr(QDialog,'exec',lambda self:1)
    for names,button in [(['A','B'],m.math_button),(['A','B','C'],m.transfer_button)]:
        select(m,names)
        assert button.isEnabled()
        button.click()
        wait(app,window)
        rec=m.records[m.selected()[0]]
        assert 'operation' in rec,m.note.text()
        assert rec['operation']['sources']==names
    m.preview.click()
    wait(app,window)
    assert len(window.df_raw)==25


def test_boundaries_and_rejection():
    b=surface(1)
    for method in METHODS:
        z=interpolate(b,None,targets=np.array([[0.,0.],[3.,3.]]),method=method)
        assert z[0]==1 and np.isnan(z[1])
    with pytest.raises(ValueError,match='重复'):
        bad=np.vstack((b,b[0]))
        combine(bad,bad)
    c=surface(.5)
    with pytest.raises(ValueError,match='共线'):
        transfer(c,surface(.25),c[c[:,0]==0],1.)
