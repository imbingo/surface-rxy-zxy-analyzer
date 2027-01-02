import json
import numpy as np
import pytest
from surface_analyzer.generic_fit.rigid import move, rotation, repivot, level, compare
from surface_analyzer.generic_fit.rigid_solver import propose_alignment
from test_generic_feature_workspace import workspace, add_points, wait, select


def cloud(step=2.5):
    x,y=np.indices((41,41)).reshape(2,-1)*step-20*step
    return np.c_[x,y,2*np.sin(x/15)*np.cos(y/15)]


def check():
    pass


def test_pivot_level():
    pose=np.array([1.,2.,3.,7.,-12.,30.])
    p=np.array([2.,4.,-9.])
    q=np.zeros(3)
    unlocked=np.zeros(6,bool)
    revised=repivot(pose,p,q,unlocked)
    np.testing.assert_allclose(move(cloud(),pose,p),move(cloud(),revised,q),atol=1e-12)
    with pytest.raises(ValueError):
        repivot(pose,p,q,~unlocked)
    for axes in ([3],[4],[3,4]):
        b=np.array([0.,0.,1.])
        a=rotation(pose)@b
        initial=pose.copy()
        initial[axes]=0
        result=level(a,b,initial,~np.isin(np.arange(6),axes))
        np.testing.assert_allclose(result,pose,atol=1e-10)


@pytest.mark.parametrize('noise',[.1,1.])
@pytest.mark.parametrize('kind',['plane','sphere','saddle','20','200','strong'])
def test_gate(noise,kind):
    a=cloud()
    x,y,z=a.T
    a[:,2]=dict(plane=0,sphere=(x*x+y*y)*2e-6,saddle=(x*x-y*y)*1e-6,
                strong=z,**{'20':z/200,'200':z/20})[kind]+np.random.default_rng(42).normal(0,noise*.001,len(x))
    cache={}
    def solve(mode):
        return propose_alignment(a,a+[0,0,.01],np.zeros(6),np.ones(6,bool),mode,check,np.zeros(3),cache,noise)[0]
    np.testing.assert_allclose(solve(3),[0,0,-.01,0,0,0],atol=1e-9)
    if kind=='strong' or (noise==.1 and kind=='200'):
        np.testing.assert_allclose(solve(6),[0,0,-.01,0,0,0],atol=1e-8)
    else:
        with pytest.raises(ValueError,match='约束不足|标准误'):
            solve(6)


def test_known_motion_and_cancel():
    b=cloud(1.5)
    b=b[np.linalg.norm(b[:,:2],axis=1)>6]
    c=np.array([3.,2.,1.])
    pose=np.array([.02,-.03,.001,.01,.02,-.03])
    a=move(b,pose,c)
    b=np.vstack([b,[400,200,100]])
    seed=pose.copy()
    seed[0]+=.001
    free=np.array([True]*5+[False])
    found,diag=propose_alignment(a,b,seed,free,6,check,c,{},.1)
    np.testing.assert_allclose(found,pose,atol=1e-8)
    assert diag['matched']<len(a) and found[-1]==seed[-1]
    with pytest.raises(InterruptedError):
        propose_alignment(a,b,seed,free,6,lambda:(_ for _ in ()).throw(InterruptedError()),c,{})
    with pytest.raises(ValueError,match='85'):
        propose_alignment(a,b,np.array([0.,0,0,0,85,0]),free,6,check,c,{})


def test_evaluation():
    a=cloud()
    b=a[::2].copy()
    b[:,2]*=2
    shifted=b+[.001,0,0]
    strict=compare(a,b,shifted,0,check,{})
    assert strict['common'] is None and not strict['after']['n']
    r=compare(a,b,shifted,1.1,check,{})
    assert r['common'][0]['n']==len(b)
    assert r['after']['k_raw']==pytest.approx(2)
    assert r['after']['xy_um'][-1]==pytest.approx(1)
    b[:,2]*=-1
    assert compare(a,b,b,0,check,{})['after']['r_raw']==pytest.approx(-1)
    b[:,2]=0
    assert compare(a,b,b,0,check,{})['after']['r_raw'] is None
    duplicate=np.vstack([b,b[0]])
    assert compare(a,b,duplicate,0,check,{})['after']['n']==len(b)-1
    vertical=a[:,[0,2,1]]
    vertical[:,1]=0
    assert 'warning' in compare(vertical,a,a,0,check,{})['before']


def test_dialog_and_record(workspace,tmp_path,monkeypatch):
    from PyQt6.QtTest import QTest
    from surface_analyzer.generic_fit.rigid_dialog import Dialog
    from surface_analyzer.generic_fit.surface_math import combine
    app,window,m=workspace
    a=cloud()[::4]
    for name,z in [('A',0),('B',.01)]:
        add_points(app,window,m,tmp_path,name,a+[0,0,z],'测点集')
    select(m,['A','B'])
    window.resize(960,600)
    m.workflow.setCurrentIndex(2)
    QTest.qWait(150)
    assert m.step_area.horizontalScrollBar().maximum()==0
    original=m.records['B']['snapshot']['xyz'].copy()
    def run(d):
        d.show()
        d.confirm.setChecked(True)
        d.change(2,-.02)
        d.calculate()
        d.change(2,-.01)
        for _ in range(300):
            QTest.qWait(20)
            if d.save.isEnabled():
                break
        assert d.save.isEnabled() and d.report['after']['rms_um']<1e-7
        return 1
    monkeypatch.setattr(Dialog,'exec',run)
    from surface_analyzer.generic_fit.rigid_dialog import open_rigid
    open_rigid(m)
    wait(app,window)
    record=m.records[m.selected()[0]]
    meta=json.loads(json.dumps(record['rigid_alignment'],default=lambda x:x.tolist(),allow_nan=False))
    xyz=record['snapshot']['xyz']
    np.testing.assert_allclose(original@np.array(meta['R']).T+meta['t'],xyz)
    np.testing.assert_array_equal(original,m.records['B']['snapshot']['xyz'])
    assert 'operation' not in record
    result,ids,_=combine([m.records['A']['snapshot']['xyz'],xyz],'A − B')
    assert len(ids)==len(a) and np.max(abs(result[:,2]))<1e-9
