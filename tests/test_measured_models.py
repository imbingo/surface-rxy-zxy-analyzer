import numpy as np
import pytest
from surface_analyzer.generic_fit.alignment import Feature
from surface_analyzer.generic_fit.measured_models import calculate,COMPENSATE
from surface_analyzer.generic_fit.support_domain import MODEL,INVALID,OUTSIDE
from surface_analyzer.generic_fit.rigid_dialog import aligned_record
from test_generic_feature_workspace import workspace, add_points, wait, select

F=dict(name='machine',origin=[0.,0.,0.],basis=np.eye(3).tolist())


def check():
    pass


def cloud(n=41):
    x,y=np.meshgrid(np.linspace(-5,5,n),np.linspace(-5,5,n))
    return np.c_[x.ravel(),y.ravel(),(.01*x+.02*y+.5).ravel()]


def record(xyz,key='A',rc=None):
    s=dict(xyz=xyz,frame_id=key,point_indices=np.arange(len(xyz))+70,source_id=key,
           import_info={},unit='mm')
    if rc is not None:
        s['matrix_rc']=rc
    return dict(snapshot=s,geometry=Feature('平面',key,xyz.mean(0),np.array([-.01,-.02,1.])))


def run(a,b,mode=1,formula='A − B',frame=F,**kw):
    return calculate([a,b],frame,formula,dict(modes=[0,mode],confirmed=True,**kw),check)


@pytest.mark.parametrize('mode',[1,2,3,4])
@pytest.mark.parametrize('matrix',[True,False])
def test_ring_hole_local_concave(mode,matrix):
    a=cloud(81)
    b=cloud()
    x,y=b[:,:2].T
    keep=(np.hypot(x,y)>=1.5)&(np.hypot(x,y)<=4.7)&~((x>2)&(y>2))
    rc=np.indices((41,41)).reshape(2,-1).T[keep] if matrix else None
    first=record(a+[0,0,.005])
    second=record(b[keep],'B',rc)
    result,ids,absolute,meta=run(first,second,mode,outer=True)
    assert not absolute and len(ids)>1000
    np.testing.assert_allclose(result[ids,2],.005,atol=1e-10)
    assert np.all(meta['flags'][ids]==MODEL)
    assert np.all(meta['flags'][np.hypot(*a[:,:2].T)<1.5]==INVALID)
    assert not np.any((a[ids,0]>2)&(a[ids,1]>2))
    assert OUTSIDE in meta['flags']


def test_matrix_hole_and_partition():
    p=cloud(11)
    rc=np.indices((11,11)).reshape(2,-1).T
    b=record(np.delete(p,60,0),'B',np.delete(rc,60,0))
    assert 60 not in run(record(p),b)[1]
    b=record(p,'B')
    b['snapshot']['partition']=(p[:,0]>0).astype(int)
    a=p+[.5,0,0]
    _,ids,*_=run(record(a),b)
    assert not (a[ids,0]==.5).any()
    with pytest.raises(ValueError):
        run(record(a),b,span=.1)


def test_cross_alignment_and_invalid():
    p=cloud(11)
    a=record(p)
    b=record(p[::-1]+[0,0,.005],'B')
    with pytest.raises(ValueError,match='基准'):
        calculate([a,b],F,'A − B',{},check)
    z,ids,_,meta=run(a,b,0)
    np.testing.assert_allclose(z[ids,2],-.005,atol=1e-12)
    np.testing.assert_array_equal(meta['terms'][1]['source_indices'],b['snapshot']['point_indices'][::-1])
    with pytest.raises(ValueError):
        run(a,b,0,'A+B')
    with pytest.raises(ValueError):
        run(a,record(p+[.3,0,0],'B'),0)
    with pytest.raises(ValueError,match='多值'):
        run(a,record(np.vstack([p,p[0]+[0,0,1]]),'B'),3)
    b['snapshot']['frame_id']='A'
    for nz in (.249,.4):
        b['geometry'].direction[:]=[np.sqrt(1-nz*nz),0,nz]
        with pytest.raises(ValueError,match='nz'):
            calculate([a,b],F,'A − B',dict(modes=[0,1],confirmed=nz<.25),check)


def test_frame_and_compensation():
    t=np.deg2rad(10)
    R=np.array([[np.cos(t),0,np.sin(t)],[0,1,0],[-np.sin(t),0,np.cos(t)]])
    o=np.array([10,20,50])
    p=cloud(11)
    a=record(p@R+o)
    b=record((p-[0,0,.005])@R+o,'B')
    for shift in (0,20):
        f=dict(F,basis=R.tolist(),origin=(o+shift).tolist())
        result,ids,absolute,_=run(a,b,2,frame=f)
        assert len(ids)==len(p)
        np.testing.assert_allclose(result[ids,2],.005,atol=1e-10)
        bdelta=record(p,'S')
        s=bdelta['snapshot']
        s.update(anchor_xyz=a['snapshot']['xyz'],scalar_mm=result[:,2])
        del s['xyz']
        bdelta['operation']=dict(quantity_kind='scalar_delta',frame=f)
        adjusted,ids,absolute,_=run(a,bdelta,0,COMPENSATE,f)
        assert absolute
        np.testing.assert_allclose(adjusted[ids]@R+f['origin'],(p+[0,0,.005])@R+o,atol=1e-10)
        with pytest.raises(ValueError,match='方向'):
            run(a,bdelta,0,COMPENSATE,F)
        with pytest.raises(ValueError):
            run(a,bdelta,0)


def test_rigid_and_cancel():
    p=cloud()
    a,b=record(p),record(p+[.3,0,.01],'B')
    meta=dict(frame=F,sources=[{},dict(sampled=False)],R=np.eye(3),t=np.array([-.3,0,-.01]))
    aligned=aligned_record([a,b],meta,check)
    result,ids,*_=run(a,aligned,3)
    np.testing.assert_allclose(result[ids,2],0,atol=1e-11)
    with pytest.raises(InterruptedError):
        calculate([a,b],F,'A − B',dict(confirmed=True,modes=[0,3]),lambda:(_ for _ in ()).throw(InterruptedError()))


def test_model_dialog(workspace,tmp_path,monkeypatch):
    from PyQt6.QtWidgets import QDialog,QComboBox,QCheckBox
    app,w,m=workspace
    for key,d in [('A',.005),('B',0)]:
        add_points(app,w,m,tmp_path,key,cloud(11)+[0,0,d],'测点集')
    w.resize(960,600)
    m.workflow.setCurrentIndex(2)
    select(m,['A','B'])
    calls=[]
    def confirm(d):
        calls.append(d.windowTitle())
        if len(calls)==1:
            mode=next(q for q in d.findChildren(QComboBox) if q.findText('二阶高度')>=0)
            mode.setCurrentText('二阶高度')
        for box in d.findChildren(QCheckBox):
            box.setChecked(True)
        return 1
    monkeypatch.setattr(QDialog,'exec',confirm)
    m.math_button.click()
    wait(app,w)
    assert len(calls)==2,m.note.text()
    delta=m.selected()[0]
    snap=m.records[delta]['snapshot']
    np.testing.assert_allclose(snap['scalar_mm'],.005,atol=1e-10)
    select(m,['B',delta])
    m.math_button.click()
    wait(app,w)
    derived=m.records[m.selected()[0]]['snapshot']
    np.testing.assert_allclose(derived['xyz'],m.records['A']['snapshot']['xyz'],atol=1e-10)
    np.testing.assert_array_equal(derived['point_indices'],m.records['B']['snapshot']['point_indices'])
    assert np.all(derived['domain_flags']==MODEL)


def test_three_terms_and_masks():
    p=cloud(11)
    a,b,c=[record(p+[0,0,d],k) for d,k in zip([.005,.002,0],'ABC')]
    for formula,expected,absolute in [('A + B − C',.007,True),('A − B + C',.003,True),
                                      ('A − (B + C) / 2',.004,False)]:
        z,ids,total,meta=calculate([a,b,c],F,formula,dict(modes=[0,1,4],confirmed=True),check)
        assert total==absolute and len(ids)==len(p)
        np.testing.assert_allclose(z[:,2],(p[:,2] if absolute else 0)+expected,atol=1e-10)
    b['snapshot']['roi']=dict(enabled=True,shapes=[
        dict(view='XY',type='rect',cx=i,cy=0,width=3,height=8) for i in [-3,3]])
    _,ids,*_=run(a,b)
    assert np.all(abs(p[ids,0])>=1.5)


def test_xy_tolerance_and_rotation():
    p=cloud(11)
    a,b=record(p),record(p+[.0001,0,0],'B')
    assert len(run(a,b,0,tolerance=.0002)[1])==len(p)
    theta=np.deg2rad(.5)
    b['snapshot']['xyz']=p@np.array([[np.cos(theta),np.sin(theta),0],
                                     [-np.sin(theta),np.cos(theta),0],[0,0,1]])
    with pytest.raises(ValueError,match='基准'):
        calculate([a,b],F,'A − B',dict(modes=[0,2]),check)
    assert len(run(a,b,0)[1])==1
    with pytest.raises(ValueError):
        run(a,record(p[:4],'B'),4)


def test_csv_and_stale(workspace,tmp_path,monkeypatch):
    from surface_analyzer.generic_fit.surface_preview import save_diagnostics
    from surface_analyzer.generic_fit.surface_math import run_math,frame_info
    app,w,m=workspace
    p=cloud(51)
    a,b=record(p),record(cloud(11),'B')
    result,_,_,meta=run(a,b,2)
    path=tmp_path/'audit.csv'
    meta['quantity_kind']='scalar_delta'
    save_diagnostics(w,str(path),meta,result)
    assert len(path.read_text(encoding='utf-8-sig').splitlines())==len(p)+1
    m.records.update(A=a,B=b)
    monkeypatch.setattr(m,'selected',lambda:['A','B'])
    tasks=[]
    monkeypatch.setattr(type(m.host),'run_task',lambda self,title,fn,accept,**kw:tasks.append((fn,accept)))
    run_math(m,['A','B'],[a,b],frame_info(m),'A − B',True)
    fn,accept=tasks[0]
    from threading import Event
    result=fn(lambda *_:None,Event())
    b['snapshot']=dict(b['snapshot'])
    accept(result)
    assert list(m.records)==['A','B']


def test_original_pixel_ids_and_source_replay(workspace,tmp_path):
    app,w,m=workspace
    add_points(app,w,m,tmp_path,'seed',cloud(11),'测点集')
    w.module_buttons[0].click()
    rc=np.indices((11,11)).reshape(2,-1).T
    for i,axis in enumerate(['row','col']):
        w.df_raw['_matrix_'+axis]=2*rc[:,i]
        w.df_raw['_topology_'+axis]=rc[:,i]
    w.import_info.update(height_matrix=True,sampled=True,matrix_rows=21,matrix_cols=21)
    snap=m.host.current_height_matrix_selection_snapshot()
    np.testing.assert_array_equal(snap['matrix_rc'],2*rc)
    b=record(snap['xyz'],'B',snap['matrix_rc'])
    target=cloud(21)
    _,ids,*_=run(record(target),b,2)
    np.testing.assert_allclose(target[ids],cloud(11),atol=1e-10)


def test_close_during_model(workspace,monkeypatch):
    from PyQt6.QtTest import QTest
    from threading import Event
    from surface_analyzer.generic_fit import measured_models
    from surface_analyzer.generic_fit.surface_math import run_math,frame_info
    app,w,m=workspace
    p=cloud(11)
    a,b=record(p),record(p,'B')
    m.records.update(A=a,B=b)
    monkeypatch.setattr(m,'selected',lambda:['A','B'])
    started,stopped=Event(),Event()
    def delayed(*args):
        started.set()
        if args[-1].wait(5):
            stopped.set()
        args[-2]()
    monkeypatch.setattr(measured_models,'evaluate_operand',delayed)
    run_math(m,['A','B'],[a,b],frame_info(m),'A − B',True,dict(modes=[0,2]))
    assert started.wait(5)
    w.close()
    for _ in range(250):
        QTest.qWait(20)
        if w._window_destroyed and not w._retaining_threads:
            break
    assert stopped.is_set() and w._window_destroyed
    assert list(m.records)==['A','B']


def test_deleted_scatter_and_no_fallback():
    p=cloud(11)
    b=record(np.delete(p,60,0),'B')
    b['snapshot']['domain_deleted_xy']=p[[60],:2]
    assert 60 not in run(record(p),b)[1]
    b['snapshot']['matrix_required']=True
    with pytest.raises(ValueError,match='原像元'):
        run(record(p),b)


def test_ill_conditioned_and_flip():
    p=cloud(11)
    a=record(p)
    b=record(p+[0,0,.005],'B')
    frame=dict(F,basis=np.diag([1.,-1.,-1.]).tolist())
    result,ids,_,_=run(a,b,1,frame=frame)
    np.testing.assert_allclose(result[ids,2],.005,atol=1e-10)
    q=p.copy()
    q[:,1]*=1e-6
    with pytest.raises(ValueError,match='共线|稳定|病态'):
        run(a,record(q,'B'),4)
