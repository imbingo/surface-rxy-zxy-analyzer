import numpy as np
import pytest
from surface_analyzer.generic_fit.surface_math import combine,match_exact
from test_generic_feature_workspace import workspace, add_points, wait, select


def surface(step):
    x,y=np.mgrid[-2:2.01:step,-2:2.01:step].reshape(2,-1)
    return np.c_[x,y,1+.01*x+.02*y]


def test_results_ui(workspace,tmp_path,monkeypatch):
    from PyQt6.QtWidgets import QDialog
    app,window,m=workspace
    for name,step in [('A',.5),('B',.25),('C',1)]:
        add_points(app,window,m,tmp_path,name,surface(step),'测点集')
    m.workflow.setCurrentIndex(2)
    from PyQt6.QtWidgets import QCheckBox
    def confirm(dialog):
        for b in dialog.findChildren(QCheckBox):
            b.setChecked(True)
        return 1
    monkeypatch.setattr(QDialog,'exec',confirm)
    for names,button in [(['A','B'],m.math_button),(['A','B','C'],m.math_button)]:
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


def test_unique_match_only():
    a=surface(.5)
    b=surface(1)[::-1].copy()
    b[:,2]+=.1
    b=np.vstack([b,b[0]])
    result,ids,total=combine([a,b],'A − B')
    assert len(ids)==24 and total==0
    np.testing.assert_allclose(result[:,2],-.1)
    assert (match_exact(a,b)<0).sum()==57
    with pytest.raises(ValueError,match='XY'):
        combine([a,b+[.001,0,0]],'A − B')


def test_overlap():
    from surface_analyzer.generic_fit.surface_math import overlap_ratios
    a = [[0,0],[2,2]]
    np.testing.assert_allclose(overlap_ratios([a,[[1,1],[2,2]]]),[.25,1])
    assert not overlap_ratios([a,[[2,0],[3,2]]]).any()


def test_tilt_round_trip():
    t = np.deg2rad(10)
    r = np.array([[np.cos(t),0,np.sin(t)],[0,1,0],[-np.sin(t),0,np.cos(t)]])
    origin = [10,20,50]
    a = surface(1)
    def back(p):
        return (p@r+origin-origin)@r.T
    audit = []
    result,ids,_ = combine([back(a),back(a+[0,0,.005])],'A − B',audit=audit)
    assert len(ids)==len(a)
    np.testing.assert_allclose(result[:,2],-.005)
    assert audit[0]['max_xy_error_mm'] <= audit[0]['tolerance_mm']
    assert match_exact(a,np.vstack([a,a[0]+[1e-13,0,0]]))[0]==-1


def test_scalar_frame(workspace,tmp_path,monkeypatch):
    import json
    from surface_analyzer.generic_fit.surface_math import run_math, frame_info
    app,w,m = workspace
    for n,d in [('A',0),('B',-.005)]:
        add_points(app,w,m,tmp_path,n,surface(1)+[0,0,d],'测点集')
    m.change_step(1)
    m.origin.setCurrentIndex(m.origin.findData('custom'))
    for widget,v in zip(m.origin_inputs,[10,20,50]):
        widget.setValue(v)
    m.frame_name.setText('F1')
    m.build_frame()
    select(m,['A','B'])
    run_math(m,['A','B'],[m.records[n] for n in 'AB'],frame_info(m),'A − B',True)
    wait(app,w)
    name, = m.selected()
    m.switch_frame(0)
    p = m.display_payload(name,False)['points']
    np.testing.assert_allclose(p[:,:2],surface(1)[:,:2])
    np.testing.assert_allclose(p[:,2],.005)
    path = tmp_path/'data.json'
    monkeypatch.setattr(type(m.host),'save_path',lambda *a,**kw:str(path))
    m.export_result()
    wait(app,w)
    rec=json.loads(path.read_text(encoding='utf-8'))['features'][name]
    assert rec['generation_frame']['name']=='F1'
    assert 'xyz' not in rec['snapshot']
    assert rec['quantity_kind']=='scalar_delta'
    m.frame=dict(basis=np.diag([-1,1,-1]),origin=np.zeros(3))
    assert m.display_payload(name,True) is None
    m.frame['name']='flipped'
    # Force the hidden result to precede the visible feature.
    m.records = {name:m.records[name], **m.records}
    m.refresh(selection=[name,'A'])
    assert m.selected()==[name,'A']
    assert m.results.rowCount()==1
    assert m.results.item(0,0).text()=='A'
    m.frame=None


def test_batch_and_layout(workspace,monkeypatch):
    from PyQt6.QtTest import QTest
    import time
    app,w,m=workspace
    w.module_buttons[3].click()
    m.change_step(1)
    m.add_coordinate_point('a',[0,0,0])
    w.resize(960,600)
    QTest.qWait(200)
    m.canvas.draw()
    assert w.height()==600
    for axis in (m.ax.xaxis,m.ax.yaxis):
        assert axis.label.get_window_extent().y0>=0
    calls=[]
    original=m.render
    def counted():
        calls.append(1)
        original()
    monkeypatch.setattr(m,'render',counted)
    for n in (20,50,100):
        m.records.update({str(i):m.records['a'] for i in range(n-1)})
        m.refresh(selection=[])
        calls.clear()
        start=time.perf_counter()
        for i in range(10):
            m.check_range(i,i,True)
        print(n,'ms',1000*(time.perf_counter()-start))
        assert len(m.selected())==10
        QTest.qWait(100)
        assert len(calls)==1
