import numpy as np
import pytest
from surface_analyzer.origin_shift import translate_shapes
from surface_analyzer.pose_operations import evaluate_pose,shift_action,valid_action
from test_generic_feature_workspace import workspace,wait


def test_shift_pose():
    x,y,z=np.arange(12.).reshape(3,4)
    ops=['FLIPX','RZ(37,1,2)']
    a,b,_=evaluate_pose(x,y,z,ops)
    u,v,w,m=evaluate_pose(x,y,z,ops+[shift_action(-7,8)],return_affine=True)
    np.testing.assert_allclose([u,v,w],[a-7,b+8,z])
    np.testing.assert_allclose((m@np.vstack([x,y,np.ones(4)]))[:2],[u,v])
    for key in ('SHIFT(nan,1)','SHIFT(1,inf)','SHIFT(1)','SHIFT(1,2,3)'):
        assert not valid_action(key)


def test_side_gates():
    gate=dict(bounds=dict(x_min=1,x_max=3,y_min=2,y_max=4),
              display_plane_coeffs=[1,2,3],display_polynomial_model=dict(x_center=4,y_center=5))
    shape=dict(type='smart_face',seed_x=1,seed_y=2,optional_xy_gate=gate,optional_xz_gate=gate,optional_yz_gate=gate)
    item,=translate_shapes([shape],-4,8)
    for key,u,v in [('xy',-4,8),('xz',-4,0),('yz',8,0)]:
        g=item['optional_'+key+'_gate']
        assert g['bounds']==dict(x_min=1+u,x_max=3+u,y_min=2+v,y_max=4+v)
        assert g['display_plane_coeffs']==[1,2,-9]
        assert g['display_polynomial_model']==dict(x_center=0,y_center=13)
    assert translate_shapes([item],4,-8)==[shape]


def test_shift_roi_and_history(workspace,tmp_path):
    from surface_analyzer.recipe_library import validate_recipe
    app,w,_=workspace
    y,x=np.indices((9,10))
    path=tmp_path/'part.csv'
    np.savetxt(path,np.c_[x.ravel(),y.ravel(),x.ravel()*.001],delimiter=',',header='X,Y,Z',comments='')
    assert w.load_path(path)
    wait(app,w)
    w.transform_pipeline=['FLIPY','RZ(12,0,0)']
    w.manual_mask[0]=False
    w.roi_enabled=True
    w.roi_shapes=[dict(type='rect',id=1,enabled=True,view='XY',cx=3.,cy=3.,width=5.1,height=5.1)]
    w.update_analysis()
    wait(app,w)
    before=w.active_idx.copy()
    tx,ty,tz=w.get_final_transformed_data(w.df_raw)
    w.add_origin()
    wait(app,w)
    assert w.transform_pipeline[-1].startswith('SHIFT(')
    np.testing.assert_array_equal(before,w.active_idx)
    for axis,orig in zip(w.get_final_transformed_data(w.df_raw)[:2],(tx,ty)):
        np.testing.assert_allclose(axis,orig-(orig[before].min()+orig[before].max())/2)
    recipe=w._current_recipe_dict()
    assert recipe['schema_version']==14
    validate_recipe(recipe)
    with pytest.raises(ValueError,match="14"):
        validate_recipe(dict(recipe,schema_version=13))
    from surface_analyzer.recipe_engine import run_recipe
    record=run_recipe(recipe,{'single':path}).records['single']
    np.testing.assert_array_equal(record['source_indices'],before)
    np.testing.assert_allclose(record['x'],w.get_final_transformed_data(w.df_raw)[0][before])
    w.undo_processing()
    wait(app,w)
    assert len(w.transform_pipeline)==2 and w.roi_shapes[0]['cx']==3
    w.redo_processing()
    wait(app,w)
    assert w.transform_pipeline==recipe['transform_pipeline']
    w.undo_transform()
    wait(app,w)
    assert w.roi_shapes[0]['cx']==pytest.approx(3)


def test_large_offset_edges():
    from surface_analyzer.roi_geometry import geometry_mask
    drops = []
    for i in range(200):
        base = 1000 + i*.137
        axis = np.linspace(base,base+10,11)
        x,y = (v.ravel() for v in np.meshgrid(axis,axis))
        roi = dict(type='rect',cx=base+5,cy=base+5,width=10,height=10)
        before = geometry_mask(x,y,roi)
        d = -(axis.min()/2+axis.max()/2)
        shifted, = translate_shapes([roi],d,d)
        after = geometry_mask(x+d,y+d,shifted)
        if not before.all() or not np.array_equal(before,after):
            drops.append(i)
    assert len(drops)==0
    assert not geometry_mask(np.array([5+1e-8]),np.zeros(1),shifted).any()


def test_legacy_and_corrupt_views(workspace,tmp_path):
    from surface_analyzer.matrix_panel import attach,decode_view
    from surface_analyzer.native_plane import NativeMatrixSource
    from PyQt6.QtTest import QTest
    app,w,_=workspace
    for view in [dict(version=2),dict(version=2,controls=(0,False,False,None)),
                 dict(version=2,controls=(0,False,False,None),pipeline=['SHIFT(0,nan)']),
                 dict(version=2,controls=(0,False,False,[2,1,0,1]),pipeline=[])]:
        with pytest.raises(ValueError):
            decode_view(view)
    src=NativeMatrixSource(np.ones((20,20)),.1,.1,origin=(10,20))
    attach(w,src,tmp_path/'legacy.plux',dict(matrix_view=(15.,True,False,None)))
    p=w.matrix_panel
    def ready():
        for _ in range(300):
            QTest.qWait(20)
            if w._task_thread is None and p.result is not None:
                return
        pytest.fail(p.summary.text())
    ready()
    assert 'ORIGIN(0,0)' in p.pipeline
    p.back_button.click()
    ready()
    assert 'ORIGIN(0,0)' not in p.pipeline
    w.redo_processing()
    ready()
    assert 'ORIGIN(0,0)' in p.pipeline
    p.angle.setValue(30.)
    p.apply.click()
    ready()
    assert p.pipeline==['RZ(30.0,0,0)']


def test_readback_cancel_and_stale_mask(workspace,monkeypatch):
    from surface_analyzer import spatial_evaluation
    from surface_analyzer.native_plane import NativeMatrixSource
    from surface_analyzer.origin_shift import native_offset
    from surface_analyzer.format_extensions import ReadContext
    from surface_analyzer.workers import TaskCancelled
    from threading import Event
    _,w,_=workspace
    w.load_memory_result(np.arange(9)%3,np.arange(9)//3,np.arange(9)*.001,name='check.csv')
    w.import_info['sampled']=True
    task={}
    def capture(name,work,accept,on_error):
        task.update(accept=accept,fail=on_error)
    monkeypatch.setattr(w,'_run_background_task',capture)
    monkeypatch.setattr(spatial_evaluation,'prepare',lambda *a,**kw:None)
    w.add_origin()
    w.manual_mask[0]=False
    task['accept']((1.,1.))
    assert not w.transform_pipeline
    task['fail']('源文件已改变')
    assert '源文件已改变' in w.statusBar().currentMessage()
    source=NativeMatrixSource(np.ones((10,10)),1.,1.)
    cancel=Event()
    ctx=ReadContext(lambda *_:cancel.set(),cancel)
    with pytest.raises(TaskCancelled):
        native_offset(source,np.eye(3),[dict(type='rect',width=1,height=1)],ctx)
