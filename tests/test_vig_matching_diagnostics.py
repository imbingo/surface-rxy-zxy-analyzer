"""Explain exact matching losses locally, without exporting raw point clouds."""
import importlib
import json
import os
from copy import deepcopy
from threading import Event
import numpy as np
import pytest
from surface_analyzer.mixins.gap import GapAnalysisMixin
from surface_analyzer.workers import TaskCancelled

engine=importlib.import_module('extensions.vig-image.engine')
format_diagnostic=importlib.import_module('extensions.vig-image.matching_diagnostics').format_diagnostic


def records():
    x,y=np.meshgrid(np.array([-4.,-1.,2.,5.]),np.array([-3.,0.,3.]));x,y=x.ravel(),y.ravel()
    low=np.array([180,160,180,196,160,180,214,196,160,180,214,196])*.001
    upper=np.array([40,52,40,64,52,40,76,64,52,40,76,64])*.001
    def rec(name,z):return dict(name=name,x=x.copy(),y=y.copy(),z=np.asarray(z)+np.zeros_like(x),n=len(x),
        source_path='C:/private-customer/project/'+name,import_info={'mapped_xyz_units':{'x':'mm','y':'mm','z':'µm'}})
    return dict(two=rec('two.csv',low+.3),three=rec('three.csv',low+.3+.15+upper),up=rec('up.csv',.15))


def calculate(items,callback=None):
    return engine.compute_vig_image(items['two'],items['three'],dict(up=items['up'],mid=150.,low=150.),
        tolerance_mm=.5,diagnostic_callback=callback)


def test_100_um_is_reported_with_actual_half_mm_tolerance_and_no_raw_points():
    items=records();items['up']['x']+=.1;events=[]
    result=calculate(items,events.append);d=result['matching_diagnostic'];step=d['steps'][1]
    assert d['tolerance_mm']==.5
    assert d['inputs']['up']['source_filename']=='up.csv'
    assert step['within_tolerance_points']==step['accepted_points']==step['common_after']==12
    np.testing.assert_allclose(list(step['nearest_distance_mm'].values()),.1)
    text=format_diagnostic(d)
    assert '500 µm' in text and '100' in text
    raw=json.dumps(d,ensure_ascii=False,allow_nan=False)
    assert 'private-customer' not in raw and 'unmatched_ref_xy' not in raw
    assert 'original_stack_index' not in raw and len(raw)<15000
    assert events[-1]['common_points']==12


def test_up_zero_and_disjoint_common_set_are_different_failures():
    items=records();items['up']['x']+=100
    with pytest.raises(engine.VigMatchingError) as failed:calculate(items)
    d=failed.value.matching_diagnostic
    assert d['steps'][0]['accepted_points']==12
    assert d['steps'][1]['within_tolerance_points']==d['steps'][1]['accepted_points']==0
    assert d['steps'][1]['nearest_distance_mm']['min']>.5
    assert '电极厚度 up' in d['conclusion']
    # Each layer alone has six matches; the matched reference subsets are disjoint.
    items=records()
    for key,selection in [('three',slice(None,6)),('up',slice(6,None))]:
        for axis in 'xyz':items[key][axis]=items[key][axis][selection]
    with pytest.raises(engine.VigMatchingError) as failed:calculate(items)
    d=failed.value.matching_diagnostic
    assert [s['accepted_points'] for s in d['steps']]==[6,6]
    assert d['steps'][1]['common_before']==6 and d['steps'][1]['common_after']==0
    assert '共同交集为零' in d['conclusion']
    assert '并非 UP 单独没有匹配点' in str(failed.value)


def test_within_tolerance_and_mutual_filter_counts_are_separate():
    xy=np.array([[0.,0.],[1.,0.],[0.,1.],[1.,1.]])
    ref=np.repeat(xy,2,axis=0)
    a,b,d=engine._match_by_xy_details(ref,xy,.5)
    assert len(a)==len(b)==4
    assert d['within_tolerance_points']==8 and d['accepted_points']==4
    assert d['removed_by_mutual']==4
    assert d['nearest_distance_mm']==dict(min=0.,median=0.,max=0.)


@pytest.mark.parametrize('empty',[True,False])
def test_empty_and_nonfinite_up_are_explicit(empty):
    items=records()
    if empty:
        for axis in 'xyz':items['up'][axis]=np.array([])
    else:items['up']['x'][:]=np.nan
    with pytest.raises(engine.VigMatchingError) as failed:calculate(items)
    d=failed.value.matching_diagnostic
    assert d['inputs']['up']['current_xy_mm']['finite_xy_points']==0
    assert d['steps'][1]['nearest_distance_mm'] is None
    assert '距离不可计算' in format_diagnostic(d)
    json.dumps(d,allow_nan=False)


def test_reused_pair_diagnostics_keep_source_and_output_ranges_without_fake_distances():
    items=records();items['two']['x']+=.4;items['up']['x']-=.4
    source=dict(stack=items['three'],base1=items['two'],base2=items['up'])
    result=GapAnalysisMixin._compute_gap_payload(source['stack'],source['base1'],source['base2'],.5,lambda *a:None,Event())
    paired=engine.reuse_thickness_inputs(source,result['correspondence'])
    payload=calculate(paired);d=payload['matching_diagnostic']
    assert d['matching_mode']=='thickness_correspondence'
    assert all(s['mode']=='saved_correspondence' for s in d['steps'])
    assert all('nearest_distance_mm' not in s for s in d['steps'])
    up=d['inputs']['up']
    assert up['source_xy_mm']['x_mm'][0]==pytest.approx(-4.4)
    assert up['current_xy_mm']['x_mm'][0]==pytest.approx(-4.)
    assert '未进行最近邻距离筛选' in format_diagnostic(d)


def test_large_match_statistics_are_bounded_and_cancellable():
    x=np.arange(70000,dtype=float);xy=np.c_[x,x*0]
    _,_,d=engine._match_by_xy_details(xy,xy+.01,.5)
    assert d['accepted_points']==70000 and len(json.dumps(d))<1000
    checks=[]
    def stop():
        checks.append(1)
        if len(checks)>=5:raise TaskCancelled()
    with pytest.raises(TaskCancelled):engine._match_by_xy_details(xy,xy,.5,stop)


@pytest.fixture
def ui(tmp_path):
    import test_vig_module as cases
    cls=cases.VigExtensionModuleTests;cls.setUpClass()
    case=cls('test_reuse_thickness_inputs_translates_to_two_layer_reference');case.setUp()
    yield case,case.qt,case.window,case.module
    case.tearDown()


def test_real_failed_task_can_show_and_export_diagnostic_without_a_result(ui,tmp_path):
    import time
    from unittest.mock import patch
    from PyQt6.QtCore import QTimer
    from PyQt6.QtWidgets import QDialog,QPlainTextEdit,QMessageBox,QPushButton
    case,app,window,module=ui
    window.resize(1530,960);window.show();window.module_buttons[-1].click();app.processEvents()
    original=case.x.copy();case.x=case.x+100
    case._set_layer('UP-mismatch.csv',np.full_like(case.x,.15));module.write_slot('up');case.x=original
    module.tolerance_spin.setValue(.5)
    seen=[];timer=QTimer();timer.setInterval(10)
    def respond():
        dialog=app.activeModalWidget()
        if not isinstance(dialog,QDialog):return
        if dialog.windowTitle()=='计算 VIG 像面':dialog.button(QMessageBox.StandardButton.Yes).click()
        elif dialog.windowTitle()=='VIG 像面计算失败':
            seen.append(dialog.findChild(QPlainTextEdit,'vigMatchDiagnosticText').toPlainText())
            destination=os.environ.get('VIG_MATCH_QA_SCREENSHOTS')
            if destination:
                from pathlib import Path
                path=Path(destination);path.mkdir(parents=True,exist_ok=True)
                app.processEvents();dialog.grab().save(str(path/'matching-error-details.png'))
            dialog.reject()
    timer.timeout.connect(respond);timer.start()
    try:
        assert module.calculate_vig()
        deadline=time.monotonic()+40
        while window._task_thread is not None:
            assert time.monotonic()<deadline
            app.processEvents();time.sleep(.005)
    finally:timer.stop()
    assert seen and '500 µm' in seen[0] and '电极厚度 up' in seen[0]
    assert module.result is None and module.matching_diagnostic['common_points']==0
    assert any('诊断' in label and ready for label,_,ready in module.export_actions())
    path=tmp_path/'diagnostic.json'
    with patch.object(type(module.host),'save_path',return_value=str(path)):
        assert module.export_matching_diagnostic()
        deadline=time.monotonic()+20
        while window._task_thread is not None:
            assert time.monotonic()<deadline
            app.processEvents();time.sleep(.005)
    data=json.loads(path.read_text(encoding='utf-8'))
    assert data['steps'][1]['accepted_points']==0 and 'calculation_error' in data
    assert 'unmatched_ref_xy' not in path.read_text(encoding='utf-8')
    module.clear_slot('up')
    assert module.matching_diagnostic is None


def test_worker_failure_keeps_structured_diagnostic_in_run_json(tmp_path,monkeypatch):
    from surface_analyzer import composite_runner,vig_automation
    items=records();items['up']['x']+=100
    with pytest.raises(engine.VigMatchingError) as caught:calculate(items)
    failure=caught.value
    def fail(*args,**kwargs):raise failure
    monkeypatch.setattr(vig_automation,'execute_stage',fail)
    request=tmp_path/'request.json'
    request.write_text(json.dumps(dict(worker='vig_automation',recipe={},files={},output=str(tmp_path))),encoding='utf-8')
    assert composite_runner.child_main(request)==1
    result=json.loads((tmp_path/'run.json').read_text(encoding='utf-8'))
    assert result['matching_diagnostic']['steps'][1]['accepted_points']==0
    assert result['matching_diagnostic']['tolerance_mm']==.5
    assert 'private-customer' not in json.dumps(result['matching_diagnostic'])


def test_automation_keeps_summary_after_temporary_worker_directory_is_removed(tmp_path,monkeypatch):
    from surface_analyzer import composite_runner,vig_automation
    from surface_analyzer.file_workspace import fingerprint
    folder=tmp_path/'part';folder.mkdir()
    selected={}
    for role in ('two','mid','low'):
        path=folder/(role+'.csv');path.write_text('X,Y,Z\n0,0,1\n',encoding='utf-8')
        selected[role]=(path,fingerprint(path))
    items=records();items['up']['x']+=100
    with pytest.raises(engine.VigMatchingError) as caught:calculate(items)
    diagnostic=caught.value.matching_diagnostic
    outputs=[]
    def fail(job,files,output,*args,**kwargs):
        outputs.append(output)
        (output/'run.json').write_text(json.dumps(dict(status='failed',reason='UP unmatched',matching_diagnostic=diagnostic)),encoding='utf-8')
        raise ValueError('UP unmatched')
    monkeypatch.setattr(composite_runner,'process_group',fail)
    with pytest.raises(ValueError,match='UP unmatched'):
        vig_automation.checkpoint(folder,selected,{},dict(input={},units={},large_file={}),None,'gap2',lambda *a:None,Event())
    assert outputs and not outputs[0].exists()
    summaries=list((folder/'分析结果').glob('VIG匹配诊断_*.json'))
    assert len(summaries)==1
    saved=json.loads(summaries[0].read_text(encoding='utf-8'))
    assert saved['common_points']==0 and saved['steps'][1]['accepted_points']==0
    assert 'unmatched_ref_xy' not in summaries[0].read_text(encoding='utf-8')
