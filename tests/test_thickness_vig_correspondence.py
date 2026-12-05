"""Preserve thickness matches even when direct two/UP matching would fail."""
from copy import deepcopy
from threading import Event
import importlib
import numpy as np
import pytest
from surface_analyzer.mixins.gap import GapAnalysisMixin
from surface_analyzer.composite_runner import save_snapshot,load_snapshot
from surface_analyzer.thickness_correspondence import record_signature

engine=importlib.import_module('extensions.vig-image.engine')


def inputs():
    x,y=np.meshgrid(np.array([-4.,-1.,2.,5.]),np.array([-3.,0.,3.]));x,y=x.ravel(),y.ravel()
    low=np.array([180,160,180,196,160,180,214,196,160,180,214,196])*.001
    upper=np.array([40,52,40,64,52,40,76,64,52,40,76,64])*.001
    def record(name,dx,z):return dict(name=name,x=x+dx,y=y.copy(),z=np.asarray(z)+np.zeros_like(x),n=len(x),offset_x=0.,offset_y=0.,registration_mode='manual')
    return dict(stack=record('three',0,low+.3+.15+upper),
                base1=record('two',.4,low+.3),base2=record('up',-.4,.15))


def gap(records):
    return GapAnalysisMixin._compute_gap_payload(records['stack'],records['base1'],records['base2'],.5,lambda *a:None,Event())


def compute(paired,up=None):
    return engine.compute_vig_image(paired['two'],paired['three'],
        dict(up=paired['up'] if up is None else up,mid=150.,low=150.),tolerance_mm=.5)


def test_half_mm_thickness_success_but_direct_up_fails_and_reuse_preserves_rows(tmp_path):
    records=inputs();result=gap(records)
    assert len(result['z'])==12
    # Same tolerance: each layer is within .4 mm of stack, but two and UP differ by .8 mm.
    with pytest.raises(ValueError,match='没有可配对'):
        engine.compute_vig_image(records['base1'],records['stack'],dict(up=records['base2'],mid=150.,low=150.),tolerance_mm=.5)
    paired=engine.reuse_thickness_inputs(records,result['correspondence'])
    payload=compute(paired)
    assert payload['matching_mode']=='thickness_correspondence'
    assert payload['n_points']==payload['stage_counts']['common_match']==12
    np.testing.assert_allclose(payload['vig_up'],result['z']*1000)
    np.testing.assert_allclose(payload['x'],result['x'])
    np.testing.assert_allclose(payload['t_up'],150.)
    assert payload['thickness_description']['up'].startswith('逐点')
    assert payload['diagnostics'][0]['original_stack_index']==0
    # The prepared VIG input must not depend on its own XY tolerance for these linked rows.
    finer=engine.compute_vig_image(paired['two'],paired['three'],dict(up=paired['up'],mid=150.,low=150.),tolerance_mm=1e-9)
    np.testing.assert_allclose(finer['image'],payload['image'])
    # Actual automation snapshot serialization must preserve provenance hashes.
    save_snapshot(tmp_path,dict(records=records,correspondence=result['correspondence']))
    saved=load_snapshot(tmp_path)
    recovered=engine.reuse_thickness_inputs(saved['records'],saved['correspondence'])
    np.testing.assert_allclose(compute(recovered)['image'],payload['image'])


@pytest.mark.parametrize('change',['x','z','offset','filter','source','indices'])
def test_changed_source_cannot_reuse_previous_correspondence(change):
    records=inputs();corr=gap(records)['correspondence']
    if change=='x':records['base2']['x'][0]+=.01
    elif change=='z':records['base2']['z'][0]+=.001
    elif change=='offset':records['base2']['offset_x']=.02
    elif change=='filter':records['base2']['filter']={'mode':1}
    elif change=='source':records['base2']['name']='different-file.csv'
    else:corr['indices']['base2']=corr['indices']['base2'][::-1]
    with pytest.raises(ValueError,match='失效'):
        engine.reuse_thickness_inputs(records,corr)


@pytest.mark.parametrize('change',['x','z','row_order','replace_up','replace_two','indices'])
def test_editing_linked_inputs_does_not_silently_rematch(change):
    records=inputs();paired=engine.reuse_thickness_inputs(records,gap(records)['correspondence'])
    if change in ('x','z'):paired['up'][change][0]+=.001
    elif change=='row_order':paired['up']['z']=paired['up']['z'][::-1].copy();paired['up']['x']=paired['up']['x'][::-1].copy()
    elif change=='replace_up':paired['up']=records['base2']
    elif change=='replace_two':paired['two']=records['base1']
    else:paired['up']['_thickness_correspondence']['source_indices']=np.arange(12)[::-1]
    with pytest.raises(ValueError,match='点组已被替换或修改'):
        compute(paired)


def test_duplicate_nearest_neighbors_keep_all_confirmed_stack_rows():
    records=inputs()
    # Source scans need not have the same density; many stack rows can use one source point.
    records['base1']['x'][1]=records['base1']['x'][0]+.1
    records['stack']['x'][1]=records['stack']['x'][0]+.05
    records['base2']['x'][1]=records['base2']['x'][0]+.05
    paired=engine.reuse_thickness_inputs(records,gap(records)['correspondence'])
    n=len(paired['two']['z']);result=compute(paired)
    assert result['stage_counts']['common_match']==n


def test_missing_correspondence_fails_clearly_and_explicit_fixed_up_stays_available():
    records=inputs()
    with pytest.raises(ValueError,match='先重新计算三层膜厚'):engine.reuse_thickness_inputs(records)
    paired=engine.reuse_thickness_inputs(records,gap(records)['correspondence'])
    result=compute(paired,up=150.)
    assert result['thickness_description']['up'].startswith('固定值')
    assert result['n_points']==12


def test_old_automation_checkpoints_require_recomputing_thickness_and_vig():
    from surface_analyzer.vig_automation import changed_stages
    state={'done':{'gap3':{},'vig':{}},'plans':{},'gap_tolerances_mm':{'gap3':.5}}
    assert changed_stages(state,set(),{},.5,None,False,{})=={'gap3','vig'}
    state['done']['gap3']['correspondence_version']=1
    assert not changed_stages(state,set(),{},.5,None,False,{})


def test_only_successful_thickness_rows_are_reused():
    records=inputs()
    for key,value in [('x',[100.,200.]),('y',[100.,200.]),('z',[1.,1.])]:
        records['stack'][key]=np.r_[records['stack'][key],value]
    records['stack']['n']=14
    result=gap(records)
    assert result['correspondence']['input_counts']['stack']==14
    assert result['correspondence']['matched_count']==12
    paired=engine.reuse_thickness_inputs(records,result['correspondence'])
    assert len(paired['three']['x'])==12
    assert paired['three']['thickness_input']['source_count']==14
    assert compute(paired)['thickness_reuse']['stack_count']==14


def test_reuse_validation_is_cancellable():
    from surface_analyzer.workers import TaskCancelled
    records=inputs();corr=gap(records)['correspondence']
    def stop():raise TaskCancelled()
    with pytest.raises(TaskCancelled):engine.reuse_thickness_inputs(records,corr,stop)
