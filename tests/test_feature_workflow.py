"""Real isolated replay: fresh files must change fitted geometry and reported extrema."""
import json
import threading
import importlib
from pathlib import Path
import numpy as np
import pytest
from test_generic_feature_workspace import workspace,add_points,select,capture,wait
from surface_analyzer.feature_workflow import validate
from surface_analyzer.composite_runner import process_group,load_snapshot
from surface_analyzer.recipe_library import RecipeLibrary,read_recipe


def test_constructions_and_independent_origin(workspace):
    app,w,m=workspace
    alignment=importlib.import_module(m.__class__.__module__.rsplit('.',1)[0]+'.alignment')
    F=alignment.Feature
    a=F('平面','machine',np.array([0.,0.,4.]),np.array([0.,0.,1.]))
    b=F('平面','machine',np.array([0.,0.,8.]),np.array([0.,0.,1.]))
    mid=alignment.constructed('两面中面（和）',[a,b])
    np.testing.assert_allclose(mid.point,[0,0,6])
    with pytest.raises(ValueError): alignment.constructed('两面中面（差）',[a,b])
    c=F('点','machine',np.array([2.,3.,10.]))
    np.testing.assert_allclose(alignment.resolve_origin(np.eye(3),['C','C','A'],{'C':c,'A':a}),[2,3,4])
    with pytest.raises(ValueError): alignment.resolve_origin(np.eye(3),['A','A','A'],{'A':a})
    direction=alignment.constructed('方向角平分（和）',[a,F('直线','machine',np.zeros(3),np.array([1.,0.,0.]))])
    np.testing.assert_allclose(direction.direction,[2**-.5,0,2**-.5])
    line=alignment.constructed('三中心拟合线',[F('点','machine',np.array(p)) for p in ([0.,0.,0.],[1.,1.,0.],[2.,2.,0.])])
    np.testing.assert_allclose(line.direction,[2**-.5,2**-.5,0])


@pytest.mark.parametrize('mode', ['投影倾角', '固定轴 X→Y', '固定轴 Y→X'])
def test_saved_flow_replays_fresh_files_and_displays_results(workspace,tmp_path,mode):
    app,w,m=workspace
    x,y=np.meshgrid(np.linspace(-4,4,11),np.linspace(-3,3,9));x,y=x.ravel(),y.ravel()
    add_points(app,w,m,tmp_path,'基准面',np.c_[x,y,.01*x+.02*y+3])
    add_points(app,w,m,tmp_path,'待测面',np.c_[x+1,y+2,.03*x-.01*y+4])
    m.add_coordinate_point('定位中心',[2,3,0])
    m.workflow.setCurrentIndex(1)
    m.sources[0].setCurrentText('基准面')
    m.origin.setCurrentIndex(m.origin.findData('per_axis'))
    assert m.step_area.widget() is m.pages and m.axis_origin_row.isVisible()
    for c,key in zip(m.axis_origins,['定位中心','定位中心','基准面']):c.setCurrentIndex(c.findData(key))
    m.build_frame();assert m.frame is not None
    initial_origin=m.frame['origin'].copy()
    initial_basis=m.frame['basis'].copy()
    np.testing.assert_allclose((initial_origin-np.array([2,3,0]))@initial_basis[:2].T,0,atol=1e-10)
    assert initial_origin[2]==pytest.approx(.01*initial_origin[0]+.02*initial_origin[1]+3)
    select(m,['待测面'])
    m.angle_mode.setCurrentText(mode)
    recipe=m.workflow_recipe()
    assert recipe['angle_mode'] == mode
    if mode == '投影倾角':
        recipe.pop('angle_mode')
    validate(recipe)
    assert 'basis' not in recipe['frame']
    library=RecipeLibrary(tmp_path/'recipes')
    path=library.save(recipe,'工件三维流程')
    recipe=read_recipe(path)
    from surface_analyzer.recipe_dialog import RecipeLibraryDialog
    from PyQt6.QtTest import QTest
    from PyQt6.QtCore import Qt
    from unittest.mock import patch
    w._local_recipe_library=library
    manager=RecipeLibraryDialog(w);manager.show();app.processEvents()
    item=manager.tree.topLevelItem(0)
    assert item.text(4)=='三维拟合流程 Recipe'
    with patch.object(w,'open_feature_workflow',return_value=True) as run:
        QTest.mouseClick(manager.tree.viewport(),Qt.MouseButton.LeftButton,
                         pos=manager.tree.visualItemRect(item).center())
        QTest.mouseDClick(manager.tree.viewport(),Qt.MouseButton.LeftButton,
                         pos=manager.tree.visualItemRect(item).center())
        app.processEvents()
        assert run.call_count==1
    assert not manager.isVisible()
    m.workflow.setCurrentIndex(1)
    capture(app,w,'flow-frame.png')
    files={}
    for role,entry in recipe['roles'].items():
        original=tmp_path/entry['filename']
        xyz=np.loadtxt(original,delimiter=',',skiprows=1)
        xyz[:,2]+=2 if entry['label']=='基准面' else 4+.01*x-.005*y
        fresh=tmp_path/('next_'+entry['filename'])
        np.savetxt(fresh,xyz,delimiter=',',header='X (mm),Y (mm),Z (mm)',comments='')
        files[role]=str(fresh)
    output=tmp_path/'run';output.mkdir();progress=[]
    result=process_group(recipe,files,output,lambda n,t:progress.append((n,t)),threading.Event(),worker='feature_workflow',timeout=90,idle_timeout=40)
    assert result['status']=='success'
    payload=load_snapshot(output)
    np.testing.assert_allclose(payload['frame']['origin']-initial_origin,2*initial_basis[2]/initial_basis[2,2]/(1+.01**2+.02**2),atol=1e-8)
    point=payload['records']['待测面']['geometry']['point']
    assert point[2]==pytest.approx(8)
    expected=(np.c_[x+1,y+2,.04*x-.015*y+8]-payload['frame']['origin'])@payload['frame']['basis'].T
    converted=payload['converted']['待测面']
    assert converted['maximum'][2]==pytest.approx(expected[:,2].max())
    assert converted['minimum'][2]==pytest.approx(expected[:,2].min())
    engine=importlib.import_module(m.__class__.__module__.rsplit('.',1)[0]+'.engine')
    normal=np.array([-.04,.015,1]);normal/=np.linalg.norm(normal)
    np.testing.assert_allclose(converted['angles'],engine.normal_angles_in_frame(normal,payload['frame']['basis'])['measure_rx_ry_deg'],atol=1e-9)
    assert (output/'report.html').is_file() and (output/'points.csv').is_file()
    text=(output/'report.html').read_text(encoding='utf-8')
    assert '残差 PV' in text and 'µrad' in text and 'next_' in text
    assert mode in text
    m.angle_mode.setCurrentText('投影倾角')
    m.apply_workflow_result(payload)
    assert m.angle_mode.currentText() == mode
    if mode != '投影倾角':
        np.testing.assert_allclose(m.displayed_angles('待测面', converted),
                                   engine.ordered_angles(m.frame['basis'] @ normal, mode), atol=1e-9)
    assert m.frame['origin'][2]>5
    assert m.sources[0].currentText()=='基准面'
    assert m.origin.currentData()=='per_axis'
    capture(app,w,'flow-result.png')
    from surface_analyzer.feature_workflow_dialog import WorkflowInputsDialog
    dialog=WorkflowInputsDialog(recipe,[Path(v) for v in files.values()],w)
    for role,combo in dialog.combos.items():combo.setCurrentIndex(combo.findData(files[role]))
    dialog.show();app.processEvents()
    target=Path(__import__('os').environ.get('FEATURE_QA_SCREENSHOTS',str(tmp_path)))
    target.mkdir(exist_ok=True,parents=True);dialog.grab().save(str(target/'flow-inputs.png'))
    dialog.close()


def test_flow_replays_roi_filter_and_source_units(workspace,tmp_path):
    from types import SimpleNamespace
    app,w,m=workspace
    x,y=np.meshgrid(np.arange(9.),np.arange(9.));x,y=x.ravel(),y.ravel()
    source=tmp_path/'source.csv'
    xyz=np.c_[x,y,1000*(2+.02*x+.01*y)]
    np.savetxt(source,xyz,delimiter=',',header='X (mm),Y (mm),Z (um)',comments='')
    w.module_buttons[0].click();assert w.load_path(source);wait(app,w)
    w.set_delete_selection_mode(show_message=False)
    w.on_select(SimpleNamespace(xdata=3.5,ydata=-.5),SimpleNamespace(xdata=8.5,ydata=8.5),'XY')
    w.set_temp_selection_as_roi();wait(app,w)
    w.cb_filter.setCurrentIndex(1);wait(app,w)
    w.module_buttons[-1].click()
    m.name.setText('ROI滤波面');m.add.click();wait(app,w)
    assert 'ROI滤波面' in m.records
    original=m.records['ROI滤波面']['snapshot']['xyz'].copy()
    assert len(original)==45 and original[:,2].max()<3
    m.build_frame();select(m,['ROI滤波面'])
    recipe=m.workflow_recipe()
    single=next(iter(recipe['roles'].values()))['single_recipe']
    assert single['roi']['shapes'] and single['filter']['mode_index']==1
    fresh=tmp_path/'fresh.csv';xyz[:,2]+=1000
    np.savetxt(fresh,xyz,delimiter=',',header='X (mm),Y (mm),Z (um)',comments='')
    output=tmp_path/'filtered-run';output.mkdir()
    process_group(recipe,{role:str(fresh) for role in recipe['roles']},output,lambda *a:None,threading.Event(),worker='feature_workflow',timeout=90,idle_timeout=40)
    payload=load_snapshot(output)
    points=payload['records']['ROI滤波面']['snapshot']['xyz']
    np.testing.assert_allclose(points,original+[0,0,1],atol=1e-9)
    assert payload['records']['ROI滤波面']['quality']['retained_count']==45
    assert payload['converted']['ROI滤波面']['scope']=='当前有效点'
    # Reject broken dependencies instead of freezing previous geometry in a recipe.
    import copy
    broken=copy.deepcopy(recipe)
    broken['frame']['definition']['source_keys']=['不存在',0]
    with pytest.raises(ValueError,match='来源'):validate(broken)


def test_three_center_line_is_a_replayable_construction(workspace):
    app,w,m=workspace
    for name,point in [('中心一',[0,0,0]),('中心二',[1,1,0]),('中心三',[2,2,0])]:
        m.add_coordinate_point(name,point)
    m.construct_kind.setCurrentText('三中心拟合线')
    for combo,name in zip(m.operands,['中心一','中心二','中心三']):combo.setCurrentText(name)
    m.construct_name.setText('中心轴线');m.construct_button.click()
    assert m.records['中心轴线']['geometry'].kind=='三中心拟合线'
    m.sources[1].setCurrentText('中心轴线');m.build_frame()
    assert m.frame is not None
    select(m,['中心一'])
    recipe=m.workflow_recipe();validate(recipe)
    assert recipe['features'][-1]['kind']=='三中心拟合线'
    assert recipe['features'][-1]['operands']==['中心一','中心二','中心三']
