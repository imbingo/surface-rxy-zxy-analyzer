"""Exercise named-feature workflows through the real host and export entry points."""
import os
import shutil
import time
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import numpy as np
import pytest
from PyQt6.QtCore import QSettings
from PyQt6.QtWidgets import QApplication
from surface_analyzer.app import SurfaceAnalyzerPro

EXTENSION = Path(__file__).resolve().parents[1]/'extensions/generic-plane-fit'


def wait(app, window):
    deadline = time.monotonic()+30
    while window._task_thread is not None or window._pending_sigma_reanalysis:
        assert time.monotonic()<deadline
        app.processEvents()
        time.sleep(.005)
    app.processEvents()


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    local = tmp_path/'app-data'
    shutil.copytree(EXTENSION, local/'SurfaceRxyZxyAnalyzer/module_extensions/generic-plane-fit')
    monkeypatch.setenv('LOCALAPPDATA', str(local))
    app = QApplication.instance() or QApplication([])
    window = SurfaceAnalyzerPro(settings=QSettings(str(tmp_path/'app.ini'), QSettings.Format.IniFormat))
    window._workflow_notice = lambda *args: None
    window.resize(1530, 960)
    window.show()
    app.processEvents()
    module = next(m for m in window._extension_modules if m.key=='generic-plane-fit')
    yield app, window, module
    wait(app, window)
    window.close()
    window.deleteLater()
    app.processEvents()


def add_points(app, window, module, tmp_path, name, xyz, kind='平面'):
    path = tmp_path/(name+'.csv')
    np.savetxt(path, xyz, delimiter=',', header='X (mm),Y (mm),Z (mm)', comments='')
    window.module_buttons[0].click()
    assert window.load_path(path)
    wait(app, window)
    window.module_buttons[-1].click()
    module.name.setText(name)
    module.kind.setCurrentText(kind)
    module.add.click()
    wait(app, window)
    assert name in module.records, module.note.text()


def select(module, names):
    module.table.clearSelection()
    for row in range(module.table.rowCount()):
        if module.table.item(row,0).text() in names:
            for col in range(module.table.columnCount()):
                module.table.item(row,col).setSelected(True)


def capture(app, window, name):
    destination = os.environ.get('FEATURE_QA_SCREENSHOTS')
    if destination:
        root = Path(destination)
        root.mkdir(parents=True, exist_ok=True)
        app.processEvents()
        assert window.grab().save(str(root/name))


def test_multiple_features_two_mirrors_units_exports_and_invalidation(workspace, tmp_path):
    import csv
    import json

    app, window, module = workspace
    u,v=np.meshgrid(np.linspace(-1,1,9),np.linspace(-2,2,15))
    u,v=u.ravel(),v.ravel()
    for name, xyz in [
        ('Mirror A', np.column_stack((u*0+1,u,v))),
        ('Mirror B', np.column_stack((u,u*0+2,v))),
        ('Surface C', np.column_stack((u,v,.01*u+.02*v+.1))),
        ('Surface D', np.column_stack((u,v,.03*u-.01*v+.2)))]:
        add_points(app,window,module,tmp_path,name,xyz)
    module.construct_kind.setCurrentText('两面交线')
    module.operands[0].setCurrentText('Mirror A')
    module.operands[1].setCurrentText('Mirror B')
    module.construct_name.setText('Intersection')
    module.construct_button.click()
    assert len(module.records)==5
    module.table.clearSelection()
    capture(app,window,'features.png')
    module.workflow.setCurrentIndex(1)
    module.sources[0].setCurrentText('Intersection')
    module.sources[1].setCurrentText('Mirror A')
    module.apply.click()
    np.testing.assert_allclose(module.frame['basis'],np.eye(3))
    np.testing.assert_allclose(module.frame['origin'],[0,0,0])
    capture(app,window,'alignment.png')
    select(module,{'Surface C','Surface D'})
    module.workflow.setCurrentIndex(2)
    capture(app,window,'angles-urad.png')
    module.workflow.setCurrentIndex(3)
    module.convert.click()
    wait(app,window)
    assert set(module.converted)=={'Surface C','Surface D'}
    converted=module.converted['Surface C']
    np.testing.assert_allclose(converted['angles'],np.degrees(np.arctan([.02,-.01])),atol=1e-9)
    np.testing.assert_allclose(converted['minimum'],[-1,-2,.05])
    np.testing.assert_allclose(converted['maximum'],[1,2,.15])
    capture(app,window,'converted.png')
    for unit, factor in [('°',1),('mrad',np.pi/180*1000),('µrad',np.pi/180*1e6)]:
        module.unit.setCurrentText(unit)
        assert float(module.results.item(0,1).text())==pytest.approx(converted['angles'][0]*factor,rel=1e-5)
        report=tmp_path/('report-'+str(factor)+'.html')
        with patch.object(type(module.host),'save_path',return_value=str(report)):
            module.export_report()
            wait(app,window)
        assert report.exists() and unit in report.read_text(encoding='utf-8')
    csv_path=tmp_path/'points.csv'
    with patch.object(type(module.host),'save_path',return_value=str(csv_path)):
        module.export_csv()
        wait(app,window)
    with csv_path.open(encoding='utf-8-sig') as stream:
        rows=list(csv.reader(stream))
    assert len(rows)==271 and {r[0] for r in rows[1:]}=={'Surface C','Surface D'}
    json_path=tmp_path/'features.json'
    with patch.object(type(module.host),'save_path',return_value=str(json_path)):
        module.export_result()
        wait(app,window)
    saved=json.loads(json_path.read_text(encoding='utf-8'))
    assert len(saved['features'])==5 and saved['frame']['sources']==['Intersection','Mirror A']
    for view in range(5):
        module.view.setCurrentIndex(view)
        app.processEvents()
    module.axes[0].setCurrentText('-Z')
    assert module.frame is None and not module.converted


def test_processed_selection_sphere_circle_and_failed_feature_preservation(workspace,tmp_path):
    app,window,module=workspace
    u,v=np.meshgrid(np.arange(12.),np.arange(12.))
    xyz=np.column_stack((u.ravel(),v.ravel(),(.01*u+.02*v).ravel()))
    add_points(app,window,module,tmp_path,'Original',xyz)
    window.cb_filter.setCurrentIndex(1)
    wait(app,window)
    window.manual_mask[0]=False
    window.update_analysis()
    wait(app,window)
    module.name.setText('Processed')
    module.add.click()
    wait(app,window)
    record=module.records['Processed']['snapshot']
    assert record['filter']['mode_index']==1 and 0 not in record['point_indices']
    assert record['import_info']['selection_processed']
    np.testing.assert_allclose(record['xyz'][:,2],window._analysis_z_full[window.active_idx])
    window.cb_filter.setCurrentIndex(0)
    wait(app,window)
    rng=np.random.default_rng(4)
    cloud=rng.normal(size=(200,3))
    cloud/=np.linalg.norm(cloud,axis=1)[:,None]
    add_points(app,window,module,tmp_path,'Sphere',2*cloud+[1,2,3],'球')
    np.testing.assert_allclose(module.records['Sphere']['geometry'].point,[1,2,3],atol=1e-8)
    t=np.arange(100)*2*np.pi/100
    circle=np.column_stack((np.cos(t),np.sin(t),np.zeros(100)))+[4,5,6]
    add_points(app,window,module,tmp_path,'Circle',circle,'圆')
    np.testing.assert_allclose(module.records['Circle']['geometry'].point,[4,5,6],atol=1e-8)
    count=len(module.records)
    module.name.setText('Circle')
    module.add.click()
    assert len(module.records)==count and '名称已使用' in module.note.text()


@pytest.mark.parametrize('step,removed', [
    (0, {'A'}),
    (1, {'A'}),
    (2, {'A', 'B'}),
    (3, {'A', 'B', 'AB'}),
])
def test_remove_selected_refreshes_references_before_render(workspace, tmp_path, step, removed):
    app, window, module = workspace
    x,y=np.meshgrid(np.arange(3.),np.arange(3.))
    xyz=np.column_stack((x.ravel(),y.ravel(),np.zeros(x.size)))
    for name, offset in [('A',0),('B',1)]:
        add_points(app,window,module,tmp_path,name,xyz+[offset,0,.1*offset])
    module.construct_kind.setCurrentText('两点连线')
    module.operands[0].setCurrentText('A')
    module.operands[1].setCurrentText('B')
    module.construct_name.setText('AB')
    module.construct_button.click()
    line=module.records['AB']['geometry'].direction.copy()
    module.sources[0].setCurrentText('A')
    module.origin.setCurrentText('B')
    module.apply.click()
    assert module.frame
    select(module, {'B'})
    module.workflow.setCurrentIndex(3)
    module.convert.click()
    wait(app,window)
    assert module.converted
    select(module,removed)
    module.workflow.setCurrentIndex(step)
    # Direct invocation reproduces Python errors without aborting the Qt test process.
    module.remove_selected()
    app.processEvents()
    assert set(module.records)=={'A','B','AB'}-removed
    assert module.table.rowCount()==len(module.records)
    assert module.frame is None and not module.converted
    assert not module.selected()
    assert module.workflow.currentIndex()==step
    for combo in (*module.sources,module.origin,*module.operands):
        assert not removed.intersection(combo.itemData(i) for i in range(combo.count()))
    if 'AB' not in removed:
        np.testing.assert_array_equal(module.records['AB']['geometry'].direction,line)
    # The real button path must safely handle an empty selection and remove the remainder.
    module.remove.click()
    select(module,set(module.records))
    module.remove.click()
    app.processEvents()
    assert not module.records and module.table.rowCount()==0
    assert not module.preview.isEnabled() and not module.report.isEnabled()
    add_points(app,window,module,tmp_path,'A',xyz)
    assert set(module.records)=={'A'}
