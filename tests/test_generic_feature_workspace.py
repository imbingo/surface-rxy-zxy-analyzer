"""Exercise named-feature workflows through the real host and export entry points."""
import os
import shutil
import time
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import numpy as np
import pytest
from PyQt6.QtCore import QSettings, Qt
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
    from matplotlib import rcParams
    rcParams['font.sans-serif'] = ['Microsoft YaHei', 'Noto Sans CJK JP', 'DejaVu Sans']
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
    module.workflow.setCurrentIndex(2)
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
    assert set(saved['features'])=={'Surface C','Surface D'} and saved['frame']['sources']==['Intersection','Mirror A']
    for view in range(5):
        module.view.setCurrentIndex(view)
        app.processEvents()
    module.axes[0].setCurrentText('-Z')
    assert module.frame and module.converted and module.draft_frame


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
    (2, {'A', 'B', 'AB'}),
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
    module.workflow.setCurrentIndex(2)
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
    assert module.frame and set(module.converted)==({"B"}-removed)
    assert not module.selected()
    assert module.workflow.currentIndex()==step
    for combo in (*module.sources,module.origin,*module.operands):
        for i in range(combo.count()):
            if combo.itemData(i) in removed:
                assert "来源已移除" in combo.itemText(i)
    if 'AB' not in removed:
        np.testing.assert_array_equal(module.records['AB']['geometry'].direction,line)
    # The delete shortcut must safely handle an empty selection and remove the remainder.
    module.remove_selected()
    module.table.selectAll()
    module.remove_selected()
    app.processEvents()
    assert not module.records and module.table.rowCount()==0
    assert not module.preview.isEnabled() and not module.export_actions()[2][2]
    add_points(app,window,module,tmp_path,'A',xyz)
    assert set(module.records)=={'A'}


def test_residual_colorbar_per_feature_quality_line_and_report(workspace,tmp_path):
    import json
    app,window,module=workspace
    u,v=np.meshgrid(np.linspace(-2,2,45),np.linspace(-2,2,40))
    for index, (name,scale) in enumerate([('镜面 A',.0005),('镜面 B',.002)]):
        xyz=np.column_stack((scale*np.sin(u.ravel()*3)*np.cos(v.ravel()*2),u.ravel(),v.ravel()))+[index*.8,0,0]
        add_points(app,window,module,tmp_path,name,xyz)
        record=module.records[name]
        fit=record['quality']
        reference=(record['snapshot']['xyz']-record['geometry'].point)@record['geometry'].direction
        assert fit['pv_mm']==pytest.approx(np.ptp(reference))
        assert fit['rms_mm']==pytest.approx(np.sqrt(np.mean(reference**2)))
    select(module,{'镜面 A','镜面 B'})
    module.workflow.setCurrentIndex(2)
    module.color_mode.setCurrentIndex(2)
    assert module.colorbar is not None
    expected=max(max(abs(module.records[n]['quality'][k]) for k in ('minimum_mm','maximum_mm'))
                 for n in module.records)*1000
    assert module.color_norm.vmin==pytest.approx(-expected)
    assert module.color_norm.vmax==pytest.approx(expected)
    for payload in module._display_payloads:
        feature=payload['record']['geometry']
        reference=(payload['points']-feature.point)@feature.direction
        np.testing.assert_allclose(payload['values'],reference*1000)
    assert module.results.columnCount()==12
    assert float(module.results.item(0,4).text())==pytest.approx(module.records['镜面 A']['quality']['pv_mm']*1000,rel=1e-5)
    capture(app,window,'residual-multiple.png')
    select(module,{'镜面 A'})
    capture(app,window,'residual-vertical.png')
    for view in range(5):
        module.view.setCurrentIndex(view)
        app.processEvents()
    for color in (0,1,2,0,2,1,0,2):
        module.color_mode.setCurrentIndex(color)
        assert len(module.figure.axes)==3
    module.view.setCurrentIndex(0)
    t=np.linspace(-5,5,200)
    line=np.column_stack((t,.002*np.sin(t),.001*np.cos(t)))
    add_points(app,window,module,tmp_path,'直线',line,'直线')
    assert module.records['直线']['quality']['rms_mm']>0
    assert module.records['直线']['quality']['minimum_mm']>=0
    assert module.records['直线']['quality']['input_count']==200
    for row in range(module.table.rowCount()-1):
        module.table.item(row,0).setCheckState(Qt.CheckState.Unchecked)
    assert module.colorbar.ax.get_ylabel()=='正交距离 (µm)'
    capture(app,window,'line-quality.png')
    # Outlier rejection changes the saved points and its quality denominator together.
    x,y=np.meshgrid(np.arange(12.),np.arange(12.))
    xyz=np.column_stack((x.ravel(),y.ravel(),(.001*x+.002*y).ravel()))
    xyz[0,2]+=.5
    module.reject.setChecked(True)
    add_points(app,window,module,tmp_path,'剔除面',xyz)
    filtered=module.records['剔除面']
    assert filtered['quality']['input_count']==144
    assert filtered['quality']['retained_count']==len(filtered['snapshot']['xyz'])==143
    assert filtered['quality']['rejected_count']==1
    assert len(filtered['snapshot']['reader_index_labels'])==143
    assert len(filtered['snapshot']['fit_rejection']['rejected_point_indices'])==1
    capture(app,window,'rejected-quality.png')
    module.reject.setChecked(False)
    add_points(app,window,module,tmp_path,'三点面',np.array([[0.,0,0],[1.,0,0],[0.,1,0]]))
    assert module.records['三点面']['quality']['warnings']
    assert '恰好三个点' in module.results.item(0,7).text()
    capture(app,window,'quality-warning.png')
    module.origin.setCurrentIndex(module.origin.findData('custom'))
    for control,value in zip(module.origin_inputs,(2.,3.,4.)):
        control.setValue(value)
    module.apply.click()
    select(module,{'剔除面'})
    module.workflow.setCurrentIndex(2)
    module.convert.click()
    wait(app,window)
    select(module,{'剔除面','直线'})
    module.color_mode.setCurrentIndex(1)
    line_payload=next(p for p in module._display_payloads if p['name']=='直线')
    expected=(module.records['直线']['geometry'].preview-module.frame['origin'])@module.frame['basis'].T
    np.testing.assert_allclose(line_payload['points'],expected)
    assert 'Z′' in module.colorbar.ax.get_ylabel()
    select(module,{'剔除面'})
    report=tmp_path/'quality-report.html'
    with patch.object(type(module.host),'save_path',return_value=str(report)):
        module.export_report()
        wait(app,window)
    text=report.read_text(encoding='utf-8')
    assert '残差 PV' in text and '质量警告' in text and '拟合前点数：144' in text and '拟合后点数：143' in text
    select(module,{'直线'})
    saved=tmp_path/'quality.json'
    with patch.object(type(module.host),'save_path',return_value=str(saved)):
        module.export_result()
        wait(app,window)
    data=json.loads(saved.read_text(encoding='utf-8'))
    assert data['features']['直线']['quality']['definition']=='到拟合直线的非负三维正交距离'
    # Empty selections and deletion must also remove the colorbar safely.
    for i in range(module.table.rowCount()):
        module.table.item(i,0).setCheckState(Qt.CheckState.Checked)
    select(module,set(module.records))
    module.remove_selected()
    assert not module.records and module.colorbar is None


def test_sampled_matrix_uses_full_file_for_pv_counts_and_color_range(workspace,tmp_path):
    from copy import deepcopy
    app,window,module=workspace
    x,y=np.meshgrid(np.arange(3.),np.arange(3.))
    seed=np.column_stack((x.ravel(),y.ravel(),np.zeros(x.size)))
    add_points(app,window,module,tmp_path,'Seed',seed)
    snapshot=deepcopy(module.records['Seed']['snapshot'])
    matrix=np.zeros((80,90))
    matrix[73,81]=.003
    matrix[11,31]=-.002
    path=tmp_path/'full-matrix.csv'
    np.savetxt(path,matrix,delimiter=',')
    snapshot['source_path']=str(path)
    snapshot['import_info'].update(sampled=True,height_matrix=True,selection_processed=False,
        matrix_rows=80,matrix_cols=90,matrix_data_start_row=1,
        matrix_pitch_x_um=100.,matrix_pitch_y_um=100.,matrix_z_unit='mm')
    snapshot['import_info'].pop('source_sha256',None)
    snapshot['transform_pipeline']=()
    module.name.setText('Full matrix')
    with patch.object(type(module.host),'current_height_matrix_selection_snapshot',return_value=snapshot):
        module.add.click()
        wait(app,window)
    record=module.records['Full matrix']
    quality=record['quality']
    assert quality['input_count']==quality['retained_count']==matrix.size
    assert record['scope']=='全量原文件'
    row,col=np.indices(matrix.shape)
    points=np.column_stack((col.ravel()*.1,7.9-row.ravel()*.1,matrix.ravel()))
    residual=(points-record['geometry'].point)@record['geometry'].direction
    assert quality['pv_mm']==pytest.approx(np.ptp(residual))
    assert quality['rms_mm']==pytest.approx(np.sqrt(np.mean(residual**2)),rel=1e-6)
    assert record['full_quality']['source']['included_points']==matrix.size
    module.workflow.setCurrentIndex(2)
    module.color_mode.setCurrentIndex(2)
    expected=max(abs(quality['minimum_mm']),abs(quality['maximum_mm']))*1000
    assert module.color_norm.vmax==pytest.approx(expected)
    assert int(module.results.item(0,5).text().replace(',',''))==matrix.size


@pytest.mark.parametrize('primary,secondary', [('X','Y'),('Y','Z'),('Z','X')])
def test_coordinate_points_build_all_axes_and_convert(workspace,tmp_path,primary,secondary):
    import json
    app,window,module=workspace
    window.module_buttons[-1].click()
    for name,point in [('P1',[10.,20.,30.]),('P2',[20.,20.,30.]),('P3',[10.,40.,30.])]:
        module.add_coordinate_point(name,point)
    module.construct_kind.setCurrentText('三点平面')
    for c,n in zip(module.operands,['P1','P2','P3']): c.setCurrentText(n)
    module.construct_name.setText('三点基准面');module.construct_button.click()
    module.construct_kind.setCurrentText('两点连线')
    for c,n in zip(module.operands,['P1','P2']): c.setCurrentText(n)
    module.construct_name.setText('两点定向');module.construct_button.click()
    module.sources[0].setCurrentText('三点基准面')
    module.sources[1].setCurrentText('两点定向')
    module.axes[0].setCurrentText('+'+primary)
    module.axes[1].setCurrentText('+'+secondary)
    module.origin.setCurrentText('P1');module.apply.click()
    assert module.frame is not None
    frame=dict(module.frame)
    np.testing.assert_allclose(frame['basis']['XYZ'.index(primary)],[0,0,1])
    np.testing.assert_allclose(frame['basis']@frame['basis'].T,np.eye(3))
    assert np.linalg.det(frame['basis'])==pytest.approx(1)
    module.add_coordinate_point('Local',[1.,2.,3.],frame)
    np.testing.assert_allclose(module.records['Local']['geometry'].point,[1.,2.,3.]@frame['basis']+frame['origin'])
    assert module.records['Local']['quality'] is None
    select(module,{'Local'});module.convert_selected();wait(app,window)
    np.testing.assert_allclose(module.converted['Local']['points'],[[1,2,3]])
    path=tmp_path/'point-report.html'
    with patch.object(type(module.host),'save_path',return_value=str(path)):
        module.export_report();wait(app,window)
    assert '手动输入' in path.read_text(encoding='utf-8')
    module.workflow.setCurrentIndex(1)
    capture(app,window,'coordinate-points-'+primary+'.png')
    with pytest.raises(ValueError): module.add_coordinate_point('Local',[0,0,0])
    with pytest.raises(ValueError): module.add_coordinate_point('Invalid',[float('nan'),0,0])


def test_single_point_file_and_main_roi_point_feature(workspace,tmp_path):
    app,window,module=workspace
    add_points(app,window,module,tmp_path,'球心坐标',np.array([[12.,23.,34.]]),'点（已有坐标）')
    record=module.records['球心坐标']
    assert record['geometry'].kind=='点' and record['quality'] is None
    np.testing.assert_allclose(record['geometry'].point,[12,23,34])
    module.kind.setCurrentText('平面');module.name.setText('不能拟合平面');module.add.click();wait(app,window)
    assert '不能拟合平面' not in module.records
    xyz=np.array([[0.,0,0],[1,0,0],[0,1,0],[1,1,0]])
    add_points(app,window,module,tmp_path,'面',xyz)
    window.manual_mask[:]=False;window.manual_mask[2]=True
    window.update_analysis();wait(app,window)
    module.kind.setCurrentText('点（已有坐标）');module.name.setText('选中单点');module.add.click();wait(app,window)
    np.testing.assert_allclose(module.records['选中单点']['geometry'].point,[0,1,0])
    capture(app,window,'single-point.png')
    module.apply.click();assert module.frame is not None
    select(module,{'选中单点'});module.convert_selected();wait(app,window)
    module.preview.click();wait(app,window)
    assert len(window.df_raw)==1
    np.testing.assert_allclose(window.df_raw[['X','Y','Z']].to_numpy(),[[0,1,0]])
    assert window.last_metrics is None


def test_manual_point_dialog_and_excel_single_point(workspace,tmp_path):
    from PyQt6.QtCore import QTimer
    from PyQt6.QtWidgets import QDialog, QDialogButtonBox, QLineEdit, QDoubleSpinBox
    import pandas as pd
    app,window,module=workspace
    window.module_buttons[-1].click()
    module.workflow.setCurrentIndex(0)
    def fill():
        dialog=app.activeModalWidget()
        assert isinstance(dialog,QDialog)
        dialog.findChild(QLineEdit).setText('手输球心')
        for field,value in zip(dialog.findChildren(QDoubleSpinBox),[1.25,-2.5,3.75]):
            field.setValue(value)
        destination=os.environ.get('FEATURE_QA_SCREENSHOTS')
        if destination:
            app.processEvents()
            assert dialog.grab().save(str(Path(destination)/'coordinate-point-dialog.png'))
        dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Ok).click()
    QTimer.singleShot(100,fill)
    module.kind.setCurrentText('理论点（手动输入）');module.add.click()
    np.testing.assert_allclose(module.records['手输球心']['geometry'].point,[1.25,-2.5,3.75])
    path=tmp_path/'single.xlsx'
    pd.DataFrame({'X (mm)':[3.],'Y (mm)':[4.],'Z (mm)':[5.]}).to_excel(path,index=False)
    window.module_buttons[0].click();assert window.load_path(path);wait(app,window)
    window.module_buttons[-1].click()
    module.kind.setCurrentText('点（已有坐标）');module.name.setText('Excel点');module.add.click();wait(app,window)
    np.testing.assert_allclose(module.records['Excel点']['geometry'].point,[3,4,5])


def test_two_point_line_and_empty_roi_snapshot_guards(workspace,tmp_path):
    app,window,module=workspace
    add_points(app,window,module,tmp_path,'两点直线',np.array([[0.,0,0],[1.,2,3]]),'直线')
    assert module.records['两点直线']['quality']['retained_count']==2
    window.manual_mask[:]=False;window.update_analysis();wait(app,window)
    module.kind.setCurrentText('点（已有坐标）');module.name.setText('空选区');module.add.click();wait(app,window)
    assert '空选区' not in module.records
    path=tmp_path/'single-no-header.txt'
    path.write_text('6 7 8\n',encoding='utf-8')
    window.module_buttons[0].click();assert window.load_path(path);wait(app,window)
    assert window.import_info['mapping_required']
    for combo,index in zip((window.cb_x_col,window.cb_y_col,window.cb_z_col),(0,1,2)):
        combo.setCurrentIndex(index)
    for combo in (window.cb_x_unit,window.cb_y_unit,window.cb_z_unit): combo.setCurrentText('mm')
    window.apply_mapping();wait(app,window)
    window.module_buttons[-1].click()
    module.name.setText('无表头点');module.add.click();wait(app,window)
    np.testing.assert_allclose(module.records['无表头点']['geometry'].point,[6,7,8])


def test_frame_origin_and_axes_visible_at_large_offsets_and_after_conversion(workspace,tmp_path):
    app,window,module=workspace
    window.module_buttons[-1].click()
    module.add_coordinate_point('远处测点',[10000.,20000.,30000.])
    module.origin.setCurrentText('指定 XYZ')
    for field,value in zip(module.origin_inputs,[9000.,18000.,27000.]): field.setValue(value)
    module.axes[0].setCurrentText('+X');module.axes[1].setCurrentText('+Y')
    module.apply.click();assert module.frame is not None
    for step in [1,2]:
        module.workflow.setCurrentIndex(step)
        display=module._frame_display
        assert display is not None
        expected_origin=np.zeros(3)
        expected_basis=np.eye(3)
        np.testing.assert_allclose(display['origin'],expected_origin)
        np.testing.assert_allclose(display['basis'],expected_basis,atol=1e-12)
        assert display['length']>1
        labels={t.get_text() for t in module.ax.texts}
        assert {'O′','X′','Y′','Z′'} <= labels
        for axis,get_limits in enumerate((module.ax.get_xlim,module.ax.get_ylim,module.ax.get_zlim)):
            low,high=get_limits()
            coords=np.vstack((display['origin'],display['label_ends']))[:,axis]
            assert low < coords.min() <= coords.max() < high
        for mode in (1,2,3):
            module.view.setCurrentIndex(mode)
            assert 'O′' in {t.get_text() for t in module.projection.texts}
        module.view.setCurrentIndex(0)
        capture(app,window,'coordinate-frame-'+str(step)+'.png')
    module.axes[0].setCurrentText('-X')
    assert module.frame and module._frame_display and module.draft_frame


def test_saved_frame_rows_apply_switch_conversion_and_export(workspace,tmp_path):
    import json
    app,window,module=workspace
    window.module_buttons[-1].click()
    module.add_coordinate_point('测点',[30.,2.,3.])
    for name,x in [('坐标A',10.),('坐标B',20.)]:
        module.origin.setCurrentText('指定 XYZ')
        for field,value in zip(module.origin_inputs,[x,0.,0.]): field.setValue(value)
        module.frame_name.setText(name);module.apply.click()
    assert set(module.frames)=={'坐标A','坐标B'}
    assert module.table.rowCount()==1
    for combo in (*module.sources,module.origin,*module.operands):
        assert not set(module.frames).intersection(combo.itemData(i) for i in range(combo.count()))
    for name,expected in [('坐标A',20.),('坐标B',10.),('坐标A',20.)]:
        select(module,{name,'测点'})
        module.switch_frame(module.frame_picker.findData(name))
        assert module.selected()==['测点']
        assert module.frame['name']==name and name in module.frame_picker.currentText()
        if '测点' not in module.converted:
            module.convert_selected();wait(app,window)
        np.testing.assert_allclose(module.converted['测点']['points'],[[expected,2,3]])
        assert module.converted['测点']['frame']['name']==name
    module.workflow.setCurrentIndex(1)
    capture(app,window,'coordinate-frame-library.png')
    path=tmp_path/'frames.json'
    with patch.object(type(module.host),'save_path',return_value=str(path)):
        module.export_result();wait(app,window)
    payload=json.loads(path.read_text(encoding='utf-8'))
    assert set(payload['saved_frames'])=={'坐标A','坐标B'}
    assert payload['frame']['name']=='坐标A'
    module.switch_frame(module.frame_picker.findData('坐标B'));module.delete_frame()
    module.switch_frame(module.frame_picker.findData('坐标A'))
    assert module.frame['name']=='坐标A' and set(module.frames)=={'坐标A'}
    assert module.converted['测点']['frame']['name']=='坐标A'
    module.delete_frame()
    assert module.frame is None and not module.converted and not module.frames
    assert set(module.records)=={'测点'}


def test_saved_frame_survives_removed_source_and_same_name_update(workspace,tmp_path):
    app,window,module=workspace
    module.add_coordinate_point('球心',[10.,20.,30.])
    module.origin.setCurrentText('球心');module.frame_name.setText('球心建系');module.apply.click()
    select(module,{'球心'});module.remove_selected()
    assert not module.records and set(module.frames)=={'球心建系'}
    module.switch_frame(module.frame_picker.findData('球心建系'))
    np.testing.assert_allclose(module.frame['origin'],[10,20,30])
    assert module.origin.currentData()=='球心'
    module.apply.click()
    assert '原点来源已移除' in module.note.text()
    from PyQt6.QtWidgets import QMessageBox
    module.origin.setCurrentText('机器原点')
    with patch.object(QMessageBox, 'exec'), patch.object(QMessageBox, 'clickedButton', lambda box:box.defaultButton()):
        module.apply.click()
    assert len(module.frames)==2
    np.testing.assert_allclose(module.frames['球心建系']['origin'], [10,20,30])
    np.testing.assert_allclose(module.frame['origin'],np.zeros(3))
    assert not module.export_actions()[0][2]
    with pytest.raises(ValueError): module.add_coordinate_point('球心建系',[0,0,0])
    module.delete_frame()
    assert module.table.rowCount()==0 and module._frame_display is None


def test_actual_single_point_rectangle_roi_and_delete_actions(workspace,tmp_path):
    from types import SimpleNamespace
    app,window,module=workspace
    xyz=np.array([[0.,0,0],[1,0,0],[0,1,0],[1,1,0]])
    add_points(app,window,module,tmp_path,'原始点',xyz)
    window.module_buttons[0].click()
    window.set_delete_selection_mode(show_message=False)
    window.on_select(SimpleNamespace(xdata=-.1,ydata=.9),SimpleNamespace(xdata=.1,ydata=1.1),'XY')
    assert window.temp_selected_mask.sum()==1
    window.set_temp_selection_as_roi();wait(app,window)
    assert len(window.active_idx)==1 and window._point_selection_ready
    assert window.last_metrics is None
    window.module_buttons[-1].click()
    module.name.setText('ROI单点');module.kind.setCurrentText('点（已有坐标）');module.add.click();wait(app,window)
    np.testing.assert_allclose(module.records['ROI单点']['geometry'].point,[0,1,0])
    window.clear_rois();wait(app,window)
    window.on_select(SimpleNamespace(xdata=-.1,ydata=-.1),SimpleNamespace(xdata=1.1,ydata=.1),'XY')
    window.apply_manual_deletion();wait(app,window)
    window.on_select(SimpleNamespace(xdata=.9,ydata=.9),SimpleNamespace(xdata=1.1,ydata=1.1),'XY')
    window.apply_manual_deletion();wait(app,window)
    assert len(window.active_idx)==1 and window._point_selection_ready
    assert len(window.manual_delete_operations)==2
    replay=window._restore_manual_deletions(window._manual_deletion_recipe_dict(),show_message=False)
    window.update_analysis();wait(app,window)
    assert replay['status']=='ok' and window.manual_mask.sum()==1
    with patch('surface_analyzer.mixins.roi.QMessageBox.warning') as warning:
        window.on_select(SimpleNamespace(xdata=-.1,ydata=.9),SimpleNamespace(xdata=.1,ydata=1.1),'XY')
        window.apply_manual_deletion()
    warning.assert_called_once()
    assert len(window.active_idx)==1


def test_zygo_pixel_xy_write_plane_and_cloud(workspace, tmp_path):
    app, w, module = workspace
    path = tmp_path/'surface.xyz'
    width, height = 16, 14
    header = [
        'Zygo XYZ Data File - Format 1',
        '0 3 0 0 "Tue Aug 25 16:59:23 2026"',
        f'0 0 {width} {height} 1 255',
        f'0 0 {width} {height}', '', '', '',
        '0 0 6.328e-07 0.5 1 0 5.067e-5 1787677163',
        '3 2 0 0 0 666666 0 ""',
        '0 0 1 33 0 0 0.1 60.4318 2 50',
        '0 1 100 0 0 0 0 0 0 0', '0 ""', '1 5 0', '#']
    with path.open('w', encoding='utf-8') as stream:
        stream.write('\n'.join(header) + '\n')
        for index in range(width * height):
            stream.write(f'{index % width} {index // width} {index * 1e-4:.4f}\n')
        stream.write('#\n')
    w.input_layout_mode = 'pixel_xy'
    assert w.load_path(path)
    wait(app, w)
    assert w.import_info['input_semantics'] == 'pixel_xy'
    w.module_buttons[-1].click()
    for kind in ('平面', '测点集'):
        module.kind.setCurrentText(kind)
        module.name.setText('Zygo'+kind)
        module.add.click()
        wait(app, w)
        assert 'Zygo'+kind in module.records, module.note.text()
        cloud = module.records['Zygo'+kind]['snapshot']['xyz']
        assert len(cloud) == width*height
        np.testing.assert_allclose(cloud, w.df_raw[['X','Y','Z']].to_numpy()[w.active_idx])


def test_multisurface_frame_switch(workspace, tmp_path):
    app, window, module = workspace
    x, y = np.indices((101, 101)).reshape(2, -1)
    add_points(app, window, module, tmp_path, 'A', np.c_[x, y, .02*x+.03*y])
    layers = module.layers
    original = module.records['A']['snapshot']['xyz'].copy()
    basis = np.array([[0, 1, 0], [-.8, 0, .6], [.6, 0, .8]])
    frame = dict(name='F', origin=[0, 0, 0], basis=basis)
    layers.bind(module.records, ['A'], frame)
    frame['origin'] = [3, 4, 5]
    layers.bind(module.records, ['A'], frame)
    deadline = time.monotonic()+15
    while layers.pending:
        assert time.monotonic()<deadline
        app.processEvents()
        time.sleep(.01)
    expected = (original-frame['origin']) @ basis.T
    np.testing.assert_allclose(layers.items['A']['preview'], expected)
    assert 'F' in layers.coordinate_label.text()
    layers.bind(module.records, ['A'])
    np.testing.assert_array_equal(layers.items['A']['preview'], original)


def test_old_trial_cannot_override_vig(tmp_path, monkeypatch):
    import json
    import sys
    import surface_analyzer.module_extensions as me
    root = tmp_path/'installed'
    monkeypatch.setattr(me, 'module_extension_root', lambda: root)
    monkeypatch.setattr(sys, 'frozen', True, raising=False)
    monkeypatch.setattr(sys, 'executable', str(tmp_path/'app.exe'))
    for base in (root, tmp_path/'trial_modules'):
        folder = base/'vig-image'
        folder.mkdir(parents=True)
        (folder/'__init__.py').touch()
        (folder/'extension.json').write_text(json.dumps(dict(
            id='vig-image', name='VIG', version='1.0.0', api_version=me.API_VERSION,
            minimum_app_version='V5.0.0', entrypoint='__init__.py')))
    entry, = me.ModuleExtensionRegistry().entries()
    assert entry['path'] == root/'vig-image' and entry['status'] == 'ready'
    (root/'vig-image'/'extension.json').unlink()
    assert not me.ModuleExtensionRegistry().entries()


def test_visibility_targets_frame_draft_and_measurement_reset(workspace):
    from PyQt6.QtTest import QTest
    app, window, module = workspace
    window.module_buttons[-1].click()
    window.setMinimumSize(900, 480)  # simulate host geometry on a 960 x 600 logical screen
    window.resize(960, 600)
    for i in range(3):
        module.add_coordinate_point(f'P{i}', [i, i*i, 1.])
    module.apply.click()
    frame = module.frame
    module.table.selectAll()
    hidden = module.table.item(1, 0)
    hidden.setCheckState(Qt.CheckState.Unchecked)
    assert set(module.selected()) == {'P0', 'P2'}
    module.table.clearSelection()
    module.table.setFocus()
    QTest.keyClick(module.table, Qt.Key.Key_A, Qt.KeyboardModifier.ControlModifier)
    assert set(module.selected()) == {'P0','P1','P2'}
    def click(row, modifiers):
        pos = module.table.visualItemRect(module.table.item(row, 1)).center()
        QTest.mouseClick(module.table.viewport(), Qt.MouseButton.LeftButton, modifiers, pos)
    click(0, Qt.KeyboardModifier.ControlModifier)
    assert set(module.selected()) == {'P1','P2'}
    click(2, Qt.KeyboardModifier.ShiftModifier)
    assert not module.selected()
    click(2, Qt.KeyboardModifier.ShiftModifier)
    click(1, Qt.KeyboardModifier.ControlModifier)
    click(0, Qt.KeyboardModifier.NoModifier)
    assert set(module.workflow_recipe()['targets']) == {'P0', 'P2'}
    module.workflow.setCurrentIndex(1)
    module.origin.setCurrentText('P1')
    assert module.draft_frame and module.frame is frame
    module.discard.click()
    assert module.draft_frame is None
    module.workflow.setCurrentIndex(2)
    module.convert.click()
    wait(app, window)
    assert set(module.converted) == {'P0', 'P2'}
    module.table.clearSelection()
    assert not any(enabled for _, _, enabled in module.export_actions())
    with pytest.raises(ValueError, match='选择'):
        module.workflow_recipe()
    module.machine.click()
    assert not module.frame and not module.converted
    module.view.setCurrentIndex(5)
    layers = module.layers
    assert module.step_area.isHidden()
    assert module.color_title.isHidden()
    layers.section.setCurrentIndex(6)
    for reset in ('button', 'reentry'):
        layers.gain.setCurrentIndex(2)
        layers.gap.setValue(5)
        layers.color.setCurrentIndex(0)
        layers.height_mode.setCurrentIndex(1)
        if reset == 'button':
            layers.reset_measurement()
        else:
            module.view.setCurrentIndex(0)
            module.view.setCurrentIndex(5)
        assert layers.gain.currentIndex() == layers.gap.value() == layers.height_mode.currentIndex() == 0
        assert layers.color.currentText() == '坐标高度' and not layers.settings
    module.construct_kind.setCurrentText("三点平面")
    for tab in range(3):
        module.workflow.setCurrentIndex(tab)
        app.processEvents()
        assert module.step_area.isVisible()
        assert module.step_area.horizontalScrollBar().maximum() == 0
    assert module.color_title.isVisible()
    buttons = (module.convert, module.preview, module.math_button)
    centers = [button.geometry().center().y() for button in buttons]
    assert max(centers) - min(centers) <= 1
    assert all(button.toolTip() for button in buttons)
    assert module.step_area.height() < 185
    assert window.height() == 600
    assert module.step_area.geometry().bottom() < module.view.geometry().top()


def test_send_from_main_twice_keeps_host_and_generates_names(workspace, tmp_path):
    app, window, module = workspace
    file = tmp_path/'样件01.csv'
    np.savetxt(file, [[0,0,0],[0,1,0],[1,0,1],[1,1,1]], delimiter=',',
               header='X (mm),Y (mm),Z (mm)', comments='')
    window.module_buttons[0].click()
    assert window.load_path(file)
    wait(app, window)
    for name in ('样件01', '样件01_2'):
        menu = window._build_selection_context_menu()
        send = next(action.menu() for action in menu.actions() if '通用三维拟合' in action.text())
        next(action for action in send.actions() if action.text() == '平面').trigger()
        wait(app, window)
        assert window.tabs.currentIndex() == 0
        assert name in module.records, module.note.text()
        assert module.frame is None
        assert 'RMS' in module.quick_quality.text()
    assert '样件01' in module.summary.text()


def test_row_management_and_late_layer_draw(workspace):
    from PyQt6.QtWidgets import QMenu, QInputDialog, QLabel, QMessageBox
    from PyQt6.QtTest import QTest
    from surface_analyzer.generic_fit.workflow import apply_frame
    app, window, m = workspace
    window.module_buttons[-1].click()
    window.setMinimumSize(900, 480)
    window.resize(960, 600)
    for i in range(3):
        m.add_coordinate_point(f'P{i}', [i, 0., 0.])
    m.origin.setCurrentText('P1')
    m.apply.click()
    m.table.selectAll()
    m.convert.click()
    wait(app, window)
    m.table.item(1, 0).setCheckState(Qt.CheckState.Unchecked)
    pos = m.table.visualItemRect(m.table.item(1, 0)).center()
    QTest.mouseClick(m.table.viewport(), Qt.MouseButton.RightButton, pos=pos)
    with patch.object(QMenu, 'exec', lambda menu, *_: menu.actions()[0]), \
            patch.object(QInputDialog, 'getText', return_value=('参考点', True)):
        m.feature_menu(pos)
    assert m.hidden == {'参考点'}
    assert m.frame['definition']['origin_key'] == '参考点'
    assert set(m.selected()) == {'P0', 'P2'}
    assert set(m.converted) == {'P0', '参考点', 'P2'}
    assert set(m.workflow_recipe()['targets']) == {'P0', 'P2'}
    with patch.object(QMenu, 'exec', lambda menu, *_: menu.actions()[1]):
        m.feature_menu(pos)
    assert not m.hidden and '参考点' not in m.records and '参考点' not in m.converted
    assert set(m.selected()) == {'P0', 'P2'}
    m.add_coordinate_point('参考点', [0, 0, 0])
    assert m.selected() == ['参考点']
    with patch.object(QMessageBox, 'exec'), patch.object(QMessageBox, 'clickedButton', lambda box: box.defaultButton()):
        m.apply.click()
        m.apply.click()
    assert m.frame['name'] == '工件坐标系 2'
    with patch.object(QMessageBox, 'exec', side_effect=AssertionError), pytest.raises(ValueError, match='已存在'):
        apply_frame(m, m.frame)
    m.view.setCurrentIndex(5)
    assert m.layers.scale.isVisible()
    for index in (0, 1):
        m.view.setCurrentIndex(index)
        m.layers.draw()
        assert not m.layers.scale.isVisible()
    m.view.setCurrentIndex(0)
    m.workflow.setCurrentIndex(2)
    app.processEvents()
    title = window.findChild(QLabel, 'appTitle')
    badge = window.findChild(QLabel, 'verPill')
    assert title.width() >= title.fontMetrics().horizontalAdvance(title.text())
    assert title.geometry().right() < badge.geometry().left()
    assert all(axis.labelpad >= 0 for axis in (m.ax.xaxis, m.ax.yaxis, m.ax.zaxis))


def test_wheel_camera_zoom_and_projection(workspace):
    from types import SimpleNamespace
    from PyQt6.QtTest import QTest
    app, window, m = workspace
    window.module_buttons[3].click()
    m.add_coordinate_point('A',[1,2,3])
    up,down = SimpleNamespace(button='up'),SimpleNamespace(button='down')
    for width,height,initial in [(1366,768,1.),(960,600,.82)]:
        window.resize(width,height)
        QTest.qWait(100)
        m.reset_view()
        box = m.ax.get_box_aspect().copy()
        limits = m.ax.get_w_lims()
        m.scroll_plot(up)
        np.testing.assert_allclose(m.ax.get_box_aspect(),box/.85)
        np.testing.assert_allclose(m.ax.get_w_lims(),limits)
        m.render()
        np.testing.assert_allclose(m.ax.get_box_aspect(),box/.85)
        for _ in range(25):
            m.scroll_plot(up)
        assert m._3d_zoom==8
        for _ in range(35):
            m.scroll_plot(down)
        assert m._3d_zoom==.15
        m.reset_view()
        assert m._3d_zoom==initial
        np.testing.assert_allclose(m.ax.get_box_aspect(),box)
    m.view.setCurrentIndex(1)
    span=np.ptp(m.projection.get_xlim())
    m.scroll_plot(up)
    np.testing.assert_allclose(np.ptp(m.projection.get_xlim()),span*.85)
    assert m._3d_zoom==.82
