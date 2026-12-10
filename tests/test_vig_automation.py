import shutil
import zipfile
import os
from pathlib import Path
from threading import Event

os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import numpy as np
import pandas as pd
import pytest

from surface_analyzer.vig_automation import checkpoint, group_path, read_state, candidates, KEYWORDS
from surface_analyzer.file_workspace import fingerprint, read_group
from surface_analyzer.composite_recipe import supported_suffixes


def sample(path,z):
    x,y = np.meshgrid(np.arange(6.)*.1,np.arange(5.)*.1)
    pd.DataFrame({'X (mm)':x.ravel(),'Y (mm)':y.ravel(),'Z (mm)':z+0*x.ravel()}).to_csv(path,index=False)
    return path,fingerprint(path)


def test_multiday_stage_checkpoints(tmp_path,monkeypatch):
    install=tmp_path/'local'/'SurfaceRxyZxyAnalyzer'/'module_extensions'/'vig-image'
    extension = Path(os.environ.get('VIG_QA_EXTENSION', Path(__file__).resolve().parents[1]/'extensions'/'vig-image'))
    shutil.copytree(extension,install)
    if executable := os.environ.get('VIG_QA_FROZEN_WORKER'):
        from types import SimpleNamespace
        from surface_analyzer import composite_runner
        monkeypatch.setattr(composite_runner,'sys',SimpleNamespace(frozen=True,executable=executable))
    monkeypatch.setenv('LOCALAPPDATA',str(tmp_path/'local'))
    folder=tmp_path/'A017'
    folder.mkdir()
    plans={'gap2':None,'gap3':None}
    reader={'input':{},'units':{'z_unit':'mm','x_unit':'mm','y_unit':'mm'},'large_file':{}}
    selected={k:sample(folder/(KEYWORDS[k]+'.csv'),v) for k,v in [('mid',.15),('low',.15),('two',.48)]}
    config={'electrodes':{'mid':{'mode':'fixed','value_um':150.},'low':{'mode':'fixed','value_um':150.},
                          'up':{'mode':'file'}},'calculation':{'tolerance_mm':.01}}
    def run(stage):
        checkpoint(folder,selected,plans,reader,config,stage,lambda *a:None,Event())
    run('gap2')
    target=group_path(folder)
    entries,i=read_group(target,supported_suffixes())
    assert entries[i].role=='gap2'
    np.testing.assert_allclose(pd.read_csv(entries[i].path).Z,.18)
    assert len(entries)==4
    with zipfile.ZipFile(target) as archive:
        assert sum(name.startswith('reports/') for name in archive.namelist()) == 4
        assert 'summary.csv' in archive.namelist()
    # Next shift has only the two new files. Previously confirmed sources come from the archive.
    for p,_ in selected.values(): p.unlink()
    selected=dict.fromkeys(selected)
    selected.update(three=sample(folder/'3层束区.csv',.67),up=sample(folder/'up束区.csv',.15))
    run('gap3')
    assert set(read_state(target)['done'])=={'gap2','gap3'}
    entries,i=read_group(target,supported_suffixes())
    np.testing.assert_allclose(pd.read_csv(entries[i].path).Z,.04)
    selected=dict.fromkeys(selected)
    run('vig')
    entries,i=read_group(target,supported_suffixes())
    assert entries[i].role=='vig' and len(entries)==8
    with zipfile.ZipFile(target) as archive:
        reports = [name for name in archive.namelist() if name.startswith('reports/')]
        assert len(reports) == 9
        assert any(name.startswith('reports/vig/') and name.endswith('_专属报告.png') for name in reports)
        for report in reports:
            with archive.open(report) as image:
                assert image.read(8) == b'\x89PNG\r\n\x1a\n'
    assert np.isfinite(pd.read_csv(entries[i].path).Z).all()
    assert entries[i].result['metadata']['config']==config
    selected['two']=sample(folder/'2层束区_复测.csv',.49)
    run('gap2')
    assert set(read_state(target)['done'])=={'gap2'}
    historic,=list((target.parent/'历史版本').glob('*.zip'))
    assert set(read_state(historic)['done'])=={'gap2','gap3','vig'}
    assert len(candidates(folder,KEYWORDS)['two'])==1


def test_recipe_recompute_and_unmatched_xy(tmp_path):
    from surface_analyzer.composite_recipe import build_composite
    folder=tmp_path/'A018'
    folder.mkdir()
    paths={k:sample(folder/(KEYWORDS[k]+'.csv'),v) for k,v in [('two',.5),('mid',.15),('low',.17)]}
    reader={'input':{},'units':{'z_unit':'mm'},'large_file':{}}
    plans={'gap2':None,'gap3':None}
    def run():
        checkpoint(folder,paths,plans,reader,None,'gap2',lambda *a:None,Event(),gap_tolerance_mm=0.0004)
    run()
    target=group_path(folder)
    entries,i=read_group(target,supported_suffixes())
    recipe=build_composite('thickness',entries[i].result['metadata']['inputs'],'两层专用',
                           include_base2=True,registration={'mode':'fixed','tolerance_mm':.01,
                           'offsets':{'base1':[0.,0.],'base2':[0.,0.]}},export={'csv':False,'report':False})
    plans['gap2']=recipe
    paths=dict.fromkeys(paths)
    run()
    entries,i=read_group(target,supported_suffixes())
    np.testing.assert_allclose(pd.read_csv(entries[i].path).Z,.18)
    assert entries[i].result['metadata']['recipe']['name']=='两层专用'
    plans['gap2']=None
    shifted=folder/'mid_复测.csv'
    sample(shifted,.15)
    df=pd.read_csv(shifted)
    df = df.iloc[1:]
    df.to_csv(shifted,index=False)
    paths['mid']=(shifted,fingerprint(shifted))
    run()
    saved = read_state(target)['done']['gap2']
    assert (saved['matched_points'], saved['stack_points']) == (29, 30)
    entries, i = read_group(target, supported_suffixes())
    np.testing.assert_allclose(pd.read_csv(entries[i].path).Z, np.full(29, .18))
    assert len(list((target.parent/'历史版本').glob('*.zip')))==2


def test_dialog_stop_resume_conflict_and_complete(tmp_path,monkeypatch):
    """Exercise actual Qt controls and watch/worker transitions across two sessions."""
    from PyQt6.QtCore import QSettings
    from PyQt6.QtTest import QTest
    from PyQt6.QtWidgets import QApplication,QInputDialog
    from time import monotonic
    from surface_analyzer.app import SurfaceAnalyzerPro
    from surface_analyzer.vig_automation_dialog import VigAutomationDialog

    extension = Path(__file__).resolve().parents[1]/'extensions'/'vig-image'
    local = tmp_path/'local'
    shutil.copytree(extension,local/'SurfaceRxyZxyAnalyzer'/'module_extensions'/'vig-image')
    monkeypatch.setenv('LOCALAPPDATA',str(local))
    app = QApplication.instance() or QApplication([])
    w = SurfaceAnalyzerPro(settings=QSettings(str(tmp_path/'w.ini'),QSettings.Format.IniFormat))
    root = tmp_path/'测量数据'
    root.mkdir()
    folder = root/'A017'
    d = VigAutomationDialog(w)
    def wait(until):
        deadline=monotonic()+170
        while not until() and monotonic()<deadline:
            QTest.qWait(100)
        assert until(),d.notice.text()
    def shot(name):
        if where:=os.environ.get('VIG_QA_SCREENSHOTS'):
            out=Path(where)
            out.mkdir(parents=True,exist_ok=True)
            assert d.grab().save(str(out/(name+'.png')))
    try:
        d.show()
        for selector in d.recipes.values():
            assert selector.currentText() == '直接相减'
            assert selector.findData('saved') == -1
        assert d.gap_tolerance.value()==pytest.approx(500.0)
        d.gap_tolerance.setValue(.6)
        d.watch_mode.setChecked(True)
        d.root.setText(str(root))
        d.code.setText('A017')
        d.start.click()
        assert '等待物料目录' in d.notice.text()
        folder.mkdir()
        for k,z in [('mid',.15),('low',.15),('two',.48)]:
            sample(folder/(KEYWORDS[k]+'.csv'),z)
        wait(lambda:d.view.isEnabled() and '可结束' in d.notice.text())
        shot('01-two-layer-saved')
        d.start.click()
        d.close()
        d = VigAutomationDialog(w)
        d.show()
        assert d.gap_tolerance.value()==pytest.approx(.6)
        sample(folder/'3层束区.csv',.67)
        (folder/'初测').mkdir()
        (folder/'次日'/'复测').mkdir(parents=True)
        sample(folder/'分析结果'/'mid_结果.csv',.9)
        sample(folder/'初测'/'up束区.csv',.15)
        sample(folder/'次日'/'复测'/'up束区.csv',.149)
        d.start.click()
        wait(lambda:d.table.cellWidget(2,1) is not None and not d.busy)
        shot('02-retest-choice')
        monkeypatch.setattr(QInputDialog,'getItem',lambda *a:('次日/复测/up束区.csv',True))
        d.table.cellWidget(2,1).click()
        wait(lambda:'本件已完成' in d.notice.text())
        shot('03-group-complete')
        assert not d.timer.isActive()
        state=read_state(group_path(folder))
        assert state['sources']['up']['relative']=='次日/复测/up束区.csv'
        assert state['gap_tolerances_mm']==pytest.approx({'gap2':.0006,'gap3':.0006})
        assert state['done']['gap3']['mean_mm']==pytest.approx(.041)
    finally:
        d.close()
        w.close()


def test_progress_keeps_failure_stage_and_reason():
    from PyQt6.QtWidgets import QApplication
    from surface_analyzer.vig_automation_dialog import StageProgress

    app = QApplication.instance() or QApplication([])
    dialog = StageProgress(None, '两层膜厚', lambda: None)
    try:
        dialog.report(78, '正在拟合膜厚结果并计算指标')
        dialog.finish('进程退出，错误 1', True)
        assert '失败阶段：正在拟合膜厚结果并计算指标' in dialog.log.toPlainText()
        assert '进程退出，错误 1' in dialog.log.toPlainText()
        assert dialog.button.text() == '关闭'
        assert not dialog.clock.isActive()
    finally:
        dialog.close()
        app.processEvents()


def test_four_layer_uses_independent_fits_on_different_grids(tmp_path):
    folder = tmp_path / 'A019'
    folder.mkdir()
    expected_inputs = {
        'four': (21., -15., 8, 5),
        'three': (8., -6., 6, 4),
        'sheet4': (3., 2., 5, 3),
    }
    selected = {}
    for index, (role, (rx, ry, nx, ny)) in enumerate(expected_inputs.items()):
        x, y = np.meshgrid(index * 10 + np.arange(nx) * .113,
                           index * 20 + np.arange(ny) * .073)
        z = .7 + np.tan(rx / 1e6) * y - np.tan(ry / 1e6) * x
        path = folder / (KEYWORDS[role] + '.csv')
        pd.DataFrame({'X (mm)': x.ravel(), 'Y (mm)': y.ravel(),
                      'Z (mm)': z.ravel()}).to_csv(path, index=False)
        selected[role] = path, fingerprint(path)
    reader = {'input': {}, 'units': {'z_unit': 'mm'}, 'large_file': {}}
    checkpoint(folder, selected, {}, reader, None, 'gap4', lambda *args: None, Event())
    target = group_path(folder)
    state = read_state(target)
    result = state['done']['gap4']
    assert KEYWORDS['sheet4'] == 'MSD 束区'
    assert result['angles'] == pytest.approx({'rx_urad': 10., 'ry_urad': -11.}, abs=1e-6)
    for role, (_, _, nx, ny) in expected_inputs.items():
        assert result['fits'][role]['points'] == nx * ny
    with zipfile.ZipFile(target) as archive:
        with archive.open('四层膜厚 RxRy·束区内.csv') as report:
            table = pd.read_csv(report)
        assert list(table.rx_urad) == pytest.approx([21, 8, 3, 10], abs=1e-6)
        assert list(table.ry_urad) == pytest.approx([-15, -6, 2, -11], abs=1e-6)
        assert sum(name.startswith('reports/') for name in archive.namelist()) == 3
        with archive.open('summary.csv') as summary:
            metrics = pd.read_csv(summary)
        assert len(metrics) == 4
        angular = metrics.iloc[-1]
        assert angular['文件'] == '四层膜厚 Rx/Ry·束区内'
        assert angular['Rx (µrad)'] == pytest.approx(10., abs=1e-6)
        assert angular['Ry (µrad)'] == pytest.approx(-11., abs=1e-6)
        assert pd.isna(angular['Mean Z (mm)'])
    entries, _ = read_group(target, supported_suffixes())
    assert {entry.role for entry in entries} == set(expected_inputs)



def test_regions_preserve_distinct_results(tmp_path):
    folder = tmp_path / 'A020'
    folder.mkdir()
    values = {'two_pre': .48, 'three_pre': .67, 'up_pre': .15}
    selected = {}
    for offset, (role, value) in enumerate(values.items(), start=1):
        path, _ = sample(folder / (KEYWORDS[role] + '.csv'), value)
        shifted = pd.read_csv(path)
        shifted['X (mm)'] += offset * 5
        shifted['Y (mm)'] -= offset * 10
        shifted.to_csv(path, index=False)
        selected[role] = path, fingerprint(path)
    reader = {'input': {}, 'units': {'z_unit': 'mm'}, 'large_file': {}}
    def run(stage):
        checkpoint(folder, selected, {}, reader, None, stage, lambda *args: None, Event(),
                   zero_xy=True)

    run('gap3_pre')
    target = group_path(folder)
    old = read_state(target)['done']['gap3_pre']
    assert old['mean_mm'] == pytest.approx(.04)
    assert old['dependencies'] == ['three_pre', 'two_pre', 'up_pre']
    selected = dict.fromkeys(selected)
    selected['two'] = sample(folder / (KEYWORDS['two'] + '.csv'), .49)
    selected['three'] = sample(folder / (KEYWORDS['three'] + '.csv'), .675)
    selected['up'] = sample(folder / (KEYWORDS['up'] + '.csv'), .15)
    run('gap3')
    result = read_state(target)['done']
    assert result['gap3_pre']['mean_mm'] == pytest.approx(.04)
    assert result['gap3']['mean_mm'] == pytest.approx(.035)
    assert result['gap3_pre']['dependencies'] == ['three_pre', 'two_pre', 'up_pre']
    with zipfile.ZipFile(target) as archive:
        assert 'registration/gap3_pre/snapshot.npz' in archive.namelist()
        assert 'registration/snapshot.npz' in archive.namelist()
        summary = pd.read_csv(archive.open('summary.csv'))
        assert {'三层膜厚·束区外.csv', '三层膜厚·束区内.csv'} <= set(summary['文件'])


def test_curing_reference_and_effective_origin():
    from surface_analyzer.vig_automation import changed_stages, stage_dependencies, zero_effective_xy

    from surface_analyzer.vig_automation import matches_role
    assert stage_dependencies('gap3_pre') == ('three_pre', 'two_pre', 'up_pre')
    assert stage_dependencies('vig_pre') == ('three_pre', 'two_pre', 'up_pre')
    assert stage_dependencies('gap4_pre') == ('four_pre', 'three_pre', 'sheet4_pre')
    assert matches_role('3层非束区固化前', 'three_pre', KEYWORDS['three_pre'])
    assert not matches_role('3层非束区固化后', 'three_pre', KEYWORDS['three_pre'])
    assert not matches_role('3层束区外固化前', 'three', KEYWORDS['three'])
    state = {'done': {'gap3_pre': {'correspondence_version':1}}, 'plans': {}, 'gap_tolerances_mm': {'gap3_pre': .0004}}
    assert not changed_stages(state, {'two'}, {}, .0004, None, False, {})
    raw = {'x': np.array([5., 3.]), 'y': np.array([-1., 2.]), 'z': np.array([7., 8.])}
    shifted = dict(raw)
    zero_effective_xy(shifted)
    np.testing.assert_equal(shifted['x'], [1., -1.])
    np.testing.assert_equal(shifted['y'], [-1.5, 1.5])
    np.testing.assert_equal(shifted['z'], raw['z'])
    assert shifted['xy_zero_offset_mm'] == [4., .5]
