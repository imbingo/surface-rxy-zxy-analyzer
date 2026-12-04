"""Source reports must replay each role's actual processing, not the global reader."""
import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from copy import deepcopy
from pathlib import Path
from threading import Event
import zipfile
import json
import numpy as np
import pandas as pd
import pytest
from PyQt6.QtCore import QSettings,QEvent
from PyQt6.QtWidgets import QApplication
from surface_analyzer.app import SurfaceAnalyzerPro
from surface_analyzer.composite_recipe import build_composite,supported_suffixes
from surface_analyzer.file_workspace import fingerprint,read_group
from surface_analyzer.vig_automation import checkpoint,group_path,KEYWORDS,read_state,reports_current,report_recipe_bindings,STATE


def test_individual_reports_use_role_units_roi_pose_and_filter(tmp_path):
    app=QApplication.instance() or QApplication([])
    w=SurfaceAnalyzerPro(settings=QSettings(str(tmp_path/'settings.ini'),QSettings.Format.IniFormat))
    try:
        single=w._current_recipe_dict()
        single['column_mapping']=dict(x_col='X',y_col='Y',z_col='Z')
        single['units']=dict(x_unit='µm',y_unit='µm',z_unit='µm')
        single['input'].update(layout_mode='point_table',encoding='utf-8-sig',pitch_source='auto')
        single['large_file']['auto_sample']=False
        single['transform_pipeline']=['ORIGIN(0,0)','ROT180']
        single['filter'].update(mode_index=4,gaussian_sigma_mm=.6)
        single['roi']=dict(enabled=True,shapes=[dict(type='rect',view='XY',cx=0.,cy=0.,width=3.,height=3.,enabled=True)])
        single['manual_deletion']['operations']=[]
        recipe=build_composite('thickness',{r:dict(single_recipe=deepcopy(single)) for r in ('stack','base1','base2')},
            '各角色微米与ROI',include_base2=True,
            registration=dict(mode='none',tolerance_mm=.01,offsets={'base1':[0.,0.],'base2':[0.,0.]}),
            export=dict(csv=True,report=True),app_version=w.APP_VERSION)
        folder=tmp_path/'A017';folder.mkdir()
        x,y=np.meshgrid(np.arange(6.)*1000,np.arange(5.)*1000)
        selected={}
        for role,height in [('two',480.),('mid',150.),('low',150.)]:
            path=folder/(KEYWORDS[role]+'.csv')
            pd.DataFrame(dict(X=x.ravel(),Y=y.ravel(),Z=height+.001*x.ravel()+.002*y.ravel())).to_csv(path,index=False)
            selected[role]=(path,fingerprint(path))
        reader=dict(input=dict(layout_mode='point_table',encoding='utf-8-sig'),units=dict(x_unit='mm',y_unit='mm',z_unit='mm'),large_file={})
        checkpoint(folder,selected,{'gap2':recipe},reader,None,'gap2',lambda *_:None,Event())
        target=group_path(folder)
        with zipfile.ZipFile(target) as archive:
            summary=pd.read_csv(archive.open('summary.csv'))
        entries,_=read_group(target,supported_suffixes())
        by_role={e.role:e for e in entries}
        for role,expected in [('two',.4865),('mid',.1565),('low',.1565)]:
            row=summary.loc[summary['文件']==by_role[role].path.name].iloc[0]
            assert row['Mean Z (mm)']==pytest.approx(expected)
            assert row['有效点数']==12
            saved=by_role[role].recipe
            assert saved['units']['z_unit']=='µm'
            assert saved['transform_pipeline']==single['transform_pipeline']
            assert saved['filter']['mode_index']==4 and saved['roi']['enabled']

        # Recreate a pre-fix archive: raw reports used global mm settings and
        # no stage source snapshots had been saved. Re-scanning repairs reports.
        with zipfile.ZipFile(target) as archive:
            members={name:archive.read(name) for name in archive.namelist()}
        legacy=json.loads(members[STATE])
        legacy.pop('source_report_version',None)
        legacy['done']['gap2'].pop('source_recipes',None)
        members[STATE]=json.dumps(legacy,ensure_ascii=False).encode('utf-8')
        manifest=json.loads(members['workspace.json'])
        for entry in manifest['files']:
            if entry.get('role') in selected:
                entry['recipe']['units']=reader['units']
                entry['recipe']['roi']=dict(enabled=False,shapes=[])
        members['workspace.json']=json.dumps(manifest,ensure_ascii=False).encode('utf-8')
        with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as archive:
            for name,data in members.items(): archive.writestr(name,data)
        assert not reports_current(read_state(target))
        checkpoint(folder,dict.fromkeys(selected),{'gap2':recipe},reader,None,None,lambda *_:None,Event())
        assert reports_current(read_state(target))
        assert list((target.parent/'历史版本').glob('*.zip'))
        with zipfile.ZipFile(target) as archive:
            repaired=pd.read_csv(archive.open('summary.csv'))
        row=repaired.loc[repaired['文件']==by_role['two'].path.name].iloc[0]
        assert row['Mean Z (mm)']==pytest.approx(.4865) and row['有效点数']==12
        # One source can legitimately use different processing in another stage.
        alternate=deepcopy(single)
        alternate['roi']['shapes'][0].update(width=6.,height=6.)
        state=read_state(target)
        state['done']['gap3']=dict(source_recipes={'two':alternate})
        bindings,variants=report_recipe_bindings(by_role,state,{'gap2':recipe}, {})
        assert bindings['two']['stage']=='gap3'
        assert any(v['role']=='two' and v['stage']=='gap2' for v in variants)
        from surface_analyzer.composite_runner import process_group
        report_output=tmp_path/'variant-reports';report_output.mkdir()
        rendered=process_group(dict(stage='reports',entries=[dict(path=str(by_role['two'].path),recipe=alternate,reader=reader,result=None)],
            variants=[dict(stage='gap2',path=str(by_role['two'].path),recipe=single,reader=reader)]),{},report_output,
            lambda *_:None,Event(),worker='vig_automation')
        assert any(name.startswith('reports/by-stage/gap2/') for name,_ in rendered['attachments'])
        regular=pd.read_csv(report_output/'summary.csv')
        variant=pd.read_csv(report_output/'stage-reports/gap2/summary.csv')
        assert regular['有效点数'].iloc[0]==30 and variant['有效点数'].iloc[0]==12
    finally:
        w.close();app.processEvents();w.deleteLater()
        app.sendPostedEvents(None,QEvent.Type.DeferredDelete);app.processEvents()
