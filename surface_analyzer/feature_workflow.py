"""Recipe validation and isolated replay through the real desktop/extension code."""
from pathlib import Path
from copy import deepcopy
import math
import threading

TYPE = 'SurfaceAnalyzerFeatureWorkflowRecipe'


def validate(data):
    from .recipe_library import validate_recipe
    if data.get('schema_version') != 1:
        raise ValueError('不支持该三维拟合流程版本。')
    roles, features = data.get('roles'), data.get('features')
    if not isinstance(roles,dict) or not isinstance(features,list) or not features:
        raise ValueError('流程必须包含输入角色和特征定义。')
    def finite(value):
        if isinstance(value,float) and not math.isfinite(value): raise ValueError('流程包含无效数值。')
        if isinstance(value,dict):
            for v in value.values(): finite(v)
        elif isinstance(value,list):
            for v in value: finite(v)
    finite(data)
    for role, entry in roles.items():
        if not isinstance(role,str) or not role or not isinstance(entry,dict): raise ValueError('输入角色无效。')
        single=entry.get('single_recipe',{})
        if single.get('recipe_type') != 'SurfaceRxyZxyAnalyzerRecipe': raise ValueError('输入角色缺少单层参数。')
        validate_recipe(single)
    names=set()
    for feature in features:
        if not isinstance(feature,dict) or not isinstance(feature.get('name'),str) or not feature['name'] or feature['name'] in names:
            raise ValueError('特征名称缺失或重复。')
        mode=feature.get('mode')
        if mode=='construct':
            if feature.get('kind') not in ('两点连线','两面交线','三点平面','两点中点','方向角平分（和）','方向角平分（差）','两面中面（和）','两面中面（差）','方向投影到平面','三中心拟合线'): raise ValueError('未知构造类型。')
            operands=feature.get('operands',[])
            if not isinstance(operands,list) or len(operands)!=(3 if feature['kind'] in ('三点平面','三中心拟合线') else 2) or len(set(operands))!=len(operands) or any(n not in names for n in operands):
                raise ValueError('构造特征的依赖缺失、重复或顺序错误。')
        elif mode=='measured':
            if feature.get('role') not in roles: raise ValueError('测量特征输入角色缺失。')
            if feature.get('kind') not in ('平面','直线','圆','球','点','点（已有坐标）','测点集'): raise ValueError('未知拟合类型。')
        elif mode=='theoretical':
            xyz=feature.get('xyz_mm')
            if not isinstance(xyz,list) or len(xyz)!=3 or not all(isinstance(v,(int,float)) for v in xyz): raise ValueError('理论点坐标无效。')
        else: raise ValueError('未知特征定义。')
        names.add(feature['name'])
    frame=data.get('frame',{});definition=frame.get('definition',{})
    sources=definition.get('source_keys',[])
    if len(sources)!=2 or any(k not in (0,1,2) and k not in names for k in sources): raise ValueError('坐标轴来源无效。')
    axes=frame.get('axes',[])
    if len(axes)!=2 or any(v not in ('+X','-X','+Y','-Y','+Z','-Z') for v in axes) or axes[0][-1]==axes[1][-1]: raise ValueError('坐标轴定义无效。')
    key=definition.get('origin_key')
    if key not in ('machine','custom','per_axis') and key not in names: raise ValueError('原点来源无效。')
    custom=definition.get('custom_origin')
    if not isinstance(custom,list) or len(custom)!=3 or not all(isinstance(v,(int,float)) for v in custom): raise ValueError('原点坐标无效。')
    keys=definition.get('axis_origins',['machine']*3)
    if len(keys)!=3 or any(k!='machine' and k not in names for k in keys): raise ValueError('分轴原点来源无效。')
    targets=data.get('targets')
    measured={f['name'] for f in features if f['mode']!='construct'}
    if not isinstance(targets,list) or not targets or any(n not in measured for n in targets): raise ValueError('待转换特征无效。')
    from .generic_fit.engine import ANGLE_MODES
    if data.get('angle_mode', ANGLE_MODES[0]) not in ANGLE_MODES: raise ValueError('角度定义无效。')
    if data.get('angle_unit') not in ('°','mrad','µrad'): raise ValueError('角度单位无效。')
    return data


def execute(recipe, files, output, report):
    """Runs in a disposable process; Qt and numerical stalls cannot freeze the host."""
    from PyQt6.QtWidgets import QApplication
    from PyQt6.QtCore import QSettings
    from .app import SurfaceAnalyzerPro
    from .composite_runner import save_snapshot,plain
    from .recipe_library import atomic_json
    from .workers import sha256_file
    validate(recipe)
    output=Path(output)
    app=QApplication.instance() or QApplication([])
    class Workspace(SurfaceAnalyzerPro):
        def _workflow_notice(self,level,title,text):
            if level=='critical': raise ValueError(f'{title}: {text}')
        def _show_status(self,text,timeout=0): report(stage,str(text))
    stage=0
    w=Workspace(settings=QSettings(str(output/'workspace.ini'),QSettings.Format.IniFormat))
    w._automation_mode=True
    module=next((m for m in w._extension_modules if m.key=='generic-plane-fit'),None)
    if module is None or not hasattr(module,'workflow_recipe'):
        w.close()
        raise ValueError('请安装本次更新的通用三维拟合拓展包后运行流程。')
    import importlib
    helpers=importlib.import_module(module.__class__.__module__.rsplit('.',1)[0]+'.workflow')
    class SynchronousHost:
        def __getattr__(self,name): return getattr(original,name)
        def run_task(self,name,fn,on_success,on_error=None,on_cancel=None):
            report(stage,name)
            value=fn(lambda value,text:report(stage,text),threading.Event())
            on_success(value)
        def save_path(self,*args): return str(output/('report.html' if '报告' in args[0] else 'points.csv'))
    original=module.host;module.host=SynchronousHost()
    hashes={}
    try:
        for i,feature in enumerate(recipe['features']):
            stage=int(65*i/len(recipe['features']))
            name=feature['name'];report(stage,'重建特征：'+name)
            if feature['mode']=='measured':
                role=feature['role'];source=Path(files[role]).resolve()
                before=sha256_file(source)
                w.apply_recipe(deepcopy(recipe['roles'][role]['single_recipe']),remap_current_data=False,show_message=False)
                if not w.load_path(source): raise ValueError(name+'：导入或处理失败。')
                replay=getattr(w,'_last_deletion_replay',{'status':'empty'})
                if replay['status'] not in ('empty','ok','pending'):
                    raise ValueError(name+'：原删点规则无法匹配本次输入，请重新确认删点后保存流程。')
                module.name.setText(name)
                module.kind.setCurrentText('点（已有坐标）' if feature['kind']=='点' else feature['kind'])
                module.reject.setChecked(feature.get('reject',False))
                module.add_current()
                if sha256_file(source)!=before: raise ValueError(name+'：处理期间源文件已变化。')
                hashes[role]=dict(path=str(source),sha256=before)
            elif feature['mode']=='theoretical': module.add_coordinate_point(name,feature['xyz_mm'])
            else:
                geometry=importlib.import_module(module.__class__.__module__.rsplit('.',1)[0]+'.alignment').constructed(feature['kind'],[module.records[n]['geometry'] for n in feature['operands']])
                module.records[name]=dict(geometry=geometry,snapshot=None,fit=None,scope='构造特征',operands=feature['operands'])
                module.refresh()
            if name not in module.records: raise ValueError(name+'：'+module.note.text())
        stage=70;report(stage,'重新建立工件坐标系')
        helpers.apply_frame(module,recipe['frame'])
        module.angle_mode.setCurrentText(recipe.get('angle_mode', '投影倾角'))
        module.unit.setCurrentText(recipe['angle_unit'])
        helpers.select(module,recipe['targets'])
        stage=75;module.convert_selected()
        if set(module.converted)!=set(recipe['targets']): raise ValueError('坐标转换未完成。')
        stage=85;module.export_report()
        stage=90;module.export_csv()
        records={}
        for name,r in module.records.items():
            g=r['geometry']
            records[name]={k:v for k,v in r.items() if k not in ('geometry','fit')}
            records[name]['geometry']=dict(kind=g.kind,frame_id=g.frame_id,point=g.point,direction=g.direction,preview=g.preview)
        converted={name:{k:v for k,v in r.items() if k!='files'} for name,r in module.converted.items()}
        # Full matrix results retain a durable CSV for subsequent manual exports.
        for i,(name,r) in enumerate(module.converted.items()):
            if r['files']:
                import shutil
                destination=output/f'full_{i:03d}';destination.mkdir()
                shutil.copy2(Path(r['files'].name)/'转换测点.csv',destination/'转换测点.csv')
                converted[name]['full_csv_folder']=str(destination)
        save_snapshot(output,dict(angle_mode=module.angle_mode.currentText(), records=records,frame=module.frame,converted=converted))
        for role,entry in hashes.items():
            if sha256_file(entry['path'])!=entry['sha256']: raise ValueError(role+'：运行期间源文件已变化，结果无效。')
        atomic_json(output/'recipe.json',recipe)
        metadata=dict(status='success',inputs=hashes,outputs=dict(report=str(output/'report.html'),points=str(output/'points.csv')),
                      coordinate_policy=recipe.get('coordinate_policy'),note=recipe.get('note'))
        atomic_json(output/'run.json',plain(metadata));report(100,'三维流程完成，报告与测点已输出')
        return metadata
    finally:
        from .qt_worker_lifecycle import dispose_analysis_windows
        dispose_analysis_windows([w])
