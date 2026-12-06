"""Stage checkpoints for one material. The portable workspace is the commit boundary."""
from copy import deepcopy
import csv
from dataclasses import replace
from pathlib import Path, PureWindowsPath
import json
import os
import shutil
import tempfile
import threading
import uuid
import zipfile

import numpy as np
import pandas as pd

from .composite_recipe import supported_suffixes, validate_composite
from .composite_runner import execute_group, load_snapshot, plain, save_snapshot
from .file_workspace import WorkspaceFile, fingerprint, read_group, result_details, write_group
from .workers import sha256_file

ROLE_LABELS = dict(mid='mid', low='low', up='up', two='两层总成',
                   three='三层总成', four='四层总成', sheet4='MSD')
ROLE_KEYWORDS = dict(mid='mid', low='low', up='up', two='2层', three='3层', four='4层', sheet4='MSD')
KEYWORDS = {role + suffix: word + region
            for suffix, region in (('', '束区'), ('_pre', '非束区'))
            for role, word in ROLE_KEYWORDS.items()}
BASE_STAGES = {'gap2': ('two', 'mid', 'low'), 'gap3': ('three', 'two', 'up')}
STAGES = {stage + suffix: tuple(role + suffix for role in roles)
          for suffix in ('', '_pre') for stage, roles in BASE_STAGES.items()}
VIG_STAGES = {'vig': 'gap3', 'vig_pre': 'gap3_pre'}
THREE_STAGES = tuple(VIG_STAGES.values())
ANGLE_STAGES = {'gap4': ('four', 'three', 'sheet4'),
                'gap4_pre': ('four_pre', 'three_pre', 'sheet4_pre')}
ANGLE_ROLES = tuple(role for roles in ANGLE_STAGES.values() for role in roles)
LABELS = {key + suffix: label + '·' + region
          for suffix, region in (('', '束区内'), ('_pre', '束区外'))
          for key, label in {**ROLE_LABELS, 'gap2': '两层膜厚', 'gap3': '三层膜厚',
                             'vig': 'VIG像面', 'gap4': '四层膜厚 Rx/Ry'}.items()}
STATE = 'vig-automation.json'
CACHE = ('snapshot.json', 'snapshot.npz')
DEFAULT_GAP_TOLERANCE_UM = 0.4
SOURCE_REPORT_VERSION = 2


def stage_dependencies(stage):
    if stage in ANGLE_STAGES:
        return ANGLE_STAGES[stage]
    return STAGES[VIG_STAGES.get(stage, stage)]


def reports_current(state):
    return bool(state.get('reports_included') and
                state.get('source_report_version',0)>=SOURCE_REPORT_VERSION)


def report_recipe_bindings(entries,state,plans,angle_recipes):
    """Bind raw reports to actual role processing; preserve differing stage views."""
    from .composite_recipe import validate_single_snapshot
    contexts={}
    for stage,info in state.get('done',{}).items():
        if stage not in (*STAGES,*ANGLE_STAGES):
            continue
        deps=stage_dependencies(stage)
        effective=info.get('source_recipes',{})
        plan=plans.get(stage,state.get('plans',{}).get(stage))
        for slot,role in zip(('stack','base1','base2'),deps):
            single=effective.get(role)
            if single is None and stage in STAGES and plan:
                single=plan['roles'][slot]
                if info.get('zero_xy'):
                    single=centered_recipe(single)
            elif single is None and stage in ANGLE_STAGES:
                single=info.get('angle_recipes',angle_recipes).get(role)
            if single is None and role in entries:
                single=entries[role].recipe
                if single and info.get('zero_xy'):
                    single=centered_recipe(single)
            if single is not None and role in entries:
                validate_single_snapshot(single)
                contexts.setdefault(role,[]).append(dict(stage=stage,recipe=deepcopy(single)))
    def signature(recipe):
        keys=('input','column_mapping','units','transform_pipeline','filter','large_file','roi','display')
        processing={key:recipe.get(key) for key in keys}
        deletion=recipe.get('manual_deletion',{})
        if deletion.get('operations'):
            processing['manual_deletion']=deletion
        return json.dumps(plain(processing),sort_keys=True,ensure_ascii=False)
    latest={role:variants[-1] for role,variants in contexts.items()}
    extra=[]
    for role,variants in contexts.items():
        seen={signature(variants[-1]['recipe'])}
        for variant in variants[:-1]:
            key=signature(variant['recipe'])
            if key not in seen:
                seen.add(key)
                extra.append(dict(role=role,**variant))
    return latest,extra


def changed_stages(state, changed, plans, tolerance, config, zero_xy, angle_recipes):
    dirty = set()
    for stage, info in state['done'].items():
        if stage not in (*STAGES, *VIG_STAGES, *ANGLE_STAGES):
            continue
        deps = stage_dependencies(stage)
        if changed.intersection(deps) or tuple(info.get('dependencies', stage_dependencies(stage))) != deps:
            dirty.add(stage)
        if stage in STAGES and (gap_plan_changed(state, stage, plans.get(stage), tolerance)
                                or info.get('zero_xy', False) != zero_xy
                                or (zero_xy and info.get('xy_origin_method') != 'scan_bbox_center')):
            dirty.add(stage)
        if stage in ANGLE_STAGES and info.get('angle_recipes', {}) != {r: angle_recipes[r] for r in deps if r in angle_recipes}:
            dirty.add(stage)
        if stage in VIG_STAGES and config is not None and info.get('vig_config', state.get('vig_config')) != config:
            dirty.add(stage)
    dirty.update(stage for stage, gap in VIG_STAGES.items() if gap in dirty and stage in state['done'])
    return dirty


def zero_effective_xy(record):
    x = record['x']
    y = record['y']
    center_x = float(x.min()/2 + x.max()/2)
    center_y = float(y.min()/2 + y.max()/2)
    record['x'] = x-center_x
    record['y'] = y-center_y
    record['xy_zero_offset_mm'] = [center_x, center_y]


def centered_recipe(recipe):
    recipe = deepcopy(recipe)
    pipeline = recipe.setdefault('transform_pipeline', [])
    if 'ORIGIN(0,0)' not in pipeline:
        pipeline.append('ORIGIN(0,0)')
    return recipe


def cache_member(stage, name):
    return f'registration/{name}' if stage == 'gap3' else f'registration/{stage}/{name}'


def gap_plan_changed(state, stage, recipe, tolerance_mm):
    return (recipe != state['plans'].get(stage) or
            (recipe is None and tolerance_mm != state.get('gap_tolerances_mm', {}).get(stage, .001)) or
            (stage in THREE_STAGES and state['done'].get(stage,{}).get('correspondence_version')!=1))


def material_folder(root, code):
    if (not code or code in ('.', '..') or code.endswith(('.', ' ')) or
            PureWindowsPath(code).is_reserved() or any(c in '<>:"/\\|?*' or ord(c) < 32 for c in code)):
        raise ValueError('物料编码须为一个有效的目录名。')
    return Path(root) / code


def group_path(folder):
    return folder / '分析结果' / (folder.name + '_工作组.zip')


def read_state(target):
    if not target.exists():
        return {'version': 1, 'sources': {}, 'done': {}, 'plans': {}}
    try:
        with zipfile.ZipFile(target) as archive:
            data = json.loads(archive.read(STATE))
        if data['version'] != 1 or not all(isinstance(data[k], dict) for k in ('sources','done','plans')):
            raise ValueError('自动化状态格式无效。')
        return data
    except (KeyError, zipfile.BadZipFile) as exc:
        raise ValueError('同名工作组缺少有效的 VIG自动化记录，请核对文件。') from exc


def keyword_terms(keyword):
    """Whitespace separates required literal terms; order/case are irrelevant."""
    return frozenset(keyword.casefold().split())


def matches_role(stem, role, keyword):
    outside = role.endswith('_pre')
    if outside and '固化后' in stem:
        return False
    if not outside and ('非束区' in stem or '束区外' in stem or '固化前' in stem):
        return False
    terms = keyword_terms(keyword)
    name = stem.casefold()
    return bool(terms) and all(term in name for term in terms)


def candidates(folder, keywords):
    paths = {role: [] for role in keywords}
    if folder.is_dir():
        suffixes = supported_suffixes()
        def scan_error(error):
            raise error

        for root, dirs, files in os.walk(folder, onerror=scan_error):
            directory = Path(root)
            dirs[:] = sorted(d for d in dirs if directory/d != group_path(folder).parent
                             and (directory/d).resolve() == (directory.resolve()/d))
            for name in sorted(files):
                path = directory/name
                if (path.suffix.lower() not in suffixes or path.is_symlink() or not path.is_file()):
                    continue
                for role, keyword in keywords.items():
                    if matches_role(path.stem, role, keyword):
                        paths[role].append(path)
    return paths


def thickness_recipe(recipe):
    validate_composite(recipe)
    if recipe['module'] != 'thickness' or not recipe['include_base2']:
        raise ValueError('请选择包含堆叠总成和两个单片的膜厚组合 Recipe。')
    return recipe


def result_reader():
    return {'input': {'layout_mode': 'point_table', 'delimiter': ',', 'encoding': 'utf-8',
                      'x_col_index': 1, 'y_col_index': 2, 'z_col_index': 3,
                      **{a+'_unit_override':'mm' for a in 'xyz'}},
            'units': {a+'_unit':'mm' for a in 'xyz'},
            'large_file': {'auto_sample':False, 'mode':'full'}}


def execute_stage(job, files, output, progress):
    """Run in the existing isolated Qt worker process (also in frozen builds)."""
    from PyQt6.QtCore import QSettings
    from PyQt6.QtWidgets import QApplication
    from .app import SurfaceAnalyzerPro

    app = QApplication.instance() or QApplication([])
    stage = job['stage']
    recipe = job.get('recipe')
    class Workspace(SurfaceAnalyzerPro):
        def _workflow_notice(self, level, title, text):
            raise ValueError(f'{title}：{text}')

    def window(name):
        w = Workspace(settings=QSettings(str(output / (name+'.ini')), QSettings.Format.IniFormat))
        w._automation_mode = True
        return w

    if stage == 'reports':
        owner = window(stage)
        try:
            entries = [WorkspaceFile(Path(item['path']), recipe=item['recipe'],
                                     reader=item['reader'], result=item['result'])
                       for item in job['entries']]
            updated, attachments = owner._render_workspace_attachments(
                entries, output, True, True, report_progress=progress)
            variants={}
            for item in job.get('variants',[]):
                variants.setdefault(item['stage'],[]).append(WorkspaceFile(
                    Path(item['path']),recipe=item['recipe'],reader=item['reader']))
            for context,items in variants.items():
                variant_output=output/'stage-reports'/context
                variant_output.mkdir(parents=True)
                _,extra=owner._render_workspace_attachments(items,variant_output,True,True,
                                                          report_progress=progress)
                for name,path in extra:
                    archive_name=(f'reports/by-stage/{context}/'+Path(name).name
                                  if name.startswith('reports/') else f'summary-by-stage/{context}.csv')
                    attachments.append((archive_name,path))
            payload = {'status': 'success', 'recipes': [entry.recipe for entry in updated],
                       'attachments': [(name,path.relative_to(output).as_posix()) for name,path in attachments]}
            (output/'run.json').write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False),
                                          encoding='utf-8')
        finally:
            owner.close()
        return

    if stage in ANGLE_STAGES:
        fits = {}
        source_recipes = {}
        four, three, msd = ANGLE_STAGES[stage]
        for index, role in enumerate(ANGLE_STAGES[stage]):
            source = files[role]
            progress(index * 30, f'独立拟合 {LABELS[role]} · {Path(source).name}')
            w = window(role)
            try:
                recipe = job['angle_recipes'].get(role)
                w.apply_recipe(recipe or job['readers'][role], remap_current_data=False, show_message=False)
                if recipe is None:
                    w.pending_recipe = None
                if not w.load_path(source) or w.import_info.get('mapping_required'):
                    raise ValueError(f'{LABELS[role]}：文件需要明确的列映射。')
                if recipe is not None:
                    for axis in 'xyz':
                        column = recipe['column_mapping'].get(f'{axis}_col')
                        if column not in w.absolute_raw_df.columns:
                            raise ValueError(f'{LABELS[role]}：Recipe 所需源列 {column!r} 缺失。')
                    replay = getattr(w, '_last_deletion_replay', {})
                    if replay.get('status') not in (None, 'empty', 'ok', 'pending'):
                        raise ValueError(f'{LABELS[role]}：Recipe 手动删除未能重放。')
                record = w._current_gap_record()
                if record['metric_quality'].get('estimated'):
                    raise ValueError(f'{LABELS[role]}：四层膜厚计算需要全量测点。')
                metrics = w.compute_plane_metrics(record['x'], record['y'], record['z'])
                fits[role] = dict(rx_urad=metrics['rx'], ry_urad=metrics['ry'], points=record['n'])
                source_recipes[role]=record['single_recipe']
            finally:
                w.close()
        progress(95, '计算四层膜厚 Rx/Ry 分量差')
        angles = {key: fits[four][key] - fits[three][key] - fits[msd][key]
                  for key in ('rx_urad', 'ry_urad')}
        payload = dict(status='success', angles=angles, fits=fits,source_recipes=plain(source_recipes))
        (output/'run.json').write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False),
                                      encoding='utf-8')
        return

    if stage in VIG_STAGES:
        from importlib import import_module
        w = window(stage)
        try:
            module = w._vig_composite_module()
            engine = import_module('.engine', type(module).__module__.rpartition('.')[0])
            saved = load_snapshot(output)
            if 'correspondence' not in saved or 'records' not in saved:
                raise ValueError('三层膜厚快照缺少点对应关系，请重新运行三层膜厚阶段。')
            inputs = engine.reuse_thickness_inputs(saved['records'], saved['correspondence'])
            config = job['config']
            result = module.compute_snapshot(inputs, config, progress=progress)
            frame = pd.DataFrame({'X':result['x'], 'Y':result['y'], 'Z':np.asarray(result['image'])*.001,
                                  'VIG_up_um': result['vig_up'], 'VIG_low_um': result['vig_low']})
            meta = {key:result.get(key) for key in ('plane','n_errors','errors','stage_counts','input_traces','matching_mode','thickness_reuse','matching_diagnostic')}
            meta.update(config=config, image_unit='mm', coordinate_sign='保留原始 image 符号')
            quality = result.get('metric_quality')
        finally:
            w.close()
    else:
        roles = job['dependencies']
        mapped = dict(zip(('stack','base1','base2'), (files[r] for r in roles)))
        if recipe:
            prepared_recipe = deepcopy(thickness_recipe(recipe))
            if job['zero_xy']:
                prepared_recipe['roles'] = {
                    role: centered_recipe(single) for role, single in prepared_recipe['roles'].items()}
            result, records, registration, warnings = execute_group(
                prepared_recipe, mapped, output, progress, thickness_payload_only=True)
            meta = {'recipe':recipe, 'registration':registration, 'warnings':warnings}
        else:
            records = {}
            for physical_role, (role, source) in zip(roles, mapped.items()):
                progress(5, f'读取 {LABELS[physical_role]} · {Path(source).name}')
                w = window(role)
                try:
                    w.apply_recipe(job['readers'][physical_role], remap_current_data=False, show_message=False)
                    w.pending_recipe = None
                    if not w.load_path(source) or w.import_info.get('mapping_required'):
                        raise ValueError(f'{role}：文件需要明确的列映射。')
                    if job['zero_xy']:
                        # Import's reset_all clears pose operations in direct mode.
                        # Apply the scan-wide origin before taking the layer snapshot.
                        w.transform_pipeline = centered_recipe(
                            {'transform_pipeline': w.transform_pipeline})['transform_pipeline']
                        w.update_analysis()
                    records[role] = w._current_gap_record()
                    if records[role]['metric_quality'].get('estimated'):
                        raise ValueError('直接相减需要全量测点。')
                finally:
                    w.close()
            tolerance = job['gap_tolerance_mm']
            result = Workspace._compute_gap_payload(records['stack'],records['base1'],records['base2'],
                                                    tolerance, progress, threading.Event())
            meta = {'mode':'直接相减', 'tolerance_mm':tolerance}
        if stage in THREE_STAGES:
            progress(95, '保存三层配准快照')
            for record in records.values():
                record.pop('_gap_xy_tree',None)
            save_snapshot(output, dict(records=records, correspondence=result['correspondence']))
        frame = pd.DataFrame({'X':result['x'], 'Y':result['y'], 'Z':result['z'], **result['details']})
        meta['source_recipes']={role:record['single_recipe'] for role,record in zip(roles,records.values())}
        meta.update(metrics=result['plane_metrics'], formula=' − '.join(LABELS[r] for r in roles),
                    inputs=result['input_traces'], matched_points=len(result['z']),
                    stack_points=records['stack']['n'],
                    xy_origin_method='scan_bbox_center' if job['zero_xy'] else 'unchanged',
                    xy_zero_offsets_mm={r: rec['xy_zero_offset_mm'] for r,rec in zip(roles, records.values())
                                        if 'xy_zero_offset_mm' in rec})
        quality = {'estimated':any(r['metric_quality'].get('estimated') for r in records.values())}
    progress(98, f'写入结果 CSV（{len(frame):,} 点）')
    frame.to_csv(output/'points.csv',index=False)
    progress(99, '整理结果追溯信息')
    details = result_details(quality, plain(meta))
    (output/'run.json').write_text(json.dumps({'status':'success','details':details},ensure_ascii=False),
                                  encoding='utf-8')


def checkpoint(folder, selections, plans, reader, config, stage, progress, cancel, *, gap_tolerance_mm=DEFAULT_GAP_TOLERANCE_UM / 1000,
               zero_xy=False, angle_recipes=None):
    angle_recipes = angle_recipes or {}
    """Caller holds the material lock. Preserve a prior released group before invalidation."""
    from .composite_runner import process_group
    from .workers import TaskCancelled
    def check():
        if cancel.is_set():
            raise TaskCancelled()
    target = group_path(folder)
    target.parent.mkdir(exist_ok=True)
    state = read_state(target)
    entries = {}
    if target.exists():
        progress(2, '解包并校验已有工作组')
        restored, _ = read_group(target, supported_suffixes(), check_cancel=check)
        entries = {e.role:e for e in restored}
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        work = Path(tmp)
        cache = work/'cache'
        cache.mkdir()
        for gap in THREE_STAGES:
            if gap in state['done']:
                (cache/gap).mkdir()
                with zipfile.ZipFile(target) as archive:
                    for name in CACHE:
                        with archive.open(cache_member(gap, name)) as src, (cache/gap/name).open('wb') as dst:
                            shutil.copyfileobj(src, dst)
        changed = set()
        for role, selection in selections.items():
            if selection is None:  # use the last confirmed, archived source
                continue
            path, expected = selection
            path = Path(path)
            if fingerprint(path) != tuple(expected):
                raise ValueError(f'{path.name} 已改变，请重新扫描。')
            dest = work/role/path.name
            dest.parent.mkdir()
            progress(5, f'复制并校验输入 · {path.relative_to(folder)}')
            with path.open('rb') as source, dest.open('wb') as destination:
                while block := source.read(8 * 1024 * 1024):
                    check()
                    destination.write(block)
            digest = sha256_file(dest,cancel_event=cancel)
            if fingerprint(path) != tuple(expected) or sha256_file(path,cancel_event=cancel) != digest:
                raise ValueError(f'{path.name} 写入尚未完成。')
            old = state['sources'].get(role,{})
            relative = path.relative_to(folder).as_posix()
            if (digest,relative) != (old.get('sha256'),old.get('relative',old.get('name'))):
                changed.add(role)
            state['sources'][role] = dict(name=path.name,relative=relative,stamp=list(expected),sha256=digest,
                                          original_path=str(path.resolve()))
            entries[role] = WorkspaceFile(dest,reader=reader,sha256=digest,group=folder.name,role=role)
        invalid = changed_stages(state, changed, plans, gap_tolerance_mm, config,
                                 zero_xy, angle_recipes)
        def save(active):
            report_dir = Path(tempfile.mkdtemp(prefix='reports-', dir=work))
            bindings,variants=report_recipe_bindings(entries,state,plans,angle_recipes)
            for role,binding in bindings.items():
                entries[role]=replace(entries[role],recipe=binding['recipe'])
            report_variants=[dict(stage=v['stage'],path=str(entries[v['role']].path),
                                 recipe=v['recipe'],reader=entries[v['role']].reader) for v in variants]
            report_inputs = [dict(path=str(e.path), recipe=e.recipe, reader=e.reader, result=e.result)
                             for e in entries.values()]
            progress(95, '生成工作组逐文件报告和汇总表')
            rendered = process_group(dict(stage='reports', entries=report_inputs,variants=report_variants), {}, report_dir,
                                     lambda _, message: progress(95, message), cancel,
                                     worker='vig_automation', idle_timeout=300)
            archived = [replace(entry, recipe=recipe)
                        for entry, recipe in zip(entries.values(), rendered['recipes'], strict=True)]
            state['reports_included'] = True
            state['source_report_version']=SOURCE_REPORT_VERSION
            state['source_report_stages']={role:item['stage'] for role,item in bindings.items()}
            manifest = work/STATE
            manifest.write_text(json.dumps(state,ensure_ascii=False),encoding='utf-8')
            attachments = [(STATE,manifest)]
            attachments.extend((name, report_dir/filename) for name, filename in rendered['attachments'])
            row = len(archived)
            for angle_stage, angle_roles in ANGLE_STAGES.items():
                if angle_stage not in state['done']:
                    continue
                angular = state['done'][angle_stage]
                if tuple(angular.get('dependencies', ())) != angle_roles:
                    continue
                rows = [dict(role=LABELS[role], file=angular['sources'][role]['relative'],
                             sha256=angular['sources'][role]['sha256'], **angular['fits'][role])
                        for role in angle_roles]
                formula = ' − '.join(LABELS[role] for role in angle_roles)
                rows.append(dict(role=formula, **angular['angles']))
                angular_file = work/(LABELS[angle_stage].replace('/', '')+'.csv')
                pd.DataFrame(rows).fillna('').to_csv(angular_file, index=False, encoding='utf-8-sig')
                attachments.append((angular_file.name, angular_file))
                angles = angular['angles']
                with (report_dir/'summary.csv').open('a', encoding='utf-8', newline='') as summary:
                    row += 1
                    csv.writer(summary).writerow((row, LABELS[angle_stage], '',
                        angles['rx_urad'], angles['ry_urad'], '', '', '', '', '独立拟合角度差'))
            for gap in THREE_STAGES:
                if gap in state['done']:
                    attachments.extend((cache_member(gap,n),cache/gap/n) for n in CACHE)
            progress(95, f'压缩并写入工作组 · {target.name}')
            write_group(target,archived,list(entries).index(active),
                        attachments=attachments,check_cancel=check)
        if invalid:
            history = target.parent/'历史版本'
            history.mkdir(exist_ok=True)
            progress(8, '备份上一版工作组')
            shutil.copyfile(target,history/(folder.name+'_'+uuid.uuid4().hex+'.zip'))
            for k in invalid:
                entries.pop(k,None)
                state['done'].pop(k)
            state['plans'].update(plans)
            save(next(iter(entries)))
        if state['done'] and not reports_current(state) and target.exists() and not invalid:
            history=target.parent/'历史版本'
            history.mkdir(exist_ok=True)
            shutil.copyfile(target,history/(folder.name+'_报告参数修复前_'+uuid.uuid4().hex+'.zip'))
        if stage is None:
            if entries and not invalid:
                save(next(reversed(entries)))
            return
        run = work/'run'
        run.mkdir()
        deps = stage_dependencies(stage)
        files = {k:str(entries[k].path) for k in deps}
        if stage in VIG_STAGES:
            gap = VIG_STAGES[stage]
            if gap not in state['done']:
                raise ValueError('请先完成三层膜厚。')
            for n in CACHE:
                shutil.copyfile(cache/gap/n,run/n)
        job = dict(stage=stage,recipe=plans.get(stage),gap_tolerance_mm=gap_tolerance_mm,
                   readers={k:entries[k].reader for k in deps},config=config, dependencies=deps,
                   zero_xy=zero_xy, angle_recipes=angle_recipes)
        progress(10, '启动独立计算进程')
        try:
            result = process_group(job,files,run,lambda value,message:progress(10+int(value*.84),message),
                                   cancel,worker='vig_automation',idle_timeout=300)
        except Exception:
            report_path=run/'run.json'
            if report_path.exists():
                failure=json.loads(report_path.read_text(encoding='utf-8'))
                diagnostic=failure.get('matching_diagnostic')
                if diagnostic:
                    diagnostic=deepcopy(diagnostic)
                    diagnostic['calculation_error']=str(failure.get('reason','')).split('\n\n',1)[0]
                    # Keep bounded diagnostics after the temporary worker directory is removed.
                    from .recipe_library import atomic_json
                    destination=target.parent/('VIG匹配诊断_'+stage+'_'+uuid.uuid4().hex[:8]+'.json')
                    try:
                        atomic_json(destination,diagnostic)
                        progress(95,'匹配诊断已保存到本地：'+str(destination))
                    except OSError as error:
                        progress(95,'匹配诊断未能保存：'+str(error))
            raise
        if stage in ANGLE_STAGES:
            state['done'][stage] = dict(estimated=False, partial=False, warning='',
                                       angles=result['angles'], fits=result['fits'],source_recipes=result.get('source_recipes',{}),
                                       dependencies=list(deps), angle_recipes={r: angle_recipes[r] for r in deps if r in angle_recipes},
                                       sources={role: {**state['sources'][role],
                                           'relative':state['sources'][role].get('relative', entries[role].path.name)}
                                                for role in deps})
            save(deps[0])
            return
        if stage in THREE_STAGES:
            (cache/stage).mkdir(exist_ok=True)
            for n in CACHE:
                shutil.copyfile(run/n,cache/stage/n)
        path = work/(LABELS[stage]+'.csv')
        (run/'points.csv').rename(path)
        result['details']['metadata']['source_names'] = {k:state['sources'][k]['name'] for k in deps}
        result['details']['metadata']['source_paths'] = {
            k:state['sources'][k].get('relative', state['sources'][k]['name']) for k in deps}
        result['details']['metadata']['source_sha256'] = {k:state['sources'][k]['sha256'] for k in deps}
        entries[stage] = WorkspaceFile(path,reader=result_reader(),result=result['details'],
                                       group=folder.name,role=stage)
        quality = result['details']['quality']
        state['done'][stage] = dict(estimated=bool(quality.get('estimated')),
                                    partial=bool(quality.get('partial')),
                                    warning=quality.get('warning',''),
                                    dependencies=list(deps), zero_xy=zero_xy, xy_origin_method='scan_bbox_center')
        if stage in THREE_STAGES:
            state['done'][stage]['correspondence_version']=1
        if stage in STAGES:
            state.setdefault('gap_tolerances_mm', {})[stage] = gap_tolerance_mm
            metadata = result['details']['metadata']
            state['done'][stage].update(source_recipes=metadata.get('source_recipes',{}),
                                        mean_mm=metadata['metrics']['mean_z'],
                                        matched_points=metadata['matched_points'],
                                        stack_points=metadata['stack_points'])
        state['plans'].update(plans)
        if stage in VIG_STAGES:
            state['done'][stage]['vig_config'] = config
        save(stage)
