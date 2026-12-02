"""Stage checkpoints for one material. The portable workspace is the commit boundary."""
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

KEYWORDS = dict(mid='mid', low='low', up='up', two='两层', three='三层')
LABELS = {**KEYWORDS, 'gap2': '两层膜厚', 'gap3': '三层膜厚', 'vig': 'VIG像面'}
STAGES = {'gap2': ('two', 'mid', 'low'), 'gap3': ('three', 'two', 'up')}
STATE = 'vig-automation.json'
CACHE = ('snapshot.json', 'snapshot.npz')
DEFAULT_GAP_TOLERANCE_UM = 0.4


def gap_plan_changed(state, stage, recipe, tolerance_mm):
    return (recipe != state['plans'].get(stage) or
            (recipe is None and tolerance_mm != state.get('gap_tolerances_mm', {}).get(stage, .001)))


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
                if path.suffix.lower() not in suffixes or path.is_symlink() or not path.is_file():
                    continue
                for role, keyword in keywords.items():
                    if keyword.casefold() in path.stem.casefold():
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
            payload = {'status': 'success', 'recipes': [entry.recipe for entry in updated],
                       'attachments': [(name, path.name) for name, path in attachments]}
            (output/'run.json').write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False),
                                          encoding='utf-8')
        finally:
            owner.close()
        return

    if stage == 'vig':
        from importlib import import_module
        w = window(stage)
        try:
            module = w._vig_composite_module()
            engine = import_module('.engine', type(module).__module__.rpartition('.')[0])
            inputs = engine.reuse_thickness_inputs(load_snapshot(output))
            config = job['config']
            result = module.compute_snapshot(inputs, config, progress=progress)
            frame = pd.DataFrame({'X':result['x'], 'Y':result['y'], 'Z':np.asarray(result['image'])*.001,
                                  'VIG_up_um': result['vig_up'], 'VIG_low_um': result['vig_low']})
            meta = {key:result.get(key) for key in ('plane','n_errors','errors','stage_counts','input_traces')}
            meta.update(config=config, image_unit='mm', coordinate_sign='保留原始 image 符号')
            quality = result.get('metric_quality')
        finally:
            w.close()
    else:
        mapped = dict(zip(('stack','base1','base2'), (files[r] for r in STAGES[stage])))
        if recipe:
            result, records, registration, warnings = execute_group(
                thickness_recipe(recipe), mapped, output, progress, thickness_payload_only=True)
            meta = {'recipe':recipe, 'registration':registration, 'warnings':warnings}
        else:
            records = {}
            for physical_role, (role, source) in zip(STAGES[stage], mapped.items()):
                progress(5, f'读取 {LABELS[physical_role]} · {Path(source).name}')
                w = window(role)
                try:
                    w.apply_recipe(job['readers'][physical_role], remap_current_data=False, show_message=False)
                    w.pending_recipe = None
                    if not w.load_path(source) or w.import_info.get('mapping_required'):
                        raise ValueError(f'{role}：文件需要明确的列映射。')
                    records[role] = w._current_gap_record()
                    if records[role]['metric_quality'].get('estimated'):
                        raise ValueError('直接相减需要全量测点。')
                finally:
                    w.close()
            tolerance = job['gap_tolerance_mm']
            result = Workspace._compute_gap_payload(records['stack'],records['base1'],records['base2'],
                                                    tolerance, progress, threading.Event())
            meta = {'mode':'直接相减', 'tolerance_mm':tolerance}
        if stage == 'gap3':
            progress(95, '保存三层配准快照')
            for record in records.values():
                record.pop('_gap_xy_tree',None)
            save_snapshot(output, records)
        frame = pd.DataFrame({'X':result['x'], 'Y':result['y'], 'Z':result['z'], **result['details']})
        meta.update(metrics=result['plane_metrics'], formula=' − '.join(LABELS[r] for r in STAGES[stage]),
                    inputs=result['input_traces'], matched_points=len(result['z']),
                    stack_points=records['stack']['n'])
        quality = {'estimated':any(r['metric_quality'].get('estimated') for r in records.values())}
    progress(98, f'写入结果 CSV（{len(frame):,} 点）')
    frame.to_csv(output/'points.csv',index=False)
    progress(99, '整理结果追溯信息')
    details = result_details(quality, plain(meta))
    (output/'run.json').write_text(json.dumps({'status':'success','details':details},ensure_ascii=False),
                                  encoding='utf-8')


def checkpoint(folder, selections, plans, reader, config, stage, progress, cancel, *, gap_tolerance_mm=DEFAULT_GAP_TOLERANCE_UM / 1000):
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
        if 'gap3' in state['done']:
            with zipfile.ZipFile(target) as archive:
                for name in CACHE:
                    with archive.open('registration/'+name) as src, (cache/name).open('wb') as dst:
                        shutil.copyfileobj(src,dst)
        invalid = set()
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
                invalid.update(k for k,deps in STAGES.items() if role in deps)
            state['sources'][role] = dict(name=path.name,relative=relative,stamp=list(expected),sha256=digest,
                                          original_path=str(path.resolve()))
            entries[role] = WorkspaceFile(dest,reader=reader,sha256=digest,group=folder.name,role=role)
        for k,plan in plans.items():
            if k in state['done'] and gap_plan_changed(state,k,plan,gap_tolerance_mm):
                invalid.add(k)
        if 'gap3' in invalid or ('vig' in state['done'] and config is not None and state.get('vig_config') != config):
            invalid.add('vig')
        invalid &= state['done'].keys()
        def save(active):
            report_dir = Path(tempfile.mkdtemp(prefix='reports-', dir=work))
            report_inputs = [dict(path=str(e.path), recipe=e.recipe, reader=e.reader, result=e.result)
                             for e in entries.values()]
            progress(95, '生成工作组逐文件报告和汇总表')
            rendered = process_group(dict(stage='reports', entries=report_inputs), {}, report_dir,
                                     lambda _, message: progress(95, message), cancel,
                                     worker='vig_automation', idle_timeout=300)
            archived = [replace(entry, recipe=recipe)
                        for entry, recipe in zip(entries.values(), rendered['recipes'], strict=True)]
            state['reports_included'] = True
            manifest = work/STATE
            manifest.write_text(json.dumps(state,ensure_ascii=False),encoding='utf-8')
            attachments = [(STATE,manifest)]
            attachments.extend((name, report_dir/filename) for name, filename in rendered['attachments'])
            if 'gap3' in state['done']:
                attachments.extend(('registration/'+n,cache/n) for n in CACHE)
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
        if stage is None:
            if entries and not invalid:
                save(next(reversed(entries)))
            return
        run = work/'run'
        run.mkdir()
        deps = STAGES.get(stage,STAGES['gap3'])
        files = {k:str(entries[k].path) for k in deps}
        if stage=='vig':
            if 'gap3' not in state['done']:
                raise ValueError('请先完成三层膜厚。')
            for n in CACHE:
                shutil.copyfile(cache/n,run/n)
        job = dict(stage=stage,recipe=plans.get(stage),gap_tolerance_mm=gap_tolerance_mm,
                   readers={k:entries[k].reader for k in deps},config=config)
        progress(10, '启动独立计算进程')
        result = process_group(job,files,run,lambda value,message:progress(10+int(value*.84),message),
                               cancel,worker='vig_automation',idle_timeout=300)
        if stage=='gap3':
            for n in CACHE:
                shutil.copyfile(run/n,cache/n)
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
                                    warning=quality.get('warning',''))
        if stage in STAGES:
            state.setdefault('gap_tolerances_mm', {})[stage] = gap_tolerance_mm
            metadata = result['details']['metadata']
            state['done'][stage].update(mean_mm=metadata['metrics']['mean_z'],
                                        matched_points=metadata['matched_points'],
                                        stack_points=metadata['stack_points'])
        state['plans'].update(plans)
        if stage=='vig':
            state['vig_config'] = config
        save(stage)
