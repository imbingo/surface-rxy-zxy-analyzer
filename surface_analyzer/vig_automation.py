"""Stage checkpoints for one material. The portable workspace is the commit boundary."""
from copy import deepcopy
import csv
from dataclasses import replace
from pathlib import Path, PureWindowsPath
import hashlib
import json
import os
import shutil
import tempfile
import threading
import time
import uuid
import zipfile

import numpy as np
import pandas as pd

from .analysis_core import AnalysisCore

from .composite_recipe import supported_suffixes, validate_composite
from .composite_runner import execute_group, load_snapshot, plain, save_snapshot
from .file_workspace import WorkspaceFile, fingerprint, read_group, result_details, write_group
from .workers import check_task_control, sha256_file

ROLE_LABELS = dict(mid='mid', low='low', up='up', two='两层总成',
                   three='三层总成', four='四层总成', sheet4='MSD', z_low='low表面(z_low)')
ROLE_KEYWORDS = dict(mid='mid', low='low', up='up', two='2层', three='3层', four='4层', sheet4='MSD', z_low='z_low')
KEYWORDS = {role + suffix: f'{word} {region}'
            for suffix, region in (('', '束区'), ('_pre', '非束区'))
            for role, word in ROLE_KEYWORDS.items()}
DEFAULT_DISABLED_ROLES = frozenset({'z_low', 'z_low_pre'})
BASE_STAGES = {'gap2': ('two', 'mid', 'low'), 'gap3': ('three', 'two', 'up')}
STAGES = {stage + suffix: tuple(role + suffix for role in roles)
          for suffix in ('', '_pre') for stage, roles in BASE_STAGES.items()}
VIG_STAGES = {'vig': 'gap3', 'vig_pre': 'gap3_pre'}
ZLOW_ROLES = {'vig': 'z_low', 'vig_pre': 'z_low_pre'}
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
DEFAULT_GAP_TOLERANCE_UM = 500.0
SOURCE_REPORT_VERSION = 5
VIG_ZLOW_SCHEMA_VERSION = 2


def _file_has_z_down_column(path) -> bool:
    """Fast header-only check for a Z-Down column without loading point clouds."""
    if not path:
        return False
    p = Path(path)
    if not p.is_file():
        return False
    import re
    def _matches_z_down(token: str) -> bool:
        cleaned = re.sub(r'\([^)]*\)|\[[^\]]*\]', '', str(token).strip().strip('"\''))
        return re.sub(r'[\s_\-]+', '', cleaned).lower() == 'zdown'
    suffix = p.suffix.lower()
    try:
        if suffix in ('.xlsx', '.xls', '.xlsm'):
            cols = pd.read_excel(p, nrows=0).columns
            return any(_matches_z_down(c) for c in cols)
        with p.open('r', encoding='utf-8-sig', errors='ignore') as stream:
            checked = 0
            for raw_line in stream:
                line = raw_line.strip()
                if not line:
                    continue
                checked += 1
                tokens = re.split(r'[,;\t|]+', line)
                if len(tokens) == 1:
                    tokens = line.split()
                if any(_matches_z_down(tok) for tok in tokens):
                    return True
                if checked >= 30:
                    break
    except Exception:
        return False
    return False


def _three_source_has_z_down(state, gap_stage, folder=None) -> bool:
    three_role = STAGES.get(gap_stage, (None,))[0]
    if not three_role:
        return False
    src = (state.get('sources') or {}).get(three_role) or {}
    candidates_list = []
    if folder is not None:
        rel = src.get('relative') or src.get('name')
        if rel:
            candidates_list.append(Path(folder) / rel)
    if src.get('original_path'):
        candidates_list.append(Path(src['original_path']))
    for path in candidates_list:
        if path.is_file():
            return _file_has_z_down_column(path)
    return False


def reader_signature(reader):
    """Canonical comparable signature for direct-mode import settings."""
    if not reader:
        return None
    normalized = {}
    for key in ('input', 'units', 'large_file'):
        if key in reader and reader[key] is not None:
            normalized[key] = plain(reader[key])
    return json.dumps(normalized, sort_keys=True, ensure_ascii=False)


def vig_report_member(stage):
    return f'reports/vig/{LABELS[stage]}_专属报告.png'


def stage_dependencies(stage):
    if stage in ANGLE_STAGES:
        return ANGLE_STAGES[stage]
    return STAGES[VIG_STAGES.get(stage, stage)]


def reports_current(state):
    # v5 adds only image-plane Z. Thickness-only archives remain valid at v4.
    required = SOURCE_REPORT_VERSION if any(k in VIG_STAGES for k in state.get('done', {})) else 4
    return bool(state.get('reports_included') and state.get('source_report_version', 0) >= required)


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


def changed_stages(state, changed, plans, tolerance, config, zero_xy, angle_recipes, reader=None, folder=None,
                   role_recipes=None, registration_mode='none', z_low_active_roles=None):
    dirty = set()
    cur_reader_sig = reader_signature(reader) if reader is not None else None
    effective_role_recipes = dict(role_recipes or {})
    reg_mode = str(registration_mode or 'none')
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
        if stage in STAGES and plans.get(stage) is None:
            expected_rr = {r: effective_role_recipes[r] for r in deps if r in effective_role_recipes}
            if info.get('role_recipes', {}) != expected_rr:
                dirty.add(stage)
            if info.get('registration_mode', 'none') != reg_mode:
                dirty.add(stage)
            if (any(r not in effective_role_recipes for r in deps) and cur_reader_sig is not None
                    and info.get('direct_reader') is not None and info.get('direct_reader') != cur_reader_sig):
                dirty.add(stage)
        if stage in ANGLE_STAGES:
            merged_angle = {r: angle_recipes.get(r, effective_role_recipes.get(r)) for r in deps
                            if r in angle_recipes or r in effective_role_recipes}
            if info.get('angle_recipes', {}) != merged_angle:
                dirty.add(stage)
            if (any(r not in merged_angle for r in deps) and cur_reader_sig is not None
                    and info.get('direct_reader') is not None and info.get('direct_reader') != cur_reader_sig):
                dirty.add(stage)
        if stage in THREE_STAGES and not info.get('z_down_checked'):
            if _three_source_has_z_down(state, stage, folder):
                dirty.add(stage)
        if stage in VIG_STAGES:
            # Rebuild the dedicated PNG as well as the CSV on the next VIG run.
            if (config is not None and state.get('reports_included')
                    and state.get('source_report_version', 0) < SOURCE_REPORT_VERSION
                    and info.get('vig_summary') and 'z_um' not in info['vig_summary']):
                dirty.add(stage)
            z_role = ZLOW_ROLES[stage]
            if z_role in changed:
                dirty.add(stage)
            if z_low_active_roles is not None:
                use_z = z_role in z_low_active_roles
                if bool(info.get('z_low_role_used', False)) != use_z:
                    dirty.add(stage)
                elif use_z and info.get('z_low_recipe') != effective_role_recipes.get(z_role):
                    dirty.add(stage)
            if config is not None and info.get('vig_config', state.get('vig_config')) != config:
                dirty.add(stage)
            if int(info.get('vig_engine_version', 1)) < VIG_ZLOW_SCHEMA_VERSION:
                gap = VIG_STAGES[stage]
                gap_info = state['done'].get(gap, {})
                if gap_info.get('has_z_down') or _three_source_has_z_down(state, gap, folder):
                    dirty.add(stage)
                    if gap in state['done'] and not gap_info.get('z_down_checked'):
                        dirty.add(gap)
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
    if role in ('low', 'low_pre') and 'z_low' not in terms and 'zlow' not in terms:
        if 'z_low' in name or 'zlow' in name:
            return False
    if not terms:
        return False
    for term in terms:
        if outside and term in ('非束区', '束区外'):
            if '非束区' not in name and '束区外' not in name:
                return False
        elif term not in name:
            return False
    return True


def candidates(folder, keywords, *, cancel_event=None, progress=None, deadline=None):
    paths = {role: [] for role in keywords}
    folder = Path(folder)
    check_task_control(cancel_event, deadline, stage=f'扫描目录 {folder.name}')
    if folder.is_dir():
        suffixes = supported_suffixes()
        scanned_dirs = 0
        scanned_files = 0
        started = time.monotonic()

        def scan_error(error):
            raise error

        for root, dirs, files in os.walk(folder, onerror=scan_error):
            check_task_control(cancel_event, deadline, stage=f'扫描目录 {folder.name}')
            scanned_dirs += 1
            directory = Path(root)
            filtered_dirs = []
            for d in sorted(dirs):
                check_task_control(cancel_event, deadline, stage=f'扫描目录 {folder.name}')
                sub = directory / d
                if sub == group_path(folder).parent:
                    continue
                try:
                    if sub.resolve() == (directory.resolve() / d):
                        filtered_dirs.append(d)
                except OSError:
                    continue
            dirs[:] = filtered_dirs
            for name in sorted(files):
                scanned_files += 1
                if scanned_files % 64 == 0:
                    check_task_control(cancel_event, deadline, stage=f'扫描文件 {folder.name}')
                    if progress is not None:
                        elapsed = time.monotonic() - started
                        progress(35, f"正在扫描 {folder.name}（已查 {scanned_dirs} 目录 / {scanned_files} 文件 · {elapsed:.1f}s）")
                path = directory / name
                if path.suffix.lower() not in suffixes:
                    continue
                try:
                    if path.is_symlink() or not path.is_file():
                        continue
                except OSError:
                    continue
                for role, keyword in keywords.items():
                    if matches_role(path.stem, role, keyword):
                        paths[role].append(path)
    return paths


def scan_material_folder(folder, keywords, enabled_roles, *, state_reader=None,
                         cancel_event=None, progress=None, deadline=None):
    """Run all directory traversal, stat(), and archive state reads off the GUI thread."""
    folder = Path(folder)
    started = time.monotonic()
    check_task_control(cancel_event, deadline, stage=f'检查目录 {folder.name}')
    if progress is not None:
        progress(5, f"正在访问目录 {folder.name}…")
    try:
        exists = folder.is_dir()
    except OSError as exc:
        raise OSError(f"无法访问物料目录 {folder}（网络共享可能已断开或无权限）：{exc}") from exc
    if not exists:
        return {
            'folder': folder,
            'exists': False,
            'state': None,
            'found': {},
            'stamps': {},
            'file_errors': {},
            'elapsed_s': time.monotonic() - started,
        }
    check_task_control(cancel_event, deadline, stage=f'读取归档状态 {folder.name}')
    if progress is not None:
        progress(15, f"正在读取 {folder.name} 的工作组归档状态…")
    target = group_path(folder)
    reader_fn = state_reader or read_state
    state = reader_fn(target)
    active_keywords = {k: v for k, v in keywords.items() if enabled_roles.get(k, True)}
    found = (
        candidates(folder, active_keywords, cancel_event=cancel_event,
                   progress=progress, deadline=deadline)
        if active_keywords else {}
    )
    stamps = {}
    file_errors = {}
    all_paths = []
    for paths_list in found.values():
        all_paths.extend(paths_list)
    unique_paths = list(dict.fromkeys(all_paths))
    total_files = len(unique_paths)
    for idx, path in enumerate(unique_paths, 1):
        check_task_control(cancel_event, deadline, stage=f'检查文件状态 {path.name}')
        try:
            stamps[path] = fingerprint(path)
        except OSError as exc:
            # File may be mid-write, locked, or on a flaky network share; mark unstable instead of crashing.
            stamps[path] = (0, 0)
            file_errors[path] = str(exc)
        if progress is not None and (idx == total_files or idx % 16 == 0):
            pct = 50 + int((idx / max(1, total_files)) * 48)
            elapsed = time.monotonic() - started
            progress(pct, f"正在核对文件状态 {idx}/{total_files}（{elapsed:.1f}s）")
    elapsed = time.monotonic() - started
    if progress is not None:
        progress(100, f"目录扫描完成（{total_files} 个候选文件 · {elapsed:.1f}s）")
    return {
        'folder': folder,
        'exists': True,
        'target_exists': target.exists(),
        'state': state,
        'found': found,
        'stamps': stamps,
        'file_errors': file_errors,
        'elapsed_s': elapsed,
    }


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


def _reset_automation_window(w):
    """Reset mutable single-layer analysis state before reusing a headless window."""
    w.pending_recipe = None
    w._last_deletion_replay = None
    w.import_info = {}
    w.transform_pipeline = []
    w.manual_delete_operations = []
    w._manual_delete_mask_history = []
    w.pending_delete_operation = None
    w.current_coeffs = None
    w.high_order_models = {}
    if hasattr(w, 'cb_filter'):
        w.cb_filter.blockSignals(True)
        w.cb_filter.setCurrentIndex(0)
        w.cb_filter.blockSignals(False)
    if hasattr(w, 'cb_surface_display'):
        w.cb_surface_display.blockSignals(True)
        w.cb_surface_display.setCurrentIndex(0)
        w.cb_surface_display.blockSignals(False)
    w.display_surface_mode = 'raw'
    w.display_detrended = False
    if hasattr(w, 'clear_rois'):
        w.clear_rois(update=False)
    w._trans_cache_key = None
    w._trans_cache_data = None
    w.df_raw = None
    w.absolute_raw_df = None
    w.manual_mask = None
    w.temp_selected_mask = None


def execute_stage(job, files, output, progress):
    """Run in the existing isolated Qt worker process (also in frozen builds)."""
    from PyQt6.QtCore import QSettings
    from PyQt6.QtWidgets import QApplication
    from .app import SurfaceAnalyzerPro

    app = QApplication.instance() or QApplication([])
    stage = job['stage']
    class Workspace(SurfaceAnalyzerPro):
        def _workflow_notice(self, level, title, text):
            raise ValueError(f'{title}：{text}')

    shared_holder = [None]

    def get_window(name='shared'):
        if shared_holder[0] is None:
            w = Workspace(settings=QSettings(str(output / (name + '.ini')), QSettings.Format.IniFormat))
            w._automation_mode = True
            shared_holder[0] = w
        else:
            _reset_automation_window(shared_holder[0])
        return shared_holder[0]

    def _run_one_stage(cur_stage, cur_job, cur_files, cur_output, cur_progress):
        cur_output.mkdir(parents=True, exist_ok=True)
        recipe = cur_job.get('recipe')
        if cur_stage in ANGLE_STAGES:
            fits = {}
            source_recipes = {}
            four, three, msd = ANGLE_STAGES[cur_stage]
            for index, role in enumerate(ANGLE_STAGES[cur_stage]):
                source = cur_files[role]
                cur_progress(index * 30, f'独立拟合 {LABELS[role]} · {Path(source).name}')
                w = get_window(role)
                ang_recipe = cur_job['angle_recipes'].get(role)
                w.apply_recipe(ang_recipe or cur_job['readers'][role], remap_current_data=False, show_message=False)
                if ang_recipe is None:
                    w.pending_recipe = None
                if not w.load_path(source) or w.import_info.get('mapping_required'):
                    raise ValueError(f'{LABELS[role]}：文件需要明确的列映射。')
                if ang_recipe is not None:
                    for axis in 'xyz':
                        column = ang_recipe['column_mapping'].get(f'{axis}_col')
                        if column not in w.absolute_raw_df.columns:
                            raise ValueError(f'{LABELS[role]}：Recipe 所需源列 {column!r} 缺失。')
                    replay = getattr(w, '_last_deletion_replay', {})
                    if replay.get('status') not in (None, 'empty', 'ok', 'pending'):
                        raise ValueError(f'{LABELS[role]}：Recipe 手动删除未能重放。')
                record = w._current_gap_record()
                if record['metric_quality'].get('estimated'):
                    raise ValueError(f'{LABELS[role]}：四层膜厚计算需要全量测点。')
                metrics = AnalysisCore.compute_plane_metrics(record['x'], record['y'], record['z'])
                fits[role] = dict(rx_urad=metrics['rx'], ry_urad=metrics['ry'], points=record['n'])
                source_recipes[role] = record['single_recipe']
            cur_progress(95, '计算四层膜厚 Rx/Ry 分量差')
            angles = {key: fits[four][key] - fits[three][key] - fits[msd][key]
                      for key in ('rx_urad', 'ry_urad')}
            return dict(status='success', angles=angles, fits=fits, source_recipes=plain(source_recipes))

        if cur_stage in VIG_STAGES:
            from importlib import import_module
            z_role = ZLOW_ROLES[cur_stage]
            z_low_record = None
            if z_role in cur_files:
                cur_progress(12, f'读取 {LABELS[z_role]} · {Path(cur_files[z_role]).name}')
                w_z = get_window(z_role)
                z_single = (cur_job.get('role_recipes') or {}).get(z_role)
                if z_single is not None:
                    w_z.apply_recipe(deepcopy(z_single), remap_current_data=False, show_message=False)
                    if not w_z.load_path(cur_files[z_role]) or w_z.import_info.get('mapping_required'):
                        raise ValueError(f'{LABELS[z_role]}：Recipe 无法匹配该文件。')
                else:
                    w_z.apply_recipe(cur_job['readers'][z_role], remap_current_data=False, show_message=False)
                    w_z.pending_recipe = None
                    if not w_z.load_path(cur_files[z_role]) or w_z.import_info.get('mapping_required'):
                        raise ValueError(f'{LABELS[z_role]}：文件需要明确的列映射。')
                z_low_record = w_z._current_gap_record()

            w = get_window(cur_stage)
            module = w._vig_composite_module()
            engine = import_module('.engine', type(module).__module__.rpartition('.')[0])
            snapshot_dir = Path(cur_job.get('snapshot_dir') or cur_output)
            saved = load_snapshot(snapshot_dir)
            if 'correspondence' not in saved or 'records' not in saved:
                raise ValueError('三层膜厚快照缺少点对应关系，请重新运行三层膜厚阶段。')
            inputs = engine.reuse_thickness_inputs(saved['records'], saved['correspondence'])
            if z_low_record is not None:
                inputs['z_low'] = z_low_record
            config = cur_job['config']
            result = module.compute_snapshot(inputs, config, progress=cur_progress)
            frame = pd.DataFrame({
                'X': result['x'],
                'Y': result['y'],
                'Z': np.asarray(result['image']) * .001,
                'VIG_up_um': result['vig_up'],
                'VIG_low_um': result['vig_low'],
                'thickness_up_um': result.get('t_up'),
                'thickness_mid_um': result.get('t_mid'),
                'thickness_low_um': result.get('t_low'),
                'z_low_um': result.get('z_low'),
                'f_img_um': result.get('f_img'),
                'img_principle_z_um': result.get('img_principle_z'),
                'z_img_um': result.get('z_img'),
                'z_img2low_um': result.get('z_img2low'),
                'image_um': result.get('image'),
                'Resid_um': result.get('resid_um'),
            })
            plane = result.get('plane') or {}
            vig_summary = dict(
                z_um=-float(plane['z']) * 1e6 if 'z' in plane else None,
                rx_urad=float(plane.get('rx', 0.0)) * 1e6,
                ry_urad=float(plane.get('ry', 0.0)) * 1e6,
                rms_um=float(plane.get('rms', 0.0)) * 1e6,
                std3_um=float(plane.get('std3', 0.0)) * 1e6,
                p97_half_um=float(plane.get('p97_half', 0.0)) * 1e6,
                n_points=int(result.get('n_points', len(frame))),
                n_errors=int(result.get('n_errors', 0)),
                z_low_source=result.get('z_low_source', 'zero'),
            )
            vig_report_written = False
            try:
                module.result = result
                figure = module._render_vig_report_figure()
                try:
                    figure.savefig(cur_output / 'vig_report.png', dpi=180, facecolor='white',
                                   bbox_inches='tight', pad_inches=0.2)
                    vig_report_written = True
                finally:
                    figure.clear()
            except Exception:
                vig_report_written = False
            meta = {key: result.get(key) for key in ('plane', 'n_errors', 'errors', 'stage_counts', 'input_traces',
                                                     'matching_mode', 'thickness_reuse', 'matching_diagnostic',
                                                     'z_low_source', 'z_low_description')}
            meta.update(config=config, image_unit='mm', coordinate_sign='保留原始 image 符号；拟合使用 z_img (= -image)',
                        vig_summary=vig_summary, vig_report_written=vig_report_written)
            quality = result.get('metric_quality')
        else:
            roles = cur_job['dependencies']
            mapped = dict(zip(('stack', 'base1', 'base2'), (cur_files[r] for r in roles)))
            if recipe:
                prepared_recipe = deepcopy(thickness_recipe(recipe))
                if cur_job['zero_xy']:
                    prepared_recipe['roles'] = {
                        role: centered_recipe(single) for role, single in prepared_recipe['roles'].items()}
                result, records, registration, warnings = execute_group(
                    prepared_recipe, mapped, cur_output, cur_progress, thickness_payload_only=True)
                meta = {'recipe': recipe, 'registration': registration, 'warnings': warnings}
            else:
                records = {}
                role_recipes = cur_job.get('role_recipes') or {}
                reg_mode = str(cur_job.get('registration_mode') or 'none')
                for physical_role, (role, source) in zip(roles, mapped.items()):
                    cur_progress(5, f'读取 {LABELS[physical_role]} · {Path(source).name}')
                    w = get_window(role)
                    single = role_recipes.get(physical_role)
                    if single is not None:
                        effective_single = centered_recipe(single) if cur_job['zero_xy'] else deepcopy(single)
                        w.apply_recipe(effective_single, remap_current_data=False, show_message=False)
                        if not w.load_path(source) or w.import_info.get('mapping_required'):
                            raise ValueError(f'{LABELS[physical_role]}：Recipe 无法匹配该文件。')
                    else:
                        w.apply_recipe(cur_job['readers'][physical_role], remap_current_data=False, show_message=False)
                        w.pending_recipe = None
                        if not w.load_path(source) or w.import_info.get('mapping_required'):
                            raise ValueError(f'{role}：文件需要明确的列映射。')
                        if cur_job['zero_xy']:
                            # Import's reset_all clears pose operations in direct mode.
                            # Apply the scan-wide origin before taking the layer snapshot.
                            w.transform_pipeline = centered_recipe(
                                {'transform_pipeline': w.transform_pipeline})['transform_pipeline']
                            w.update_analysis()
                    records[role] = w._current_gap_record()
                    if records[role]['metric_quality'].get('estimated'):
                        raise ValueError('膜厚计算需要全量测点。')
                tolerance = cur_job['gap_tolerance_mm']
                registration_results = {}
                if reg_mode == 'auto':
                    w_reg = get_window('reg')
                    cur_progress(65, '正在执行自动 XY 配准')
                    registration_results = w_reg._auto_registration_payload(
                        records['stack'], records['base1'], records.get('base2'),
                        tolerance, cur_progress, threading.Event(),
                    )
                    for reg_role, proposal in registration_results.items():
                        if not proposal.get('accepted'):
                            raise ValueError(f'{reg_role} 自动配准未接受：{proposal.get("reason", "unknown")}')
                        records[reg_role].update(
                            offset_x=float(proposal['offset_x']),
                            offset_y=float(proposal['offset_y']),
                            registration_mode='auto',
                        )
                result = Workspace._compute_gap_payload(records['stack'], records['base1'], records['base2'],
                                                        tolerance, cur_progress, threading.Event())
                mode_label = '单层Recipe' if any(r in role_recipes for r in roles) else '直接相减'
                if reg_mode == 'auto':
                    mode_label += '+自动配准'
                meta = {'mode': mode_label, 'tolerance_mm': tolerance, 'registration_mode': reg_mode,
                        'registration': registration_results}
            if cur_stage in THREE_STAGES:
                cur_progress(95, '保存三层配准快照')
                for record in records.values():
                    record.pop('_gap_xy_tree', None)
                meta['has_z_down'] = 'z_down' in records['stack']
                save_snapshot(cur_output, dict(records=records, correspondence=result['correspondence']))
            frame = pd.DataFrame({'X': result['x'], 'Y': result['y'], 'Z': result['z'], **result['details']})
            meta['source_recipes'] = {role: record['single_recipe'] for role, record in zip(roles, records.values())}
            meta.update(metrics=result['plane_metrics'], formula=' − '.join(LABELS[r] for r in roles),
                        inputs=result['input_traces'], matched_points=len(result['z']),
                        stack_points=records['stack']['n'],
                        xy_origin_method='scan_bbox_center' if cur_job['zero_xy'] else 'unchanged',
                        xy_zero_offsets_mm={r: rec['xy_zero_offset_mm'] for r, rec in zip(roles, records.values())
                                            if 'xy_zero_offset_mm' in rec})
            quality = {'estimated': any(r['metric_quality'].get('estimated') for r in records.values())}
        cur_progress(98, f'写入结果 CSV（{len(frame):,} 点）')
        frame.to_csv(cur_output / 'points.csv', index=False)
        cur_progress(99, '整理结果追溯信息')
        details = result_details(quality, plain(meta))
        return {'status': 'success', 'details': details}

    try:
        if stage == 'reports':
            from .dialog_paths import compact_report_stem
            owner = get_window(stage)
            cached_map = job.get('cached_entries') or {}
            to_render_indices = []
            to_render_entries = []
            for idx, item in enumerate(job['entries']):
                if str(idx) not in cached_map:
                    to_render_indices.append(idx)
                    to_render_entries.append(WorkspaceFile(
                        Path(item['path']), recipe=item['recipe'],
                        reader=item['reader'], result=item['result']))
            rendered_by_idx = {}
            rendered_rows_by_idx = {}
            rendered_png_by_idx = {}
            if to_render_entries:
                sub_out = output / 'fresh'
                sub_out.mkdir(parents=True, exist_ok=True)
                updated_sub, sub_atts = owner._render_workspace_attachments(
                    to_render_entries, sub_out, True, True, report_progress=progress)
                sub_pngs = [p for name, p in sub_atts if name.startswith('reports/')]
                sub_summary = next((p for name, p in sub_atts if name == 'summary.csv'), None)
                sub_rows = []
                if sub_summary and sub_summary.exists():
                    with sub_summary.open('r', encoding='utf-8-sig', newline='') as fh:
                        reader_csv = list(csv.reader(fh))
                        sub_rows = reader_csv[1:]
                for pos, orig_idx in enumerate(to_render_indices):
                    rendered_by_idx[orig_idx] = updated_sub[pos].recipe
                    if pos < len(sub_pngs):
                        rendered_png_by_idx[orig_idx] = sub_pngs[pos]
                    if pos < len(sub_rows):
                        rendered_rows_by_idx[orig_idx] = sub_rows[pos]

            final_recipes = []
            final_rows = []
            attachments = []
            for idx, item in enumerate(job['entries']):
                stem = compact_report_stem(Path(item['path']).stem)
                filename = f'{idx + 1:03d}-{stem}.png'
                dest_png = output / filename
                cached = cached_map.get(str(idx))
                if cached is not None:
                    final_recipes.append(cached['recipe'])
                    shutil.copyfile(cached['png_path'], dest_png)
                    attachments.append((f'reports/{filename}', dest_png))
                    row_vals = list(cached['summary_row'])
                    if row_vals:
                        row_vals[0] = idx + 1
                    final_rows.append(row_vals)
                else:
                    final_recipes.append(rendered_by_idx[idx])
                    src_png = rendered_png_by_idx.get(idx)
                    if src_png and src_png.exists():
                        shutil.copyfile(src_png, dest_png)
                        attachments.append((f'reports/{filename}', dest_png))
                    row_vals = list(rendered_rows_by_idx.get(idx, []))
                    if row_vals:
                        row_vals[0] = idx + 1
                        final_rows.append(row_vals)

            summary_path = output / 'summary.csv'
            with summary_path.open('w', encoding='utf-8-sig', newline='') as handle:
                writer = csv.writer(handle)
                writer.writerow(('序号', '文件', '有效点数', 'Rx (µrad)', 'Ry (µrad)', 'PV (µm)',
                                 'RMS (µm)', '3σ (µm)', 'TTV (µm)', 'Mean Z (mm)', '结果质量'))
                writer.writerows(final_rows)
            attachments.append(('summary.csv', summary_path))

            variants = {}
            for item in job.get('variants', []):
                variants.setdefault(item['stage'], []).append(WorkspaceFile(
                    Path(item['path']), recipe=item['recipe'], reader=item['reader']))
            for context, items in variants.items():
                variant_output = output / 'stage-reports' / context
                variant_output.mkdir(parents=True)
                _, extra = owner._render_workspace_attachments(items, variant_output, True, True,
                                                               report_progress=progress)
                for name, path in extra:
                    archive_name = (f'reports/by-stage/{context}/' + Path(name).name
                                    if name.startswith('reports/') else f'summary-by-stage/{context}.csv')
                    attachments.append((archive_name, path))
            payload = {'status': 'success', 'recipes': final_recipes,
                       'summary_rows': final_rows,
                       'rendered_indices': to_render_indices,
                       'attachments': [(name, path.relative_to(output).as_posix()) for name, path in attachments]}
            (output / 'run.json').write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False),
                                             encoding='utf-8')
            return

        if stage == 'batch':
            stage_specs = list(job.get('stages') or [])
            total = max(1, len(stage_specs))
            stage_results = {}
            failed_stages = set()
            for idx, spec in enumerate(stage_specs):
                s = spec['stage']
                base_pct = int(idx * 95 / total)
                span_pct = max(1, int(95 / total))
                if s in VIG_STAGES and VIG_STAGES[s] in failed_stages:
                    reason = f'前置阶段 {LABELS[VIG_STAGES[s]]} 计算失败，已跳过。'
                    stage_results[s] = {'status': 'failed', 'reason': reason}
                    failed_stages.add(s)
                    progress(base_pct + span_pct, f'__STAGE__:{s}:failed:{LABELS[s]} 跳过（前置失败）')
                    continue
                progress(base_pct, f'__STAGE__:{s}:running:正在计算 {LABELS[s]}')
                stage_out = output / s
                stage_out.mkdir(parents=True, exist_ok=True)
                stage_job = dict(spec)
                if s in VIG_STAGES:
                    gap = VIG_STAGES[s]
                    in_batch_snap = output / gap / 'snapshot.json'
                    if in_batch_snap.exists():
                        stage_job['snapshot_dir'] = str(output / gap)
                try:
                    res = _run_one_stage(
                        s,
                        stage_job,
                        spec['files'],
                        stage_out,
                        lambda v, m, bp=base_pct, sp=span_pct: progress(bp + int(v * sp / 100), m),
                    )
                    stage_results[s] = res
                    progress(base_pct + span_pct, f'__STAGE__:{s}:done:{LABELS[s]} 计算完成')
                except Exception as exc:
                    failed_stages.add(s)
                    stage_results[s] = {
                        'status': 'failed',
                        'reason': str(exc),
                        'exception_type': type(exc).__name__,
                        'matching_diagnostic': getattr(exc, 'matching_diagnostic', None),
                    }
                    progress(base_pct + span_pct, f'__STAGE__:{s}:failed:{LABELS[s]} 失败：{exc}')
            payload = {'status': 'success', 'stage_results': plain(stage_results)}
            (output / 'run.json').write_text(json.dumps(payload, ensure_ascii=False), encoding='utf-8')
            return

        payload = _run_one_stage(stage, job, files, output, progress)
        (output / 'run.json').write_text(json.dumps(payload, ensure_ascii=False), encoding='utf-8')
    finally:
        if shared_holder[0] is not None:
            from .qt_worker_lifecycle import dispose_analysis_windows
            dispose_analysis_windows([shared_holder[0]])


def _entry_cache_key(entry):
    recipe_sig = json.dumps(plain(entry.recipe), sort_keys=True, ensure_ascii=False) if entry.recipe else ''
    reader_sig = json.dumps(plain(entry.reader), sort_keys=True, ensure_ascii=False) if entry.reader else ''
    result_sig = json.dumps(plain(entry.result), sort_keys=True, ensure_ascii=False) if entry.result else ''
    sha = entry.sha256 or (sha256_file(entry.path) if entry.path.exists() else '')
    return json.dumps([entry.role, entry.path.name, sha, recipe_sig, reader_sig, result_sig], ensure_ascii=False)


def _copy_and_hash(path, dest, expected, check):
    """Copy source file to dest in chunks while computing SHA-256 in a single disk read pass."""
    hasher = hashlib.sha256()
    with path.open('rb') as source, dest.open('wb') as destination:
        while block := source.read(8 * 1024 * 1024):
            check()
            hasher.update(block)
            destination.write(block)
    digest = hasher.hexdigest()
    if fingerprint(path) != tuple(expected):
        raise ValueError(f'{path.name} 写入尚未完成。')
    return digest


def checkpoint_stages(
    folder,
    selections,
    plans,
    reader,
    config,
    stages,
    progress,
    cancel,
    *,
    gap_tolerance_mm=DEFAULT_GAP_TOLERANCE_UM / 1000,
    zero_xy=False,
    angle_recipes=None,
    role_recipes=None,
    registration_mode='none',
    z_low_active_roles=None,
):
    """Execute one or more ready stages for one material in a single unpack + worker + zip cycle.

    Caller holds the material lock. Preserves a prior released group before invalidation,
    isolates per-stage failures so earlier succeeded stages are still saved, and returns
    ``{'done': [...], 'failed': {stage: reason}}``.
    """
    role_recipes = dict(role_recipes or {})
    angle_recipes = {**{r: role_recipes[r] for r in ANGLE_ROLES if r in role_recipes}, **(angle_recipes or {})}
    registration_mode = str(registration_mode or 'none')
    stage_list = [s for s in (stages or ()) if s is not None]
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
        entries = {e.role: e for e in restored}

    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        work = Path(tmp)
        cache = work / 'cache'
        cache.mkdir()
        prev_reports_dir = work / 'prev-reports'
        prev_reports_dir.mkdir()
        vig_reports_dir = work / 'vig-reports'
        vig_reports_dir.mkdir()
        prev_report_cache = dict(state.get('report_cache') or {})
        if target.exists():
            with zipfile.ZipFile(target) as archive:
                names_set = set(archive.namelist())
                for gap in THREE_STAGES:
                    if gap in state['done']:
                        (cache / gap).mkdir()
                        for name in CACHE:
                            with archive.open(cache_member(gap, name)) as src, (cache / gap / name).open('wb') as dst:
                                shutil.copyfileobj(src, dst)
                for vig_stage in VIG_STAGES:
                    member = vig_report_member(vig_stage)
                    if vig_stage in state['done'] and member in names_set:
                        dst = vig_reports_dir / f'{vig_stage}.png'
                        with archive.open(member) as src, dst.open('wb') as out_f:
                            shutil.copyfileobj(src, out_f)
                for role_key, info in list(prev_report_cache.items()):
                    member = info.get('member')
                    if member and member in names_set:
                        dst = prev_reports_dir / f'{role_key}.png'
                        with archive.open(member) as src, dst.open('wb') as out_f:
                            shutil.copyfileobj(src, out_f)
                        info['extracted_path'] = str(dst)
                    else:
                        prev_report_cache.pop(role_key, None)

        prior_entries = dict(entries)
        prior_sources = deepcopy(state['sources'])
        newly_copied_roles = set()
        changed = set()
        for role, selection in selections.items():
            if selection is None:  # use the last confirmed, archived source
                continue
            newly_copied_roles.add(role)
            path, expected = selection
            path = Path(path)
            if fingerprint(path) != tuple(expected):
                raise ValueError(f'{path.name} 已改变，请重新扫描。')
            dest = work / role / path.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            progress(5, f'复制并校验输入 · {path.relative_to(folder)}')
            digest = _copy_and_hash(path, dest, expected, check)
            old = state['sources'].get(role, {})
            relative = path.relative_to(folder).as_posix()
            if (digest, relative) != (old.get('sha256'), old.get('relative', old.get('name'))):
                changed.add(role)
            state['sources'][role] = dict(name=path.name, relative=relative, stamp=list(expected), sha256=digest,
                                          original_path=str(path.resolve()))
            entries[role] = WorkspaceFile(dest, reader=reader, sha256=digest, group=folder.name, role=role)

        if z_low_active_roles is not None:
            effective_z_low_active = set(z_low_active_roles)
        elif not stage_list:
            effective_z_low_active = {r for r in ZLOW_ROLES.values() if r in selections}
        else:
            # Only infer z_low toggle for VIG stages actually being executed in this call;
            # preserve existing z_low state for other completed VIG stages to avoid false invalidation.
            effective_z_low_active = set()
            for vs, zr in ZLOW_ROLES.items():
                if vs in stage_list:
                    if zr in selections:
                        effective_z_low_active.add(zr)
                elif state['done'].get(vs, {}).get('z_low_role_used'):
                    effective_z_low_active.add(zr)

        invalid = changed_stages(state, changed, plans, gap_tolerance_mm, config,
                                 zero_xy, angle_recipes, reader=reader, folder=folder,
                                 role_recipes=role_recipes, registration_mode=registration_mode,
                                 z_low_active_roles=effective_z_low_active)

        def save(active):
            report_dir = Path(tempfile.mkdtemp(prefix='reports-', dir=work))
            bindings, variants = report_recipe_bindings(entries, state, plans, angle_recipes)
            for role, binding in bindings.items():
                entries[role] = replace(entries[role], recipe=binding['recipe'])
            report_variants = [dict(stage=v['stage'], path=str(entries[v['role']].path),
                                    recipe=v['recipe'], reader=entries[v['role']].reader) for v in variants]
            entry_list = list(entries.values())
            report_inputs = [dict(path=str(e.path), recipe=e.recipe, reader=e.reader, result=e.result)
                             for e in entry_list]
            cached_entries = {}
            entry_keys = {}
            for idx, e in enumerate(entry_list):
                ckey = _entry_cache_key(e)
                entry_keys[idx] = ckey
                prev = prev_report_cache.get(e.role)
                if (prev and prev.get('cache_key') == ckey and prev.get('extracted_path')
                        and Path(prev['extracted_path']).exists()
                        and prev.get('summary_row') and len(prev['summary_row']) == 11):
                    cached_entries[str(idx)] = dict(
                        png_path=prev['extracted_path'],
                        summary_row=prev['summary_row'],
                        recipe=prev.get('recipe', e.recipe),
                    )
            progress(95, '生成工作组逐文件报告和汇总表')
            rendered = process_group(dict(stage='reports', entries=report_inputs, variants=report_variants,
                                          cached_entries=cached_entries), {}, report_dir,
                                     lambda _, message: progress(95, message), cancel,
                                     worker='vig_automation', idle_timeout=300)
            archived = [replace(entry, recipe=recipe)
                        for entry, recipe in zip(entry_list, rendered['recipes'], strict=True)]

            # Align VIG stage rows in summary.csv to the VIG engine (-image) sign convention.
            summary_csv_path = report_dir / 'summary.csv'
            summary_rows = list(rendered.get('summary_rows') or [])
            if summary_csv_path.exists():
                with summary_csv_path.open('r', encoding='utf-8-sig', newline='') as fh:
                    all_rows = list(csv.reader(fh))
                if len(all_rows) >= 2:
                    header, body = all_rows[0], all_rows[1:]
                    std3_idx = header.index('3σ (µm)') if '3σ (µm)' in header else None
                    quality_idx = header.index('结果质量') if '结果质量' in header else None
                    for idx, e in enumerate(archived):
                        if e.role in VIG_STAGES and idx < len(body):
                            meta = (e.result or {}).get('metadata') or {}
                            plane = meta.get('plane') or {}
                            if 'rx' in plane and 'ry' in plane:
                                body[idx][3] = float(plane['rx']) * 1e6
                                body[idx][4] = float(plane['ry']) * 1e6
                                if std3_idx is not None and 'std3' in plane and std3_idx < len(body[idx]):
                                    body[idx][std3_idx] = float(plane['std3']) * 1e6
                                q_col = quality_idx if quality_idx is not None else len(body[idx]) - 1
                                note = str(body[idx][q_col]).strip() if 0 <= q_col < len(body[idx]) else ''
                                tag = 'VIG像面(-image口径)'
                                if tag not in note and 0 <= q_col < len(body[idx]):
                                    body[idx][q_col] = f'{note}；{tag}' if note else tag
                    # Keep cached single-layer rows in their original schema.
                    summary_rows = [row[:] for row in body]
                    header.append('VIG Z (µm)')
                    for index, row in enumerate(body):
                        entry = archived[index] if index < len(archived) else None
                        plane = ((entry.result or {}).get('metadata') or {}).get('plane') if entry and entry.role in VIG_STAGES else None
                        row.append(-float(plane['z']) * 1e6 if plane and 'z' in plane else '')
                    with summary_csv_path.open('w', encoding='utf-8-sig', newline='') as fh:
                        writer = csv.writer(fh)
                        writer.writerow(header)
                        writer.writerows(body)

            # Update incremental report cache metadata in state.
            png_attachments = [name for name, _ in rendered['attachments']
                               if name.startswith('reports/') and not name.startswith('reports/by-stage/')]
            new_report_cache = {}
            for idx, e in enumerate(archived):
                if idx < len(png_attachments) and idx < len(summary_rows):
                    new_report_cache[e.role] = dict(
                        cache_key=entry_keys[idx],
                        member=png_attachments[idx],
                        summary_row=summary_rows[idx],
                        recipe=e.recipe,
                    )
            state['report_cache'] = new_report_cache
            state['reports_included'] = True
            state['source_report_version'] = SOURCE_REPORT_VERSION
            state['source_report_stages'] = {role: item['stage'] for role, item in bindings.items()}
            manifest = work / STATE
            manifest.write_text(json.dumps(state, ensure_ascii=False), encoding='utf-8')
            attachments = [(STATE, manifest)]
            attachments.extend((name, report_dir / filename) for name, filename in rendered['attachments'])
            for vig_stage in VIG_STAGES:
                vig_png = vig_reports_dir / f'{vig_stage}.png'
                if vig_stage in state['done'] and vig_png.exists():
                    attachments.append((vig_report_member(vig_stage), vig_png))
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
                angular_file = work / (LABELS[angle_stage].replace('/', '') + '.csv')
                pd.DataFrame(rows).fillna('').to_csv(angular_file, index=False, encoding='utf-8-sig')
                attachments.append((angular_file.name, angular_file))
                angles = angular['angles']
                with summary_csv_path.open('a', encoding='utf-8', newline='') as summary:
                    row += 1
                    csv.writer(summary).writerow((row, LABELS[angle_stage], '',
                        angles['rx_urad'], angles['ry_urad'], '', '', '', '', '', '独立拟合角度差', ''))
            for gap in THREE_STAGES:
                if gap in state['done']:
                    attachments.extend((cache_member(gap, n), cache / gap / n) for n in CACHE)
            progress(95, f'压缩并写入工作组 · {target.name}')
            write_group(target, archived, list(entries).index(active),
                        attachments=attachments, check_cancel=check)

        if invalid:
            history = target.parent / '历史版本'
            history.mkdir(exist_ok=True)
            progress(8, '备份上一版工作组')
            shutil.copyfile(target, history / (folder.name + '_' + uuid.uuid4().hex + '.zip'))
            for k in invalid:
                entries.pop(k, None)
                state['done'].pop(k, None)
                prev_report_cache.pop(k, None)
                (vig_reports_dir / f'{k}.png').unlink(missing_ok=True)
            state['plans'].update(plans)
            if not stage_list and entries:
                save(next(iter(entries)))
        if state['done'] and not reports_current(state) and target.exists() and not invalid:
            history = target.parent / '历史版本'
            history.mkdir(exist_ok=True)
            shutil.copyfile(target, history / (folder.name + '_报告参数修复前_' + uuid.uuid4().hex + '.zip'))
        if not stage_list:
            if entries and not invalid:
                save(next(reversed(entries)))
            return {'done': [], 'failed': {}}

        run = work / 'run'
        run.mkdir()
        stage_specs = []
        pre_failed = {}
        scheduled_before = set()
        stage_z_low_used = {}
        for s in stage_list:
            deps = stage_dependencies(s)
            if s in VIG_STAGES:
                gap = VIG_STAGES[s]
                if gap not in state['done'] and gap not in scheduled_before:
                    pre_failed[s] = '请先完成三层膜厚。'
                    continue
            files = {k: str(entries[k].path) for k in deps}
            readers = {k: entries[k].reader for k in deps}
            z_role = ZLOW_ROLES.get(s)
            use_z_low_role = bool(z_role and z_role in effective_z_low_active and z_role in entries)
            stage_z_low_used[s] = use_z_low_role
            if use_z_low_role:
                files[z_role] = str(entries[z_role].path)
                readers[z_role] = entries[z_role].reader
            stage_dir = run / s
            stage_dir.mkdir(parents=True, exist_ok=True)
            if s in VIG_STAGES:
                gap = VIG_STAGES[s]
                if gap in state['done'] and (cache / gap / CACHE[0]).exists():
                    for n in CACHE:
                        shutil.copyfile(cache / gap / n, stage_dir / n)
            stage_specs.append(dict(
                stage=s,
                recipe=plans.get(s),
                gap_tolerance_mm=gap_tolerance_mm,
                readers=readers,
                config=config,
                dependencies=deps,
                zero_xy=zero_xy,
                angle_recipes=angle_recipes,
                role_recipes=role_recipes,
                registration_mode=registration_mode,
                files=files,
            ))
            scheduled_before.add(s)

        succeeded = []
        failed = dict(pre_failed)
        last_active = None
        if stage_specs:
            progress(10, f'启动常驻计算进程（共 {len(stage_specs)} 个阶段）')
            try:
                batch_result = process_group(
                    dict(stage='batch', stages=stage_specs),
                    {},
                    run,
                    lambda value, message: progress(10 + int(value * .84), message),
                    cancel,
                    worker='vig_automation',
                    idle_timeout=300,
                )
            except Exception:
                report_path = run / 'run.json'
                if report_path.exists():
                    failure = json.loads(report_path.read_text(encoding='utf-8'))
                    diagnostic = failure.get('matching_diagnostic')
                    if diagnostic:
                        diagnostic = deepcopy(diagnostic)
                        diagnostic['calculation_error'] = str(failure.get('reason', '')).split('\n\n', 1)[0]
                        from .recipe_library import atomic_json
                        stage_tag = stage_specs[0]['stage']
                        destination = target.parent / ('VIG匹配诊断_' + stage_tag + '_' + uuid.uuid4().hex[:8] + '.json')
                        try:
                            atomic_json(destination, diagnostic)
                            progress(95, '匹配诊断已保存到本地：' + str(destination))
                        except OSError as error:
                            progress(95, '匹配诊断未能保存：' + str(error))
                raise
            stage_results = batch_result.get('stage_results') or {}
            for spec in stage_specs:
                s = spec['stage']
                deps = spec['dependencies']
                res = stage_results.get(s) or {'status': 'failed', 'reason': '阶段未返回结果'}
                if res.get('status') != 'success':
                    failed[s] = str(res.get('reason') or '阶段计算失败')
                    diagnostic = res.get('matching_diagnostic')
                    if diagnostic:
                        diagnostic = deepcopy(diagnostic)
                        diagnostic['calculation_error'] = failed[s].split('\n\n', 1)[0]
                        from .recipe_library import atomic_json
                        destination = target.parent / ('VIG匹配诊断_' + s + '_' + uuid.uuid4().hex[:8] + '.json')
                        try:
                            atomic_json(destination, diagnostic)
                            progress(95, '匹配诊断已保存到本地：' + str(destination))
                        except OSError as error:
                            progress(95, '匹配诊断未能保存：' + str(error))
                    continue

                stage_dir = run / s
                if s in ANGLE_STAGES:
                    done_info = dict(
                        estimated=False, partial=False, warning='',
                        angles=res['angles'], fits=res['fits'], source_recipes=res.get('source_recipes', {}),
                        dependencies=list(deps), angle_recipes={r: angle_recipes[r] for r in deps if r in angle_recipes},
                        sources={role: {**state['sources'][role],
                                        'relative': state['sources'][role].get('relative', entries[role].path.name)}
                                 for role in deps},
                    )
                    if any(r not in angle_recipes for r in deps):
                        done_info['direct_reader'] = reader_signature(reader)
                    state['done'][s] = done_info
                    last_active = deps[0]
                    succeeded.append(s)
                    continue

                if s in THREE_STAGES:
                    (cache / s).mkdir(exist_ok=True)
                    for n in CACHE:
                        shutil.copyfile(stage_dir / n, cache / s / n)
                if s in VIG_STAGES and (stage_dir / 'vig_report.png').exists():
                    shutil.copyfile(stage_dir / 'vig_report.png', vig_reports_dir / f'{s}.png')
                path = work / (LABELS[s] + '.csv')
                (stage_dir / 'points.csv').rename(path)
                res['details']['metadata']['source_names'] = {k: state['sources'][k]['name'] for k in deps}
                res['details']['metadata']['source_paths'] = {
                    k: state['sources'][k].get('relative', state['sources'][k]['name']) for k in deps}
                res['details']['metadata']['source_sha256'] = {k: state['sources'][k]['sha256'] for k in deps}
                entries[s] = WorkspaceFile(path, reader=result_reader(), result=res['details'],
                                           group=folder.name, role=s)
                quality = res['details']['quality']
                state['done'][s] = dict(
                    estimated=bool(quality.get('estimated')),
                    partial=bool(quality.get('partial')),
                    warning=quality.get('warning', ''),
                    dependencies=list(deps), zero_xy=zero_xy, xy_origin_method='scan_bbox_center',
                )
                if s in THREE_STAGES:
                    state['done'][s]['correspondence_version'] = 1
                    state['done'][s]['z_down_checked'] = True
                    state['done'][s]['has_z_down'] = bool(res['details']['metadata'].get('has_z_down'))
                if s in STAGES:
                    state.setdefault('gap_tolerances_mm', {})[s] = gap_tolerance_mm
                    metadata = res['details']['metadata']
                    state['done'][s].update(
                        source_recipes=metadata.get('source_recipes', {}),
                        mean_mm=metadata['metrics']['mean_z'],
                        matched_points=metadata['matched_points'],
                        stack_points=metadata['stack_points'],
                    )
                    if plans.get(s) is None:
                        state['done'][s]['role_recipes'] = {r: role_recipes[r] for r in deps if r in role_recipes}
                        state['done'][s]['registration_mode'] = registration_mode
                        if any(r not in role_recipes for r in deps):
                            state['done'][s]['direct_reader'] = reader_signature(reader)
                state['plans'].update(plans)
                if s in VIG_STAGES:
                    z_role = ZLOW_ROLES[s]
                    use_z = bool(stage_z_low_used.get(s, False))
                    state['done'][s]['vig_config'] = config
                    state['done'][s]['vig_engine_version'] = VIG_ZLOW_SCHEMA_VERSION
                    state['done'][s]['z_low_role_used'] = use_z
                    if use_z:
                        state['done'][s]['z_low_recipe'] = role_recipes.get(z_role)
                    vig_summary = res['details']['metadata'].get('vig_summary')
                    if vig_summary:
                        state['done'][s]['vig_summary'] = vig_summary
                last_active = s
                succeeded.append(s)

        if failed:
            kept_roles = set()
            for done_stage, done_info in state['done'].items():
                kept_roles.update(stage_dependencies(done_stage))
                zr = ZLOW_ROLES.get(done_stage)
                if zr and done_info.get('z_low_role_used'):
                    kept_roles.add(zr)
            for role in newly_copied_roles:
                if role not in kept_roles:
                    if role in prior_entries:
                        entries[role] = prior_entries[role]
                    else:
                        entries.pop(role, None)
                    if role in prior_sources:
                        state['sources'][role] = prior_sources[role]
                    else:
                        state['sources'].pop(role, None)

        if succeeded or invalid or (state['done'] and not reports_current(state)):
            active_key = last_active if (last_active and last_active in entries) else (next(reversed(entries)) if entries else None)
            if active_key is not None:
                save(active_key)
        return {'done': succeeded, 'failed': failed}


def checkpoint(folder, selections, plans, reader, config, stage, progress, cancel, *, gap_tolerance_mm=DEFAULT_GAP_TOLERANCE_UM / 1000,
               zero_xy=False, angle_recipes=None, role_recipes=None, registration_mode='none', z_low_active_roles=None):
    """Single-stage checkpoint wrapper over checkpoint_stages() for backward compatibility."""
    outcome = checkpoint_stages(
        folder, selections, plans, reader, config,
        [] if stage is None else [stage],
        progress, cancel,
        gap_tolerance_mm=gap_tolerance_mm,
        zero_xy=zero_xy,
        angle_recipes=angle_recipes,
        role_recipes=role_recipes,
        registration_mode=registration_mode,
        z_low_active_roles=z_low_active_roles,
    )
    if stage is not None and stage in outcome['failed']:
        raise ValueError(outcome['failed'][stage])
    return outcome


def parse_material_codes(text):
    """Split comma/semicolon/newline-separated material codes while preserving order."""
    import re
    seen = set()
    codes = []
    for token in re.split(r'[,，;；\r\n]+', str(text or '')):
        code = token.strip()
        if code and code not in seen:
            seen.add(code)
            codes.append(code)
    return codes


def recent_material_dirs(root, limit=15):
    """List top-N most recently modified direct subdirectories without recursing into history."""
    root_path = Path(root)
    if not root_path.is_dir():
        return []
    entries = []
    skip = {'分析结果', '历史版本'}
    with os.scandir(root_path) as it:
        for entry in it:
            if entry.name.startswith('.') or entry.name in skip:
                continue
            try:
                if entry.is_dir(follow_symlinks=False):
                    entries.append((entry.name, entry.stat(follow_symlinks=False).st_mtime))
            except OSError:
                continue
    entries.sort(key=lambda item: item[1], reverse=True)
    return entries[:max(1, int(limit))]


def resolve_candidate(options, policy='ask', old=None):
    """Resolve multi-candidate file selection according to policy: 'ask' | 'latest' | 'retest'."""
    if not options:
        return None
    if len(options) == 1:
        return next(iter(options))
    if policy == 'ask':
        return None

    def item_meta(item):
        name, val = item
        if val is not None:
            path, stamp = val
            try:
                return int(stamp[1]), Path(path).stem, name
            except Exception:
                return 0, Path(str(path)).stem, name
        if old:
            try:
                return int(old['stamp'][1]), Path(old.get('relative', old['name'])).stem, name
            except Exception:
                return 0, Path(old.get('name', name)).stem, name
        return -1, name, name

    all_items = list(options.items())
    if policy == 'retest':
        retest_items = [item for item in all_items if '复测' in item_meta(item)[1]]
        if retest_items:
            return max(retest_items, key=lambda it: (item_meta(it)[0], it[1] is None, item_meta(it)[1]))[0]
    return max(all_items, key=lambda it: (item_meta(it)[0], it[1] is None, item_meta(it)[1]))[0]


def run_material_once(
    folder,
    *,
    keywords=None,
    plans=None,
    reader=None,
    vig_config=None,
    gap_tolerance_mm=DEFAULT_GAP_TOLERANCE_UM / 1000,
    zero_xy=False,
    angle_recipes=None,
    role_recipes=None,
    registration_mode='none',
    candidate_policy='latest',
    progress=None,
    cancel=None,
):
    """Headless single-shot orchestrator for one material directory with multi-stage batching & failure isolation."""
    folder = Path(folder)
    keywords = dict(keywords or KEYWORDS)
    plans = dict(plans or {k: None for k in STAGES})
    reader = dict(reader or {'input': {}, 'units': {'x_unit': 'mm', 'y_unit': 'mm', 'z_unit': 'mm'},
                             'large_file': {'auto_sample': False, 'mode': 'full'}})
    role_recipes = dict(role_recipes or {})
    angle_recipes = {**{r: role_recipes[r] for r in ANGLE_ROLES if r in role_recipes}, **(angle_recipes or {})}
    registration_mode = str(registration_mode or 'none')
    progress = progress or (lambda *a: None)
    cancel = cancel or threading.Event()

    if not folder.is_dir():
        return {'material': folder.name, 'status': 'missing', 'done': [], 'failed': {'folder': '物料目录不存在'}, 'ambiguous': []}

    target = group_path(folder)
    failed = {}
    ambiguous = []

    while not cancel.is_set():
        state = read_state(target)
        found = candidates(folder, keywords)
        selected = {}
        changed = set()
        used = {}
        available = {role for role, paths in found.items() if paths}
        ambiguous = []
        for role in keywords:
            old = state['sources'].get(role)
            archived = old.get('relative', old['name']) if old else None
            if archived and not matches_role(Path(archived).stem, role, keywords[role]):
                old = archived = None
            if old:
                available.add(role)
            options = {}
            for path in found[role]:
                stamp = fingerprint(path)
                relative = path.relative_to(folder).as_posix()
                if old and relative == archived and list(stamp) == old['stamp']:
                    continue
                options[relative] = (path, stamp)
            if old:
                options['已归档 · ' + archived] = None
            chosen = resolve_candidate(options, candidate_policy, old=old)
            if chosen is None and options:
                ambiguous.append(role)
                continue
            if chosen is not None:
                selected[role] = options[chosen]
                if options[chosen]:
                    path = options[chosen][0]
                    changed.add(role)
                else:
                    path = folder / archived
                if path in used:
                    raise ValueError(f'{path.name} 同时匹配 {LABELS[used[path]]} 和 {LABELS[role]}，请修改关键词。')
                used[path] = role

        z_low_active_roles = {r for r in ZLOW_ROLES.values() if r in selected}
        dirty = changed_stages(
            state, changed, plans, gap_tolerance_mm, vig_config, zero_xy, angle_recipes,
            reader=reader, folder=folder, role_recipes=role_recipes,
            registration_mode=registration_mode, z_low_active_roles=z_low_active_roles,
        )
        done = {s for s in (*STAGES, *VIG_STAGES, *ANGLE_STAGES)
                if s in state['done'] and s not in dirty and set(stage_dependencies(s)) <= available}

        # Collect all runnable stages in topological order for a single batched execution
        batch_stages = []
        for k in STAGES:
            if k not in done and k not in failed and set(stage_dependencies(k)) <= selected.keys():
                batch_stages.append(k)
        if vig_config:
            for k, gap in VIG_STAGES.items():
                if (gap in done or gap in batch_stages) and k not in done and k not in failed and set(stage_dependencies(k)) <= selected.keys():
                    batch_stages.append(k)
        for k, roles in ANGLE_STAGES.items():
            if k not in done and k not in failed and set(roles) <= selected.keys():
                batch_stages.append(k)

        needs_sync = bool(dirty or (state['done'] and not reports_current(state)))
        if not batch_stages and not needs_sync:
            break

        if batch_stages:
            needed_roles = set()
            for s in batch_stages:
                needed_roles.update(stage_dependencies(s))
                z_r = ZLOW_ROLES.get(s)
                if z_r and z_r in selected:
                    needed_roles.add(z_r)
            batch_selected = {r: selected[r] for r in needed_roles if r in selected}
        else:
            batch_selected = selected

        try:
            outcome = checkpoint_stages(
                folder, batch_selected, plans, reader, vig_config, batch_stages, progress, cancel,
                gap_tolerance_mm=gap_tolerance_mm, zero_xy=zero_xy, angle_recipes=angle_recipes,
                role_recipes=role_recipes, registration_mode=registration_mode,
                z_low_active_roles=z_low_active_roles,
            )
            failed.update(outcome.get('failed') or {})
        except Exception as exc:
            failed['save' if not batch_stages else batch_stages[0]] = str(exc)
            break
        break

    final_state = read_state(target)
    return {
        'material': folder.name,
        'archive': str(target) if target.exists() else '',
        'status': 'partial_error' if failed else ('ambiguous' if ambiguous else 'ok'),
        'done': sorted(final_state.get('done', {}).keys()),
        'failed': failed,
        'ambiguous': ambiguous,
    }
