"""Headless execution of saved point-table recipes. Never starts a GUI."""
from dataclasses import dataclass
from pathlib import Path
import threading

import numpy as np
import pandas as pd

from .analysis_core import AnalysisCore
from .composite_recipe import COMPOSITE_TYPE, required_roles, validate_single_snapshot
from .config import MISSING_TEXT_TOKENS
from .delimited_text import detect_delimiter, tokenize_delimited_line
from .display_metrics import display_metrics, judge_single, metric_metadata
from .gap_core import calculate_thickness
from .judgment_core import judge_measurements
from .parallel_core import compare_records
from .recipe_library import validate_recipe
from .roi_geometry import ManualRegions
from .task_control import check_task_control
from .version import APP_VERSION


@dataclass
class RecipeResult:
    report: dict
    records: dict
    result: dict

    def to_dict(self):
        """Only the small JSON report crosses the CLI boundary."""
        return self.report


def _check_supported(recipe):
    if (recipe.get('derived_columns') or recipe.get('worksheet')
            or recipe.get('manual_deletion', {}).get('operations')
            or recipe.get('image_location')
            or any(a.startswith('MARK2D(') for a in recipe.get('transform_pipeline', []))
            or any(r.get('type') in ('smart_face', 'optical_region')
                   for r in recipe.get('roi', {}).get('shapes', []))):
        raise ValueError('公式、手动删点、智能抓面或图像定位需在桌面工作区执行')
    validate_single_snapshot(recipe)
    settings = recipe['input']
    if settings['layout_mode'] != 'point_table':
        raise ValueError('无界面 Recipe 当前仅支持带表头的坐标点表')
    for axis in 'xyz':
        unit = settings.get(axis + '_unit_override', 'auto')
        if unit not in ('auto', recipe['units'][axis + '_unit']):
            raise ValueError('导入单位与列单位不一致，请在主控确认映射')


def _read_table(path, recipe, cancel):
    settings, limits = recipe['input'], recipe['large_file']
    columns = [recipe['column_mapping'][a + '_col'] for a in 'xyz']
    before = path.stat()
    if limits['auto_sample'] and before.st_size >= limits['threshold_mb'] * 1024**2:
        raise ValueError('文件达到抽样阈值，请用桌面工作区确认抽样策略')
    encoding = settings['encoding']
    if encoding == 'auto':
        encoding = 'utf-8-sig'
    start = int(settings['search_start_row'])
    chunks = []
    count = 0
    with path.open(encoding=encoding) as stream:
        for i, line in enumerate(stream):
            if i % 256 == 0:
                check_task_control(cancel)
            if i < max(0, start - 1) or not line.strip():
                continue
            sep = settings['delimiter']
            if sep == 'auto':
                sep = detect_delimiter(line)
            names = tokenize_delimited_line(line, sep)
            if all(name in names for name in columns):
                break
        else:
            raise ValueError(f'{path.name} 缺少列或表头 {columns}')
        if len(set(names)) != len(names) or '' in names:
            raise ValueError('表头有重复或空列名，无法可靠定位')
        if len(sep) == 1 and not sep.isascii():
            raise ValueError('全角分隔符请使用桌面导入')
        reader = pd.read_csv(stream, names=names, header=None,
                             sep=r'\s+' if sep == 'whitespace' else sep,
                             na_values=list(MISSING_TEXT_TOKENS), keep_default_na=False,
                             chunksize=65536, float_precision='round_trip')
        with reader:
            for chunk in reader:
                check_task_control(cancel)
                count += len(chunk)
                if limits['auto_sample'] and count > limits['import_limit']:
                    raise ValueError('超过 Recipe 导入点数上限，未进行抽样')
                if not isinstance(chunk.index, pd.RangeIndex):
                    raise ValueError('数据列数与表头不符')
                chunks.append(chunk[columns].replace(r'^\s*$', np.nan, regex=True)
                              .to_numpy(dtype=float))
    if not chunks:
        raise ValueError('点表无数据')
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError('读取期间源文件发生变化')
    data = np.concatenate(chunks)
    scale = {'mm': 1., 'µm': .001, 'nm': .000001}
    data *= [scale[recipe['units'][a + '_unit']] for a in 'xyz']
    return data


def _layer(path, recipe, cancel):
    data = _read_table(path, recipe, cancel)
    finite = np.flatnonzero(np.isfinite(data).all(axis=1))
    if len(finite) < 3:
        raise ValueError('有效测点不足 3 个')
    pipeline = recipe.get('transform_pipeline', [])
    x, y, z = AnalysisCore._apply_transform_pipeline(*data[finite].T, pipeline)
    roi = recipe['roi']
    idx = np.flatnonzero(ManualRegions()._manual_roi_domain_mask(
        x, y, z, roi['shapes'], enabled=roi['enabled'], cancel_event=cancel))
    roi_count = len(idx)
    if roi_count < 3:
        raise ValueError('ROI 有效测点不足 3 个')
    f = recipe['filter']
    mode = recipe.get('display', {}).get('surface_mode', 'raw')
    order = int(mode.rsplit('_', 1)[1]) if mode.startswith('residual_') else 1
    keep = AnalysisCore.filter_keep_mask(
        x[idx], y[idx], z[idx], f['mode_index'], k=f['neighbor_k'],
        threshold_mm=f['threshold_um'] * .001, sigma_k=f['sigma_k'],
        sigma_iters=f['sigma_iters'], sigma_residual_order=f['sigma_residual_order'],
        detrend_order=order, cancel_event=cancel)
    warnings = []
    if keep.sum() < 3:
        warnings.append('滤波后不足 3 点，按主控规则回退至滤波前')
    else:
        idx = idx[keep]
    x, y, z = x[idx], y[idx], z[idx]
    if f['mode_index'] == 4:
        z = AnalysisCore.spatial_gaussian_filter(
            x, y, z, sigma_mm=f['gaussian_sigma_mm'], cancel_event=cancel)
    check_task_control(cancel)
    metrics = display_metrics(x, y, z)
    shown = metrics if mode == 'raw' else display_metrics(x, y, z, mode)
    rules = metric_metadata(recipe.get('single_metrics'),mode)
    summary = dict(mean_z_rule=rules['mean_z_rule'], p97_half_basis=rules['p97_half_basis'],
                   name=path.name, input_points=len(data), finite_points=len(finite),
                   roi_points=roi_count, fitted_points=len(idx),
                   metrics=_metrics(metrics), displayed=_metrics(shown), display_mode=mode,
                   judgment=judge_single(shown, recipe.get('single_metrics')), warnings=warnings)
    return dict(name=path.name, source_path=str(path), x=x, y=y, z=z, metrics=metrics,
                source_indices=finite[idx], pipeline=pipeline, roi=roi, filter=f,
                single_recipe=recipe), summary


def _metrics(values):
    return {k: float(v) for k, v in values.items() if k not in ('coeffs', 'display_mode')}


def run_recipe(recipe, files, *, cancel_event=None, progress=None):
    """Run an exported snapshot with exact role names. Single-layer role is 'single'."""
    cancel = cancel_event if cancel_event is not None else threading.Event()

    def report(value, message):
        if progress:
            progress(value, message)
        check_task_control(cancel)

    report(0, '校验 Recipe')
    composite = recipe.get('recipe_type') == COMPOSITE_TYPE
    if recipe.get('recipe_type') not in (None, COMPOSITE_TYPE, 'SurfaceRxyZxyAnalyzerRecipe'):
        raise ValueError('此 Recipe 类型请使用桌面工作区')
    module = recipe['module'] if composite else 'single'
    if module not in ('single', 'thickness', 'parallelism') or (composite and module == 'single'):
        raise ValueError('此组合类型请使用桌面工作区')
    if composite:
        validate_recipe(recipe)
    roles = required_roles(recipe) if composite else ('single',)
    if set(files) != set(roles):
        raise ValueError(f'文件角色必须为 {roles}')
    paths = {key: Path(files[key]).expanduser().resolve() for key in roles}
    if len(set(paths.values())) != len(roles):
        raise ValueError('同一文件不能用于多个角色')
    layers = recipe['roles'] if composite else {'single': recipe}
    for layer in layers.values():
        _check_supported(layer)
    records, summaries = {}, {}
    for i, role in enumerate(roles):
        report(5 + 55*i//len(roles), f'{role} 导入、姿态、ROI 与滤波')
        records[role], summaries[role] = _layer(paths[role], layers[role], cancel)
    report(62, '合并结果')
    summary = dict(version=APP_VERSION, module=module, layers=summaries,
                   units=dict(x='mm', y='mm', z='mm', mean_z='mm', pv='µm', rms='µm',
                              std3='µm', p97_half='µm', ttv='µm', rx='µrad', ry='µrad',
                              drx='µrad', dry='µrad', angle='µrad', step_height='mm'))
    spec = recipe.get('calculation', {}).get('judgment', {})
    if module == 'single':
        result = records['single']
        summary.update(metrics=summaries['single']['metrics'], judgment=summaries['single']['judgment'],
                       **{k:summaries['single'][k] for k in ('p97_half_basis','mean_z_rule')})
    elif module == 'parallelism':
        result = compare_records(records['base'], records['measure'])
        summary.update(metrics=result, judgment=judge_measurements(
            {'parallel': result['angle']}, spec, 'parallel'))
    else:
        result, _ = calculate_thickness(records, recipe['registration'], report, cancel)
        metrics = _metrics(result['plane_metrics'])
        summary.update(metrics=metrics, matched_points=len(result['z']),
                       offsets_mm={k: [records[k]['offset_x'], records[k]['offset_y']]
                                   for k in roles[1:]},
                       judgment=judge_measurements(metrics, spec, 'surface'))
    summary['sampled'] = False
    summary['output_format'] = 'metrics_json'
    report(100, '计算完成')
    return RecipeResult(summary, records, result)
