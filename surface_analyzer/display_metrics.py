"""Single-layer display/acceptance metrics. Population sigma (ddof=0).

Raw mode retains the existing best-fit-plane normal PV/RMS. Residual modes
measure the displayed residual itself: no second detrend for PV or RMS.
Physical Z stays mm here, including Mean Z and specification values.
"""
import numpy as np
from .analysis_core import AnalysisCore
from .polynomial import evaluate_polynomial_surface, fit_polynomial_surface

SINGLE_ITEMS = (
    ('mean_z', 'Mean Z', 'mm'), ('pv', 'PV', 'µm'), ('rms','RMS','µm'),
    ('ttv', 'TTV·Z极差', 'µm'), ('rx', '|Rx|', 'µrad'),
    ('ry', '|Ry|', 'µrad'), ('std3', '3σ', 'µm'), ('p97_half', 'P97/2', 'µm'),
)


def normalize_single_config(data=None):
    from .judgment_core import _finite
    data = data if isinstance(data, dict) else {}
    keys = [item[0] for item in SINGLE_ITEMS]
    visible = data.get('visible', keys)
    if not isinstance(visible, list) or any(k not in keys for k in visible):
        raise ValueError('单层显示指标列表无效')
    limits = data.get('limits', {})
    if not isinstance(limits, dict):
        raise ValueError('单层指标规格必须为对象')
    result = {}
    for key in keys:
        value = limits.get(key)
        result[key] = _finite(value)
        if value is not None and (isinstance(value, bool) or result[key] is None or result[key] < 0):
            raise ValueError('单层指标上限必须为非负有限数或空值')
    basis = data.get('p97_half_basis')
    mean_rule = data.get('mean_z_rule')
    if result['p97_half'] is None:
        basis = 'plane_normal_residual'
    if result['mean_z'] is None:
        mean_rule = 'absolute'
    return dict(visible=[key for key in keys if key in visible], limits=result,
                p97_half_basis=basis if basis=='plane_normal_residual' else 'review',
                mean_z_rule=mean_rule if mean_rule in ('absolute','upper') else 'review')


def metric_metadata(config, mode):
    rules = normalize_single_config(config)
    basis = rules['p97_half_basis']
    if basis != 'review' and mode != 'raw':
        basis = 'vertical_' + mode
    return dict(p97_half_basis=basis, mean_z_rule=rules['mean_z_rule'])


def metric_help(key,mode='raw',mean_rule='absolute',p97_half_basis='plane_normal_residual'):
    vertical = '显示面型的竖直 Z 残差，不再次去形'
    if mode=='residual_1':
        vertical += '。同一拟合平面下为法向残差的 1/cosθ 倍'
    basis = '最佳拟合平面法向残差' if mode=='raw' else vertical
    z = '原始 Z（含倾斜）' if mode=='raw' else vertical
    mean = {'absolute':'按均值绝对值判上限','upper':'仅判带符号上限，负值不受限',
            'review':'旧规格待确认，暂停判定'}[mean_rule]
    if key=='p97_half' and p97_half_basis=='review':
        basis += '。旧规格待复核，暂停判定'
    return {
        'mean_z':f'有效点高度均值 ΣZ/N（mm）。{mean}。{z}',
        'pv':f'最大值减最小值（µm）。{basis}',
        'rms':f'均方根 √(Σr²/N)（µm）。{basis}',
        'p97_half':f'中央 97% 半极差 (P98.5 − P1.5)/2（µm），线性分位数。{basis}',
        'std3':f'3 × 总体标准差（µm，ddof=0）。{z}',
        'ttv':f'最高 Z 减最低 Z（µm）。{z}',
        'rx':f'Rx = atan(∂Z/∂Y)（µrad）。拟合斜率，按绝对值判定。{z}',
        'ry':f'Ry = atan(−∂Z/∂X)（µrad）。拟合斜率，按绝对值判定。{z}',
    }[key] + '。使用选区内有效点，等于上限通过。'



def display_metrics(x, y, z_mm, mode='raw', model=None):
    x, y, z = (np.asarray(v, dtype=float) for v in (x, y, z_mm))
    if mode != 'raw':
        order = int(mode.rsplit('_', 1)[1])
        model = model or fit_polynomial_surface(x, y, z, order)
        z = z - evaluate_polynomial_surface(model, x, y)
    metrics = AnalysisCore.compute_plane_metrics(x, y, z)
    if mode != 'raw':
        metrics['pv'] = float(np.ptp(z) * 1000.)
        metrics['rms'] = float(np.sqrt(np.mean(z**2)) * 1000.)
    metrics['std3'] = float(3 * np.std(z, ddof=0) * 1000.)
    residual = z
    if mode == 'raw':
        a,b = metrics['a'],metrics['b']
        residual = ((z-z.mean())-a*(x-x.mean())-b*(y-y.mean()))/np.sqrt(1+a*a+b*b)
    low, high = np.percentile(residual, [1.5, 98.5])
    metrics['p97_half'] = float((high-low)*500.)
    metrics['display_mode'] = mode
    return metrics


def judge_single(values, config):
    from .judgment_core import _finite
    config = normalize_single_config(config)
    items = []
    for key, label, unit in SINGLE_ITEMS:
        limit = config['limits'][key]
        if key not in config['visible'] or limit is None:
            continue
        value = _finite((values or {}).get(key))
        rule = config['mean_z_rule']
        if key=='mean_z':
            label = '|Mean Z|' if rule=='absolute' else ('Mean Z（单边上限）' if rule=='upper' else 'Mean Z')
        if ((key=='p97_half' and config['p97_half_basis']=='review')
                or (key=='mean_z' and rule=='review')):
            value = None
            label += ' · 旧规格待复核'
        absolute = key in ('rx', 'ry') or (key=='mean_z' and rule=='absolute')
        compared = abs(value) if value is not None and absolute else value
        items.append(dict(key=key, label=label, unit=unit, value=value,
                          limit=limit, ok=None if value is None else compared <= limit))
    failed = [item['key'] for item in items if item['ok'] is False]
    verdict = ('unset' if not items else 'fail' if failed else
               'pending' if any(i['ok'] is None for i in items) else 'pass')
    return dict(verdict=verdict, items=items, failed=failed)
