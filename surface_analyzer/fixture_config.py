"""UI-independent adjustment recipe validation."""
from dataclasses import asdict
import numpy as np
from .adjustment import Plane, SupportPoint


def default_fixture():
    return {'enabled': True, 'target_mode': 'reference_surface',
            'reference_origin_mode': 'support_centroid',
            'reference_origin_x_mm': 0., 'reference_origin_y_mm': 0.,
            'target_rx_urad': 0., 'target_ry_urad': 0., 'target_z0_um': 0.,
            'supports': [asdict(SupportPoint(f'P{i}', x, y, 100, 0, 500))
                         for i, (x,y) in enumerate([(-80,-50),(80,-50),(0,70)], 1)],
            'quantization': {'enabled': False, 'mode': 'fixed_step', 'default_step_um': 5.},
            'coplanarity_warn_um': 5.}


def validate_fixture(data):
    """Validate before any UI/Recipe mutation; empty editing layouts are allowed."""
    if not isinstance(data, dict):
        raise ValueError('装调配置必须为对象')
    cfg = default_fixture()
    cfg.update(data)
    if cfg['target_mode'] not in ('reference_surface', 'custom'):
        raise ValueError('未知装调目标')
    if cfg['reference_origin_mode'] not in ('support_centroid','coordinate_origin','custom'):
        raise ValueError('未知装调原点')
    for key in ('reference_origin_x_mm','reference_origin_y_mm','target_rx_urad',
                'target_ry_urad','target_z0_um','coplanarity_warn_um'):
        cfg[key] = float(cfg[key])
        if not np.isfinite(cfg[key]) or abs(cfg[key]) > 1e9:
            raise ValueError(f'无效装调数值：{key}')
    if cfg['coplanarity_warn_um'] < 0:
        raise ValueError('共面性阈值不能小于0')
    Plane.from_pose(cfg['target_rx_urad'],cfg['target_ry_urad'],cfg['target_z0_um'],
                    (cfg['reference_origin_x_mm'],cfg['reference_origin_y_mm']))
    q = {'enabled': False, 'mode': 'fixed_step', 'default_step_um': 5.}
    q.update(cfg['quantization'])
    q['default_step_um'] = float(q['default_step_um'])
    if q['mode'] != 'fixed_step' or not 0 < q['default_step_um'] <= 1e9:
        raise ValueError('无效垫片量化模式或步进')
    cfg['quantization'] = q
    points=[]
    for raw in cfg['supports']:
        p=dict(raw)
        if 'shim_step_um' in p:
            p['step_um']=p.pop('shim_step_um')
        for key in ('x_mm','y_mm','base_shim_um','min_shim_um','max_shim_um'):
            p[key]=float(p[key])
        if p.get('step_um') is not None:p['step_um']=float(p['step_um'])
        point=SupportPoint(**p)
        if not point.name.strip():
            raise ValueError('调整点名称不能为空')
        values=(point.x_mm,point.y_mm,point.base_shim_um,point.min_shim_um,point.max_shim_um)
        if not all(np.isfinite(float(v)) for v in values):
            raise ValueError('调整点必须为有限数值')
        if point.min_shim_um > point.max_shim_um:
            raise ValueError('最小厚度不能大于最大厚度')
        if point.step_um is not None and (not np.isfinite(point.step_um) or point.step_um <= 0):
            raise ValueError('步进必须大于0')
        points.append(asdict(point))
    if len({p['name'] for p in points}) != len(points):
        raise ValueError('调整点名称不能重复')
    cfg['supports']=points
    return cfg
