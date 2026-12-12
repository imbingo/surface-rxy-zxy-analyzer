"""Named metrology features and right-handed datum alignment."""
from dataclasses import dataclass
import numpy as np

from .engine import fit_center, fit_plane


@dataclass
class Feature:
    kind: str
    frame_id: str
    point: np.ndarray
    direction: np.ndarray | None = None
    preview: np.ndarray | None = None


def unit(vector):
    length = np.linalg.norm(vector)
    if not np.isfinite(length) or length <= 1e-10:
        raise ValueError('所选特征重合或方向退化。')
    return vector / length


def measured(kind, snapshot):
    xyz = snapshot['xyz']
    if snapshot['import_info'].get('sampled'):
        raise ValueError('建系特征需要完整测点，当前选区仅含抽样点。')
    point = xyz.mean(axis=0)
    direction = None
    if kind == '平面':
        plane = fit_plane(xyz)
        point, direction = plane.centroid_mm, plane.normal
    elif kind == '直线':
        if len(xyz) < 2:
            raise ValueError('拟合直线至少需要两个点。')
        delta = xyz - point
        values, vectors = np.linalg.eigh(delta.T @ delta)
        if values[-1] <= 0 or values[-1] - values[-2] <= values[-1] * 1e-6:
            raise ValueError('测点没有唯一的主方向。')
        direction = vectors[:, -1]
        if direction[np.argmax(abs(direction))] < 0:
            direction = -direction
    else:
        point = fit_center(xyz, 'sphere' if kind == '球' else 'circle')['center_mm']
        if kind == '圆':
            direction = fit_plane(xyz).normal
    preview = xyz[np.linspace(0, len(xyz)-1, min(len(xyz), 512), dtype=int)]
    return Feature(kind, snapshot['frame_id'], point, direction, preview)


def constructed(kind, features):
    a, b = features[:2]
    planes = ('平面', '三点平面', '两面中面（和）', '两面中面（差）')
    if kind == '两点中点':
        return Feature(kind, a.frame_id, (a.point+b.point)/2)
    if kind.startswith(('方向角平分', '两面中面')):
        if a.direction is None or b.direction is None:
            raise ValueError('请选择两个有方向的特征。')
        na, nb = unit(a.direction), unit(b.direction)
        sign = -1 if kind.endswith('（差）') else 1
        direction = unit(na+sign*nb)
        point = (a.point+b.point)/2
        if kind.startswith('两面中面'):
            if a.kind not in planes or b.kind not in planes:
                raise ValueError('中面需要两个平面特征。')
            distance = (na@a.point+sign*(nb@b.point))/np.linalg.norm(na+sign*nb)
            point = point+(distance-direction@point)*direction
        return Feature(kind, a.frame_id, point, direction)
    if kind == '方向投影到平面':
        if a.direction is None or b.kind not in planes:
            raise ValueError('第一项选择方向特征，第二项选择投影平面。')
        normal = unit(b.direction)
        direction = unit(a.direction-(a.direction@normal)*normal)
        point = a.point-((a.point-b.point)@normal)*normal
        return Feature(kind, a.frame_id, point, direction)
    if kind == '三中心拟合线':
        line = measured('直线', dict(xyz=np.array([f.point for f in features]),
                                    frame_id=a.frame_id, import_info={}))
        return Feature(kind, line.frame_id, line.point, line.direction)
    if kind == '两面交线':
        if any(f.kind not in planes for f in features):
            raise ValueError('请选择两个平面。')
        normals = np.stack([a.direction, b.direction])
        cross = np.cross(*normals)
        if np.linalg.norm(cross) < 1e-5:
            raise ValueError('两平面近似平行，交线不稳定。')
        point = np.linalg.lstsq(normals, [a.direction @ a.point, b.direction @ b.point], rcond=None)[0]
        direction = unit(cross)
    else:
        point, direction = a.point, unit(b.point - a.point)
        if kind == '三点平面':
            cross = np.cross(direction, unit(features[2].point - point))
            if np.linalg.norm(cross) < 1e-5:
                raise ValueError('三个特征点近似共线。')
            direction = unit(cross)
    return Feature(kind, a.frame_id, point, direction)


def alignment(primary, secondary, first, second):
    i, j = ('XYZ'.index(axis[-1]) for axis in (first, second))
    if i == j:
        raise ValueError('主轴与面内轴请选择不同坐标轴。')
    u = unit(primary) * (-1 if first.startswith('-') else 1)
    v = unit(secondary) * (-1 if second.startswith('-') else 1)
    projected = v - (u @ v) * u
    if np.linalg.norm(projected) < 1e-5:
        raise ValueError('两个方向近似平行，无法确定绕主轴的转角。')
    rows = np.empty((3, 3))
    rows[i], rows[j] = u, unit(projected)
    rows[3-i-j] = np.cross(rows[i], rows[j]) * (1 if (j-i) % 3 == 1 else -1)
    return rows


def resolve_origin(basis, keys, features):
    """Intersect three independent datum constraints in machine coordinates."""
    rows, values = [], []
    for axis, key in enumerate(keys):
        if key == 'machine':
            row, value = basis[axis], 0.
        else:
            if key not in features:
                raise ValueError('原点约束来源已移除，请重新选择。')
            feature = features[key]
            row = (unit(feature.direction) if feature.kind in
                   ('平面', '三点平面', '两面中面（和）', '两面中面（差）') else basis[axis])
            value = row @ feature.point
        rows.append(row)
        values.append(value)
    rows = np.asarray(rows)
    if np.linalg.cond(rows) > 1e6:
        raise ValueError('原点的三个约束不独立或接近平行，请更换来源。')
    return np.linalg.solve(rows, values)
