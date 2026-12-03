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
    if kind == '两面交线':
        if any(f.kind not in ('平面', '三点平面') for f in features):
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
