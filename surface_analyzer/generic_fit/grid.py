"""Bounded piecewise-linear interpolation in a single measurement frame (mm)."""
import numpy as np
from scipy.spatial import Delaunay, QhullError, cKDTree

MAX_INPUT = 50000
MAX_NODES = 1000000


def layout(xy, spacing, bounds=None):
    step = np.asarray(spacing, dtype=float)
    if step.shape != (2,) or not np.isfinite(step).all() or min(step) <= 0:
        raise ValueError('X、Y 间距必须为有限正数。')
    if bounds is None:
        with np.errstate(over='ignore'):
            q = np.array([xy.min(axis=0), xy.max(axis=0)]) / step
        if not np.isfinite(q).all() or abs(q).max() > 1e12:
            raise ValueError('坐标相对间距过大，请更换原点或增大间距。')
        eps = np.maximum(1e-9, 64 * np.spacing(np.maximum(1., abs(q))))
        bounds = tuple(map(int, np.r_[np.ceil(q[0]-eps[0]), np.floor(q[1]+eps[1])]))
    x0, y0, x1, y1 = bounds
    w, h = x1-x0+1, y1-y0+1
    if min(w, h) <= 0:
        raise ValueError('范围内无整数格点，请减小间距。')
    if w*h > MAX_NODES:
        raise ValueError(f'网格共 {w*h:,} 个节点，超过 100 万上限，请增大间距。')
    return bounds, w, h


def blocked(triangles, boxes, check):
    """Closed rectangle vs triangle separating-axis test, including enclosed holes."""
    reject = np.zeros(len(triangles), bool)
    lo, hi = triangles.min(1), triangles.max(1)
    for box in boxes:
        check()
        left, bottom, right, top = box
        if not np.isfinite(box).all() or left >= right or bottom >= top:
            raise ValueError('排除框需要 X最小,Y最小,X最大,Y最大。')
        a, b = np.array(box[:2]), np.array(box[2:])
        hit = ((lo <= b) & (hi >= a)).all(1)
        center, radius = (a+b)/2, (b-a)/2
        for i in range(3):
            edge = triangles[:, i] - triangles[:, i-1]
            normal = np.column_stack((-edge[:, 1], edge[:, 0]))
            proj = np.einsum('ijk,ik->ij', triangles-center, normal)
            extent = (abs(normal)*radius).sum(1)
            hit &= (proj.min(1) <= extent) & (proj.max(1) >= -extent)
        reject |= hit
    return reject


def interpolate(points, spacing, bounds=None, boxes=(), check=lambda: None, progress=lambda *args: None):
    check()
    if not 3 <= len(points) <= MAX_INPUT or not np.isfinite(points).all():
        raise ValueError('需要 3 至 50000 个有限测点。')
    xy = points[:, :2]
    bounds, w, h = layout(xy, spacing, bounds)
    tree = cKDTree(xy)
    tol = max(1e-10, 16*np.spacing(max(1., abs(xy).max())))
    near = tree.query(xy, k=2)[0][:, 1] <= tol
    if near.any():
        raise ValueError(f'{near.sum()} 个点的 XY 重复或近重合，请检查高度冲突或多值面。')
    center = xy.mean(0)
    singular = np.linalg.svd(xy-center, compute_uv=False)
    if singular[1] <= singular[0]*1e-10:
        raise ValueError('XY 共线或退化，无法插值。')
    check()
    progress(10, '构建三角网')
    try:
        mesh = Delaunay(xy-center)
    except QhullError as exc:
        raise ValueError('三角剖分失败，请检查 XY 分布。') from exc
    check()
    reject = blocked(xy[mesh.simplices], boxes, check)
    z = np.full(w*h, np.nan)
    state = np.zeros(w*h, np.uint8)
    for start in range(0, w*h, 32768):
        check()
        progress(25+int(60*start/(w*h)), '逐块计算有效格点')
        idx = np.arange(start, min(w*h, start+32768))
        target = np.column_stack((idx % w + bounds[0], idx // w + bounds[1])) * spacing
        face = mesh.find_simplex(target-center)
        ok = (face >= 0) & ~reject[face]
        ids, face = idx[ok], face[ok]
        t = mesh.transform[face]
        uv = np.einsum('ijk,ik->ij', t[:, :2], target[ok]-center-t[:, 2])
        weights = np.column_stack((uv, 1-uv.sum(1)))
        z[ids] = (weights * points[mesh.simplices[face], 2]).sum(1)
        state[ids] = 2
        dist, nearest = tree.query(target[ok])
        exact = dist <= min(tol, min(spacing)*1e-6)
        state[ids[exact]] = 1
        z[ids[exact]] = points[nearest[exact], 2]
    check()
    ids = np.flatnonzero(state)
    if not len(ids) or not np.isfinite(z[ids]).all():
        raise ValueError('无有效插值结果，请检查间距、范围及排除框。')
    xyz = np.column_stack(((ids % w+bounds[0])*spacing[0],
                           (ids // w+bounds[1])*spacing[1], z[ids]))
    return xyz, z.reshape(h,w), state.reshape(h,w), bounds
