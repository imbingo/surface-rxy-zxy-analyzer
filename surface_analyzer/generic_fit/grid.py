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


METHODS = ('三角线性', '三次 Clough-Tocher', '薄板样条 TPS', '最近邻')


def interpolate(points, spacing, bounds=None, boxes=(), check=lambda: None,
                progress=lambda *args: None, method=METHODS[0], *, targets=None):
    check()
    if not 3 <= len(points) <= MAX_INPUT or not np.isfinite(points).all():
        raise ValueError('需要 3 至 50000 个有限测点。')
    xy = points[:, :2]
    if method not in METHODS:
        raise ValueError('未知插值算法')
    if boxes and method != METHODS[0]:
        raise ValueError('排除框仅支持三角线性。其他方法请先分区。')
    if targets is None:
        bounds, w, h = layout(xy, spacing, bounds)
    else:
        w, h = len(targets), 1
    if method == METHODS[2] and (len(points)>1500 or w*h*len(points)>150_000_000):
        raise ValueError('TPS 计算量过大，请缩小区域或增大间距。')
    progress(3, '检查重复测点')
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
    progress(16, '准备'+method+'插值模型')
    reject = blocked(xy[mesh.simplices], boxes, check) if boxes else np.zeros(len(mesh.simplices),bool)
    check()
    if method == METHODS[1]:
        from scipy.interpolate import CloughTocher2DInterpolator
        model = CloughTocher2DInterpolator(mesh, points[:, 2])
    elif method == METHODS[2]:
        from scipy.interpolate import RBFInterpolator
        model = RBFInterpolator(xy-center, points[:, 2], kernel='thin_plate_spline')
    z = np.full(w*h, np.nan)
    state = np.zeros(w*h, np.uint8)
    block = 2048 if method == METHODS[2] else 32768
    for start in range(0, w*h, block):
        check()
        progress(25+int(60*start/(w*h)), '逐块计算有效格点')
        idx = np.arange(start, min(w*h, start+block))
        target = targets[idx] if targets is not None else np.column_stack((idx % w + bounds[0], idx // w + bounds[1])) * spacing
        face = mesh.find_simplex(target-center)
        ok = (face >= 0) & ~reject[face]
        ids, face = idx[ok], face[ok]
        if not len(ids):
            continue
        dist, nearest = tree.query(target[ok])
        if method == METHODS[3]:
            z[ids] = points[nearest, 2]
        elif method != METHODS[0]:
            z[ids] = model(target[ok]-center)
        else:
            t = mesh.transform[face]
            uv = np.einsum('ijk,ik->ij', t[:, :2], target[ok]-center-t[:, 2])
            weights = np.column_stack((uv, 1-uv.sum(1)))
            z[ids] = (weights * points[mesh.simplices[face], 2]).sum(1)
        state[ids] = 2
        exact = dist <= (tol if targets is not None else min(tol, min(spacing)*1e-6))
        state[ids[exact]] = 1
        z[ids[exact]] = points[nearest[exact], 2]
    check()
    if targets is not None:
        return z
    ids = np.flatnonzero(state)
    if not len(ids) or not np.isfinite(z[ids]).all():
        raise ValueError('无有效插值结果，请检查间距、范围及排除框。')
    xyz = np.column_stack(((ids % w+bounds[0])*spacing[0],
                           (ids // w+bounds[1])*spacing[1], z[ids]))
    return xyz, z.reshape(h,w), state.reshape(h,w), bounds


def combine(a, b, c=None, *, subtract=False, method=METHODS[0], check=lambda: None,
            progress=lambda *args: None):
    """Evaluate only on A's original sample sites. Missing support stays missing."""
    result = a.copy().astype(float)
    for i, other in enumerate([b] if c is None else [b,c]):
        check()
        if len(other)==len(a) and np.array_equal(other[:, :2], a[:, :2]):
            if np.any(cKDTree(other[:, :2]).query(other[:, :2], k=2)[0][:, 1] <= 1e-10):
                raise ValueError('来源面 XY 重复，无法唯一配对。')
            values = other[:, 2]
        else:
            values = interpolate(other, None, targets=a[:, :2], method=method,
                check=check, progress=lambda n,msg: progress((i*90+n)//(1+(c is not None)), msg))
        result[:, 2] += (-1 if i or subtract else 1)*values
    valid = np.isfinite(result[:, 2])
    if not valid.any():
        raise ValueError('各面没有共同有效点，请核对坐标和范围。')
    return result[valid], np.flatnonzero(valid)


def transfer(a, b, c, radius, check=lambda: None, progress=lambda *args: None):
    """Add only a small-angle Z correction, within the supported CMM footprint."""
    if not 4 <= len(c) <= 1000 or not np.isfinite(radius) or radius <= 0:
        raise ValueError('需要 4 至 1000 个三坐标点和正的局部半径。')
    tree = cKDTree(b[:, :2])
    if tree.query(c[:, :2], k=1)[0].min() > radius:
        raise ValueError('局部半径内没有 Golden 测点。')
    if np.min(cKDTree(c[:, :2]).query(c[:, :2], k=2)[0][:,1]) <= 1e-10:
        raise ValueError('三坐标点 XY 重复，请检查。')
    pairs = []
    for i, point in enumerate(c):
        check()
        if i % 10 == 0:
            progress(10+int(45*i/len(c)), '局部拟合密集 Golden')
        dist, idx = tree.query(point[:2], k=32)
        pts = b[idx[dist<=radius]]
        if len(pts)<6:
            continue
        delta = pts[:, :2]-point[:2]
        angles = np.sort(np.arctan2(delta[:,1], delta[:,0])[np.linalg.norm(delta,axis=1)>1e-10])
        if len(angles)<3 or np.diff(np.r_[angles,angles[0]+2*np.pi]).max() >= np.pi-1e-10:
            continue
        matrix = np.column_stack((delta, np.ones(len(pts))))
        fit, _, rank, _ = np.linalg.lstsq(matrix, pts[:,2], rcond=1e-10)
        if rank==3:
            pairs.append((*point[:2], point[2]-fit[2]))
    if len(pairs)<4:
        raise ValueError('有效对应点不足 4 个。请检查局部半径、边缘与坐标对准。')
    data = np.array(pairs)
    center = data[:,:2].mean(0)
    design = np.column_stack((data[:,:2]-center,np.ones(len(data))))
    coef, _, rank, sv = np.linalg.lstsq(design, data[:,2], rcond=1e-10)
    if rank<3 or sv[-1]/sv[0]<1e-8:
        raise ValueError('对应点近共线，无法稳定传递基准。')
    residual = data[:,2]-design@coef
    leverage = (np.linalg.qr(design)[0]**2).sum(1)
    if leverage.max() >= 1-1e-9:
        raise ValueError('去掉一个点后无法建面，请增加分散测点。')
    hull = Delaunay(data[:,:2]-center)
    keep = []
    for start in range(0,len(a),32768):
        check()
        progress(60+int(30*start/len(a)),'计算 IF 平面范围内的高度')
        keep.append(hull.find_simplex(a[start:start+32768,:2]-center)>=0)
    ids = np.flatnonzero(np.concatenate(keep))
    if not len(ids):
        raise ValueError('物料不在有效三坐标测点覆盖范围内。')
    out = a[ids].astype(float)
    out[:,2] += (out[:,:2]-center)@coef[:2]+coef[2]
    return out, ids, dict(valid_pairs=len(data), total_pairs=len(c), radius_mm=radius,
        abc=[float(coef[0]),float(coef[1]),float(coef[2]-center@coef[:2])],
        rms_um=float(np.sqrt(np.mean(residual**2))*1000),
        loo_rms_um=float(np.sqrt(np.mean((residual/(1-leverage))**2))*1000))
