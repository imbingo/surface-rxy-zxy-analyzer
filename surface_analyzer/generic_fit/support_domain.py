"""Frozen measurement footprints. Geometry tests never supply a height."""
import numpy as np
from scipy.spatial import Delaunay, QhullError, cKDTree
from surface_analyzer.roi_geometry import ManualRegions

EXACT, MODEL, OUTSIDE, INVALID = range(4)
FLAGS = ('exact','model_in_domain','model_extrapolated','invalid')
BLOCK = 32768


def blocks(n, check):
    for offset in range(0,n,BLOCK):
        check()
        yield slice(offset,min(n,offset+BLOCK))


def topology(snapshot, ids, inverse=None):
    """Carry sparse valid pixels, original masks and current-to-source mapping."""
    result = {}
    for key in ('matrix_rc','domain_flags','partition'):
        if key in snapshot:
            result[key] = np.asarray(snapshot[key])[ids].copy()
    for key in ('domain_deleted_xy','matrix_shape','domain_roi','domain_calibration','domain_inverse','matrix_required'):
        if key in snapshot:
            result[key] = snapshot[key]
    if inverse is not None:
        result['domain_inverse'] = np.asarray(result.get('domain_inverse',np.eye(4)))@inverse
    return result


def calibrate(xyz, rc):
    # Source XY already includes the import calibration and the frozen XY pose.
    # Verify the affine inverse against every retained original pixel.
    center = xyz[:,:2].mean(0)
    pixel = rc.mean(0)
    xy = xyz[:,:2]-center
    mapping,_,rank,_ = np.linalg.lstsq(xy,rc-pixel,rcond=None)
    if rank!=2 or np.max(abs(xy@mapping+pixel-rc))>1e-5:
        raise ValueError('矩阵标定无法可靠反查，不能转用散点域。')
    return dict(center=center,pixel=pixel,mapping=mapping)


def source_coordinates(points,frame,snap):
    xyz = points@np.asarray(frame['basis'])+frame['origin']
    if 'domain_inverse' in snap:
        inv = np.asarray(snap['domain_inverse'])
        xyz = xyz@inv[:3,:3].T+inv[:3,3]
    return xyz


def matrix_test(snap):
    rc = np.asarray(snap['matrix_rc'],dtype=np.int64)
    calibration = snap.get('domain_calibration')
    if calibration is None:
        calibration = calibrate(snap['xyz'],rc)
    width = int(rc[:,1].max())+1
    keys = np.unique(rc[:,0]*width+rc[:,1])
    if len(keys)!=len(rc) or rc.min()<0:
        raise ValueError('矩阵像元索引重复或非法。')

    def contains(xyz):
        pos = (xyz[:,:2]-calibration['center'])@calibration['mapping']+calibration['pixel']
        # A pixel centre is sufficient only at that exact site. Between
        # centres all bracketing sites must survive, even on a hole boundary.
        nearest = np.rint(pos)
        pos = np.where(abs(pos-nearest)<1e-8,nearest,pos)
        lower,upper = np.floor(pos).astype(np.int64),np.ceil(pos).astype(np.int64)
        valid = np.ones(len(pos),bool)
        for r in (lower[:,0],upper[:,0]):
            for c in (lower[:,1],upper[:,1]):
                wanted = r*width+c
                idx = np.searchsorted(keys,wanted)
                valid &= ((r>=0)&(c>=0)&(c<width)&(idx<len(keys))&
                          (keys[np.minimum(idx,len(keys)-1)]==wanted))
        return valid
    return contains


def scatter_test(points,limit,check):
    xy = np.unique(points[:,:2],axis=0)
    if len(xy)<7:
        raise ValueError('散点支持域至少需要 7 个不同位置。')
    tree = cKDTree(xy)
    spacing = np.empty(len(xy))
    for sl in blocks(len(xy),check):
        spacing[sl] = np.median(tree.query(xy[sl],k=7)[0][:,1:],axis=1)
    # On an axis-aligned regular scatter lattice, also reject half-cells
    # across a missing corner. A three-vertex test alone cuts concave notches.
    lattice = None
    axes = [np.unique(axis) for axis in xy.T]
    if all(len(axis)>1 and np.allclose(np.diff(axis),axis[1]-axis[0],rtol=1e-8,atol=1e-12)
           for axis in axes) and len(axes[0])*len(axes[1])<=10*len(xy):
        rc = np.column_stack([np.searchsorted(axis,v) for axis,v in zip(axes,xy.T)])
        lattice = matrix_test(dict(matrix_rc=rc,xyz=xy))
    check()
    try:
        mesh = Delaunay(xy)
    except QhullError as exc:
        raise ValueError('无法确定散点支持域，请核对共线点或缩小区域。') from exc
    check()
    allowed = np.ones(len(mesh.simplices),bool)
    for sl in blocks(len(allowed),check):
        tri = mesh.simplices[sl]
        edges = []
        for j in range(3):
            u,v = tri[:,j],tri[:,j-1]
            d = np.linalg.norm(xy[u]-xy[v],axis=1)
            edges.append(d)
            allowed[sl] &= d<=np.minimum(limit,2.5*np.minimum(spacing[u],spacing[v]))
        # Extra empty-circle guard rejects a missing lattice site even when
        # all three edges pass the span rule. Never use barycentric heights.
        a,b,c = xy[tri].transpose(1,0,2)
        u,v = b-a,c-a
        twice_area = abs(u[:,0]*v[:,1]-u[:,1]*v[:,0])
        radius = np.prod(edges,axis=0)/np.maximum(2*twice_area,1e-300)
        allowed[sl] &= radius < .95*spacing[tri].min(1)

    def contains(query):
        dist,index = tree.query(query)
        simplex = mesh.find_simplex(query)
        ok = (dist<=1e-12) | ((simplex>=0)&allowed[simplex]&(dist<=1.5*spacing[index]))
        return ok if lattice is None else ok & lattice(query)
    return contains


def support(snap,points,query,frame,span,check):
    """Return eligibility on A in source pixel space or disjoint scatter regions."""
    if not np.isfinite(span) or span<0:
        raise ValueError('最大跨距无效。')
    if snap.get('matrix_required') and 'matrix_rc' not in snap:
        raise ValueError('矩阵缺少原像元映射，无法安全求值。')
    matrix = 'matrix_rc' in snap
    roi = snap.get('domain_roi',snap.get('roi',{}))
    masks = ManualRegions()
    shapes = roi.get('shapes',[]) if roi.get('enabled') else []
    groups = []
    excluded = snap.get('domain_deleted_xy')
    if excluded is not None:
        excluded = np.asarray(excluded)
        excluded = excluded[np.isfinite(excluded).all(1)]
        rejected = cKDTree(excluded)
        retained = cKDTree(source_coordinates(points,frame,snap)[:,:2])
    if matrix:
        pixels = matrix_test(snap)
    else:
        if any(s.get('type')=='smart_face' for s in shapes):
            raise ValueError('智能抓面边界不明，请先限定明确的几何 ROI。')
        source = source_coordinates(points,frame,snap)
        labels = np.asarray(snap.get('partition',np.zeros(len(points),int)))
        # Split every union of per-view ROIs before triangulation.
        parts = [(labels==k,[]) for k in np.unique(labels)]
        for view in ('XY','XZ','YZ'):
            regions = [s for s in shapes if s.get('enabled',True) and s.get('view','XY').upper()==view]
            if regions:
                parts = [(keep & masks._manual_roi_mask_for_arrays(*source.T,s),old+[s])
                         for keep,old in parts for s in regions]
                parts = [(keep,rs) for keep,rs in parts if keep.any()]
        for keep,regions in parts:
            check()
            groups.append((scatter_test(points[keep],span or np.inf,check),regions))
    valid = np.zeros(len(query),bool)
    for sl in blocks(len(query),check):
        q = query[sl]
        src = source_coordinates(q,frame,snap)
        if matrix:
            valid[sl] = pixels(src)&masks._manual_roi_domain_mask(*src.T,shapes)
        else:
            for test,regions in groups:
                valid[sl] |= test(q[:,:2])&masks._manual_roi_domain_mask(*src.T,regions)
        if excluded is not None:
            valid[sl] &= retained.query(src[:,:2])[0]<rejected.query(src[:,:2])[0]
    return valid
