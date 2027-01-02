"""Active XYZ rotations. Pose is [mm,mm,mm,deg,deg,deg] in the selected frame."""
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
from .surface_math import overlap_ratios


def rotation(pose):
    return Rotation.from_euler('xyz', pose[3:], degrees=True).as_matrix()


def translation(pose, pivot):
    return pivot + pose[:3] - rotation(pose) @ pivot


def move(points, pose, pivot):
    return (points-pivot) @ rotation(pose).T + pivot + pose[:3]


def repivot(pose, old, new, locks):
    result = pose.copy()
    delta = (np.eye(3)-rotation(pose)) @ (old-new)
    if np.any(np.abs(delta[locks[:3]]) > 1e-12):
        raise ValueError('切换中心会改变已锁位移，请先解锁。')
    result[:3] += np.where(locks[:3], 0, delta)
    return result


def plane(points):
    center = points.mean(0)
    q = points-center
    w,v = np.linalg.eigh(q.T @ q)
    if w[1] <= 1e-14*w[2]:
        raise ValueError('点集共线，无法确定平面。')
    n = v[:,0]
    return center, n if n[2]>=0 else -n


def wrap(degrees):
    return 180-(180-degrees)%360


def level(a, b, pose, locks):
    """Maximize normal agreement at fixed yaw, without changing locked angles."""
    x,y,z = b
    X,Y,Z = Rotation.from_euler('z', -pose[5], degrees=True).apply(a)
    alpha,beta = np.deg2rad(pose[3:5])
    options = []
    if not locks[3] and not locks[4]:
        disc = y*y+z*z-Y*Y
        if disc >= -1e-14 and min(np.hypot(y,z),np.hypot(X,Z))>1e-12:
            for h in np.array([1,-1])*np.sqrt(max(0.,disc)):
                options.append([np.arctan2(y,z)-np.arctan2(Y,h),
                                np.arctan2(X,Z)-np.arctan2(x,h)])
    elif not locks[3]:
        H = X*np.sin(beta)+Z*np.cos(beta)
        if min(np.hypot(y,z),np.hypot(Y,H))>1e-12:
            options.append([np.arctan2(y*H-z*Y,y*Y+z*H),beta])
    elif not locks[4]:
        h = y*np.sin(alpha)+z*np.cos(alpha)
        if min(np.hypot(x,h),np.hypot(X,Z))>1e-12:
            options.append([alpha,np.arctan2(h*X-x*Z,x*X+h*Z)])
    valid = []
    for pair in options:
        candidate = pose.copy()
        candidate[3:5] = np.where(locks[3:5],pose[3:5],wrap(np.rad2deg(pair)))
        if abs(candidate[4])<85:
            valid.append(candidate)
    if not valid:
        raise ValueError('法向退化、锁轴或超出倾角范围，保留当前姿态。')
    return min(valid,key=lambda p: np.linalg.norm(wrap(p[3:]-pose[3:])))


def spacing(points):
    xy = np.unique(points[:,:2],axis=0)
    if len(xy)<3:
        return None
    return float(np.median(cKDTree(xy).query(xy,k=2)[0][:,1]))


def stats(a,b):
    dz = (b-a)*1000
    result = dict(n=len(a))
    if len(a):
        result.update(rms_um=np.sqrt(np.mean(dz**2)),pv_um=np.ptp(dz),
                      p97_half_um=np.diff(np.percentile(dz,[1.5,98.5]))[0]/2)
    return result


def correlation(a,b):
    if len(a)<3:
        return None,None
    x,y = a-a.mean(),b-b.mean()
    if min(np.std(x),np.std(y))<1e-12:
        return None,None
    return np.corrcoef(x,y)[0,1], (x@y)/(x@x)


def evaluate(a,b,tol_um,check,cache):
    """Evaluate only observed heights. No optimizer pairs enter this calculation."""
    if not np.isfinite(tol_um) or tol_um<0:
        raise ValueError('XY 容差无效')
    if 'xy' not in cache:
        normal = plane(a)
        check()
        cache.update(xy=cKDTree(a[:,:2]),plane=normal)
    check()
    left,right = cache['xy'],cKDTree(b[:,:2])
    check()
    tol = tol_um/1000 or max(1e-12,64*np.spacing(max(1.,np.max(abs(a[:,:2])),np.max(abs(b[:,:2])))))
    boxes = [(p[:,:2].min(0),p[:,:2].max(0)) for p in (a,b)]
    report = dict(tolerance_mm=tol,suggest_um=None,
                  overlap=overlap_ratios(boxes))
    center,n = cache['plane']
    pitches = []
    for points,tree,normal in ((a,left,n),(b,right,plane(b)[1])):
        check()
        if abs(normal[2])<.17:
            report['warning']='近竖直面，请改选坐标系'
            return report,{}
        if tree is left and 'multi' in cache:
            multi,pitch = cache['multi']
        else:
            multi = False
            distances = []
            for off in range(0,len(points),32768):
                check()
                block = points[off:off+32768]
                d,j = tree.query(block[:,:2],k=2)
                distances.append(d[:,1])
                if np.any((d[:,1]<=1e-12)&(abs(block[:,2]-points[j[:,1],2])>1e-10)):
                    multi = True
                    break
            closest = np.concatenate(distances)
            pitch = spacing(points) if closest.min()==0 else float(np.median(closest))
            if tree is left:
                cache['multi'] = multi,pitch
        pitches.append(pitch)
        if multi:
            report['warning']='同一 XY 存在多个高度，请改选坐标系'
            return report,{}
    check()
    if all(pitches):
        report['suggest_um'] = 500*min(pitches)
    dist,idx = right.query(a[:,:2],k=2)
    i = np.flatnonzero((dist[:,0]<=tol)&(dist[:,1]>tol))
    j = idx[i,0]
    unique = left.query(b[j,:2],k=2)[0][:,1]>tol
    i,j = i[unique],j[unique]
    az,bz = a[i,2],b[j,2]
    base = center[2]-(a[i,:2]-center[:2])@n[:2]/n[2]
    report.update(stats(az,bz),coverage=[len(i)/len(a),len(j)/len(b)])
    report['r_raw'],report['k_raw'] = correlation(az,bz)
    report['r_form'],report['k_form'] = correlation(az-base,bz-base)
    if len(i):
        deviations = dist[i,0]*1000
        report['xy_um'] = np.percentile(deviations,[50,95,100])
        report['bound_um'] = (bound(left,a,i,right,b,j,deviations,check)
                              if deviations.max()>0 else 0.)
    return report,(i,bz)


def bound(left,a,i,right,b,j,errors,check):
    worst = 0.
    if min(len(a),len(b))<9:
        return None
    for tree,p,ids in ((left,a,i),(right,b,j)):
        for offset in range(0,len(ids),8192):
            check()
            group = ids[offset:offset+8192]
            d,near = tree.query(p[group,:2],k=9)
            dz = p[near[:,1:],2]-p[group,None,2]
            if np.any(d[:,1]<=1e-12) or np.any(d[:,-1]>4*d[:,1]):
                return None
            slope = abs(dz)/d[:,1:]
            if np.any(slope.max(1)>8*np.median(slope,axis=1)+1e-10):
                return None
            worst = max(worst,np.max(errors[offset:offset+len(group)]*slope.max(1)))
    return worst


def compare(a,b,moved,tolerance,check,cache):
    key = ('before',tolerance)
    if key not in cache:
        for old in list(cache):
            if isinstance(old,tuple):
                del cache[old]
        cache[key] = evaluate(a,b,tolerance,check,cache)
    before,x = cache[key]
    after,y = evaluate(a,moved,tolerance,check,cache)
    out = dict(reference='entry',before=before,after=after,common=None)
    if x and y:
        ids,u,v = np.intersect1d(x[0],y[0],return_indices=True)
        if len(ids)>=3:
            out['common'] = [stats(a[ids,2],z) for z in (x[1][u],y[1][v])]
    return out
