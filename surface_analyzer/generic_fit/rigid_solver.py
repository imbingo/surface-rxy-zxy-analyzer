"""Local point-to-plane refinement. Never infer a free motion from damping."""
import numpy as np
from scipy.spatial import cKDTree
from .rigid import rotation, translation, move

NAMES = np.array(['ΔX','ΔY','ΔZ','Rx','Ry','Rz'])


def normals(tree,check):
    p = tree.data
    centered = p-p.mean(0)
    reference = np.linalg.eigh(centered.T@centered)[1][:,0]
    out = np.zeros((2,len(p),3))
    for start in range(0,len(p),4096):
        check()
        q = p[start:start+4096]
        d,ids = tree.query(q,k=32)
        pitch = np.median(d[:,1:5],axis=1)
        for scale,k in enumerate((16,32)):
            offsets = p[ids[:,:k]]-q[:,None]
            center = offsets.mean(1)
            h = offsets-center[:,None]
            w,v = np.linalg.eigh(h.transpose(0,2,1)@h)
            radius = d[:,k-1]
            keep = ((radius<=pitch*np.sqrt(k)) & (w[:,1]>1e-8*w[:,2]) &
                    (w[:,0]<=.05*w[:,1]) & (np.linalg.norm(center,axis=1)<=.3*radius))
            local = offsets[:,1:]@v
            angles = np.sort(np.arctan2(local[:,:,1],local[:,:,2]),axis=1)
            gaps = np.diff(angles,axis=1,append=angles[:,:1]+2*np.pi)
            keep &= gaps.max(1)<np.deg2rad(150)
            # Reject discontinuous normal offsets and unsupported gaps.
            keep &= np.max(abs(local[:,:,0]),axis=1)<.2*pitch
            keep &= np.max(np.diff(d[:,:k],axis=1),axis=1)<=1.1*pitch
            out[scale,start:start+len(q)] = v[:,:,0]*(keep*np.where(v[:,:,0]@reference<0,-1,1))[:,None]
    valid = abs(np.sum(out[0]*out[1],axis=1))>=np.cos(np.deg2rad(5))
    out[:,~valid] = 0
    return out


def diagnostic(D,e,free,L,noise_um,final):
    sigma = max(1.4826*np.median(abs(e-np.median(e))),noise_um*.001)
    weights = np.minimum(1.,1.345*max(sigma,1e-12)/np.maximum(abs(e),1e-15))
    W = np.sqrt(weights)
    J = D[:,free]*W[:,None]
    u,s,v = np.linalg.svd(J,full_matrices=False)
    weak = v[s<=max(s[0]/1000,s[-1])]
    axes = NAMES[free][np.max(abs(weak),axis=0)>.25]
    reason = '、'.join(axes)+' 约束不足，请锁轴或使用三轴'
    if s[-1]<=0 or s[0]>1000*s[-1]:
        raise ValueError(reason)
    units = np.array([1.]*3+[180/np.pi/L]*3)[free]
    se = sigma*np.linalg.norm(v/s[:,None],axis=0)*units
    if final and np.any(se>np.array([.02]*3+[.03]*3)[free]):
        raise ValueError('局部标准误超限，'+reason)
    delta = np.zeros(6)
    delta[free] = -(v.T@((u.T@(e*W))/s))*units
    return delta,dict(condition=s[0]/s[-1],weak_axes=axes.tolist(),weak_vectors=weak,
                      information=D.T@(weights[:,None]*D),sigma_mm=sigma,
                      se=se if final and sigma>=1e-14 else None,free=NAMES[free].tolist())


def propose_alignment(a,b,pose,free_axes,mode,check,pivot,cache,noise_um=0.):
    if mode not in (3,6) or not np.isfinite(noise_um) or noise_um<0:
        raise ValueError('求解模式或噪声无效')
    free = np.asarray(free_axes,bool).copy()
    if mode==3:
        free[[0,1,5]] = False
    if not free.any() or not np.isfinite(pose).all() or abs(pose[4])>=85:
        raise ValueError('请解除锁轴或将 Ry 调到 ±85° 以内。')
    if min(len(a),len(b))<32:
        raise ValueError('每面至少需要 32 点')
    for key,p in [('A',a),('B',b)]:
        check()
        if key not in cache:
            tree = cKDTree(p)
            check()
            ds = tree.query(p,k=2)[0][:,1]
            cache[key] = tree,normals(tree,check),np.median(ds)
    ta,na,ha = cache['A']
    tb,nb,hb = cache['B']
    gate = 3*max(ha,hb)
    current = np.array(pose,dtype=float,copy=True)
    L = None
    final = False
    for iteration in range(31):
        check()
        R = rotation(current)
        moved = move(b,current,pivot)
        if mode==3 and not final:
            # Rebuild projected B after each tilt. Z is initially unconstrained.
            if 'projected_a' not in cache:
                cache['projected_a'] = cKDTree(a[:,:2])
            dist,i = cache['projected_a'].query(moved[:,:2])
            check()
            back = cKDTree(moved[:,:2]).query(a[:,:2])[1]
        else:
            dist,i = ta.query(moved)
            check()
            back = tb.query((a-translation(current,pivot))@R)[1]
        check()
        j = np.flatnonzero((back[i]==np.arange(len(b))) & (dist<=gate))
        i = i[j]
        ok = np.all(abs(np.sum((nb[:,j]@R.T)*na[:,i],axis=2))>=np.cos(np.deg2rad(25)),axis=0)
        i,j = i[ok],j[ok]
        if len(i)<max(30,5*free.sum()):
            raise ValueError('可靠双向配对不足，请先手动靠近、对齐中心或调平。')
        if L is None:
            L = np.sqrt(np.var(a[i],axis=0).sum())
            if L<1e-12:
                raise ValueError('重叠半径退化')
        derivatives = []
        for axis in np.eye(6)[3:]:
            step = axis*np.rad2deg(1e-6)
            derivatives.append((rotation(current+step)-rotation(current-step))/(2e-6*L))
        results = []
        for normal in na[:,i]:
            check()
            e = np.sum(normal*(moved[j]-a[i]),axis=1)
            D = np.column_stack([normal]+[np.sum(normal*((b[j]-pivot)@dr.T),axis=1) for dr in derivatives])
            results.append(diagnostic(D,e,free,L,noise_um,final))
        delta,diag = results[0]
        # Compare coarse steps relatively; final agreement is strictly absolute.
        limit = np.array([.02]*3+[.03]*3)
        if not final:
            limit += .03*np.minimum(abs(delta),abs(results[1][0]))
        if np.any(abs(delta-results[1][0])>limit):
            raise ValueError('双尺度法向求解不一致，请锁轴。')
        if final:
            return current,dict(iterations=iteration,matched=len(i),radius_mm=L,gate_mm=gate,
                                scales=[r[1] for r in results],converged=True,start=pose)
        if abs(current[4]+delta[4])>=85:
            raise ValueError('迭代接近万向锁，保留原姿态。')
        n = na[0,i]
        def cost(points):
            r = abs(np.sum(n*(points-a[i]),axis=1))
            c = max(1e-12,1.345*diag['sigma_mm'])
            return np.mean(np.where(r<c,r*r,2*c*r-c*c))
        previous = cost(moved[j])
        for retry in range(9):
            check()
            candidate = current+delta/(2**retry)
            if cost(move(b[j],candidate,pivot))<=previous+1e-22:
                break
        else:
            raise ValueError('配准目标恶化，保留原姿态。')
        current = candidate
        final = np.max(abs(delta))<1e-7
    raise ValueError('30 轮内未收敛，保留原姿态。')
