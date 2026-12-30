"""Full-resolution PLUX metrology. Pixels are stored in microns, XYZ in mm."""
import numpy as np
from .pose_operations import evaluate_pose


class NativePlane:
    def __init__(self, raw, dx, dy, check=lambda: None):
        self.raw, self.dx, self.dy = raw, dx, dy
        h, w = raw.shape
        self.batch = max(1, 262144 // w)
        edges = []
        for i in range(0, h, self.batch):
            check()
            ok = np.isfinite(raw[i:i+self.batch])
            r = np.flatnonzero(ok.any(axis=1))
            if r.size:
                edges.append(np.column_stack((i+r, ok.argmax(1)[r],
                                              w-1-ok[:, ::-1].argmax(1)[r])))
        if not edges:
            raise ValueError('高度层没有有效点')
        rows, left, right = np.vstack(edges).T
        # Any affine coordinate has its row extrema at the two valid endpoints.
        self.ends = (np.r_[left, right]*dx, np.tile(rows, 2)*dy)

    def pose(self, pipeline):
        x, y = self.ends
        _, _, z, matrix = evaluate_pose(x, y, [1.], pipeline, return_affine=True)
        return matrix, z[0]

    def window(self, matrix, roi):
        h, w = self.raw.shape
        if roi is None:
            return 0, w, 0, h
        l, r, b, t = roi
        x, y, _ = np.linalg.inv(matrix) @ [[l,l,r,r],[b,t,b,t],[1]*4]
        return (max(0, int(x.min()/self.dx)-1), min(w, int(x.max()/self.dx)+2),
                max(0, int(y.min()/self.dy)-1), min(h, int(y.max()/self.dy)+2))

    def measure(self, pipeline, roi, report):
        m, sign = self.pose(pipeline)
        l, r, b, t = self.window(m, roi)
        if r <= l or t <= b:
            raise ValueError('选区无有效点')

        def chunks(stage):
            for i in range(b, t, self.batch):
                report(int(100*(i-b)/(t-b)), stage)
                block = self.raw[i:min(i+self.batch,t), l:r]
                rows, cols = np.nonzero(np.isfinite(block))
                rows += i
                cols += l
                u, v = cols*self.dx, rows*self.dy
                x = m[0,0]*u + m[0,1]*v + m[0,2]
                y = m[1,0]*u + m[1,1]*v + m[1,2]
                if roi is not None:
                    keep = (x>=roi[0]) & (x<=roi[1]) & (y>=roi[2]) & (y<=roi[3])
                    rows, cols, x, y = rows[keep], cols[keep], x[keep], y[keep]
                if len(rows):
                    z = self.raw[rows, cols].astype(float) * (.001*sign)
                    yield x, y, z, rows, cols

        n = 0
        mean = np.zeros(3)
        gram = np.zeros((3,3))
        for x,y,z,_,_ in chunks('全量拟合'):
            k = len(x)
            xyz = np.array([x,y,z])
            center = xyz.mean(axis=1)
            xyz -= center[:,None]
            delta = center-mean
            gram += xyz @ xyz.T + np.outer(delta,delta)*(n*k/(n+k))
            mean += delta*(k/(n+k))
            n += k
        if n < 3:
            raise ValueError('有效点不足 3 个')
        lo, hi = np.linalg.eigvalsh(gram[:2,:2])
        if min(lo,n) <= max(hi,n)*1e-12:
            reduced = np.empty((0,4))
            for x,y,z,_,_ in chunks('窄区域 QR 复核'):
                block = np.column_stack((x-mean[0], y-mean[1], np.ones_like(x), z-mean[2]))
                reduced = np.linalg.qr(np.vstack((reduced, block)), mode='r')
            coef, _, rank, _ = np.linalg.lstsq(reduced[:,:3], reduced[:,3],
                                                 rcond=n*np.finfo(float).eps)
            if rank < 3:
                raise ValueError('测点共线或区域过窄，无法可靠拟合')
            a,beta = coef[:2]
        else:
            a,beta = np.linalg.solve(gram[:2,:2], gram[:2,2])
        factor = np.sqrt(1+a*a+beta*beta)
        peaks = {}
        ss = 0.
        for x,y,z,rows,cols in chunks('扫描全量极值'):
            d = (z-mean[2]-a*(x-mean[0])-beta*(y-mean[1]))/factor
            ss += np.sum(d*d)
            for name, values in [('Z',z), ('D',d)]:
                for suffix, op, direction in [('min',np.argmin,-1), ('max',np.argmax,1)]:
                    key = name+suffix
                    j = op(values)
                    if key not in peaks or direction*(values[j]-peaks[key][0]) > 0:
                        peaks[key] = (values[j], x[j], y[j], rows[j], cols[j])
        return dict(n=n, mean_z=mean[2], rx=np.arctan(beta)*1e6, ry=-np.arctan(a)*1e6,
                    pv=1000*(peaks['Dmax'][0]-peaks['Dmin'][0]),
                    ttv=1000*(peaks['Zmax'][0]-peaks['Zmin'][0]),
                    rms=1000*np.sqrt(ss/n), std3=3000*np.sqrt(gram[2,2]/n), peaks=peaks)
