"""Full-resolution matrix metrology. Source units are explicit, XYZ in mm."""
import numpy as np
from .pose_operations import evaluate_pose


def central97_half_um(blocks, n):
    """Exact linear percentiles via four 16-bit passes over finite Z in mm."""
    positions = np.array([.015,.985])*(n-1)
    ranks = np.column_stack((np.floor(positions),np.ceil(positions))).astype(np.int64).ravel()
    prefixes = np.zeros(4,dtype=np.uint64)
    sign = np.uint64(1<<63)
    for shift in (48,32,16,0):
        hist = {key:np.zeros(65536,dtype=np.int64) for key in np.unique(prefixes)}
        for z in blocks():
            bits = np.asarray(z,dtype=np.float64).view(np.uint64)
            keys = np.where(bits & sign, ~bits, bits ^ sign)
            for prefix, counts in hist.items():
                subset = keys if shift==48 else keys[(keys >> (shift+16))==prefix]
                counts += np.bincount(((subset >> shift)&65535).astype(np.int64),minlength=65536)
        for i,prefix in enumerate(prefixes):
            sums = hist[prefix].cumsum()
            bucket = int(sums.searchsorted(ranks[i],side='right'))
            if bucket:
                ranks[i] -= sums[bucket-1]
            prefixes[i] = (int(prefix)<<16) | bucket
    values = np.where(prefixes & sign,prefixes ^ sign,~prefixes).view(np.float64).reshape(2,2)
    lo,hi = values[:,0]+(positions%1)*(values[:,1]-values[:,0])
    return float((hi-lo)*500)


class NativeMatrixSource:
    def __init__(self, raw, dx, dy, check=lambda: None, *, origin=(0.,0.), scale=.001):
        if not all(np.isfinite([dx, dy, scale, *origin])) or not dx or not dy or scale<=0:
            raise ValueError('矩阵坐标或单位无效')
        self.pixel_to_xy = np.array([[dx,0,origin[0]],[0,dy,origin[1]],[0,0,1.]])
        self.z_scale_to_mm = scale
        self.count = 0
        self.overlay = None
        self.raw_z = raw
        self.raw, self.dx, self.dy = raw, dx, dy
        h, w = raw.shape
        self.batch = max(1, 262144 // w)
        edges = []
        for i in range(0, h, self.batch):
            check()
            ok = np.isfinite(raw[i:i+self.batch])
            self.count += int(ok.sum())
            r = np.flatnonzero(ok.any(axis=1))
            if r.size:
                edges.append(np.column_stack((i+r, ok.argmax(1)[r],
                                              w-1-ok[:, ::-1].argmax(1)[r])))
        if not edges:
            raise ValueError('高度层没有有效点')
        rows, left, right = np.vstack(edges).T
        # Any affine coordinate has its row extrema at the two valid endpoints.
        self.ends = (origin[0]+np.r_[left, right]*dx, origin[1]+np.tile(rows, 2)*dy)

    def pose(self, pipeline):
        x, y = self.ends
        _, _, z, matrix = evaluate_pose(x, y, [1.], pipeline, return_affine=True)
        return matrix, z[0]

    def roi_mask(self, x, y, roi, pose):
        # Affine accumulation may round differently from translating ROI limits.
        origin = self.pixel_to_xy[:2,2]
        extent = origin + np.array(self.raw.shape[::-1])*[self.dx,self.dy]
        scale = max(1., *map(abs,roi), *abs(origin), *abs(extent), *abs(pose[:2,2]))
        tol = 64*np.finfo(float).eps*scale
        l,r,b,t = roi
        return (x>=l-tol)&(x<=r+tol)&(y>=b-tol)&(y<=t+tol)

    def window(self, matrix, roi):
        h, w = self.raw.shape
        if roi is None:
            return 0, w, 0, h
        l, r, b, t = roi
        x, y, _ = np.linalg.inv(matrix @ self.pixel_to_xy) @ [[l,l,r,r],[b,t,b,t],[1]*4]
        return (max(0, int(np.floor(x.min()))-1), min(w, int(np.ceil(x.max()))+2),
                max(0, int(np.floor(y.min()))-1), min(h, int(np.ceil(y.max()))+2))

    def expand(self, check=lambda: None, *, source_units=False):
        import pandas as pd
        rows = np.empty(self.count, np.int64)
        cols = np.empty_like(rows)
        pos = 0
        for i in range(0, len(self.raw), self.batch):
            check()
            r,c = np.nonzero(np.isfinite(self.raw[i:i+self.batch]))
            rows[pos:pos+len(r)] = r+i
            cols[pos:pos+len(c)] = c
            pos += len(r)
        x0,y0 = self.pixel_to_xy[:2,2]
        return pd.DataFrame(dict(X=x0+cols*self.dx, Y=y0+rows*self.dy,
            Z=self.raw[rows,cols].astype(float)*(1. if source_units else self.z_scale_to_mm),
            _matrix_row=rows, _matrix_col=cols, _topology_row=rows, _topology_col=cols))

    def measure(self, pipeline, roi, report, *, p97=False):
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
                u, v = cols*self.dx+self.pixel_to_xy[0,2], rows*self.dy+self.pixel_to_xy[1,2]
                x = m[0,0]*u + m[0,1]*v + m[0,2]
                y = m[1,0]*u + m[1,1]*v + m[1,2]
                if roi is not None:
                    keep = self.roi_mask(x,y,roi,m)
                    rows, cols, x, y = rows[keep], cols[keep], x[keep], y[keep]
                if len(rows):
                    z = self.raw[rows, cols].astype(float) * (self.z_scale_to_mm*sign)
                    yield x, y, z, rows, cols

        n = 0
        mean = np.zeros(3)
        gram = np.zeros((3,3))
        bounds = [np.inf,-np.inf,np.inf,-np.inf]
        for x,y,z,_,_ in chunks('全量拟合'):
            bounds = [min(bounds[0],x.min()),max(bounds[1],x.max()),
                      min(bounds[2],y.min()),max(bounds[3],y.max())]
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
        if lo <= 0 or lo <= hi*1e-12:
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
        edges = m @ np.vstack((*self.ends,np.ones(len(self.ends[0]))))
        limits = roi or (edges[0].min(), edges[0].max(), edges[1].min(), edges[1].max())
        envelopes = []
        for low,high in (limits[:2],limits[2:]):
            envelopes.append((np.linspace(low, high, 1536), np.full(1536,np.inf), np.full(1536,-np.inf)))
        for x,y,z,rows,cols in chunks('扫描全量极值'):
            d = (z-mean[2]-a*(x-mean[0])-beta*(y-mean[1]))/factor
            ss += np.sum(d*d)
            for axis,(centers,minimum,maximum) in zip((x,y),envelopes):
                ids = np.clip(np.rint((axis-centers[0])*(1535/(centers[-1]-centers[0]))),0,1535).astype(int)
                np.minimum.at(minimum,ids,z)
                np.maximum.at(maximum,ids,z)
            for name, values in [('Z',z), ('D',d)]:
                for suffix, op, direction in [('min',np.argmin,-1), ('max',np.argmax,1)]:
                    key = name+suffix
                    j = op(values)
                    if key not in peaks or direction*(values[j]-peaks[key][0]) > 0:
                        peaks[key] = (values[j], x[j], y[j], rows[j], cols[j])
        c = mean[2]-a*mean[0]-beta*mean[1]
        extra = {}
        if p97:
            def normal_blocks():
                for x,y,z,_,_ in chunks('计算全量 P97/2'):
                    yield ((z-mean[2])-a*(x-mean[0])-beta*(y-mean[1]))/factor
            extra['p97_half'] = central97_half_um(normal_blocks,n)
        return dict(**extra,valid_bounds=tuple(bounds),a=a,b=beta,c=c,coeffs=np.array([a,beta,c]),envelopes=envelopes,n=n, mean_z=mean[2], rx=np.arctan(beta)*1e6, ry=-np.arctan(a)*1e6,
                    pv=1000*(peaks['Dmax'][0]-peaks['Dmin'][0]),
                    ttv=1000*(peaks['Zmax'][0]-peaks['Zmin'][0]),
                    rms=1000*np.sqrt(ss/n), std3=3000*np.sqrt(max(0.,gram[2,2])/n), peaks=peaks)


NativePlane = NativeMatrixSource
