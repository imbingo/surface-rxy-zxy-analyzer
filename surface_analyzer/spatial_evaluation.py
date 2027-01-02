"""Gaussian evaluation in mm. Preview maps and plane metrics are in µm."""
from dataclasses import dataclass, replace
from pathlib import Path
import math
import numpy as np

from .analysis_core import AnalysisCore
from .file_workspace import fingerprint
from .native_plane import NativeMatrixSource
from .readers import plux, datx, fizeau_asc
from .roi_geometry import geometry_mask

FACTOR = math.sqrt(math.log(2)/2)/math.pi
PRESETS = (.1, .25, .5, 1., 2., 5.)
MAX_POINTS = 1_500_000


def cutoff(mode, fixed, size, divisor, feature, percent):
    if mode == 0:
        return fixed
    if mode == 1:
        return size / divisor
    return feature * math.sqrt(-math.log2(percent / 100))


def span(width, height, axis):
    return (width, height, max(width, height), min(width, height))[axis]


def guard(n):
    if n > MAX_POINTS or n * 512 > plux.available_memory() // 2:
        raise ValueError('全分辨率评估超出预算，请缩小 ROI（最多 150 万有效点）。')


@dataclass
class Surface:
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    row: np.ndarray
    col: np.ndarray
    field: tuple
    copy_only: bool

    def __post_init__(self):
        guard(len(self.z))
        if len(self.z) < 3:
            raise ValueError('选区有效点不足。')
        self.row = self.row - self.row.min()
        self.col = self.col - self.col.min()
        self.shape = int(self.row.max()+1), int(self.col.max()+1)
        if math.prod(self.shape) > min(5000000, 6*len(self.z)):
            raise ValueError('选区过于稀疏，请选择连续面域。')
        indices = np.full(self.shape, -1, dtype=int)
        indices[self.row, self.col] = np.arange(len(self.z))
        if (indices >= 0).sum() != len(self.z):
            raise ValueError('测点网格有重叠。')
        pitch = []
        for grid in (indices.T, indices):
            a, b = grid[:-1], grid[1:]
            mask = (a >= 0) & (b >= 0)
            if not mask.any():
                raise ValueError('缺少相邻网格点，无法确定物理间距。')
            left, right = a[mask], b[mask]
            steps = np.hypot(self.x[right]-self.x[left], self.y[right]-self.y[left])
            if steps.min() <= 1e-12 or not np.allclose(steps, steps[0], rtol=1e-5, atol=1e-12):
                raise ValueError('需要等间距高度矩阵。')
            pitch.append(float(np.median(steps)))
        self.pitch = tuple(pitch)
        self.size = self.shape[1]*pitch[0], self.shape[0]*pitch[1]
        if not self.field:
            self.field = self.size
        self.coeff = AnalysisCore.fit_plane(self.x, self.y, self.z)
        self.base = self.coeff[0]*self.x + self.coeff[1]*self.y + self.coeff[2]
        self.factor = 1000 / math.hypot(*self.coeff[:2], 1)

    def evaluate(self, wavelength, cancel):
        sigma = round(wavelength * FACTOR, 6)
        z = self.z
        if wavelength:
            if not .0001 <= sigma <= 1000 or wavelength < 2*max(self.pitch):
                raise ValueError('截止波长低于两倍采样间距或超出 σ 范围。')
            if sigma/min(self.pitch) > 2000:
                raise ValueError('卷积半径过大，请减小截止波长。')
            z = AnalysisCore.spatial_gaussian_filter(
                self.x, self.y, z, sigma, (self.row,self.col), cancel_event=cancel)
        metrics = AnalysisCore.compute_plane_metrics(self.x,self.y,z)
        a,b,c = metrics['coeffs']
        residual = (z-a*self.x-b*self.y-c)*1000/math.hypot(a,b,1)
        values = (metrics['pv'], metrics['rms'], residual.max(), -residual.min())
        step = max(1, math.ceil(max(self.shape)/600))
        image = np.full(self.shape, np.nan)
        image[self.row,self.col] = (z-self.base)*self.factor
        return values, image[::step,::step].copy()


def from_native(source, pipeline, roi, shapes, ctx, *, sampled_pose=None):
    if sampled_pose is None:
        pose, sign = source.pose(pipeline)
    else:
        pose, sign = sampled_pose, 1.
    affine = pose @ source.pixel_to_xy
    l,r,b,t = source.window(pose,roi)
    blocks = []
    n = 0
    for i in range(b,t,source.batch):
        ctx.check_cancel()
        block = source.raw[i:min(i+source.batch,t),l:r]
        rr,cc = np.nonzero(np.isfinite(block))
        z = block[rr,cc].astype(float)*source.z_scale_to_mm*sign
        rr += i
        cc += l
        x,y,_ = affine @ np.vstack((cc,rr,np.ones(len(rr))))
        keep = np.ones(len(rr), bool)
        if roi:
            keep &= (x>=roi[0]) & (x<=roi[1]) & (y>=roi[2]) & (y<=roi[3])
        if shapes:
            keep &= np.logical_or.reduce([geometry_mask(x,y,s) for s in shapes])
        if keep.any():
            n += int(keep.sum())
            guard(n)
            blocks.append(tuple(v[keep] for v in (x,y,z,rr,cc)))
    if not n:
        raise ValueError('ROI 中没有有效点。')
    h,w = source.raw.shape
    return Surface(*(np.concatenate(v) for v in zip(*blocks)),
                   (w*abs(source.dx), h*abs(source.dy)), True)


def prepare(host, *, origin_only=False):
    """Snapshot UI state before dispatch. Never use a decimated pitch."""
    panel = getattr(host,'matrix_panel',None)
    if panel is not None:
        source, pipeline, roi = panel.plane, tuple(panel.pipeline), panel.roi
        return lambda ctx: from_native(source,pipeline,roi,[],ctx)
    info = host.import_info
    rc = host._matrix_rc_for_current_data()
    if rc is None or (not origin_only and host.last_metrics is None):
        raise ValueError('请先导入规则高度矩阵并完成计算。')
    if not origin_only and host.cb_filter.currentIndex() not in (0,4):
        raise ValueError('请先关闭其他剔除模式，避免切换滤波后参与点改变。')
    if not info.get('sampled'):
        idx = host.active_idx
        guard(len(idx))
        xyz = host.get_final_transformed_data(host.df_raw)
        arrays = [np.asarray(v)[idx] for v in (*xyz,*rc)]
        grid = info.get('source_grid') or {}
        field = tuple(abs(p)*n for p,n in zip(grid.get('pitch',()),grid.get('shape',())[::-1]))
        if len(field) != 2:
            try:
                field = (int(info['matrix_cols'])*abs(float(info['matrix_pitch_x_um']))/1000,
                         int(info['matrix_rows'])*abs(float(info['matrix_pitch_y_um']))/1000)
            except (KeyError, TypeError, ValueError):
                field = None
            if not field and len(idx) != len(host.df_raw):
                raise ValueError('缺少全幅尺寸和间距，请重新导入矩阵。')
        if field and not all(np.isfinite(v) and v > 0 for v in field):
            raise ValueError('全幅尺寸无效，请核对矩阵间距。')
        return lambda ctx: Surface(*arrays,field,False)
    kind = info.get('builtin_instrument')
    shapes = [s.copy() for s in host.roi_shapes if s.get('enabled',True)] if host._roi_is_active() else []
    pipeline = tuple(host.transform_pipeline)
    if not origin_only and any(action != 'ORIGIN(0,0)' and not action.startswith('SHIFT(') for action in pipeline):
        raise ValueError('抽样回读仅支持中心归零，请撤销其他姿态变换或改用全量导入。')
    if (kind not in ('sensofar_plux','fizeau_asc','fizeau_datx')
            or not host.manual_mask.all() or any(s.get('view','XY')!='XY' or
            s.get('type') in ('point','smart_face') for s in shapes)):
        raise ValueError('抽样回读支持 PLUX / ASC / DATX 和手动 XY 面域，请取消删点和不支持的选区或改用全量导入。')
    path = Path(info['source_path'])
    expected_stamp = next((e.fingerprint for e in getattr(host,'_workspace_files',())
                           if e.path == path), None)
    layer = info.get('format_extension_layer') or None
    shape = tuple(info['source_grid']['shape'])
    frame = host.df_raw
    rows,cols = (frame[k].to_numpy(int) for k in ('_matrix_row','_matrix_col'))
    expected = frame[['X','Y','Z']].to_numpy()
    def read(ctx):
        ctx = replace(ctx, layer_id=layer or ctx.layer_id)
        ctx.check_cancel()
        stamp = fingerprint(path)
        if expected_stamp and expected_stamp != stamp:
            raise ValueError('源文件已改变，请重新导入。')
        if kind == 'sensofar_plux':
            raw,dx,dy = plux.read(path,ctx,native=True)
            source = NativeMatrixSource(raw,dx,dy,ctx.check_cancel)
        else:
            data = (datx if kind=='fizeau_datx' else fizeau_asc).read(path,ctx)
            source = NativeMatrixSource(data['z'], data['pitch_x_mm'],data['pitch_y_mm'],
                ctx.check_cancel,origin=data.get('origin_xy_mm',(0,0)),scale=1.)
        if tuple(source.raw.shape) != shape:
            raise ValueError('源矩阵尺寸发生变化，请重新导入。')
        ox,oy = source.pixel_to_xy[:2,2]
        actual = np.column_stack((ox+cols*source.dx, oy+rows*source.dy,
                                  source.raw[rows,cols].astype(float)*source.z_scale_to_mm))
        if fingerprint(path)!=stamp or not np.allclose(expected,actual,rtol=1e-7,atol=1e-11):
            raise ValueError('源文件或单位与当前测点不匹配，请重新导入。')
        # A strided grid need not include the outermost pixels. Reuse the
        # host's sampled bounds, never the native bounds or ROI bounds.
        from .pose_operations import evaluate_pose
        *_, pose = evaluate_pose(*expected.T, pipeline, return_affine=True)
        if origin_only:
            from .origin_shift import native_offset
            return native_offset(source,pose,shapes,ctx)
        return from_native(source,[],None,shapes,ctx,sampled_pose=pose)
    return read
