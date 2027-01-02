"""Fixed XY translations in the displayed frame. Coordinates in mm."""
from copy import deepcopy
import numpy as np
from .pose_operations import shift_action


def translate_shapes(shapes, dx, dy):
    def move(item, fallback='XY'):
        view = str(item.get('view', fallback)).upper()
        u, v = (dy if view == 'YZ' else dx), (dy if view == 'XY' else 0.)
        # Retain upstream precision even after subtracting a large origin.
        if item.get('type') in ('rect','circle','point','line'):
            item['shift_scale_mm'] = max(abs(dx),abs(dy),item.get('shift_scale_mm',0.),
                                         abs(item.get('cx',0.)),abs(item.get('cy',0.)))
        for key, amount in [('cx',u),('cy',v),('x2',u),('y2',v),
                            ('seed_x',dx),('seed_y',dy)]:
            if key in item:
                item[key] += amount
        if 'bounds' in item:
            for axis, amount in [('x',u),('y',v)]:
                for end in ('min','max'):
                    item['bounds'][axis+'_'+end] += amount
        coeffs = item.get('display_plane_coeffs')
        if coeffs is not None:
            a,b,c = coeffs
            item['display_plane_coeffs'] = [a,b,c-a*dx-b*dy]
        model = item.get('display_polynomial_model')
        if model is not None:
            # Several shapes may share a model in a live session.
            item['display_polynomial_model'] = dict(model,
                x_center=model['x_center']+dx, y_center=model['y_center']+dy)
        for axis in ('xy','xz','yz'):
            key = 'optional_'+axis+'_gate'
            if item.get(key):
                item[key] = deepcopy(item[key])
                move(item[key],axis.upper())
    out = [deepcopy(shape) for shape in shapes]
    for i,shape in enumerate(out):
        if shape.get('type')=='optical_region':
            from .roi_tools import transform_xy_rois
            out[i] = transform_xy_rois([shape],[[1,0,dx],[0,1,dy],[0,0,1]])[0]
        else:
            move(shape)
    return out


def native_offset(source, pose, shapes, ctx):
    from .roi_geometry import geometry_mask
    affine = pose @ source.pixel_to_xy
    low, high = np.full(2,np.inf), np.full(2,-np.inf)
    for i in range(0,len(source.raw),source.batch):
        ctx.report(int(100*i/len(source.raw)), '扫描全分辨率归零范围')
        rr,cc = np.nonzero(np.isfinite(source.raw[i:i+source.batch]))
        if not len(rr):
            continue
        x,y,_ = affine @ np.vstack((cc,rr+i,np.ones(len(rr))))
        if shapes:
            keep = np.zeros(len(rr),bool)
            for shape in shapes:
                keep |= geometry_mask(x,y,shape,cancel_event=ctx.cancel_event)
            x,y = x[keep],y[keep]
        if len(x):
            low = np.minimum(low,[x.min(),y.min()])
            high = np.maximum(high,[x.max(),y.max()])
    if not np.isfinite(low).all():
        raise ValueError('选区没有有效点，未归零。')
    return -low/2-high/2


def zero_current(host):
    from .format_extensions import ReadContext
    from PyQt6.QtWidgets import QMessageBox
    if host._task_thread is not None:
        return
    if host.df_raw is None:
        if host.matrix_panel is not None:
            host.matrix_panel.zero_current()
        return
    frame = host.df_raw
    def state():
        return (host._df_version, tuple(host.transform_pipeline), host.roi_enabled,
                repr(host.roi_shapes), host._mask_runtime_signature(host.manual_mask))
    before = state()

    def commit(offset):
        if host.df_raw is not frame or state()!=before:
            host._show_status('数据或选区已更新，请重新归零。')
            return
        dx,dy = map(float,offset)
        action = shift_action(dx,dy)
        host.roi_shapes = translate_shapes(host.roi_shapes,dx,dy)
        host._append_transform(action)
        host._refresh_roi_ui(update=False)

    if host.import_info.get('sampled'):
        from .spatial_evaluation import prepare
        try:
            read = prepare(host, origin_only=True)
        except (ValueError, KeyError) as exc:
            if getattr(host,'_automation_mode',False):
                raise ValueError('无法可靠回读全分辨率归零范围') from exc
            if QMessageBox.question(host,'抽样归零',
                    '无法准确映射全量选区或删点。仅按当前抽样点计算归零中心？',
                    QMessageBox.StandardButton.Yes|QMessageBox.StandardButton.Cancel,
                    QMessageBox.StandardButton.Cancel)!=QMessageBox.StandardButton.Yes:
                return
        else:
            def work(progress,cancel):
                return read(ReadContext(progress,cancel))
            def failed(message):
                if host.df_raw is frame:
                    host._show_status(f'全分辨率归零已中止，未修改坐标。{message}',12000)
            host._run_background_task('全分辨率归零',work,commit,on_error=failed)
            return
    x,y,z = host.get_final_transformed_data(frame)
    keep = np.isfinite(x)&np.isfinite(y)&np.isfinite(z)
    if host.manual_mask is not None:
        keep &= host.manual_mask
    keep &= host._get_effective_roi_mask_cached(x,y,z,host._matrix_rc_for_current_data())
    if not keep.any():
        host._show_status('选区没有有效点，未归零。')
        return
    commit([-(v.min()/2+v.max()/2) for v in (x[keep],y[keep])])
    if host.import_info.get('sampled'):
        host._show_status('已按抽样有效点归零。')
