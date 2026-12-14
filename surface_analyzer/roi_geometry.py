"""Chunked XY/display-plane region masks; no interpolation or point resampling."""
import numpy as np
from .polynomial import evaluate_polynomial_surface
from .task_control import check_task_control

def geometry_mask(first,second,roi,*,eligible=None,cancel_event=None,deadline=None):
    first,second=np.asarray(first),np.asarray(second)
    if roi.get('type')=='optical_region':
        from .image_recognition import region_point_mask
        out=region_point_mask(first,second,roi,cancel_event,deadline)
        if eligible is not None:out &= np.asarray(eligible,dtype=bool)
        return out
    n=len(first);out=np.zeros(n,dtype=bool)
    typ=roi.get('type','rect');cx=float(roi.get('cx',0));cy=float(roi.get('cy',0))
    best_distance=np.inf;best_index=-1
    for start in range(0,n,250_000):
        check_task_control(cancel_event,deadline,stage='评估'+typ+' ROI')
        end=min(n,start+250_000);a=first[start:end];b=second[start:end]
        finite=np.isfinite(a)&np.isfinite(b)
        if eligible is not None:finite &= np.asarray(eligible)[start:end]
        tol=16*np.finfo(float).eps*max(1.,abs(cx),abs(cy),float(np.max(np.abs(a[finite]))) if finite.any() else 1.,float(np.max(np.abs(b[finite]))) if finite.any() else 1.)
        if typ in ('circle','point'):
            dist=(a-cx)**2+(b-cy)**2
            inside=finite&(dist<=(float(roi['radius'])+tol)**2)
            if typ=='point':
                candidates=np.flatnonzero(inside)
                if candidates.size:
                    minimum=float(np.min(dist[candidates]));distance_tol=tol*(2*float(roi['radius'])+tol)
                    j=candidates[np.flatnonzero(dist[candidates]<=minimum+distance_tol)[0]]
                    if minimum<best_distance-distance_tol:best_distance=minimum;best_index=start+int(j)
                continue
        elif typ=='line':
            x2,y2=float(roi['x2']),float(roi['y2']);dx,dy=x2-cx,y2-cy
            length2=dx*dx+dy*dy
            if length2 <= 1e-24:continue
            t=np.clip(((a-cx)*dx+(b-cy)*dy)/length2,0,1)
            inside=finite&((a-cx-t*dx)**2+(b-cy-t*dy)**2<=(float(roi['band_width'])/2+tol)**2)
        else:
            angle=np.deg2rad(float(roi.get('angle_deg',0)))
            u=(a-cx)*np.cos(angle)+(b-cy)*np.sin(angle)
            v=-(a-cx)*np.sin(angle)+(b-cy)*np.cos(angle)
            hw,hh=float(roi['width'])/2,float(roi['height'])/2
            if not angle:
                inside=finite&(a>=cx-hw-tol)&(a<=cx+hw+tol)&(b>=cy-hh-tol)&(b<=cy+hh+tol)
            else:
                tol=16*np.finfo(float).eps*max(1.,abs(cx),abs(cy),float(np.max(np.abs(a[finite]))) if finite.any() else 1.,float(np.max(np.abs(b[finite]))) if finite.any() else 1.)
                inside=finite&(np.abs(u)<=hw+tol)&(np.abs(v)<=hh+tol)
        out[start:end]=inside
    if typ=='point' and best_index>=0:out[best_index]=True
    return out


def validate_geometry(roi):
    typ=roi.get('type','rect')
    if typ=='optical_region':
        from .image_recognition import validate_region
        validate_region(roi);return
    if typ=='smart_face':return
    if typ not in ('rect','circle','point','line'):
        raise ValueError('未知ROI类型')
    keys=['cx','cy']
    if typ=='rect':keys+=['width','height'];positive=['width','height']
    elif typ in ('circle','point'):keys+=['radius'];positive=['radius']
    else:keys+=['x2','y2','band_width'];positive=['band_width']
    try:
        values=[float(roi.get(k,0) if k in ('cx','cy') else roi[k]) for k in keys]
        if not np.isfinite(values).all() or any(float(roi[k])<=0 for k in positive):raise ValueError()
        if typ=='line' and np.hypot(roi['x2']-roi['cx'],roi['y2']-roi['cy'])<=1e-12:raise ValueError()
        if not np.isfinite(float(roi.get('angle_deg',0))):raise ValueError()
    except (KeyError,TypeError,ValueError,OverflowError):
        raise ValueError('ROI坐标必须有限，尺寸为正，线段端点不能重合') from None


class ManualRegions:
    @staticmethod
    def _gate_plot_z(x, y, z, gate):
        model = gate.get('display_polynomial_model')
        if isinstance(model, dict):
            return (z - evaluate_polynomial_surface(model, x, y)) * 1000.0
        coeffs = gate.get('display_plane_coeffs')
        if gate.get('display_mode') == 'detrended_um' and coeffs is not None and len(coeffs) == 3:
            return (z - (float(coeffs[0]) * x + float(coeffs[1]) * y + float(coeffs[2]))) * 1000.0
        return z

    def _manual_roi_domain_mask(self, x, y, z, shapes, enabled=True, *, eligible=None, cancel_event=None, deadline=None):
        """Union inside each manual view, intersection across active views."""
        if not enabled:
            return np.ones(len(x), dtype=bool)
        manual_by_view = {view: None for view in ('XY', 'XZ', 'YZ')}
        for roi in shapes or []:
            if (not roi.get('enabled', True) or
                    roi.get('type') == 'smart_face'):
                continue
            view = str(roi.get('view', 'XY')).upper()
            if view not in manual_by_view:
                view = 'XY'
            mask = self._manual_roi_mask_for_arrays(
                x, y, z, roi, eligible=eligible, cancel_event=cancel_event, deadline=deadline)
            if manual_by_view[view] is None:
                manual_by_view[view] = mask
            else:
                manual_by_view[view] |= mask
        keep = np.ones(len(x), dtype=bool)
        for mask in manual_by_view.values():
            if mask is not None:
                keep &= mask
        return keep

    def _manual_roi_mask_for_arrays(self, x, y, z, roi, *, cancel_event=None, deadline=None, eligible=None):
        view = str(roi.get('view', 'XY')).upper()
        first = x if view in ('XY', 'XZ') else y
        second = y if view == 'XY' else self._gate_plot_z(x, y, z, roi)
        return geometry_mask(first, second, roi, eligible=eligible,
                             cancel_event=cancel_event, deadline=deadline)
