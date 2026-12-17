"""Qt-free numerical engine for VIG image-plane analysis."""

from __future__ import annotations

import time
from copy import deepcopy

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.spatial import cKDTree
from .matching_diagnostics import input_summary, xy_summary, fixed_summary, VigMatchingError


pi = 3.14159
q = 1.6E-19
m = 9.1E-31
D1 = 100E-6
D2 = 100E-6
D3 = 100E-6
Ek = 5000
V1 = 0
V2 = -3685
V3 = 0
R0_RANGE = np.array([0, 2E-6, 5E-6, 10E-6, 15E-6, 20E-6, 25E-6])
_CS_DESIGN = np.column_stack((R0_RANGE, R0_RANGE ** 3))
_CS_PINV_T = np.linalg.pinv(_CS_DESIGN).T  # shape (7, 2)
DEFAULT_CHUNK_SIZE = 256


def phi_detail(z, S, D1, D2, V1, V2):
    z_pos = (2 * z + S) / D1
    z_neg = (2 * z - S) / D2
    A = z_pos * D1 * np.arctan(z_pos)
    B = z_neg * D2 * np.arctan(z_neg)
    phi_z = (V2 - V1) / (2 * pi * S) * (A - B) + (V1 + V2) / 2
    return phi_z


def detail_einzel_cal(S1, S2, E2, D1, D2, D3, V1, V2, V3):
    d1 = (E2 + S1) / 2
    d2 = (E2 + S2) / 2
    z_range = 20000
    z = np.linspace(-1000E-6, 1000E-6, z_range)

    phi_z_tot = phi_detail(z + d1, S1, D1, D2, V1, V2) + \
                phi_detail(z - d2, S2, D2, D3, V2, V3) - V2
    phi_d1z = np.diff(phi_z_tot) / np.diff(z)
    phi_d1z = np.append(phi_d1z, phi_d1z[-1])
    phi_d2z = np.diff(phi_d1z) / np.diff(z)
    phi_d2z = np.append(phi_d2z, phi_d2z[-1])
    phi_d3z = np.diff(phi_d2z) / np.diff(z)
    phi_d3z = np.append(phi_d3z, phi_d3z[-1])
    phi_d4z = np.diff(phi_d3z) / np.diff(z)
    phi_d4z = np.append(phi_d4z, phi_d4z[-1])
    return z, [phi_d1z, phi_d2z, phi_d3z, phi_d4z]


def Cs_func(x, f, cs):
    return -x / f - cs * x ** 3 / f ** 4


def _fit_cs_closed_form(angles_batch):
    """Closed-form linear least squares for Cs_func(x, f, cs) = a*x + b*x^3."""
    angles = np.asarray(angles_batch, dtype=float)
    if angles.ndim == 1:
        angles = angles.reshape(1, -1)
    if angles.shape[1] != len(R0_RANGE) or not np.isfinite(angles).all():
        raise ValueError('Cs 拟合失败：出射角包含非有限值或长度不匹配')
    ab = angles @ _CS_PINV_T
    a = ab[:, 0]
    b = ab[:, 1]
    if not (np.isfinite(a).all() and np.isfinite(b).all()) or np.any(a == 0.0):
        raise ValueError('Cs 拟合失败：线性最小二乘求解出现奇异焦距')
    f_img = -1.0 / a
    cs_img = -b * (f_img ** 4)
    if not (np.isfinite(f_img).all() and np.isfinite(cs_img).all()):
        raise ValueError('Cs 拟合失败：焦距或球差非有限值')
    return f_img, cs_img


def fit_Cs(Cs_func_arg, rs, angle_s, p0_init=[0.5, 0.02]):
    rs_arr = np.asarray(rs, dtype=float).reshape(-1)
    if Cs_func_arg is Cs_func and len(rs_arr) == len(R0_RANGE) and np.array_equal(rs_arr, R0_RANGE):
        f_arr, cs_arr = _fit_cs_closed_form(np.asarray(angle_s, dtype=float))
        return float(f_arr[0]), float(cs_arr[0])
    param, extras = curve_fit(Cs_func_arg, rs, angle_s, p0=p0_init, maxfev=10000)
    f, cs = param
    return f, cs


def _trace_rays_py(dz, r0s, vz0, phi_d1z, phi_d2z, phi_d3z, phi_d4z, qm):
    """Euler integration matching the standalone tool's ray trace."""
    n_rays = len(r0s)
    out = np.zeros((n_rays, 3))
    for k in range(n_rays):
        r, vz, vr = r0s[k], vz0, 0.0
        for i in range(len(phi_d1z)):
            dt = dz / vz
            r += vr * dt
            vr += (-0.5 * phi_d2z[i] * r + 1 / 16 * phi_d4z[i] * r ** 3) * qm * dt
            vz += (phi_d1z[i] - 0.25 * phi_d3z[i] * r * r) * qm * dt
        out[k, 0] = r
        out[k, 1] = vz
        out[k, 2] = vr
    return out


def _phi_derivatives_batch(vig_up, vig_low, t_mid):
    """Compute 1st..4th axial derivatives directly in contiguous (steps, count) layout."""
    count = len(vig_up)
    z = np.linspace(-1000E-6, 1000E-6, 20000)
    if count == 0:
        empty = np.empty((len(z), 0), dtype=float)
        return z, [empty, empty, empty, empty]
    inv_dz = 1.0 / (z[1] - z[0])
    s1 = vig_up[None, :] / 1e6
    s2 = vig_low[None, :] / 1e6
    e2 = t_mid[None, :] / 1e6
    d1 = (e2 + s1) * 0.5
    d2 = (e2 + s2) * 0.5
    z_col = z[:, None]
    current = (
        phi_detail(z_col + d1, s1, D1, D2, V1, V2)
        + phi_detail(z_col - d2, s2, D2, D3, V2, V3)
        - V2
    )
    derivatives = []
    for _ in range(4):
        nxt = np.empty_like(current)
        np.subtract(current[1:], current[:-1], out=nxt[:-1])
        nxt[:-1] *= inv_dz
        nxt[-1] = nxt[-2]
        derivatives.append(nxt)
        current = nxt
    del current
    return z, derivatives


def _trace_rays_batch(dz, phi_sets, check_cancel=None, ek=Ek, already_transposed=False):
    if already_transposed:
        p1, p2, p3, p4 = (p[:, :, None] for p in phi_sets)
    else:
        p1, p2, p3, p4 = (np.ascontiguousarray(np.asarray(p, dtype=float).T)[:, :, None] for p in phi_sets)
    steps, count, _ = p1.shape
    vz0 = (2 * ek * q / m) ** 0.5
    qm = q / m
    r = np.broadcast_to(R0_RANGE, (count, len(R0_RANGE))).copy()
    vz = np.full_like(r, vz0)
    vr = np.zeros_like(r)
    dt = np.empty_like(r)
    r2 = np.empty_like(r)
    for i in range(steps):
        if check_cancel is not None and i % 2000 == 0:
            check_cancel()
        np.divide(dz, vz, out=dt)
        r += vr * dt
        np.multiply(r, r, out=r2)
        qdt = qm * dt
        vr += (-0.5 * p2[i] * r + 0.0625 * p4[i] * (r * r2)) * qdt
        vz += (p1[i] - 0.25 * p3[i] * r2) * qdt
    return r, vz, vr


def _image_traces_batch(keys, check_cancel=None, ek=Ek + V1):
    keys = np.asarray(keys, dtype=float).reshape(-1, 3)
    if not len(keys):
        return []
    z, phi_sets = _phi_derivatives_batch(keys[:, 0], keys[:, 1], keys[:, 2])
    r_end, vz_end, vr_end = _trace_rays_batch(
        z[1] - z[0], phi_sets, check_cancel, ek=ek, already_transposed=True)
    del phi_sets
    exit_angles = vr_end / vz_end
    with np.errstate(divide='ignore', invalid='ignore'):
        principle_zs = z[-1] - (R0_RANGE[None, 1:] - r_end[:, 1:]) / np.abs(exit_angles[:, 1:])
    img_principle_zs = np.nanmean(principle_zs, axis=1)
    f_imgs, cs_imgs = _fit_cs_closed_form(exit_angles)
    return [
        (float(img_principle_zs[i]), float(f_imgs[i]), float(cs_imgs[i]))
        for i in range(len(keys))
    ]


def fast_image_trace(Ek, z, phi_sets):
    """Trace one key using the same batched NumPy kernel as production."""
    r_end, vz_end, vr_end = _trace_rays_batch(
        z[1] - z[0], [np.asarray(values, dtype=float)[None, :] for values in phi_sets],
        ek=Ek)
    exit_angles = vr_end[0] / vz_end[0]
    principle_zs = z[-1] - (
        R0_RANGE[1:] - r_end[0, 1:]) / np.abs(exit_angles[1:])
    img_principle_z = np.nanmean(principle_zs)
    f_img, cs_img = fit_Cs(
        Cs_func, list(R0_RANGE), list(exit_angles), p0_init=[0.5, 0.02])
    return img_principle_z, f_img, cs_img


def warm_up_kernel():
    """Compatibility no-op; NumPy does not need a JIT warm-up."""
    return None


def calculate_zimg2low_from_df(
        df_data, check_cancel=None, progress=None, on_error=None,
        chunk_size=DEFAULT_CHUNK_SIZE, z_low_values=None):
    """Calculate images for cached unique keys in bounded NumPy batches.

    ``progress`` receives (completed_rows, total_rows); ``on_error`` receives
    (row_index, message) for individual rows that cannot be calculated.
    """
    total_rows = len(df_data)
    chunk_size = max(1, int(chunk_size))
    if z_low_values is not None:
        z_low_arr = np.asarray(z_low_values, dtype=float).reshape(-1)
        if len(z_low_arr) != total_rows:
            raise ValueError(f'z_low 点数 ({len(z_low_arr)}) 与数据行数 ({total_rows}) 不一致')
    elif 'z_low' in df_data.columns:
        z_low_arr = pd.to_numeric(df_data['z_low'], errors='coerce').to_numpy(dtype=float)
    else:
        z_low_arr = np.zeros(total_rows, dtype=float)

    index_arr = df_data.index.to_numpy()
    x_arr = df_data['X'].to_numpy()
    y_arr = df_data['Y'].to_numpy()
    t_up_arr = df_data['thickness_up'].to_numpy()
    t_mid_arr = df_data['thickness_mid'].to_numpy(dtype=float)
    t_low_arr = df_data['thickness_low'].to_numpy(dtype=float)
    v_low_arr = df_data['VIG_low'].to_numpy(dtype=float)
    v_up_arr = df_data['VIG_up'].to_numpy(dtype=float)

    f_img_out = np.full(total_rows, np.nan, dtype=float)
    img_pz_out = np.full(total_rows, np.nan, dtype=float)
    z_img_out = np.full(total_rows, np.nan, dtype=float)
    z_img2low_out = np.full(total_rows, np.nan, dtype=float)
    image_out = np.full(total_rows, np.nan, dtype=float)

    finite_mask = (
        np.isfinite(v_up_arr) & np.isfinite(v_low_arr)
        & np.isfinite(t_mid_arr) & np.isfinite(z_low_arr)
    )
    invalid_positions = np.flatnonzero(~finite_mask)
    invalid_rows = int(len(invalid_positions))
    if on_error is not None and invalid_rows:
        for pos in invalid_positions:
            on_error(index_arr[pos], '输入参数包含非有限值')

    valid_positions = np.flatnonzero(finite_mask)
    keys = []
    row_positions = {}
    if len(valid_positions):
        vu_list = v_up_arr[valid_positions].tolist()
        vl_list = v_low_arr[valid_positions].tolist()
        tm_list = t_mid_arr[valid_positions].tolist()
        for pos, vu, vl, tm in zip(valid_positions.tolist(), vu_list, vl_list, tm_list):
            key = (vu, vl, tm)
            bucket = row_positions.get(key)
            if bucket is None:
                row_positions[key] = [pos]
                keys.append(key)
            else:
                bucket.append(pos)

    unique_keys = np.asarray(keys, dtype=float).reshape(-1, 3)
    processed_rows = invalid_rows
    chunks = [unique_keys[start:start + chunk_size] for start in range(0, len(unique_keys), chunk_size)]

    def _run_chunk(chunk):
        if check_cancel is not None:
            check_cancel()
        try:
            return chunk, _image_traces_batch(chunk, check_cancel), []
        except Exception:
            if check_cancel is not None:
                check_cancel()
            values = []
            chunk_errors = []
            for key in chunk:
                try:
                    values.append(_image_traces_batch([key], check_cancel)[0])
                except Exception as exc:
                    if check_cancel is not None:
                        check_cancel()
                    values.append(None)
                    chunk_errors.append((tuple(float(v) for v in key), str(exc)))
            return chunk, values, chunk_errors

    def _apply_chunk_result(chunk, values, chunk_errors):
        nonlocal processed_rows
        if on_error is not None:
            for key_tuple, msg in chunk_errors:
                for position in row_positions[key_tuple]:
                    on_error(index_arr[position], msg)
        for key, fit in zip(chunk, values):
            key_tuple = (float(key[0]), float(key[1]), float(key[2]))
            positions = row_positions.get(key_tuple, ())
            if fit is None:
                processed_rows += len(positions)
                continue
            img_z, f_img, _cs_img = fit
            pos_arr = np.asarray(positions, dtype=int)
            img_z_um = img_z * 1e6
            f_img_um = f_img * 1e6
            z_img2low_vals = (t_low_arr[pos_arr] + key_tuple[1] + key_tuple[2] * 0.5) - img_z_um - f_img_um
            z_img_vals = z_low_arr[pos_arr] + z_img2low_vals
            f_img_out[pos_arr] = f_img_um
            img_pz_out[pos_arr] = img_z_um
            z_img_out[pos_arr] = z_img_vals
            z_img2low_out[pos_arr] = z_img2low_vals
            image_out[pos_arr] = -z_img_vals
            processed_rows += len(positions)
        done = min(processed_rows, total_rows)
        if progress is not None:
            progress(done, total_rows)

    for ch in chunks:
        ch, vals, errs = _run_chunk(ch)
        _apply_chunk_result(ch, vals, errs)

    if progress is not None and total_rows == 0:
        progress(0, 0)
    return pd.DataFrame({
        'Index': index_arr,
        'X': x_arr,
        'Y': y_arr,
        'z_low': z_low_arr,
        'thickness_up': t_up_arr,
        'thickness_mid': t_mid_arr,
        'thickness_low': t_low_arr,
        'VIG_low': v_low_arr,
        'VIG_up': v_up_arr,
        'f_img': f_img_out,
        'img_principle_z': img_pz_out,
        'z_img': z_img_out,
        'z_img2low': z_img2low_out,
        'image': image_out,
    })


def plane(x, y, Ry, Rx, Z):
    return -x * Ry + y * Rx + Z


def plane_fit(x, y, z):
    x = np.asarray(x, dtype=float).reshape(-1)
    y = np.asarray(y, dtype=float).reshape(-1)
    z = np.asarray(z, dtype=float).reshape(-1)
    if len(z) < 3:
        raise ValueError('有效点不足或共线，无法拟合平面')
    design = np.column_stack((-x, y, np.ones_like(x)))
    coefficients, _, rank, _ = np.linalg.lstsq(design, z, rcond=None)
    if rank < 3:
        raise ValueError('有效点不足或共线，无法拟合平面')
    Ry, Rx, Z = coefficients
    residuals = plane(x, y, Ry, Rx, Z) - z
    rms = np.sqrt(np.mean(residuals ** 2))
    return Ry, Rx, Z, rms


def _detrend_z_low_um(x_mm, y_mm, z_low_um):
    """Remove a 1st-order plane from absolute z_low (µm) and return high-order residuals (µm)."""
    x_m = np.asarray(x_mm, dtype=float).reshape(-1) * 1e-3
    y_m = np.asarray(y_mm, dtype=float).reshape(-1) * 1e-3
    z_m = np.asarray(z_low_um, dtype=float).reshape(-1) * 1e-6
    x_c = float(np.mean(x_m))
    y_c = float(np.mean(y_m))
    ry, rx, z0, _ = plane_fit(x_m - x_c, y_m - y_c, z_m)
    fitted_m = plane(x_m - x_c, y_m - y_c, ry, rx, z0)
    return (z_m - fitted_m) * 1e6


def process_plane_from_df(df_results):
    """Fit the VIG image plane (z_img) and return its metrics and plot arrays."""
    df = df_results.copy()
    x = pd.to_numeric(df['X'], errors='coerce')
    y = pd.to_numeric(df['Y'], errors='coerce')
    if 'z_img' in df.columns:
        z = pd.to_numeric(df['z_img'], errors='coerce')
        sign = 1.0
    else:
        z = pd.to_numeric(df['image'], errors='coerce')
        sign = -1.0
    valid = x.notna() & y.notna() & z.notna()
    x = x[valid].values
    y = y[valid].values
    z = z[valid].values * sign

    x_m = x * 1e-3
    y_m = y * 1e-3
    z_m = z * 1e-6
    x_center = np.mean(x_m)
    y_center = np.mean(y_m)
    x_m = x_m - x_center
    y_m = y_m - y_center

    Ry, Rx, Z, rms = plane_fit(x_m, y_m, z_m)
    fitted_z = plane(x_m, y_m, Ry, Rx, Z)
    residuals = z_m - fitted_z
    std3 = np.std(residuals) * 3
    p_low, p_high = np.percentile(residuals, [1.5, 98.5])
    p97_half = (p_high - p_low) / 2

    xs_plot = x_m * 1e3
    ys_plot = y_m * 1e3
    zs_plot = z_m * 1e6

    X = np.linspace(np.min(x_m), np.max(x_m), 60)
    Y = np.linspace(np.min(y_m), np.max(y_m), 60)
    X, Y = np.meshgrid(X, Y)
    Z_fit = plane(X, Y, Ry, Rx, Z)

    return {
        'Ry': Ry, 'Rx': Rx, 'Z': Z, 'rms': rms, 'std3': std3, 'p97_half': p97_half,
        'xs_plot': xs_plot, 'ys_plot': ys_plot, 'zs_plot': zs_plot,
        'X_plot': X * 1e3, 'Y_plot': Y * 1e3, 'Z_fit_plot': Z_fit * 1e6,
        'valid_mask': valid.to_numpy(), 'residuals_m': residuals,
    }


def _match_by_xy_details(ref_xy, other_xy, tol, check=lambda: None):
    """The existing mutual-nearest rule, with exact aggregate counters."""
    ref_xy=np.asarray(ref_xy,dtype=float);other_xy=np.asarray(other_xy,dtype=float)
    if ref_xy.ndim!=2 or ref_xy.shape[1]!=2:raise ValueError('ref_xy 必须是 (N, 2) 坐标数组')
    if other_xy.ndim!=2 or other_xy.shape[1]!=2:raise ValueError('other_xy 必须是 (N, 2) 坐标数组')
    tol=float(tol)
    if not np.isfinite(tol) or tol<=0:raise ValueError('XY 匹配容差必须大于 0')
    check()
    ri=np.flatnonzero(np.isfinite(ref_xy).all(axis=1))
    oi=np.flatnonzero(np.isfinite(other_xy).all(axis=1))
    stats=dict(mode='mutual_nearest',reference_finite_points=len(ri),other_finite_points=len(oi),
        within_tolerance_points=0,accepted_points=0,removed_by_mutual=0,nearest_distance_mm=None)
    if not len(ri) or not len(oi):return np.array([],dtype=int),np.array([],dtype=int),stats
    reference,other=ref_xy[ri],other_xy[oi]
    tree_other=cKDTree(other);check();tree_ref=cKDTree(reference);check()
    distance=np.empty(len(ri));nearest_other=np.empty(len(ri),dtype=int)
    nearest_ref=np.empty(len(oi),dtype=int)
    for start in range(0,len(ri),32768):
        check();stop=min(len(ri),start+32768)
        distance[start:stop],nearest_other[start:stop]=tree_other.query(reference[start:stop],k=1)
    for start in range(0,len(oi),32768):
        check();stop=min(len(oi),start+32768)
        _,nearest_ref[start:stop]=tree_ref.query(other[start:stop],k=1)
    within=distance<=tol
    keep=np.zeros(len(ri),dtype=bool)
    eligible=np.flatnonzero(within)
    keep[eligible]=nearest_ref[nearest_other[eligible]]==eligible
    stats.update(within_tolerance_points=int(within.sum()),accepted_points=int(keep.sum()),
        removed_by_mutual=int(within.sum()-keep.sum()))
    finite_distances=distance[np.isfinite(distance)]
    if len(finite_distances):
        check()
        stats['nearest_distance_mm']=dict(min=float(finite_distances.min()),
            median=float(np.median(finite_distances)),max=float(finite_distances.max()))
    return ri[keep].astype(int),oi[nearest_other[keep]].astype(int),stats


def match_by_xy(ref_xy, other_xy, tol):
    """Return mutual-nearest XY pairs within ``tol`` mm, ordered by reference row."""
    ref,other,_=_match_by_xy_details(ref_xy,other_xy,tol)
    return ref,other

def _record_arrays(record, label):
    try:
        x = np.asarray(record['x'], dtype=float).reshape(-1)
        y = np.asarray(record['y'], dtype=float).reshape(-1)
        z = np.asarray(record['z'], dtype=float).reshape(-1)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f'{label} 数据格式无效：需要 x、y、z 数组') from exc
    if not (len(x) == len(y) == len(z)):
        raise ValueError(f'{label} 的 X/Y/Z 点数不一致')
    return x, y, z


def _paired_signature(record, tag, check_cancel=lambda: None):
    import hashlib
    from surface_analyzer.thickness_correspondence import record_signature
    digest=hashlib.sha256(record_signature(record,check_cancel).encode())
    for key in ('stack_indices','source_indices'):
        digest.update(np.asarray(tag[key],dtype='<i8').tobytes())
    digest.update(str(tag['id']).encode())
    return digest.hexdigest()


def reuse_thickness_inputs(records, correspondence=None, check_cancel=lambda: None, progress=lambda value,text: None):
    """Reuse the successful thickness row groups without any new XY matching."""
    from surface_analyzer.thickness_correspondence import validate
    rows=validate(records,correspondence,check_cancel,progress)
    roles={'two':'base1','three':'stack','up':'base2'}
    reference=records['stack'];stack_rows=rows['stack']
    x=np.asarray(reference['x'])[stack_rows].copy()
    y=np.asarray(reference['y'])[stack_rows].copy()
    inputs={}
    for i,(slot,role) in enumerate(roles.items()):
        progress(55+i*15,'整理 '+slot+' 的膜厚已确认点组')
        check_cancel()
        record=records[role];index=rows[role]
        dx,dy=(0.,0.) if role=='stack' else (float(record.get('offset_x',0)),float(record.get('offset_y',0)))
        tag=dict(id=correspondence['id'],schema_version=1,slot=slot,
                 stack_indices=stack_rows.copy(),source_indices=index.copy(),
                 matched_count=len(index),source_count=len(record['z']),
                 stack_count=len(reference['z']),tolerance_mm=correspondence['tolerance_mm'])
        entry = {**record,'x':x.copy(),'y':y.copy(),
            'z':np.asarray(record['z'])[index].copy(),'n':len(index),
            'offset_x':0.,'offset_y':0.,'single_recipe':None,
            '_thickness_correspondence':tag,
            'source_path':record.get('source_path') or (record.get('import_info') or {}).get('source_path',''),
            'thickness_input':dict(role=role,source_offset_mm=[dx,dy],
                two_layer_source_offset_mm=[float(records['base1'].get('offset_x',0)),float(records['base1'].get('offset_y',0))],
                applied_offset_mm=[dx,dy],reference='膜厚总成坐标',matching_mode='saved_correspondence',
                correspondence_id=tag['id'],matched_count=len(index),source_count=len(record['z']),
                registration_mode='reference' if role=='stack' else record.get('registration_mode','none'),
                source_single_recipe=record.get('single_recipe'),
                source_xy_mm=xy_summary(record['x'],record['y'],check_cancel),
                registered_source_xy_mm=xy_summary(np.asarray(record['x'])+dx,np.asarray(record['y'])+dy,check_cancel))}
        if record.get('z_down') is not None and len(record['z_down']) == len(record['z']):
            entry['z_down'] = np.asarray(record['z_down'], dtype=float)[index].copy()
        inputs[slot] = entry
        tag['signature']=_paired_signature(inputs[slot],tag,check_cancel)
    return inputs


def _saved_pair_maps(two, three, thickness, check_cancel):
    """A linked input must remain intact; never fall back to a different matcher."""
    linked=any(isinstance(record,dict) and record.get('_thickness_correspondence')
               for record in (two,three,thickness.get('up')))
    if not linked:return None
    message='膜厚复用点组已被替换或修改，请重新计算三层膜厚并复用；独立导入请先清空复用输入。'
    reference=two.get('_thickness_correspondence')
    if not reference:raise ValueError(message)
    maps={}
    for key,record in [('two',two),('three',three),('up',thickness.get('up'))]:
        if key=='up' and not isinstance(record,dict):continue  # Explicit fixed-thickness mode.
        tag=record.get('_thickness_correspondence')
        if not tag or tag.get('id')!=reference.get('id') or tag.get('slot')!=key:raise ValueError(message)
        if len(record['z'])!=reference.get('matched_count') or not np.array_equal(tag['stack_indices'],reference['stack_indices']):raise ValueError(message)
        if _paired_signature(record,tag,check_cancel)!=tag.get('signature'):raise ValueError(message)
        maps[key]=np.arange(len(record['z']),dtype=int)
    return maps


def _record_name(record, fallback):
    return str(record.get('name') or fallback)


def _record_source(record):
    info = record.get('import_info') or {}
    return str(record.get('source') or record.get('source_path')
               or info.get('source_path') or '')


def _match_report(label, ref_xy, other_xy, ref_idx, other_idx):
    matched_ref = np.zeros(len(ref_xy), dtype=bool)
    matched_ref[ref_idx] = True
    unmatched = ref_xy[~matched_ref][:10]
    return {
        'label': label,
        'matched': int(len(ref_idx)),
        'total_ref': int(len(ref_xy)),
        'total_other': int(len(other_xy)),
        'unmatched_ref_xy': [[float(x), float(y)] for x, y in unmatched],
        'unmatched_other': int(len(other_xy) - len(other_idx)),
    }


def _fmt_seconds(seconds):
    seconds = int(round(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f'{hours}:{minutes:02d}:{seconds:02d}' if hours else f'{minutes:02d}:{seconds:02d}'


def compute_vig_image(
        two_layer, three_layer, thickness, tolerance_mm=0.01,
        progress=None, check_cancel=None, diagnostic_callback=None, z_low=None) -> dict:
    """Match layer points and calculate the VIG image plane.

    Slot records use X/Y in mm and total thickness Z in mm. Constant electrode
    thickness values are expressed in µm. When ``z_low`` is omitted, any
    ``z_down`` column attached to ``three_layer`` is used after 1st-order plane
    removal; otherwise ``z_low`` defaults to 0 µm.
    """
    tolerance_mm = float(tolerance_mm)
    if not np.isfinite(tolerance_mm) or tolerance_mm <= 0:
        raise ValueError('XY 匹配容差必须大于 0')

    def cancel_check():
        if check_cancel is not None:
            check_cancel()

    def report(value, text):
        if progress is not None:
            progress(max(0, min(100, int(value))), str(text))

    cancel_check()
    report(0, '正在预热 VIG 光线追踪内核…')
    warm_up_kernel()
    cancel_check()

    ref_x, ref_y, ref_z = _record_arrays(two_layer, '两层总厚')
    three_x, three_y, three_z = _record_arrays(three_layer, '三层总厚')
    ref_xy = np.column_stack((ref_x, ref_y))
    three_xy = np.column_stack((three_x, three_y))
    n_ref = len(ref_xy)
    ref_indices = np.arange(n_ref, dtype=int)
    maps = {}
    reports = []
    matching_diagnostic=dict(schema_version=1,tolerance_mm=tolerance_mm,coordinate_unit='mm',
        reference='two',matching_mode='validating',inputs={},steps=[])
    diag_records = [('two',two_layer),('three',three_layer),*[(k,thickness.get(k)) for k in ('up','mid','low')]]
    if isinstance(z_low, dict):
        diag_records.append(('z_low', z_low))
    for key,record in diag_records:
        if isinstance(record,dict):_record_arrays(record,key)
        matching_diagnostic['inputs'][key]=(input_summary(record,cancel_check) if isinstance(record,dict)
            else fixed_summary(record))
    def publish_diagnostic():
        if diagnostic_callback is not None:diagnostic_callback(deepcopy(matching_diagnostic))
    publish_diagnostic()

    def add_layer_match(key, label, record):
        nonlocal ref_indices
        layer_x, layer_y, _ = _record_arrays(record, label)
        layer_xy = np.column_stack((layer_x, layer_y))
        report(0,"匹配诊断："+label)
        matched_ref, matched_other,step = _match_by_xy_details(ref_xy, layer_xy, tolerance_mm,cancel_check)
        step.update(role=key,label=label,common_before=len(ref_indices))
        row_map = np.full(n_ref, -1, dtype=int)
        row_map[matched_ref] = matched_other
        maps[key] = row_map
        reports.append(_match_report(label, ref_xy, layer_xy, matched_ref, matched_other))
        ref_indices = ref_indices[row_map[ref_indices] >= 0]
        step["common_after"]=len(ref_indices)
        matching_diagnostic["steps"].append(step)
        publish_diagnostic()

    saved_maps = _saved_pair_maps(two_layer,three_layer,thickness,cancel_check)
    matching_diagnostic['matching_mode']='thickness_correspondence' if saved_maps is not None else 'mutual_nearest'
    matching_diagnostic['reference']='膜厚总成点组' if saved_maps is not None else 'two'
    def add_input_match(key,label,record):
        if saved_maps is not None and key in saved_maps:
            maps[key]=saved_maps[key]
            matching_diagnostic['steps'].append(dict(role=key,label=label,mode='saved_correspondence',
                accepted_points=n_ref,common_before=len(ref_indices),common_after=len(ref_indices)))
            publish_diagnostic()
            xy=np.column_stack(_record_arrays(record,label)[:2])
            reports.append(_match_report(label+'（复用膜厚点组）',ref_xy,xy,np.arange(n_ref),np.arange(n_ref)))
        else:
            add_layer_match(key,label,record)
    add_input_match('three', '三层总厚', three_layer)
    thickness_records = {}
    for key, label in (('up', '电极厚度 up'), ('mid', '电极厚度 mid'),
                       ('low', '电极厚度 low')):
        value = thickness.get(key)
        if isinstance(value, dict):
            thickness_records[key] = value
            add_input_match(key, label, value)
    def add_z_low_match(record):
        nonlocal ref_indices
        layer_x, layer_y, _ = _record_arrays(record, 'low 表面 z_low')
        layer_xy = np.column_stack((layer_x, layer_y))
        if len(layer_xy) > max(2 * len(ref_xy), 5000):
            # Dense WLI / Fizeau cloud covering a larger area: bbox pre-crop + fast nearest lookup
            report(0, '匹配诊断：low 表面 z_low（大点云包络盒预裁剪）')
            margin = max(tolerance_mm * 2.0, 0.05)
            finite_ref = np.isfinite(ref_xy).all(axis=1)
            ri = np.flatnonzero(finite_ref)
            if not len(ri):
                matched_ref = np.array([], dtype=int)
                matched_other = np.array([], dtype=int)
                cropped_count = 0
                nearest_dist = None
            else:
                rx_min, rx_max = float(ref_xy[ri, 0].min()) - margin, float(ref_xy[ri, 0].max()) + margin
                ry_min, ry_max = float(ref_xy[ri, 1].min()) - margin, float(ref_xy[ri, 1].max()) + margin
                in_box = (
                    np.isfinite(layer_xy).all(axis=1)
                    & (layer_xy[:, 0] >= rx_min) & (layer_xy[:, 0] <= rx_max)
                    & (layer_xy[:, 1] >= ry_min) & (layer_xy[:, 1] <= ry_max)
                )
                oi = np.flatnonzero(in_box)
                cropped_count = int(len(oi))
                if not cropped_count:
                    matched_ref = np.array([], dtype=int)
                    matched_other = np.array([], dtype=int)
                    nearest_dist = None
                else:
                    cancel_check()
                    tree = cKDTree(layer_xy[oi])
                    dist, idx_local = tree.query(ref_xy[ri], k=1)
                    within = dist <= tolerance_mm
                    matched_ref = ri[within].astype(int)
                    matched_other = oi[idx_local[within]].astype(int)
                    fin_d = dist[np.isfinite(dist)]
                    nearest_dist = (
                        dict(min=float(fin_d.min()), median=float(np.median(fin_d)), max=float(fin_d.max()))
                        if len(fin_d) else None
                    )
            step = dict(
                role='z_low', label='low 表面 z_low', mode='dense_bbox_nearest',
                reference_finite_points=int(len(ri)), other_finite_points=int(len(layer_xy)),
                cropped_points=cropped_count, within_tolerance_points=int(len(matched_ref)),
                accepted_points=int(len(matched_ref)), removed_by_mutual=0,
                nearest_distance_mm=nearest_dist, common_before=len(ref_indices),
            )
            row_map = np.full(n_ref, -1, dtype=int)
            row_map[matched_ref] = matched_other
            maps['z_low'] = row_map
            reports.append(_match_report('low 表面 z_low（大点云预裁剪）', ref_xy, layer_xy, matched_ref, matched_other))
            ref_indices = ref_indices[row_map[ref_indices] >= 0]
            step['common_after'] = len(ref_indices)
            matching_diagnostic['steps'].append(step)
            publish_diagnostic()
        else:
            add_input_match('z_low', 'low 表面 z_low', record)

    if isinstance(z_low, dict):
        add_z_low_match(z_low)

    matching_diagnostic['common_points']=len(ref_indices)
    if not len(ref_indices):
        empty=[step for step in matching_diagnostic['steps'] if not step['accepted_points']]
        if empty:
            matching_diagnostic['conclusion']='单层匹配为零：'+ '、'.join(step['label'] for step in empty)
        else:
            matching_diagnostic['conclusion']='各层单独有匹配，但共同交集为零；并非 UP 单独没有匹配点。'
        publish_diagnostic()
        raise VigMatchingError('各图层 XY 坐标没有可配对的点，请检查容差和坐标原点',matching_diagnostic)
    matching_diagnostic['conclusion']='匹配阶段已完成；后续无效厚度或光线失败不属于 XY 无匹配。'
    publish_diagnostic()

    cancel_check()
    three_values = three_z[maps['three'][ref_indices]] * 1000.0
    two_values = ref_z[ref_indices] * 1000.0
    thickness_values = {}
    thickness_descriptions = {}
    quality_sources = [('two_layer', two_layer), ('three_layer', three_layer)]
    inputs = {
        'two_layer': {
            'name': _record_name(two_layer, '两层总厚'),
            'n': int(len(ref_z)),
            'source': _record_source(two_layer),
            'metric_quality': dict(two_layer.get('metric_quality') or {}),
            'sampled': bool(two_layer.get('sampled', False)),
        },
        'three_layer': {
            'name': _record_name(three_layer, '三层总厚'),
            'n': int(len(three_z)),
            'source': _record_source(three_layer),
            'metric_quality': dict(three_layer.get('metric_quality') or {}),
            'sampled': bool(three_layer.get('sampled', False)),
        },
    }
    for key in ('up', 'mid', 'low'):
        value = thickness.get(key)
        if isinstance(value, dict):
            _, _, layer_z = _record_arrays(value, f'电极厚度 {key}')
            thickness_values[key] = layer_z[maps[key][ref_indices]] * 1000.0
            name = _record_name(value, f'电极厚度 {key}')
            thickness_descriptions[key] = f'逐点：{name} ({len(layer_z):,} 点)'
            quality_sources.append((f'thickness_{key}', value))
            inputs[f'thickness_{key}'] = {
                'name': name,
                'n': int(len(layer_z)),
                'source': _record_source(value),
                'mode': 'per_point',
                'metric_quality': dict(value.get('metric_quality') or {}),
                'sampled': bool(value.get('sampled', False)),
            }
        else:
            constant = float(value)
            thickness_values[key] = np.full(len(ref_indices), constant, dtype=float)
            thickness_descriptions[key] = f'固定值：{constant:g} µm'
            inputs[f'thickness_{key}'] = {
                'name': thickness_descriptions[key],
                'n': int(len(ref_indices)),
                'source': '',
                'mode': 'constant',
                'value_um': constant,
                'metric_quality': {},
                'sampled': False,
            }

    three_z_down = three_layer.get('z_down')
    if isinstance(z_low, dict):
        _, _, z_low_layer_z = _record_arrays(z_low, 'low 表面 z_low')
        z_low_raw_um = z_low_layer_z[maps['z_low'][ref_indices]] * 1000.0
        z_low_source = 'slot'
        z_low_name = _record_name(z_low, 'low 表面 z_low')
        z_low_description = f'逐点：{z_low_name} ({len(z_low_layer_z):,} 点，去一阶平面)'
        quality_sources.append(('z_low', z_low))
        inputs['z_low'] = {
            'name': z_low_name,
            'n': int(len(z_low_layer_z)),
            'source': _record_source(z_low),
            'mode': 'slot',
            'metric_quality': dict(z_low.get('metric_quality') or {}),
            'sampled': bool(z_low.get('sampled', False)),
        }
    elif three_z_down is not None and len(three_z_down) == len(three_z) and np.isfinite(three_z_down).any():
        z_down_arr = np.asarray(three_z_down, dtype=float).reshape(-1)
        z_low_raw_um = z_down_arr[maps['three'][ref_indices]] * 1000.0
        z_low_source = 'three_z_down'
        z_down_field = (three_layer.get('import_info') or {}).get('z_down_source_field') or 'Z-Down'
        z_low_description = f'三层文件 {z_down_field} 列（去一阶平面）'
        inputs['z_low'] = {
            'name': z_low_description,
            'n': int(len(ref_indices)),
            'source': _record_source(three_layer),
            'mode': 'three_z_down',
            'field': str(z_down_field),
            'metric_quality': dict(three_layer.get('metric_quality') or {}),
            'sampled': bool(three_layer.get('sampled', False)),
        }
    else:
        z_low_raw_um = np.zeros(len(ref_indices), dtype=float)
        z_low_source = 'zero'
        z_low_description = '未提供（按 0 计算）'
        inputs['z_low'] = {
            'name': z_low_description,
            'n': int(len(ref_indices)),
            'source': '',
            'mode': 'zero',
            'metric_quality': {},
            'sampled': False,
        }

    quality_details = [
        {
            'input': key,
            'name': _record_name(record, key),
            'metric_quality': dict(record.get('metric_quality') or {}),
            'sampled': bool(record.get('sampled', False)),
        }
        for key, record in quality_sources
    ]
    sampled = any(item['sampled'] for item in quality_details)
    estimated = sampled or any(
        item['metric_quality'].get('estimated', False) for item in quality_details)
    metric_quality = {
        'estimated': bool(estimated),
        'sampled': bool(sampled),
        'sources': quality_details,
        'label': '抽样估计' if estimated else '全量计算',
        'warning': (
            '输入包含抽样或估计数据；VIG 结果为估计，不可直接用于产线放行。'
            if estimated else ''),
    }

    x = ref_x[ref_indices]
    y = ref_y[ref_indices]
    vig_up = three_values - two_values - thickness_values['up']
    vig_low = two_values - thickness_values['mid'] - thickness_values['low']
    df_data = pd.DataFrame({
        'X': x,
        'Y': y,
        'thickness_up': thickness_values['up'],
        'thickness_mid': thickness_values['mid'],
        'thickness_low': thickness_values['low'],
        'VIG_low': vig_low,
        'VIG_up': vig_up,
    })
    numeric = df_data.to_numpy(dtype=float)
    thickness_finite = np.isfinite(numeric).all(axis=1)
    z_low_finite = np.isfinite(z_low_raw_um)
    finite_input = thickness_finite & z_low_finite
    positive = (df_data[['thickness_up','thickness_mid','thickness_low','VIG_low','VIG_up']].to_numpy() > 0).all(axis=1)
    valid_input = finite_input & positive
    z_low_nan_dropped = int((thickness_finite & positive & ~z_low_finite).sum())
    errors = []
    diagnostics = [{'reference_index': int(i), 'x': float(ref_x[i]), 'y': float(ref_y[i]),
                    'status': 'unmatched',
                    'missing_roles': [key for key, mapping in maps.items() if mapping[i] < 0]}
                   for i in range(n_ref)]
    if saved_maps is not None:
        for i,item in enumerate(diagnostics):
            item['original_stack_index']=int(two_layer['_thickness_correspondence']['stack_indices'][i])
            item['original_two_index']=int(two_layer['_thickness_correspondence']['source_indices'][i])
            if isinstance(thickness.get('up'),dict):
                item['original_up_index']=int(thickness['up']['_thickness_correspondence']['source_indices'][i])
    for j, ref in enumerate(ref_indices):
        diagnostics[int(ref)]['status'] = 'pending' if valid_input[j] else 'invalid_input'
        if not valid_input[j]:
            if thickness_finite[j] and positive[j] and not z_low_finite[j]:
                reason = 'z_low 输入包含非有限值 (NaN)'
            elif not finite_input[j]:
                reason = '输入包含非有限值'
            else:
                reason = '电极厚度及 VIG_up / VIG_low 间距必须大于 0'
            diagnostics[int(ref)]['reason'] = reason
            errors.append({'index': int(ref), 'x': float(ref_x[ref]), 'y': float(ref_y[ref]), 'stage':'input', 'message':reason})
    if z_low_nan_dropped > 0:
        z_low_warn = f'有 {z_low_nan_dropped} 个有效厚度点因 z_low 为 NaN 被剔除。'
        matching_diagnostic['z_low_nan_dropped'] = z_low_nan_dropped
        matching_diagnostic['z_low_warning'] = z_low_warn
        metric_quality['warning'] = (metric_quality['warning'] + ' ' + z_low_warn).strip()
    df_data = df_data.loc[valid_input].reset_index(drop=True)
    if df_data.empty:
        raise ValueError(f'共同匹配 {len(ref_indices)} 点，但无物理有效输入：厚度和间距必须为正有限值')

    if z_low_source in ('slot', 'three_z_down'):
        z_low_resid_um = _detrend_z_low_um(
            df_data['X'].to_numpy(dtype=float),
            df_data['Y'].to_numpy(dtype=float),
            z_low_raw_um[valid_input],
        )
    else:
        z_low_resid_um = np.zeros(len(df_data), dtype=float)

    started = time.perf_counter()
    last_update = [0.0]

    def on_progress(done, total):
        cancel_check()
        now = time.perf_counter()
        if done < total and now - last_update[0] < 0.2:
            return
        last_update[0] = now
        elapsed = now - started
        remaining = elapsed / done * (total - done) if done else 0
        text = (f'已算 {done:,} / {total:,} 点 · 已用 {_fmt_seconds(elapsed)}'
                f' · 预计剩余 {_fmt_seconds(remaining)}')
        if done == total:
            text = f'完成：{total:,} 点 · 用时 {_fmt_seconds(elapsed)}'
        if errors:
            text += f' · 出错 {len(errors)} 点'
        report(int(done * 100 / max(total, 1)), text)

    def on_error(index, message):
        ref = int(ref_indices[valid_input][index])
        errors.append({'index': ref, 'x':float(ref_x[ref]), 'y':float(ref_y[ref]), 'stage':'ray', 'message': str(message)})
        diagnostics[ref].update(status='ray_failure', reason=str(message))

    results = calculate_zimg2low_from_df(
        df_data, check_cancel=cancel_check, progress=on_progress, on_error=on_error,
        z_low_values=z_low_resid_um)
    result_valid = (
        pd.to_numeric(results['X'], errors='coerce').notna()
        & pd.to_numeric(results['Y'], errors='coerce').notna()
        & pd.to_numeric(results['image'], errors='coerce').notna()
    )
    if not result_valid.any():
        raise ValueError('没有可用于 VIG 像面拟合的有效结果')
    output_finite = np.isfinite(results[['X','Y','image']].to_numpy(dtype=float)).all(axis=1)
    for j, ref in enumerate(ref_indices[valid_input]):
        item = diagnostics[int(ref)]
        if output_finite[j]:
            item['status'] = 'success'
        elif item['status'] != 'ray_failure':
            on_error(j, '光线输出包含非有限值')
    results.loc[~output_finite, ['z_img', 'z_img2low', 'image']] = np.nan
    plane_info = process_plane_from_df(results)
    valid = plane_info['valid_mask']

    partial = int(valid.sum()) < n_ref
    metric_quality['partial'] = partial
    if partial:
        metric_quality['warning'] += f' 仅部分结果：参考 {n_ref} 点，共同匹配 {len(ref_indices)} 点，成功 {int(valid.sum())} 点；请核对缺失区域。'

    plane_payload = {
        'rx': float(plane_info['Rx']),
        'ry': float(plane_info['Ry']),
        'z': float(plane_info['Z']),
        'rms': float(plane_info['rms']),
        'std3': float(plane_info['std3']),
        'p97_half': float(plane_info['p97_half']),
    }
    matching_diagnostic['result_counts']=dict(physically_valid=int(valid_input.sum()),successful=int(valid.sum()))
    return {
        'x': np.asarray(x[valid_input][valid], dtype=float),
        'y': np.asarray(y[valid_input][valid], dtype=float),
        'vig_up': np.asarray(vig_up[valid_input][valid], dtype=float),
        'vig_low': np.asarray(vig_low[valid_input][valid], dtype=float),
        't_up': np.asarray(thickness_values['up'][valid_input][valid], dtype=float),
        't_mid': np.asarray(thickness_values['mid'][valid_input][valid], dtype=float),
        't_low': np.asarray(thickness_values['low'][valid_input][valid], dtype=float),
        'z_low': results['z_low'].to_numpy(dtype=float)[valid],
        'f_img': results['f_img'].to_numpy(dtype=float)[valid],
        'img_principle_z': results['img_principle_z'].to_numpy(dtype=float)[valid],
        'z_img': results['z_img'].to_numpy(dtype=float)[valid],
        'z_img2low': results['z_img2low'].to_numpy(dtype=float)[valid],
        'image': results['image'].to_numpy(dtype=float)[valid],
        'resid_um': plane_info['residuals_m'] * 1e6,
        'z_low_source': z_low_source,
        'z_low_description': z_low_description,
        'matching_diagnostic':matching_diagnostic,
        'matching_mode': 'thickness_correspondence' if saved_maps is not None else 'mutual_nearest',
        'thickness_reuse': None if saved_maps is None else {key:value for key,value in two_layer['_thickness_correspondence'].items() if key not in ('stack_indices','source_indices','signature')},
        'plane': plane_payload,
        'n_points': int(valid.sum()),
        'n_errors': int(len(errors)),
        'diagnostics': diagnostics,
        'stage_counts': {'reference': n_ref, 'common_match': len(ref_indices),
            'valid_input': int(valid_input.sum()), 'success': int(valid.sum()),
            'unmatched': n_ref-len(ref_indices), 'invalid_input': int((~valid_input).sum()),
            'ray_failure': int(valid_input.sum()-valid.sum())},
        'errors': errors,
        'tolerance': tolerance_mm,
        'match_reports': reports,
        'inputs': inputs,
        'metric_quality': metric_quality,
        'estimated': bool(estimated),
        'sampled': bool(sampled),
        'thickness_description': thickness_descriptions,
        'plane_info': plane_info,
        'matched_reference_indices': ref_indices[valid_input][valid],
        'valid_result_indices': np.flatnonzero(valid),
    }


DEFAULT_OPTICS = dict(D1=100., D2=100., D3=100., Ek=5000., V1=0., V2=-3685., V3=0.,
                      radii_um=[0.,2.,5.,10.,15.,20.,25.])
_compute_default = compute_vig_image

def validate_optics(values=None):
    result = deepcopy(DEFAULT_OPTICS)
    if values:
        if set(values)-set(result):
            raise ValueError('未知电子光学参数')
        result.update(deepcopy(values))
    for key in ('D1','D2','D3','Ek','V1','V2','V3'):
        result[key] = float(result[key])
        if not np.isfinite(result[key]):
            raise ValueError('参数必须为有限数值')
    if min(result[k] for k in ('D1','D2','D3','Ek')) <= 0 or result['Ek']+result['V1']<=0:
        raise ValueError('孔径和入射动能必须为正，Ek+V1 必须大于零')
    r = np.asarray(result['radii_um'],dtype=float)
    if r.ndim!=1 or not 3<=len(r)<=64 or not np.isfinite(r).all() or r[0]!=0 or np.any(np.diff(r)<=0):
        raise ValueError('追迹半径需要 3～64 个递增数值，首项为 0')
    if r[-1]>=min(result[k] for k in ('D1','D2','D3'))/2:
        raise ValueError('追迹半径必须小于最小孔径的一半')
    result['radii_um']=r.tolist()
    return result

def compute_vig_image(*args, optical_parameters=None, **kwargs):
    """Bind a complete private engine namespace for each calculation."""
    import types
    config=validate_optics(optical_parameters)
    env=globals().copy()
    for key in ('D1','D2','D3'):
        env[key]=globals()[key] if config[key]==DEFAULT_OPTICS[key] else config[key]*1e-6
    for key in ('Ek','V1','V2','V3'):
        env[key]=config[key]
    env['R0_RANGE']=R0_RANGE.copy() if config['radii_um']==DEFAULT_OPTICS['radii_um'] else np.array(config['radii_um'])*1e-6
    env['_CS_DESIGN']=np.column_stack((env['R0_RANGE'],env['R0_RANGE']**3))
    env['_CS_PINV_T']=np.linalg.pinv(env['_CS_DESIGN']).T
    for name, value in list(env.items()):
        if isinstance(value, types.FunctionType) and value.__globals__ is globals():
            clone=types.FunctionType(value.__code__,env,value.__name__,value.__defaults__,value.__closure__)
            clone.__kwdefaults__=value.__kwdefaults__
            env[name]=clone
    env['_trace_rays_batch'].__defaults__=(None,config['Ek'],False)
    env['_image_traces_batch'].__defaults__=(None,config['Ek']+config['V1'])
    result=env['_compute_default'](*args,**kwargs)
    result['optical_parameters']=config
    return result
