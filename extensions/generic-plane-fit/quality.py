"""Geometric residuals and full-input fitting quality in millimetres."""
import numpy as np

DEFINITIONS = {
    '平面': '到拟合平面的有符号法向距离',
    '直线': '到拟合直线的非负三维正交距离',
    '圆': '截面内到拟合圆的有符号径向偏差',
    '球': '到拟合球面的有符号径向偏差',
}


def residuals(kind, points, center, direction=None, radius_mm=None):
    delta = np.asarray(points, dtype=float) - center
    if kind == '平面':
        return delta @ direction
    if kind == '直线':
        return np.linalg.norm(delta - np.outer(delta @ direction, direction), axis=1)
    if kind == '圆':
        delta = delta - np.outer(delta @ direction, direction)
    if kind in ('圆', '球') and radius_mm is not None:
        return np.linalg.norm(delta, axis=1) - radius_mm
    return None


def evaluate(feature, points, input_count, warnings=(), radius_mm=None, check_cancel=lambda: None):
    if feature.kind not in DEFINITIONS:
        return None
    count = len(points)
    if count == 0:
        raise ValueError('残差统计需要有效测点。')
    minimum, maximum, squares, axial_squares = np.inf, -np.inf, 0., 0.
    scatter = np.zeros((3, 3))
    for start in range(0, count, 32768):
        check_cancel()
        block = points[start:start+32768]
        values = residuals(feature.kind, block, feature.point, feature.direction, radius_mm)
        if values is None or not np.isfinite(values).all():
            raise ValueError('拟合残差无效，请检查几何参数和测点。')
        minimum, maximum = min(minimum, float(values.min())), max(maximum, float(values.max()))
        squares += float(values @ values)
        delta = block-feature.point
        if feature.kind == '直线':
            scatter += delta.T @ delta
        if feature.kind == '圆':
            axial = delta @ feature.direction
            axial_squares += float(axial @ axial)
    notes = list(warnings)
    if feature.kind == '直线':
        eigenvalues = np.linalg.eigvalsh(scatter)
        if eigenvalues[-2] > .04 * eigenvalues[-1]:
            notes.append('横向散布较大，请检查选区是否具有清晰的直线方向。')
        if count < 6:
            notes.append('直线测点较少，拟合稳定性评估有限。')
    if feature.kind == '平面' and count == 3:
        notes.append('恰好三个点确定平面，残差不足以评估重复性。')
    rms = float(np.sqrt(squares/count))
    axial_rms = float(np.sqrt(axial_squares/count))
    if feature.kind == '圆' and axial_rms > max(rms, 1e-8):
        notes.append(f'截面法向 RMS {axial_rms*1000:.6g} µm，径向残差不包含该偏差。')
    if input_count > count and (input_count-count)/input_count >= .2:
        notes.append('拟合剔除比例达到 20%，请核查选区。')
    return dict(rms_mm=rms, pv_mm=maximum-minimum, minimum_mm=minimum, maximum_mm=maximum,
                input_count=int(input_count), retained_count=count, rejected_count=int(input_count-count),
                definition=DEFINITIONS[feature.kind], warnings=list(dict.fromkeys(notes)),
                axial_rms_mm=axial_rms if feature.kind == '圆' else None)
