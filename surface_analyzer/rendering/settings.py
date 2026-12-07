"""Backward compatible, display-only Recipe options; no cache is serialized."""
import math

COLORMAP_OPTIONS = (
    ('turbo', 'Turbo 彩虹'),
    ('viridis', 'Viridis 匀亮'),
    ('coolwarm', 'Coolwarm 冷暖'),
    ('bwr', 'BWR 蓝白红'),
    ('gray', 'Gray 灰度'),
)
VALID_COLORMAPS = tuple(key for key, _ in COLORMAP_OPTIONS)
COLOR_SCALE_MODES = ('auto', 'global', 'sigma3', 'symmetric', 'custom')


def _optional_finite(value):
    if value is None or value == '':
        return None
    if isinstance(value, bool):
        raise ValueError('色标范围数值必须为有限实数')
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError('色标范围数值必须为有限实数') from exc
    if not math.isfinite(number):
        raise ValueError('色标范围数值必须为有限实数')
    return number


def normalize_color_scale(data=None, *, default_cmap='turbo'):
    """Normalize a color scale configuration dict or legacy mode string."""
    fallback_cmap = default_cmap if default_cmap in VALID_COLORMAPS else 'turbo'
    if data is None:
        return {'mode': 'auto', 'min': None, 'max': None, 'half_span': None, 'cmap': fallback_cmap}
    if isinstance(data, str):
        mode = data
        raw = {}
    elif isinstance(data, dict):
        raw = data
        mode = raw.get('mode', 'auto')
    else:
        raise ValueError('色标配置必须为对象')
    if mode not in COLOR_SCALE_MODES:
        raise ValueError('未知色标范围模式')
    vmin = _optional_finite(raw.get('min'))
    vmax = _optional_finite(raw.get('max'))
    half_span = _optional_finite(raw.get('half_span'))
    if half_span is not None and half_span <= 0:
        raise ValueError('对称色标半宽必须大于 0')
    if mode == 'custom' and vmin is not None and vmax is not None and vmin >= vmax:
        raise ValueError('自定义色标下限必须小于上限')
    cmap = str(raw.get('cmap') or fallback_cmap)
    if cmap not in VALID_COLORMAPS:
        raise ValueError('未知色带类型')
    return {'mode': mode, 'min': vmin, 'max': vmax, 'half_span': half_span, 'cmap': cmap}


def validate_display(data):
    if not isinstance(data, dict):
        raise ValueError('显示配置必须为对象')
    mode = data.get('xy_mode', 'height')
    if mode in ('density', 'missing'):
        mode = 'height'  # Retired schema-8 options migrate to surface view.
    if mode not in ('height', 'points'):
        raise ValueError('未知XY显示模式')
    side = int(data.get('xy_raster_max_side', 1200))
    if side not in (600, 800, 1200):
        raise ValueError('XY最大分辨率须为600、800或1200')
    raw_scale = data.get('color_scale')
    if raw_scale is not None:
        color_scale = normalize_color_scale(raw_scale)
        color_mode = data.get('color_scale_mode', color_scale['mode'])
        if color_mode not in COLOR_SCALE_MODES:
            raise ValueError('未知色标范围模式')
        color_scale['mode'] = color_mode
    else:
        color_mode = data.get('color_scale_mode', 'auto')
        if color_mode not in COLOR_SCALE_MODES:
            raise ValueError('色标范围必须为自动、全局统一、±3σ、零对称或自定义')
        color_scale = normalize_color_scale({'mode': color_mode})
    return {
        'xy_mode': mode,
        'xy_raster_max_side': side,
        'color_scale_mode': color_scale['mode'],
        'color_scale': color_scale,
    }
