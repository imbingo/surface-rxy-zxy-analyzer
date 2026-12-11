"""Validated, hashable pose operations shared by UI, Recipe and workers."""
import math
import re
LEGACY_ACTIONS = frozenset(('CW90','CCW90','ROT180','SWAP','FLIPX','FLIPY','ORIGIN(0,0)'))
HEIGHT_FLIPS = frozenset(('FLIPZ', 'TURNOVER_X', 'TURNOVER_Y'))
_RZ = re.compile(r'^RZ\(([^,]+),([^,]+),([^,\)]+)(?:,FOLLOW)?\)$')

def parse_rz(action):
    if not isinstance(action, str):
        raise ValueError('姿态变换必须为字符串')
    match = _RZ.fullmatch(action)
    if not match:
        raise ValueError('无效的Rz变换')
    values = tuple(float(v) for v in match.groups()[:3])
    if not all(math.isfinite(v) for v in values) or abs(values[0]) > 360:
        raise ValueError('Rz角度必须在±360°内，中心必须为有限坐标')
    return values

def valid_action(action):
    if isinstance(action,str) and action in LEGACY_ACTIONS | HEIGHT_FLIPS:
        return True
    try:
        parse_rz(action)
        return True
    except (ValueError,TypeError,OverflowError):
        return False

def rz_action(degrees, cx, cy, *, follow=False):
    action = f'RZ({float(degrees):.15g},{float(cx):.15g},{float(cy):.15g}{",FOLLOW" if follow else ""})'
    parse_rz(action)
    return action

def rotate_xy(x,y,degrees,cx,cy):
    angle = math.radians(degrees)
    c,s = math.cos(angle),math.sin(angle)
    return cx+c*(x-cx)-s*(y-cy), cy+s*(x-cx)+c*(y-cy)
