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

def parse_shift(action):
    match = re.fullmatch(r'SHIFT\(([^,]+),([^,]+)\)', action)
    if not match:
        raise ValueError('无效平移')
    pair = tuple(map(float, match.groups()))
    if not all(map(math.isfinite, pair)):
        raise ValueError('平移量必须为有限值')
    return pair


def shift_action(dx, dy):
    action = f'SHIFT({float(dx):.17g},{float(dy):.17g})'
    parse_shift(action)
    return action


def valid_action(action):
    if isinstance(action,str) and action.startswith('MARK2D('):
        try:
            from .image_recognition import decode_mark
            decode_mark(action);return True
        except (ValueError,KeyError,TypeError,OverflowError):return False
    if isinstance(action,str) and action in LEGACY_ACTIONS | HEIGHT_FLIPS:
        return True
    try:
        parse_shift(action) if isinstance(action,str) and action.startswith("SHIFT(") else parse_rz(action)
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


def evaluate_pose(x, y, z, pipeline, *, return_affine=False):
    """Evaluate points and the exact XY affine using their real per-stage bounds.

    Bounds are evaluated on the same full input as analysis, never on three
    synthetic corners or on a filtered/ROI subset.
    """
    import numpy as np
    x, y, z = (np.asarray(a, dtype=float) for a in (x, y, z))
    matrix = np.eye(3)
    for action in pipeline:
        if not valid_action(action):
            raise ValueError(f'未知姿态变换: {action}')
        step = np.eye(3)
        if action.startswith('MARK2D('):
            from .image_recognition import decode_mark,mark_matrix
            step=mark_matrix(decode_mark(action)['solution'])
        elif action.startswith('SHIFT('):
            step[:2,2] = parse_shift(action)
        elif action.startswith('RZ('):
            degrees, cx, cy = parse_rz(action)
            angle = math.radians(degrees)
            c, s = math.cos(angle), math.sin(angle)
            step[:2] = [[c, -s, cx-c*cx+s*cy], [s, c, cy-s*cx-c*cy]]
        elif action not in ('FLIPZ', 'SWAP') and len(x):
            xmin, xmax, ymin, ymax = np.min(x), np.max(x), np.min(y), np.max(y)
            if action in ('FLIPX', 'TURNOVER_X'):
                step[:2] = [[1, 0, 0], [0, -1, ymin+ymax]]
            elif action in ('FLIPY', 'TURNOVER_Y'):
                step[:2] = [[-1, 0, xmin+xmax], [0, 1, 0]]
            elif action == 'ROT180':
                step[:2] = [[-1, 0, xmin+xmax], [0, -1, ymin+ymax]]
            elif action == 'CW90':
                step[:2] = [[0, 1, xmin-ymin], [-1, 0, ymin+xmax]]
            elif action == 'CCW90':
                step[:2] = [[0, -1, xmin+ymax], [1, 0, ymin-xmin]]
            elif action == 'ORIGIN(0,0)':
                step[:2, 2] = [-(xmin/2+xmax/2), -(ymin/2+ymax/2)]
        if action == 'SWAP':
            step[:2] = [[0, 1, 0], [1, 0, 0]]
        # Identity terms are skipped to preserve zero-copy paths and avoid 0*NaN.
        if not np.array_equal(step, np.eye(3)):
            x, y = (step[0,0]*x+step[0,1]*y+step[0,2],
                    step[1,0]*x+step[1,1]*y+step[1,2])
        if action in HEIGHT_FLIPS:
            z = -z
        matrix = step @ matrix
    return (x, y, z, matrix) if return_affine else (x, y, z)


def pipeline_text(pipeline):
    def label(action):
        if action.startswith('SHIFT('):
            dx,dy = parse_shift(action)
            return f'平移归零({dx:+.8g},{dy:+.8g}) mm'
        if not str(action).startswith('MARK2D('):return str(action)
        from .image_recognition import decode_mark
        d=decode_mark(action);s=d['solution']
        return f"双Mark建系(Rz={s['angle']:+.6f}°, 原点=({s['cx']:.5f},{s['cy']:.5f})mm, {'XY置零' if s['zero'] else '保留当前原点'})"
    return ' -> '.join(label(a) for a in pipeline) if pipeline else '原始状态'
