"""Display-only optical data and pixel-to-raw-coordinate geometry (no Qt)."""
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
from .workers import check_task_control

TEXTURE_SIDE = 2048
MAX_IMAGE_PIXELS = 64_000_000


def display_uint8(array):
    a = np.asarray(array)
    if a.dtype == np.uint8:
        return a
    valid = a[np.isfinite(a)]
    if not valid.size:
        return np.zeros(a.shape, dtype=np.uint8)
    low, high = np.percentile(valid, [1, 99])
    if high <= low:
        return np.full(a.shape, np.clip(low, 0, 255), dtype=np.uint8)
    return np.nan_to_num(np.clip((a.astype(np.float32)-low)*(255/(high-low)), 0, 255)).astype(np.uint8)


def texture_image(array):
    a = display_uint8(array)
    image = Image.fromarray(a)
    image.thumbnail((TEXTURE_SIDE, TEXTURE_SIDE), Image.Resampling.LANCZOS)
    result = np.asarray(image).copy()
    result.flags.writeable = False
    return result


@dataclass(frozen=True)
class OpticalOverlay:
    image: np.ndarray
    base_extent: tuple
    source_paths: tuple = ()
    source_kind: str = 'external_single'
    mapping_status: str = '待确认'
    notes: str = ''

    def __post_init__(self):
        e = np.asarray(self.base_extent, dtype=float)
        if e.shape != (4,) or not np.isfinite(e).all() or e[1] <= e[0] or e[3] <= e[2]:
            raise ValueError('光学图物理范围必须有限且宽高为正')
        if self.image.ndim not in (2, 3):
            raise ValueError('光学图必须是灰度或彩色图像')


def grid_extent(shape, pitch, origin=(0., 0.)):
    h, w = shape; dx, dy = pitch; x, y = origin
    return (x-dx/2, x+(w-.5)*dx, y-dy/2, y+(h-.5)*dy)


def load_external_image(path, *, cancel_event=None, progress=None):
    check_task_control(cancel_event, stage='读取光学图')
    if progress: progress(10, '正在读取光学图片（仅用于定位）')
    with Image.open(path) as original:
        if original.width*original.height > MAX_IMAGE_PIXELS:
            raise ValueError('光学图超过 6400 万像素，请先导出较小图像')
        if getattr(original, 'n_frames', 1) > 1:
            raise ValueError('首版支持单帧图像，请导出需要的一帧后关联')
        original_size = original.size
        # EXIF rotations change pixel correspondence: do not silently apply them.
        image = original.convert('RGB') if original.mode in ('RGB', 'RGBA', 'P', 'CMYK') else original
        image.thumbnail((TEXTURE_SIDE, TEXTURE_SIDE), Image.Resampling.LANCZOS)
        data = display_uint8(np.asarray(image)).copy()
    check_task_control(cancel_event, stage='读取光学图')
    data.flags.writeable = False
    if progress: progress(100, '光学图读取完成')
    return data, original_size


def alignment_affine(extent, *, dx=0., dy=0., angle=0., sx=1., sy=1., flip_x=False, flip_y=False):
    values = [dx, dy, angle, sx, sy]
    if not np.isfinite(values).all() or min(sx, sy) <= 0:
        raise ValueError('偏移和角度必须有限，缩放必须为正')
    xmin,xmax,ymin,ymax = extent; cx,cy=(xmin+xmax)/2,(ymin+ymax)/2
    rad=np.deg2rad(angle); c,s=np.cos(rad),np.sin(rad)
    scale=np.diag([sx*(-1 if flip_x else 1),sy*(-1 if flip_y else 1),1.])
    rotate=np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])
    before=np.eye(3);before[:2,2]=[-cx,-cy]
    after=np.eye(3);after[:2,2]=[cx+dx,cy+dy]
    return after @ rotate @ scale @ before
