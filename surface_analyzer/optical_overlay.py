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
    return (*sorted((x-dx/2, x+(w-.5)*dx)), *sorted((y-dy/2, y+(h-.5)*dy)))


def load_external_image(path, *, cancel_event=None, progress=None):
    check_task_control(cancel_event, stage='读取光学图')
    if progress: progress(10, '正在读取光学图片（仅用于定位）')
    if Path(path).suffix.lower() == '.csv':
        return load_gray_csv(path, cancel_event=cancel_event, progress=progress)
    from .image_decoding import decode_image
    original, decoder_note = decode_image(path, cancel_event)
    with original:
        original_size = original.size
        image = original.convert('RGB') if original.mode in ('RGB', 'RGBA', 'P', 'CMYK') else original if original.mode == 'L' else original.convert('F')
        image.thumbnail((TEXTURE_SIDE, TEXTURE_SIDE), Image.Resampling.LANCZOS)
        data = display_uint8(np.asarray(image)).copy()
    if progress:
        progress(95, decoder_note)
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


def load_gray_csv(path, *, cancel_event=None, progress=None):
    """Read a rectangular intensity matrix with bounded memory and cancellation."""
    import csv
    import tempfile
    for encoding in ('utf-8-sig', 'gb18030'):
        try:
            with tempfile.TemporaryFile() as spool, open(path, encoding=encoding, newline='') as stream:
                width = height = 0
                delimiter = None
                for line_number, line in enumerate(stream, 1):
                    check_task_control(cancel_event, stage='读取 CSV 灰度矩阵')
                    if len(line) > 16_000_000:
                        raise ValueError('CSV 单行过长')
                    if not line.strip():
                        if height: raise ValueError(f'第 {line_number} 行为空')
                        continue
                    if delimiter is None:
                        delimiter = max((',', '\t', ';'), key=line.count)
                    cells = next(csv.reader([line], delimiter=delimiter))
                    try:
                        row = np.asarray([float(v) for v in cells], dtype=np.float32)
                        if np.isinf(row).any(): raise ValueError('无穷灰度值')
                    except ValueError:
                        if not height and line_number <= 128:
                            delimiter = None
                            continue
                        raise ValueError(f'第 {line_number} 行不是有效灰度数值')
                    if not height:
                        width = len(row)
                        if width < 2: raise ValueError('灰度矩阵至少需要两列')
                    if len(row) != width:
                        raise ValueError(f'第 {line_number} 行有 {len(row)} 列，应为 {width} 列')
                    height += 1
                    if height*width > MAX_IMAGE_PIXELS: raise ValueError('灰度矩阵超过像素上限')
                    spool.write(row.tobytes())
                    if progress and height % 256 == 0:
                        progress(50, f'已读取灰度矩阵 {height:,} 行 × {width:,} 列')
                if height < 2: raise ValueError('未找到至少 2×2 的灰度矩阵')
                spool.flush()
                matrix = np.memmap(spool, dtype=np.float32, mode='r', shape=(height, width))
                try:
                    image = Image.fromarray(matrix)
                    image.thumbnail((TEXTURE_SIDE, TEXTURE_SIDE), Image.Resampling.LANCZOS)
                    data = display_uint8(np.asarray(image)).copy()
                    image.close()
                finally:
                    matrix._mmap.close()
                data.flags.writeable = False
                if progress: progress(100, f'灰度矩阵读取完成 {width}×{height}，请确认像素间距与方向')
                return data, (width, height)
        except UnicodeDecodeError:
            if encoding == 'gb18030': raise ValueError('请将 CSV 另存为 UTF-8')
