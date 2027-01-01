"""Independent implementation of the documented Sensofar PLUX height layout.

No third-party reader code is embedded. API v1 returns physical millimetres.
"""
import xml.etree.ElementTree as ET
import zipfile
import zlib
from pathlib import Path

import numpy as np


# Bound decompression work separately from the number of points retained.
MAX_CELLS = 512_000_000
AUTO_SAMPLE_CELLS = 64_000_000
MAX_SIDE = 1_000_000


def validate_shape(width, height):
    if min(width, height) < 1:
        raise ValueError(f'矩阵尺寸 {width} × {height} 无效，请检查行列数。')
    if max(width, height) > MAX_SIDE or width*height > MAX_CELLS:
        raise ValueError(f'矩阵 {width} × {height} 超出解压保护范围'
                         f'（最多 {MAX_CELLS:,} 像素，单边 {MAX_SIDE:,}）。')


def available_memory():
    import os
    try:
        if os.name == 'nt':
            import ctypes
            class Memory(ctypes.Structure):
                _fields_ = [('length', ctypes.c_uint32), ('load', ctypes.c_uint32),
                            ('total', ctypes.c_uint64), ('free', ctypes.c_uint64),
                            ('other', ctypes.c_uint64*5)]
            state = Memory()
            state.length = ctypes.sizeof(state)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(state)):
                return state.free
        else:
            try:
                line = next(s for s in Path('/proc/meminfo').read_text().splitlines()
                            if s.startswith('MemAvailable:'))
                free = int(line.split()[1]) * 1024
            except (OSError, StopIteration, ValueError, IndexError):
                free = os.sysconf('SC_AVPHYS_PAGES') * os.sysconf('SC_PAGE_SIZE')
            cg = Path('/sys/fs/cgroup')
            if (cg/'memory.max').exists():
                limit = (cg/'memory.max').read_text().strip()
                if limit.isdigit():
                    free = min(free, int(limit)-int((cg/'memory.current').read_text()))
            return max(0, free)
    except (OSError, ValueError, AttributeError):
        pass
    return 1024**3


def check_budget(width, height, count, per_point=384):
    need = (96 << 20) + count*per_point
    budget = available_memory()//2
    if need > budget:
        raise ValueError(f'矩阵 {width} × {height}，预计保留 {count:,} 点，'
                         f'约需 {need/2**20:.0f} MiB，超过当前预算 {budget/2**20:.0f} MiB。'
                         '请释放内存，或在导入策略中选择抽样计算。')


def blocks(archive, member, width, height, channels, check):
    size = width*(4 if channels == 1 else 3)
    batch = max(1, (2 << 20)//size)
    with archive.open(member) as stream:
        for start in range(0, height, batch):
            check()
            rows = min(height-start, batch)
            raw = stream.read(rows*size)
            if len(raw) != rows*size:
                raise ValueError('PLUX 数据层意外截断')
            if channels == 1:
                yield start, np.frombuffer(raw, '<f4').reshape(rows, width)
            else:
                yield start, np.frombuffer(raw, np.uint8).reshape(rows, width, 3)


def read_points(archive, member, w, h, limit, context):
    # Count native valid samples first. A sparse grid can fit in full even if
    # the original raster has hundreds of millions of empty cells.
    valid = 0
    for start, block in blocks(archive, member, w, h, 1, context.check_cancel):
        valid += int(np.isfinite(block).sum())
        context.report(25+int(20*(start+len(block))/h), '统计 PLUX 原始有效点')
    if not valid:
        raise ValueError('PLUX 没有有效高度')
    stride = 1
    count = valid
    if limit and valid > limit:
        low, high = 1, max(w,h)
        while low < high:
            mid = (low+high)//2
            if ((h+mid-1)//mid)*((w+mid-1)//mid) <= limit:
                high = mid
            else:
                low = mid+1
        stride = low
        count = ((h+stride-1)//stride)*((w+stride-1)//stride)
    check_budget(w,h,count)
    indices = np.empty(count, np.int64)
    z = np.empty(count, np.float64)
    used = 0
    for start, block in blocks(archive, member, w, h, 1, context.check_cancel):
        offset = (-start) % stride
        subset = block[offset::stride, ::stride]
        r,c = np.nonzero(np.isfinite(subset))
        end = used+len(r)
        indices[used:end] = (start+offset+r*stride)*w+c*stride
        z[used:end] = subset[r,c]
        used = end
        context.report(45+int(30*(start+len(block))/h), f'PLUX 步距 {stride} · 已读取 {used:,} 点')
    if not used:
        raise ValueError('PLUX 规则抽样未命中有效点，请提高点数上限或关闭自动抽样。')
    z = z[:used]
    z *= .001
    return z, (h, w, valid, stride, indices[:used])


def preview(archive, member, w, h, context):
    from ..optical_overlay import TEXTURE_SIDE, texture_image
    if w*h <= 64_000_000 and available_memory() > w*h*24 + (256 << 20):
        # Preserve the original Lanczos preview on ordinary measurements.
        image = np.empty((h,w,3), np.uint8)
        for start, block in blocks(archive, member, w, h, 3, context.check_cancel):
            image[start:start+len(block)] = block
        return texture_image(image)
    scale = min(1., TEXTURE_SIDE/max(w,h))
    cols, rows = max(1,round(w*scale)), max(1,round(h*scale))
    x = ((np.arange(cols)+.5)*w/cols).astype(int)
    y = ((np.arange(rows)+.5)*h/rows).astype(int)
    image = np.empty((rows,cols,3), np.uint8)
    for start, block in blocks(archive, member, w, h, 3, context.check_cancel):
        lo, hi = np.searchsorted(y, (start,start+len(block)))
        image[lo:hi] = block[(y[lo:hi]-start)[:,None], x]
        context.report(75+int(20*(start+len(block))/h), '分块读取 PLUX 光学底图')
    return texture_image(image)


def read(path, context, *, point_limit=None, native=False, optical_only=False, with_member=False):
    context.report(10, '正在检查 PLUX 容器')
    with zipfile.ZipFile(path) as archive:
        members = {}
        for entry in archive.infolist():
            context.check_cancel()
            name = entry.filename.replace('\\', '/').removeprefix('./').casefold()
            if name in members:
                raise ValueError('PLUX 包含重复文件名')
            members[name] = entry
        index = members.get('index.xml')
        if index is None or index.file_size > 8 * 1024 * 1024:
            raise ValueError('PLUX index.xml 缺失或过大')
        xml_bytes = archive.read(index)
        if b'<!DOCTYPE' in xml_bytes.upper() or b'<!ENTITY' in xml_bytes.upper():
            raise ValueError('PLUX XML 不支持外部实体或 DTD')
        root = ET.fromstring(xml_bytes)
        for element in root.iter():
            element.tag = element.tag.split('}')[-1]
        general = root.find('GENERAL')
        if general is None:
            raise ValueError('PLUX 缺少 GENERAL 元数据')
        width = int(general.findtext('IMAGE_SIZE_X', '0'))
        height = int(general.findtext('IMAGE_SIZE_Y', '0'))
        validate_shape(width, height)
        pitch_x = float(general.findtext('FOV_X', 'nan')) * .001
        pitch_y = float(general.findtext('FOV_Y', 'nan')) * .001
        if not np.isfinite([pitch_x, pitch_y]).all() or min(pitch_x, pitch_y) <= 0:
            raise ValueError('PLUX 物理采样间距无效')
        layers = [e for e in root if e.tag.startswith('LAYER_') and e.findtext('FILENAME_Z')]
        if context.layer_id is not None:
            layers = [e for e in layers if e.tag == context.layer_id]
        if not layers:
            raise ValueError('PLUX 没有可读取的高度层')
        if len(layers) > 1:
            raise ValueError('PLUX 包含多个高度层，请先在原厂软件导出所需单层；请导出所需单层')
        layer = layers[0]
        filename = layer.findtext('FILENAME_Z').replace('\\', '/').removeprefix('./')
        member = members.get(filename.casefold())
        expected = width * height * 4
        if member is None or member.file_size != expected:
            raise ValueError('PLUX 高度层字节数与矩阵尺寸不一致')
        context.report(25, '正在读取 PLUX 高度矩阵')
        metadata = {e.tag: e.text for e in general if e.text}
        metadata['layer_position_um'] = {
            axis: layer.findtext('POSITION_' + axis) for axis in 'XYZ'}
        calibration = '局部像素坐标；FOV_X/Y 按 µm/pixel；Z 按 µm。层台面位置仅保留为元数据，未叠加。'
        retained = None
        if optical_only:
            z = None
        elif native and point_limit and width * height > AUTO_SAMPLE_CELLS:
            # Decide before allocating the native height array.
            z, retained = read_points(archive, member, width, height, point_limit, context)
        elif native:
            check_budget(width, height, width*height, 4)
            z = np.empty((height, width), dtype=np.float32)
            for start, block in blocks(archive, member, width, height, 1, context.check_cancel):
                part = z[start:start+len(block)]
                part[:] = block
                part[~np.isfinite(part)] = np.nan
                context.report(25+int(75*(start+len(block))/height), '全量读取高度')
            z.flags.writeable = False
            if with_member:
                name = str(Path(filename).with_suffix('')) + '.stack.raw'
                candidate = members.get(name.casefold())
                return (z,pitch_x,pitch_y,candidate.filename if candidate else '',
                        dict(metadata=metadata,layer_id=layer.tag,notes=calibration))
            return z, pitch_x, pitch_y
        elif point_limit is not None:
            z, retained = read_points(archive, member, width, height, point_limit, context)
        else:
            check_budget(width,height,width*height,8)
            z = np.empty((height,width), dtype=np.float64)
            for start, block in blocks(archive, member, width, height, 1, context.check_cancel):
                part = z[start:start+len(block)]
                part[:] = block
                part *= .001
                part[~np.isfinite(part)] = np.nan
                context.report(25+int(50*(start+len(block))/height), '正在解析 PLUX 高度')
        optical_image = None
        optical_source = ''
        notes = []
        # Verified Sensofar layout: LAYER_n.stack.raw stores a same-grid
        # uint8 RGB texture. Never guess that a preview or unknown raw layout is RGB.
        stack_name = str(Path(filename).with_suffix('')) + '.stack.raw'
        candidate = members.get(stack_name.casefold())
        if candidate is not None:
            try:
                if candidate.file_size != width * height * 3:
                    raise ValueError('光学层尺寸或编码未识别')
                context.check_cancel()
                context.report(75, '正在读取 PLUX 同源光学层')
                optical_image = preview(archive, candidate, width, height, context)
                optical_source = candidate.filename
            except (ValueError, OSError, zlib.error, zipfile.BadZipFile) as exc:
                notes.append('光学层未载入：' + str(exc))
        if optical_only:
            return optical_image, '；'.join(notes)
        return {
            'kind': 'height_matrix', 'units': 'mm', 'z': z, '_plux_points': retained,
            'optical_image': optical_image, 'optical_image_source': optical_source,
            'pitch_x_mm': pitch_x, 'pitch_y_mm': pitch_y,
            'origin_xy_mm': [0., 0.],
            'metadata': metadata,
            'layer_id': layer.tag,
            'notes': calibration + '；'.join(notes),
        }
