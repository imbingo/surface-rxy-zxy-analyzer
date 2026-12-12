"""Zygo ASCII Data File - Format 2 (including compatible ShineOptics exports).

Independent parser; no phase reconstruction from pictures. Uses the stored
unwrapped phase, resolution and instrument scale, preserving invalid pixels.
"""
import shlex
import numpy as np
from ..optical_overlay import texture_image, grid_extent

MAX_PIXELS = 64_000_000


def read(path, context):
    context.report(5, '正在检查菲索 ASC 标头与单位')
    with open(path, encoding='utf-8-sig', errors='replace') as stream:
        header = []
        for _ in range(64):
            context.check_cancel()
            line = stream.readline(1_000_000)
            if not line: raise ValueError('ASC 标头截断')
            if line.strip() == '#': break
            header.append(line.strip())
        else: raise ValueError('ASC 标头过长或缺少数据分隔符 #')
        if not header or header[0] != 'Zygo ASCII Data File - Format 2':
            raise ValueError('当前仅支持 Zygo ASCII Data File - Format 2 及兼容菲索 ASC')
        try:
            it = shlex.split(header[2]); ph = shlex.split(header[3]); sc = shlex.split(header[7])
            ix,iy,iw,ih,buckets,irange = map(int,it[:6])
            px,py,w,h = map(int,ph[:4])
            isf,wavelength,obliquity,pitch = float(sc[1]),float(sc[2]),float(sc[4]),float(sc[6])
            resolution = int(header[10].split()[0])
        except (ValueError, IndexError) as exc:
            raise ValueError('ASC 缺少有效的尺寸、采样间距或相位换算参数') from exc
        if min(w,h) < 1 or w*h > MAX_PIXELS:
            raise ValueError('ASC 相位矩阵为空或超过 6400 万像素')
        if min(iw,ih,buckets) < 0 or iw*ih*buckets > MAX_PIXELS:
            raise ValueError('ASC 强度矩阵尺寸不受支持')
        if not np.isfinite([isf,wavelength,obliquity,pitch]).all() or min(isf,wavelength,obliquity,pitch) <= 0:
            raise ValueError('ASC 缺少可靠的横向标定或相位换算参数（不可自动猜测）')
        resolutions = {0:4096,1:32768,2:131072}
        if resolution not in resolutions: raise ValueError('ASC 相位分辨率编码不受支持')

        def block(count, title, dtype=np.float64):
            data = np.empty(count, dtype=dtype)
            offset = 0
            while True:
                context.check_cancel()
                line = stream.readline(8*1024*1024)
                if not line: raise ValueError(title+'截断或缺少结束分隔符 #')
                if len(line) >= 8*1024*1024: raise ValueError(title+'单行过长')
                line = line.strip()
                if line == '#':
                    if offset != count: raise ValueError(f'{title}数量不符：预期 {count}，实际 {offset}')
                    return data
                if not line: continue
                # Reject partial numeric parses instead of silently shifting pixels.
                parts = line.split()
                try: values = np.asarray(parts, dtype=dtype)
                except ValueError as exc: raise ValueError(title+'包含非数字内容') from exc
                if offset+len(values) > count: raise ValueError(title+'数据超过标头声明数量')
                data[offset:offset+len(values)] = values
                offset += len(values)
                if offset % 10000 < len(values):
                    context.report(15+int(65*offset/max(count,1)), title+f' {offset:,}/{count:,}')
        intensity = block(iw*ih*buckets, '读取强度图', np.float32)
        phase = block(w*h, '读取解包裹相位').reshape(h,w)
        phase[(phase >= 2147483640) | ~np.isfinite(phase)] = np.nan
        # wavelength is metres; output is signed surface/wavefront data in mm
        # according to the instrument's recorded ISF, not a hard-coded /2.
        phase = phase.astype(np.float64, copy=False) * (isf*obliquity*wavelength*1000/resolutions[resolution])
        image = None
        if intensity.size:
            if irange <= 0: raise ValueError('ASC 强度范围无效')
            # Keep the first stored interferogram: fringes are useful for ROI.
            first = intensity[:iw*ih].reshape(ih,iw)
            image = texture_image(np.clip(first*(255./irange),0,255).astype(np.uint8))
        context.report(85, '相位已按文件参数转换为 mm，保留无效高度')
        return dict(kind='height_matrix', units='mm', z=phase,
                    pitch_x_mm=pitch*1000, pitch_y_mm=pitch*1000,
                    origin_xy_mm=[px*pitch*1000,py*pitch*1000],
                    optical_image=image, optical_image_source='ASC 强度块（首帧）',
                    optical_extent=grid_extent((ih,iw),(pitch*1000,pitch*1000),(ix*pitch*1000,iy*pitch*1000)) if image is not None else None,
                    metadata=dict(wavelength_m=wavelength,interferometric_scale_factor=isf,
                                  obliquity_factor=obliquity,phase_resolution=resolution,
                                  intensity_origin_px=[ix,iy],phase_origin_px=[px,py],intensity_buckets=buckets),
                    notes='按文件 ISF/波长/分辨率换算；相机左上为原点，行号向下；强度图保留条纹。')
