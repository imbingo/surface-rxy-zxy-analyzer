"""Import boundary for lossless regular grids. No UI or sampled frames."""
import re
import numpy as np
from .native_plane import NativeMatrixSource
from .readers import plux

MAX_EXPAND = 1_500_000
UNITS = {'mm':1.,'µm':.001,'μm':.001,'um':.001,'nm':1e-6,'m':1000.}


def enabled(reader):
    return getattr(reader,'matrix_mode','legacy') in ('auto','full')


def route(reader, path, source, ctx, kind, result=None):
    result = result or {}
    rows, cols = source.raw.shape
    n = source.count
    origin = source.pixel_to_xy[:2,2].tolist()
    pitch = [source.dx, source.dy]
    grid = dict(shape=[rows,cols], pitch=pitch, origin=origin)
    compact = n>MAX_EXPAND or (n*384+(96<<20)) > plux.available_memory()//2
    info = reader.import_info
    info.update(source_path=str(path),source_format=kind, strategy='原生矩阵' if compact else '全量展开',
                matrix_mode=reader.matrix_mode, native_full=True, compact=compact, height_matrix=True,
                source_grid=grid, input_layout_mode='height_matrix', matrix_rows=rows,matrix_cols=cols,
                matrix_z_unit='mm', z_source_unit='mm', source_matrix_positions=rows*cols,
                original_valid_points=n,source_valid_rows=n,source_record_rows=rows,missing_points=rows*cols-n,
                import_rows=n,analysis_points=n,analysis_rows=n,sampled=False,extrema_preserved=True,
                sample_method_key='full',analysis_stride_n=1,topology_method='matrix8',
                matrix_pitch_x_um=abs(source.dx)*1000,matrix_pitch_y_um=abs(source.dy)*1000,
                sampling_pitch_x_um=abs(source.dx)*1000,sampling_pitch_y_um=abs(source.dy)*1000,
                header_auto_mapping=dict(x=0,y=1,z=2),header_unit_hints=dict(x='mm',y='mm',z='mm'),
                count_mapping=['X','Y','Z'], metadata=result.get('metadata',{}),notes=result.get('notes',''))
    if kind in ('sensofar_plux','fizeau_asc','fizeau_datx'):
        info.update(builtin_instrument=kind,parser_engine=kind,format_extension_layer=result.get('layer_id',''))
    if kind=='sensofar_plux' and not compact:
        image, note = plux.read(path,ctx,optical_only=True)
        result.update(optical_image=image, optical_image_source=source.optical_member)
        info['notes'] += note
    if result.get('optical_image') is not None:
        from .optical_overlay import OpticalOverlay, grid_extent
        source.overlay = OpticalOverlay(image=result['optical_image'],
            base_extent=tuple(result.get('optical_extent') or grid_extent((rows,cols),pitch,origin)),
            source_paths=(str(path),),source_kind={'sensofar_plux':'plux_embedded','fizeau_asc':'asc_embedded',
            'fizeau_datx':'datx_embedded'}[kind],mapping_status='文件标定（首次使用请核对方向）',
            notes=result.get('optical_image_source',''))
    reader.last_import_note = info['notes']
    if compact:
        return source
    frame = source.expand(ctx.check_cancel)
    if source.overlay is not None:
        frame.attrs['optical_overlay'] = source.overlay
    return frame


def instrument(reader, path, kind, module, ctx):
    if module is plux:
        raw,dx,dy,member = plux.read(path,ctx,native=True,with_member=True)
        source = NativeMatrixSource(raw,dx,dy,ctx.check_cancel)
        source.optical_member = member
        return route(reader,path,source,ctx,kind)
    result = module.read(path,ctx)
    source = NativeMatrixSource(result['z'],result['pitch_x_mm'],result['pitch_y_mm'],
        ctx.check_cancel,origin=result['origin_xy_mm'],scale=1.)
    return route(reader,path,source,ctx,kind,result)


def axis_units(label, manual):
    units = re.findall(r'(?i)([xy])\s*[\[(]?(mm|µm|μm|um|nm)\b',str(label))
    found = {axis.lower():UNITS[unit.lower()] for axis,unit in units}
    if found or manual:
        default = next(iter(found.values()),1.)
        return found.get('x',default),found.get('y',default)


def regular_axis(values, scale):
    a = np.asarray(values,dtype=float)*scale
    if len(a)<2 or not np.isfinite(a).all():
        raise ValueError('物理坐标轴缺失或包含无效值')
    step = (a[-1]-a[0])/(len(a)-1)
    if not step or not np.allclose(np.diff(a),step,rtol=1e-6,atol=abs(step)*1e-8):
        raise ValueError('XY 坐标必须为等间距单调序列')
    return a[0],step


def ordinary(reader,path,values,meta,ctx,axes=None):
    override = getattr(reader,'import_z_unit','auto')
    unit = meta['z_unit'] if override=='auto' else override
    if axes:
        xs,ys,units = axes
        x0,dx = regular_axis(xs,units[0])
        y0,dy = regular_axis(ys,units[1])
        if values.shape!=(len(ys),len(xs)):
            raise ValueError('坐标轴与高度矩阵尺寸不符')
    else:
        px,py,_ = reader._resolve_matrix_pitch(meta)
        dx,dy = px*.001,-py*.001
        x0,y0 = 0.,-(len(values)-1)*dy
    source = NativeMatrixSource(values,dx,dy,ctx.check_cancel,origin=(x0,y0),scale=UNITS[unit])
    return route(reader,path,source,ctx,'高度矩阵')


def text_grid(reader,path,enc,layout,meta,ctx):
    invalid = tuple(meta.get('invalid_values') or ())
    header = layout.get('header_tokens') or []
    start = layout['data_line_no']
    manual = getattr(reader,'matrix_axes',False)
    sep = layout['sep']
    # A numeric first row with a blank corner can have been classified as data.
    with open(path,encoding=enc) as handle:
        prev = None
        for i,line in enumerate(handle):
            ctx.check_cancel()
            if i>=start:
                first = reader._split_matrix_line(line,sep)
                break
            prev = line
    if prev:
        labels = reader._split_matrix_line(prev,sep)
        if labels and (axis_units(labels[0],False) or (manual and len(labels)==len(first))):
            header = labels
    units = axis_units(header[0] if header else '',manual)
    axes = None
    if units:
        if not header:
            header = first
            start += 1
        xs = [reader._token_to_float(v) for v in header[1:]]
        ys = []
        axes = xs,ys,units
        def rows():
            with open(path,encoding=enc) as handle:
                for i,line in enumerate(handle):
                    ctx.check_cancel()
                    if i<start:
                        continue
                    parts = reader._split_matrix_line(line,sep)
                    if len(parts)!=len(xs)+1:
                        raise ValueError(f'第 {i+1} 行与坐标轴列数不符')
                    ys.append(reader._token_to_float(parts[0]))
                    yield i,reader._mask_matrix_missing_values([reader._token_to_float(v) for v in parts[1:]],invalid)
        width = len(xs)
    else:
        width = layout['ncols']
        def rows():
            return reader._iter_height_matrix_rows(path,enc,layout,invalid,ctx.progress,ctx.cancel_event)
    height = layout.get('expected_rows_hard') or meta.get('expected_rows')
    if not height:
        ctx.report(16,'核对矩阵行数与内存预算')
        height = sum(1 for _ in rows())
        if axes:
            ys.clear()
    height = int(height)
    plux.validate_shape(width,height)
    plux.check_budget(width,height,width*height,8)
    values = np.empty((height,width),float)
    count = 0
    for _,row in rows():
        if count>=height:
            raise ValueError('实际高度矩阵行数超过声明')
        values[count] = row
        count += 1
        if count%128==0:
            ctx.report(25+int(45*count/height),'读取完整矩阵')
    if count!=height:
        raise ValueError('高度矩阵行数与声明不符')
    return ordinary(reader,path,values,meta,ctx,axes)
