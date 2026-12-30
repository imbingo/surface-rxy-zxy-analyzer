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
    name = {'sensofar_plux':'Sensofar PLUX','fizeau_asc':'菲索 ASC','fizeau_datx':'菲索 DATX'}.get(kind,kind)
    info.update(source_path=str(path),source_format=name, strategy='原生矩阵' if compact else '全量展开',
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
    frame = source.expand(ctx.check_cancel,source_units=kind=='高度矩阵')
    if source.overlay is not None:
        frame.attrs['optical_overlay'] = source.overlay
    return frame


def instrument(reader, path, kind, module, ctx, *, auto_limit=None):
    if module is plux:
        result = plux.read(path, ctx, native=True, with_member=True, point_limit=auto_limit)
        if isinstance(result, dict):
            return result
        raw,dx,dy,member,details = result
        source = NativeMatrixSource(raw,dx,dy,ctx.check_cancel)
        source.optical_member = member
        return route(reader,path,source,ctx,kind,details)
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


def axis_header(reader, row, manual):
    """Only a regular numeric header can imply physical XY coordinates."""
    if len(row)<3 or re.search(r'pitch|spacing|resolution',str(row[0]),re.I):
        return None
    units = axis_units(row[0],manual)
    if not units:
        return None
    xs = [reader._token_to_float(v) for v in row[1:]]
    try:
        regular_axis(xs,units[0])
    except ValueError:
        if axis_units(row[0],False):
            raise
        return None
    return xs,units


def ordinary(reader,path,values,meta,ctx,axes=None,*,start=0,coordinate_header=False,candidate_count=1):
    override = getattr(reader,'import_z_unit','auto')
    unit = meta['z_unit'] if override=='auto' else override
    count = len(values)
    declared = meta.get('expected_rows')
    manual = int(getattr(reader,'height_matrix_rows',0) or 0)
    if manual and manual!=count:
        raise ValueError(f'用户指定 {manual:,} 行，实际识别 {count:,} 行')
    if axes:
        xs,ys,units = axes
        x0,dx = regular_axis(xs,units[0])
        y0,dy = regular_axis(ys,units[1])
        if values.shape!=(len(ys),len(xs)):
            raise ValueError('坐标轴与高度矩阵尺寸不符')
        pitch_source = '物理坐标轴'
    else:
        px,py,pitch_source = reader._resolve_matrix_pitch(meta)
        dx,dy = px*.001,-py*.001
        x0,y0 = 0.,-(count-1)*dy
    source = NativeMatrixSource(values,dx,dy,ctx.check_cancel,origin=(x0,y0),scale=UNITS[unit])
    data = route(reader,path,source,ctx,'高度矩阵')
    mismatch = declared is not None and int(declared)!=count
    note = (f'表头声明 {int(declared):,} 行，实际正文 {count:,} 行，已按实际矩阵正文导入。'
            if mismatch else (f'跳过前置说明: {start} 行' if start else ''))
    reader.import_info.update(
        source_format=meta.get('source_format') or '通用Z矩阵',matrix_metadata=meta,
        declared_rows=declared,actual_rows=count,manual_expected_rows=manual or None,
        row_count_mismatch=mismatch,notes=note,matrix_z_unit=unit,z_source_unit=unit,
        sampling_pitch_source=pitch_source,matrix_data_start_row=start+1,
        layout_candidate_count=int(candidate_count),
        matrix_header_rows_skipped=start,matrix_coordinate_header=bool(axes or coordinate_header),
        matrix_invalid_values=list(meta.get('invalid_values') or ()),
        header_unit_hints=dict(x='mm',y='mm',z=unit))
    reader.last_import_note = note
    return data


def text_grid(reader,path,enc,layout,meta,ctx):
    invalid = tuple(meta.get('invalid_values') or ())
    start = layout['data_line_no']
    manual = getattr(reader,'matrix_axes',False)
    sep = layout['sep']
    first,prev = [],[]
    with open(path,encoding=enc) as handle:
        for i,line in enumerate(handle):
            ctx.check_cancel()
            if i>=start:
                if not line.strip() and layout.get("blank_origin_explicit"):
                    continue
                first = reader._split_matrix_line(line,sep)
                break
            if line.strip():
                prev = line
    if not first:
        raise ValueError('未找到高度矩阵正文')
    labels = reader._split_matrix_line(prev,sep) if prev else []
    axes = None
    header = None
    if len(labels)==len(first) and len(labels)>=3:
        if labels[-1]=='' and first[-1]=='':
            labels = labels[:-1]
        header = axis_header(reader,labels,manual)
    if not header and manual:
        header = axis_header(reader,first[:-1] if first[-1]=='' else first,True)
        if not header:
            raise ValueError('首行不是有效的等间距 X 坐标轴')
        start += 1
    if header:
        xs,units = header
        ys = []
        axes = xs,ys,units
        def rows():
            with open(path,encoding=enc) as handle:
                for i,line in enumerate(handle):
                    ctx.check_cancel()
                    if i<start or not line.strip():
                        continue
                    parts = reader._split_matrix_line(line,sep)
                    if len(parts)==len(xs)+2 and parts[-1]=='':
                        parts.pop()
                    if len(parts)!=len(xs)+1:
                        raise ValueError(f'第 {i+1} 行与坐标轴列数不符')
                    ys.append(reader._token_to_float(parts[0]))
                    yield i,reader._mask_matrix_missing_values([reader._token_to_float(v) for v in parts[1:]],invalid)
        width = len(xs)
    else:
        width = layout['ncols']
        def rows():
            return reader._iter_height_matrix_rows(path,enc,layout,invalid,ctx.progress,ctx.cancel_event)
    # Declared row counts in VR exports can include non-measurement records.
    ctx.report(16,'单遍校验矩阵正文与内存预算')
    height = sum(1 for _ in rows())
    if axes:
        ys.clear()
    hard = layout.get('expected_rows_hard')
    if hard and height!=hard:
        raise ValueError(f'用户指定 {hard:,} 行，实际识别 {height:,} 行')
    plux.validate_shape(width,height)
    plux.check_budget(width,height,width*height,8)
    values = np.empty((height,width),float)
    count = 0
    for _,row in rows():
        if count>=height:
            raise ValueError('读取期间高度矩阵行数发生变化')
        values[count] = row
        count += 1
        if count%128==0:
            ctx.report(25+int(45*count/height),'读取完整矩阵')
    if count!=height:
        raise ValueError('读取期间高度矩阵行数发生变化')
    return ordinary(reader,path,values,meta,ctx,axes,start=start,
                    coordinate_header=layout.get('matrix_coordinate_header'),
                    candidate_count=layout.get('candidate_count', 1))
