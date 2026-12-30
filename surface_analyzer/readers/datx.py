"""Native Sirius Pro DATX (HDF5) reader, physical output in millimetres."""
import numpy as np
from ..optical_overlay import grid_extent, texture_image


def scalar(value):
    item=np.asarray(value)
    if item.size != 1:
        raise ValueError('DATX 标量属性数量不符')
    item=item.ravel()[0]
    if getattr(item,'dtype',None) is not None and item.dtype.names and 'Value' in item.dtype.names:
        item=item['Value']
    if isinstance(item,bytes):item=item.decode('utf-8')
    return item


def coordinates(dataset):
    try:
        c=np.asarray(dataset.attrs['Coordinates']).ravel()[0]
        row,col,w,h=(int(c[k]) for k in ('RowStart','ColumnStart','Width','Height'))
    except (KeyError,ValueError,IndexError,TypeError) as exc:
        raise ValueError('DATX 缺少有效的像素坐标属性') from exc
    if dataset.ndim!=2 or dataset.shape!=(h,w) or min(h,w)<1:
        raise ValueError('DATX 矩阵尺寸与坐标属性不一致')
    return row,col,w,h


def read(path,context):
    import h5py
    context.report(5,'正在检查 DATX 高度、标定和同源强度图')
    with h5py.File(path,'r') as file:
        group=file.get('/Data/Surface')
        if group is None:raise ValueError('DATX 缺少 /Data/Surface')
        surfaces=[d for d in group.values() if isinstance(d,h5py.Dataset)]
        if context.layer_id is not None:
            surfaces=[d for d in surfaces if d.name.rsplit('/',1)[-1]==context.layer_id]
        if len(surfaces)!=1:
            raise ValueError('DATX 需要唯一 Surface；请先导出所需单面，不能自动猜选')
        surface=surfaces[0]
        row,col,w,h=coordinates(surface)
        pitches=[]
        def attributes(name,obj):
            context.check_cancel()
            key='Data Context.Lateral Resolution'
            if key in obj.attrs:
                attr=np.asarray(obj.attrs[key]).ravel()[0]
                if not attr.dtype.names or 'Converter' not in attr.dtype.names:
                    raise ValueError('DATX 横向标定缺少单位转换声明')
                unit=attr['Converter']['BaseUnit']
                if isinstance(unit,bytes):unit=unit.decode()
                if str(unit)!='Meters':raise ValueError('DATX 横向标定单位尚未支持')
                pitches.append(float(attr['Value'])*1000)
        file.visititems(attributes)
        if not pitches or not np.isfinite(pitches).all() or min(pitches)<=0 or not np.allclose(pitches,pitches[0],rtol=1e-9,atol=0):
            raise ValueError('DATX 横向标定缺失或存在冲突')
        pitch=pitches[0]
        try:
            unit=str(scalar(surface.attrs['Unit']))
            nodata=float(scalar(surface.attrs['No Data']))
        except KeyError as exc:raise ValueError('DATX 缺少高度单位或无效值声明') from exc
        metadata=dict(surface_path=surface.name,unit=unit,coordinate_origin_px=[col,row])
        if unit=='Fringes':
            try:
                wave=float(scalar(surface.attrs['Wavelength']))
                isf=float(scalar(surface.attrs['Interferometric Scale Factor']))
                obliquity=float(scalar(surface.attrs['Obliquity Factor']))
            except KeyError as exc:raise ValueError('DATX Fringes 缺少波长或比例因子') from exc
            if not np.isfinite([wave,isf,obliquity]).all() or min(wave,isf,obliquity)<=0:
                raise ValueError('DATX 高度换算参数无效')
            converter=surface.attrs.get('Z Converter')
            if converter is not None:
                converter=np.asarray(converter).ravel()[0]
                params=np.asarray(converter['Parameters'],dtype=float)
                base=converter['BaseUnit']
                if isinstance(base,bytes):base=base.decode()
                if str(base)!='Fringes' or params.shape!=(4,) or not np.allclose(params,[0,wave,isf,obliquity],rtol=1e-6,atol=0):
                    raise ValueError('DATX Z Converter 与换算参数不一致或带未知偏移')
            factor=wave*isf*obliquity*1000
            metadata.update(wavelength_m=wave,interferometric_scale_factor=isf,obliquity_factor=obliquity)
        elif unit in ('Meters','Microns','Millimeters'):
            factor={'Meters':1000.,'Microns':.001,'Millimeters':1.}[unit]
        else:raise ValueError('DATX 高度单位尚未支持：'+unit)
        from .plux import validate_shape, check_budget
        validate_shape(w,h)
        check_budget(w,h,w*h,8)
        z=np.empty((h,w),dtype=np.float64)
        rows=max(1,min(256,1_000_000//w))
        for start in range(0,h,rows):
            context.check_cancel()
            block=surface[start:start+rows,:].astype(np.float64)
            block[(block==nodata)|~np.isfinite(block)]=np.nan
            with np.errstate(over='ignore',invalid='ignore'):block*=factor
            block[~np.isfinite(block)]=np.nan
            z[start:start+len(block)]=block
            context.report(15+int(55*(start+len(block))/h),'正在分块读取 DATX 数值高度')
        image=None;extent=None;source='';notes=[]
        intensity_group=file.get('/Data/Intensity')
        group_number=scalar(surface.attrs['Group Number']) if 'Group Number' in surface.attrs else None
        candidates=[]
        if intensity_group is not None:
            for d in intensity_group.values():
                if isinstance(d,h5py.Dataset) and (group_number is None or ('Group Number' in d.attrs and scalar(d.attrs['Group Number'])==group_number)):
                    candidates.append(d)
        if len(candidates)==1:
            d=candidates[0]
            try:
                ir,ic,iw,ih=coordinates(d)
                validate_shape(iw,ih)
                if str(scalar(d.attrs['Unit']))!='Counts':raise ValueError('强度单位不是 Counts')
                invalid=float(scalar(d.attrs['No Data']))
                stride=max(1,int(np.ceil(max(ih,iw)/2048)))
                sampled=np.empty(((ih+stride-1)//stride,(iw+stride-1)//stride),dtype=np.float32)
                for i,r in enumerate(range(0,ih,stride)):
                    context.check_cancel()
                    sampled[i]=d[r,::stride]
                    if i%64==0:context.report(75+int(15*i/len(sampled)),'正在读取 DATX 同源强度预览')
                sampled[(sampled==invalid)|~np.isfinite(sampled)]=np.nan
                image=texture_image(sampled)
                extent=grid_extent((ih,iw),(pitch,pitch),(ic*pitch,ir*pitch))
                source=d.name
            except (KeyError,ValueError,OSError) as exc:notes.append('强度图未载入：'+str(exc))
        elif candidates:notes.append('存在多张同组强度图，未自动猜选')
        return dict(kind='height_matrix',layer_id=surface.name.rsplit('/',1)[-1],units='mm',z=z,pitch_x_mm=pitch,pitch_y_mm=pitch,
            origin_xy_mm=[col*pitch,row*pitch],optical_image=image,optical_extent=extent,
            optical_image_source=source,metadata=metadata,
            notes='DATX 原始像素坐标；Fringes 不再除 ASC 相位编码分辨率。'+'；'.join(notes))
