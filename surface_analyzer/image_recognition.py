"""Optical region/dual-mark metrology, independent of Qt and height values.

All masks are defined at optical pixel centres. No height is interpolated,
filled, or invented. Native images are read only in the background worker.
"""
from contextlib import contextmanager
from functools import lru_cache
import base64
import json
import time
import zlib
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import least_squares
from .workers import check_task_control

MAX_PIXELS=64_000_000
MAX_PATCH=8_000_000
MAX_MASK=8_000_000


def _check(cancel,deadline,stage):
    check_task_control(cancel,deadline,stage=stage)


def pixel_affine(extent,shape,frame=None):
    h,w=shape[:2];x0,x1,y0,y1=map(float,extent)
    a=np.array([[(x1-x0)/w,0,x0+(x1-x0)/w/2],[0,(y1-y0)/h,y0+(y1-y0)/h/2],[0,0,1.]])
    return (np.eye(3) if frame is None else np.asarray(frame)) @ a


def validate_bounds(bounds):
    b=np.asarray(bounds,dtype=float)
    if b.shape!=(4,) or not np.isfinite(b).all() or b[1]<=b[0] or b[3]<=b[2]:
        raise ValueError('搜索范围必须是有效 XY 矩形')
    return list(map(float,b))


@contextmanager
def native_image(overlay,cancel=None,deadline=None):
    """Read native optical pixels, never a height array. Bounded source size."""
    from pathlib import Path
    path=Path(overlay.source_paths[0]) if overlay.source_paths else None
    _check(cancel,deadline,'读取原始光学像素')
    if path is None:
        # In-memory sources are explicit (e.g. instrument-independent tests).
        yield overlay.image;return
    if not path.is_file():raise ValueError('光学源文件不存在，请重新关联图片')
    if overlay.source_kind=='plux_embedded':
        import zipfile
        with zipfile.ZipFile(path) as archive:
            member=archive.getinfo(overlay.notes)
            from .readers.plux import validate_shape, blocks
            import xml.etree.ElementTree as ET
            index=next((e for e in archive.infolist() if e.filename.replace('\\','/').removeprefix('./').casefold()=='index.xml'),None)
            if index is None or index.file_size>8*1024*1024:raise ValueError('PLUX 光学标头无效')
            xml=archive.read(index)
            if b'<!DOCTYPE' in xml.upper() or b'<!ENTITY' in xml.upper():raise ValueError('PLUX 不支持外部实体')
            root=ET.fromstring(xml)
            for e in root.iter():e.tag=e.tag.split('}')[-1]
            g=root.find('GENERAL')
            if g is None:
                raise ValueError('PLUX 缺少 GENERAL 元数据')
            w=int(g.findtext('IMAGE_SIZE_X') or '0')
            h=int(g.findtext('IMAGE_SIZE_Y') or '0')
            validate_shape(w,h)
            if member.file_size!=h*w*3:raise ValueError('PLUX 原始光学层尺寸不符')
            if h*w > MAX_PIXELS:
                class NativeRGB:
                    shape = (h,w,3)

                    def __getitem__(self, key):
                        if not isinstance(key, tuple) or len(key) != 2 or not all(
                                isinstance(k, slice) and k.step in (None, 1) for k in key):
                            raise IndexError('PLUX 原图仅支持二维单位步长切片')
                        first, last, _ = key[0].indices(h)
                        left, right, _ = key[1].indices(w)
                        rows, cols = max(0, last-first), max(0, right-left)
                        if rows * cols > MAX_PATCH:
                            raise ValueError('请缩小 PLUX 搜索框')
                        patch = np.empty((rows, cols, 3), np.uint8)
                        if not patch.size:
                            return patch
                        def check():
                            _check(cancel,deadline,'分块读取 PLUX 原图搜索框')
                        for start, block in blocks(archive,member,w,h,3,check):
                            lo,hi = max(start,first),min(start+len(block),last)
                            if hi>lo:
                                patch[lo-first:hi-first] = block[lo-start:hi-start,left:right]
                            if hi>=last:
                                break
                        return patch
                yield NativeRGB()
                return
            raw=bytearray(member.file_size);offset=0
            with archive.open(member) as f:
                while offset<len(raw):
                    _check(cancel,deadline,'分块读取 PLUX 光学层')
                    block=f.read(min(1024*1024,len(raw)-offset))
                    if not block:raise ValueError('PLUX 光学层截断')
                    raw[offset:offset+len(block)]=block;offset+=len(block)
            yield np.frombuffer(raw,np.uint8).reshape(h,w,3)
    elif overlay.source_kind=='datx_embedded':
        import h5py
        with h5py.File(path,'r') as f:
            d=f[overlay.notes]
            if d.ndim!=2 or not 0<np.prod(d.shape)<=MAX_PIXELS:raise ValueError('DATX 光学矩阵尺寸不受支持')
            # Dataset supports bounded crop reads; do not load the height dataset.
            yield d
    elif overlay.source_kind=='asc_embedded':
        import shlex
        with path.open(encoding='utf-8-sig',errors='replace') as f:
            header=[]
            for _ in range(64):
                line=f.readline(1_000_000)
                if line.strip()=='#':break
                header.append(line.strip())
            else:raise ValueError('ASC 光学标头无效')
            values=list(map(int,shlex.split(header[2])[:6]));w,h=values[2:4]
            if not 0<h*w<=MAX_PIXELS or values[4]<1:raise ValueError('ASC 无同源光学帧')
            image=np.empty(h*w,np.float32);i=0
            while i<image.size:
                _check(cancel,deadline,'读取 ASC 原始光学帧')
                line=f.readline(8*1024*1024)
                if not line or line.strip()=='#' or len(line)>=8*1024*1024:raise ValueError('ASC 光学帧截断')
                parts=np.asarray(line.split(),dtype=np.float32)
                take=min(len(parts),image.size-i);image[i:i+take]=parts[:take];i+=take
            image[(image<0)|(image>=2147483640)|~np.isfinite(image)]=np.nan
            yield image.reshape(h,w)
    else:
        from .image_decoding import decode_image
        image,_=decode_image(path,cancel)
        try:
            if image.width*image.height>MAX_PIXELS:raise ValueError('光学图超过 6400 万像素')
            yield image
        finally:image.close()


def image_shape(image):
    return (image.height,image.width) if hasattr(image,'crop') else image.shape[:2]


def crop_patch(image,extent,frame,bounds,cancel=None,deadline=None,margin=3):
    bounds=validate_bounds(bounds);shape=image_shape(image);a=pixel_affine(extent,shape,frame)
    x0,x1,y0,y1=bounds
    corners=np.linalg.solve(a,np.array([[x0,x1,x1,x0],[y0,y0,y1,y1],[1,1,1,1]]))[:2]
    c0,r0=np.maximum(0,np.floor(corners.min(axis=1))-margin).astype(int)
    c1,r1=np.minimum([shape[1],shape[0]],np.ceil(corners.max(axis=1))+margin+1).astype(int)
    if c1-c0<8 or r1-r0<8:raise ValueError('搜索框内光学像素不足，请扩大框选范围')
    if (c1-c0)*(r1-r0)>MAX_PATCH:raise ValueError('单次搜索超过 800 万像素，请缩小搜索框')
    _check(cancel,deadline,'读取搜索范围内原始像素')
    if hasattr(image,'crop'):
        # Pillow may route non-builtin coordinates through decimal.Decimal.
        patch=image.crop((int(c0),int(r0),int(c1),int(r1)))
        g=np.asarray(patch.convert('F') if patch.mode not in ('RGB','RGBA') else patch.convert('RGB'),dtype=np.float32)
    else:
        raw=np.asarray(image[r0:r1,c0:c1])
        invalid_mask=None
        if hasattr(image,'attrs') and 'No Data' in image.attrs:
            invalid=np.asarray(image.attrs['No Data']).ravel()[0]
            invalid_mask=(raw==invalid)|~np.isfinite(raw)
        g=raw.astype(np.float32)
        if invalid_mask is not None:g[invalid_mask]=np.nan
    if g.ndim==3:g=g[...,0]*.2126+g[...,1]*.7152+g[...,2]*.0722
    finite=np.isfinite(g)
    if finite.sum()<32:raise ValueError('搜索框内无有效光学信号')
    lo,hi=np.percentile(g[finite],[.5,99.5])
    if hi-lo<2:raise ValueError('光学对比度不足，请调整搜索框或更换图片')
    # Counts may be wider than uint8; preserve uint8 exposure rather than
    # stretching low-level background noise into an apparent feature.
    if lo<0 or hi>255:g=(g-lo)*255/(hi-lo)
    g=np.clip(np.nan_to_num(g,nan=float(np.nanmedian(g))),0,255)
    shift=np.eye(3);shift[:2,2]=[c0,r0];a=a@shift
    rr,cc=np.indices(g.shape);xx=a[0,0]*cc+a[0,1]*rr+a[0,2];yy=a[1,0]*cc+a[1,1]*rr+a[1,2]
    inside=finite&(xx>=x0)&(xx<=x1)&(yy>=y0)&(yy<=y1)
    if inside.sum()<32:raise ValueError('搜索框与光学视野不相交')
    return g,inside,a


def otsu(values):
    v=np.asarray(values);hist,edges=np.histogram(v,bins=128)
    if np.count_nonzero(hist)<2:raise ValueError('图像特征不足，无法分割区域')
    p=hist.astype(float)/hist.sum();w=np.cumsum(p);mu=np.cumsum(p*(edges[:-1]+edges[1:])/2)
    score=(mu[-1]*w-mu)**2/np.maximum(w*(1-w),1e-15)
    return float((edges[:-1]+edges[1:])[np.argmax(score)]/2)


def pack_mask(mask,a):
    b=np.packbits(np.asarray(mask,dtype=bool).ravel()).tobytes()
    return dict(mask_shape=list(mask.shape),mask_bits=base64.b64encode(zlib.compress(b)).decode('ascii'),pixel_to_xy=np.asarray(a).tolist())


@lru_cache(maxsize=24)
def unpack_mask(shape,bits):
    if len(shape)!=2 or any(type(n) is not int for n in shape) or min(shape)<1 or shape[0]*shape[1]>MAX_MASK:raise ValueError('识别区域掩码尺寸无效')
    limit=(shape[0]*shape[1]+7)//8
    if len(bits)>2*limit+1024:raise ValueError('识别区域掩码过大')
    dec=zlib.decompressobj();raw=dec.decompress(base64.b64decode(bits,validate=True),limit+1)
    if len(raw)!=limit or not dec.eof or dec.unused_data:raise ValueError('识别区域掩码损坏或尺寸不符')
    out=np.unpackbits(np.frombuffer(raw,np.uint8),count=shape[0]*shape[1]).reshape(shape).astype(bool)
    out.flags.writeable=False;return out


def validate_region(roi):
    shape=tuple(roi['mask_shape']);unpack_mask(shape,roi['mask_bits'])
    a=np.asarray(roi['pixel_to_xy'],float)
    if a.shape!=(3,3) or not np.isfinite(a).all() or not np.allclose(a[2],[0,0,1]) or abs(np.linalg.det(a[:2,:2]))<1e-24:raise ValueError('识别区域坐标映射无效')
    if roi.get('view','XY')!='XY':raise ValueError('光学识别区域必须位于 XY 平面')
    validate_region_spec(roi['recognition'])
    lines=roi.get('contours')
    if not isinstance(lines,list) or len(lines)>256:raise ValueError('识别区域轮廓无效')
    total=0
    for line in lines:
        points=np.asarray(line,float);total+=len(points)
        if points.ndim!=2 or points.shape[1]!=2 or not np.isfinite(points).all() or total>20000:raise ValueError('识别区域轮廓无效或过大')
    if not np.isfinite([roi['cx'],roi['cy']]).all():raise ValueError('识别区域中心无效')
    return roi


def validate_region_spec(spec):
    validate_bounds(spec['bounds'])
    if spec.get('method') not in ('texture','dark','bright','fizeau'):raise ValueError('未知区域识别方式')
    if not np.isfinite([spec['inset_mm'],spec.get('sensitivity',1)]).all() or spec['inset_mm']<0 or not .25<=spec.get('sensitivity',1)<=3:raise ValueError('区域识别参数无效')
    return spec


def region_point_mask(x,y,roi,cancel=None,deadline=None,progress=None):
    a=np.linalg.inv(np.asarray(roi['pixel_to_xy'],float));m=unpack_mask(tuple(roi['mask_shape']),roi['mask_bits']);out=np.zeros(len(x),bool)
    for start in range(0,len(x),250_000):
        _check(cancel,deadline,'映射区域内有效高度点')
        end=min(len(x),start+250_000);xx=x[start:end];yy=y[start:end]
        if progress:progress(98,f'映射源有效高度点 {end:,}/{len(x):,}')
        c=a[0,0]*xx+a[0,1]*yy+a[0,2];r=a[1,0]*xx+a[1,1]*yy+a[1,2]
        valid=np.isfinite(c)&np.isfinite(r)&(c>=-.5)&(r>=-.5)&(c<m.shape[1]-.5)&(r<m.shape[0]-.5)
        ids=np.flatnonzero(valid);out[start+ids]=m[np.floor(r[ids]+.5).astype(int),np.floor(c[ids]+.5).astype(int)]
    return out


def outlines(mask,a):
    import contourpy
    # Bound UI rendering/JSON size; computational mask remains exact.
    lines=contourpy.contour_generator(z=mask.astype(np.float32),line_type='Separate').lines(.5)
    result=[];budget=18000
    for line in sorted(lines,key=len,reverse=True)[:256]:
        if budget<4:break
        line=line[::max(1,int(np.ceil(len(line)/min(budget,2000))))]
        p=line@a[:2,:2].T+a[:2,2];result.append(p.tolist());budget-=len(line)
    return result


def _fizeau_texture(g, domain, sensitivity, tick):
    """Weak multidirectional detail survives where a single fringe direction does not."""
    score = np.zeros_like(g, dtype=np.float32)
    for step, sigma in enumerate((.65, 1.45)):
        tick(31 + 6 * step, '菲索弱纹理：抑制定向条纹')
        smooth = ndi.gaussian_filter(g, sigma)
        dx = ndi.sobel(smooth, axis=1) / 8
        dy = ndi.sobel(smooth, axis=0) / 8
        width = 7 + step * 6
        xx = ndi.uniform_filter(dx * dx, width)
        yy = ndi.uniform_filter(dy * dy, width)
        xy = ndi.uniform_filter(dx * dy, width)
        # Smaller eigenvalue of the local structure tensor.
        minor = np.maximum(0., (xx + yy - np.hypot(xx - yy, 2 * xy)) * .5)
        np.maximum(score, np.sqrt(minor) * sigma, out=score)
        del smooth, dx, dy, xx, yy, xy, minor
    border = ndi.binary_erosion(domain, iterations=7) & ~ndi.binary_erosion(domain, iterations=12)
    if not border.any():
        raise ValueError('菲索搜索框过小，请在目标周围留出背景')
    background = score[border]
    base = float(np.median(background))
    noise = float(np.median(np.abs(background - base))) * 1.4826
    floor = base + max(.12, 4 * noise) / sensitivity
    if np.percentile(score[domain], 99.5) <= floor:
        raise ValueError('菲索纹理与背景差异不足，请调整搜索框或切换明暗识别')
    threshold = max(floor, otsu(score[domain]) / sensitivity)
    return ndi.binary_opening((score > threshold) & domain, iterations=1)


def detect_region(image,extent,frame,spec,*,cancel=None,progress=None,deadline=None):
    validate_region_spec(spec)
    g,domain,a=crop_patch(image,extent,frame,spec["bounds"],cancel,deadline,margin=14 if spec["method"]=="fizeau" else 3)
    def tick(v,s):
        _check(cancel,deadline,s)
        if progress:progress(v,s)
    tick(28,'抑制缓变亮度，提取局部区域特征')
    mode=spec['method'];sensitivity=spec.get('sensitivity',1.)
    if mode=='fizeau':
        selected=_fizeau_texture(g,domain,sensitivity,tick)
    elif mode=='texture':
        feature=ndi.uniform_filter(np.abs(g-ndi.gaussian_filter(g,2.)),size=9)
        if np.percentile(feature[domain],95)<1.2:raise ValueError('局部纹理不足；可改用明暗区域，或重新框选')
        selected=feature>otsu(feature[domain])/sensitivity
    else:
        smooth=ndi.gaussian_filter(g,.7);threshold=otsu(smooth[domain])
        selected=smooth<threshold*sensitivity if mode=='dark' else smooth>threshold/sensitivity
    selected &= domain
    tick(45,'筛选连通区域与实际边界')
    selected=ndi.binary_closing(selected,iterations=5 if mode=='fizeau' and sensitivity>1 else 3)&domain
    labels,count=ndi.label(selected)
    areas=np.bincount(labels.ravel());areas[0]=0
    if count<1 or areas.max()<32:raise ValueError('未识别到稳定区域，请调整框选或识别方式')
    order=np.argsort(areas)[::-1];largest=areas[order[0]]
    if len(order)>1 and areas[order[1]]>.55*largest:raise ValueError('搜索框内存在多个相近区域，请每次粗框一个区域')
    outer=ndi.binary_fill_holes(labels==order[0])
    border=domain&~ndi.binary_erosion(domain,iterations=2)
    if np.any(outer&border):raise ValueError('目标接触搜索框边界，请扩大框选范围后重试')
    pitch=np.linalg.norm(a[:2,:2],axis=0)
    inset=float(spec['inset_mm'])
    if inset:
        distance=ndi.distance_transform_edt(outer,sampling=(pitch[1],pitch[0]));outer &= distance>inset
    tick(62,'处理孔洞与边缘内缩')
    mask=outer.copy();holes=0
    if spec.get('exclude_holes',False):
        darkness=ndi.gaussian_filter(g,3)-g
        threshold=max(6.,float(np.percentile(darkness[domain],92)))
        candidates=(darkness>threshold)&outer
        hl,n=ndi.label(candidates);slices=ndi.find_objects(hl)
        for i,sl in enumerate(slices,1):
            if i%256==0:tick(66,'按尺寸和形状筛选可分辨孔洞')
            if sl is None:continue
            h,w=sl[0].stop-sl[0].start,sl[1].stop-sl[1].start
            local=hl[sl]==i;area=int(local.sum())
            if min(h,w)>=2 and max(h,w)<=32 and .55<h/w<1.8 and .35<area/(h*w)<.95:
                local=ndi.binary_dilation(local,iterations=1);mask[sl]&=~local;holes+=1
    if mask.sum()<16:raise ValueError('内缩或孔洞排除后区域为空，请减小内缩量')
    tick(80,'构建物理坐标 ROI 与轮廓预览')
    rr,cc=np.nonzero(mask);cx,cy=(a@np.array([cc.mean(),rr.mean(),1.]))[:2]
    result=dict(type='optical_region',view='XY',cx=float(cx),cy=float(cy),recognition=dict(spec),contours=outlines(mask,a),recognition_summary=dict(pixels=int(mask.sum()),holes=holes,pitch_mm=pitch.tolist(),area_mm2=float(mask.sum()*abs(np.linalg.det(a[:2,:2])))),**pack_mask(mask,a))
    tick(98,'区域预览就绪，等待确认写入 ROI')
    return result


def detect_circle(image,extent,frame,bounds,*,cancel=None,deadline=None):
    g,domain,a=crop_patch(image,extent,frame,bounds,cancel,deadline)
    if g.size>2_000_000:raise ValueError('Mark 搜索超过 200 万像素，请缩小到单个圆孔附近')
    smooth=ndi.gaussian_filter(g,.65)
    dark=(smooth<otsu(smooth[domain]))&domain
    dark=ndi.binary_fill_holes(dark);labels,n=ndi.label(dark);objects=ndi.find_objects(labels)
    if n>5000:raise ValueError('Mark 搜索范围含过多暗色特征，请缩小到单个孔')
    examined=0
    candidates=[];centre=np.array([(g.shape[1]-1)/2,(g.shape[0]-1)/2]);scale=max(g.shape)
    for i,sl in enumerate(objects,1):
        _check(cancel,deadline,'筛选圆孔候选与完整边缘')
        if sl is None:continue
        h,w=sl[0].stop-sl[0].start,sl[1].stop-sl[1].start
        if min(h,w)<5 or max(h,w)>.85*min(g.shape) or not .5<h/w<2:continue
        mask=labels[sl]==i;area=mask.sum()
        if not .45<area/(h*w)<.95:continue
        examined+=1
        if examined>48:raise ValueError('圆孔候选过多，请缩小 Mark 搜索框')
        global_mask=labels==i
        if np.any(global_mask&(domain&~ndi.binary_erosion(domain,iterations=2))):continue
        edge=global_mask&~ndi.binary_erosion(global_mask)
        rr,cc=np.nonzero(edge)
        # Subpixel isophote: locate the local bright/dark transition along
        # the outward radial normal. Reject invalid or incomplete circles.
        pc=np.array([cc.mean(),rr.mean()]);vectors=np.column_stack([cc,rr])-pc
        vectors/=np.maximum(np.linalg.norm(vectors,axis=1)[:,None],1e-9)
        offsets=np.linspace(-1.5,1.5,13)
        samples=ndi.map_coordinates(smooth,[rr[:,None]+vectors[:,1,None]*offsets,cc[:,None]+vectors[:,0,None]*offsets],order=1,mode='nearest')
        gradient=np.gradient(samples,offsets,axis=1)
        maxima=gradient.argmax(axis=1);sub=offsets[maxima]
        points=np.column_stack([cc,rr])+vectors*sub[:,None]
        physical=points@a[:2,:2].T+a[:2,2]
        guess=physical.mean(axis=0);r0=np.median(np.linalg.norm(physical-guess,axis=1))
        fit=least_squares(lambda p:np.linalg.norm(physical-p[:2],axis=1)-p[2],[*guess,r0],loss='soft_l1',f_scale=max(r0*.02,1e-9),max_nfev=80)
        cx,cy,r=fit.x;res=np.linalg.norm(physical-fit.x[:2],axis=1)-r;rms=float(np.sqrt(np.mean(res**2)))
        angles=np.mod(np.arctan2(physical[:,1]-cy,physical[:,0]-cx),2*np.pi)
        coverage=len(np.unique(np.floor(angles/(2*np.pi)*16).astype(int)))/16
        if r<=0 or rms/r>.1 or coverage<.875:continue
        contrast=float(np.median(g[ndi.binary_dilation(global_mask,iterations=3)&~global_mask&domain])-np.median(g[global_mask]))
        if contrast<8:continue
        score=(1-rms/r)*min(1.,contrast/40)/(1+4*np.linalg.norm(pc-centre)/scale)
        candidates.append((score,dict(cx=float(cx),cy=float(cy),radius=float(r),rms_mm=rms,pv_mm=float(np.ptp(res)),coverage=coverage,edge_points=len(points),contrast=contrast,pitch_mm=np.linalg.norm(a[:2,:2],axis=0).tolist())))
    candidates.sort(key=lambda c:c[0],reverse=True)
    if not candidates:raise ValueError('未找到完整且对比度足够的圆孔，请缩小搜索范围或更换光学图')
    if len(candidates)>1 and candidates[1][0]>.9*candidates[0][0]:raise ValueError('存在多个相近圆孔，请分别框选南、北 Mark')
    return candidates[0][1]


def solve_marks(north,south,*,origin='mid',zero=True,rotate=True):
    if origin not in ('mid','north','south') or not (zero or rotate):raise ValueError('请选择置零或 Rz 校正，并指定有效原点')
    n=np.array([north['cx'],north['cy']]);s=np.array([south['cx'],south['cy']]);v=n-s;distance=float(np.linalg.norm(v))
    pitch=max(north['pitch_mm']+south['pitch_mm'])
    if distance<max(10*pitch,2*(north['radius']+south['radius'])):raise ValueError('双 Mark 距离过近或孔位重合，不能可靠定向')
    centre=((n+s)/2 if origin=='mid' else (n if origin=='north' else s)) if zero else np.zeros(2)
    angle=float(np.degrees(np.arctan2(v[0],v[1]))) if rotate else 0.
    return dict(angle=angle,cx=float(centre[0]),cy=float(centre[1]),zero=bool(zero),distance_mm=distance,north=north,south=south)


def encode_mark(config):
    data=json.dumps(config,ensure_ascii=True,separators=(',',':'),allow_nan=False).encode()
    if len(data)>20000:raise ValueError('Mark 建系参数过大')
    return 'MARK2D('+base64.urlsafe_b64encode(data).decode()+')'


def decode_mark(action):
    if not isinstance(action,str) or not action.startswith('MARK2D(') or not action.endswith(')') or len(action)>30000:raise ValueError('无效双 Mark 变换')
    d=json.loads(base64.b64decode(action[7:-1],altchars=b'-_',validate=True))
    for key in ('north','south'):validate_bounds(d['searches'][key])
    s=d['solution']
    if not np.isfinite([s['angle'],s['cx'],s['cy']]).all() or abs(s['angle'])>180 or type(s['zero']) is not bool:raise ValueError('Mark 建系参数无效')
    if d['origin'] not in ('mid','north','south') or type(d['zero']) is not bool or type(d['rotate']) is not bool:raise ValueError('Mark 建系规则无效')
    if type(d.get('searches')) is not dict:raise ValueError('双 Mark 搜索规则无效')
    for key in ('north','south'):
        circle=s[key]
        values=[circle[k] for k in ('cx','cy','radius','rms_mm')] + list(circle['pitch_mm'])
        if len(circle['pitch_mm'])!=2 or not np.isfinite(values).all() or min(circle['radius'],*circle['pitch_mm'])<=0 or circle['rms_mm']<0:raise ValueError('Mark 孔心或质量参数无效')
    expected=solve_marks(s['north'],s['south'],origin=d['origin'],zero=d['zero'],rotate=d['rotate'])
    if s['zero']!=d['zero'] or not np.allclose([s[k] for k in ('angle','cx','cy','distance_mm')],[expected[k] for k in ('angle','cx','cy','distance_mm')],atol=1e-9,rtol=1e-9):raise ValueError('双 Mark 解算结果与建系规则不一致')
    return d


def mark_matrix(solution):
    rad=np.deg2rad(solution['angle']);c,s=np.cos(rad),np.sin(rad);r=np.array([[c,-s],[s,c]])
    centre=np.array([solution['cx'],solution['cy']]);a=np.eye(3);a[:2,:2]=r;a[:2,2]=(-r@centre if solution['zero'] else centre-r@centre)
    return a


def recognize_job(kind,overlay,frame,definitions,*,progress=None):
    """Spawn-safe entry: only optical pixels/parameters cross the boundary."""
    deadline=time.monotonic()+75
    if progress:progress(4,'读取当前文件原始光学像素')
    with native_image(overlay,deadline=deadline) as image:
        if kind=='marks':
            if progress:progress(20,'提取北 Mark 完整边界并评估拟合质量')
            n=detect_circle(image,overlay.base_extent,frame,definitions['searches']['north'],deadline=deadline)
            if progress:progress(55,'提取南 Mark 完整边界并评估拟合质量')
            s=detect_circle(image,overlay.base_extent,frame,definitions['searches']['south'],deadline=deadline)
            solution=solve_marks(n,s,origin=definitions['origin'],zero=definitions['zero'],rotate=definitions['rotate'])
            if progress:progress(98,'双 Mark 孔距、原点与 Rz 预览就绪')
            return dict(definitions,solution=solution)
        results=[]
        for i,spec in enumerate(definitions):
            def report(value,message):
                if progress:progress(10+int(85*(i+value/100)/len(definitions)),f'区域 {i+1}/{len(definitions)}：'+message)
            results.append(detect_region(image,overlay.base_extent,frame,spec,deadline=deadline,progress=report))
        return results


def isolated_recognition(kind,overlay,frame,definitions,*,progress=None,cancel=None,timeout=75):
    from .workers import run_in_subprocess
    return run_in_subprocess(recognize_job,args=(kind,overlay,frame,definitions),timeout_s=timeout,
                             cancel_event=cancel,progress=progress,child_progress=True,stage='光学区域识别' if kind!='marks' else '双 Mark 定位')
