"""Strict image decoding and narrowly scoped SensoVIEW TIFF compatibility."""
import struct
import zlib
from pathlib import Path

import numpy as np
from PIL import Image
from .workers import check_task_control

MAX_PIXELS = 64_000_000


def _validated_png(path, cancel_event):
    """Check complete chunks/CRC before a different decoder may accept a PNG."""
    with open(path, 'rb') as stream:
        if stream.read(8) != b'\x89PNG\r\n\x1a\n':
            raise ValueError('PNG 文件签名无效')
        first = True
        idat = False
        while True:
            check_task_control(cancel_event, stage='校验 PNG 完整性')
            header = stream.read(8)
            if len(header) != 8:
                raise ValueError('PNG 缺少完整 IEND，不能作为可靠底图')
            length, kind = struct.unpack('>I4s', header)
            if first and kind != b'IHDR':
                raise ValueError('PNG 缺少首个 IHDR')
            first = False
            if length > 256*1024*1024:
                raise ValueError('PNG 数据块过大')
            crc = zlib.crc32(kind)
            remaining = length
            while remaining:
                check_task_control(cancel_event, stage='校验 PNG 数据块')
                block = stream.read(min(1024*1024, remaining))
                if not block:
                    raise ValueError('PNG 数据块截断')
                remaining -= len(block)
                crc = zlib.crc32(block, crc)
            stored = stream.read(4)
            if len(stored) != 4 or struct.unpack('>I', stored)[0] != crc & 0xffffffff:
                raise ValueError('PNG 数据块 CRC 校验失败')
            idat |= kind == b'IDAT'
            if kind == b'IEND':
                if length or not idat or stream.read(1):
                    raise ValueError('PNG 结束块或尾部数据无效')
                return


def _tiff(path, cancel_event):
    import tifffile
    with tifffile.TiffFile(path) as file:
        if len(file.pages) != 1:
            raise ValueError('请选择单帧 TIFF；不自动合成相移帧')
        page = file.pages[0]
        w, h = int(page.imagewidth), int(page.imagelength)
        if min(w,h) < 1 or w*h > MAX_PIXELS:
            raise ValueError('TIFF 尺寸超过限制')
        def tag(name, default=None):
            value = page.tags.get(name)
            return value.value if value is not None else default
        bits = np.atleast_1d(tag('BitsPerSample'))
        sample = np.atleast_1d(tag('SampleFormat', 1))
        malformed_rgb = (np.all(bits == 8) and np.all(sample == 3)
                         and int(tag('SamplesPerPixel',1)) == 3
                         and int(tag('PhotometricInterpretation',0)) == 2
                         and int(tag('Compression',1)) == 1
                         and int(tag('PlanarConfiguration',1)) == 1)
        if malformed_rgb:
            if file.is_bigtiff:
                raise ValueError('异常标签兼容路径仅支持已验证的 Classic TIFF')
            if int(tag('Orientation',1)) != 1:
                raise ValueError('异常标签 RGB TIFF 的方向编码尚未支持')
            offsets = tuple(map(int, page.dataoffsets))
            counts = tuple(map(int, page.databytecounts))
            rows = int(tag('RowsPerStrip', h))
            if rows <= 0 or len(offsets) != (h+rows-1)//rows or len(offsets) != len(counts):
                raise ValueError('TIFF 分条布局与高度不一致')
            size = Path(path).stat().st_size
            intervals = []
            for i,(offset,count) in enumerate(zip(offsets,counts)):
                expected = min(rows,h-i*rows)*w*3
                if offset < 8 or count != expected or offset+count > size:
                    raise ValueError('TIFF 分条字节数或文件边界无效')
                intervals.append((offset,offset+count))
            ordered = sorted(intervals)
            if any(a[1] > b[0] for a,b in zip(ordered,ordered[1:])):
                raise ValueError('TIFF 像素条重叠')
            # The IFD and external tag storage must not overlap pixel strips.
            metadata = [(int(page.offset), int(page.offset)+2+len(page.tags)*12+4)]
            for item in page.tags.values():
                if item.valuebytecount > 4:
                    metadata.append((int(item.valueoffset),int(item.valueoffset)+int(item.valuebytecount)))
            if any(start < b and end > a for start,end in intervals for a,b in metadata):
                raise ValueError('TIFF 像素与目录元数据重叠')
            data = np.empty((h,w,3),dtype=np.uint8)
            with open(path,'rb') as stream:
                for i,(offset,count) in enumerate(zip(offsets,counts)):
                    check_task_control(cancel_event,stage='兼容读取 Stack RGB 分条')
                    stream.seek(offset)
                    block=stream.read(count)
                    if len(block)!=count:
                        raise ValueError('TIFF 读取期间截断')
                    nrows=min(rows,h-i*rows)
                    data[i*rows:i*rows+nrows]=np.frombuffer(block,dtype=np.uint8).reshape(nrows,w,3)
            return Image.fromarray(data), '已验证 RGB8 分条；兼容异常 SampleFormat=3 标签'
        if page.dtype is None:
            raise ValueError('TIFF 数据类型未识别')
        check_task_control(cancel_event,stage='备用 TIFF 解码')
        array=page.asarray()
        if array.ndim not in (2,3) or (array.ndim==3 and array.shape[2] not in (3,4)):
            raise ValueError('TIFF 图像通道布局未支持')
        return Image.fromarray(array), '备用 TIFF 解码器'


def decode_image(path, cancel_event=None):
    """Return fully decoded PIL image and provenance; never edit source files."""
    check_task_control(cancel_event,stage='识别光学图片')
    try:
        with Image.open(path) as original:
            if original.width*original.height > MAX_PIXELS:
                raise ValueError('光学图超过 6400 万像素')
            if getattr(original,'n_frames',1) != 1:
                raise ValueError('请选择单帧图像')
            original.load()
            return original.copy(), 'Pillow 完整解码'
    except (OSError, SyntaxError) as first:
        with open(path,'rb') as stream:
            signature=stream.read(8)
        if signature[:4] in (b'II*\0',b'MM\0*',b'II+\0',b'MM\0+'):
            return _tiff(path,cancel_event)
        if signature==b'\x89PNG\r\n\x1a\n':
            _validated_png(path,cancel_event)
            from PyQt6.QtGui import QImageReader, QImage
            reader=QImageReader(str(path));reader.setAutoTransform(False)
            size=reader.size()
            if size.width()<1 or size.height()<1 or size.width()*size.height()>MAX_PIXELS:
                raise ValueError('PNG 尺寸无效或超过限制')
            image=reader.read()
            if image.isNull() or image.width()!=size.width() or image.height()!=size.height():
                raise ValueError('PNG 备用解码失败：'+reader.errorString()) from first
            image=image.convertToFormat(QImage.Format.Format_RGBA8888)
            bits=image.constBits();bits.setsize(image.sizeInBytes())
            rows=np.frombuffer(bits,dtype=np.uint8).reshape(image.height(),image.bytesPerLine())
            array=rows[:,:image.width()*4].reshape(image.height(),image.width(),4).copy()
            return Image.fromarray(array), 'PNG CRC 完整校验后使用 Qt 解码'
        raise ValueError('无法识别光学图片：'+str(first)) from first
