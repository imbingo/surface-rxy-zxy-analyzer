"""Synthetic Sensofar container tests. No instrument data required."""
import os
import zipfile
import numpy as np
import pytest
from surface_analyzer.readers import plux
from surface_analyzer.format_extensions import ReadContext
from surface_analyzer.mixins.data_io import DataIOMixin
from surface_analyzer.image_recognition import native_image
from surface_analyzer.workers import TaskCancelled


def make(path, width, height, sparse=False):
    xml = f"""<ROOT><GENERAL><IMAGE_SIZE_X>{width}</IMAGE_SIZE_X><IMAGE_SIZE_Y>{height}</IMAGE_SIZE_Y>
    <FOV_X>5.52</FOV_X><FOV_Y>6</FOV_Y></GENERAL>
    <LAYER_0><FILENAME_Z>LAYER_0.raw</FILENAME_Z></LAYER_0></ROOT>"""
    with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as archive:
        archive.writestr('index.xml',xml)
        with archive.open('LAYER_0.raw','w') as stream:
            for row in range(height):
                z = np.arange(width,dtype='<f4') + row
                if sparse:
                    z[1:-1] = np.nan
                if row==0:
                    z[0]=np.inf
                stream.write(z.tobytes())
        with archive.open('LAYER_0.stack.raw','w') as stream:
            rgb = np.zeros((width,3),np.uint8)
            rgb[:,0] = np.arange(width)%256
            for row in range(height):
                rgb[:,1] = row%256
                stream.write(rgb.tobytes())


def load(path,limit):
    reader=DataIOMixin()
    reader.import_info={}
    reader.auto_sample_large_text=bool(limit)
    reader.LARGE_TEXT_IMPORT_LIMIT=limit or 100000
    frame=reader._read_builtin_instrument(path,'sensofar_plux')
    return frame,reader.import_info


def test_sparse_full_and_guard(tmp_path,monkeypatch):
    path=tmp_path/'稀疏.plux'
    make(path,100,30,True)
    for limit in [0,60]:
        frame,info=load(path,limit)
        assert len(frame)==59 and not info['sampled']
        assert info['missing_points']==2941
        np.testing.assert_allclose(frame.Z,(frame._matrix_row+frame._matrix_col)*.001)
    assert plux.read(path,ReadContext())['z'].shape==(30,100)
    monkeypatch.setattr(plux,'available_memory',lambda: 1024)
    with pytest.raises(ValueError,match='100 × 30.*MiB'):
        load(path,0)


def test_cancel(tmp_path):
    import threading
    event=threading.Event()
    path=tmp_path/'cancel.plux'
    make(path,30,50)
    def progress(n,msg):
        if n>=45:
            event.set()
    with pytest.raises(TaskCancelled):
        plux.read(path,ReadContext(progress,event),point_limit=100)


@pytest.mark.skipif(not os.getenv('PLUX_LARGE_TEST'),reason='explicit 120 MP integration test')
def test_real_dimensions(tmp_path):
    path=tmp_path/'large.plux'
    w,h=10952,10954
    make(path,w,h)
    frame,info=load(path,100000)
    assert info['source_valid_rows']==w*h-1 and info['missing_points']==1
    assert info['sampled'] and not info['extrema_preserved']
    assert info['source_grid']['shape']==[h,w]
    stride=info['analysis_stride_n']
    assert len(frame)==len(range(0,h,stride))*len(range(0,w,stride))-1 <= 100000
    np.testing.assert_allclose(frame.X,frame._matrix_col*.00552)
    np.testing.assert_allclose(frame.Y,frame._matrix_row*.006)
    np.testing.assert_allclose(frame.Z,(frame._matrix_row+frame._matrix_col)*.001)
    overlay=frame.attrs['optical_overlay']
    assert max(overlay.image.shape)==2048
    with native_image(overlay) as image:
        np.testing.assert_array_equal(image[h-5:h,w-5:w][-1,-1],[(w-1)%256,(h-1)%256,0])
    print('Retained',len(frame),'stride',stride,'preview',overlay.image.shape)

def test_optical_only_failure(tmp_path,monkeypatch):
    path=tmp_path/'opt.plux'
    make(path,50,50)
    def broken(*args):
        raise plux.zlib.error('bad stream')
    monkeypatch.setattr(plux,'preview',broken)
    data=plux.read(path,ReadContext())
    assert '光学层未载入' in data['notes'] and np.isfinite(data['z'][1,1])

def test_slice_guard(tmp_path,monkeypatch):
    from surface_analyzer import image_recognition as ir
    path=tmp_path/'test.plux'
    make(path,50,50)
    frame,_=load(path,1000)
    monkeypatch.setattr(ir,'MAX_PIXELS',2000)
    with native_image(frame.attrs['optical_overlay']) as image:
        assert image[40:20,:].shape==(0,50,3)
        assert image[40:20,40:20].shape==(0,0,3)
        with pytest.raises(IndexError):
            image[::2,:]
        with pytest.raises(IndexError):
            image[:,:,0]

def test_full_session(tmp_path):
    from surface_analyzer.native_view import NativeView,W
    from PyQt6.QtTest import QTest
    import time
    app=W.QApplication.instance() or W.QApplication([])
    path=tmp_path/'full.plux'
    make(path,100,100)
    view=NativeView(None,path)
    view.show()
    def wait():
        end=time.monotonic()+10
        while view.timer.isActive() and time.monotonic()<end:
            QTest.qWait(30)
        assert not view.timer.isActive()
    wait()
    assert view.result['n']==9999 and view.overlay.isEnabled()
    view.overlay.setChecked(True)
    view.angle.setValue(37)
    view.reset()
    wait()
    assert view.result['n']==9999
    view.close()
