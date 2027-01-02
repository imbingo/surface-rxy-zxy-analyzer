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


def load(path,limit,mode="legacy"):
    reader=DataIOMixin()
    reader.import_info={}
    reader.matrix_mode=mode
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
    frame,info=load(path,100000,"auto")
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

def test_full_session(tmp_path,monkeypatch):
    from surface_analyzer import matrix_source
    from surface_analyzer.app import SurfaceAnalyzerPro
    from PyQt6.QtCore import QSettings
    from PyQt6.QtWidgets import QApplication,QMessageBox
    from PyQt6.QtTest import QTest
    import time
    app=QApplication.instance() or QApplication([])
    monkeypatch.setattr(matrix_source,'MAX_EXPAND',5000)
    path=tmp_path/'full.plux'
    make(path,100,100)
    errors=[]
    def error(*args,**kwargs):
        errors.append(str(args[1:]))
        return QMessageBox.StandardButton.Ok
    for name in ['warning','critical','information']:
        monkeypatch.setattr(QMessageBox,name,error)
    host=SurfaceAnalyzerPro(settings=QSettings(str(tmp_path/'a.ini'),QSettings.Format.IniFormat))
    host.show()
    def wait(ok):
        end=time.monotonic()+20
        while not ok() and time.monotonic()<end and not errors:
            QTest.qWait(40)
        assert ok(), (errors,host._file_workspace_import_error,host.statusBar().currentMessage())
    assert host.open_workspace_file(path)
    wait(lambda:host.matrix_panel and host.matrix_panel.image is not None and host._task_thread is None)
    panel=host.matrix_panel
    assert host.lbl_eqn.text().startswith('Z =')
    host.cb_filter.setCurrentIndex(1)
    assert host.cb_filter.currentIndex()==0
    host.add_flipx()
    host.undo_transform()
    assert not host.transform_pipeline
    host.save_file()
    assert '全量矩阵' in host.statusBar().currentMessage()
    assert host.import_info['source_format']=='Sensofar PLUX'
    assert host.import_info['format_extension_layer']=='LAYER_0'
    assert host.import_info['metadata']['IMAGE_SIZE_X']=='100'
    assert panel.result['n']==9999 and host.df_raw is None
    assert host.lbl_rms.text()!='--'
    assert host.last_metrics['ttv']==pytest.approx(197.)
    with pytest.raises(ValueError,match='全量矩阵'):
        host._current_gap_record()
    assert host.export_report_image() is None
    panel.angle.setValue(37)
    panel.reset()
    wait(lambda:panel.result and host._task_thread is None)
    assert panel.result['n']==9999
    panel.roi=(-.06,.13,.12,.31)
    panel.begin()
    wait(lambda:panel.result and host._task_thread is None)
    initial=panel.result['n']
    old=panel.roi
    panel.zero_current()
    wait(lambda:panel.result and host._task_thread is None)
    assert panel.result['n']==initial and panel.roi is not None
    l,r,b,t=panel.result['valid_bounds']
    assert abs(l+r)+abs(b+t)<1e-10
    assert panel.view_state()['version']==2
    host.undo_processing()
    wait(lambda:panel.result and host._task_thread is None)
    assert panel.roi==old
    host.redo_processing()
    wait(lambda:panel.result and host._task_thread is None)
    assert panel.pipeline[-1].startswith('SHIFT(')
    panel.roi=(1000.,1100.,1000.,1100.)
    panel.begin()
    wait(lambda:'有效点' in panel.summary.text() and host._task_thread is None)
    assert host.last_metrics is None and host.lbl_rms.text()=='--'
    other=tmp_path/'small.plux'
    make(other,30,30)
    assert host.open_workspace_file(other)
    wait(lambda:host.matrix_panel is None and host._task_thread is None)
    assert len(host.df_raw)==899
    host.close()


def test_auto_plux_cutoff_and_explicit_full(tmp_path, monkeypatch):
    path = tmp_path / 'auto.plux'
    make(path, 100, 30)
    monkeypatch.setattr(plux, 'AUTO_SAMPLE_CELLS', 3000)
    assert len(load(path, 100, 'auto')[0]) == 2999
    monkeypatch.setattr(plux, 'AUTO_SAMPLE_CELLS', 2999)
    frame, info = load(path, 100, 'auto')
    assert info['sampled'] and len(frame) <= 100
    assert len(load(path, 100, 'full')[0]) == 2999
    make(path, 100, 30, sparse=True)
    frame, info = load(path, 100, 'auto')
    assert not info['sampled'] and len(frame) == 59


def test_rotated_matrix_shift_edges():
    from surface_analyzer.native_plane import NativeMatrixSource
    from surface_analyzer.pose_operations import shift_action
    drops = []
    for i in range(500):
        base = 1000 + i*.137
        src = NativeMatrixSource(np.ones((11,11),np.float32),.37,.41,origin=(base,base))
        pipeline = [f'RZ({13.7+i*.1:.3f},500,500)']
        roi = src.measure(pipeline,None,lambda *_:None)['valid_bounds']
        before = src.measure(pipeline,roi,lambda *_:None)
        l,r,b,t = before['valid_bounds']
        dx,dy = -(l/2+r/2),-(b/2+t/2)
        translated = tuple(a+d for a,d in zip(roi,(dx,dx,dy,dy)))
        after = src.measure(pipeline+[shift_action(dx,dy)],translated,lambda *_:None)
        if before['n']!=121 or after['n']!=121:
            drops.append(i)
    assert len(drops)==0
