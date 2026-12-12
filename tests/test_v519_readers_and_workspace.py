"""Release regressions for real instrument metadata and import transactions."""
import struct
import threading
import time
from pathlib import Path
import h5py
import numpy as np
import pytest
from PIL import Image
from PyQt6.QtCore import QSettings
from PyQt6.QtWidgets import QApplication
from surface_analyzer.app import SurfaceAnalyzerPro
from surface_analyzer.format_extensions import ReadContext
from surface_analyzer.image_decoding import decode_image
from surface_analyzer.readers import datx
from surface_analyzer.workers import TaskCancelled


def make_datx(path):
    shape=(20,30)
    values=np.arange(600,dtype=float).reshape(shape)/100
    sentinel=np.finfo(float).max
    values[0,:]=sentinel
    with h5py.File(path,'w') as f:
        attrs=f.create_group('/Attributes/test')
        converter=np.dtype([('BaseUnit','S10')])
        calibration=np.dtype([('Converter',converter),('Value','f8')])
        attrs.attrs['Data Context.Lateral Resolution']=np.array([((b'Meters',),2.52972434e-5)],dtype=calibration)
        coordinates=np.array([(3,2,30,20)],dtype=[('RowStart','i4'),('ColumnStart','i4'),('Width','i4'),('Height','i4')])
        d=f.create_dataset('/Data/Surface/random-id',data=values)
        for k,v in {'Unit':'Fringes','No Data':sentinel,'Wavelength':6.328e-7,
            'Interferometric Scale Factor':.5,'Obliquity Factor':1.,'Group Number':1}.items():d.attrs[k]=v
        d.attrs['Coordinates']=coordinates
        image=np.arange(600,dtype=np.int32).reshape(shape);image[0,0]=2147483647
        d=f.create_dataset('/Data/Intensity/other-id',data=image)
        d.attrs['Coordinates']=coordinates
        for k,v in {'Unit':'Counts','No Data':2147483647,'Group Number':1}.items():d.attrs[k]=v
        f['/Measurement/Surface']=f['/Data/Surface/random-id']
    return values


def malformed_rgb(path):
    a=np.arange(12*16*3,dtype=np.uint8).reshape(12,16,3)
    pixels=a.tobytes();ifd=8+len(pixels);n=11
    bits_offset=ifd+2+n*12+4
    tags=[(256,4,1,16),(257,4,1,12),(258,3,3,bits_offset),(259,3,1,1),
        (262,3,1,2),(273,4,1,8),(277,3,1,3),(278,4,1,12),
        (279,4,1,len(pixels)),(284,3,1,1),(339,3,1,3)]
    content=struct.pack('<2sHI',b'II',42,ifd)+pixels+struct.pack('<H',n)
    content+=b''.join(struct.pack('<HHII',*tag) for tag in tags)
    content+=struct.pack('<I3H',0,8,8,8)
    path.write_bytes(content)
    return a


def test_datx_physical_units_hardlink_and_independent_origin(tmp_path):
    p=tmp_path/'surface.datx';a=make_datx(p)
    r=datx.read(p,ReadContext())
    expected=a*.0003164;expected[0,:]=np.nan
    np.testing.assert_allclose(r['z'],expected,equal_nan=True)
    assert r['pitch_x_mm']==pytest.approx(.0252972434)
    assert r['origin_xy_mm']==pytest.approx([2*.0252972434,3*.0252972434])
    assert r['optical_image'] is not None
    assert r['optical_image'].max()>200  # No Data did not spoil contrast.
    event=threading.Event();event.set()
    with pytest.raises(TaskCancelled):datx.read(p,ReadContext(cancel_event=event))


def test_datx_conflicting_converter_and_multiple_surfaces_rejected(tmp_path):
    p=tmp_path/'bad.datx';make_datx(p)
    with h5py.File(p,'a') as f:f['/Data/Surface'].create_dataset('another',data=np.zeros((2,2)))
    with pytest.raises(ValueError,match='唯一 Surface'):datx.read(p,ReadContext())


def test_stack_rgb8_float_tag_compatibility_preserves_source(tmp_path):
    p=tmp_path/'stack.tif';expected=malformed_rgb(p);before=p.read_bytes()
    im,note=decode_image(p)
    np.testing.assert_array_equal(np.asarray(im),expected)
    assert 'SampleFormat' in note
    assert p.read_bytes()==before
    # A truncated strip must not be accepted by the compatibility path.
    broken=tmp_path/'broken.tif';broken.write_bytes(before[:-15])
    with pytest.raises((ValueError,OSError,struct.error)):decode_image(broken)


def test_png_fallback_requires_crc_and_complete_pixels(tmp_path,monkeypatch):
    p=tmp_path/'valid.png';Image.new('RGB',(20,15),(12,34,56)).save(p)
    monkeypatch.setattr(Image,'open',lambda *a,**kw: (_ for _ in ()).throw(OSError('simulate Pillow failure')))
    im,note=decode_image(p)
    assert im.size==(20,15) and im.getpixel((0,0))[:3]==(12,34,56)
    assert 'CRC' in note
    p.write_bytes(p.read_bytes()[:-5])
    with pytest.raises(ValueError):decode_image(p)


def wait(app,w):
    deadline=time.monotonic()+30
    while time.monotonic()<deadline:
        app.processEvents()
        if w._task_thread is None and not w._pending_sigma_reanalysis and not getattr(w,'_workspace_append_queue',[]) and not getattr(w,'_workspace_append_inflight',None):
            app.processEvents();return
        time.sleep(.01)
    raise AssertionError('workspace did not finish')


def test_failed_append_does_not_register_path_and_can_retry(tmp_path,monkeypatch):
    app=QApplication.instance() or QApplication([])
    w=SurfaceAnalyzerPro(settings=QSettings(str(tmp_path/'app.ini'),QSettings.Format.IniFormat))
    p=tmp_path/'points.csv';p.write_text('X,Y,Z\n0,0,0\n1,0,0\n0,1,0\n1,1,0\n')
    original=w._read_table
    monkeypatch.setattr(w,'_read_table',lambda *a,**kw: (_ for _ in ()).throw(ValueError('wrong strategy')))
    try:
        w.append_workspace_files([p]);wait(app,w)
        assert not w._workspace_files
        monkeypatch.setattr(w,'_read_table',original)
        w.append_workspace_files([p]);wait(app,w)
        assert [e.path for e in w._workspace_files]==[p]
        assert w.last_metrics is not None
    finally:w.close();app.processEvents()


def test_native_docks_fit_focus_float_and_builtin_module(tmp_path):
    app=QApplication.instance() or QApplication([])
    w=SurfaceAnalyzerPro(settings=QSettings(str(tmp_path/'app.ini'),QSettings.Format.IniFormat))
    try:
        w.resize(1440,900);w.show();app.processEvents()
        assert not w.canvas.dock_host.isWindow()
        assert w.canvas.dock_host.isVisible()
        assert len([m for m in w.module_descriptors if m['key']=='generic-plane-fit'])==1
        assert next(m for m in w.module_descriptors if m['key']=='generic-plane-fit')['builtin']
        for key,d in w.canvas._docks.items():
            assert d.isVisible()
            assert w.canvas.rect().contains(d.mapTo(w.canvas,d.rect().bottomRight()))
        w.canvas.set_view_visible('XZ',False)
        w.canvas.set_focused_view('XY');app.processEvents()
        assert w.canvas._docks['XY'].isVisible() and w.canvas._docks['3D'].isHidden()
        w.canvas.set_focused_view(None)
        assert w.canvas._docks['XZ'].isHidden()
        w.canvas.float_view('YZ');assert w.canvas._docks['YZ'].isFloating()
        w.canvas.reset_layout();app.processEvents()
        assert all(d.isVisible() and not d.isFloating() for d in w.canvas._docks.values())
        for key in ('3D','XZ','YZ'):w.canvas.set_view_visible(key,False)
        w.canvas.float_view('XY');w.canvas._docks['XY'].close();app.processEvents()
        assert w.canvas._docks['XY'].isVisible() and not w.canvas._docks['XY'].isFloating()
    finally:w.close();app.processEvents()


def test_main_close_waits_for_independently_created_vig_scan(tmp_path,monkeypatch):
    from PyQt6.QtTest import QTest
    from surface_analyzer import vig_automation_dialog as vad
    app=QApplication.instance() or QApplication([])
    w=SurfaceAnalyzerPro(settings=QSettings(str(tmp_path/'app.ini'),QSettings.Format.IniFormat))
    w.show()
    entered,release=threading.Event(),threading.Event()
    def scan(*args,**kwargs):
        entered.set()
        release.wait(2)
        return {}
    monkeypatch.setattr(vad,'scan_material_folder',scan)
    # Do not register _vig_automation_dialog: the parent must discover all dialogs.
    dialog=vad.VigAutomationDialog(w)
    dialog.folder=tmp_path
    try:
        dialog.scan_locked(synchronous=False)
        end=time.monotonic()+3
        while not entered.is_set() and time.monotonic()<end:QTest.qWait(10)
        assert entered.is_set()
        dialog.busy=True  # A stale UI flag must not block exit after actual workers finish.
        assert w.close() is False
        assert not w._window_destroyed and w._closing_after_task
        assert dialog._scan_worker.cancel_event.is_set()
        release.set()
        end=time.monotonic()+5
        while not w._window_destroyed and time.monotonic()<end:QTest.qWait(10)
        assert w._window_destroyed
        assert not dialog._scan_retaining_threads
    finally:
        release.set()
        end=time.monotonic()+3
        while dialog._scan_retaining_threads and time.monotonic()<end:QTest.qWait(10)
        w.close();app.processEvents()
