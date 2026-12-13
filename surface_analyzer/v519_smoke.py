"""Frozen release acceptance: native DATX, anomalous TIFF and built-in fitting."""
import json
import os
import struct
import tempfile
from pathlib import Path


def run(output=None):
    os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
    import h5py
    import numpy as np
    from PyQt6.QtCore import QSettings
    from PyQt6.QtWidgets import QApplication
    from .app import SurfaceAnalyzerPro
    from .generic_fit import self_check
    from .image_decoding import decode_image
    from .version import APP_VERSION,SOURCE_COMMIT
    from .optical_smoke import run as check_optical
    app=QApplication.instance() or QApplication([])
    report=dict(ok=False,version=APP_VERSION,source_commit=SOURCE_COMMIT)
    window=None
    try:
        with tempfile.TemporaryDirectory(prefix='surface-v519-') as tmp:
            root=Path(tmp)
            assert check_optical(str(root/'optical.json'))==0
            report['optical']=json.loads((root/'optical.json').read_text(encoding='utf-8'))
            file=root/'native.datx'
            h,w=20,30
            z=np.arange(h*w,dtype=float).reshape(h,w)/100
            sentinel=np.finfo(float).max
            z[0,:]=sentinel
            with h5py.File(file,'w') as f:
                attrs=f.create_group('/Attributes/test')
                dtype=np.dtype([('Converter',[('BaseUnit','S10')]),('Value','f8')])
                attrs.attrs['Data Context.Lateral Resolution']=np.array([((b'Meters',),2.52972434e-5)],dtype=dtype)
                coords=np.array([(0,0,w,h)],dtype=[('RowStart','i4'),('ColumnStart','i4'),('Width','i4'),('Height','i4')])
                surface=f.create_dataset('/Data/Surface/test',data=z)
                surface.attrs['Coordinates']=coords
                for key,val in {'Unit':'Fringes','No Data':sentinel,'Wavelength':6.328e-7,'Interferometric Scale Factor':.5,'Obliquity Factor':1,'Group Number':1}.items():surface.attrs[key]=val
                image=f.create_dataset('/Data/Intensity/test',data=np.arange(h*w,dtype=np.int32).reshape(h,w))
                image.attrs['Coordinates']=coords
                for key,val in {'Unit':'Counts','No Data':2147483647,'Group Number':1}.items():image.attrs[key]=val
            window=SurfaceAnalyzerPro(settings=QSettings(str(root/'app.ini'),QSettings.Format.IniFormat))
            window.auto_sample_large_text=False
            assert window._is_supported_drop_file(str(file))
            assert window.load_path(file)
            assert window.import_info['builtin_instrument']=='fizeau_datx'
            np.testing.assert_allclose(window.df_raw.Z,z[1:].ravel()*.0003164)
            assert window.optical_overlay is not None
            report['datx_native_and_units']=True
            data=np.arange(12*16*3,dtype=np.uint8).reshape(12,16,3)
            raw=data.tobytes();ifd=8+len(raw);n=11;bits=ifd+2+n*12+4
            tags=[(256,4,1,16),(257,4,1,12),(258,3,3,bits),(259,3,1,1),(262,3,1,2),
                (273,4,1,8),(277,3,1,3),(278,4,1,12),(279,4,1,len(raw)),(284,3,1,1),(339,3,1,3)]
            content=struct.pack('<2sHI',b'II',42,ifd)+raw+struct.pack('<H',n)
            content+=b''.join(struct.pack('<HHII',*tag) for tag in tags)+struct.pack('<I3H',0,8,8,8)
            tiff=root/'stack.tif';tiff.write_bytes(content)
            decoded,note=decode_image(tiff)
            np.testing.assert_array_equal(np.asarray(decoded),data)
            assert tiff.read_bytes()==content and 'SampleFormat' in note
            report['stack_rgb8_compatibility']=True
            descriptors=[d for d in window.module_descriptors if d['key']=='generic-plane-fit']
            assert len(descriptors)==1 and descriptors[0]['builtin']
            result=self_check();assert result['ok']
            report['builtin_generic_fit']=result
            window.show();app.processEvents()
            assert not window.canvas.dock_host.isWindow()
            for view in ('3D','XY','XZ','YZ'):
                window.canvas.set_focused_view(view);app.processEvents()
                assert window.canvas._docks[view].isVisible()
            window.canvas.set_focused_view(None)
            window.canvas.float_view('XZ');assert window.canvas._docks['XZ'].isFloating()
            window.canvas.reset_layout();app.processEvents()
            assert all(not d.isFloating() and d.isVisible() for d in window.canvas._docks.values())
            target=window.canvas._docks['XY']
            for zone in ('left','right','top','bottom','center'):
                window.canvas.dock_drag.dock_at('XZ','XY',zone)
                app.processEvents()
                assert not window.canvas._docks['XZ'].isFloating()
                window.canvas.reset_layout();app.processEvents()
            assert window.btn_optical.text()=='显示 ▾'
            assert window.canvas.xy_mode.parentWidget() is window.optical_bar
            # Reproduce the dangerous old/new index transition inside the frozen EXE.
            window.cb_surface_display.setCurrentIndex(window.cb_surface_display.findData('residual_1'))
            window.active_idx=np.arange(len(window.df_raw)-25,len(window.df_raw))
            gx,gy=np.meshgrid(np.arange(5.),np.arange(4.))
            window.load_memory_result(gx.ravel(),gy.ravel(),(.001*gx+.002*gy).ravel(),name='frozen gap result')
            assert len(window.active_idx)==20 and window.active_idx.max()<20
            report.update(ok=True,dock_focus_float_restore=True,guided_dock_five_zones=True,
                          unified_display=True,memory_result_signal_transaction=True)
    except Exception as exc:
        report['error']=str(exc)
    finally:
        if window is not None:
            from PyQt6.QtCore import QCoreApplication,QEvent
            window.xy_raster.executor.shutdown(wait=True,cancel_futures=True)
            window.close();window.deleteLater()
            QCoreApplication.sendPostedEvents(None,QEvent.Type.DeferredDelete)
            app.processEvents()
    if output:
        p=Path(output);p.parent.mkdir(parents=True,exist_ok=True)
        p.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False))
    return 0 if report['ok'] else 1
