"""Packaged acceptance check for built-in image association, isolated from user data."""
import json
import os
import tempfile
import time
import zipfile
from pathlib import Path


def run(output=None):
    os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
    import numpy as np
    from PIL import Image
    from PyQt6.QtCore import QSettings
    from PyQt6.QtWidgets import QApplication
    from .app import SurfaceAnalyzerPro
    from .optical_overlay import load_external_image
    from .version import DISPLAY_VERSION,SOURCE_COMMIT
    application=QApplication.instance() or QApplication([])
    payload=dict(ok=False,version=DISPLAY_VERSION,source_commit=SOURCE_COMMIT)
    window=None
    try:
        with tempfile.TemporaryDirectory(prefix='surface-optical-') as folder:
            root=Path(folder)
            window=SurfaceAnalyzerPro(settings=QSettings(str(root/'settings.ini'),QSettings.Format.IniFormat))
            path=root/'test.plux';h,w=8,10
            z=np.arange(h*w,dtype='<f4').reshape(h,w);z[0]=np.nan
            texture=np.full((h,w,3),180,np.uint8)
            xml=f'<ROOT><GENERAL><IMAGE_SIZE_X>{w}</IMAGE_SIZE_X><IMAGE_SIZE_Y>{h}</IMAGE_SIZE_Y><FOV_X>100</FOV_X><FOV_Y>100</FOV_Y></GENERAL><LAYER_0><FILENAME_Z>LAYER_0.raw</FILENAME_Z></LAYER_0></ROOT>'
            with zipfile.ZipFile(path,'w') as f:
                f.writestr('index.xml',xml);f.writestr('LAYER_0.raw',z.tobytes());f.writestr('LAYER_0.stack.raw',texture.tobytes())
            # Exercise the real drag/drop -> workspace append entry, not only
            # the private reader path; PLUX must not require an old extension.
            from PyQt6.QtCore import QMimeData,QPoint,QPointF,QUrl,Qt
            from PyQt6.QtGui import QDragEnterEvent,QDropEvent
            assert window._is_supported_drop_file(str(path))
            mime=QMimeData();mime.setUrls([QUrl.fromLocalFile(str(path))])
            enter=QDragEnterEvent(QPoint(1,1),Qt.DropAction.CopyAction,mime,Qt.MouseButton.LeftButton,Qt.KeyboardModifier.NoModifier)
            window.dragEnterEvent(enter);assert enter.isAccepted()
            drop=QDropEvent(QPointF(1,1),Qt.DropAction.CopyAction,mime,Qt.MouseButton.LeftButton,Qt.KeyboardModifier.NoModifier)
            window.dropEvent(drop);assert drop.isAccepted()
            deadline=time.monotonic()+45
            while window._task_thread is not None or window._pending_sigma_reanalysis:
                if time.monotonic()>deadline:raise TimeoutError('PLUX public import timed out')
                application.processEvents();time.sleep(.005)
            application.processEvents()
            assert window.optical_overlay is not None and window.last_metrics is not None
            payload['plux_public_drop']=True
            np.testing.assert_allclose(window.df_raw.Z,np.arange(10,80)*.001)
            before=window.active_idx.copy();metrics=dict(window.last_metrics)
            for mode in ('optical','height','overlay'):
                window.optical_mode.setCurrentIndex(window.optical_mode.findData(mode));application.processEvents()
                np.testing.assert_array_equal(before,window.active_idx);assert metrics==window.last_metrics
            image=root/'external.png';Image.fromarray(texture).save(image)
            loaded,size=load_external_image(image);assert size==(w,h)
            asc=root/'test.asc'
            header=['Zygo ASCII Data File - Format 2','0 3 0 0 "test"','0 0 4 3 1 255','1 1 3 2','""','""','""','0 0.5 6.328e-7 0 1 0 0.0001 0','4 3','0 0 0 0','0 0 0 0','0 0 0 0','0 0 0 0','0 0 0 0']
            asc.write_text('\n'.join(header)+'\n#\n'+' '.join(['120']*12)+'\n#\n0 4096 8192 12288 16384 2147483640\n#\n')
            assert window.load_path(asc) and window.optical_overlay is not None
            np.testing.assert_allclose(window.df_raw.Z,np.arange(5)*.5*6.328e-7*1000)
            assert window.import_info['builtin_instrument']=='fizeau_asc'
            assert len(window.df_raw)==5
            payload.update(ok=True,plux=True,asc=True,external_image=True,display_isolated=True)
    except Exception as exc:
        payload['error']=str(exc)
    finally:
        if window is not None:
            from PyQt6.QtCore import QCoreApplication,QEvent
            window.xy_raster.executor.shutdown(wait=True,cancel_futures=True)
            window.close();window.deleteLater()
            QCoreApplication.sendPostedEvents(None,QEvent.Type.DeferredDelete)
            application.processEvents()
    if output:
        target=Path(output);target.parent.mkdir(parents=True,exist_ok=True)
        target.write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(payload,ensure_ascii=False))
    return 0 if payload['ok'] else 1
