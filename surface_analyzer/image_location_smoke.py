"""Frozen acceptance for isolated optical recognition, ROI and Mark pose."""
import json,os,tempfile,time
from pathlib import Path


def run(output=None):
    os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
    import numpy as np
    from PIL import Image
    from PyQt6.QtWidgets import QApplication
    from PyQt6.QtCore import QSettings
    from PyQt6.QtTest import QTest
    from .app import SurfaceAnalyzerPro
    from .optical_overlay import OpticalOverlay
    from .image_recognition import decode_mark,region_point_mask
    from .recipe_library import validate_recipe
    from .qt_worker_lifecycle import dispose_analysis_windows
    from .version import APP_VERSION,SOURCE_COMMIT
    app=QApplication.instance() or QApplication([]);w=None
    report=dict(ok=False,version=APP_VERSION,source_commit=SOURCE_COMMIT)
    def wait():
        deadline=time.monotonic()+65
        while w._task_thread is not None and time.monotonic()<deadline:QTest.qWait(25)
        assert w._task_thread is None,'Recognition worker did not finish'
    def box(role,bounds):
        from types import SimpleNamespace
        w._start_image_location_box(role)
        w.on_select(SimpleNamespace(xdata=bounds[0],ydata=bounds[2]),SimpleNamespace(xdata=bounds[1],ydata=bounds[3]),'XY')
    try:
        with tempfile.TemporaryDirectory(prefix='surface-image-location-') as tmp:
            root=Path(tmp);yy,xx=np.mgrid[:300,:400]
            image=(160+15*np.cos(xx*.03)).astype(np.uint8)
            image[(xx>=75)&(xx<=325)&(yy>=115)&(yy<=135)]=90
            for cx,cy in [(200,255),(197,40)]:image[(xx-cx)**2+(yy-cy)**2<=7**2]=20
            path=root/'native.png';Image.fromarray(image).save(path)
            w=SurfaceAnalyzerPro(settings=QSettings(str(root/'smoke.ini'),QSettings.Format.IniFormat))
            assert not w.btn_image_location.isEnabled()
            x,y=np.meshgrid(np.linspace(0,8,100),np.linspace(0,6,80));z=.001*x+.002*y
            w.load_memory_result(x.ravel(),y.ravel(),z.ravel(),name='optical acceptance')
            w.optical_overlay=OpticalOverlay(np.zeros((30,40),np.uint8),(0,8,0,6),(str(path),),'external_single')
            w._sync_optical_controls();assert w.btn_image_location.isEnabled()
            before=w.df_raw.copy(deep=True);idx=w.active_idx.copy();metrics=dict(w.last_metrics)
            box('region',[1.,7.,2.,3.]);w.image_region_method.setCurrentIndex(w.image_region_method.findData('dark'));w.image_region_inset.setValue(.02)
            w._preview_image_region();wait()
            assert w._image_location_preview,w.image_region_status.text()
            assert w.df_raw.equals(before) and np.array_equal(w.active_idx,idx) and w.last_metrics==metrics
            w._commit_image_region();assert len(w.roi_shapes)==1 and w.roi_shapes[0]['type']=='optical_region'
            recipe=w._current_recipe_dict();validate_recipe(recipe);assert recipe['schema_version']==13
            w.apply_recipe(recipe,remap_current_data=False,show_message=False)
            assert len(w.roi_shapes)==1 and len(w.active_idx)>20
            report.update(region_native_pixels=True,preview_isolated=True,region_recipe_recomputed=True)
            w.clear_rois(update=True)
            box('north',[3.6,4.4,4.7,5.5]);box('south',[3.5,4.4,.4,1.2]);w._preview_image_marks();wait()
            assert w._image_location_preview,w.image_mark_status.text()
            w._commit_image_marks();assert len(w.transform_pipeline)==1
            solution=decode_mark(w.transform_pipeline[0])['solution']
            assert abs(solution['cx']-3.98)<.03 and abs(solution['cy']-2.96)<.03
            np.testing.assert_array_equal(w.get_final_transformed_data(w.df_raw)[2],before.Z)
            w._commit_image_marks();assert len(w.transform_pipeline)==1
            w._clear_optical_image();assert not w.btn_image_location.isEnabled()
            report.update(ok=True,mark_zero_rz=True,repeat_guard=True,z_unchanged=True,no_image_locked=True)
    except Exception as exc:
        report['error']=f'{type(exc).__name__}: {exc}'
    finally:
        if w is not None:dispose_analysis_windows([w])
    if output:
        p=Path(output);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False));return 0 if report['ok'] else 1
