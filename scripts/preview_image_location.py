"""Actual V5.1.9 UI captures using a generated DATX wafer (no company data)."""
import os,sys,time,json
from pathlib import Path
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import h5py
from PyQt6.QtWidgets import QApplication
from PyQt6.QtCore import QSettings
from PyQt6.QtTest import QTest
from matplotlib import font_manager
from surface_analyzer.app import SurfaceAnalyzerPro
from surface_analyzer.qt_worker_lifecycle import dispose_analysis_windows
def main():
    out=Path(os.environ.get('IMAGE_LOCATION_SCREENSHOTS','/workspace/image-location-captures'));out.mkdir(parents=True,exist_ok=True)
    font=Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    if font.exists():
        for name in ('Microsoft YaHei','SimHei'):font_manager.fontManager.ttflist.insert(0,font_manager.FontEntry(fname=str(font),name=name))
    app=QApplication([]);w=SurfaceAnalyzerPro(settings=QSettings(str(out/'preview.ini'),QSettings.Format.IniFormat));w.resize(1640,1120);w.show();w.workflow_tabs.setCurrentIndex(2)
    def settle():
        end=time.monotonic()+50
        while (w._task_thread is not None or w.xy_raster.future is not None or w.xy_raster.timer.isActive()) and time.monotonic()<end:QTest.qWait(30)
        QTest.qWait(300)
    def capture(name):
        settle()
        for label in (w.image_region_status,w.image_mark_status):
            if label.isVisible():assert label.height()>=label.heightForWidth(label.width()),(name,label.size(),label.heightForWidth(label.width()))
        assert w.btn_image_preview_clear.height()>=w.btn_image_preview_clear.sizeHint().height()
        assert w.grab().save(str(out/name))
    def box(role,b):
        from types import SimpleNamespace
        w._start_image_location_box(role)
        w.on_select(SimpleNamespace(xdata=b[0],ydata=b[2]),SimpleNamespace(xdata=b[1],ydata=b[3]),'XY')
    capture('00-no-optical-locked.png')
    h,ww=600,800;yy,xx=np.mgrid[:h,:ww];pitch=.05
    wafer=(np.maximum(abs(xx-400)-310,0)**2+np.maximum(abs(yy-300)-210,0)**2<60**2)
    image=np.where(wafer,165+18*np.cos(xx*.035+yy*.008),4).astype(np.float32)
    holes=np.zeros((h,ww),bool)
    for by in (160,250,340,430):
        band=(xx>=150)&(xx<=650)&(abs(yy-by)<=20);image[band]=110
        for cy in range(by-14,by+18,8):
            for cx in range(158,647,8):holes|=(xx-cx)**2+(yy-cy)**2<2.3**2
    for cx,cy in ((400,510),(393,80)):holes|=(xx-cx)**2+(yy-cy)**2<=11**2
    image[holes]=22;image=np.clip(image,0,255).astype(np.int32)
    z=.00002*(xx*pitch-20)+.00001*(yy*pitch-15)+.00004*np.cos(xx*.006)
    phase=z/.0003164;phase[~wafer|holes]=np.finfo(float).max
    path=out/'synthetic_image_location_wafer.datx'
    with h5py.File(path,'w') as f:
        attrs=f.create_group('/Attributes/fixture');dtype=np.dtype([('Converter',[('BaseUnit','S10')]),('Value','f8')]);attrs.attrs['Data Context.Lateral Resolution']=np.array([((b'Meters',),pitch/1000)],dtype=dtype)
        coords=np.array([(0,0,ww,h)],dtype=[('RowStart','i4'),('ColumnStart','i4'),('Width','i4'),('Height','i4')])
        surface=f.create_dataset('/Data/Surface/fixture',data=phase)
        surface.attrs['Coordinates']=coords
        for key,val in {'Unit':'Fringes','No Data':np.finfo(float).max,'Wavelength':6.328e-7,'Interferometric Scale Factor':.5,'Obliquity Factor':1.,'Group Number':1}.items():surface.attrs[key]=val
        intensity=f.create_dataset('/Data/Intensity/fixture',data=image);intensity.attrs['Coordinates']=coords
        for key,val in {'Unit':'Counts','No Data':2147483647,'Group Number':1}.items():intensity.attrs[key]=val
    w.auto_sample_large_text=False;assert w.load_path(path);settle()
    w.btn_image_location.setChecked(True);w.image_region_inset.setValue(.1);w.image_region_holes.setChecked(True)
    box('region',[6.5,33.5,10.75,14.25]);w._preview_image_region();settle()
    assert w._image_location_preview,w.image_region_status.text()
    capture('01-region-recognition-preview.png')
    w._commit_image_region();settle()
    box('region',[6.5,33.5,15.25,18.75]);w._preview_image_region();settle()
    assert w._image_location_preview,w.image_region_status.text()
    w._commit_image_region();settle();capture('02-multiple-regions-written.png')
    region_recipe=w._current_recipe_dict()
    (out/'region-recipe.json').write_text(json.dumps(region_recipe,ensure_ascii=False,indent=2),encoding='utf-8')
    w.clear_rois(update=True);settle();w.image_location_tabs.setCurrentIndex(1)
    box('north',[18.6,21.4,24.1,26.9]);box('south',[18.25,21.05,2.6,5.4]);w._preview_image_marks();settle()
    assert w._image_location_preview,w.image_mark_status.text()
    capture('03-dual-mark-preview.png')
    solution=w._image_location_preview['value']['solution'];w._commit_image_marks();settle();capture('04-origin-and-rz-applied.png')
    w.set_theme_preference('dark',persist=False);capture('05-image-location-dark.png')
    (out/'actual-ui-verification.json').write_text(json.dumps(dict(version=w.APP_VERSION,synthetic=True,region_count=len(region_recipe['roi']['shapes']),mark_solution=solution,source_points=len(w.df_raw),pipeline=w.transform_pipeline),ensure_ascii=False,indent=2),encoding='utf-8')
    dispose_analysis_windows([w]);print('PASS real application recognition, multi-ROI, dual marks and pose captures')

if __name__=='__main__':
    main()
