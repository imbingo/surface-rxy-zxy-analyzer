"""Reproducible captures from the real application with a synthetic Fizeau ASC."""
import os,sys,time,json
from pathlib import Path
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
os.environ.setdefault('MPLCONFIGDIR','/tmp/optical-preview-mpl')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from matplotlib import font_manager
from PyQt6.QtWidgets import QApplication
from PyQt6.QtCore import QSettings, QPoint, QPointF, QEvent, Qt
from PyQt6.QtGui import QMouseEvent, QPainter, QPixmap
from PyQt6.QtTest import QTest
from surface_analyzer.app import SurfaceAnalyzerPro
out=Path(os.environ.get('OPTICAL_SCREENSHOTS','/workspace/v519-delivery'));out.mkdir(exist_ok=True,parents=True)
font=Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
if font.exists():
 for name in ('Microsoft YaHei','SimHei'):font_manager.fontManager.ttflist.insert(0,font_manager.FontEntry(fname=str(font),name=name))
h,w=360,520;pitch=.15;yy,xx=np.mgrid[:h,:w];x=xx*pitch;y=yy*pitch
valid=(np.maximum(abs(x-39)-30,0)**2+np.maximum(abs(y-27)-18,0)**2<4**2)
for cx in (11,19,27,35,43,51,59,67):
 for cy in (12,20,28,36,44):valid &= (x-cx)**2+(y-cy)**2>.32**2
z=.000008*(x-39)-.000005*(y-27)+.00013*((x-39)/34)**2+.00007*((y-27)/22)**2
brightness=np.where(valid,140+65*np.cos(2*np.pi*(x/12+y/80+z/.0003164)),35).astype(np.uint8)
# Surface is a crop inside the full optical FOV; keep its camera pixel origin.
px,py,pw,ph=25,20,470,320
surface=z[py:py+ph,px:px+pw];mask=valid[py:py+ph,px:px+pw]
encoded=np.rint(surface/(.5*6.328e-7*1000/32768)).astype(np.int64);encoded[~mask]=2147483640
header=['Zygo ASCII Data File - Format 2','0 3 0 0 "synthetic acceptance fixture"',f'0 0 {w} {h} 1 255',f'{px} {py} {pw} {ph}','"Synthetic wafer; not a real instrument measurement"','""','""',f'0 0.5 6.328e-7 0 1 0 {pitch/1000} 0',f'{w} {h}','0 0 0 0','1 0 0 0','0 0 0 0','0 0 0 0','0 0 0 0']
path=out/'synthetic_fizeau_wafer.asc'
with path.open('w') as f:
 f.write('\n'.join(header)+'\n#\n')
 np.savetxt(f,brightness.reshape(-1,10),fmt='%d')
 f.write('#\n');np.savetxt(f,encoded.reshape(-1,10),fmt='%d');f.write('#\n')
app=QApplication([]);window=SurfaceAnalyzerPro(settings=QSettings(str(out/'preview.ini'),QSettings.Format.IniFormat))
window.auto_sample_large_text=False
window.resize(1620,1040)
assert window.load_path(path)
window.show();window.workflow_tabs.setCurrentIndex(2);window.set_theme_preference('light',persist=False)
window._add_roi_shape(dict(type='rect',view='XY',cx=39,cy=27,width=30,height=20))
def capture(name):
 QTest.qWait(600)
 until=time.monotonic()+15
 while (window.xy_raster.future is not None or window.xy_raster.timer.isActive()) and time.monotonic()<until:QTest.qWait(30)
 assert window.grab().save(str(out/name))
capture('01-asc-overlay-main-light.png')
window.canvas.set_focused_view('XY');window.optical_mode.setCurrentIndex(window.optical_mode.findData('optical'))
capture('02-optical-roi-light.png')
window.set_theme_preference('dark',persist=False);capture('03-optical-roi-dark.png')
window.set_theme_preference('light',persist=False);window._append_transform('RZ(17,39,27)');window.optical_mode.setCurrentIndex(window.optical_mode.findData('overlay'));capture('04-rz-overlay.png')
(out/'capture-metadata.json').write_text(json.dumps(dict(source='synthetic_fizeau_wafer.asc',synthetic=True,version=window.windowTitle(),optical_extent=window.optical_overlay.base_extent,height_origin=window.import_info['source_grid']['origin'],points=len(window.df_raw),active_points=len(window.active_idx),metrics=window.last_metrics,pipeline=window.transform_pipeline),ensure_ascii=False,indent=2,default=str),encoding='utf-8')
window.canvas.reset_layout()
window._show_optical_panel()
QTest.qWait(200)
window.optical_bar.grab().save(str(out/'05-optical-settings-panel.png'))
window.optical_bar.hide()
window.canvas.float_view('XZ');QTest.qWait(200)
window.canvas._docks['XZ'].grab().save(str(out/'06-floating-xz.png'))
window.canvas.reset_layout();QTest.qWait(100)
# Exercise the same header events as a user drag. Composite live widget grabs
# because offscreen Qt has no physical desktop containing the top-level guide.
header=window.canvas._cards[2].header_widget
start=header.mapToGlobal(QPoint(90,12))
def mouse(kind,point,button=Qt.MouseButton.NoButton):
 QApplication.sendEvent(header,QMouseEvent(kind,QPointF(header.mapFromGlobal(point)),QPointF(point),button,Qt.MouseButton.LeftButton,Qt.KeyboardModifier.NoModifier))
mouse(QEvent.Type.MouseButtonPress,start,Qt.MouseButton.LeftButton)
target=window.canvas._docks['XY'];point=target.mapToGlobal(target.rect().center())-QPoint(38,0)
mouse(QEvent.Type.MouseMove,point);QTest.qWait(150)
guide=window.canvas.dock_drag.guide
point=guide.mapToGlobal(guide.targets['left'].center())
mouse(QEvent.Type.MouseMove,point);QTest.qWait(150)
result=window.grab();painter=QPainter(result)
source=window.canvas._docks['XZ']
for widget in (source,window.canvas.dock_drag.guide):
 painter.drawPixmap(window.mapFromGlobal(widget.mapToGlobal(QPoint())),widget.grab())
painter.end();result.save(str(out/'09-live-docking-guide.png'))
QTest.keyClick(header,Qt.Key.Key_Escape)
window.canvas.reset_layout();QTest.qWait(100)
module=next(m for m in window._extension_modules if m.key=='generic-plane-fit')
window.tabs.setCurrentIndex(next(i for i,d in enumerate(window.module_descriptors) if d['key']=='generic-plane-fit'))
module.name.setText('束区基准面 A')
module.add_current()
until=time.monotonic()+30
while window._task_thread is not None and time.monotonic()<until:QTest.qWait(20)
module.workflow.setCurrentIndex(2)
capture('07-builtin-generic-fit.png')
window.set_theme_preference('dark',persist=False)
capture('08-builtin-generic-fit-dark.png')
window.xy_raster.executor.shutdown(wait=True,cancel_futures=True);window.close();app.processEvents()

