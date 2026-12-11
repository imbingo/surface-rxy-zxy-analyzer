"""Actual-widget captures of ROI and Rz tools on the current application."""
import os,sys,time,json
from pathlib import Path
os.environ.setdefault('QT_QPA_PLATFORM','offscreen');os.environ.setdefault('MPLCONFIGDIR','/tmp/roi-rz-mpl')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np,pandas as pd
from matplotlib import font_manager
from PyQt6.QtWidgets import QApplication,QComboBox,QDialogButtonBox,QPushButton
from PyQt6.QtCore import QSettings,QPoint,QTimer
from PyQt6.QtTest import QTest
from PyQt6.QtGui import QPainter
from surface_analyzer.app import SurfaceAnalyzerPro
out=Path(os.environ.get('ROI_RZ_SCREENSHOTS','/workspace/roi-rz-delivery'));out.mkdir(parents=True,exist_ok=True)
cjk=Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
if cjk.exists():
 for name in ('Microsoft YaHei','SimHei'):font_manager.fontManager.ttflist.insert(0,font_manager.FontEntry(fname=str(cjk),name=name))
app=QApplication([]);w=SurfaceAnalyzerPro(settings=QSettings(str(out/'preview.ini'),QSettings.Format.IniFormat))
x,y=np.meshgrid(np.arange(-20,20.01,.2),np.arange(-14,14.01,.2));valid=(np.maximum(np.abs(x)-17,0)**2+np.maximum(np.abs(y)-11,0)**2<=9)
for hx,hy in [(-15,-9),(-15,9),(15,-9),(15,9)]:valid &= (x-hx)**2+(y-hy)**2>.5**2
z=.65+.000012*x-.000008*y+.008*(x/20)**2+.004*(y/14)**2
path=out/'roi_rz_demo_mm.csv';pd.DataFrame({'X':x[valid],'Y':y[valid],'Z':z[valid]}).to_csv(path,index=False)
w.resize(1620,1040);w.show();w.import_x_unit=w.import_y_unit=w.import_z_unit='mm';assert w.load_path(str(path))
deadline=time.monotonic()+60
while w._task_thread is not None:assert time.monotonic()<deadline;app.processEvents();time.sleep(.01)
w.workflow_tabs.setCurrentIndex(2);w.set_theme_preference('light',persist=False)
for roi in [dict(type='circle',cx=-15,cy=9,radius=2.5),dict(type='line',cx=-10,cy=-4,x2=10,y2=-2,band_width=.5),dict(type='point',cx=5,cy=5,radius=.2)]:w._add_roi_shape(dict(roi,view='XY'))
def capture(name):
 QTest.qWait(500)
 deadline=time.monotonic()+20
 while (w.xy_raster.future is not None or w.xy_raster.timer.isActive()) and time.monotonic()<deadline:QTest.qWait(30)
 assert w.grab().save(str(out/name))
w.roi_region_list.setCurrentRow(1);capture('01-roi-line-coordinates.png')
saved_recipe=w._current_recipe_dict();w.clear_rois(update=True);height_before=w.last_metrics.copy()
w._apply_height_flip('TURNOVER_X');capture('07-height-turnover-x.png');height_after=w.last_metrics.copy()
assert abs(height_before['mean_z']+height_after['mean_z'])<1e-10
w.undo_transform();w.apply_recipe(saved_recipe,remap_current_data=False,show_message=False)
w.roi_region_list.setCurrentRow(0);w.canvas.set_focused_view('XY');capture('02-roi-circle-xy.png')
w.set_theme_preference('dark',persist=False);capture('03-roi-dark.png');w.set_theme_preference('light',persist=False)
w.workflow_tabs.setCurrentIndex(1);w.open_rz_dialog();dialog=w._rz_dialog
mode=next(c for c in dialog.findChildren(QComboBox) if c.itemText(0)=='输入角度');mode.setCurrentIndex(1)
next(b for b in dialog.findChildren(QPushButton) if b.text()=='到 XY 图依次点两点').click()
w._rz_point_receiver(-15,-9);w._rz_point_receiver(15,-6.375)
QTest.qWait(200);dialog.move(w.mapToGlobal(QPoint(1060,190)));QTest.qWait(300)
shot=w.grab();painter=QPainter(shot);painter.drawPixmap(dialog.mapTo(w,QPoint(0,0)),dialog.grab());painter.end();shot.save(str(out/'04-rz-two-point-preview.png'))
dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Apply).click();QTest.qWait(100);capture('05-rz-applied.png')
def capture_flip_menu():
 popup=app.activePopupWidget()
 if popup is not None:
  shot=w.grab();painter=QPainter(shot);painter.drawPixmap(popup.mapTo(w,QPoint(0,0)),popup.grab());painter.end();shot.save(str(out/'06-height-flip-options.png'));popup.close()
capture('08-pose-tiles-light.png')
w.set_theme_preference('dark',persist=False);capture('09-pose-tiles-dark.png');w.set_theme_preference('light',persist=False)
QTimer.singleShot(150,capture_flip_menu);w.open_height_flip_menu()
(out/'preview-verification.json').write_text(json.dumps({'height_flip_before':height_before,'height_flip_after':height_after,'roi_types':[r['type'] for r in w.roi_shapes],'pipeline':w.transform_pipeline,'effective_points':len(w.active_idx),'metrics':w.last_metrics},ensure_ascii=False,indent=2,default=str),encoding='utf-8')
w.xy_raster.timer.stop();w.xy_raster.poll.stop();w.xy_raster.executor.shutdown(wait=True,cancel_futures=True)
w.close();app.processEvents()
from PyQt6 import sip
sip.delete(w);app.processEvents()
