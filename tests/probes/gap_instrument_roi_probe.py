import os,sys,time,tempfile,zipfile,threading,json,warnings
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
os.environ.setdefault('MPLCONFIGDIR','/tmp/gap-native-mpl')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
warnings.filterwarnings('ignore')
sys.path.insert(0,sys.argv[1])
import numpy as np,h5py
from pathlib import Path
from PyQt6.QtCore import QSettings
from PyQt6.QtWidgets import QApplication,QMessageBox
from surface_analyzer.app import SurfaceAnalyzerPro
from surface_analyzer.qt_worker_lifecycle import dispose_analysis_windows
root=Path(tempfile.mkdtemp(prefix='native-gap-'));os.environ['LOCALAPPDATA']=str(root)
app=QApplication([]);w=SurfaceAnalyzerPro(settings=QSettings(str(root/'ui.ini'),QSettings.Format.IniFormat))
w._workflow_notice=lambda *a: print('NOTICE',a,flush=True)
w._confirm_estimated_metrics=lambda *a:True
QMessageBox.question=lambda *a,**k:QMessageBox.StandardButton.Yes
QMessageBox.critical=lambda *a,**k:print('CRITICAL',a[1:],flush=True)
w.auto_sample_large_text=False
# PLUX 120x100 at 10um; DATX 60x50 at 20um: same FOV, unequal XY samples.
h,ww=100,120;y,x=np.indices((h,ww));z=(500+.01*x+.02*y).astype('<f4')
xml=f'<ROOT><GENERAL><IMAGE_SIZE_X>{ww}</IMAGE_SIZE_X><IMAGE_SIZE_Y>{h}</IMAGE_SIZE_Y><FOV_X>10</FOV_X><FOV_Y>10</FOV_Y></GENERAL><LAYER_0><FILENAME_Z>LAYER_0.raw</FILENAME_Z></LAYER_0></ROOT>'
with zipfile.ZipFile(root/'white.plux','w') as f:
 f.writestr('index.xml',xml);f.writestr('LAYER_0.raw',z.tobytes());f.writestr('LAYER_0.stack.raw',np.full((h,ww,3),120,np.uint8).tobytes())
h,ww=50,60;y,x=np.indices((h,ww));z=.5+.001*(x*.02)+.002*(y*.02)-.00001
with h5py.File(root/'fizeau.datx','w') as f:
 attr=f.create_group('/Attributes/test');dtype=np.dtype([('Converter',[('BaseUnit','S10')]),('Value','f8')]);attr.attrs['Data Context.Lateral Resolution']=np.array([((b'Meters',),.00002)],dtype=dtype)
 coords=np.array([(0,0,ww,h)],dtype=[('RowStart','i4'),('ColumnStart','i4'),('Width','i4'),('Height','i4')])
 surf=f.create_dataset('/Data/Surface/test',data=z/.0003164)
 for k,v in {'Unit':'Fringes','No Data':np.finfo(float).max,'Wavelength':632.8e-9,'Interferometric Scale Factor':.5,'Obliquity Factor':1,'Group Number':1}.items():surf.attrs[k]=v
 surf.attrs['Coordinates']=coords
 img=f.create_dataset('/Data/Intensity/test',data=np.full((h,ww),120,np.int32));img.attrs['Coordinates']=coords
 for k,v in {'Unit':'Counts','No Data':2147483647,'Group Number':1}.items():img.attrs[k]=v
for path,slot in [(root/'white.plux','stack'),(root/'fizeau.datx','base1')]:
 assert w.load_path(path)
 assert w.optical_overlay is not None
 w.roi_shapes=w._clean_roi_shapes([dict(type='rect',view='XY',cx=.9,cy=.7,width=.2,height=.2)])
 w.roi_enabled=True;w.update_analysis();w.set_memory_slot(slot)
 print(slot,'points/maxindex:',len(w.active_idx),w.active_idx.max(),flush=True)
w.spin_tol.setValue(.015)
mode='raw' if len(sys.argv)>2 and sys.argv[2]=='raw' else 'residual_1'
w.cb_surface_display.setCurrentIndex(w.cb_surface_display.findData(mode))
app.processEvents();w.show();app.processEvents()
print('CLICK CALCULATE',mode,flush=True)
w.calculate_gap()
deadline=time.monotonic()+40
while w._task_thread is not None and time.monotonic()<deadline:
 app.processEvents();time.sleep(.01)
assert w._task_thread is None,'task timeout'
app.processEvents();assert w.gap_result is not None
np.testing.assert_array_equal(w.df_raw.Z,w.gap_result['z'])
assert w.optical_overlay is None and not w.roi_shapes
assert np.array_equal(w.active_idx,np.arange(len(w.df_raw)))
print('PASS native PLUX/DATX ROI auto-load',len(w.df_raw),'rows; result data preserved',flush=True)
dispose_analysis_windows([w])
