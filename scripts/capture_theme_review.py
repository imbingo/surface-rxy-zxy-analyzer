import os,tempfile,time,sys,shutil
from pathlib import Path
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import argparse
parser=argparse.ArgumentParser(description='Capture real application pages in both UI themes.')
parser.add_argument('--output',type=Path,required=True)
parser.add_argument('--phase',default='review')
args=parser.parse_args()
root=args.output;root.mkdir(exist_ok=True,parents=True)
local=Path(tempfile.mkdtemp());os.environ['LOCALAPPDATA']=str(local)
for ext in ('generic-plane-fit','vig-image'):
 shutil.copytree(Path('extensions')/ext,local/'SurfaceRxyZxyAnalyzer/module_extensions'/ext)
from PyQt6.QtCore import QSettings,Qt
from PyQt6.QtWidgets import QApplication,QDialog,QVBoxLayout,QCheckBox,QRadioButton,QTreeWidget,QTreeWidgetItem,QLabel
from surface_analyzer.app import SurfaceAnalyzerPro
from surface_analyzer.composite_dialog import LayerFolderDialog,CompositeRunDialog
from surface_analyzer.composite_recipe import build_composite
from surface_analyzer.recipe_dialog import RecipeLibraryDialog
from surface_analyzer.judgment import JudgmentSpecDialog
from surface_analyzer.vig_automation_dialog import VigAutomationDialog
from surface_analyzer.worksheet_dialog import DataPreviewDialog
from surface_analyzer.extension_dialog import ExtensionDialog
from surface_analyzer.import_progress import ImportProgressDialog
import numpy as np
app=QApplication([]);app.setFont(__import__('PyQt6.QtGui',fromlist=['QFont']).QFont('Noto Sans CJK JP',10))
w=SurfaceAnalyzerPro(settings=QSettings(str(local/'settings.ini'),QSettings.Format.IniFormat));w._workflow_notice=lambda *a:None
from matplotlib import rcParams
rcParams['font.sans-serif']=['Noto Sans CJK JP','DejaVu Sans']
x,y=np.meshgrid(np.linspace(-3,3,15),np.linspace(-2,2,11));folder=local/'测量数据'/'A017';folder.mkdir(parents=True)
for name in ('三层','两层','单层','基准','测量'):
 np.savetxt(folder/(name+'.csv'),np.c_[x.ravel(),y.ravel(),(.5+.001*x+.002*y).ravel()],delimiter=',',header='X (mm),Y (mm),Z (mm)',comments='')
w.load_path(folder/'三层.csv')
while w._task_thread is not None:app.processEvents();time.sleep(.01)
w.resize(1530,960);w.show();app.processEvents()
recipe=build_composite('thickness',{r:dict(single_recipe=w._current_recipe_dict()) for r in ('stack','base1','base2')},'膜厚组合检查',include_base2=True,registration=dict(mode='none',tolerance_mm=.01,offsets={'base1':[0.,0.],'base2':[0.,0.]}),app_version=w.APP_VERSION)
phase=args.phase
def shot(widget,name):
 for _ in range(4):app.processEvents()
 assert widget.grab().save(str(root/f'{phase}-{name}.png'))
for mode in ('light','dark'):
 w.set_theme_preference(mode,persist=False)
 w.tabs.setCurrentIndex(0);shot(w,mode+'-main')
 menu=w.btn_theme.menu();menu.popup(w.btn_theme.mapToGlobal(w.btn_theme.rect().topRight()));shot(menu,mode+'-theme-menu');menu.hide()
 for index in (1,2):
  w.workflow_tabs.setCurrentIndex(index)
  shot(w,mode+f'-single-panel-{index}')
 w.workflow_tabs.setCurrentIndex(0)
 d=LayerFolderDialog(w,'thickness',folder.parent);d.include_base2.setChecked(True);d._scan();d.show();shot(d,mode+'-scan');d.close()
 d=CompositeRunDialog(w,recipe);d.groups=[dict(sample_id='A017',files={r:[str(folder/(n+'.csv'))] for r,n in [('stack','三层'),('base1','两层'),('base2','单层')]},selected=True),dict(sample_id='A018',files={},selected=False)];d.populate();d.show();shot(d,mode+'-batch');d.close()
 for name,dialog in [('recipe',RecipeLibraryDialog(w)),('judgment',JudgmentSpecDialog(w,{},w._single_metric_config())),('vig',VigAutomationDialog(w)),('preview',DataPreviewDialog(w)),('extensions',ExtensionDialog(w)),('import-progress',ImportProgressDialog('示例扫描矩阵.csv',w))]:
  dialog.show();shot(dialog,mode+'-'+name)
  if name=='preview':
   dialog.table.selectRow(0);shot(dialog,mode+'-preview-selected')
  dialog.close()
 w.module_buttons[3].click();
 module=next(m for m in w._extension_modules if m.key=='generic-plane-fit')
 if not module.records:
  module.name.setText('示例平面');module.add.click()
  while w._task_thread is not None:app.processEvents();time.sleep(.01)
 shot(w,mode+'-fitting');w.module_buttons[4].click();shot(w,mode+'-vig-module');w.module_buttons[0].click()
 w.tabs.setCurrentIndex(1);shot(w,mode+'-thickness');w.tabs.setCurrentIndex(2);shot(w,mode+'-parallel')
 w.parallel_pages.setCurrentIndex(1);shot(w,mode+'-adjustment');w.parallel_pages.setCurrentIndex(0)
w.set_theme_preference('light',persist=False);w.close();print('screenshots:',root)
