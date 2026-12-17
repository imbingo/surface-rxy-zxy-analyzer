import importlib.util, os, pathlib, sys
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
root=pathlib.Path(os.environ.get('VIG_TRIAL_INSTALLED', 'extensions/vig-image'))
spec=importlib.util.spec_from_file_location('vig_trial',root/'__init__.py',submodule_search_locations=[str(root)])
pkg=importlib.util.module_from_spec(spec);sys.modules[spec.name]=pkg;spec.loader.exec_module(pkg)
assert pkg.self_check()['ok']
from vig_trial import engine as e
import numpy as np
r=lambda name,z:dict(x=np.array([-.2,0,.2]),y=np.array([-.1,.1,-.1]),z=np.asarray(z)/1000,name=name,n=3,source=name)
args=(r('two',[480,460,490]),r('three',[670,662,704]),dict(up=150.,mid=150.,low=150.))
a=e._compute_default(*args);b=e.compute_vig_image(*args)
np.testing.assert_allclose(a['plane']['rx'],b['plane']['rx'],rtol=1e-12)
c=e.compute_vig_image(*args,optical_parameters=dict(V2=-3500,radii_um=[0,3,8,15,24]))
assert c['plane']['rx']!=b['plane']['rx']
assert e.V2==-3685 and len(e.R0_RANGE)==7
print('PASS extension import, defaults, custom parameters, isolation and installed self-check')

from PyQt6.QtWidgets import QApplication
from PyQt6.QtCore import QTimer
app=QApplication.instance() or QApplication([])
from vig_trial.module import VigImageModule
class Host:
    def settings_value(self,key,default): return default
module=object.__new__(VigImageModule)
module.host=Host()
def cancel_dialog():
    dialog=app.activeModalWidget()
    assert dialog is not None
    dialog.reject()
QTimer.singleShot(100,cancel_dialog)
module.edit_optics()
print('PASS parameter dialog opens and closes')
