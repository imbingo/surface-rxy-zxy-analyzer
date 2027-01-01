"""Generate a trusted test module using only published host and Qt interfaces."""
import json
from pathlib import Path


def prepare(root):
    plugin = Path(root)/'exe-probe'
    plugin.mkdir(parents=True, exist_ok=True)
    (plugin/'extension.json').write_text(json.dumps(dict(
        id='exe-probe', name='EXE acceptance', type='module', version='1.0.0',
        api_version=1, minimum_app_version='5.2.0.2', entrypoint='__init__.py',
        required_capabilities=['polynomial_fit_v1','processed_layer_v1'])))
    (plugin/'__init__.py').write_text(PROBE, encoding='utf8')
    return plugin


PROBE = '''
import json
from pathlib import Path
from PyQt6.QtCore import QTimer
from PyQt6.QtGui import QIcon
from PyQt6.QtWidgets import QApplication, QLabel

class Probe:
    key = 'exe-probe'
    label = caption = export_label = 'EXE acceptance'
    def __init__(self,host): self.host=host
    def icon(self,color): return QIcon()
    def build_sidebar(self,parent): return parent
    def build_panel(self):
        QTimer.singleShot(1200,self.verify)
        return QLabel('Acceptance running')
    def export_actions(self): return []
    def status_text(self): return self.caption
    def on_idle(self): pass
    def verify(self):
        app=QApplication.instance()
        try:
            model=self.host.fit_polynomial([0,0,1,1,2,2],[0,1,0,1,0,2],[0,.001,.003,.002,.012,.008],2)
            values=model['physical_coefficients']
            assert abs(values[2,0]-.003)<1e-12
            assert abs(values[1,1]+.002)<1e-12
            windows=[w for w in app.topLevelWidgets() if w.isVisible() and w.width()>700]
            assert windows
            window=max(windows,key=lambda w:w.width())
            window.resize(1100,700)
            app.processEvents()
            assert window.grab().save(str(Path.cwd()/'dpi.png'))
            report=dict(ok=True,version=self.host.app_version,ratio=window.devicePixelRatioF(),
                        capabilities=sorted(self.host.capabilities),points=model['point_count'])
        except Exception as exc:
            report=dict(ok=False,error=str(exc))
        (Path.cwd()/'probe.json').write_text(json.dumps(report),encoding='utf8')
        app.exit(0 if report['ok'] else 1)

def create_module(host): return Probe(host)
'''


if __name__ == '__main__':
    import sys
    prepare(sys.argv[1])
