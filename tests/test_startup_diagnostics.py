import os
from pathlib import Path
import subprocess
import sys
import textwrap
import pytest
from surface_analyzer.startup_trace import StartupTrace

ROOT=Path(__file__).resolve().parents[1]

def test_trace_stages_and_failure(tmp_path):
    trace=StartupTrace(directory=tmp_path)
    trace.mark('test-stage')
    trace.close(error=ValueError('synthetic startup error'))
    trace.close()
    data=trace.path.read_text(encoding='utf-8')
    assert 'BEGIN test-stage' in data and 'ValueError: synthetic startup error' in data
    assert 'FAILED' in data

def test_watchdog_records_blocked_stage(tmp_path):
    script=textwrap.dedent("""
        import time,sys
        from surface_analyzer.startup_trace import StartupTrace
        trace=StartupTrace(directory=sys.argv[1],timeout=.15)
        trace.mark('blocked-extension')
        time.sleep(.35)
        trace.close()
    """)
    env=dict(os.environ,PYTHONPATH=str(ROOT))
    subprocess.run([sys.executable,'-c',script,str(tmp_path)],env=env,check=True,timeout=10)
    data=next(tmp_path.glob('startup-*.log')).read_text(encoding='utf-8')
    assert 'blocked-extension' in data and 'Timeout' in data and 'READY' in data

@pytest.mark.parametrize('mode',['clean','vig','saved-dark'])
def test_real_window_first_frame(tmp_path,mode):
    script=textwrap.dedent("""
        import os,sys,shutil
        from pathlib import Path
        root=Path(sys.argv[1]); mode=sys.argv[2]; out=Path(sys.argv[3])
        os.environ['QT_QPA_PLATFORM']='offscreen'
        os.environ['SURFACE_ANALYZER_PROFILE_ROOT']=str(out/'profile')
        from PyQt6.QtWidgets import QApplication
        from PyQt6.QtCore import QSettings,QTimer,QByteArray
        app=QApplication([])
        if mode!='clean':
            shutil.copytree(root/'extensions/vig-image',out/'profile/module_extensions/vig-image',dirs_exist_ok=True)
        from surface_analyzer.app import SurfaceAnalyzerPro
        from surface_analyzer.startup_trace import StartupTrace
        from surface_analyzer.theme import THEME_SETTINGS_KEY
        settings=QSettings(str(out/'settings.ini'),QSettings.Format.IniFormat)
        if mode=='saved-dark':
            settings.setValue(THEME_SETTINGS_KEY,'dark')
            settings.setValue('plots/dock_state',QByteArray(b'stale-layout'))
        trace=StartupTrace(directory=out)
        window=SurfaceAnalyzerPro(settings=settings,startup_progress=trace.mark)
        window.show()
        ready=[]
        def done():
            assert window.isVisible()
            assert any(d['key']=='generic-plane-fit' for d in window.module_descriptors)
            if mode!='clean': assert any(d['key']=='vig-image' for d in window.module_descriptors)
            ready.append(True);trace.close();window.close();window.deleteLater();QTimer.singleShot(100,app.quit)
        QTimer.singleShot(500,done)
        app.exec()
        assert ready
    """)
    env=dict(os.environ,PYTHONPATH=str(ROOT),OPENBLAS_NUM_THREADS='1')
    subprocess.run([sys.executable,'-c',script,str(ROOT),mode,str(tmp_path)],env=env,check=True,timeout=45)
    data=next(tmp_path.glob('startup-*.log')).read_text(encoding='utf-8')
    assert 'READY' in data and '应用界面主题' in data
