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


def test_startup_does_not_stat_recent_files_or_sync_draw_hidden_canvases(tmp_path):
    script = textwrap.dedent("""
        import os, sys
        from pathlib import Path
        root = Path(sys.argv[1]); out = Path(sys.argv[2])
        os.environ['QT_QPA_PLATFORM'] = 'offscreen'
        os.environ['SURFACE_ANALYZER_PROFILE_ROOT'] = str(out / 'profile')
        probed = []
        orig_is_file = Path.is_file
        def guarded_is_file(self):
            if 'offline-nas' in str(self):
                probed.append(str(self))
                raise AssertionError(f'Startup must not synchronously stat recent file: {self}')
            return orig_is_file(self)
        Path.is_file = guarded_is_file
        from PyQt6.QtCore import QSettings
        from PyQt6.QtWidgets import QApplication
        app = QApplication([])
        from surface_analyzer.app import SurfaceAnalyzerPro
        from surface_analyzer.widgets import GapMatchCanvas, ParallelismCanvas
        sync_calls = []
        orig_gap_draw = GapMatchCanvas.draw
        def tracked_gap_draw(self, *a, **kw):
            sync_calls.append('gap.draw')
            return orig_gap_draw(self, *a, **kw)
        GapMatchCanvas.draw = tracked_gap_draw
        orig_par_renderer = ParallelismCanvas.get_renderer
        def tracked_par_renderer(self, *a, **kw):
            sync_calls.append('parallel.get_renderer')
            return orig_par_renderer(self, *a, **kw)
        ParallelismCanvas.get_renderer = tracked_par_renderer
        settings = QSettings(str(out / 'settings.ini'), QSettings.Format.IniFormat)
        settings.setValue('recent_files', [f'\\\\\\\\offline-nas\\\\share\\\\file_{i}.csv' for i in range(5)])
        window = SurfaceAnalyzerPro(settings=settings)
        assert not probed, f'Unexpected recent_files stat calls: {probed}'
        assert not sync_calls, f'Unexpected hidden-canvas sync calls during __init__: {sync_calls}'
        action_texts = [a.text() for a in window.recent_files_menu.actions()]
        assert any('file_0.csv' in t for t in action_texts)
        window.close()
        window.deleteLater()
    """)
    env = dict(os.environ, PYTHONPATH=str(ROOT), OPENBLAS_NUM_THREADS='1')
    subprocess.run([sys.executable, '-c', script, str(ROOT), str(tmp_path)], env=env, check=True, timeout=45)


def test_watchdog_is_safe_during_active_app_import(tmp_path):
    script = textwrap.dedent("""
        import os, sys
        from pathlib import Path
        root = Path(sys.argv[1]); out = Path(sys.argv[2])
        os.environ['QT_QPA_PLATFORM'] = 'offscreen'
        from PyQt6.QtWidgets import QApplication
        app = QApplication([])
        from surface_analyzer.startup_trace import StartupTrace
        trace = StartupTrace(directory=out, timeout=0.15)
        trace.mark('import-app')
        from surface_analyzer.app import SurfaceAnalyzerPro
        assert SurfaceAnalyzerPro is not None
        trace.close()
    """)
    env = dict(os.environ, PYTHONPATH=str(ROOT), OPENBLAS_NUM_THREADS='1')
    for idx in range(3):
        run_dir = tmp_path / f'run_{idx}'
        subprocess.run([sys.executable, '-c', script, str(ROOT), str(run_dir)], env=env, check=True, timeout=30)
        data = next(run_dir.glob('startup-*.log')).read_text(encoding='utf-8')
        assert 'READY' in data and 'Timeout' in data


def test_four_part_trial_version_compatibility():
    from scripts.generate_release_metadata import version_tuple
    from surface_analyzer.format_extensions import _version
    from surface_analyzer.update_check import version_parts
    from surface_analyzer.version import APP_VERSION

    assert APP_VERSION == 'V5.2.0.1'
    assert _version('V5.2.0.1') == (5, 2, 0, 1)
    assert _version('5.1.8') == (5, 1, 8, 0)
    assert _version('V5.2.0.1') > _version('5.2.0')
    assert version_parts('V5.2.0.1') == (5, 2, 0, 1)
    assert version_parts('V5.2.0') == (5, 2, 0, 0)
    assert version_tuple('5.2.0.1') == (5, 2, 0, 1)
    assert version_tuple('5.2.0') == (5, 2, 0, 0)

