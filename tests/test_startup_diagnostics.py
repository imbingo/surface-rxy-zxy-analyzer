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
        for attr in ('is_file', 'exists', 'stat', 'resolve'):
            orig = getattr(Path, attr)
            def _make(name, fn):
                def _guarded(self, *a, **kw):
                    if 'offline-nas' in str(self) or 'notarealaccount' in str(self):
                        probed.append((name, str(self)))
                        raise AssertionError(f'Startup must not call Path.{name} on recent path: {self}')
                    return fn(self, *a, **kw)
                return _guarded
            setattr(Path, attr, _make(attr, orig))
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
        settings.setValue('recent_files', [
            None, 123, '', '   ',
            '\\\\\\\\offline-nas\\\\share',
            '\\\\\\\\offline-nas\\\\share\\\\',
            'C:\\\\',
            '~notarealaccount/test.csv',
            '\\\\\\\\offline-nas\\\\share\\\\lot_0.csv',
        ])
        window = SurfaceAnalyzerPro(settings=settings)
        window._refresh_recent_files_menu()
        assert not probed, f'Unexpected recent_files fs calls: {probed}'
        assert not sync_calls, f'Unexpected hidden-canvas sync calls during __init__: {sync_calls}'
        action_texts = [a.text() for a in window.recent_files_menu.actions()]
        assert any('lot_0.csv' in t for t in action_texts)
        assert not any(t in ('None', '123', 'share') for t in action_texts), action_texts
        notices = []
        window._workflow_notice = lambda kind, title, msg: notices.append((kind, title, msg))
        # Invalid user-home path must not raise uncaught RuntimeError on direct open
        assert window.open_workspace_file('~notarealaccount/test.csv') is False
        assert window._workspace_files == []
        assert notices and '无法打开文件' in notices[-1][1]
        window.close()
        window.deleteLater()
    """)
    env = dict(os.environ, PYTHONPATH=str(ROOT), OPENBLAS_NUM_THREADS='1')
    subprocess.run([sys.executable, '-c', script, str(ROOT), str(tmp_path)], env=env, check=True, timeout=45)


def test_recent_file_click_is_non_blocking_and_preserves_state_on_failure(tmp_path):
    script = textwrap.dedent("""
        import os, sys, time
        from pathlib import Path
        root = Path(sys.argv[1]); out = Path(sys.argv[2])
        os.environ['QT_QPA_PLATFORM'] = 'offscreen'
        os.environ['SURFACE_ANALYZER_PROFILE_ROOT'] = str(out / 'profile')
        from PyQt6.QtCore import QSettings, QTimer
        from PyQt6.QtWidgets import QApplication
        app = QApplication([])
        from surface_analyzer.app import SurfaceAnalyzerPro
        settings = QSettings(str(out / 'settings.ini'), QSettings.Format.IniFormat)
        window = SurfaceAnalyzerPro(settings=settings)
        notices = []
        window._workflow_notice = lambda kind, title, msg: notices.append((kind, title, msg))
        # Load a valid local file first to establish workspace state
        sample = out / 'good.csv'
        sample.write_text('X,Y,Z\\n0,0,0\\n1,0,0.01\\n0,1,0.02\\n1,1,0.03\\n', encoding='utf-8')
        assert window.load_path(sample)
        before_files = list(window._workspace_files)
        before_active = window._workspace_active
        before_rows = len(window.df_raw)
        # Click an unreachable/missing recent file (must return immediately without blocking UI)
        bad = str(out / 'missing_offline_file.csv')
        window.recent_files = [bad]
        window._refresh_recent_files_menu()
        t0 = time.perf_counter()
        started = window._open_recent_file(bad, timeout_s=1.0)
        call_dt = time.perf_counter() - t0
        assert started is True and call_dt < 0.25, f'Expected immediate return, got {call_dt:.3f}s'
        # Wait for background probe failure to finish
        deadline = time.monotonic() + 5.0
        while window._task_thread is not None and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.02)
        app.processEvents()
        assert window._task_thread is None
        assert window._workspace_files == before_files
        assert window._workspace_active == before_active
        assert len(window.df_raw) == before_rows
        assert notices and '不存在' in notices[-1][2], notices
        # Explicit cleanup works
        window._remove_recent_file(bad)
        assert bad not in window.recent_files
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


def test_watchdog_lock_free_close_staggered_timeout_and_faulthandler_ownership(tmp_path):
    import faulthandler
    import time

    # 1. Slow stack capture must NOT block mark() or close()
    trace = StartupTrace(directory=tmp_path / 'slow', timeout=0.05)
    entered = []
    orig_capture = trace._capture_stacks
    def slow_capture(tid):
        entered.append(True)
        time.sleep(0.35)
        return orig_capture(tid)
    trace._capture_stacks = slow_capture
    trace.mark('slow-capture-stage')
    deadline = time.monotonic() + 1.0
    while not entered and time.monotonic() < deadline:
        time.sleep(0.01)
    assert entered, 'watchdog did not enter _capture_stacks'
    t0 = time.perf_counter()
    trace.mark('next-stage')
    trace.close()
    trace.close()  # idempotent
    close_dt = time.perf_counter() - t0
    assert close_dt < 0.20, f'mark()+close() blocked by watchdog capture: {close_dt:.3f}s'

    # 2. Staggered stage start must still fire timeout (no missed timeout)
    trace2 = StartupTrace(directory=tmp_path / 'stagger', timeout=0.12)
    time.sleep(0.07)
    trace2.mark('staggered-stage')
    time.sleep(0.20)
    trace2.close()
    data2 = trace2.path.read_text(encoding='utf-8')
    assert 'Timeout' in data2 and 'stage=staggered-stage' in data2

    # 3. Pre-enabled faulthandler must remain enabled after StartupTrace.close()
    was_enabled = faulthandler.is_enabled()
    if not was_enabled:
        faulthandler.enable()
    try:
        trace3 = StartupTrace(directory=tmp_path / 'fh', timeout=1.0)
        trace3.close()
        assert faulthandler.is_enabled()
    finally:
        if not was_enabled:
            faulthandler.disable()


def test_hidden_parallelism_canvas_truncates_long_header_on_first_show(tmp_path):
    script = textwrap.dedent("""
        import os, sys
        import numpy as np
        from pathlib import Path
        os.environ['QT_QPA_PLATFORM'] = 'offscreen'
        from PyQt6.QtWidgets import QApplication
        app = QApplication([])
        from surface_analyzer.widgets import ParallelismCanvas
        canvas = ParallelismCanvas()
        long_name = 'very_long_measurement_filename_' + ('A' * 120) + '.csv'
        rec = {
            'name': long_name, 'n': 4,
            'x': np.array([0., 1., 0., 1.]),
            'y': np.array([0., 0., 1., 1.]),
            'z': np.array([0., 0., 0., 0.]),
            'metrics': {'a': 0., 'b': 0., 'c': 0., 'rx': 0., 'ry': 0.},
        }
        canvas.plot_records(rec, rec)
        # While hidden, text is deferred as full name
        assert canvas._source_headers[0][0].get_text() == long_name
        canvas.resize(520, 360)
        canvas.show()
        app.processEvents()
        fitted = canvas._source_headers[0][0].get_text()
        assert fitted.endswith('…') and len(fitted) < len(long_name), fitted
        canvas.close()
    """)
    env = dict(os.environ, PYTHONPATH=str(ROOT), OPENBLAS_NUM_THREADS='1')
    subprocess.run([sys.executable, '-c', script], env=env, check=True, timeout=30)


def test_four_part_trial_version_and_installer_rollback_rules(tmp_path):
    import json
    import re
    from scripts.generate_release_metadata import version_tuple, write_manifest
    from surface_analyzer.format_extensions import _version
    from surface_analyzer.update_check import version_parts
    from surface_analyzer.version import APP_VERSION

    assert re.fullmatch(r'V\d+\.\d+\.\d+(?:\.\d+)?', APP_VERSION)
    assert _version('V5.2.0.1') == (5, 2, 0, 1)
    assert _version('5.1.8') == (5, 1, 8, 0)
    assert _version('V5.2.0.1') > _version('5.2.0')
    assert version_parts('V5.2.0.1') == (5, 2, 0, 1)
    assert version_parts('V5.2.0') == (5, 2, 0, 0)
    assert version_tuple('5.2.0.1') == (5, 2, 0, 1)
    assert version_tuple('5.2.0') == (5, 2, 0, 0)

    dummy_exe = tmp_path / 'setup.exe'
    dummy_exe.write_bytes(b'dummy')
    trial_manifest = tmp_path / 'trial.json'
    stable_manifest = tmp_path / 'stable.json'
    write_manifest(trial_manifest, dummy_exe, '5.2.0.1')
    write_manifest(stable_manifest, dummy_exe, '5.2.0')
    assert json.loads(trial_manifest.read_text(encoding='utf-8'))['channel'] == 'trial'
    stable_data = json.loads(stable_manifest.read_text(encoding='utf-8'))
    assert stable_data['channel'] == 'stable'
    assert stable_data['release_url'].endswith('/tag/v5.2.0')

    iss_text = (ROOT / 'installer' / 'SurfaceRxyZxyAnalyzer.iss').read_text(encoding='utf-8')
    assert 'Name: "{app}\\trial_modules"' in iss_text
    assert 'Name: "{app}\\_internal"' not in iss_text
    assert 'PrepareToInstall' in iss_text and 'RestoreInternalBackup' in iss_text




def test_recent_menu_success_and_clean_exit(tmp_path):
    script = r"""
import sys
import time,tempfile
from pathlib import Path
from PyQt6.QtCore import QSettings
from PyQt6.QtWidgets import QApplication
from surface_analyzer.app import SurfaceAnalyzerPro
a=QApplication([]);root=Path(sys.argv[1])
w=SurfaceAnalyzerPro(settings=QSettings(str(root/'s.ini'),QSettings.Format.IniFormat))
w._workflow_notice=lambda *args:print(args)
p=root/'最近文件.csv'
p.write_text('X,Y,Z\n0,0,0\n1,0,0.01\n0,1,0.02\n1,1,0.03\n')

calls=[]
original=w.open_workspace_file
def track(*args, **kwargs):
    calls.append(w._workspace_busy())
    return original(*args, **kwargs)
w.open_workspace_file=track
for i in range(3):
    w.recent_files=[str(p)]
    w._refresh_recent_files_menu()
    next(t for t in w.recent_files_menu.actions() if p.name in t.text()).trigger()
    end=time.monotonic()+10
    while time.monotonic()<end and w._task_thread is not None:
        a.processEvents()
        time.sleep(.01)
    assert calls == [False]*(i+1)
    assert len(w._workspace_files)==1 and len(w.df_raw)==4
    assert w._task_thread is None
w.close()
w.deleteLater()
from PyQt6.QtCore import QEvent
a.sendPostedEvents(None, QEvent.Type.DeferredDelete)
a.processEvents()
"""
    env = dict(os.environ, PYTHONPATH=str(ROOT), QT_QPA_PLATFORM="offscreen",
               SURFACE_ANALYZER_PROFILE_ROOT=str(tmp_path / "profile"))
    subprocess.run([sys.executable, "-c", script, str(tmp_path)], env=env, check=True, timeout=45)


def test_recent_success_cancelled_before_cleanup(tmp_path):
    script = r"""
import sys, time
from PyQt6.QtCore import QSettings, QEvent
from PyQt6.QtWidgets import QApplication
from surface_analyzer.app import SurfaceAnalyzerPro
app=QApplication([])
w=SurfaceAnalyzerPro(settings=QSettings(sys.argv[1], QSettings.Format.IniFormat))
messages=[]
w._show_status=lambda text,*args: messages.append(text)
delivered=[]
def work(progress,cancel):
    progress(90,'文件可访问，准备读取')
    return 'ready'
assert w._run_background_task('检查最近文件',work,delivered.append,task_kind='recent_probe')
# Signal order ensures success is queued before cancellation is observed at cleanup.
w._task_worker.succeeded.connect(lambda _: w._task_worker.cancel_event.set())
deadline=time.monotonic()+10
while w._task_thread is not None:
    assert time.monotonic()<deadline
    app.processEvents()
    time.sleep(.005)
assert not delivered
assert any('已取消' in msg for msg in messages), messages
w.close()
w.deleteLater()
app.sendPostedEvents(None,QEvent.Type.DeferredDelete)
app.processEvents()
"""
    env=dict(os.environ, PYTHONPATH=str(ROOT), QT_QPA_PLATFORM='offscreen',
             SURFACE_ANALYZER_PROFILE_ROOT=str(tmp_path/'profile'))
    subprocess.run([sys.executable,'-c',script,str(tmp_path/'settings.ini')],
                   env=env,check=True,timeout=30)
