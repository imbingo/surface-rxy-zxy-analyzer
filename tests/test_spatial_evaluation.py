import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import numpy as np
import pytest
from PyQt6.QtWidgets import QApplication
from PyQt6.QtTest import QTest
from surface_analyzer.spatial_evaluation import cutoff, span, Surface, from_native, NativeMatrixSource
from surface_analyzer.format_extensions import ReadContext
from surface_analyzer.spatial_dialog import Evaluation


def test_cutoff():
    assert cutoff(1,0,60.496,8,1,95)==pytest.approx(7.562)
    assert cutoff(2,0,1,8,1,95)==pytest.approx(.272,abs=.001)
    assert span(5,7,3)==5


def wave():
    r,c=np.indices((30,500)).reshape(2,-1)
    return Surface(c*.01,r*.01,np.cos(2*np.pi*(c+.5)/25)*.001,r,c,(5,.3),False)


def test_half_amplitude():
    s=wave()
    _,a=s.evaluate(0,None)
    _,b=s.evaluate(.25,None)
    assert np.ptp(b[:,50:-50])/np.ptp(a[:,50:-50])==pytest.approx(.5,abs=.005)


def test_native():
    raw=np.arange(400,dtype=float).reshape(20,20)
    raw[3,3]=np.nan
    s=from_native(NativeMatrixSource(raw,.1,.1),[],(0,.55,0,.55),[],ReadContext())
    assert len(s.z)==35
    assert np.isnan(s.evaluate(.25,None)[1][3,3])


def test_dialog():
    app=QApplication.instance() or QApplication([])
    d=Evaluation(None,wave())
    d.show()
    try:
        for _ in range(500):
            QTest.qWait(20)
            if not d.timer.isActive():
                break
        assert d.selected==.25 and not d.errors
        assert len(d.keys)==8
        d.table.selectRow(0)
        assert d.selected==0
        d.mode.setCurrentIndex(1)
        assert d.choice==.625
    finally:
        d.close()


def test_plux_preview_and_apply(tmp_path,monkeypatch):
    from test_plux_stream import make
    from surface_analyzer.app import SurfaceAnalyzerPro
    from surface_analyzer.spatial_evaluation import prepare,plux,FACTOR
    from PyQt6.QtCore import QSettings
    from PyQt6.QtWidgets import QMessageBox
    app=QApplication.instance() or QApplication([])
    host=SurfaceAnalyzerPro(settings=QSettings(str(tmp_path/'a.ini'),QSettings.Format.IniFormat))
    errors=[]
    for name in ('warning','information','critical'):
        monkeypatch.setattr(QMessageBox,name,lambda *args:errors.append(args[2]))
    path=tmp_path/'test.plux'
    make(path,100,100)
    def wait(ok):
        for _ in range(500):
            QTest.qWait(30)
            if ok() or errors:
                break
        assert ok(),errors
    try:
        host.show()
        assert host.open_workspace_file(path)
        wait(lambda:host.last_metrics and host._task_thread is None)
        s=prepare(host)(ReadContext())
        metrics,_=s.evaluate(.25,None)
        def accept(dialog):
            dialog.selected=.25
            dialog.stop()
            return 1
        monkeypatch.setattr(Evaluation,'exec',accept)
        host.btn_evaluate_filter.click()
        wait(lambda:host.cb_filter.currentIndex()==4 and host._task_thread is None)
        assert host.last_metrics['pv']==pytest.approx(metrics[0])
        assert host._current_recipe_dict()['filter']['gaussian_sigma_mm']==round(.25*FACTOR,6)
        monkeypatch.setattr(plux,'AUTO_SAMPLE_CELLS',1)
        host.large_text_import_limit=500
        other=tmp_path/'second.plux'
        make(other,100,100)
        assert host.open_workspace_file(other)
        wait(lambda:host.import_info.get('sampled') and host._task_thread is None)
        full=prepare(host)(ReadContext())
        assert full.copy_only and len(full.z)==9999
        host.btn_evaluate_filter.click()
        wait(lambda:host.findChildren(SurfaceAnalyzerPro))
        target=host.findChildren(SurfaceAnalyzerPro)[0]
        assert target.last_metrics['pv']==pytest.approx(metrics[0])
        target.close()
    finally:
        host.close()
