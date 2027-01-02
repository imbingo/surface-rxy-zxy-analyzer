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
        from surface_analyzer.theme import ThemedFigureCanvas
        from surface_analyzer.widgets import NoWheelComboBox, NoWheelDoubleSpinBox
        assert isinstance(d.canvas,ThemedFigureCanvas) and isinstance(d.chart,ThemedFigureCanvas)
        assert isinstance(d.fixed,NoWheelDoubleSpinBox) and isinstance(d.mode,NoWheelComboBox)
        assert d.fixed.singleStep()==.05 and d.percent.singleStep()==1
        assert d.selected==.25 and not d.errors
        assert len(d.keys)==8
        from types import SimpleNamespace
        for u,v in [(-.01,0),(-5.,0),(None,.1),(0,None),(d.surface.size[0],0),(0,d.surface.size[1]),(np.nan,0)]:
            d.query(SimpleNamespace(inaxes=d.axes[0],xdata=u,ydata=v))
            assert d.info.text()=='网格范围外'
        d.surface.copy_only=True
        d.fixed.setValue(.001)
        d.add_row()
        for _ in range(100):
            QTest.qWait(30)
            if not d.timer.isActive():
                break
        assert d.selected==.25 and d.apply.isEnabled() and d.skipped.text()
        d.table.selectRow(d.keys.index(.5))
        assert '0.5 mm' in d.status.text() and 'RMS' in d.status.text()
        d.table.selectRow(0)
        assert d.selected==0 and not d.axes[2].images
        d.mode.setCurrentIndex(1)
        assert d.choice==.625
        d.resize(960,560)
        QTest.qWait(100)
        assert d.width() <= 960 and d.height() <= 560
        assert d.table.horizontalScrollBar().maximum() == 0
        assert d.area.isVisible() and not d.fixed.isVisible()
        d.mode.setCurrentIndex(2)
        assert d.feature.isVisible() and not d.area.isVisible()
        d.toggle.click()
        assert d.chart.isVisible() and not d.table.isVisible()
        d.resize(1260,790)
        QTest.qWait(100)
        assert d.table.isVisible() and d.chart.isVisible() and not d.toggle.isVisible()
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
        host.undo_processing()
        assert host.cb_filter.currentIndex()==0
        host.redo_processing()
        assert host.cb_filter.currentIndex()==4
        monkeypatch.setattr(plux,'AUTO_SAMPLE_CELLS',1)
        host.large_text_import_limit=500
        other=tmp_path/'second.plux'
        make(other,100,100)
        assert host.open_workspace_file(other)
        wait(lambda:host.import_info.get('sampled') and host._task_thread is None)
        from surface_analyzer import spatial_evaluation as module
        from unittest.mock import patch
        with patch.object(module,'fingerprint',side_effect=AssertionError('GUI disk access')):
            read = prepare(host)
        with patch.object(plux,'read',wraps=plux.read) as reader:
            full=read(ReadContext())
            assert reader.call_args.args[1].layer_id == 'LAYER_0'
        assert full.copy_only and len(full.z)==9999
        # The last sampled pixel is 95. Use the native extent through 99.
        host.add_origin()
        wait(lambda:host._task_thread is None)
        assert host.transform_pipeline[-1].startswith('SHIFT(')
        host.roi_enabled=True
        host.roi_shapes=[dict(type='rect',view='XY',cx=.00552,cy=-.006,
                              width=.0552,height=.06,enabled=True)]
        host.update_analysis()
        centered=prepare(host)(ReadContext())
        assert len(centered.z)==100
        assert centered.x.min()==pytest.approx(-3.5*.00552)
        assert centered.y.min()==pytest.approx(-5.5*.006)
        np.testing.assert_allclose(centered.z,(centered.col+centered.row+90)*.001)
        assert '抽样 N=5' in host._pixel_pitch_summary()
        host.roi_enabled=False
        host.roi_shapes=[]
        host.undo_transform()
        host.update_analysis()
        host.btn_evaluate_filter.click()
        wait(lambda:host.findChildren(SurfaceAnalyzerPro))
        target=host.findChildren(SurfaceAnalyzerPro)[0]
        assert target.last_metrics['pv']==pytest.approx(metrics[0])
        assert target.settings is host.settings
        def work(progress,cancel):
            return cancel.wait(5)
        assert target._run_background_task('close test',work,lambda _:None)
        assert not host.close()
        assert not host._window_destroyed
        wait(lambda:host._window_destroyed)
        with pytest.raises(ValueError,match='源文件已改变'):
            os.utime(other, (1000000000,1000000000))
            read(ReadContext())
    finally:
        host.close()


def test_legacy_field_and_finite_peak():
    from types import SimpleNamespace
    from surface_analyzer.spatial_evaluation import prepare
    from surface_analyzer.spatial_dialog import finite_peak
    assert finite_peak(np.array([np.nan,np.inf]))==0
    assert finite_peak(np.array([-4.,np.nan,3.]))==4
    r,c=np.indices((100,100)).reshape(2,-1)
    host=SimpleNamespace(import_info=dict(matrix_cols=100,matrix_rows=100,
        matrix_pitch_x_um=100,matrix_pitch_y_um=100),df_raw=r,
        active_idx=np.flatnonzero((r<21)&(c<21)),last_metrics={},
        cb_filter=SimpleNamespace(currentIndex=lambda:0),
        get_final_transformed_data=lambda frame:(c*.1,r*.1,r*0.),
        _matrix_rc_for_current_data=lambda:(r,c))
    s=prepare(host)(ReadContext())
    assert s.size==pytest.approx((2.1,2.1))
    assert max(s.field)/8==pytest.approx(1.25)
