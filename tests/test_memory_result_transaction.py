"""A new result must never repaint with the old file's active ROI indices."""
from unittest.mock import patch
import numpy as np
import pytest
from PyQt6.QtCore import QSettings
from PyQt6.QtWidgets import QApplication
from surface_analyzer.app import SurfaceAnalyzerPro
from surface_analyzer.qt_worker_lifecycle import dispose_analysis_windows


@pytest.mark.parametrize('filter_mode',[0,1])
@pytest.mark.parametrize('display',['raw','residual_1','residual_2'])
def test_result_load_resets_controls_without_intermediate_analysis(tmp_path,filter_mode,display):
    app=QApplication.instance() or QApplication([])
    w=SurfaceAnalyzerPro(settings=QSettings(str(tmp_path/'ui.ini'),QSettings.Format.IniFormat))
    try:
        x,y=np.meshgrid(np.linspace(0,10,45),np.linspace(0,10,40));x,y=x.ravel(),y.ravel()
        z=.5+.001*x+.002*y
        w.load_memory_result(x,y,z,name='source')
        w.roi_shapes=w._clean_roi_shapes([dict(type='rect',view='XY',cx=8,cy=8,width=2,height=2)])
        w.roi_enabled=True;w.update_analysis()
        w.cb_filter.setCurrentIndex(filter_mode)
        if display=='residual_2':w._ensure_all_high_order_models()
        w.cb_surface_display.setCurrentIndex(w.cb_surface_display.findData(display))
        selected=w.active_idx.copy()
        assert selected.max()>len(selected)
        events=[]
        w.cb_filter.currentIndexChanged.connect(lambda *_:events.append('filter'))
        w.cb_surface_display.currentIndexChanged.connect(lambda *_:events.append('surface'))
        w.canvas.xy_mode.currentIndexChanged.connect(lambda *_:events.append('xy'))
        with patch.object(w,'update_analysis',wraps=w.update_analysis) as analyse:
            assert w.load_memory_result(x[selected],y[selected],z[selected]-.5,name='result')
            assert analyse.call_count==1
        assert events==[]
        assert w.cb_filter.currentIndex()==0 and w.cb_surface_display.currentData()=='raw'
        assert w.canvas.xy_mode.currentData()=='points'
        assert not w.roi_shapes and w.optical_overlay is None
        np.testing.assert_array_equal(w.active_idx,np.arange(len(selected)))
        np.testing.assert_array_equal(w.df_raw.Z,z[selected]-.5)
        assert w.last_metrics['rx']==pytest.approx(np.arctan(.002)*1e6)
        assert w.last_metrics['ry']==pytest.approx(np.arctan(-.001)*1e6)
    finally:dispose_analysis_windows([w])


def test_invalid_memory_result_preserves_source(tmp_path):
    app=QApplication.instance() or QApplication([])
    w=SurfaceAnalyzerPro(settings=QSettings(str(tmp_path/'ui.ini'),QSettings.Format.IniFormat))
    try:
        x,y=np.meshgrid(np.arange(4.),np.arange(4.));x,y=x.ravel(),y.ravel()
        w.load_memory_result(x,y,.001*x+.002*y,name='source')
        w.cb_surface_display.setCurrentIndex(w.cb_surface_display.findData('residual_1'))
        frame=w.df_raw;indices=w.active_idx.copy();metrics=w.last_metrics.copy()
        with pytest.raises(ValueError,match='长度不一致'):
            w.load_memory_result(x[:-1],y,x,name='bad')
        assert w.df_raw is frame and w.cb_surface_display.currentData()=='residual_1'
        np.testing.assert_array_equal(w.active_idx,indices)
        assert w.last_metrics==metrics
    finally:dispose_analysis_windows([w])


def test_native_instrument_roi_calculation_does_not_abort(tmp_path):
    """A real Qt slot exception aborts the interpreter, so isolate the probe."""
    import os
    import subprocess
    import sys
    from pathlib import Path
    root=Path(__file__).resolve().parents[1]
    env=os.environ.copy()
    env.update(QT_QPA_PLATFORM='offscreen',OPENBLAS_NUM_THREADS='1',
               MPLCONFIGDIR=str(tmp_path/'mpl'))
    probe=root/'tests/probes/gap_instrument_roi_probe.py'
    run=subprocess.run([sys.executable,'-X','faulthandler',str(probe),str(root)],
        cwd=root,env=env,capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=90)
    assert run.returncode==0,(run.stdout+'\n'+run.stderr)[-7000:]
    assert 'PASS native PLUX/DATX ROI auto-load' in run.stdout
