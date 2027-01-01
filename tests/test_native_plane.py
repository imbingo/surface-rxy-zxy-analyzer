import numpy as np
import pytest
from surface_analyzer.native_plane import NativePlane
from surface_analyzer.analysis_core import AnalysisCore
from surface_analyzer.pose_operations import evaluate_pose

@pytest.mark.parametrize('pipeline', [[], ['RZ(37,0,0)','ORIGIN(0,0)','TURNOVER_X']])
@pytest.mark.parametrize('dy', [.03, 1e-8])
def test_native(pipeline,dy):
    raw = np.random.default_rng(2).normal(100000, .2, (601,501)).astype('f4')
    raw[:100,:50] = np.nan
    plane = NativePlane(raw,.02,dy)
    i,j = np.nonzero(np.isfinite(raw))
    x,y,z = evaluate_pose(j*.02,i*dy,raw[i,j].astype(float)*.001,pipeline)
    mask = (x>=-2)&(x<=3)&(y>=-4)&(y<=8)
    ref = AnalysisCore.compute_plane_metrics(x[mask],y[mask],z[mask])
    got = plane.measure(pipeline,(-2,3,-4,8),lambda *_:None)
    assert got['n']==mask.sum()
    for k in ('mean_z','pv','ttv','rx','ry','rms','std3'):
        np.testing.assert_allclose(got[k],ref[k],rtol=1e-5,atol=1e-5)
    pos = np.flatnonzero(mask)[z[mask].argmax()]
    assert got['peaks']['Zmax'][3:]==(i[pos],j[pos])

def test_degenerate():
    with pytest.raises(ValueError):
        NativePlane(np.ones((1,100)),1,1).measure([],None,lambda *_:None)

def test_unsampled_peaks_and_cancel():
    raw = np.zeros((1500,1600),np.float32)
    raw[107,103], raw[1301,1451] = 100,-100
    plane = NativePlane(raw,.005,.005)
    assert not raw[::35,::35].any()
    result = plane.measure([],None,lambda *_:None)
    assert result['n']==raw.size and result['ttv']==200
    assert result['peaks']['Zmax'][3:]==(107,103)
    assert result['peaks']['Zmin'][3:]==(1301,1451)
    def cancel(*args):
        raise InterruptedError()
    with pytest.raises(InterruptedError):
        plane.measure([],None,cancel)
