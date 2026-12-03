"""Residual definitions, full-matrix PV and common color scales."""
import importlib
import os
from threading import Event

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
import numpy as np
import pytest

geometry = importlib.import_module('extensions.generic-plane-fit.alignment')
quality = importlib.import_module('extensions.generic-plane-fit.quality')
engine = importlib.import_module('extensions.generic-plane-fit.engine')


def test_line_orthogonal_rms_and_pv_and_rotation_invariance():
    t=np.linspace(-10,10,301)
    points=np.column_stack((t,.003*np.sin(t),.002*np.cos(t)))
    feature=geometry.measured('直线',dict(xyz=points,frame_id='line',import_info={}))
    values=np.linalg.norm(np.cross(points-feature.point,feature.direction),axis=1)
    result=quality.evaluate(feature,points,len(points)+7)
    assert result['rms_mm']==pytest.approx(np.sqrt(np.mean(values**2)))
    assert result['pv_mm']==pytest.approx(np.ptp(values))
    assert result['minimum_mm']>=0
    assert (result['input_count'],result['retained_count'],result['rejected_count'])==(308,301,7)
    rotation=np.array([[0.,0.,1.],[1.,0.,0.],[0.,1.,0.]])
    transformed=quality.residuals('直线',points@rotation.T,rotation@feature.point,rotation@feature.direction)
    np.testing.assert_allclose(transformed,values,atol=1e-12)


def test_plane_circle_sphere_signed_residuals_and_line_warnings():
    plane=geometry.Feature('平面','test',np.zeros(3),np.array([1.,0.,0.]))
    points=np.array([[-.002,0,0],[0,1,0],[.003,0,1],[.001,1,1]])
    result=quality.evaluate(plane,points,4)
    assert result['pv_mm']==pytest.approx(.005)
    assert result['rms_mm']==pytest.approx(np.sqrt(14e-6/4))
    np.testing.assert_allclose(quality.residuals('球',[[.9,0,0],[1.2,0,0]],np.zeros(3),radius_mm=1),[-.1,.2])
    np.testing.assert_allclose(quality.residuals('圆',[[.9,0,.01],[1.2,0,-.02]],np.zeros(3),[0,0,1],1),[-.1,.2])
    short=np.array([[0.,0,0],[1.,.1,0],[2.,0,0]])
    feature=geometry.measured('直线',dict(xyz=short,frame_id='test',import_info={}))
    assert quality.evaluate(feature,short,3)['warnings']


def test_full_matrix_quality_uses_every_point_and_preserves_scan_counts(tmp_path):
    matrix=np.zeros((40,45))
    matrix[17,23]=.003
    matrix[11,31]=-.002
    path=tmp_path/'matrix.csv'
    np.savetxt(path,matrix,delimiter=',')
    run=importlib.import_module('extensions.generic-plane-fit.matrix_leveling').run_leveling
    spec=dict(path=str(path),rows=40,cols=45,start_row=1,pitch_um=[100,100],z_unit='mm',
              origin_mm=[0,3.9,0],roi_mm=None,y_sign=-1)
    out=tmp_path/'out'
    out.mkdir()
    result=run(dict(coordinate_mode='feature_plane',axis=0,A=spec),out,lambda *_:None,Event())
    y,x=np.indices(matrix.shape)
    points=np.column_stack((x.ravel()*.1,3.9-y.ravel()*.1,matrix.ravel()))
    residual=(points-np.array(result['point']))@np.array(result['normal'])
    fit=result['quality']
    assert fit['pv_mm']==pytest.approx(np.ptp(residual),rel=1e-9)
    assert fit['rms_mm']==pytest.approx(np.sqrt(np.mean(residual**2)),rel=1e-6)
    assert fit['input_count']==fit['retained_count']==matrix.size
    assert result['source']['valid_points']==result['source']['included_points']==matrix.size
