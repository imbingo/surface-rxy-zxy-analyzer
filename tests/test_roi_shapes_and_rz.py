import json,time,threading
from copy import deepcopy
from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
from PyQt6.QtCore import QSettings,QSignalBlocker,QTimer
from PyQt6.QtWidgets import QApplication,QDialog,QDialogButtonBox,QDoubleSpinBox,QComboBox,QPushButton
from surface_analyzer.app import SurfaceAnalyzerPro
from surface_analyzer.mixins.analysis import AnalysisMixin
from surface_analyzer.pose_operations import rz_action,parse_rz,valid_action
from surface_analyzer.roi_geometry import geometry_mask
from surface_analyzer.roi_tools import follow_rois
from surface_analyzer.workers import TaskCancelled

@pytest.fixture
def window(tmp_path,monkeypatch):
    monkeypatch.setenv('LOCALAPPDATA',str(tmp_path))
    app=QApplication.instance() or QApplication([])
    w=SurfaceAnalyzerPro(settings=QSettings(str(tmp_path/'settings.ini'),QSettings.Format.IniFormat))
    x,y=np.meshgrid(np.arange(-2,2.01,.1),np.arange(-2,2.01,.1));x=x.ravel();y=y.ravel()
    w.df_raw=pd.DataFrame({'X':x,'Y':y,'Z':.6+.001*x-.002*y});w.absolute_raw_df=w.df_raw.copy()
    w.manual_mask=np.ones(len(x),bool);w.temp_selected_mask=np.zeros(len(x),bool);w._df_version+=1
    w.update_analysis();app.processEvents()
    yield w,app
    if getattr(w,'_rz_dialog',None):w._rz_dialog.reject()
    w.close();app.processEvents()

@pytest.mark.parametrize('value',['RZ(nan,0,0)','RZ(361,0,0)','RZ(1,inf,0)','RZ(1,2)','RZ(1,2,3,OTHER)',{},None])
def test_bad_pose_rejected(value):assert not valid_action(value)

def test_rz_rigid_rotation_and_inverse():
    x=np.array([-2.,1.,3.]);y=np.array([2.,5.,-4.]);z=np.array([.1,.2,.3])
    action=rz_action(37,4,-2,follow=True);assert valid_action(action);assert parse_rz(action)==(37,4,-2)
    a,b,c=AnalysisMixin._apply_transform_pipeline(x,y,z,[action])
    np.testing.assert_allclose(np.hypot(a-4,b+2),np.hypot(x-4,y+2),atol=1e-12)
    np.testing.assert_array_equal(c,z)
    a,b,c=AnalysisMixin._apply_transform_pipeline(a,b,c,[rz_action(-37,4,-2)])
    np.testing.assert_allclose(a,x,atol=1e-12);np.testing.assert_allclose(b,y,atol=1e-12)

def test_shape_boundaries_no_interpolation():
    x=np.array([0.,.5,1.,1.2,2.,np.nan]);y=np.zeros(len(x))
    np.testing.assert_array_equal(geometry_mask(x,y,dict(type='circle',cx=0,cy=0,radius=1)),[1,1,1,0,0,0])
    line=dict(type='line',cx=0,cy=0,x2=1,y2=0,band_width=.4)
    np.testing.assert_array_equal(geometry_mask(x,y,line),[1,1,1,1,0,0])
    rect=dict(type='rect',cx=0,cy=0,width=2,height=1,angle_deg=90)
    assert geometry_mask(np.array([0.,.8]),np.array([.8,0]),rect).tolist()==[True,False]

def test_point_radius_nearest_eligible_and_tie():
    roi=dict(type='point',cx=0,cy=0,radius=.2)
    x=np.array([-.1,.1,.15,2.]);y=np.zeros(4)
    assert np.flatnonzero(geometry_mask(x,y,roi)).tolist()==[0]
    assert np.flatnonzero(geometry_mask(x,y,roi,eligible=np.array([0,1,1,1],bool))).tolist()==[1]
    assert not geometry_mask(x+10,y,roi).any()

def test_million_point_region_cancellation():
    cancelled=threading.Event();cancelled.set()
    with pytest.raises(TaskCancelled):geometry_mask(np.zeros(1_000_000),np.zeros(1_000_000),dict(type='circle',cx=0,cy=0,radius=1),cancel_event=cancelled)

def test_roi_coordinates_and_point_unavailable_plane(window):
    w,app=window
    w._add_roi_shape(dict(type='point',view='XY',cx=.02,cy=.03,radius=.1))
    assert len(w.active_idx)==1 and w.last_metrics is None and w._point_selection_ready
    assert '捕获半径' in w.roi_details.text() and '0.0200' in w.roi_details.text()
    tx,ty,tz=w.get_final_transformed_data(w.df_raw)
    idx=w.active_idx[0];w.manual_mask[idx]=False;w._invalidate_effective_roi_mask_cache();w.update_analysis()
    assert len(w.active_idx)==1 and w.active_idx[0]!=idx
    w.clear_rois(update=True)
    w._add_roi_shape(dict(type='line',view='XY',cx=-1,cy=0,x2=1,y2=0,band_width=.15))
    assert len(w.active_idx)>1
    assert '终点' in w.roi_details.text()

def test_roi_edit_dialog_updates_real_selection_and_history(window):
    w,app=window;w._add_roi_shape(dict(type='circle',view='XY',cx=0,cy=0,radius=.3))
    before=len(w.active_idx)
    def edit():
        dialog=app.activeModalWidget();assert isinstance(dialog,QDialog)
        dialog.findChild(QDoubleSpinBox,'roiEdit_radius').setValue(.8)
        dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Ok).click()
    QTimer.singleShot(0,edit);w._edit_roi_dialog()
    assert w.roi_shapes[0]['radius']==.8 and len(w.active_idx)>before
    assert '0.8000' in w.roi_details.text()
    w.undo_processing();assert w.roi_shapes[0]['radius']==.3

def test_roi_recipe_roundtrip_with_pose_and_delete_trace(window):
    w,app=window
    w._append_transform(rz_action(12.5,0,0))
    for roi in [dict(type='circle',cx=.5,cy=0,radius=.2),dict(type='point',cx=0,cy=0,radius=.1),dict(type='line',cx=-1,cy=0,x2=1,y2=0,band_width=.2)]:w._add_roi_shape(dict(roi,view='XY'))
    original=w.active_idx.copy();recipe=json.loads(json.dumps(w._current_recipe_dict()))
    recipe['column_mapping']={'x_col':'X','y_col':'Y','z_col':'Z'}
    from surface_analyzer.recipe_library import validate_recipe
    from surface_analyzer.composite_recipe import validate_single_snapshot
    assert recipe['schema_version']==12
    validate_recipe(recipe);validate_single_snapshot(recipe)
    w.roi_shapes=[];w.roi_enabled=False;w.transform_pipeline=[]
    w.apply_recipe(recipe,remap_current_data=False,show_message=False)
    np.testing.assert_array_equal(original,w.active_idx)
    assert w.transform_pipeline==[rz_action(12.5,0,0)] and len(w.roi_shapes)==3
    operation=w._build_manual_delete_operation('XY',-.2,-.2,.2,.2)
    assert w._clean_manual_delete_operations([operation])[0]['transform_pipeline']==w.transform_pipeline

def test_follow_roi_rotation_keeps_same_source_points(window):
    w,app=window;w._add_roi_shape(dict(type='rect',view='XY',cx=.5,cy=.2,width=.8,height=.6))
    before=w.active_idx.copy();original=deepcopy(w.roi_shapes)
    w.roi_shapes=follow_rois(w.roi_shapes,23,0,0);w._append_transform(rz_action(23,0,0,follow=True))
    np.testing.assert_array_equal(before,w.active_idx)
    w.undo_transform();np.testing.assert_array_equal(before,w.active_idx)
    assert w.roi_shapes[0]['cx']==pytest.approx(original[0]['cx'])
    with pytest.raises(ValueError):follow_rois([dict(type='rect',view='XZ')],10,0,0)

def test_shape_mouse_creation_and_smart_mode(window):
    w,app=window
    for index,expected in [(1,'roi_smart'),(2,'roi_circle'),(3,'roi_point'),(4,'roi_line')]:
        w.cb_roi_shape.setCurrentIndex(index);w.btn_roi_mouse.setChecked(True);w.start_mouse_roi(True)
        assert w.selection_mode==expected
    w.cb_roi_shape.setCurrentIndex(2)
    w.on_select(SimpleNamespace(xdata=0,ydata=0),SimpleNamespace(xdata=.6,ydata=0),'XY')
    assert w.roi_shapes[-1]['type']=='circle'
    w.cb_roi_shape.setCurrentIndex(3)
    w.on_canvas_click(SimpleNamespace(inaxes=w.canvas.ax_xy,xdata=.2,ydata=.2,button=1,dblclick=False))
    assert w.roi_shapes[-1]['type']=='point'

def test_rz_dialog_two_point_preview_apply(window):
    w,app=window;w.open_rz_dialog();dialog=w._rz_dialog
    combos=dialog.findChildren(QComboBox);mode=next(c for c in combos if c.itemText(0)=='输入角度')
    mode.setCurrentIndex(1)
    next(b for b in dialog.findChildren(QPushButton) if b.text()=='到 XY 图依次点两点').click()
    w._rz_point_receiver(0,0);w._rz_point_receiver(1,1)
    assert dialog.findChild(QDoubleSpinBox,'rzAngle').value()==pytest.approx(-45)
    assert not w.transform_pipeline
    dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Apply).click();app.processEvents()
    assert parse_rz(w.transform_pipeline[-1])[0]==pytest.approx(-45)
    assert w._rz_dialog is None and w.selection_mode!='rz_axis'

def test_rotated_matrix_gaussian_is_coordinate_invariant():
    rows,cols=np.mgrid[:12,:14];x=cols.ravel()*.1;y=rows.ravel()*.1;z=np.sin(x)+np.cos(y)
    a,b,_=AnalysisMixin._apply_transform_pipeline(x,y,z,[rz_action(26,0,0)])
    before=AnalysisMixin.spatial_gaussian_filter(x,y,z,sigma_mm=.12,matrix_rc=(rows.ravel(),cols.ravel()))
    after=AnalysisMixin.spatial_gaussian_filter(a,b,z,sigma_mm=.12,matrix_rc=(rows.ravel(),cols.ravel()))
    np.testing.assert_allclose(before,after,atol=1e-12)

def test_original_free_rectangle_and_temporary_selection_are_preserved(window):
    w,app=window
    w.cb_roi_shape.setCurrentIndex(0);w.btn_roi_mouse.setChecked(True);w.start_mouse_roi(True)
    assert w.selection_mode=='roi_rect'
    w.on_select(SimpleNamespace(xdata=-1.05,ydata=-1.05),SimpleNamespace(xdata=.05,ydata=.05),'XY')
    assert w.roi_shapes[-1]['type']=='rect' and len(w.active_idx)>3
    assert w.btn_roi_mouse.isChecked() and w.selection_mode=='roi_rect'
    w.clear_rois(update=True);w.set_delete_selection_mode(show_message=False)
    w.on_select(SimpleNamespace(xdata=-.75,ydata=-.75),SimpleNamespace(xdata=.75,ydata=.75),'XY')
    assert w.temp_selected_mask.any()
    w.set_temp_selection_as_roi()
    assert w.roi_shapes[-1]['type']=='rect' and len(w.active_idx)>3
    w.set_delete_selection_mode(show_message=False)
    w.on_select(SimpleNamespace(xdata=-.15,ydata=-.15),SimpleNamespace(xdata=.15,ydata=.15),'XY')
    before=int(w.manual_mask.sum());w.apply_manual_deletion()
    assert int(w.manual_mask.sum())<before
    w.undo_processing();assert int(w.manual_mask.sum())==before

def test_point_queries_a_reconstructed_smart_face(window):
    w,app=window;x,y,z=w.get_final_transformed_data(w.df_raw)
    shapes=w._clean_roi_shapes([
        dict(type='smart_face',seed_x=0,seed_y=0,seed_z=.6,smart_algorithm_version=3,smart_mode='surface_following',z_tolerance_mm=.01),
        dict(type='point',view='XY',cx=.2,cy=.2,radius=.1),
    ])
    keep=w._roi_keep_mask_for_arrays(x,y,z,shapes,True,topology_domain_mask=w.manual_mask)
    assert int(keep.sum())==1


def test_cli_accepts_rz_without_changing_legacy_operations():
    from surface_analyzer.cli import build_parser
    args=build_parser().parse_args(['--transform','CW90','--transform','RZ(-1.25,0,0)'])
    assert args.transform==['CW90','RZ(-1.25,0,0)']

@pytest.mark.parametrize('action',['FLIPZ','TURNOVER_X','TURNOVER_Y'])
def test_signed_height_flip_preserves_raw_points_and_is_its_own_inverse(action):
    x=np.array([10.,11.,13.,12.]);y=np.array([20.,24.,23.,21.]);z=.65+.001*x-.002*y
    raw=(x.copy(),y.copy(),z.copy())
    a,b,c=AnalysisMixin._apply_transform_pipeline(x,y,z,[action])
    np.testing.assert_array_equal(c,-z)
    np.testing.assert_array_equal(a,23-x if action=='TURNOVER_Y' else x)
    np.testing.assert_array_equal(b,44-y if action=='TURNOVER_X' else y)
    result=AnalysisMixin._apply_transform_pipeline(a,b,c,[action])
    for before,after in zip(raw,result):np.testing.assert_allclose(before,after,atol=1e-14)
    for before,after in zip(raw,(x,y,z)):np.testing.assert_array_equal(before,after)
    _,_,thickness_z=AnalysisMixin._apply_transform_pipeline(x,y,z,['FLIPX','FLIPY'])
    np.testing.assert_array_equal(thickness_z,z)

def test_height_flip_ui_undo_recipe_and_metrics(window):
    w,app=window;before=w.last_metrics.copy();raw=w.df_raw.copy(deep=True)
    w._apply_height_flip('FLIPZ')
    assert w.last_metrics['mean_z']==pytest.approx(-before['mean_z'])
    assert w.last_metrics['rx']==pytest.approx(-before['rx'])
    assert w.last_metrics['ry']==pytest.approx(-before['ry'])
    assert w.last_metrics['pv']==pytest.approx(before['pv'])
    assert w.last_metrics['ttv']==pytest.approx(before['ttv'])
    recipe=json.loads(json.dumps(w._current_recipe_dict()));assert recipe['schema_version']==12
    w.undo_processing();assert w.last_metrics['mean_z']==pytest.approx(before['mean_z'])
    w.redo_processing();assert w.last_metrics['mean_z']==pytest.approx(-before['mean_z'])
    w.apply_recipe(recipe,remap_current_data=False,show_message=False)
    assert w.last_metrics['mean_z']==pytest.approx(-before['mean_z'])
    pd.testing.assert_frame_equal(raw,w.df_raw)

def test_stale_xy_viewport_reschedules_instead_of_remaining_blank(window):
    from concurrent.futures import Future
    from surface_analyzer.rendering.raster import build_xy_raster
    w,app=window;controller=w.xy_raster
    # A real completed XY raster, invalidated only by the next viewport key.
    x,y,z=w.get_final_transformed_data(w.df_raw)
    result=build_xy_raster(x,y,-z,(-3,3,-3,3),(50,50))
    controller.timer.stop();controller.poll.stop()
    if controller.future is not None:
        controller.future.result(timeout=10)
    old_key=controller.key();controller.job_key=old_key;controller.job_generation=controller.generation
    future=Future();future.set_result(result);controller.future=future
    w.canvas.ax_xy.set_xlim(-2.5,2.5,emit=False)
    controller.finish()
    assert controller.future is None and controller.timer.isActive()
    # The next real job paints signed heights after the viewport settles.
    deadline=time.monotonic()+10
    while time.monotonic()<deadline:
        app.processEvents();time.sleep(.01)
        if controller.result is not None and not controller.timer.isActive() and controller.future is None:break
    assert controller.result is not None and controller.source is not None

def test_pose_tools_use_existing_tiles_in_both_themes(window):
    w,app=window
    for theme in ('light','dark'):
        w.set_theme_preference(theme,persist=False)
        for button,name in ((w.btn_rz,'Rz 校正'),(w.btn_height_flip,'高度翻面')):
            assert button.objectName()=='poseTile' and button.height()==52
            assert button.accessibleName()==name
            icons=[label for label in button.findChildren(__import__('PyQt6.QtWidgets',fromlist=['QLabel']).QLabel) if label.objectName()=='poseIcon']
            assert icons and not icons[0].pixmap().isNull()
