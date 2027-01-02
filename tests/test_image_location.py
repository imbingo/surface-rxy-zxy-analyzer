"""Known-truth synthetic optical geometry; no production measurement files."""
import copy
import threading
import time
import numpy as np
import pytest
from scipy import ndimage as ndi
from surface_analyzer.optical_overlay import OpticalOverlay
from surface_analyzer.image_recognition import (pixel_affine,detect_region,detect_circle,solve_marks,
    mark_matrix,encode_mark,decode_mark,region_point_mask,unpack_mask,validate_region,native_image)
from surface_analyzer.image_location_recipe import replay
from surface_analyzer.pose_operations import evaluate_pose,valid_action


def fixture_image(shift=(0,0)):
    yy,xx=np.mgrid[:600,:800]
    g=(160+15*np.cos(xx*.03)).astype(np.float32)
    band=(xx>=150)&(xx<=650)&(yy>=230)&(yy<=270);g[band]=110
    holes=np.zeros_like(band)
    for cy in range(236,269,8):
        for cx in range(158,647,8):holes|=((xx-cx)**2+(yy-cy)**2)<2.3**2
    g[holes]=25
    for cx,cy in [(400,510),(393,80)]:g[(xx-cx)**2+(yy-cy)**2<=11**2]=25
    if shift!=(0,0):g=ndi.shift(g,shift,order=1,mode='nearest')
    return np.clip(g,0,255).astype(np.uint8)


def spec(**kwargs):return dict(bounds=[1.,7.,2.,3.],method='texture',inset_mm=.02,exclude_holes=False,sensitivity=1.,**kwargs)


def detect(image=None,method='texture',holes=False,inset=.02,frame=None,bounds=None):
    s=spec();s.update(method=method,exclude_holes=holes,inset_mm=inset)
    if bounds:s['bounds']=bounds
    return detect_region(fixture_image() if image is None else image,(0,8,0,6),np.eye(3) if frame is None else frame,s)


def test_region_detects_actual_feature_and_excludes_resolved_holes():
    roi=detect();validate_region(roi)
    keep=region_point_mask(np.array([4.005,1.,7.,4.005]),np.array([2.505,2.5,2.5,4.]),roi)

    assert keep.tolist()==[True,False,False,False]
    with_holes=detect(holes=True)
    assert with_holes['recognition_summary']['holes']>50
    assert unpack_mask(tuple(with_holes['mask_shape']),with_holes['mask_bits']).sum()<unpack_mask(tuple(roi['mask_shape']),roi['mask_bits']).sum()


@pytest.mark.parametrize('method',['dark','bright'])
def test_generic_region_modes(method):
    im=fixture_image()
    if method=='bright':im=255-im
    roi=detect(im,method=method)
    assert 3.5<roi['cx']<4.5 and 2.3<roi['cy']<2.7


def test_region_mapping_follows_affine_and_preserves_real_holes():
    a=np.array([[0,-1,6],[1,0,-4],[0,0,1.]])
    roi=detect(frame=a,bounds=[3.,4.,-3.,3.])
    xy=a@np.array([[4.005,1.],[2.505,2.5],[1,1]])
    assert region_point_mask(xy[0],xy[1],roi).tolist()==[True,False]


def marks(image=None):
    im=fixture_image() if image is None else image
    n=detect_circle(im,(0,8,0,6),np.eye(3),[3.7,4.3,4.8,5.4])
    s=detect_circle(im,(0,8,0,6),np.eye(3),[3.6,4.3,.5,1.1])
    solution=solve_marks(n,s)
    return dict(searches=dict(north=[3.7,4.3,4.8,5.4],south=[3.6,4.3,.5,1.1]),origin='mid',zero=True,rotate=True,solution=solution)


def test_dual_mark_centre_rz_codec_and_height_invariance():
    d=marks();s=d['solution'];a=mark_matrix(s)
    assert s['north']['cx']==pytest.approx(4.005,abs=.008)
    assert s['south']['cy']==pytest.approx(.805,abs=.008)
    assert s['angle']==pytest.approx(np.degrees(np.arctan2(.07,4.3)),abs=.15)
    assert abs(s['north']['rms_mm'])<.01
    action=encode_mark(d);assert valid_action(action) and decode_mark(action)==d
    n,south=s['north'],s['south'];x=np.array([n['cx'],south['cx']]);y=np.array([n['cy'],south['cy']]);z=np.array([5.,8.])
    tx,ty,tz=evaluate_pose(x,y,z,[action])
    np.testing.assert_allclose(tx,0,atol=1e-12);np.testing.assert_allclose(ty.sum(),0,atol=1e-12);np.testing.assert_array_equal(tz,z)


@pytest.mark.parametrize('zero,rotate',[(True,False),(False,True)])
def test_independent_zero_and_rz(zero,rotate):
    d=marks();s=solve_marks(d['solution']['north'],d['solution']['south'],zero=zero,rotate=rotate)
    a=mark_matrix(s);p=np.array([s['cx'],s['cy'],1.]);result=a@p
    np.testing.assert_allclose(result[:2],[0,0] if zero else p[:2],atol=1e-12)
    if not rotate:np.testing.assert_array_equal(a[:2,:2],np.eye(2))
    if not zero:np.testing.assert_array_equal(a[:2,2],[0.,0.])


def test_recipe_redetects_new_marks_and_regions_and_rejects_no_image():
    d=marks();action=encode_mark(d);frame=mark_matrix(d['solution'])
    roi=detect(frame=frame,bounds=[-3.,3.,-1.,-.1]);roi.update(id=1,name='区域 1',enabled=True)
    recipe=dict(transform_pipeline=[action],roi=dict(shapes=[roi]),image_location=dict(version=1,alignment=dict(dx=0.,dy=0.,angle=0.,sx=1.,sy=1.,flip_x=False,flip_y=False)))
    original=copy.deepcopy(recipe);shifted=fixture_image(shift=(-5,10));overlay=OpticalOverlay(shifted,(0,8,0,6))
    xyz=(np.array([0.,8.]),np.array([0.,6.]),np.array([0.,0.]))
    result=replay(recipe,overlay,xyz)
    solution=decode_mark(result['transform_pipeline'][0])['solution']
    assert solution['cx']==pytest.approx(d['solution']['cx']+.1,abs=.008)
    assert solution['cy']==pytest.approx(d['solution']['cy']-.05,abs=.008)
    assert result['roi']['shapes'][0]['mask_bits']!=roi['mask_bits'] or result['roi']['shapes'][0]['pixel_to_xy']!=roi['pixel_to_xy']
    assert recipe==original
    with pytest.raises(ValueError,match='光学图'):replay(recipe,None,xyz)
    assert recipe==original


def test_no_guess_for_flat_truncated_or_ambiguous_mark():
    with pytest.raises(ValueError):detect(np.full((600,800),100,np.uint8))
    with pytest.raises(ValueError):detect(bounds=[1.8,6.,2.4,2.6])
    with pytest.raises(ValueError):detect_circle(fixture_image(),(0,8,0,6),np.eye(3),[3.98,4.05,5.08,5.15])


def test_cancel_deadline_and_bounded_mask_validation():
    from surface_analyzer.workers import TaskCancelled,TaskTimedOut
    event=threading.Event();event.set()
    with pytest.raises(TaskCancelled):detect_region(fixture_image(),(0,8,0,6),np.eye(3),spec(),cancel=event)
    with pytest.raises(TaskTimedOut):detect_region(fixture_image(),(0,8,0,6),np.eye(3),spec(),deadline=time.monotonic()-1)
    roi=detect();roi['mask_bits']='invalid'
    with pytest.raises(ValueError):validate_region(roi)


def test_native_external_pixels_not_display_thumbnail(tmp_path,monkeypatch):
    from PIL import Image
    image=fixture_image();path=tmp_path/'native.png';Image.fromarray(image).save(path)
    overlay=OpticalOverlay(np.zeros((30,40),np.uint8),(0,8,0,6),(str(path),),'external_single')
    with native_image(overlay) as original:
        assert original.size==(800,600)
        crop=original.crop
        def checked_crop(box):
            assert all(type(v) is int for v in box)
            return crop(box)
        monkeypatch.setattr(original,'crop',checked_crop)
        assert detect_circle(original,overlay.base_extent,np.eye(3),[3.7,4.3,4.8,5.4])['cx']==pytest.approx(4.005,abs=.008)


@pytest.fixture
def ui(tmp_path):
    from PyQt6.QtCore import QSettings
    from PyQt6.QtWidgets import QApplication
    from surface_analyzer.app import SurfaceAnalyzerPro
    from surface_analyzer.qt_worker_lifecycle import dispose_analysis_windows
    app=QApplication.instance() or QApplication([])
    w=SurfaceAnalyzerPro(settings=QSettings(str(tmp_path/'ui.ini'),QSettings.Format.IniFormat))
    x,y=np.meshgrid(np.linspace(0,8,180),np.linspace(0,6,140));z=.001*x+.002*y
    w.load_memory_result(x.ravel(),y.ravel(),z.ravel(),name='synthetic optical fixture')
    w.optical_overlay=OpticalOverlay(fixture_image(),(0,8,0,6));w._sync_optical_controls()
    yield w
    dispose_analysis_windows([w])


def wait_task(w):
    from PyQt6.QtTest import QTest
    end=time.monotonic()+40
    while w._task_thread is not None and time.monotonic()<end:QTest.qWait(20)
    assert w._task_thread is None


def box(w,role,bounds):
    w._start_image_location_box(role)
    from types import SimpleNamespace
    w.on_select(SimpleNamespace(xdata=bounds[0],ydata=bounds[2]),SimpleNamespace(xdata=bounds[1],ydata=bounds[3]),'XY')


def test_ui_region_preview_isolation_multiple_roi_and_no_image_lock(ui):
    w=ui
    assert w.btn_image_location.isEnabled()
    frame=w.df_raw.copy(deep=True);metrics=copy.deepcopy(w.last_metrics);idx=w.active_idx.copy()
    box(w,'region',[1,7,2,3]);w.image_region_inset.setValue(.02)
    w._preview_image_region();wait_task(w)
    assert w._image_location_preview is not None,w.image_region_status.text()
    assert w.btn_image_region_apply.isEnabled()
    assert w.df_raw.equals(frame) and w.last_metrics==metrics and np.array_equal(w.active_idx,idx)
    w._commit_image_region();assert len(w.roi_shapes)==1 and w.roi_shapes[0]['type']=='optical_region'
    assert len(w.active_idx)<len(idx) and len(w.active_idx)>100
    assert w.df_raw.equals(frame)
    box(w,'region',[1,7,2,3]);w._preview_image_region();wait_task(w);w._commit_image_region()
    assert len(w.roi_shapes)==2 and w.roi_shapes[0]['id']!=w.roi_shapes[1]['id']
    recipe=w._current_recipe_dict()
    from surface_analyzer.recipe_library import validate_recipe
    assert recipe['schema_version']==13;validate_recipe(recipe)
    original=copy.deepcopy(w.roi_shapes);w._clear_optical_image()
    assert not w.btn_image_location.isEnabled() and w.image_location_tabs.isHidden()
    assert not w.btn_image_region_apply.isEnabled() and not w._image_location_artists
    with pytest.raises(ValueError,match='光学图'):w.apply_recipe(recipe,show_message=False)
    assert w.roi_shapes==original


def test_ui_mark_application_repeat_guard_undo_and_recipe(ui):
    w=ui;original_z=w.df_raw.Z.to_numpy().copy()
    box(w,'north',[3.7,4.3,4.8,5.4]);box(w,'south',[3.6,4.3,.5,1.1])
    w._preview_image_marks();wait_task(w)
    assert w._image_location_preview is not None,w.image_mark_status.text()
    definition=copy.deepcopy(w._image_location_preview['value']);w._commit_image_marks()
    assert len(w.transform_pipeline)==1 and w.transform_pipeline[0].startswith('MARK2D(')
    np.testing.assert_array_equal(w.get_final_transformed_data(w.df_raw)[2],original_z)
    assert not w.btn_image_mark_apply.isEnabled()
    w._commit_image_marks();assert len(w.transform_pipeline)==1
    w.undo_processing();assert not w.transform_pipeline
    w.redo_processing();assert len(w.transform_pipeline)==1
    recipe=w._current_recipe_dict()
    from surface_analyzer.recipe_library import validate_recipe
    validate_recipe(recipe)
    w.optical_overlay=OpticalOverlay(fixture_image(shift=(-5,10)),(0,8,0,6));w._sync_optical_controls()
    w.apply_recipe(recipe,remap_current_data=False,show_message=False)
    updated=decode_mark(w.transform_pipeline[0])
    assert updated['solution']['cx']==pytest.approx(definition['solution']['cx']+.1,abs=.008)
    assert len(w.transform_pipeline)==1


def test_ui_stale_preview_and_editor_are_safe(ui):
    w=ui;box(w,'region',[1,7,2,3]);w.image_region_inset.setValue(.02)
    w._preview_image_region();wait_task(w)
    assert w._image_location_preview
    w._append_transform('CW90');w._commit_image_region()
    assert not w.roi_shapes and not w.btn_image_region_apply.isEnabled()


def test_explicit_mark_identity_supports_reverse_orientation():
    d=marks();s=solve_marks(d['solution']['south'],d['solution']['north'])
    a=mark_matrix(s)
    p=a@np.array([[s['north']['cx'],s['south']['cx']],[s['north']['cy'],s['south']['cy']],[1,1]])
    np.testing.assert_allclose(p[0],0,atol=1e-12);assert p[1,0]>p[1,1]


def _blocking_decoder(progress=None):
    if progress:progress(20,'正在读取测试光学源')
    time.sleep(20)


def _progress_probe(progress=None):
    for p,s in [(10,'读取原始像素'),(50,'提取边界'),(90,'映射有效高度点')]:
        if progress:progress(p,s)
    return 42


def test_isolated_decoder_timeout_cancel_and_stage_progress():
    from surface_analyzer.workers import run_in_subprocess,TaskTimedOut,TaskCancelled
    stages=[]
    assert run_in_subprocess(_progress_probe,timeout_s=10,child_progress=True,progress=lambda p,s:stages.append((p,s)))==42
    assert any(s=='提取边界' for p,s in stages)
    start=time.monotonic()
    with pytest.raises(TaskTimedOut):run_in_subprocess(_blocking_decoder,timeout_s=.8,child_progress=True)
    assert time.monotonic()-start<4
    cancel=threading.Event();timer=threading.Timer(.8,cancel.set);timer.start();start=time.monotonic()
    try:
        with pytest.raises(TaskCancelled):run_in_subprocess(_blocking_decoder,timeout_s=10,cancel_event=cancel,child_progress=True)
    finally:timer.cancel()
    assert time.monotonic()-start<4


@pytest.mark.parametrize('kind',['plux_embedded','datx_embedded','asc_embedded'])
def test_native_embedded_pixels_without_loading_height(tmp_path,kind):
    im=fixture_image();image=np.zeros((30,40),np.uint8)
    if kind=='plux_embedded':
        import zipfile
        path=tmp_path/'source.plux';notes='LAYER_0.stack.raw'
        with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as f:
            f.writestr('Index.XML','<ROOT><GENERAL><IMAGE_SIZE_X>800</IMAGE_SIZE_X><IMAGE_SIZE_Y>600</IMAGE_SIZE_Y></GENERAL></ROOT>')
            f.writestr(notes,np.repeat(im[...,None],3,axis=2).tobytes())
    elif kind=='datx_embedded':
        import h5py
        path=tmp_path/'source.datx';notes='/Data/Intensity/fixture'
        with h5py.File(path,'w') as f:
            dataset=f.create_dataset(notes,data=im.astype(np.int32));dataset.attrs['No Data']=2147483647
    else:
        path=tmp_path/'source.asc';notes='ASC intensity'
        with path.open('w') as f:
            f.write('Zygo ASCII Data File - Format 2\n0 0\n0 0 800 600 1 255\n#\n')
            np.savetxt(f,im,fmt='%d');f.write('#\n')
    overlay=OpticalOverlay(image,(0,8,0,6),(str(path),),kind,notes=notes)
    before=path.read_bytes()
    with native_image(overlay) as original:
        c=detect_circle(original,overlay.base_extent,np.eye(3),[3.7,4.3,4.8,5.4])
        assert c['cx']==pytest.approx(4.005,abs=.008)
    assert path.read_bytes()==before


def test_new_region_supported_by_composite_snapshot_and_follow_rotation(ui):
    from surface_analyzer.composite_recipe import validate_single_snapshot
    from surface_analyzer.roi_tools import follow_rois
    w=ui;box(w,'region',[1,7,2,3]);w.image_region_inset.setValue(.02)
    w._preview_image_region();wait_task(w);w._commit_image_region()
    recipe=w._current_recipe_dict();validate_single_snapshot(recipe)
    roi=w.roi_shapes[0];rotated=follow_rois([roi],37.,0.,0.)[0]
    point=np.array([[4.005],[2.505],[1.]])
    x,y,z,a=evaluate_pose(point[0],point[1],np.array([0.]),['RZ(37,0,0)'],return_affine=True)
    assert region_point_mask(x,y,rotated)[0]==region_point_mask(point[0],point[1],roi)[0]


def test_mark_frame_moves_existing_xy_regions_and_inverse_restores_membership(ui):
    from surface_analyzer.roi_tools import transform_xy_rois
    w=ui;box(w,'region',[1,7,2,3]);w.image_region_inset.setValue(.02)
    w._preview_image_region();wait_task(w);w._commit_image_region()
    indices=w.active_idx.copy();raw=w.df_raw.copy(deep=True)
    box(w,'north',[3.7,4.3,4.8,5.4]);box(w,'south',[3.6,4.3,.5,1.1]);w._preview_image_marks();wait_task(w);w._commit_image_marks()
    np.testing.assert_array_equal(w.active_idx,indices)
    assert w.df_raw.equals(raw) and decode_mark(w.transform_pipeline[0])['follow_rois']
    w.undo_transform();np.testing.assert_array_equal(w.active_idx,indices)


def test_native_counts_nodata_masked_before_float32_conversion(tmp_path):
    import h5py
    im=fixture_image().astype(np.int32);im[480:490,370:431]=2147483647
    path=tmp_path/'counts.datx'
    with h5py.File(path,'w') as f:
        d=f.create_dataset('/Data/Intensity/fixture',data=im);d.attrs['No Data']=np.int32(2147483647)
    overlay=OpticalOverlay(np.zeros((30,40),np.uint8),(0,8,0,6),(str(path),),'datx_embedded',notes='/Data/Intensity/fixture')
    with native_image(overlay) as original:
        circle=detect_circle(original,overlay.base_extent,np.eye(3),[3.7,4.3,4.8,5.4])
    assert circle['cx']==pytest.approx(4.005,abs=.008)


def test_optical_search_available_with_empty_effective_height_roi(ui):
    w=ui;w.active_idx=None
    box(w,'region',[1,7,2,3])
    assert w._image_location_searches['region']==[1.,7.,2.,3.]
    assert w.active_idx is None


def test_workspace_snapshot_restores_existing_regions_and_pose_without_image(ui):
    from unittest.mock import patch
    w=ui;definition=marks();w._append_transform(encode_mark(definition))
    roi=detect(frame=mark_matrix(definition['solution']),bounds=[-3.,3.,-1.,-.1]);w._add_roi_shape(roi)
    recipe=copy.deepcopy(w._current_recipe_dict());indices=w.active_idx.copy();pose=list(w.transform_pipeline)
    w._clear_optical_image()
    with patch.object(w,'_prepare_image_location_recipe',side_effect=AssertionError('Snapshot must not rerun recognition')):
        w.apply_recipe(recipe,remap_current_data=False,show_message=False,file_workspace=True)
    np.testing.assert_array_equal(w.active_idx,indices)
    assert w.transform_pipeline==pose and len(w.roi_shapes)==1
    assert not w.btn_image_location.isEnabled()


def test_new_optical_source_clears_old_result_text(ui):
    w=ui;w.image_region_status.setText('OLD_REGION_RESULT');w.image_mark_status.setText('OLD_MARK_CENTRES')
    w.optical_overlay=OpticalOverlay(fixture_image(shift=(2,3)),(0,8,0,6));w._sync_optical_controls()
    assert 'OLD_' not in w.image_region_status.text() and 'OLD_' not in w.image_mark_status.text()
    assert not w.btn_image_region_apply.isEnabled() and not w.btn_image_mark_apply.isEnabled()


def test_wrapped_results_expand_instead_of_clipping():
    from PyQt6.QtWidgets import QApplication
    from surface_analyzer.image_location_tools import _ImageResultLabel
    app=QApplication.instance() or QApplication([])
    label=_ImageResultLabel('')
    for width in (320,160,420):
        label.resize(width,20)
        label.setText('北孔心 (20.00040, 25.50035) mm\n圆拟合 RMS 北/南：11.478/11.962 µm\n确认前请核对原点、孔距与 Rz 校正角度。')
        label.show();app.processEvents()
        assert label.height()>=label.heightForWidth(label.width())
    label.close()


def test_fizeau_weak_texture_under_moving_fringes():
    y, x = np.indices((180, 360))
    target = (abs(y-90)<23) & (abs(x-180)<132)
    spec = dict(method='fizeau', sensitivity=1.2, bounds=[10,350,10,170],
                inset_mm=0., exclude_holes=False)
    for phase in (0., 1.7):
        fringes = 60+24*np.cos(.31*x+.18*y+phase)
        with pytest.raises(ValueError):
            detect_region(fringes, (0,360,0,180), np.eye(3), spec)
        signal = 3*np.sin(x*1.4)*np.cos(y*1.3)
        image = np.round(fringes + signal*target)
        result = detect_region(image, (0,360,0,180), np.eye(3), spec)
        assert abs(result['cx']-180)<4 and abs(result['cy']-90)<4
        assert .80 < result['recognition_summary']['pixels']/target.sum() < 1.30
        assert result['recognition']['method']=='fizeau'


def test_location_collapses_after_tab_switch_and_image_removal(ui):
    from PyQt6.QtWidgets import QFrame
    from PyQt6.QtTest import QTest
    w = ui
    w.resize(1650, 1040)
    w.show()
    w.workflow_tabs.setCurrentIndex(2)
    page = w.workflow_tabs.currentWidget().widget()
    section = page.findChildren(QFrame, 'inspectorSection')[0]
    QTest.qWait(200)
    initial = section.height()
    for tab in (1, 0):
        w.btn_image_location.click()
        w.image_location_tabs.setCurrentIndex(tab)
        QTest.qWait(150)
        assert section.height() > initial + 80
        if tab:
            w.btn_image_location.click()
        else:
            w.optical_overlay = None
            w._sync_optical_controls()
        QTest.qWait(150)
        assert w.image_location_tabs.isHidden()
        assert section.height() <= section.sizeHint().height() + 4
        assert section.y() <= 12
