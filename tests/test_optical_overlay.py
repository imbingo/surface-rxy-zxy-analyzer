import json
import threading
import zipfile
from copy import deepcopy
import numpy as np
import pandas as pd
import pytest
from PIL import Image
from PyQt6.QtCore import QSettings
from PyQt6.QtWidgets import QApplication
from surface_analyzer.format_extensions import ReadContext
from surface_analyzer.optical_overlay import OpticalOverlay,grid_extent,load_external_image
from surface_analyzer.pose_operations import evaluate_pose,rz_action,LEGACY_ACTIONS,HEIGHT_FLIPS
from surface_analyzer.readers import plux,fizeau_asc
from surface_analyzer.workers import TaskCancelled


def make_plux(path, optical=True):
    h,w=32,40
    yy,xx=np.mgrid[:h,:w]
    z=(100+xx*.3-yy*.2).astype('<f4')
    z[:3]=np.nan;z[:,:4]=np.nan
    z[(xx-20)**2+(yy-15)**2<9]=np.nan
    image=np.full((h,w,3),190,np.uint8);image[~np.isfinite(z)]=30
    xml=f'<ROOT><GENERAL><IMAGE_SIZE_X>{w}</IMAGE_SIZE_X><IMAGE_SIZE_Y>{h}</IMAGE_SIZE_Y><FOV_X>100</FOV_X><FOV_Y>150</FOV_Y></GENERAL><LAYER_0><FILENAME_Z>LAYER_0.raw</FILENAME_Z></LAYER_0></ROOT>'
    with zipfile.ZipFile(path,'w') as archive:
        archive.writestr('index.xml',xml);archive.writestr('LAYER_0.raw',z.tobytes())
        if optical:archive.writestr('LAYER_0.stack.raw',image.tobytes())
    return z,image


def make_asc(path, *, intensity=True):
    # The intensity FOV is larger, with an independently positioned phase crop.
    header=['Zygo ASCII Data File - Format 2','0 3 0 0 "date"',
            '0 0 10 8 1 255' if intensity else '0 0 0 0 0 255','2 3 5 4','""','""','""',
            '0 0.5 6.328e-7 0 1 0 0.0001 0','10 8','0 0 0 0','0 0 0 0','0 0 0 0','0 0 0 0','0 0 0 0']
    phase=np.arange(20,dtype=np.int64);phase[-1]=2147483640
    image=np.arange(80)
    text='\n'.join(header)+'\n#\n'+(' '.join(map(str,image))+'\n' if intensity else '')+'#\n'+' '.join(map(str,phase))+'\n#\n'
    path.write_text(text)
    return phase


@pytest.mark.parametrize('optical',[True,False])
def test_plux_complete_grid_nan_borders_and_optional_image(tmp_path,optical):
    path=tmp_path/'test.plux';z,image=make_plux(path,optical)
    result=plux.read(path,ReadContext())
    np.testing.assert_allclose(result['z'],z*.001,atol=1e-8,equal_nan=True)
    assert result['pitch_x_mm']==.1 and result['pitch_y_mm']==.15
    assert (result['optical_image'] is not None)==optical
    if optical:np.testing.assert_array_equal(result['optical_image'],image)
    assert grid_extent(z.shape,(.1,.15))==(-.05,3.95,-.075,4.725)


@pytest.mark.parametrize('intensity',[True,False])
def test_asc_calibration_and_separate_camera_origins(tmp_path,intensity):
    path=tmp_path/'test.asc';raw=make_asc(path,intensity=intensity)
    result=fizeau_asc.read(path,ReadContext())
    expected=raw.astype(float)*(.5*6.328e-7*1000/4096);expected[-1]=np.nan
    np.testing.assert_allclose(result['z'].ravel(),expected,equal_nan=True)
    assert result['origin_xy_mm']==pytest.approx([.2,.3])
    if intensity:assert result['optical_extent']==pytest.approx([-.05,.95,-.05,.75])
    else:assert result['optical_image'] is None


def test_asc_reject_truncation_missing_scale_and_bad_numbers(tmp_path):
    path=tmp_path/'bad.asc';make_asc(path)
    original=path.read_text()
    for bad in [original.rsplit('#',1)[0],original.replace('0.0001','0'),original.replace('2147483640','bad')]:
        path.write_text(bad)
        with pytest.raises(ValueError):fizeau_asc.read(path,ReadContext())


def test_cancel_and_bounded_texture(tmp_path):
    path=tmp_path/'large.png';Image.new('RGB',(4096,2048),'gray').save(path)
    image,size=load_external_image(path)
    assert size==(4096,2048) and image.shape==(1024,2048,3)
    event=threading.Event();event.set()
    with pytest.raises(TaskCancelled):load_external_image(path,cancel_event=event)
    with pytest.raises(TaskCancelled):plux.read(path,ReadContext(cancel_event=event))


@pytest.mark.parametrize('action',sorted(LEGACY_ACTIONS|HEIGHT_FLIPS)+[rz_action(37.5,2,-3)])
def test_affine_matches_full_irregular_cloud_after_rotated_bounds(action):
    x=np.array([-4.,2.,3.,0.]);y=np.array([0.,5.,-3.,2.]);z=np.arange(4.)
    pipeline=[rz_action(45,0,0),action,'ORIGIN(0,0)','TURNOVER_Y']
    tx,ty,tz,matrix=evaluate_pose(x,y,z,pipeline,return_affine=True)
    expected=matrix@np.vstack((x,y,np.ones(len(x))))
    np.testing.assert_allclose(expected[:2],np.vstack((tx,ty)),atol=1e-12)
    assert (tx.max()+tx.min())/2==pytest.approx(0,abs=1e-12)


@pytest.fixture
def window(tmp_path,monkeypatch):
    from surface_analyzer.app import SurfaceAnalyzerPro
    monkeypatch.setenv('LOCALAPPDATA',str(tmp_path))
    app=QApplication.instance() or QApplication([])
    w=SurfaceAnalyzerPro(settings=QSettings(str(tmp_path/'settings.ini'),QSettings.Format.IniFormat))
    yield w,app
    w.close();app.processEvents()


def test_builtin_import_optical_display_isolation_and_roi(window,tmp_path):
    w,app=window;path=tmp_path/'test.plux';make_plux(path)
    assert w.load_path(path)
    assert w.import_info['builtin_instrument']=='sensofar_plux'
    assert w.optical_overlay is not None
    original=w.df_raw.copy(deep=True);idx=w.active_idx.copy();metrics=deepcopy(w.last_metrics)
    for mode in ('optical','height','overlay'):
        w.optical_mode.setCurrentIndex(w.optical_mode.findData(mode));w.optical_alpha.setValue(27)
        app.processEvents()
        pd.testing.assert_frame_equal(w.df_raw,original)
        np.testing.assert_array_equal(w.active_idx,idx);assert w.last_metrics==metrics
    # ROI intentionally selects the real height points, not pixels of the image.
    w._add_roi_shape(dict(type='circle',view='XY',cx=2,cy=2.25,radius=.7))
    assert 0<len(w.active_idx)<len(idx)
    assert w.optical_overlay.base_extent==(-.05,3.95,-.075,4.725)
    before=w.optical_overlay
    w._append_transform(rz_action(27,0,0));app.processEvents()
    assert w.optical_overlay is before
    pd.testing.assert_frame_equal(w.df_raw,original)
    w.reset_all(confirm=False);assert w.optical_overlay is None


def test_asc_builtin_units_and_new_file_reset(window,tmp_path):
    w,app=window;path=tmp_path/'test.asc';raw=make_asc(path)
    w.input_layout_mode='sensofar_plux' # recognized instrument headers win over the previous file type
    assert w.load_path(path)
    assert w.import_info['builtin_instrument']=='fizeau_asc'
    assert w.df_raw.X.min()==pytest.approx(.2)
    assert w.df_raw.Y.min()==pytest.approx(.3)
    assert w.df_raw.Z.max()==pytest.approx(18*.5*6.328e-7*1000/4096)
    assert w.optical_overlay.base_extent==pytest.approx([-.05,.95,-.05,.75])
    other=tmp_path/'height_only.plux';make_plux(other,False)
    assert w.load_path(other)
    assert w.optical_overlay is None
    w._clear_workspace_display();assert w.optical_overlay is None


def test_close_guard_degenerate_roi_and_zdown_sign(window,tmp_path):
    from surface_analyzer.roi_geometry import geometry_mask
    w,app=window;path=tmp_path/'test.plux';make_plux(path);assert w.load_path(path)
    assert not geometry_mask(np.array([0.]),np.array([0.]),dict(type='line',cx=0,cy=0,x2=0,y2=0,band_width=1)).any()
    w._closing_after_task=True;assert w._roi_task_busy();w._closing_after_task=False
    w.df_raw['_z_down']=w.df_raw.Z-.01
    raw=w.df_raw['_z_down'].to_numpy().copy()
    for pipeline,sign in [(['FLIPZ'],-1),(['TURNOVER_X','TURNOVER_Y'],1),(['FLIPX'],1)]:
        w.transform_pipeline=pipeline;w._trans_cache_key=None
        record=w._current_gap_record()
        np.testing.assert_allclose(record['z_down'],sign*raw[w.active_idx])
    np.testing.assert_array_equal(raw,w.df_raw['_z_down'])


def test_external_link_alignment_and_workspace_state(window,tmp_path,monkeypatch):
    from PyQt6.QtWidgets import QFileDialog
    from surface_analyzer.optical_overlay import alignment_affine
    from surface_analyzer.workspace_cache import snapshot_bytes
    w,app=window;path=tmp_path/'height.plux';make_plux(path,False);assert w.load_path(path)
    photo=tmp_path/'photo.png';Image.new('RGB',(80,64),'gray').save(photo)
    before=w.df_raw.copy();metrics=deepcopy(w.last_metrics);indices=w.active_idx.copy()
    monkeypatch.setattr(QFileDialog,'getOpenFileName',lambda *a,**k:(str(photo),''))
    def run_task(name,task,success,*args,**kwargs):
        success(task(lambda *a:None,threading.Event()));return True
    monkeypatch.setattr(w,'_run_background_task',run_task)
    w._choose_optical_image()
    assert w.optical_overlay.source_kind=='external_single'
    assert w.optical_overlay.mapping_status.startswith('待确认')
    assert w.optical_overlay.base_extent==(-.05,3.95,-.075,4.725)
    for pipeline in [[],['RZ(37.5,0,0)','ORIGIN(0,0)','TURNOVER_X']]:
        w.transform_pipeline=pipeline;w._trans_cache_key=None
        w.optical_options.update(dx=.2,dy=-.3,angle=13,sx=1.1,sy=.9,flip_y=True)
        w._render_optical_overlay()
        expected=w._optical_pose()@alignment_affine(w.optical_overlay.base_extent,dx=.2,dy=-.3,angle=13,sx=1.1,sy=.9,flip_y=True)
        artist=w.xy_raster.optical_artist
        raw=np.array([[0.,0.],[1.,2.]])
        displayed=artist.get_transform().transform(raw)
        projected=(expected@np.column_stack((raw,np.ones(2))).T).T[:,:2]
        np.testing.assert_allclose(displayed,w.canvas.ax_xy.transData.transform(projected),atol=1e-9)
    pd.testing.assert_frame_equal(before,w.df_raw)
    assert metrics==w.last_metrics;np.testing.assert_array_equal(indices,w.active_idx)
    assert snapshot_bytes(w.optical_overlay)>=w.optical_overlay.image.nbytes
    assert 'optical' not in json.dumps(w._current_recipe_dict()).lower()


def test_asc_preserves_large_encoded_integer_precision(tmp_path):
    path=tmp_path/'precision.asc';make_asc(path)
    text=path.read_text().replace('0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 2147483640', '16777216 16777217 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 2147483640')
    path.write_text(text)
    result=fizeau_asc.read(path,ReadContext())
    assert result['z'].flat[1]-result['z'].flat[0]==pytest.approx(.5*6.328e-7*1000/4096,rel=1e-8)


def test_cleared_axes_detaches_optical_artist_safely(window,tmp_path):
    w,app=window;path=tmp_path/'test.plux';make_plux(path);assert w.load_path(path)
    artist=w.xy_raster.optical_artist
    w.canvas.ax_xy.clear()
    assert artist.axes is None
    w._clear_optical_image()
    assert w.xy_raster.optical_artist is None


def test_unmapped_new_file_cannot_repaint_previous_optical(window,tmp_path,monkeypatch):
    w,app=window;path=tmp_path/'test.plux';make_plux(path);assert w.load_path(path)
    w.xy_raster.timer.stop()
    other=tmp_path/'unmapped.csv';other.write_text('1,2,3\n4,5,6\n7,8,9\n')
    w.input_layout_mode='point_table'
    monkeypatch.setattr(w,'_workflow_notice',lambda *a,**k:None)
    assert w.load_path(other)
    assert w.df_raw is None and w.import_info['mapping_required']
    assert w.optical_overlay is None and w.xy_raster.optical_artist is None
    assert w.xy_raster.source is None


def make_zygo_xyz(path):
    ox,oy,w,h=7,11,9,8
    header=['Zygo XYZ Data File - Format 1','0 3 0 0 "test"',f'0 0 {w} {h} 0 255',f'{ox} {oy} {w} {h}',
        '""','""','""','0 0.5 6.328e-7 0 1 0 0.0001 0','20 25','0 0 0 0','0 0 0 0','0 0','1 5 0','#']
    lines=[]
    for r in range(h):
        for c in range(w):
            value=f'{1+c*.1+r*.2:.3f}' if 2<=c<7 and 2<=r<6 else 'No Data'
            lines.append(f'{ox+c} {oy+r} {value}')
    path.write_text('\n'.join(header+lines+['#'])+'\n')


@pytest.mark.parametrize('sampled',[False,True])
def test_xyz_nodata_preserves_full_grid_before_sampling(window,tmp_path,sampled):
    w,app=window;path=tmp_path/'border.xyz';make_zygo_xyz(path)
    w.input_layout_mode='zygo_xyz';w.pitch_source='auto';w.auto_sample_large_text=sampled
    w.large_text_import_limit=8 if sampled else 1000
    frame=w._read_table(path)
    assert w.import_info['missing_points']==52
    grid=w.import_info['source_grid']
    assert grid['shape']==[8,9] and grid['origin']==[0.,0.]
    assert grid['pitch']==pytest.approx([.1,.1])
    assert len(frame)<20 if sampled else len(frame)==72
    assert grid_extent(grid['shape'],grid['pitch'],grid['origin'])==pytest.approx([-.05,.85,-.05,.75])
    camera=w.import_info['camera_grid']
    assert camera['shape']==[25,20]
    assert grid_extent(camera['shape'],camera['pitch'],camera['origin'])==pytest.approx([-.75,1.25,-1.15,1.35])


def test_xyz_nodata_does_not_shrink_linked_camera_image(window,tmp_path,monkeypatch):
    from PyQt6.QtWidgets import QFileDialog
    w,app=window;path=tmp_path/'border.xyz';make_zygo_xyz(path)
    w.input_layout_mode='zygo_xyz';w.pitch_source='auto';w.auto_sample_large_text=False
    assert w.load_path(path)
    assert len(w.absolute_raw_df)==72 and len(w.df_raw)==20
    assert np.isfinite(w.df_raw.Z).all() and w.df_raw.X.min()==pytest.approx(.2)
    before=w.active_idx.copy();metrics=deepcopy(w.last_metrics)
    photo=tmp_path/'full-camera.png';Image.new('L',(20,25),150).save(photo)
    monkeypatch.setattr(QFileDialog,'getOpenFileName',lambda *a,**k:(str(photo),''))
    def run_task(name,task,success,*args,**kwargs):
        success(task(lambda *a:None,threading.Event()));return True
    monkeypatch.setattr(w,'_run_background_task',run_task)
    w._choose_optical_image()
    assert w.optical_overlay.base_extent==pytest.approx([-.75,1.25,-1.15,1.35])
    assert w.optical_overlay.mapping_status.startswith('网格尺寸匹配')
    assert metrics==w.last_metrics;np.testing.assert_array_equal(before,w.active_idx)


def test_generic_pixel_nodata_bounds_saved_before_z_drop(window,tmp_path,monkeypatch):
    w,app=window;path=tmp_path/'pixels.csv'
    lines=['PixelX,PixelY,Z (mm)']
    for r in range(4):
        for c in range(5):
            value=str(1+c*.1+r*.2) if 0<r<3 and 0<c<4 else 'No Data'
            lines.append(f'{10+c},{20+r},{value}')
    path.write_text('\n'.join(lines))
    w.input_layout_mode='pixel_xy';w.pitch_source='manual'
    w.height_matrix_pitch_x_um=100.;w.height_matrix_pitch_y_um=200.
    w.pixel_origin_x=10.;w.pixel_origin_y=20.;w.auto_sample_large_text=False
    monkeypatch.setattr(w,'_workflow_notice',lambda *a,**k:None)
    assert w.load_path(path)
    assert len(w.df_raw)==6
    grid=w.import_info['source_grid']
    assert grid['shape']==[4,5] and grid['origin']==[0.,0.]
    assert grid['pitch']==pytest.approx([.1,.2])


def test_native_plux_drag_drop_and_append_work_without_extension(window,tmp_path,monkeypatch):
    import time
    from PyQt6.QtCore import QMimeData,QPoint,QPointF,QUrl,Qt
    from PyQt6.QtGui import QDragEnterEvent,QDropEvent
    from surface_analyzer.format_extensions import FormatRegistry
    from surface_analyzer.composite_recipe import supported_suffixes
    w,app=window;path=tmp_path/'wafer.PLUX';make_plux(path)
    monkeypatch.setattr(FormatRegistry,'entries',lambda self:[])
    assert FormatRegistry().reader_for('.plux') is None
    assert '.plux' in supported_suffixes()
    assert '*.plux' in FormatRegistry().file_filter()
    assert w._is_supported_drop_file(str(path))
    mime=QMimeData();mime.setUrls([QUrl.fromLocalFile(str(path))])
    enter=QDragEnterEvent(QPoint(10,10),Qt.DropAction.CopyAction,mime,Qt.MouseButton.LeftButton,Qt.KeyboardModifier.NoModifier)
    w.dragEnterEvent(enter);assert enter.isAccepted()
    drop=QDropEvent(QPointF(10,10),Qt.DropAction.CopyAction,mime,Qt.MouseButton.LeftButton,Qt.KeyboardModifier.NoModifier)
    w.dropEvent(drop);assert drop.isAccepted()
    deadline=time.monotonic()+40
    while w._task_thread is not None or w._pending_sigma_reanalysis:
        assert time.monotonic()<deadline
        app.processEvents();time.sleep(.005)
    app.processEvents()
    assert [entry.path for entry in w._workspace_files]==[path]
    assert w.import_info['builtin_instrument']=='sensofar_plux'
    assert w.optical_overlay is not None and w.last_metrics is not None


def test_folder_preview_includes_native_plux_without_extension(window,tmp_path,monkeypatch):
    from PyQt6.QtWidgets import QDialog,QListWidget
    from surface_analyzer.format_extensions import FormatRegistry
    w,app=window;path=tmp_path/'wafer.plux';make_plux(path)
    Image.new('RGB',(40,32)).save(tmp_path/'optical.png')
    monkeypatch.setattr(FormatRegistry,'entries',lambda self:[])
    listed=[];appended=[]
    def execute(dialog):
        listing=dialog.findChild(QListWidget)
        listed.extend(listing.item(i).text() for i in range(listing.count()))
        return QDialog.DialogCode.Accepted
    monkeypatch.setattr(QDialog,'exec',execute)
    monkeypatch.setattr(w,'append_workspace_files',lambda paths:appended.extend(paths))
    monkeypatch.setattr('surface_analyzer.mixins.file_workspace.remember_dialog_path',lambda *a,**k:None)
    w._preview_workspace_folder(tmp_path)
    assert listed==['wafer.plux'] and appended==[path]


@pytest.mark.parametrize('descending',[False, True])
def test_external_png_negative_matrix_pitch(window,tmp_path,monkeypatch,descending):
    from PyQt6.QtWidgets import QFileDialog
    from surface_analyzer.optical_overlay import alignment_affine
    w,app=window
    w.input_layout_mode='height_matrix'
    w.pitch_source='manual'
    w.height_matrix_pitch_x_um=w.height_matrix_pitch_y_um=10
    path=tmp_path/'height.csv'
    path.write_text('Y/X(mm),6,4,2\n9,1,2,3\n7,4,5,6\n5,7,8,9\n' if descending else
                    '1,2,3\n4,5,6\n7,8,9\n')
    assert w.load_path(path)
    photo=tmp_path/'same.png'
    Image.fromarray(np.arange(9,dtype=np.uint8).reshape(3,3)).save(photo)
    monkeypatch.setattr(QFileDialog,'getOpenFileName',lambda *a,**k:(str(photo),''))
    def run(name,task,accept,*args,**kwargs):
        accept(task(lambda *a:None,threading.Event()))
    monkeypatch.setattr(w,'_run_background_task',run)
    w._choose_optical_image()
    extent=w.optical_overlay.base_extent
    left,right,bottom,top=extent
    assert left<right and bottom<top
    m=alignment_affine(extent,flip_x=w.optical_options['flip_x'],flip_y=w.optical_options['flip_y'])
    center=m @ [left+(right-left)/6,bottom+(top-bottom)/6,1]
    np.testing.assert_allclose(center[:2],(6,9) if descending else (0,.02),atol=1e-12)
