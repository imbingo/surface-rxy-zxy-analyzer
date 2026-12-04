import os,time
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pytest
from PyQt6.QtCore import QSettings,Qt,QEvent
from PyQt6.QtWidgets import QApplication,QLineEdit,QDialog,QVBoxLayout
from PyQt6.QtTest import QTest
from surface_analyzer.app import SurfaceAnalyzerPro
from surface_analyzer import edit_history


def wait(app,w):
    end=time.monotonic()+45
    while w._task_thread is not None or w._pending_sigma_reanalysis:
        assert time.monotonic()<end
        app.processEvents();time.sleep(.005)
    app.processEvents()


@pytest.fixture
def loaded(tmp_path):
    app=QApplication.instance() or QApplication([])
    w=SurfaceAnalyzerPro(settings=QSettings(str(tmp_path/'settings.ini'),QSettings.Format.IniFormat))
    from matplotlib import rcParams
    rcParams['font.sans-serif']=['Microsoft YaHei','Noto Sans CJK JP','DejaVu Sans']
    x,y=np.meshgrid(np.arange(10.),np.arange(9.))
    path=tmp_path/'points.csv'
    np.savetxt(path,np.c_[x.ravel(),y.ravel(),(.5+.001*x+.002*y).ravel()],delimiter=',',header='X (mm),Y (mm),Z (mm)',comments='')
    w.resize(1530,960);w.show();w.load_path(path);wait(app,w)
    w.activateWindow();app.processEvents()
    yield app,w,path
    wait(app,w);w.close();w.deleteLater();app.sendPostedEvents(None,QEvent.Type.DeferredDelete);app.processEvents()


def test_mixed_actions_restore_parameters_points_and_metrics_and_branch(loaded):
    app,w,path=loaded
    original=dict(w.last_metrics);indices=w.active_idx.copy();raw=w.df_raw
    w.add_rot180();wait(app,w)
    w.cb_filter.setCurrentIndex(4);wait(app,w)
    w._add_roi_shape(dict(type='rect',view='XY',cx=4,cy=4,width=5,height=5));wait(app,w)
    roi_points=w.active_idx.copy();roi_metrics=dict(w.last_metrics)
    w.temp_selected_mask=np.zeros(len(w.df_raw),bool);w.temp_selected_mask[roi_points[0]]=True
    w.pending_delete_operation=w._build_manual_delete_operation('XY',-5,-5,-3,-3)
    w.apply_manual_deletion();wait(app,w)
    deleted=w.manual_mask.copy();assert not deleted[roi_points[0]]
    h=w._current_history();assert len(h.undo)==4
    w.undo_processing();wait(app,w)
    assert w.manual_mask.all() and w.manual_delete_operations==[]
    np.testing.assert_array_equal(w.active_idx,roi_points)
    assert w.last_metrics==roi_metrics
    if out:=os.environ.get('HISTORY_QA_SCREENSHOTS'):
        root=Path(out);root.mkdir(parents=True,exist_ok=True)
        for mode in ('light','dark'):
            w.set_theme_preference(mode,persist=False);app.processEvents()
            end=time.monotonic()+10
            while w.xy_raster.result is None and time.monotonic()<end:
                app.processEvents();time.sleep(.01)
            assert w.xy_raster.result is not None
            w._show_status('已撤销：删点（1 点）',6000);app.processEvents()
            assert w.grab().save(str(root/f'undo-delete-{mode}.png'))
            menu=w.btn_other.menu();menu.popup(w.btn_other.mapToGlobal(w.btn_other.rect().bottomLeft()));app.processEvents()
            assert menu.grab().save(str(root/f'history-menu-{mode}.png'));menu.hide()
        w.set_theme_preference('light',persist=False)
    w.undo_processing();wait(app,w);assert not w.roi_shapes
    w.undo_processing();wait(app,w);assert w.cb_filter.currentIndex()==0
    w.undo_processing();wait(app,w)
    assert w.transform_pipeline==[] and w.last_metrics==original
    np.testing.assert_array_equal(w.active_idx,indices)
    for _ in range(4):w.redo_processing();wait(app,w)
    np.testing.assert_array_equal(w.manual_mask,deleted)
    assert w.df_raw is raw
    w.undo_processing();wait(app,w);w.add_flipx();wait(app,w)
    assert not h.redo


def test_shortcuts_respect_text_editors_dialogs_and_busy_state(loaded):
    app,w,_=loaded
    w.add_cw90();wait(app,w)
    canvas=w.canvas._canvases[0];canvas.setFocus();app.processEvents()
    QTest.keyClick(canvas,Qt.Key.Key_Z,Qt.KeyboardModifier.ControlModifier);wait(app,w)
    assert w.transform_pipeline==[]
    QTest.keyClick(canvas,Qt.Key.Key_Z,Qt.KeyboardModifier.ControlModifier|Qt.KeyboardModifier.ShiftModifier);wait(app,w)
    assert w.transform_pipeline==['CW90']
    editor=QLineEdit(w);editor.show();editor.setFocus();app.processEvents();QTest.keyClicks(editor,'abc')
    QTest.keyClick(editor,Qt.Key.Key_Z,Qt.KeyboardModifier.ControlModifier)
    assert editor.text()=='' and w.transform_pipeline==['CW90']
    d=QDialog(w);lay=QVBoxLayout(d);other=QLineEdit();lay.addWidget(other);d.show();other.setFocus();app.processEvents()
    QTest.keyClick(other,Qt.Key.Key_Z,Qt.KeyboardModifier.ControlModifier)
    assert w.transform_pipeline==['CW90'];d.close();d.deleteLater();w.activateWindow();app.processEvents()
    with patch.object(w,'_processing_history_busy',return_value=True):w.undo_processing()
    assert w.transform_pipeline==['CW90']
    canvas.setFocus();app.processEvents()
    with patch.object(w,'_fit_all_plot_views') as fit:
        QTest.keyClick(canvas,Qt.Key.Key_F);assert fit.call_count==1
    w.btn_point_query.setChecked(True)
    QTest.keyClick(canvas,Qt.Key.Key_Escape);assert not w.btn_point_query.isChecked()
    with patch.object(w,'export_file_workspace') as save:
        QTest.keyClick(canvas,Qt.Key.Key_S,Qt.KeyboardModifier.ControlModifier);assert save.call_count==1


def test_per_file_history_survives_cache_switch_and_eviction(loaded,tmp_path):
    app,w,path=loaded
    other=tmp_path/'other.csv';other.write_bytes(path.read_bytes())
    w.append_workspace_files([path,other]);wait(app,w)
    w._switch_workspace_item(w._workspace_list.item(0));wait(app,w)
    w.add_flipx();wait(app,w)
    w.cb_filter.setCurrentIndex(4);wait(app,w)
    w._add_roi_shape(dict(type='rect',view='XY',cx=4,cy=4,width=5,height=5));wait(app,w)
    operation=w._build_manual_delete_operation('XY',1.9,1.9,3.1,3.1)
    w.pending_delete_operation=operation
    w.temp_selected_mask=w._manual_delete_mask_for_operation(operation,w.manual_mask)
    w.apply_manual_deletion();wait(app,w)
    h=w._current_history()
    w._switch_workspace_item(w._workspace_list.item(1));wait(app,w)
    assert not w._current_history().undo
    w.add_flipy();wait(app,w)
    w._workspace_cache.clear()
    w._switch_workspace_item(w._workspace_list.item(0));wait(app,w)
    assert w._current_history() is h
    w.undo_processing();wait(app,w);assert w.manual_mask.all()
    w.undo_processing();wait(app,w);assert not w.roi_shapes
    w.undo_processing();wait(app,w);assert w.cb_filter.currentIndex()==0
    w.undo_processing();wait(app,w);assert not w.transform_pipeline
    w._switch_workspace_item(w._workspace_list.item(1));wait(app,w)
    w.undo_processing();wait(app,w);assert not w.transform_pipeline


def test_recipe_load_clears_history_and_memory_is_bounded(loaded,monkeypatch):
    app,w,_=loaded
    raw=w.df_raw
    w.add_flipx();w.add_flipy()
    assert len(w._current_history().undo)==2
    recipe=w._current_recipe_dict();w.apply_recipe(recipe,show_message=False);wait(app,w)
    assert not w._current_history().undo
    monkeypatch.setattr(edit_history,'BUDGET_BYTES',300)
    w.add_flipy();wait(app,w)
    assert not w._current_history().undo
    # Processing history contains only settings and masks, not the source DataFrame.
    assert all(not hasattr(value,'columns') for value in w._current_history().current.values())


def test_three_million_points_history_shares_masks_and_never_copies_cloud(loaded):
    import pandas as pd
    app,w,_=loaded
    wait(app,w)
    n=3_000_000
    w.df_raw=pd.DataFrame({'X':np.zeros(n),'Y':np.zeros(n),'Z':np.ones(n)})
    w.manual_mask=np.ones(n,dtype=bool)
    w.transform_pipeline=[];w.manual_delete_operations=[]
    w._history_sync()
    raw=w.df_raw;mask=w.manual_mask
    for i in range(40):
        w.transform_pipeline.append('FLIPX');w._history_sync()
    h=w._current_history()
    assert len(h.undo)==32 and w.df_raw is raw
    assert all(entry[1]['mask'] is mask for entry in h.undo)
    assert h.current['mask'] is mask


def test_legacy_delete_fallback_runs_with_progress_and_cancel_preserves_state(loaded):
    from surface_analyzer.workers import TaskCancelled
    app,w,_=loaded
    for bounds in [(-.1,-.1,1.1,1.1),(1.9,1.9,3.1,3.1)]:
        op=w._build_manual_delete_operation('XY',*bounds)
        w.pending_delete_operation=op
        w.temp_selected_mask=w._manual_delete_mask_for_operation(op,w.manual_mask)
        w.apply_manual_deletion();wait(app,w)
    before=w.manual_mask.copy();ops=list(w.manual_delete_operations)
    w._manual_delete_mask_history=[]
    w._current_history().undo.clear();w._current_history().redo.clear()
    with patch('surface_analyzer.workers.run_cancelable_dialog',side_effect=TaskCancelled):
        w.undo_manual_deletion()
    np.testing.assert_array_equal(w.manual_mask,before)
    assert w.manual_delete_operations==ops
    w.undo_manual_deletion();wait(app,w)
    assert len(w.manual_delete_operations)==1
    assert np.count_nonzero(~w.manual_mask)==4


def test_smart_roi_diagnostics_do_not_add_spurious_history(loaded):
    app,w,_=loaded
    w.add_smart_face_roi_from_seed(4.,4.);wait(app,w)
    assert w.roi_shapes and len(w._current_history().undo)==1
    w.update_analysis();wait(app,w)
    assert len(w._current_history().undo)==1
    w.undo_processing();wait(app,w);assert not w.roi_shapes
    w.redo_processing();wait(app,w);assert w.roi_shapes
