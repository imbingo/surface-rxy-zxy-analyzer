"""User-visible plot layout and display-only controls, with real Qt events."""
import copy
import numpy as np
import pytest
from PyQt6.QtCore import Qt, QPoint, QPointF, QSettings, QEvent
from PyQt6.QtGui import QMouseEvent
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication
from surface_analyzer.widgets import MultiViewCanvas


@pytest.fixture
def canvas():
    app=QApplication.instance() or QApplication([])
    c=MultiViewCanvas(); c.resize(1000,700); c.show(); QTest.qWait(30)
    yield c
    c.shutdown_layout(); c.close(); c.deleteLater(); app.processEvents()


def send(widget, kind, global_pos, button=Qt.MouseButton.NoButton, buttons=Qt.MouseButton.LeftButton):
    local=widget.mapFromGlobal(global_pos)
    QApplication.sendEvent(widget,QMouseEvent(kind,QPointF(local),QPointF(global_pos),button,buttons,Qt.KeyboardModifier.NoModifier))


def test_headers_inside_cards_and_no_permanent_xy_selector(canvas):
    for card in canvas._cards:
        assert card.layout().indexOf(card.header_widget)==0
        assert card.header_widget.height()==26
        assert card.header_layout.contentsMargins().top()==0
    assert canvas.xy_mode.isHidden()
    assert canvas.xy_mode.itemText(canvas.xy_mode.findData('height'))=='网格色图'
    assert canvas.dock_host.height()>=canvas.height()-2


@pytest.mark.parametrize('zone', ['left','right','top','bottom','center'])
def test_dock_placement_and_live_canvas_identity(canvas,zone):
    source=canvas._docks['XZ']; target=canvas._docks['XY']
    content=source.widget(); mpl=canvas._canvas_by_view['XZ']
    canvas.float_view('XZ')
    canvas.dock_drag.dock_at('XZ','XY',zone); QTest.qWait(30)
    assert not source.isFloating() and source.isVisible()
    assert source.widget() is content and canvas._canvas_by_view['XZ'] is mpl
    if zone=='center': assert source in canvas.dock_host.tabifiedDockWidgets(target)
    else:
        a,b=source.geometry(),target.geometry()
        if zone=='left': assert a.right()<=b.left()
        elif zone=='right': assert a.left()>=b.right()
        elif zone=='top': assert a.bottom()<=b.top()
        else: assert a.top()>=b.bottom()
    canvas.reset_layout(); QTest.qWait(30)
    assert all(not d.isFloating() and not d.isHidden() for d in canvas._docks.values())


def test_title_drag_guide_preview_escape_and_release(canvas):
    c=canvas; header=c._cards[2].header_widget
    start=header.mapToGlobal(QPoint(90,12))
    send(header,QEvent.Type.MouseButtonPress,start,Qt.MouseButton.LeftButton)
    target=c._docks['XY']; point=target.mapToGlobal(target.rect().center())
    send(header,QEvent.Type.MouseMove,point)
    assert c.dock_drag.dragging and c._docks['XZ'].isFloating()
    assert c._docks['XZ'].height()>=320 and c._docks['XZ'].width()>=480
    assert c.dock_drag.guide.isVisible() and c.dock_drag.guide.zone=='center'
    QTest.keyClick(header,Qt.Key.Key_Escape); QTest.qWait(30)
    assert not c._docks['XZ'].isFloating() and c.dock_drag.guide.isHidden()
    # Drag into the left target and release: a live dock, not an exported picture.
    start=header.mapToGlobal(QPoint(90,12))
    send(header,QEvent.Type.MouseButtonPress,start,Qt.MouseButton.LeftButton)
    point=target.mapToGlobal(target.rect().center())-QPoint(38,0)
    send(header,QEvent.Type.MouseMove,point)
    assert c.dock_drag.target=='XY', (c.dock_drag.target,c.dock_drag.guide.zone)
    assert c.dock_drag.guide.zone=='left', (c.dock_drag.target,c.dock_drag.guide.zone,point,c.dock_drag.guide.geometry(),c.dock_drag.guide.mapFromGlobal(point),c.dock_drag.guide.targets)
    send(header,QEvent.Type.MouseButtonRelease,point,Qt.MouseButton.LeftButton,Qt.MouseButton.NoButton)
    QTest.qWait(30)
    assert not c._docks['XZ'].isFloating() and c.dock_drag.guide.isHidden()
    assert c._docks['XZ'].geometry().right()<=target.geometry().left()
    assert c.dock_drag.source is None


def test_plot_and_buttons_do_not_start_dock_drag(canvas):
    for widget in (canvas._canvases[0],canvas.focus_buttons['XY']):
        point=widget.mapToGlobal(QPoint(8,8))
        send(widget,QEvent.Type.MouseButtonPress,point,Qt.MouseButton.LeftButton)
        assert canvas.dock_drag.source is None
        send(widget,QEvent.Type.MouseButtonRelease,point,Qt.MouseButton.LeftButton,Qt.MouseButton.NoButton)


def test_unified_display_isolation_and_missing_image_prompt(tmp_path,monkeypatch):
    from surface_analyzer.app import SurfaceAnalyzerPro
    from surface_analyzer.optical_overlay import OpticalOverlay
    app=QApplication.instance() or QApplication([])
    w=SurfaceAnalyzerPro(settings=QSettings(str(tmp_path/'settings.ini'),QSettings.Format.IniFormat))
    try:
        x,y=np.meshgrid(np.arange(12.),np.arange(10.));z=.001*x+.002*y
        w.load_memory_result(x.ravel(),y.ravel(),z.ravel(),name='display fixture')
        w.optical_overlay=OpticalOverlay(np.full((10,12),100,np.uint8),(-.5,11.5,-.5,9.5),('fixture',),'external_single','test','')
        w._sync_optical_controls()
        before=w.df_raw.copy(deep=True); idx=w.active_idx.copy(); metrics=copy.deepcopy(w.last_metrics)
        assert w.btn_optical.text()=='显示 ▾'
        assert w.canvas.xy_mode.parentWidget() is w.optical_bar
        for mode in ('optical','overlay','height'):
            w.optical_mode.setCurrentIndex(w.optical_mode.findData(mode));w.optical_alpha.setValue(60)
        w._clear_optical_image()
        assert w.df_raw.equals(before) and np.array_equal(w.active_idx,idx) and w.last_metrics==metrics
        prompts=[]; monkeypatch.setattr(w,'_choose_optical_image',lambda:prompts.append(True))
        w.optical_mode.setCurrentIndex(w.optical_mode.findData('optical'))
        assert prompts==[True] and w.optical_mode.currentData()=='height'
    finally:
        w.xy_raster.executor.shutdown(wait=True,cancel_futures=True);w.close();app.processEvents()


def test_saved_layout_survives_reparent_and_temporary_focus(tmp_path):
    from PyQt6.QtWidgets import QWidget, QVBoxLayout
    from PyQt6.QtCore import QCoreApplication
    app=QApplication.instance() or QApplication([])
    owner=QWidget(); owner.settings=QSettings(str(tmp_path/'layout.ini'),QSettings.Format.IniFormat)
    page=QWidget(); layout=QVBoxLayout(page); page.resize(1000,700)
    first=MultiViewCanvas(owner); layout.addWidget(first); page.show();QTest.qWait(60)
    assert first.parentWidget() is page
    first.set_view_visible('XZ',False);first.float_view('YZ');first._docks['YZ'].move(50,50)
    first.set_focused_view('XY');first.shutdown_layout()
    assert owner.settings.contains('plots/dock_state')
    layout.removeWidget(first);first.deleteLater();QCoreApplication.sendPostedEvents(None,QEvent.Type.DeferredDelete)
    second=MultiViewCanvas(owner);layout.addWidget(second);second.show();QTest.qWait(60)
    try:
        assert second._docks['XZ'].isHidden()
        assert second._docks['YZ'].isFloating()
        assert second.focused_view is None and second._docks['XY'].isVisible()
        second.reset_layout();QTest.qWait(30)
        assert all(not d.isFloating() and d.isVisible() for d in second._docks.values())
    finally:
        second.shutdown_layout();page.close();page.deleteLater();owner.deleteLater()
        QCoreApplication.sendPostedEvents(None,QEvent.Type.DeferredDelete);app.processEvents()


def test_quadrants_rebalance_on_resize_and_focus_restore(canvas):
    for width, height in [(1040, 642), (951, 577), (1211, 754)]:
        canvas.resize(width,height)
        canvas.set_focused_view('XY')
        canvas.set_focused_view(None)
        QTest.qWait(180)
        sizes = [(dock.width(), dock.height()) for dock in canvas._docks.values()]
        assert np.ptp(sizes, axis=0).max() <= 2, sizes


def test_reset_after_focus_resize(canvas):
    for i in range(36):
        canvas.set_focused_view('3D')
        canvas.resize(920+30*(i%2),610+20*(i%2))
        canvas.set_focused_view('XY')
        canvas.set_focused_view(None)
        if i%2:
            canvas.reset_layout()
        QTest.qWait(200)
        docks=list(canvas._docks.values())
        assert np.ptp([d.width() for d in docks])<15
        assert np.ptp([d.height() for d in docks])<15
