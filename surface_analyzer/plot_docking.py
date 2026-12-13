"""Guided docking for live plot widgets. Only headers initiate a drag."""
from PyQt6.QtCore import Qt, QObject, QEvent, QPoint, QRect, QTimer
from PyQt6.QtGui import QColor, QPainter, QPen, QCursor
from PyQt6.QtWidgets import QWidget, QApplication


class DockGuide(QWidget):
    """Mouse-transparent placement preview, painted over the target card."""
    def __init__(self, parent):
        super().__init__(parent, Qt.WindowType.Tool | Qt.WindowType.WindowStaysOnTopHint | Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowTransparentForInput | Qt.WindowType.WindowDoesNotAcceptFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground)
        self.zone = None
        self.targets = {}

    def set_target(self, dock, point):
        origin = dock.mapToGlobal(QPoint())
        host_rect = QRect(self.parentWidget().mapToGlobal(QPoint()), self.parentWidget().size())
        rect = QRect(origin, dock.size()).intersected(host_rect)
        self.setGeometry(rect)
        c = self.rect().center()
        self.targets = {k: QRect(c.x()+x-16,c.y()+y-16,32,32)
                        for k,x,y in [('center',0,0),('left',-38,0),('right',38,0),('top',0,-38),('bottom',0,38)]}
        local = point - rect.topLeft()
        self.zone = next((k for k,r in self.targets.items() if r.contains(local)),None)
        # The outer quarter also accepts docking, with the same preview.
        if self.zone is None and self.rect().contains(local):
            x,y,w,h = local.x(),local.y(),self.width(),self.height()
            self.zone = ('left' if x<w*.2 else 'right' if x>w*.8 else
                         'top' if y<h*.2 else 'bottom' if y>h*.8 else None)
        self.show(); self.raise_(); self.update()

    def preview_rect(self):
        r = self.rect().adjusted(2,2,-2,-2)
        if self.zone == 'left': r.setWidth(r.width()//2)
        elif self.zone == 'right': r.setLeft(r.center().x())
        elif self.zone == 'top': r.setHeight(r.height()//2)
        elif self.zone == 'bottom': r.setTop(r.center().y())
        return r

    def paintEvent(self, event):
        p=QPainter(self); p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(QPen(QColor('#3783bd'),2))
        if self.zone:
            p.setBrush(QColor(55,131,189,45)); p.drawRoundedRect(self.preview_rect(),5,5)
        for key,r in self.targets.items():
            p.setBrush(QColor('#337fb8') if key==self.zone else QColor('#f3f8fc'))
            p.drawRoundedRect(r,4,4)
            p.setPen(QPen(QColor('white') if key==self.zone else QColor('#337fb8'),1.5))
            inner=r.adjusted(8,8,-8,-8); p.drawRect(inner)
            if key=='center': p.drawLine(inner.topLeft(),inner.bottomRight())
            elif key in ('left','right'):
                x=inner.left() if key=='left' else inner.right(); p.drawLine(x,inner.top(),x,inner.bottom())
            else:
                y=inner.top() if key=='top' else inner.bottom(); p.drawLine(inner.left(),y,inner.right(),y)
            p.setPen(QPen(QColor('#3783bd'),2))
        p.end()


class PlotDockDrag(QObject):
    def __init__(self, workspace):
        super().__init__(workspace)
        self.workspace=workspace
        self.guide=DockGuide(workspace.dock_host)
        self.guide.hide()
        self.headers={}; self.source=None; self.target=None; self.start=None
        self.dragging=False; self.state=None; self.native=False; self.last_point=None
        self.native_timer=QTimer(self); self.native_timer.setInterval(30)
        self.native_timer.timeout.connect(self.poll_native)
        QApplication.instance().installEventFilter(self)

    def register(self, view, header, label):
        for widget in (header,label):
            self.headers[widget]=view
            widget.installEventFilter(self)
            widget.setCursor(Qt.CursorShape.OpenHandCursor)
            widget.setToolTip('拖动标题浮动视图；移到目标视图后选择停靠位置，Esc 取消')

    def begin_native(self, view):
        if self.source or self.workspace.focused_view is not None: return
        self.source=view; self.dragging=True; self.native=True
        self.state=self.workspace.dock_host.saveState()
        self.native_timer.start()

    def poll_native(self):
        if self.native:
            if not QApplication.mouseButtons() & Qt.MouseButton.LeftButton:
                self.finish(); return
            self.update_target(QCursor.pos())
        elif self.dragging and self.last_point is not None:
            self.update_target(self.last_point)

    def update_target(self, point):
        self.target=None
        for key,dock in self.workspace._docks.items():
            if key==self.source or dock.isHidden() or dock.isFloating(): continue
            if QRect(dock.mapToGlobal(QPoint()),dock.size()).contains(point):
                self.target=key; self.guide.set_target(dock,point); return
        self.guide.hide(); self.guide.zone=None

    def finish(self, cancel=False):
        if not self.source: return
        self.native_timer.stop()
        ws=self.workspace; source=ws._docks[self.source]
        header=ws._card_by_view[self.source].header_widget
        if QWidget.mouseGrabber() is header: header.releaseMouse()
        self.guide.hide()
        if cancel and self.dragging:
            ws.dock_host.restoreState(self.state)
        elif self.dragging and self.target and self.guide.zone:
            self.dock_at(self.source,self.target,self.guide.zone)
        self.source=None; self.target=None; self.start=None; self.dragging=False; self.native=False

    def dock_at(self, source_key, target_key, zone):
        ws=self.workspace; host=ws.dock_host
        source,target=ws._docks[source_key],ws._docks[target_key]
        if source is target: return
        source.setFloating(False)
        host.removeDockWidget(source)
        if zone=='center':
            host.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea,source)
            host.tabifyDockWidget(target,source); source.show(); source.raise_()
        else:
            vertical=zone in ('top','bottom')
            host.splitDockWidget(target,source,Qt.Orientation.Vertical if vertical else Qt.Orientation.Horizontal)
            if zone in ('left','top'):
                # Qt inserts after the first dock. Reverse the pair to place before.
                host.splitDockWidget(source,target,Qt.Orientation.Vertical if vertical else Qt.Orientation.Horizontal)
            source.show()
        ws._keep_restored_layout=True

    def eventFilter(self, watched, event):
        kind=event.type()
        if kind==QEvent.Type.KeyPress and self.source and event.key()==Qt.Key.Key_Escape:
            self.finish(True); return True
        if kind==QEvent.Type.MouseButtonPress and watched in self.headers and event.button()==Qt.MouseButton.LeftButton:
            if self.workspace.focused_view is not None: return False
            self.source=self.headers[watched]; self.start=event.globalPosition().toPoint()
            self.state=self.workspace.dock_host.saveState()
            return True
        if self.source and not self.native and kind==QEvent.Type.MouseMove:
            point=event.globalPosition().toPoint()
            self.last_point=point
            if not self.dragging and (point-self.start).manhattanLength()>=QApplication.startDragDistance():
                self.dragging=True
                self.native_timer.start()
                dock=self.workspace._docks[self.source]
                size=dock.size(); dock.setFloating(True)
                dock.resize(max(480,size.width()),max(320,size.height()))
                self.workspace._card_by_view[self.source].header_widget.grabMouse()
            if self.dragging:
                dock=self.workspace._docks[self.source]
                dock.move(point-QPoint(min(100,dock.width()//3),16))
                self.update_target(point)
            return True
        if self.source and kind==QEvent.Type.MouseButtonRelease and event.button()==Qt.MouseButton.LeftButton:
            self.finish(); return True
        return False
