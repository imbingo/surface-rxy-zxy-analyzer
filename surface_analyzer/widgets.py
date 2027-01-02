import sys
import os
import re
import mmap
import json
import tempfile
import time
from collections import deque
from pathlib import Path
from datetime import datetime

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch, Rectangle as MplRectangle, Circle as MplCircle
from .theme import ThemedFigureCanvas as FigureCanvas, bind_icon, is_dark, ui_color, INFO
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.widgets import RectangleSelector
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QPushButton,
    QFileDialog, QLabel, QSplitter, QGroupBox, QGridLayout, QMessageBox,
    QScrollArea, QComboBox, QTabWidget, QDoubleSpinBox, QSpinBox, QCheckBox,
    QDialog, QDialogButtonBox, QFrame, QSizePolicy, QGraphicsDropShadowEffect,
    QStackedWidget, QSizeGrip, QToolButton, QDockWidget, QMenu, QStyle, QStyleOption, QStyledItemDelegate, QStyleOptionViewItem,
)
from PyQt6.QtCore import Qt, QPoint, QPointF, QEvent, QSize, QRectF, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QPixmap, QPainter, QPen, QFont, QFontMetricsF, QPalette, QIcon
from scipy.spatial import cKDTree

from .plotting import (
    DEFAULT_3D_AZIMUTH, DEFAULT_3D_ELEVATION,
    set_surface_box_aspect, set_xy_equal_aspect,
)
from .pose_icons import focus_icon
from .plot_docking import PlotDockDrag



def layout_icon():
    """Same 18px viewport and theme color as the maximize control."""
    pixmap=QPixmap(54,54); pixmap.setDevicePixelRatio(3); pixmap.fill(Qt.GlobalColor.transparent)
    painter=QPainter(pixmap); painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(QPen(QColor(ui_color('#52657a')),1.35))
    painter.drawRoundedRect(QRectF(2.5,3.5,13,11),1,1)
    painter.drawLine(QPointF(8.5,3.5),QPointF(8.5,14.5))
    painter.drawLine(QPointF(8.5,8.5),QPointF(15.5,8.5)); painter.end()
    return QIcon(pixmap)


class AdaptiveMetricLabel(QLabel):
    """Render the complete metric at a size that fits, without elision.

    Paint-only sizing keeps theme/acceptance color styles and the stored text
    intact. Qt's layout may give a two-card strip much wider cards than a
    seven-card strip; do not bake a fixed minimum width into every value.
    """
    def __init__(self, text='--', parent=None):
        super().__init__(text, parent)
        self.setMinimumWidth(0)
        self.setMinimumHeight(30)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)

    def paintEvent(self, event):
        painter = QPainter(self)
        font = QFont(self.font())
        rect = self.contentsRect().adjusted(0, 1, -2, -1)
        size = min(30, max(12, rect.height() - 2))
        font.setPixelSize(size)
        while size > 7 and QFontMetricsF(font).horizontalAdvance(self.text()) > rect.width():
            size -= 1
            font.setPixelSize(size)
        painter.setFont(font)
        painter.setPen(self.palette().color(QPalette.ColorRole.WindowText))
        painter.drawText(rect, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, self.text())


class ResponsiveMetricLayout(QGridLayout):
    """Wrap module metrics as whole cards, keeping judgment at the far right."""
    def __init__(self, parent=None):
        self._shape = None
        super().__init__(parent)
        self._reflow_timer = QTimer(self)
        self._reflow_timer.setSingleShot(True)
        self._reflow_timer.timeout.connect(self._resize_cards)
        if parent is not None:
            parent.installEventFilter(self)

    def addWidget(self, widget, stretch=0):
        super().addWidget(widget, 0, self.count())
        self._reflow(self.parentWidget().width())

    def _reflow(self, width):
        cards = [self.itemAt(i).widget() for i in range(self.count())]
        count = len(cards)
        if not count:
            return
        capacity = max(1, min(count-1, max(2, int(width)//155)-1))
        rows = max(1, (count-2+capacity)//capacity)
        columns = max(1, (count-2+rows)//rows) if count > 1 else 0
        shape = (count, rows, columns)
        if shape == self._shape:
            return
        self._shape = shape
        while self.count():
            self.takeAt(0)
        import math
        counts = [min(columns, count-1-row*columns) for row in range(rows)] if columns else []
        units = math.lcm(*counts) if counts else 0
        for column in range(max(self.columnCount(), units+1)):
            self.setColumnStretch(column, 1 if column < units else 0)
        offset = 0
        for row, items in enumerate(counts):
            span = units//items
            for column in range(items):
                super().addWidget(cards[offset], row, column*span, 1, span)
                offset += 1
        self.setColumnStretch(units, max(1, units//columns) if columns else 1)
        super().addWidget(cards[-1], 0, units, rows, 1)

    def _resize_cards(self):
        parent = self.parentWidget()
        if parent is not None:
            self._reflow(parent.width())

    def eventFilter(self, watched, event):
        if event.type() in (QEvent.Type.Resize,QEvent.Type.FontChange,QEvent.Type.StyleChange):
            # Never mutate a Qt layout from inside its setGeometry traversal.
            self._reflow_timer.start(0)
        return False


class ProjectionToolbar(QWidget):
    """Wrap the display selector below the two command groups when necessary."""
    def __init__(self, groups, parent=None):
        super().__init__(parent)
        self.groups = groups
        self.grid = QGridLayout(self)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setSpacing(8)
        self.wrapped = None
        self._relayout()

    def _relayout(self):
        wrapped = self.width() < sum(group.sizeHint().width() for group in self.groups) + 24
        if wrapped == self.wrapped:
            return
        self.wrapped = wrapped
        for group in self.groups:
            self.grid.removeWidget(group)
        self.grid.addWidget(self.groups[0], 0, 0)
        self.grid.addWidget(self.groups[1], 0, 1)
        self.grid.addWidget(self.groups[2], 1 if wrapped else 0, 0 if wrapped else 2,
                            1, 2 if wrapped else 1)
        self.grid.setColumnStretch(1, 1 if wrapped else 0)
        self.grid.setColumnStretch(2, 0 if wrapped else 1)
        self.grid.setColumnStretch(3, 0)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._relayout()


class ROIRegionDelegate(QStyledItemDelegate):
    """Paint enabled state as a switch while preserving Qt's check-state model."""
    @staticmethod
    def switch_rect(rect):
        return QRectF(rect.right() - 43, rect.center().y() - 9, 32, 18)

    def sizeHint(self, option, index):
        hint = super().sizeHint(option, index)
        hint.setHeight(44)
        return hint

    def paint(self, painter, option, index):
        styled = QStyleOptionViewItem(option)
        self.initStyleOption(styled, index)
        text = styled.text
        styled.text = ''
        styled.features &= ~QStyleOptionViewItem.ViewItemFeature.HasCheckIndicator
        style = styled.widget.style() if styled.widget else QApplication.style()
        style.drawControl(QStyle.ControlElement.CE_ItemViewItem, styled, painter, styled.widget)
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        text_rect = option.rect.adjusted(12, 0, -54, 0)
        painter.setFont(styled.font)
        painter.setPen(QColor(ui_color('#243b50' if styled.state & QStyle.StateFlag.State_Selected else '#343d48')))
        painter.drawText(text_rect, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                         styled.fontMetrics.elidedText(text, Qt.TextElideMode.ElideRight, text_rect.width()))
        enabled = index.data(Qt.ItemDataRole.CheckStateRole) == Qt.CheckState.Checked.value
        switch = self.switch_rect(option.rect)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor((INFO if enabled else '#3a3a3e') if is_dark() else ('#4779a6' if enabled else '#c8ced4')))
        painter.drawRoundedRect(switch, 9, 9)
        painter.setBrush(QColor('#ffffff'))
        knob_x = switch.right() - 16 if enabled else switch.left() + 2
        painter.drawEllipse(QRectF(knob_x, switch.top() + 2, 14, 14))
        painter.restore()

    def editorEvent(self, event, model, option, index):
        if not index.flags() & Qt.ItemFlag.ItemIsEnabled:
            return False
        toggle = False
        if event.type() in (QEvent.Type.MouseButtonPress, QEvent.Type.MouseButtonRelease):
            if event.button() != Qt.MouseButton.LeftButton or not self.switch_rect(option.rect).contains(event.position()):
                return False
            if event.type() == QEvent.Type.MouseButtonPress:
                return True
            toggle = True
        elif event.type() == QEvent.Type.KeyPress and event.key() == Qt.Key.Key_Space:
            toggle = True
        if toggle:
            checked = index.data(Qt.ItemDataRole.CheckStateRole) == Qt.CheckState.Checked.value
            return model.setData(index, Qt.CheckState.Unchecked if checked else Qt.CheckState.Checked,
                                 Qt.ItemDataRole.CheckStateRole)
        return False


class WorkspaceTabs(QTabWidget):
    """Keep the three workspace choices evenly distributed over the inspector."""
    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.tabBar().setExpanding(True)
        self.tabBar().setFixedWidth(self.width())


class SourceLabel(QLabel):
    """Keep the full source identity while painting a single elided line."""
    textChanged = pyqtSignal(str)

    def __init__(self, text='', parent=None):
        super().__init__(text, parent)
        self.setWordWrap(False)
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setMinimumWidth(0)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.setToolTip(text)

    def setText(self, text):
        super().setText(text)
        self.setToolTip(text)
        self.textChanged.emit(text)

    def sizeHint(self):
        return QSize(0, self.fontMetrics().height() + 18)

    def minimumSizeHint(self):
        return self.sizeHint()

    def paintEvent(self, event):
        painter = QPainter(self)
        option = QStyleOption()
        option.initFrom(self)
        self.style().drawPrimitive(QStyle.PrimitiveElement.PE_Widget, option, painter, self)
        rect = self.contentsRect().adjusted(9, 0, -9, 0)
        text = self.fontMetrics().elidedText(self.text(), Qt.TextElideMode.ElideMiddle,
                                           max(0, rect.width()))
        painter.setPen(self.palette().color(self.foregroundRole()))
        painter.drawText(rect, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, text)
        painter.end()


class NoWheelSpinBox(QSpinBox):
    """SpinBox should not steal scroll-wheel gestures from the left control pane."""
    def wheelEvent(self, event):
        event.ignore()


class NoWheelDoubleSpinBox(QDoubleSpinBox):
    """DoubleSpinBox should not change values on accidental wheel scroll."""
    def wheelEvent(self, event):
        event.ignore()


class NoWheelComboBox(QComboBox):
    """ComboBox should not change selection on accidental wheel scroll."""
    def wheelEvent(self, event):
        event.ignore()


class PlotDock(QDockWidget):
    """Closing the last floating plot returns it to the workspace."""
    def event(self, event):
        if event.type() == QEvent.Type.NonClientAreaMouseButtonPress and self.isFloating():
            workspace = self.parentWidget().parentWidget()
            drag = getattr(workspace, 'dock_drag', None)
            if drag is not None and event.button() == Qt.MouseButton.LeftButton:
                drag.begin_native(self.windowTitle())
        return super().event(event)

    def closeEvent(self, event):
        workspace = self.parentWidget().parentWidget()
        docks = getattr(workspace, '_docks', {})
        if (docks and sum(not dock.isHidden() for dock in docks.values()) <= 1
                and not getattr(workspace.window(), '_window_destroyed', False)):
            self.setFloating(False)
            event.ignore()
            self.show()
            return
        super().closeEvent(event)


class MultiViewCanvas(QWidget):
    """四视图改为 4 张独立卡片（2×2 网格），每张白底圆角 + 投影 + 顶部「● 标题」，
    模块感更强；标题用 Qt 渲染，蓝点与文字天然对齐。"""
    focusChanged = pyqtSignal(object)
    gridRestored = pyqtSignal()
    colorbarClicked = pyqtSignal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        # Do not let Matplotlib's initial 480px canvas size dictate each row's
        # preferred height inside a height-for-width scroll area.
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored)
        # YaHei 同时含中文与 µ(U+00B5)，去倾斜显示的 µm 轴标签也不再出现缺字方块
        plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False
        plt.rcParams.update({
            'figure.facecolor': '#ffffff', 'axes.facecolor': '#ffffff',
            'axes.edgecolor': '#d8dee4', 'axes.linewidth': 0.8,
            'axes.labelcolor': '#5b6672', 'axes.labelsize': 10,
            'grid.color': '#edf0f3', 'grid.linewidth': 0.7,
            'xtick.color': '#6b7682', 'ytick.color': '#6b7682',
            'xtick.labelsize': 9, 'ytick.labelsize': 9,
        })
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.dock_host = QMainWindow(self, Qt.WindowType.Widget)
        self.dock_host.setWindowFlags(Qt.WindowType.Widget)
        self.dock_host.setObjectName('plotDockHost')
        self.dock_host.setDockOptions(QMainWindow.DockOption.AllowNestedDocks |
            QMainWindow.DockOption.AllowTabbedDocks)
        layout.addWidget(self.dock_host)
        # Layout.addWidget reparents this canvas below a plain page widget.
        # Retain the settings handle rather than looking through parent() at exit.
        self._layout_settings = getattr(parent, 'settings', None)
        self._docks = {}
        self._grid_timer = QTimer(self)
        self._grid_timer.setSingleShot(True)
        self._grid_timer.timeout.connect(self._balance_docks)
        self._before_focus = None
        self.ax3d, c3, card3, self.title_3d, b3 = self._make_card("3D 原始高度", '3d', '3D')
        self.ax_xy, cxy, cardxy, self.title_xy, bxy = self._make_card("XY 俯视分布", None, 'XY')
        self.xy_mode = NoWheelComboBox(self)
        self.xy_mode.addItem('原始点图', 'points')
        self.xy_mode.addItem('网格色图', 'height')
        self.xy_mode.setFixedWidth(104)
        self.xy_mode.setFixedHeight(24)
        self.xy_mode.setAccessibleName('XY显示模式')
        self.xy_mode.setToolTip('面型图：步距自适应栅格，不插值补洞。\n原始点图：真实XY位置；大点云仅显示抽样，放大后显示局部全部点。')
        self.btn_xy_filtered_toggle = QPushButton('剔除点: 灰显', self)
        self.btn_xy_filtered_toggle.setObjectName('xyFilteredToggle')
        self.btn_xy_filtered_toggle.setFixedHeight(24)
        self.btn_xy_filtered_toggle.setStyleSheet('padding: 1px 8px; font-size: 11px;')
        self.btn_xy_filtered_toggle.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_xy_filtered_toggle.setToolTip('切换 XY 图中滤波剔除点的显示方式（灰显 / 隐藏 / 原样）。')
        self.btn_xy_filtered_toggle.hide()
        header = cardxy.header_layout
        header.insertWidget(header.count()-1, self.btn_xy_filtered_toggle)
        self.xy_mode.hide()
        self.xy_resolution = NoWheelComboBox(self)
        self.xy_resolution.addItem('自动', 1200)
        # Retain settings objects only as compatibility shims for Recipe schema 8.
        self.xy_resolution.hide()
        self.ax_xz, cxz, cardxz, self.title_xz, bxz = self._make_card("X-Z 投影", None, 'XZ')
        self.ax_yz, cyz, cardyz, self.title_yz, byz = self._make_card("Y-Z 投影", None, 'YZ')
        self._canvases = [c3, cxy, cxz, cyz]
        self._cards = [card3,cardxy,cardxz,cardyz]
        self._views = ('3D', 'XY', 'XZ', 'YZ')
        self._card_by_view = dict(zip(self._views, self._cards))
        self._canvas_by_view = dict(zip(self._views, self._canvases))
        self.focus_buttons = dict(zip(self._views, (b3,bxy,bxz,byz)))
        self.focused_view = None
        self.dock_drag = PlotDockDrag(self)
        for view, card in self._card_by_view.items():
            dock = PlotDock(view, self.dock_host)
            dock.setObjectName('plotDock_' + view)
            dock.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetMovable |
                QDockWidget.DockWidgetFeature.DockWidgetFloatable |
                QDockWidget.DockWidgetFeature.DockWidgetClosable)
            dock.setAllowedAreas(Qt.DockWidgetArea.AllDockWidgetAreas)
            # The title belongs inside the card; a zero-height native bar avoids
            # reserving a second title row. Dragging is handled by the card header.
            empty_title = QWidget(dock)
            empty_title.setFixedHeight(0)
            dock.setTitleBarWidget(empty_title)
            dock.setWidget(card)
            self._docks[view] = dock
            menu_button = QToolButton(card.header_widget)
            menu_button.setAutoRaise(True)
            menu_button.setFixedSize(26,24)
            menu_button.setIconSize(QSize(18,18))
            bind_icon(menu_button, layout_icon)
            menu_button.setToolTip('视图布局：浮动、折叠、恢复四视图')
            menu_button.setAccessibleName(view + '视图选项')
            menu_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
            menu = QMenu(menu_button)
            floating = menu.addAction('浮动 / 停靠')
            floating.triggered.connect(lambda checked=False, key=view: self.float_view(key))
            hidden = menu.addAction('折叠此视图')
            hidden.triggered.connect(lambda checked=False, key=view: self.set_view_visible(key, False))
            menu.addSeparator()
            for other in self._views:
                action = menu.addAction('显示 ' + other)
                action.triggered.connect(lambda checked=False, key=other: self.set_view_visible(key, True))
            menu.addSeparator()
            menu.addAction('恢复默认四视图', self.reset_layout)
            menu_button.setMenu(menu)
            card.header_layout.insertWidget(card.header_layout.count()-1, menu_button)
            self.dock_drag.register(view, card.header_widget, getattr(self, {'3D':'title_3d','XY':'title_xy','XZ':'title_xz','YZ':'title_yz'}[view]))
        self.reset_layout()
        settings = self._layout_settings
        saved = settings.value('plots/dock_state') if settings is not None else None
        if saved is not None:
            try:
                self._keep_restored_layout = self.dock_host.restoreState(saved)
                # Avoid invisible/off-screen floating windows after monitor changes.
                for dock in self._docks.values():
                    if dock.isFloating():
                        screens = QApplication.screens()
                        if not any(screen.availableGeometry().intersects(dock.frameGeometry()) for screen in screens):
                            dock.setFloating(False)
                if not any(not d.isHidden() for d in self._docks.values()):
                    self.reset_layout()
            except (TypeError, RuntimeError):
                self.reset_layout()

    def showEvent(self, event):
        super().showEvent(event)
        self._grid_timer.start(30)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, '_grid_timer'):
            self._grid_timer.start(50)

    def _layout_cards(self):
        self.setMinimumHeight(0)

    def reset_layout(self):
        self._keep_restored_layout = False
        if self.focused_view is not None:
            self.set_focused_view(None)
        host = self.dock_host
        for dock in self._docks.values():
            dock.setFloating(False)
            host.removeDockWidget(dock)
        docks = list(self._docks.values())
        if not docks:
            return
        host.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, docks[0])
        host.splitDockWidget(docks[0], docks[1], Qt.Orientation.Horizontal)
        host.splitDockWidget(docks[0], docks[2], Qt.Orientation.Vertical)
        host.splitDockWidget(docks[1], docks[3], Qt.Orientation.Vertical)
        for dock in docks:
            dock.show()
        self._grid_retries = 3
        host.layout().activate()
        self._balance_docks()
        self.gridRestored.emit()
        self._grid_timer.start(30)

    def _balance_docks(self):
        # Equalize only a complete two-by-two grid. Leave custom splits,
        # tabbed, hidden and floating panels untouched.
        if self.focused_view is None and not getattr(self.parent(), '_window_destroyed', False):
            docks = list(self._docks.values())
            if len(docks) != 4 or any(d.isHidden() or d.isFloating() or
                    self.dock_host.tabifiedDockWidgets(d) for d in docks):
                return
            docks.sort(key=lambda d: (d.x(), d.y()))
            left = sorted(docks[:2], key=lambda d: d.y())
            right = sorted(docks[2:], key=lambda d: d.y())
            if (left[0].x() != left[1].x() or right[0].x() != right[1].x()
                    or left[0].x() == right[0].x()):
                if self._grid_retries:
                    self._grid_retries -= 1
                    self._grid_timer.start(30)
                return
            docks = [left[0], right[0], left[1], right[1]]
            half_w=max(1,self.dock_host.width()//2)
            half_h=max(1,self.dock_host.height()//2)
            self.dock_host.resizeDocks(docks[:2], [half_w,half_w], Qt.Orientation.Horizontal)
            self.dock_host.resizeDocks([docks[0],docks[2]], [half_h,half_h], Qt.Orientation.Vertical)
            self.dock_host.resizeDocks([docks[1],docks[3]], [half_h,half_h], Qt.Orientation.Vertical)
            self.dock_host.layout().activate()
            if all(max(v)-min(v)<=2 for v in ([d.width() for d in docks], [d.height() for d in docks])):
                self._grid_timer.stop()
                return
            if self._grid_retries:
                self._grid_retries -= 1
                self._grid_timer.start(30)

    def set_view_visible(self, view, visible=True):
        if self.focused_view is not None:
            self.set_focused_view(None)
        dock=self._docks[view]
        if not visible and sum(not d.isHidden() for d in self._docks.values()) <= 1:
            return
        dock.setVisible(visible)
        self._grid_timer.start(30)

    def float_view(self, view):
        if self.focused_view is not None:
            self.set_focused_view(None)
        dock=self._docks[view]
        dock.setFloating(not dock.isFloating())
        dock.show()
        if dock.isFloating():
            dock.resize(720,540)

    def set_focused_view(self, view=None):
        if view is not None and view not in self._docks:
            raise ValueError('Unknown plot view: ' + str(view))
        if view == self.focused_view:
            return
        if self.focused_view is not None and self._before_focus is not None:
            self.dock_host.restoreState(self._before_focus)
        self.focused_view = view
        if view is not None:
            if self._before_focus is None:
                self._before_focus=self.dock_host.saveState()
            selected=self._docks[view]
            selected.setFloating(False)
            selected.show()
            for key,dock in self._docks.items():
                dock.setVisible(key == view)
        else:
            self._before_focus=None
            self._grid_timer.stop()
            self._grid_retries = 3
            self.dock_host.layout().activate()
            self._balance_docks()
        for key,button in self.focus_buttons.items():
            restore=view == key
            bind_icon(button, lambda value=restore: focus_icon(value))
            button.setToolTip('还原布局（Esc）' if restore else f'放大 {key} 视图')
            button.setAccessibleName('还原布局' if restore else f'放大 {key} 视图')
        self.focusChanged.emit(view)
        if view is None:
            self.gridRestored.emit()
        for canvas in self._canvases:
            canvas.draw_idle()

    def toggle_focused_view(self, view):
        self.set_focused_view(None if self.focused_view == view else view)

    def shutdown_layout(self):
        self._grid_timer.stop()
        self.dock_drag.finish(cancel=True)
        settings=self._layout_settings
        if settings is not None:
            settings.setValue('plots/dock_state', self._before_focus if self.focused_view else self.dock_host.saveState())
        for dock in self._docks.values():
            dock.hide()

    def _make_card(self, title, projection, view):
        card = QFrame(); card.setObjectName("plotCard")
        v = QVBoxLayout(card)
        v.setContentsMargins(10, 4, 8, 5); v.setSpacing(0)
        head = QHBoxLayout(); head.setContentsMargins(0,0,0,0); head.setSpacing(5)
        dot = QLabel(); dot.setObjectName("plotDot"); dot.setFixedSize(8, 8)
        tlabel = QLabel(title); tlabel.setObjectName("plotTitle")
        focus = QToolButton()
        focus.setObjectName('plotFocusButton')
        focus.setAutoRaise(True)
        focus.setFixedSize(26, 24)
        focus.setIconSize(QSize(18, 18))
        bind_icon(focus, lambda: focus_icon(False))
        focus.setToolTip(f'放大 {view} 视图')
        focus.setAccessibleName(f'放大 {view} 视图')
        focus.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        focus.clicked.connect(lambda checked=False, key=view: self.toggle_focused_view(key))
        head.addWidget(dot); head.addWidget(tlabel); head.addStretch(); head.addWidget(focus)
        header_widget = QWidget(card)
        header_widget.setLayout(head)
        header_widget.setFixedHeight(26)
        card.header_layout = head
        card.header_widget = header_widget
        v.addWidget(header_widget)
        if projection == '3d':
            # A manually positioned orthographic axis uses the wide card much
            # better than constrained_layout, which tends to shrink 3D axes to
            # a small square when Z is much smaller than X/Y.
            fig = Figure(constrained_layout=False)
            # Use the complete canvas. Data-limit padding in draw_plots keeps
            # boundary points inside the 3D clip box; shrinking this axes rect
            # only wastes card area and makes the material harder to inspect.
            ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], projection=projection)
            ax.set_proj_type('ortho')
            ax.view_init(elev=DEFAULT_3D_ELEVATION, azim=DEFAULT_3D_AZIMUTH)
        else:
            fig = Figure(constrained_layout=True)
            ax = fig.add_subplot(111, projection=projection)
        canvas = FigureCanvas(fig)
        canvas.setMinimumSize(40, 40)
        canvas.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        if view in ('XY', '3D'):
            content = QHBoxLayout()
            content.setContentsMargins(0, 0, 0, 0)
            content.setSpacing(0)
            content.addWidget(canvas, 1)
            bar_figure = Figure(figsize=(1.04, 3))
            bar_axis = bar_figure.add_axes([.08, .14, .22, .72])
            bar_axis.set_visible(False)
            bar_canvas = FigureCanvas(bar_figure)
            bar_canvas.setFixedWidth(104)
            bar_canvas.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Ignored)
            bar_canvas.setCursor(Qt.CursorShape.PointingHandCursor)
            bar_canvas.setToolTip('点击色条调整色标范围与色带')
            bar_canvas.mpl_connect(
                'button_press_event',
                lambda ev, c=bar_canvas: (
                    self.colorbarClicked.emit(c.mapToGlobal(c.rect().topLeft()))
                    if getattr(ev, 'button', None) == 1 else None
                ),
            )
            prefix = '' if view == 'XY' else 'detail_'
            for name, value in (('colorbar_figure',bar_figure),('colorbar_axis',bar_axis),('colorbar_canvas',bar_canvas)):
                setattr(self,prefix+name,value)
            if view == '3D':
                bar_canvas.hide()
            content.addWidget(bar_canvas)
            v.addLayout(content, 1)
        else:
            v.addWidget(canvas, 1)
        eff = QGraphicsDropShadowEffect(card)
        eff.setBlurRadius(20); eff.setXOffset(0); eff.setYOffset(3)
        eff.setColor(QColor(18, 28, 40, 30))
        card.setGraphicsEffect(eff)
        return ax, canvas, card, tlabel, focus

    def set_color_scale(self, limits, label, flat_value=None, *, detail=False, cmap='turbo'):
        from matplotlib.colorbar import ColorbarBase
        from matplotlib.colors import Normalize
        from matplotlib.ticker import ScalarFormatter, MaxNLocator, FuncFormatter
        prefix = 'detail_' if detail else ''
        axis = getattr(self,prefix+'colorbar_axis')
        canvas = getattr(self,prefix+'colorbar_canvas')
        axis.clear()
        axis.set_visible(limits is not None)
        if detail:
            canvas.setVisible(limits is not None)
        setattr(self,'detail_colorbar' if detail else 'shared_colorbar',None)
        if limits is not None:
            bar = ColorbarBase(axis, cmap=str(cmap or 'turbo'), norm=Normalize(*limits))
            bar.set_label(label, fontsize=9, labelpad=6)
            if flat_value is not None:
                bar.set_ticks([flat_value])
            else:
                bar.locator = MaxNLocator(nbins=5)
            if flat_value is not None:
                bar.formatter = FuncFormatter(lambda value, position: f'{value:.9g}')
            else:
                formatter = ScalarFormatter(useOffset=False)
                formatter.set_powerlimits((-3, 3))
                bar.formatter = formatter
            bar.update_ticks()
            bar.ax.tick_params(labelsize=8)
            setattr(self,'detail_colorbar' if detail else 'shared_colorbar',bar)
        canvas.draw_idle()

    def set_titles(self, mode='raw'):
        if mode != 'raw':
            try:
                order = int(str(mode).rsplit('_', 1)[1])
            except (ValueError, IndexError):
                order = 1
            self.title_3d.setText(f"3D {order}阶去除后残差")
            self.title_xy.setText(f"XY {order}阶残差色图")
            self.title_xz.setText(f"X-{order}阶残差投影")
            self.title_yz.setText(f"Y-{order}阶残差投影")
        else:
            self.title_3d.setText("3D 原始高度"); self.title_xy.setText("XY 俯视分布")
            self.title_xz.setText("X-Z 投影"); self.title_yz.setText("Y-Z 投影")

    def draw(self):
        # 同步 draw()（非 draw_idle）：确保滤波/去倾斜等改动后四张图立即重绘，
        # 否则带框选(useblit)的 XZ/YZ 投影会滞留旧画面，需点一下才刷新。
        for c in self._canvases:
            c.draw()


class ParallelismCanvas(FigureCanvas):
    """平行度分析专用静态预览：基准面和测量面分成两个 3D 图。"""
    def __init__(self, parent=None):
        plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False
        self.fig = Figure(constrained_layout=False)
        self.ax_base = self.fig.add_axes([.055,.12,.39,.60], projection='3d')
        self.ax_measure = self.fig.add_axes([.555,.12,.39,.60], projection='3d')
        super().__init__(self.fig)
        self.setParent(parent)
        self.setMinimumHeight(360)
        self.plot_records(None, None)

    def _empty_axis(self, ax, title):
        ax.clear()
        ax.set_title('')
        ax.text2D(0.5, 0.5, "等待写入数据", transform=ax.transAxes,
                  ha='center', va='center', color='#8a94a3')
        ax.set_axis_off()

    def _draw_record(self, ax, rec, title, plane_color, color_config=None):
        if rec is None:
            self._empty_axis(ax, title)
            return
        x, y, z = rec['x'], rec['y'], rec['z']
        m = rec['metrics']
        ax.clear()
        ax.set_axis_on()
        ax.set_title('')
        ax.set_xlabel("X (mm)")
        ax.set_ylabel("Y (mm)")
        ax.set_zlabel("Z (mm)")
        ax.grid(True, linestyle='-', linewidth=0.6, color='#edf0f3')

        finite = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
        x, y, z = x[finite], y[finite], z[finite]
        n = len(z)
        if n == 0:
            self._empty_axis(ax, title)
            return
        if n > 25000:
            idx = np.linspace(0, n - 1, 25000, dtype=int)
            sx, sy, sz = x[idx], y[idx], z[idx]
        else:
            sx, sy, sz = x, y, z

        xmin, xmax = float(np.min(x)), float(np.max(x))
        ymin, ymax = float(np.min(y)), float(np.max(y))
        if np.isclose(xmin, xmax):
            xmin -= 0.5; xmax += 0.5
        if np.isclose(ymin, ymax):
            ymin -= 0.5; ymax += 0.5
        xx, yy = np.meshgrid(np.linspace(xmin, xmax, 22), np.linspace(ymin, ymax, 22))
        zz = m['a'] * xx + m['b'] * yy + m['c']
        ax.plot_surface(xx, yy, zz, color=plane_color, alpha=0.28, edgecolor='none', shade=False)

        from .plotting import resolve_color_limits
        cfg = dict(color_config) if isinstance(color_config, dict) else {}
        cmap_name = str(cfg.get('cmap') or 'turbo')
        limits = resolve_color_limits(
            z, mode=str(cfg.get('mode') or 'auto'),
            vmin=cfg.get('min'), vmax=cfg.get('max'), half_span=cfg.get('half_span'))
        sc_kwargs = {'vmin': limits[0], 'vmax': limits[1]} if limits is not None else {}
        size = 8 if len(sx) <= 12000 else 5
        ax.scatter(sx, sy, sz, c=sz, s=size, cmap=cmap_name, alpha=0.78,
                   edgecolors='none', depthshade=False, rasterized=True, **sc_kwargs)
        ax.view_init(elev=24, azim=-52)
        set_surface_box_aspect(ax, x, y, z, zoom=0.84, z_tick_count=3)
        ax.zaxis.labelpad = 3
        for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
            pane.set_facecolor('#fbfcfd')
            pane.set_edgecolor('#e6eaee')
            pane.set_alpha(1.0)

    def plot_records(self, base_rec, measure_rec, color_config=None):
        self.fig.clear()
        self.ax_base = self.fig.add_axes([.055,.12,.39,.60], projection='3d')
        self.ax_measure = self.fig.add_axes([.555,.12,.39,.60], projection='3d')
        self._draw_record(self.ax_base, base_rec, "基准面 3D 拟合预览", '#2f6db0', color_config=color_config)
        self._draw_record(self.ax_measure, measure_rec, "测量面 3D 拟合预览", '#f59e0b', color_config=color_config)
        self._source_headers = []
        names = []
        for center, rec, title in ((.25, base_rec, '基准面 · 三维拟合'),(.75, measure_rec, '测量面 · 三维拟合')):
            self.fig.text(center,.97,title,ha='center',va='top',fontsize=10)
            name = str(rec['name']) if rec else '尚未写入'
            label = self.fig.text(center,.90,'',ha='center',va='top',fontsize=8,color='#64748b',parse_math=False)
            self._source_headers.append((label, name));names.append(name)
            if rec:
                m=rec['metrics']
                self.fig.text(center,.84,f"点数 {rec['n']:,} · Rx {m['rx']:.2f} µrad",ha='center',va='top',fontsize=8)
                self.fig.text(center,.79,f"Ry {m['ry']:.2f} µrad",ha='center',va='top',fontsize=8)
        self.setToolTip('基准面：'+names[0]+'\n测量面：'+names[1])
        self._fit_source_headers()
        self.draw_idle()

    def _fit_source_headers(self):
        if not getattr(self, '_source_headers', None):
            return False
        if not self.isVisible():
            for label, original in self._source_headers:
                label.set_text(original)
            return False
        renderer=self.fig.canvas.get_renderer()
        width=self.fig.bbox.width*.42
        changed = False
        for label, original in getattr(self,'_source_headers',[]):
            text=original
            while len(text)>1 and renderer.get_text_width_height_descent(text,label.get_fontproperties(),False)[0]>width:
                text=text[:-2]+'…'
            if label.get_text() != text:
                label.set_text(text)
                changed = True
        return changed

    def showEvent(self, event):
        super().showEvent(event)
        if self._fit_source_headers():
            self.draw_idle()

    def resizeEvent(self,event):
        super().resizeEvent(event)
        if self._fit_source_headers():
            self.draw_idle()


class GapMatchCanvas(FigureCanvas):
    """多层胶厚 XY 配准画布；堆叠固定，单片层只允许平移。"""

    layer_moved = pyqtSignal(str, float, float, bool)

    def __init__(self, parent=None):
        plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False
        self.fig = Figure(constrained_layout=True)
        self.ax = self.fig.add_subplot(111)
        super().__init__(self.fig)
        self.setParent(parent)
        self.setMinimumHeight(360)
        self._records = {'stack': None, 'base1': None, 'base2': None}
        self._active_layer = None
        self._drag_state = None
        self._last_drag_emit = 0.0
        self._home_limits = None
        self._record_key = None
        self.mpl_connect('button_press_event', self._on_press)
        self.mpl_connect('motion_notify_event', self._on_motion)
        self.mpl_connect('button_release_event', self._on_release)
        self.mpl_connect('scroll_event', self._on_scroll)
        self.plot_registration(None, None, None, 0.05, None, None)

    @staticmethod
    def _display_xy(rec, limit=50000):
        if rec is None:
            return np.array([]), np.array([])
        x = np.asarray(rec['x'], dtype=float) + float(rec.get('offset_x', 0.0))
        y = np.asarray(rec['y'], dtype=float) + float(rec.get('offset_y', 0.0))
        finite = np.isfinite(x) & np.isfinite(y)
        x, y = x[finite], y[finite]
        if len(x) > limit:
            pick = np.linspace(0, len(x) - 1, limit, dtype=int)
            x, y = x[pick], y[pick]
        return x, y

    def _set_drag_cursor(self, closed=False):
        if self._active_layer in ('base1', 'base2') and self._records.get(self._active_layer) is not None:
            self.setCursor(Qt.CursorShape.ClosedHandCursor if closed else Qt.CursorShape.OpenHandCursor)
        else:
            self.unsetCursor()

    def _on_press(self, event):
        if (event.button == 1 and bool(getattr(event, 'dblclick', False))
                and event.inaxes is self.ax):
            self._restore_home_view()
            return
        if (event.button != 1 or event.inaxes is not self.ax or event.xdata is None or event.ydata is None
                or self._active_layer not in ('base1', 'base2')):
            return
        rec = self._records.get(self._active_layer)
        if rec is None:
            return
        self._drag_state = (
            float(event.xdata), float(event.ydata),
            float(rec.get('offset_x', 0.0)), float(rec.get('offset_y', 0.0)),
        )
        self._set_drag_cursor(closed=True)

    def _on_motion(self, event):
        if self._drag_state is None or event.inaxes is not self.ax or event.xdata is None or event.ydata is None:
            return
        now = time.monotonic()
        if now - self._last_drag_emit < 0.035:
            return
        self._last_drag_emit = now
        start_x, start_y, offset_x, offset_y = self._drag_state
        self.layer_moved.emit(
            self._active_layer,
            offset_x + float(event.xdata) - start_x,
            offset_y + float(event.ydata) - start_y,
            False,
        )

    def _on_release(self, event):
        if self._drag_state is None:
            return
        layer = self._active_layer
        start_x, start_y, offset_x, offset_y = self._drag_state
        self._drag_state = None
        self._set_drag_cursor(closed=False)
        if event.inaxes is self.ax and event.xdata is not None and event.ydata is not None:
            final_x = offset_x + float(event.xdata) - start_x
            final_y = offset_y + float(event.ydata) - start_y
        else:
            rec = self._records.get(layer)
            final_x = float(rec.get('offset_x', offset_x)) if rec is not None else offset_x
            final_y = float(rec.get('offset_y', offset_y)) if rec is not None else offset_y
        self.layer_moved.emit(layer, final_x, final_y, True)

    def _on_scroll(self, event):
        """Zoom around the cursor without changing any registration data."""
        if event.inaxes is not self.ax or event.xdata is None or event.ydata is None:
            return
        step = float(getattr(event, 'step', 0.0) or 0.0)
        if event.button == 'up' or step > 0:
            scale = 0.85
        elif event.button == 'down' or step < 0:
            scale = 1.0 / 0.85
        else:
            return
        if not np.isfinite(event.xdata) or not np.isfinite(event.ydata):
            return

        def scaled_limits(limits, center):
            low, high = map(float, limits)
            return (center + (low - center) * scale,
                    center + (high - center) * scale)

        self.ax.set_xlim(scaled_limits(self.ax.get_xlim(), float(event.xdata)))
        self.ax.set_ylim(scaled_limits(self.ax.get_ylim(), float(event.ydata)))
        self.draw_idle()

    def _restore_home_view(self):
        if self._home_limits is None:
            return
        self.ax.set_xlim(self._home_limits[0])
        self.ax.set_ylim(self._home_limits[1])
        self.draw_idle()

    def plot_registration(self, stack, base1, base2, tolerance, active_layer, diag,
                          preserve_view=False):
        record_key = tuple(
            None if rec is None else (id(rec.get('x')), id(rec.get('y')), len(rec.get('x', [])))
            for rec in (stack, base1, base2))
        data_changed = record_key != self._record_key
        previous_limits = None
        if preserve_view and not data_changed and self.ax.has_data():
            previous_limits = (self.ax.get_xlim(), self.ax.get_ylim())
        self._records = {'stack': stack, 'base1': base1, 'base2': base2}
        self._record_key = record_key
        self._active_layer = active_layer if active_layer in ('base1', 'base2') else None
        self.fig.clear()
        self.ax = self.fig.add_subplot(111)
        ax = self.ax
        ax.clear()
        if stack is None and base1 is None and base2 is None:
            ax.text(0.5, 0.5, "依次写入堆叠总成、单片 1 / 单片 2 后显示 XY 点云",
                    transform=ax.transAxes, ha='center', va='center', color='#8a94a3')
            ax.set_axis_off()
            self._home_limits = None
            self.draw_idle()
            return

        ax.set_axis_on()
        ax.set_title(f"对齐判定: |ΔXY| ≤ {float(tolerance):.3f} mm", fontsize=10, color='#46505a')
        ax.set_xlabel("X (mm)")
        ax.set_ylabel("Y (mm)")
        ax.grid(True, linestyle='-', linewidth=0.6, color='#edf0f3')

        layers = (
            ('stack', stack, '堆叠总成（固定基准）', '#7b8490', 10, 0.52, 1),
            ('base1', base1, '单片 1', '#2563eb', 12, 0.68, 2),
            ('base2', base2, '单片 2', '#7c3aed', 12, 0.68, 3),
        )
        for key, rec, label, color, size, alpha, zorder in layers:
            x, y = self._display_xy(rec)
            if len(x):
                suffix = " [当前可拖动]" if key == self._active_layer else ""
                ax.scatter(x, y, s=size, c=color, alpha=alpha, edgecolors='none',
                           label=f"{label}{suffix} ({int(rec['n']):,})",
                           rasterized=True, zorder=zorder)

        highlight_key = self._active_layer
        if highlight_key is None and diag is not None:
            highlight_key = 'final'
        if stack is not None and diag is not None:
            if highlight_key == 'final':
                valid = np.asarray(diag.get('final_valid', []), dtype=bool)
                highlight_label = "全部参与扣减点"
            else:
                layer_diag = (diag.get('layers') or {}).get(highlight_key, {})
                valid = np.asarray(layer_diag.get('valid', []), dtype=bool)
                highlight_label = "当前层已对齐点"
            sx = np.asarray(stack['x'], dtype=float)
            sy = np.asarray(stack['y'], dtype=float)
            finite = np.isfinite(sx) & np.isfinite(sy)
            if len(valid) == len(sx):
                valid = valid & finite
                indices = np.flatnonzero(valid)
                full_count = len(indices)
                if len(indices) > 40000:
                    indices = indices[np.linspace(0, len(indices) - 1, 40000, dtype=int)]
                if len(indices):
                    ax.scatter(sx[indices], sy[indices], s=30, facecolors='none',
                               edgecolors='#ef4444', linewidths=0.9, alpha=0.95,
                               label=f"{highlight_label} ({full_count:,})", rasterized=True, zorder=6)

        # Recreating the axes resets aspect to 'auto'. Limits alone do not
        # preserve the physical XY scale on a rectangular canvas.
        set_xy_equal_aspect(ax)
        if previous_limits is not None:
            ax.set_xlim(previous_limits[0])
            ax.set_ylim(previous_limits[1])
        else:
            self._home_limits = (ax.get_xlim(), ax.get_ylim())
        active_text = {
            'base1': '当前：单片 1，可左键拖动；滚轮缩放，双击复位',
            'base2': '当前：单片 2，可左键拖动；滚轮缩放，双击复位',
        }.get(self._active_layer, '请选择单片层进行粗对齐；滚轮缩放，双击复位')
        ax.text(0.01, 0.99, active_text, transform=ax.transAxes, ha='left', va='top',
                fontsize=9, color='#374151',
                bbox=dict(boxstyle='round,pad=0.28', fc='white', ec='#e5e7eb', alpha=0.90))
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(loc='lower right', frameon=True, fontsize=8)
        self._set_drag_cursor()
        self.draw()

    def plot_diagnostic(self, diag):
        """兼容旧调用；新界面统一走 plot_registration。"""
        self.plot_registration(
            self._records.get('stack'), self._records.get('base1'), self._records.get('base2'),
            float(diag.get('tolerance', 0.05)) if diag else 0.05,
            self._active_layer, diag,
        )


class EmptyStateOverlay(QFrame):
    """Centered hint shown over the plot grid until a file is loaded."""
    open_requested = pyqtSignal()

    def __init__(self, parent):
        super().__init__(parent)
        self.setObjectName("emptyState")
        self.setStyleSheet(
            "#emptyState { background: rgba(255,255,255,0.96); border: 1px dashed #c4d3e2; border-radius: 16px; }"
            "#emptyStateTitle { color: #202830; font-size: 18px; font-weight: 600; }"
            "#emptyStateBody { color: #5b6672; font-size: 13px; }"
            "#emptyStateFormats { color: #7b8590; font-size: 12px; }")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(36, 28, 36, 28)
        layout.setSpacing(10)
        title = QLabel("尚未载入数据")
        title.setObjectName("emptyStateTitle")
        body = QLabel("将数据文件拖入窗口，或点击下方按钮选择文件")
        body.setObjectName("emptyStateBody")
        formats = QLabel("支持 XYZ 点表、Z 矩阵、Zygo、Precitec、Excel 等格式")
        formats.setObjectName("emptyStateFormats")
        button = QPushButton("打开文件")
        button.setObjectName("accentBtn")
        button.setFixedSize(150, 38)
        button.clicked.connect(self.open_requested.emit)
        for label in (title, body, formats):
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            layout.addWidget(label)
        layout.addSpacing(6)
        layout.addWidget(button, 0, Qt.AlignmentFlag.AlignHCenter)
        parent.installEventFilter(self)
        self._reposition()

    def eventFilter(self, obj, event):
        if obj is self.parentWidget() and event.type() == QEvent.Type.Resize:
            self._reposition()
        return False

    def showEvent(self, event):
        super().showEvent(event)
        self._reposition()
        self.raise_()

    def _reposition(self):
        parent = self.parentWidget()
        if parent is None:
            return
        self.adjustSize()
        size = self.sizeHint()
        self.setGeometry((parent.width() - size.width()) // 2,
                         (parent.height() - size.height()) // 2,
                         size.width(), size.height())
