"""Named feature workspace with datum alignment and point conversion."""
from pathlib import Path
from copy import deepcopy
from collections import OrderedDict
import re
import csv
import json
import shutil
import tempfile
from html import escape

import numpy as np
from matplotlib.figure import Figure
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from PyQt6.QtCore import QPointF, QSignalBlocker, Qt
from PyQt6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap, QPolygonF
from PyQt6.QtWidgets import (
    QInputDialog, QMenu, QMessageBox, QScrollArea, QAbstractItemView, QCheckBox, QComboBox, QHeaderView, QPlainTextEdit, QDoubleSpinBox, QFormLayout,
    QDialog, QDialogButtonBox, QFrame, QSizePolicy, QHBoxLayout, QLabel, QLineEdit, QPushButton, QStackedWidget, QTabBar,
    QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)
from .quality import evaluate as evaluate_quality, residuals as geometric_residuals
from .alignment import Feature, alignment, constructed, measured, resolve_origin
from .engine import ANGLE_MODES, ordered_angles, fit_center, fit_plane, fit_plane_with_outlier_rejection, normal_angles_in_frame, plane_angle_deg
from .matrix_leveling import run_leveling
from surface_analyzer.workers import TaskCancelled

try:
    from surface_analyzer.plotting import DEFAULT_3D_AZIMUTH, DEFAULT_3D_ELEVATION
except ImportError:  # pragma: no cover - standalone fallback
    DEFAULT_3D_ELEVATION, DEFAULT_3D_AZIMUTH = 45.0, -135.0

try:
    from surface_analyzer import theme as _theme
except ImportError:  # pragma: no cover - standalone fallback
    _theme = None

try:
    from surface_analyzer.widgets import NoWheelComboBox
except ImportError:  # pragma: no cover - standalone fallback
    class NoWheelComboBox(QComboBox):
        def wheelEvent(self, event):
            event.ignore()


class NoWheelDoubleSpinBox(QDoubleSpinBox):
    def wheelEvent(self, event):
        event.ignore()


def _is_dark_theme():
    return bool(_theme is not None and _theme.is_dark())


UNITS = {'°': 1., 'mrad': np.pi / 180 * 1000, 'µrad': np.pi / 180 * 1e6}
COLORS = ('#4588c4', '#e7883a', '#35a083', '#936bc4')


def divider():
    line = QFrame()
    line.setFrameShape(QFrame.Shape.VLine)
    line.setFixedHeight(20)
    return line


def label(text):
    widget = QLabel(text)
    widget.setWordWrap(True)
    return widget


def matrix_spec(snapshot, cancelled):
    from surface_analyzer.workers import sha256_file
    info = snapshot['import_info']
    path = Path(snapshot['source_path'])
    if sha := info.get('source_sha256'):
        if sha256_file(path, cancel_event=cancelled) != sha:
            raise ValueError('源文件已变化，请重新添加特征。')
    invalid_values = info.get('matrix_invalid_values')
    if invalid_values is None:
        invalid_values = [-1000., -999.999]
    return dict(path=str(path), rows=info['matrix_rows'], cols=info['matrix_cols'],
                start_row=info['matrix_data_start_row'],
                pitch_um=[info['matrix_pitch_x_um'], info['matrix_pitch_y_um']],
                z_unit=info['matrix_z_unit'], origin_mm=[0., (info['matrix_rows']-1)*info['matrix_pitch_y_um']/1000, 0.],
                roi_mm=None, y_sign=-1, invalid_values=invalid_values)


def replayable(snapshot):
    info = snapshot['import_info']
    # Only the text matrix reader has a replayable row layout. Container
    # formats expose a grid too, but their source is not a table of heights.
    fields = ('matrix_rows', 'matrix_cols', 'matrix_data_start_row',
              'matrix_pitch_x_um', 'matrix_pitch_y_um', 'matrix_z_unit')
    return (info.get('sampled') and info.get('height_matrix')
            and not info.get('builtin_instrument') and not info.get('format_extension_id')
            and snapshot.get('source_path') and all(info.get(k) for k in fields)
            and not info.get('selection_processed') and not snapshot.get('transform_pipeline')
            and not snapshot['roi']['shapes']
            and not len(snapshot['manual_deletion']['deleted_point_indices'])
            and snapshot['filter']['mode_index'] == 0)


def direction_tilt(normal):
    return plane_angle_deg(normal, np.array([0., 0., 1.]))


class FeatureTable(QTableWidget):
    def mousePressEvent(self, event):
        # Row actions must not replace the user's batch selection.
        if event.button() == Qt.MouseButton.RightButton:
            event.accept()
            return
        index = self.indexAt(event.position().toPoint())
        if not index.isValid():
            return
        row = index.row()
        item = self.item(row, 0)
        shift = event.modifiers() & Qt.KeyboardModifier.ShiftModifier
        ctrl = event.modifiers() & Qt.KeyboardModifier.ControlModifier
        rect = self.visualItemRect(item)
        from PyQt6.QtWidgets import QStyle
        indicator = self.style().pixelMetric(QStyle.PixelMetric.PM_IndicatorWidth)
        if shift or ctrl or (index.column()==0 and event.position().x()-rect.left() <= indicator+10):
            first = getattr(self, 'anchor', row) if shift else row
            self.toggle_range(first, row, item.checkState() != Qt.CheckState.Checked)
        else:
            self.show_detail(item.toolTip())
        if not shift:
            self.anchor = row
        event.accept()

    def mouseReleaseEvent(self, event):
        event.accept()

    def mouseMoveEvent(self, event):
        if not event.buttons():
            super().mouseMoveEvent(event)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, 'fit_name'):
            self.fit_name()


def decode_frames(data):
    if not isinstance(data,dict):
        raise ValueError('缺少坐标系字典')
    for name, frame in data.items():
        if not name or name in ('machine','custom','per_axis') or frame['name'] != name:
            raise ValueError('坐标系名称无效')
        basis = np.asarray(frame['basis'],dtype=float)
        origin = np.asarray(frame['origin'],dtype=float)
        d = frame['definition']
        if (not isinstance(d,dict) or not isinstance(frame['sources'],list)
                or not all(isinstance(x,str) for x in frame['sources'])
                or not isinstance(d['source_keys'],list)
                or not all(isinstance(x,str) or type(x) is int and x in range(3) for x in d['source_keys'])
                or not isinstance(d.get('axis_origins',[]),list)
                or not all(isinstance(x,str) for x in d.get('axis_origins',[]))
                or not isinstance(frame['axes'],list)
                or not isinstance(d['custom_origin'],list) or not np.isfinite(basis).all()
                or basis.shape!=(3,3) or origin.shape!=(3,) or not np.isfinite(origin).all()
                or not np.allclose(basis @ basis.T,np.eye(3),atol=1e-8)
                or np.linalg.det(basis)<0 or len(frame['axes'])!=2
                or any(x not in ('+X','-X','+Y','-Y','+Z','-Z') for x in frame['axes'])
                or len(frame['sources'])!=2 or not isinstance(frame['origin_source'],str)
                or len(d['source_keys'])!=2 or not isinstance(d['origin_key'],str)
                or len(d.get('axis_origins',['machine']*3))!=3
                or len(d['custom_origin'])!=3 or not all(type(x) in (int,float) and np.isfinite(x)
                                                         for x in d['custom_origin'])):
            raise ValueError('坐标系参数无效')
        frame.update(basis=basis,origin=origin)
    return data


class FrameForm(QWidget):
    def __init__(self):
        super().__init__()
        from PyQt6.QtWidgets import QGridLayout
        self.grid = QGridLayout(self)
        self.grid.setContentsMargins(2,2,2,2)
        self.grid.setVerticalSpacing(3)
        self.fields = []
        self.wide = False

    def add_pair(self, title, control):
        self.fields.append((QLabel(title), control))

    def arrange(self):
        for i,(label,control) in enumerate(self.fields):
            r, c = divmod(i, 2 if self.wide else 1)
            self.grid.addWidget(label,r,c*2)
            self.grid.addWidget(control,r,c*2+1)
        self.grid.setColumnStretch(1,1)
        self.grid.setColumnStretch(3,int(self.wide))

    def resizeEvent(self,event):
        super().resizeEvent(event)
        if self.wide != (self.width() >= 720):
            self.wide = not self.wide
            self.arrange()
            from PyQt6.QtCore import QTimer
            if not hasattr(self, 'reflow_timer'):
                self.reflow_timer = QTimer(self)
                self.reflow_timer.setSingleShot(True)
                self.reflow_timer.timeout.connect(self.reflow)
            self.reflow_timer.start(0)


class StepPages(QStackedWidget):
    """Keep hidden coordinate controls out of the active page's geometry."""
    def minimumSizeHint(self):
        page = self.currentWidget()
        return page.minimumSizeHint() if page else super().minimumSizeHint()

    def sizeHint(self):
        page = self.currentWidget()
        return page.sizeHint() if page else super().sizeHint()


class GenericPlaneFitModule:
    key = 'generic-plane-fit'
    label = '通用三维\n拟合'
    caption = '通用三维拟合'
    export_label = '导出特征结果'

    def __init__(self, host):
        self.host = host
        self.records = {}
        self.converted = {}
        self.frame = None
        self.frames = {}
        if hasattr(host, 'settings_value'):
            try:
                self.frames = decode_frames(json.loads(host.settings_value('frames_v1','{}')))
            except (TypeError, ValueError, KeyError, OverflowError):
                host.status('已保存的坐标系数据无效，未载入。')
        self.frame_results = OrderedDict()
        self.hidden = set()
        self.draft_frame = None
        self._multi = False

    @staticmethod
    def icon(color):
        pixmap = QPixmap(48, 48)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor(color), 3))
        painter.drawPolygon(QPolygonF([QPointF(5, 29), QPointF(26, 21),
                                      QPointF(43, 29), QPointF(22, 39)]))
        painter.drawLine(24, 29, 24, 7)
        painter.drawLine(24, 7, 18, 13)
        painter.drawLine(24, 7, 30, 13)
        painter.end()
        return QIcon(pixmap)

    def message(self, text):
        self.note.setText(text)
        self.note.setVisible(bool(text))
        if not self.note.isVisible():
            self.host.status(text)

    def build_sidebar(self, parent):
        layout = QVBoxLayout(parent)
        layout.setContentsMargins(6, 4, 6, 4)
        layout.setSpacing(5)
        row = QHBoxLayout()
        self.frame_title = QLabel('当前坐标系')
        row.addWidget(self.frame_title)
        self.frame_picker = NoWheelComboBox()
        self.frame_picker.activated.connect(self.switch_frame)
        row.addStretch()
        self.machine = QPushButton('回机器系')
        self.machine.setToolTip('回到机器坐标系')
        self.machine.clicked.connect(lambda: self.switch_frame(0))
        row.addWidget(self.machine)
        layout.addLayout(row)
        layout.addWidget(self.frame_picker)
        self.summary = label('暂无输入')
        self.summary.setMaximumHeight(44)
        layout.addWidget(self.summary)
        self.name = QLineEdit()
        self.name.setPlaceholderText('特征名称（可自动命名）')
        layout.addWidget(self.name)
        self.kind = NoWheelComboBox()
        self.kind.addItems(('平面', '直线', '圆', '球', '点（已有坐标）', '测点集'))
        self.kind.addItem('理论点（手动输入）')
        self.kind.currentTextChanged.connect(self.update_kind)
        layout.addWidget(self.kind)
        self.reject = QCheckBox('拟合平面时剔除异常点')
        layout.addWidget(self.reject)
        self.add = QPushButton('＋ 添加主控当前点集')
        self.add.setObjectName('accentBtn')
        self.add.clicked.connect(self.add_current)
        layout.addWidget(self.add)
        self.table = FeatureTable(0, 4)
        self.table.setHorizontalHeaderLabels(('特征', '类型', '测点数', '状态'))
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().hide()
        header = self.table.horizontalHeader()
        self.table.toggle_range = self.check_range
        self.table.show_detail = lambda text: self.detail.setPlainText(text) if self.detail.isVisible() else self.host.status(text)
        header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        header.setMinimumSectionSize(44)
        self.table.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        fm = header.fontMetrics()
        defaults = [fm.horizontalAdvance(t)+14 for t in ('测点集','999,999','已拟合')]
        read = getattr(self.host, 'settings_value', lambda key, default: default)
        save = getattr(self.host, 'set_setting', lambda *args: None)
        def fit_name():
            self.table.verticalHeader().setVisible(self.table.width() >= sum(defaults)+115)
            if not self.table.manual:
                with QSignalBlocker(header):
                    self.table.setColumnWidth(0, max(56, self.table.viewport().width()-sum(
                        self.table.columnWidth(i) for i in range(1,4))))
        def restore(widths=None):
            with QSignalBlocker(header):
                self.table.manual = bool(widths)
                for i, width in enumerate(widths or defaults, 0 if widths else 1):
                    self.table.setColumnWidth(i, width)
                fit_name()
        try:
            widths = json.loads(read('columns', 'null'))
            restore(widths if isinstance(widths,list) and len(widths)==4 and
                    all(type(w) is int and 44<=w<=10000 for w in widths) else None)
        except (TypeError, ValueError):
            restore()
        def remember(col, old, new):
            if header.isVisible() and new > 0:
                self.table.manual = True
                save('columns', json.dumps([self.table.columnWidth(i) for i in range(4)]))
        header.sectionResized.connect(remember)
        header.sectionHandleDoubleClicked.connect(lambda _: (restore(), save('columns','null')))
        self.table.fit_name = fit_name
        header.setToolTip('拖动调整列宽，双击分隔线恢复默认。')
        self.table.itemSelectionChanged.connect(self.selection_changed)
        self.table.itemChanged.connect(self.visibility_changed)
        self.table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self.feature_menu)
        self.table.setToolTip('勾选即显示并参与运算。Ctrl 点击切换，Shift 点击连续勾选或取消。')
        self.table.setMinimumHeight(85)
        layout.addWidget(self.table, 1)
        self.frame_picker.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.frame_picker.customContextMenuRequested.connect(self.frame_menu)
        from PyQt6.QtGui import QShortcut
        self.delete_key = QShortcut('Delete', self.table)
        self.delete_key.setContext(Qt.ShortcutContext.WidgetShortcut)
        self.delete_key.activated.connect(self.confirm_delete)
        self.note = label('')
        self.note.hide()
        layout.addWidget(self.note)
        self.host.register_task_controls((self.add, self.frame_picker, self.machine, self.name, self.kind, self.reject, self.table))
        return parent

    def build_panel(self):
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(8, 2, 8, 4)
        layout.setSpacing(4)
        top = QHBoxLayout()
        self.workflow = QTabBar()
        self.workflow.setObjectName('workflowTabBar')
        for text in ('1  特征', '2  坐标系', '3  结果'):
            self.workflow.addTab(text)
        top.addWidget(self.workflow, 1)
        top.addWidget(QLabel('角度定义'))
        self.unit = NoWheelComboBox()
        self.unit.addItems(UNITS)
        self.unit.setCurrentText('µrad')
        self.angle_mode = NoWheelComboBox()
        self.angle_mode.addItems(ANGLE_MODES)
        self.angle_mode.setToolTip('相对当前坐标系的固定轴主动旋转，取正 Z 半球主值。竖直面方向不唯一。')
        top.addWidget(self.angle_mode)
        top.addWidget(self.unit)
        layout.addLayout(top)
        self.pages = StepPages()
        from PyQt6.QtWidgets import QLayout
        self.pages.layout().setSizeConstraint(QLayout.SizeConstraint.SetNoConstraint)
        self.step_area = QScrollArea()
        self.step_area.setWidgetResizable(True)
        self.step_area.setFrameShape(QScrollArea.Shape.NoFrame)
        self.step_area.setWidget(self.pages)
        layout.addWidget(self.step_area)
        page = QWidget()
        form = QVBoxLayout(page)
        self.quick_quality = label('')
        form.addWidget(self.quick_quality)
        row = QHBoxLayout()
        self.construct_kind = NoWheelComboBox()
        self.construct_kind.addItems(('两点连线', '两面交线', '三点平面', '两点中点', '方向角平分（和）', '方向角平分（差）', '两面中面（和）', '两面中面（差）', '方向投影到平面', '三中心拟合线'))
        self.construct_kind.setAccessibleName('构造方式')
        self.construct_kind.setToolTip('构造方式')
        row.addWidget(self.construct_kind)
        self.operands = [NoWheelComboBox() for _ in range(3)]
        self.operand_titles = []
        for i, combo in enumerate(self.operands, 1):
            title = QLabel(f'特征{i}')
            combo.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            combo.setMinimumWidth(68)
            title.setBuddy(combo)
            self.operand_titles.append(title)
            row.addWidget(title)
            row.addWidget(combo, 1)
        form.addLayout(row)
        row = QHBoxLayout()
        row.addWidget(QLabel('名称'))
        self.construct_name = QLineEdit()
        self.construct_name.setPlaceholderText('构造特征名称（可选）')
        self.construct_name.setMaximumWidth(310)
        self.construct_name.setMinimumWidth(55)
        row.addWidget(self.construct_name, 1)
        self.construct_button = QPushButton('构造特征')
        row.addWidget(self.construct_button)
        row.addStretch()
        self.construct_button.clicked.connect(self.construct_feature)
        form.addLayout(row)
        self.construct_hint = label('两点连线按第一项指向第二项；构造后可作为建系方向或原点来源。')
        form.addWidget(self.construct_hint)
        self.construct_kind.currentIndexChanged.connect(self.sync_operands)
        form.setContentsMargins(2, 2, 2, 2)
        self.pages.addWidget(page)
        page = QWidget()
        outer = QHBoxLayout(page)
        outer.setContentsMargins(0, 0, 0, 0)
        fields = FrameForm()
        fields.reflow = self.fit_step_height
        outer.addWidget(fields, 1)
        form = fields.grid
        self.sources, self.axes = [], []
        for title, default in (('主轴方向', '+Z'), ('绕主轴定向', '+X')):
            row = QWidget()
            line = QHBoxLayout(row)
            line.setContentsMargins(0, 0, 0, 0)
            source, axis = NoWheelComboBox(), NoWheelComboBox()
            axis.addItems([sign+a for a in 'XYZ' for sign in ('+', '-')])
            axis.setCurrentText(default)
            self.sources.append(source)
            self.axes.append(axis)
            line.addWidget(source, 1)
            line.addWidget(axis)
            fields.add_pair(title, row)
        self.origin = NoWheelComboBox()
        fields.add_pair('原点位置', self.origin)
        self.axis_origins = [NoWheelComboBox() for _ in 'XYZ']
        self.axis_origin_row = QWidget()
        axis_line = QHBoxLayout(self.axis_origin_row)
        axis_line.setContentsMargins(0, 0, 0, 0)
        for axis, combo in zip('XYZ', self.axis_origins):
            axis_line.addWidget(QLabel(axis+'′ 归零'))
            axis_line.addWidget(combo, 1)
            combo.setToolTip('点/中心：该轴坐标归零；平面：原点落在该平面。三个约束须独立。')
        form.addWidget(self.axis_origin_row,4,0,1,4)
        row = QWidget()
        line = QHBoxLayout(row)
        line.setContentsMargins(0, 0, 0, 0)
        self.origin_inputs = []
        for axis in 'XYZ':
            spin = NoWheelDoubleSpinBox()
            spin.setRange(-1e9, 1e9)
            spin.setDecimals(8)
            spin.setPrefix(axis+' ')
            spin.setSuffix(' mm')
            line.addWidget(spin)
            self.origin_inputs.append(spin)
        self.origin_row = row
        form.addWidget(row,5,0,1,4)
        self.frame_name = QLineEdit('工件坐标系')
        fields.add_pair('坐标系名称', self.frame_name)
        fields.arrange()
        self.apply = QPushButton('保存并应用坐标系')
        self.apply.setObjectName('accentBtn')
        self.apply.setToolTip('同名默认另存，覆盖须确认。右键当前坐标系可删除。')
        self.apply.clicked.connect(self.build_frame)
        row = QHBoxLayout()
        self.discard = QPushButton('放弃草稿')
        self.discard.clicked.connect(lambda: self.switch_frame(self.frame_picker.currentIndex()))
        self.frame_note = label('默认沿用机器 XYZ 方向和机器原点。')
        self.frame_note.setMaximumHeight(36)
        row.addWidget(self.frame_note,1)
        row.addWidget(self.discard)
        row.addWidget(self.apply)
        form.addLayout(row,6,0,1,4)
        form.setContentsMargins(2, 2, 2, 2)
        self.pages.addWidget(page)
        page = QWidget()
        form = QVBoxLayout(page)

        self.results = QTableWidget(0, 12)
        self.results.setHorizontalHeaderLabels(('特征', 'Rx', 'Ry', 'RMS (µm)', '残差 PV (µm)', '拟合前点数', '拟合后点数', '质量警告', '统计范围'))
        self.results.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.results.horizontalHeader().setStretchLastSection(False)
        for column, width in enumerate((105, 90, 90, 85, 90, 90, 90, 170, 100)):
            self.results.setColumnWidth(column, width)
        self.results.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.results.setTextElideMode(Qt.TextElideMode.ElideNone)
        self.results.setMinimumHeight(83)
        self.results.setMaximumHeight(120)
        self.results.setToolTip('拟合前为主控当前有效点数，拟合后为本模块剔除后保留点数。PV 为该几何残差最大值减最小值。')
        form.addWidget(self.results)
        self.comparison = label('选中两个有方向的特征可查看无向夹角。')
        self.comparison.setWordWrap(False)
        self.comparison.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.conversion_note = QLabel()
        status = QHBoxLayout()
        status.addWidget(self.comparison, 1)
        status.addWidget(self.conversion_note)
        form.addLayout(status)
        form.setSpacing(4)
        row = QHBoxLayout()
        self.convert = QPushButton('转换测点')
        self.convert.setToolTip('建立坐标系后，选择带测点的特征进行转换。')
        self.convert.setObjectName('accentBtn')
        self.convert.clicked.connect(self.convert_selected)
        row.addWidget(self.convert)
        self.preview = QPushButton('送回主控')
        self.preview.setToolTip('选择一个已转换的特征或运算结果，送回主控查看。')
        self.preview.clicked.connect(self.preview_current)
        row.addWidget(self.preview)
        row.addWidget(divider())
        from .surface_math import open_math
        self.math_button = QPushButton('多面运算…')
        self.math_button.setToolTip('选择 2 至 3 个面，或一个绝对面和一个同向补偿量。')
        self.math_button.clicked.connect(lambda: open_math(self))
        row.addWidget(self.math_button)
        from .rigid_dialog import open_rigid
        self.rigid_button = QPushButton('刚体对齐…')
        self.rigid_button.setToolTip('勾选两个平面或测点集，固定 A 并调整 B。')
        self.rigid_button.clicked.connect(lambda:open_rigid(self))
        row.addWidget(self.rigid_button)
        self.more_math = QPushButton('更多…')
        menu = QMenu(self.more_math)
        self.math_action = menu.addAction('多面运算…', self.math_button.click)
        self.rigid_action = menu.addAction('刚体对齐…', self.rigid_button.click)
        self.more_math.setMenu(menu)
        self.more_math.hide()
        row.addWidget(self.more_math)
        row.addStretch()
        form.addLayout(row)
        form.setContentsMargins(2, 2, 2, 2)
        self.pages.addWidget(page)
        views = QHBoxLayout()
        self.view = NoWheelComboBox()
        self.view.addItems(('3D 点云', 'XY 投影', 'XZ 投影', 'YZ 投影', '拟合残差', '多面形貌'))
        self.view.currentIndexChanged.connect(self.render)
        views.addWidget(self.view)
        reset = QPushButton('复位')
        reset.setToolTip('复位视图')
        reset.clicked.connect(self.reset_view)
        views.addWidget(reset)
        self.color_title = divider()
        views.addWidget(self.color_title)
        self.color_mode = QTabBar()
        self.color_mode.setObjectName('fitColorTabs')
        self.color_mode.setDrawBase(False)
        for note in (self.quick_quality, self.construct_hint, self.frame_note, self.comparison, self.conversion_note):
            note.setObjectName('mutedNote')
        for title in ('特征颜色', '坐标高度', '拟合残差'):
            self.color_mode.addTab(title)
        self.color_mode.setExpanding(False)
        self.color_mode.setAccessibleName('测点着色方式')
        self.color_mode.currentChanged.connect(self._on_color_mode_changed)
        views.addWidget(self.color_mode)
        from surface_analyzer.color_scale_widget import ColorScaleButton
        self.color_scale = ColorScaleButton(allow_global=False, default_cmap='turbo')
        self.color_scale.configChanged.connect(lambda _: self.render())
        self.color_scale.setVisible(False)
        views.addWidget(self.color_scale)
        views.addStretch()
        layout.addLayout(views)
        self.figure = Figure(figsize=(7, 4))
        self.ax = self.figure.add_subplot(projection='3d', proj_type='ortho')
        self.ax.view_init(elev=DEFAULT_3D_ELEVATION, azim=DEFAULT_3D_AZIMUTH)
        self.canvas = self.host.make_canvas(self.figure)
        self.projection = self.figure.add_subplot(111, label='projection')
        self.projection.set_visible(False)
        self.colorbar_ax = self.figure.add_axes([.90, .18, .018, .62])
        self.colorbar_ax.set_visible(False)
        self.colorbar = None
        self.canvas.mpl_connect('scroll_event', self.scroll_plot)
        from PyQt6.QtCore import QTimer
        self._compact_timer = QTimer(self.canvas)
        self._compact_timer.setSingleShot(True)
        self._compact_timer.timeout.connect(self._check_compact)
        self.canvas.mpl_connect('resize_event', lambda event: self._compact_timer.start(0))
        self.canvas.setMinimumHeight(48)
        layout.addWidget(self.canvas, 1)
        self.detail = QPlainTextEdit()
        self.detail.setReadOnly(True)
        self.detail.setMinimumHeight(40)
        self.detail.setMaximumHeight(68)
        self.detail.setStyleSheet('QPlainTextEdit { border: none; background: transparent; }')
        self.detail.setPlainText('尚无特征。请从主控添加当前点集。')
        layout.addWidget(self.detail)
        from .multisurface import MultiSurface
        self.layers = MultiSurface(self.host, NoWheelComboBox, NoWheelDoubleSpinBox)
        layout.addWidget(self.layers, 1)
        self.layers.hide()
        views.insertWidget(2, self.layers.scale)
        self.workflow.currentChanged.connect(self.change_step)
        self.workflow.tabBarClicked.connect(lambda _: self.view.setCurrentIndex(0) if self.view.currentIndex() == 5 else None)
        self.unit.currentIndexChanged.connect(self.render)
        self.angle_mode.currentIndexChanged.connect(self.render)
        for combo in (*self.sources, *self.axes, self.origin, *self.axis_origins):
            combo.currentIndexChanged.connect(self.invalidate_frame)
        for spin in self.origin_inputs:
            spin.valueChanged.connect(self.invalidate_frame)
        self.host.register_task_controls((self.construct_button, self.construct_name, self.construct_kind,
            *self.operands, *self.sources, *self.axes, self.origin, *self.axis_origins, *self.origin_inputs,
            self.frame_name, self.apply, self.convert, self.discard, self.preview, self.math_button, self.rigid_button, self.more_math))
        for combo in (*self.operands, *self.sources, *self.axis_origins, self.origin, self.frame_picker):
            combo.setMinimumContentsLength(4)
            combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.refresh()
        self.change_step(0)
        return panel

    def update_kind(self):
        manual = self.kind.currentIndex() == 6
        self.add.setText('＋ 输入坐标点' if manual else '＋ 添加主控当前点集')
        self.reject.setVisible(self.kind.currentText() == '平面')

    def send_current(self, kind):
        self.kind.setCurrentText(kind)
        self.name.clear()
        self.add_current()

    def selected(self):
        return [name for name in self.records if name not in self.hidden]

    def selection_changed(self):
        names = {i.text() for i in self.table.selectedItems() if i.column() == 0}
        self.hidden = set(self.records) - names
        with QSignalBlocker(self.table):
            for row in range(self.table.rowCount()):
                item = self.table.item(row, 0)
                item.setCheckState(Qt.CheckState.Checked if item.text() in names else Qt.CheckState.Unchecked)
        if len(self.records) >= 20:
            from PyQt6.QtCore import QTimer
            if not hasattr(self, '_batch'):
                self._batch = QTimer(self.table)
                self._batch.setSingleShot(True)
                self._batch.timeout.connect(self._flush_selection)
            self._batch.start(16)
            self._selection_actions(self.selected())
        else:
            self._flush_selection()

    def _flush_selection(self):
        self.sync_operands()
        self.render()

    def visibility_changed(self, item):
        if item.column() != 0 or item.text() not in self.records:
            return
        self.check_range(item.row(), item.row(), item.checkState() == Qt.CheckState.Checked)

    def check_range(self, start, end, checked):
        if min(start,end)<0 or max(start,end)>=self.table.rowCount():
            return
        with QSignalBlocker(self.table):
            for row in range(min(start,end), max(start,end)+1):
                for col in range(self.table.columnCount()):
                    cell = self.table.item(row,col)
                    if cell is not None:
                        cell.setSelected(checked)
        self.selection_changed()

    def feature_menu(self, pos):
        item = self.table.itemAt(pos)
        if item is None:
            return
        target = self.table.item(item.row(), 0).text()
        menu = QMenu(self.table)
        rename = menu.addAction('重命名…')
        remove = menu.addAction(f'移除「{target}」')
        action = menu.exec(self.table.viewport().mapToGlobal(pos))
        menu.deleteLater()
        if action is remove:
            self.remove_features([target])
        elif action is rename:
            name, ok = QInputDialog.getText(self.table, '重命名特征', '新名称', text=target)
            if ok:
                self.rename_feature(target, name.strip())

    def rename_feature(self, old, new):
        if old == new or old not in self.records:
            return
        if not new or new in self.records or new in self.frames or new in ('machine', 'custom', 'per_axis'):
            self.message('名称为空、重复或为系统保留名称。')
            return

        def renamed(value):
            return new if value == old else value

        selection = [renamed(n) for n in self.selected()]
        self.records = {renamed(n): r for n, r in self.records.items()}
        if old in self.hidden:
            self.hidden.remove(old)
            self.hidden.add(new)
        for record in self.records.values():
            if record.get('operands'):
                record['operands'] = list(map(renamed, record['operands']))
        for results in self.frame_results.values():
            if old in results:
                results[new] = results.pop(old)
        frames = [*self.frames.values(), self.frame]
        frames.extend(r['frame'] for group in self.frame_results.values() for r in group.values())
        for frame in frames:
            if not frame or not frame.get('definition'):
                continue
            definition = frame['definition']
            for key in ('source_keys', 'axis_origins'):
                if key in definition:
                    definition[key] = list(map(renamed, definition[key]))
            definition['origin_key'] = renamed(definition['origin_key'])
            frame['sources'] = list(map(renamed, frame.get('sources', [])))
            if definition['origin_key'] == 'per_axis':
                axes = definition['axis_origins']
                frame['origin_source'] = '按 X′ / Y′ / Z′ 分别约束：' + '，'.join(
                    axis+'′='+('机器原点' if key == 'machine' else str(key))
                    for axis, key in zip('XYZ', axes))
            else:
                frame['origin_source'] = renamed(frame.get('origin_source'))
        for combo in (*self.sources, self.origin, *self.axis_origins):
            if combo.currentData() == old:
                with QSignalBlocker(combo):
                    combo.setItemData(combo.currentIndex(), new)
        if old in self.layers.settings:
            self.layers.settings[new] = self.layers.settings.pop(old)
        self.layers.configs = {(mode, renamed(name)): cfg
                               for (mode, name), cfg in self.layers.configs.items()}
        self.save_frames()
        self.refresh(selection=selection)

    def save_frames(self):
        if hasattr(self.host, 'set_setting'):
            saved = {k:v for k,v in self.frames.items() if not v.get('workflow_id')}
            self.host.set_setting('frames_v1', json.dumps(saved, ensure_ascii=False,
                allow_nan=False, default=lambda value: value.tolist()))

    def import_frames(self):
        from PyQt6.QtWidgets import QFileDialog
        path, _ = QFileDialog.getOpenFileName(self.frame_picker,'导入已保存的坐标系','','JSON (*.json)')
        if not path:
            return
        try:
            payload = json.loads(Path(path).read_text(encoding='utf-8-sig'))
            frames = decode_frames(payload['saved_frames'])
            json.dumps(frames,allow_nan=False,default=lambda value:value.tolist())
            if not frames or set(frames).intersection(set(self.frames) | set(self.records)):
                raise ValueError('无坐标系或名称冲突，请先核对名称。')
        except (OSError, ValueError, KeyError, TypeError, OverflowError) as exc:
            return self.message('坐标系导入失败：'+str(exc))
        for frame in frames.values():
            frame.pop('workflow_id', None)
        self.frames.update(frames)
        self.save_frames()
        self.refresh()
        self.message(f'已导入 {len(frames)} 个坐标系，请在左侧选择并核对机器基准。')

    def frame_menu(self, pos):
        menu = QMenu(self.frame_picker)
        menu.addAction('导入坐标系 JSON…', self.import_frames)
        if self.frame:
            menu.addAction('删除当前工件系', self.delete_frame)
        menu.exec(self.frame_picker.mapToGlobal(pos))

    def delete_frame(self):
        if self.frame:
            key = self.frame['name']
            self.frames.pop(key, None)
            self.save_frames()
            self.frame_results.pop(key, None)
            self.switch_frame(0)

    def switch_frame(self, index):
        self.draft_frame = None
        if index:
            self.apply_selected_frame(self.frame_picker.itemData(index))
            return
        self.frame = None
        self.converted = {}
        with QSignalBlocker(self.frame_picker):
            self.frame_picker.setCurrentIndex(0)
        for combo, key in zip((*self.sources, self.origin), (2, 0, 'machine')):
            with QSignalBlocker(combo):
                combo.setCurrentIndex(combo.findData(key))
        for combo, axis in zip(self.axes, ('+Z', '+X')):
            with QSignalBlocker(combo):
                combo.setCurrentText(axis)
        self.frame_note.setToolTip('')
        self.frame_note.setText('当前为机器坐标，保存后应用工件系。')
        self.refresh()

    def trim_frame_results(self):
        def size():
            return sum(r['points'].nbytes for results in self.frame_results.values()
                       for r in results.values())
        active = self.frame['name'] if self.frame else None
        while len(self.frame_results)>2 or size()>256*1024*1024:
            key = next((key for key in self.frame_results if key!=active),None)
            if key is None:
                break
            del self.frame_results[key]

    def apply_selected_frame(self, name):
        self.draft_frame = None
        frame=deepcopy(self.frames[name])
        controls=(*self.sources,*self.axes,self.origin,*self.axis_origins,*self.origin_inputs,self.frame_name)
        blockers=[QSignalBlocker(control) for control in controls]
        try:
            definition=frame['definition']
            for combo,key in zip(self.sources,definition['source_keys']):
                index=combo.findData(key)
                if index<0:
                    combo.addItem(str(key)+'（来源已移除）',key)
                    index=combo.count()-1
                combo.setCurrentIndex(index)
            for combo,value in zip(self.axes,frame['axes']): combo.setCurrentText(value)
            key=definition['origin_key']
            index=self.origin.findData(key)
            if index<0:
                self.origin.addItem(str(key)+'（来源已移除）',key)
                index=self.origin.count()-1
            self.origin.setCurrentIndex(index)
            for combo, value in zip(self.axis_origins, definition.get('axis_origins', ['machine']*3)):
                index = combo.findData(value)
                if index < 0:
                    combo.addItem(str(value)+'（来源已移除）',value)
                    index = combo.count()-1
                combo.setCurrentIndex(index)
            for field,value in zip(self.origin_inputs,definition['custom_origin']): field.setValue(value)
            self.frame_name.setText(name)
        finally:
            del blockers
        self.frame=frame
        self.converted=self.frame_results.setdefault(name,{})
        self.frame_results.move_to_end(name)
        self.trim_frame_results()
        self.origin_row.setVisible(key=='custom')
        self.axis_origin_row.setVisible(key=='per_axis')
        self.frame_note.setToolTip('')
        self.frame_note.setText(name+'已应用；使用保存时的原点和轴方向快照。修改来源后需重新保存建系。')
        self.refresh()
        self.message('已应用坐标系 '+name+'；后续计算与转换使用此坐标系。')

    def angle(self, degrees):
        return '不可定义' if degrees is None else f'{degrees * UNITS[self.unit.currentText()]:.6g}'

    def unique_name(self, kind, text):
        if text.strip():
            if text.strip() in self.records or text.strip() in self.frames:
                raise ValueError('名称已使用，请输入另一个名称。')
            return text.strip()
        index = 1
        while f'{kind} {index}' in self.records or f'{kind} {index}' in self.frames:
            index += 1
        return f'{kind} {index}'

    def add_coordinate_point(self, name, coordinates, frame=None):
        name = self.unique_name('点', name)
        coordinates = np.asarray(coordinates, dtype=float)
        if coordinates.shape != (3,) or not np.isfinite(coordinates).all():
            raise ValueError('请输入三个有限的 XYZ 坐标。')
        point = coordinates.copy()
        source = '机器坐标系'
        if frame is not None:
            point = coordinates @ frame['basis'] + frame['origin']
            source = frame['name']
        snapshot = dict(xyz=point[None, :], frame_id='manual-machine', source_path='',
            import_info={'selection_processed': True}, filter={}, roi={}, transform_pipeline=(),
            manual_deletion={'deleted_point_indices': np.array([], dtype=int)},
            point_indices=np.array([0]), coordinate_input=dict(source='手动输入',
                frame=source, xyz_mm=coordinates.copy(),
                basis=frame['basis'].copy() if frame else np.eye(3),
                origin=frame['origin'].copy() if frame else np.zeros(3)))
        self.records[name] = dict(geometry=Feature('点', snapshot['frame_id'], point,
            preview=point[None, :]), snapshot=snapshot, fit=None, quality=None,
            scope='手动输入 · '+source+' · 直接定义，无拟合质量')
        self.refresh(select=name)
        self.message('已添加坐标点 '+name+'。')

    def open_point_dialog(self):
        dialog = QDialog(self.table)
        dialog.setWindowTitle('输入坐标点')
        form = QFormLayout(dialog)
        name = QLineEdit()
        form.addRow('特征名称', name)
        source = NoWheelComboBox()
        source.addItem('机器坐标系')
        frame = None if self.frame is None else dict(self.frame)
        if frame:
            source.addItem(frame['name']+'（当前已建坐标系）')
        form.addRow('输入坐标所属坐标系', source)
        fields = []
        for axis in 'XYZ':
            field = NoWheelDoubleSpinBox()
            field.setRange(-1e9, 1e9)
            field.setDecimals(9)
            field.setSuffix(' mm')
            fields.append(field)
            form.addRow(axis, field)
        form.addRow(label('直接定义点，不进行拟合。所填坐标会按选定坐标系保存并换算到机器坐标。'))
        error = label('')
        form.addRow(error)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        def accept():
            try:
                self.add_coordinate_point(name.text(), [f.value() for f in fields],
                                          frame if source.currentIndex() else None)
            except ValueError as exc:
                error.setText(str(exc))
                return
            dialog.accept()
        buttons.accepted.connect(accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        dialog.exec()

    def add_current(self):
        if self.kind.currentIndex() == 6:
            self.open_point_dialog()
            return
        try:
            getter = getattr(self.host, 'current_height_matrix_selection_snapshot',
                             self.host.current_xyz_selection_snapshot)
            kind = self.kind.currentText()
            snapshot = (getter(min_points=1) if kind == '点（已有坐标）' else
                        getter(min_points=2) if kind == '直线' else getter())
            default, _ = self.host.fit_input_summary()
            text = self.name.text().strip()
            if not text and default:
                text = default
                i = 1
                while text in self.records or text in self.frames:
                    i += 1
                    text = f'{default}_{i}'
            name = self.unique_name(kind, text)
        except ValueError as exc:
            self.message(str(exc))
            return
        reject = kind == '平面' and self.reject.isChecked()

        def work(progress, cancelled):
            def check():
                if cancelled.is_set():
                    raise TaskCancelled()
            check()
            progress(10, '读取当前有效点，拟合 '+name)
            xyz = snapshot['xyz']
            from uuid import uuid4
            snapshot['source_id'] = uuid4().hex
            snapshot['domain_roi'] = snapshot.get('roi',{})
            if kind in ('平面','测点集'):
                snapshot.update(quantity_kind='absolute_surface',unit='mm',
                                generation_frame='machine',direction=[0.,0.,1.])
            if 'matrix_rc' in snapshot:
                from .support_domain import calibrate
                try:
                    snapshot['domain_calibration'] = calibrate(xyz,snapshot['matrix_rc'])
                except ValueError:
                    pass  # Measurement remains usable without a model domain.
            input_count = len(xyz)
            fit = None
            notes = []
            scope = '抽样有效点' if snapshot['import_info'].get('sampled') else '当前有效点'
            geometry = None
            center_fit = None
            full_quality = None
            if kind == '平面' and not reject and replayable(snapshot):
                with tempfile.TemporaryDirectory() as folder:
                    result = run_leveling(dict(coordinate_mode='feature_plane', axis=0,
                        A=matrix_spec(snapshot, cancelled)), Path(folder), progress, cancelled)
                geometry = Feature(kind, snapshot['frame_id'], np.array(result['point']), np.array(result['normal']))
                scope = '全量原文件'
                full_quality = result
            elif kind == '点（已有坐标）':
                if len(xyz) != 1:
                    raise ValueError('点特征需要恰好一个有效点，请在主控选取一个点；多个点请分别添加。')
                geometry = Feature('点', snapshot['frame_id'], xyz[0].copy())
                scope = '主控写入单点 · 直接定义，无拟合质量'
            elif kind == '测点集':
                geometry = Feature(kind, snapshot['frame_id'], xyz.mean(axis=0))
            elif kind in ('圆', '球'):
                center_fit = fit_center(xyz, 'sphere' if kind == '球' else 'circle',
                                        check_cancel=check)
                geometry = Feature(kind, snapshot['frame_id'], center_fit['center_mm'],
                                   fit_plane(xyz).normal if kind == '圆' else None)
            else:
                if kind == '平面' and reject:
                    fit, trace = fit_plane_with_outlier_rejection(xyz, check)
                    xyz = xyz[trace['retained_positions']]
                    snapshot['fit_rejection'] = dict(method=trace['method'],
                        rejected_point_indices=snapshot['point_indices'][trace['rejected_positions']].copy())
                    snapshot['xyz'] = xyz
                    snapshot['point_indices'] = snapshot['point_indices'][trace['retained_positions']]
                    if 'matrix_rc' in snapshot:
                        snapshot['matrix_rc'] = snapshot['matrix_rc'][trace['retained_positions']]
                    if 'reader_index_labels' in snapshot:
                        snapshot['reader_index_labels'] = snapshot['reader_index_labels'][trace['retained_positions']]
                    snapshot['import_info']['selection_processed'] = True
                    if trace['note']:
                        notes.append(trace['note'])
                if kind == '平面':
                    fit = fit or fit_plane(xyz)
                    geometry = Feature(kind, snapshot['frame_id'], fit.centroid_mm, fit.normal)
                else:
                    geometry = measured(kind, {**snapshot, 'import_info': {**snapshot['import_info'], 'sampled': False}})
            check()
            if full_quality:
                quality = full_quality['quality']
            else:
                if fit:
                    notes.extend(warning for warning in fit.warnings
                                 if '不可定义' not in warning and '接近投影退化' not in warning)
                if center_fit:
                    notes.extend(center_fit['warnings'])
                if snapshot['import_info'].get('sampled'):
                    notes.append('质量统计仅覆盖写入的抽样有效点。')
                progress(90, '统计 '+name+' 的几何残差与拟合点数')
                quality = evaluate_quality(geometry, xyz, input_count, notes,
                    center_fit['radius_mm'] if center_fit else None, check)
            geometry.preview = xyz[np.linspace(0, len(xyz)-1, min(len(xyz), 2500), dtype=int)]
            from .multisurface import prepare
            surface = prepare(xyz, check) if kind in ('平面', '测点集') else None
            return dict(geometry=geometry, snapshot=snapshot, fit=fit, scope=scope, surface=surface,
                        center_fit=center_fit, full_quality=full_quality, quality=quality,
                        fitting=dict(kind=kind, reject=reject))

        def accept(record):
            self.records[name] = record
            self.name.clear()
            self.refresh(select=name)
            self.message(f"已添加 {name} · {record['scope']}。请确认各特征坐标可直接比较。")
        self.host.run_task('添加与拟合测量特征', work, accept,
                           on_error=lambda e: self.message('添加失败：'+str(e)))

    def construct_feature(self):
        try:
            kind = self.construct_kind.currentText()
            name = self.unique_name(kind, self.construct_name.text())
            names = [c.currentData() for c in self.operands[:3 if kind in ('三点平面', '三中心拟合线') else 2]]
            if None in names or len(set(names)) != len(names):
                raise ValueError('请选择不同的已有特征。')
            geometry = constructed(kind, [self.records[n]['geometry'] for n in names])
            self.records[name] = dict(geometry=geometry, snapshot=None, fit=None, scope='构造特征',
                                      operands=names)
            self.construct_name.clear()
            self.refresh(select=name)
            self.message('已构造 '+name)
        except ValueError as exc:
            self.message(str(exc))

    def sync_operands(self):
        kind = self.construct_kind.currentText()
        hints = {
            '方向角平分（和）':'两个方向先单位化后相加；和、差为两支角平分方向。仅提供方向，不作为位置基准。',
            '方向角平分（差）':'两个方向先单位化后相减；重合方向的差分支退化。仅提供方向，不作为位置基准。',
            '两面中面（和）':'按平面的单位法向和偏置构造角平分中面；非平行平面有两支，请确认所需分支。',
            '两面中面（差）':'按平面的单位法向和偏置构造另一支角平分中面；平行平面只存在一支有效中面。',
            '方向投影到平面':'第一项选有方向的特征，第二项选投影平面；法向平行于投影方向时不能定轴。',
            '三中心拟合线':'将三个特征的点/中心作为测点，以三维正交最小二乘拟合轴线。',
            '两面交线':'由两平面的法向叉积确定方向，并求真实交线位置；近似平行时无法构造。',
            '三点平面':'用三个特征的点/中心构造平面；法向符号由选择顺序确定。',
            '两点中点':'两特征的点/中心求中点，只定义位置，不提供轴方向。'}
        self.construct_hint.setText(hints.get(kind,'两点连线按第一项指向第二项；构造后可作为建系方向或原点来源。'))
        self.construct_hint.setText('请核对构造次序。'+self.construct_hint.text())
        for i, combo in enumerate(self.operands):
            previous = combo.currentData()
            combo.blockSignals(True)
            combo.clear()
            for name, record in self.records.items():
                if record.get("operation", {}).get("quantity_kind") == "scalar_delta":
                    continue
                if kind in ('两点连线', '三点平面', '两点中点', '三中心拟合线') and record['geometry'].kind.startswith('方向角平分'):
                    continue
                if (kind not in ('两面交线', '两面中面（和）', '两面中面（差）') or record['geometry'].kind in ('平面', '三点平面', '两面中面（和）', '两面中面（差）')) and (not kind.startswith('方向角平分') or record['geometry'].direction is not None):
                    combo.addItem(name, name)
            choices = [n for n in self.selected() if combo.findData(n) >= 0]
            if i < len(choices):
                combo.setCurrentIndex(combo.findData(choices[i]))
            elif combo.count():
                used = {c.currentData() for c in self.operands[:i]}
                combo.setCurrentIndex(next((j for j in range(combo.count()) if combo.itemData(j) not in used), 0))
            combo.blockSignals(False)
            visible = i < 2 or kind in ('三点平面', '三中心拟合线')
            combo.setVisible(visible)
            self.operand_titles[i].setVisible(visible)

    def confirm_delete(self):
        targets = self.selected()
        if not targets:
            return
        box = QMessageBox(self.table)
        box.setWindowTitle('删除勾选特征')
        box.setTextFormat(Qt.TextFormat.PlainText)
        box.setText(f'确认删除勾选的 {len(targets)} 个特征？\n' + '、'.join(targets[:6])
                    + ('…' if len(targets)>6 else ''))
        box.setDetailedText('\n'.join(targets))
        box.setInformativeText('相应转换结果将移除，已建立的坐标系与构造特征保留几何快照。')
        box.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(QMessageBox.StandardButton.Cancel)
        if box.exec() == QMessageBox.StandardButton.Yes and targets == self.selected():
            self.remove_features(targets)

    def remove_selected(self):
        self.remove_features(self.selected())

    def remove_features(self, names):
        if not names:
            return
        selection = [n for n in self.selected() if n not in names]
        blockers = [QSignalBlocker(self.table), QSignalBlocker(self.table.selectionModel())]
        try:
            self.table.clearSelection()
            for name in names:
                self.records.pop(name)
                self.hidden.discard(name)
                self.layers.settings.pop(name, None)
                for key in list(self.layers.configs):
                    if key[1] == name:
                        del self.layers.configs[key]
            for results in self.frame_results.values():
                for name in names: results.pop(name,None)
            self.draft_frame = None
            self.refresh(selection=selection)
        finally:
            del blockers
        self.message('已移除指定条目。其余构造特征和坐标系保留建立时的几何快照。')

    def refresh(self, select=None, *, selection=None):
        if selection is None:
            selection = self.selected()
        if select:
            selection = [select]
        self.hidden = set(self.records) - set(selection)
        if hasattr(self.table, "anchor"):
            del self.table.anchor
        table_was_blocked = self.table.blockSignals(True)
        self.table.clearSelection()
        with QSignalBlocker(self.frame_picker):
            self.frame_title.setText(f'坐标系 · 已存 {sum(not f.get("workflow_id") for f in self.frames.values())}')
            self.frame_picker.setToolTip('本机保存的坐标系快照。右键导入或删除。跨文件应用前请核对机器基准。')
            self.frame_picker.clear()
            self.frame_picker.addItem('机器坐标', None)
            for key in self.frames:
                self.frame_picker.addItem(key, key)
            if self.frame:
                self.frame_picker.setCurrentIndex(self.frame_picker.findData(self.frame['name']))
        self.table.setRowCount(len(self.records))
        ordered = sorted(self.records.items(), key=lambda pair: bool(pair[1].get('operands')))
        for row, (name, record) in enumerate(ordered):
            count = len(record['snapshot'].get('anchor_xyz',record['snapshot'].get('xyz'))) if record['snapshot'] else 0
            if record.get('full_quality'):
                count = record['full_quality']['count']
            status = '已定义' if record['geometry'].kind == '点' else ('已构造' if record['snapshot'] is None else ('已写入' if record['geometry'].kind == '测点集' else '已拟合'))
            for col, text in enumerate((name, record['geometry'].kind, f'{count:,}' if count else '—', status)):
                item = QTableWidgetItem(text)
                group = '构造特征' if record.get('operands') else '测量特征'
                item.setToolTip(name+' · '+group+' · '+record['scope'])
                if col == 0:
                    item.setCheckState(Qt.CheckState.Unchecked if name in self.hidden else Qt.CheckState.Checked)
                item.setToolTip(item.toolTip()+f" · {record['geometry'].kind} · {count:,} 点 · {status}" if count else item.toolTip()+" · "+status)
                if col==0: item.setData(Qt.ItemDataRole.UserRole,'feature')
                self.table.setItem(row, col, item)
            if name in selection:
                for col in range(4):
                    self.table.item(row, col).setSelected(True)
        self.table.fit_name()
        self.table.setVerticalHeaderLabels(['构造' if r.get('operands') else '测量' for _,r in ordered])
        self.table.blockSignals(table_was_blocked)
        for combo in (*self.sources, self.origin, *self.axis_origins):
            previous = combo.currentData()
            combo.blockSignals(True)
            combo.clear()
            if combo is self.origin:
                combo.addItem('机器原点', 'machine')
                combo.addItem('指定 XYZ', 'custom')
                combo.addItem('按 X′ / Y′ / Z′ 分别约束', 'per_axis')
            elif combo in self.axis_origins:
                combo.addItem('机器原点', 'machine')
            else:
                for i, axis in enumerate('XYZ'):
                    combo.addItem('机器 '+axis, i)
            for name, record in self.records.items():
                if record.get("operation", {}).get("quantity_kind") == "scalar_delta":
                    continue
                if (combo is self.origin or combo in self.axis_origins) and record['geometry'].kind.startswith('方向角平分'):
                    continue
                if combo is self.origin or combo in self.axis_origins or record['geometry'].direction is not None:
                    combo.addItem(name, name)
            index = combo.findData(previous)
            if index<0 and previous is not None and self.frame is not None and not isinstance(previous,int):
                combo.addItem(str(previous)+'（来源已移除）',previous)
                index=combo.count()-1
            combo.setCurrentIndex(index if index >= 0 else (2 if combo is self.sources[0] else 0))
            combo.blockSignals(False)
        self.origin_row.setVisible(self.origin.currentData() == 'custom')
        self.axis_origin_row.setVisible(self.origin.currentData() == 'per_axis')
        self.sync_operands()
        self.fit_step_height()
        self.render()
        self.host.refresh_module_chrome()

    def invalidate_frame(self, *_signal_arguments, render_view=True):
        self.draft_frame = None
        self.origin_row.setVisible(self.origin.currentData() == 'custom')
        self.axis_origin_row.setVisible(self.origin.currentData() == 'per_axis')
        try:
            vectors = [np.eye(3)[c.currentData()] if isinstance(c.currentData(), int) else self.records[c.currentData()]['geometry'].direction for c in self.sources]
            basis = alignment(*vectors, *(c.currentText() for c in self.axes))
            key = self.origin.currentData()
            origin = np.zeros(3)
            if key == 'custom':
                origin = np.array([c.value() for c in self.origin_inputs])
            elif key == 'per_axis':
                origin = resolve_origin(basis, [c.currentData() for c in self.axis_origins], {n:r['geometry'] for n,r in self.records.items()})
            elif key != 'machine':
                origin = self.records[key]['geometry'].point.copy()
            self.draft_frame = dict(name='虚线草稿（尚未应用）', basis=basis, origin=origin)
            self.frame_note.setText('虚线为草稿，保存后生效。当前坐标系和结果保持不变。')
            self.frame_note.setToolTip('草稿尚未应用（机器坐标）：'+ '；'.join(a+'′ '+np.array2string(v, precision=4) for a,v in zip('XYZ',basis))+'。保存后生效。')
        except (KeyError, ValueError, TypeError) as exc:
            self.frame_note.setToolTip('')
            self.frame_note.setText('方向未确定：'+str(exc))
        self.fit_step_height()
        if render_view:
            self.render()

    def build_frame(self):
        try:
            if any(not isinstance(c.currentData(),int) and c.currentData() not in self.records for c in self.sources):
                raise ValueError('建系来源已移除，请重新选择特征；已保存的坐标系仍可直接应用。')
            if self.origin.currentData() not in ('machine','custom','per_axis') and self.origin.currentData() not in self.records:
                raise ValueError('原点来源已移除，请重新选择；已保存的坐标系仍可直接应用。')
            name=self.frame_name.text().strip() or '工件坐标系'
            if name in self.records:
                raise ValueError('坐标系名称与已有特征重复，请使用另一个名称。')
            vectors = [np.eye(3)[c.currentData()] if isinstance(c.currentData(), int)
                       else self.records[c.currentData()]['geometry'].direction for c in self.sources]
            basis = alignment(*vectors, *(c.currentText() for c in self.axes))
            key = self.origin.currentData()
            origin = np.zeros(3)
            if key == 'custom':
                origin = np.array([c.value() for c in self.origin_inputs])
            elif key == 'per_axis':
                origin = resolve_origin(basis, [c.currentData() for c in self.axis_origins], {n:r['geometry'] for n,r in self.records.items()})
            elif key != 'machine':
                origin = self.records[key]['geometry'].point.copy()
            if name in self.frames:
                box = QMessageBox(self.table)
                box.setWindowTitle('坐标系重名')
                box.setText('另存为新坐标系？覆盖将清空该系已有转换结果。')
                save = box.addButton('另存', QMessageBox.ButtonRole.AcceptRole)
                overwrite = box.addButton('确认覆盖', QMessageBox.ButtonRole.DestructiveRole)
                box.addButton(QMessageBox.StandardButton.Cancel)
                box.setDefaultButton(save)
                box.exec()
                if box.clickedButton() is save:
                    name = self.unique_name(re.sub(r' +[0-9]+$', '', name), '')
                    self.frame_name.setText(name)
                elif box.clickedButton() is not overwrite:
                    return
            self.draft_frame = None
            self.frame = dict(name=name,
                              basis=basis, origin=origin, sources=[c.currentText() for c in self.sources],
                              axes=[c.currentText() for c in self.axes], origin_source=(self.origin.currentText() + ('：'+ '，'.join(a+'′='+c.currentText() for a,c in zip('XYZ',self.axis_origins)) if key=='per_axis' else '')),
                              definition=dict(source_keys=[c.currentData() for c in self.sources],
                                  origin_key=key, axis_origins=[c.currentData() for c in self.axis_origins], custom_origin=[c.value() for c in self.origin_inputs]))
            self.frames[name]=deepcopy(self.frame)
            self.save_frames()
            self.converted={}
            self.frame_results[name]=self.converted
            self.frame_results.move_to_end(name)
            self.trim_frame_results()
            self.frame_note.setToolTip('')
            self.frame_note.setText(self.frame['name']+'已建立。'+
                '，'.join(a+' ← '+s for a, s in zip(self.frame['axes'], self.frame['sources']))+
                '；原点取'+self.frame['origin_source']+'。请确认输入坐标可直接比较。')
            self.message('已保存到本机。可在左侧坐标系下拉框切换，右键导入或删除。')
            self.refresh()
        except ValueError as exc:
            self.message(str(exc))

    def fit_step_height(self):
        index = self.pages.currentIndex()
        self.pages.currentWidget().layout().invalidate()
        base_heights = (100, 110, 168)
        hint = self.pages.currentWidget().sizeHint().height() + 8
        height = max(base_heights[index], hint)
        self.set_step_height(min(height + 4, 230 if index == 1 else 215))

    def set_step_height(self, height):
        self.pages.setFixedHeight(height)
        self.step_area.setFixedHeight(height)

    def change_step(self, index):
        self.pages.setCurrentIndex(index)
        self.pages.updateGeometry()
        if self.view.currentIndex() == 5:
            self.view.setCurrentIndex(0)
        self.fit_step_height()
        self.render()

    def convert_selected(self):
        if any(self.records[n].get('operation',{}).get('quantity_kind')=='scalar_delta' for n in self.selected()):
            return self.message('请取消勾选标量差值后再转换绝对测点。')
        names = [n for n in self.selected() if self.records[n]['snapshot'] is not None]
        if not self.frame or not names:
            self.message('请先建立坐标系，再从左侧选择带测点的特征。')
            return
        frame = dict(self.frame)
        records = {n: self.records[n] for n in names}

        def work(progress, cancelled):
            results = {}
            for i, (name, record) in enumerate(records.items()):
                if cancelled.is_set():
                    raise TaskCancelled()
                progress(int(i*100/len(names)), '转换 '+name)
                snapshot = record['snapshot']
                if replayable(snapshot):
                    files = tempfile.TemporaryDirectory(prefix='feature-convert-')
                    result = run_leveling(dict(axis=0, coordinate_mode='alignment', basis=frame['basis'].tolist(),
                        origin_point=frame['origin'].tolist(), B=matrix_spec(snapshot, cancelled)),
                        Path(files.name), progress, cancelled)
                    points = np.load(Path(files.name)/'preview.npy')
                    low, high = (np.array(result[k]['xyz_mm']) for k in ('minimum', 'maximum'))
                    angles = (result['rx_deg'], result['ry_deg'])
                    scope = '全量原文件'
                    provenance = result
                else:
                    files = None
                    provenance = dict(source=snapshot['source_path'], import_info=snapshot['import_info'],
                        filter=snapshot['filter'], roi=snapshot['roi'], transform_pipeline=snapshot['transform_pipeline'],
                        deleted_point_indices=snapshot['manual_deletion']['deleted_point_indices'],
                        fit_rejection=snapshot.get('fit_rejection'), coordinate_input=snapshot.get('coordinate_input'),
                        included_points=len(snapshot['xyz']))
                    points = (snapshot['xyz']-frame['origin']) @ frame['basis'].T
                    low, high = points[points[:, 2].argmin()], points[points[:, 2].argmax()]
                    angles = self.record_angles(record, frame)
                    scope = record['scope']
                results[name] = dict(points=points, minimum=low, maximum=high, angles=angles,
                                     scope=scope, files=files, frame=frame, provenance=provenance,
                                     quality=record.get('quality'))
            return results

        def accept(results):
            self.converted.update(results)
            self.trim_frame_results()
            self.message('已转换 '+ '、'.join(results))
            self.render()
            self.host.refresh_module_chrome()
        self.host.run_task('转换测量特征坐标系', work, accept,
                           on_error=lambda e: self.message('转换失败：'+str(e)))

    @staticmethod
    def record_angles(record, frame, mode=ANGLE_MODES[0]):
        feature = record['geometry']
        if feature.kind not in ('平面', '圆', '三点平面', '两面中面（和）', '两面中面（差）'):
            return (None, None)
        if mode != ANGLE_MODES[0]:
            return ordered_angles(frame['basis'] @ feature.direction if frame else feature.direction, mode)
        return normal_angles_in_frame(feature.direction, frame['basis'] if frame else np.eye(3))['measure_rx_ry_deg']

    @staticmethod
    def rotation_warning(angles, mode):
        if mode == ANGLE_MODES[0]:
            return ''
        if None in angles:
            return '竖直面或接近旋转奇异位置，旋转角不可定义'
        # For either order the unit normal has nz = cos(rx) * cos(ry).
        # This also bounds the first-axis cosine (singularity denominator).
        nz = abs(np.prod(np.cos(np.radians(angles))))
        if nz <= np.sin(np.radians(1.0)):
            return '接近竖直边界，旋转角对噪声敏感'
        return ''

    def displayed_angles(self, name, result):
        mode = self.angle_mode.currentText()
        if result and mode == ANGLE_MODES[0]:
            return result['angles']
        if result:
            normal = result['provenance'].get('frame', {}).get('B_normal_in_frame')
            if normal is not None:
                return ordered_angles(normal, mode)
        return self.record_angles(self.records[name], result['frame'] if result else self.frame, mode)

    def display_payload(self, name, converted_view):
        record = self.records[name]
        feature = record['geometry']
        result = self.converted.get(name) if converted_view else None
        points = result['points'] if result else feature.preview
        has_cloud = points is not None and record['snapshot'] is not None
        if points is None:
            points = feature.point[None, :]
        points = points[::max(1, (len(points)+2499)//2500)]
        center, direction = feature.point, feature.direction
        frame = result['frame'] if result else (self.frame if converted_view else None)
        if record.get('operation',{}).get('quantity_kind')=='scalar_delta':
            basis = frame['basis'] if frame else np.eye(3)
            if not np.allclose(basis[2], record['operation']['frame']['basis'][2], rtol=0, atol=1e-12):
                return None
            snap = record['snapshot']
            step = max(1,(len(snap['anchor_xyz'])+2499)//2500)
            points = (snap['anchor_xyz'][::step] - (frame['origin'] if frame else 0)) @ basis.T
            points[:,2] = snap['scalar_mm'][::step]
            center = points.mean(axis=0)
            frame = None
        if frame:
            if result is None:
                points = (points-frame['origin']) @ frame['basis'].T
            center = frame['basis'] @ (center-frame['origin'])
            if direction is not None:
                direction = frame['basis'] @ direction
        radius = record['center_fit']['radius_mm'] if record.get('center_fit') else None
        values = geometric_residuals(feature.kind, points, center, direction, radius) if has_cloud else None
        return dict(name=name, record=record, result=result, points=points, center=center,
                    direction=direction, residuals=values, has_cloud=has_cloud,
                    frame=frame, color=COLORS[list(self.records).index(name)%len(COLORS)])

    def _on_color_mode_changed(self, index=0):
        if hasattr(self, 'color_scale'):
            self.color_scale.setVisible(int(index) in (1, 2))
            default_cmap = 'bwr' if int(index) == 2 else 'turbo'
            self.color_scale._default_cmap = default_cmap
            if self.color_scale.currentData() == 'auto':
                cfg = self.color_scale.config()
                cfg['cmap'] = default_cmap
                self.color_scale.set_config(cfg, emit=False)
        self.render()

    def prepare_colors(self, payloads):
        mode = self.color_mode.currentIndex()
        if hasattr(self, 'color_scale'):
            self.color_scale.setVisible(mode in (1, 2))
        lower, upper = [], []
        all_values = []
        for payload in payloads:
            values = None
            if mode == 1 and payload['has_cloud']:
                values = payload['points'][:, 2]
                full = payload['record'].get('full_quality')
                if payload['result']:
                    lower.append(float(payload['result']['minimum'][2]))
                    upper.append(float(payload['result']['maximum'][2]))
                elif full and payload['frame'] is None:
                    lower.append(full['z_min_mm'])
                    upper.append(full['z_max_mm'])
            elif mode == 2 and payload['residuals'] is not None:
                values = payload['residuals']*1000
                quality = payload['record'].get('quality')
                if quality:
                    lower.append(quality['minimum_mm']*1000)
                    upper.append(quality['maximum_mm']*1000)
            payload['values'] = values
            if values is not None:
                all_values.append(np.asarray(values, dtype=float).ravel())
                lower.append(float(values.min()))
                upper.append(float(values.max()))
        self.color_norm = None
        if lower:
            low, high = min(lower), max(upper)
            if hasattr(self, 'color_scale'):
                self.color_scale.set_data_context((low, high), 'µm' if mode == 2 else 'mm')
                cfg = self.color_scale.config()
            else:
                cfg = {'mode': 'auto', 'min': None, 'max': None, 'half_span': None,
                       'cmap': 'bwr' if mode == 2 else 'turbo'}
            scale_mode = cfg['mode']
            if scale_mode == 'auto':
                if mode == 2:
                    limit = max(abs(low), abs(high), 1e-9)
                    low, high = -limit, limit
                elif low == high:
                    padding = max(abs(low)*1e-9, 1e-9)
                    low, high = low-padding, high+padding
            else:
                from surface_analyzer.plotting import resolve_color_limits
                sample_vals = np.concatenate(all_values) if all_values else np.array([low, high])
                resolved = resolve_color_limits(
                    sample_vals, mode=scale_mode,
                    vmin=cfg.get('min'), vmax=cfg.get('max'), half_span=cfg.get('half_span'))
                if resolved is not None:
                    low, high = resolved
            self.color_norm = Normalize(low, high)
            self.color_cmap = str(cfg.get('cmap') or ('bwr' if mode == 2 else 'turbo'))
        if self.color_norm is None:
            if self.colorbar is not None:
                self.colorbar.remove()
                self.colorbar_ax = self.figure.add_axes([.90, .18, .018, .62])
                self.colorbar = None
            self.colorbar_ax.set_visible(False)
            return
        if self.colorbar is None:
            scalar = ScalarMappable(norm=self.color_norm, cmap=self.color_cmap)
            self.colorbar = self.figure.colorbar(scalar, cax=self.colorbar_ax)
        else:
            self.colorbar.mappable.set_norm(self.color_norm)
            self.colorbar.mappable.set_cmap(self.color_cmap)
        self.colorbar_ax.set_visible(True)
        colored = [p for p in payloads if p['values'] is not None]
        kinds = {p['record']['geometry'].kind for p in colored}
        title = ('坐标高度 Z′ (mm)' if any(p['frame'] for p in colored) else '坐标高度 Z (mm)')
        if mode == 2:
            title = ('法向残差 (µm)' if kinds == {'平面'} else
                     '正交距离 (µm)' if kinds == {'直线'} else
                     '径向残差 (µm)' if kinds <= {'圆', '球'} else '拟合残差 (µm)')
        self.colorbar.set_label(title)
        self.colorbar.ax.tick_params(labelsize=9)
        self.figure.subplots_adjust(right=.84)

    def scatter_colors(self, payload):
        if payload['values'] is not None and self.color_norm is not None:
            return dict(c=payload['values'], cmap=self.color_cmap, norm=self.color_norm)
        return dict(color=payload['color'])

    def _check_compact(self):
        narrow = self.step_area.width() < 490
        self.more_math.setVisible(narrow)
        self.math_button.setVisible(not narrow)
        self.rigid_button.setVisible(not narrow)
        if self.canvas.isVisible() and (self.view.window().height()<750) != getattr(self,'_compact',None):
            self.render()

    def _selection_actions(self, selected):
        self.convert.setEnabled(bool(self.frame and any(self.records[n]['snapshot'] is not None for n in selected)))
        single = self.records[selected[0]] if len(selected)==1 else {}
        from .surface_math import eligible
        valid = all(eligible(self.records[n]) for n in selected)
        self.rigid_button.setEnabled(valid and len(selected)==2)
        from .measured_models import operand,scalar
        data = [self.records[n] for n in selected]
        count = sum(map(scalar,data))
        self.math_button.setEnabled(len(data) in (2,3) and all(map(operand,data))
                                    and (not count or (count==1 and len(data)==2)))
        self.math_action.setEnabled(self.math_button.isEnabled())
        self.rigid_action.setEnabled(self.rigid_button.isEnabled())
        kind = single.get('operation',single.get('rigid_alignment',{})).get('quantity_kind')
        self.preview.setEnabled(len(selected)==1 and kind!='scalar_delta' and
                                (selected[0] in self.converted or kind=='absolute_surface'))
        self.conversion_note.setText(f'已选 {len(selected)} 项 · 已转换 {sum(n in self.converted for n in selected)} 项')

    def render(self):
        if not hasattr(self, 'ax'):
            return
        selected = self.selected()
        visible = [n for n in self.records if n not in self.hidden]
        shown = selected
        _, summary = self.host.fit_input_summary()
        self.summary.setText(summary)
        self.summary.setToolTip(summary)
        self.quick_quality.setText('勾选特征参与运算，Shift 点击可批量勾选。')
        self._selection_actions(selected)
        unit = self.unit.currentText()
        self.results.setHorizontalHeaderLabels(('特征', 'Rx '+self.angle_mode.currentText()+' ('+unit+')', 'Ry '+self.angle_mode.currentText()+' ('+unit+')',
            'RMS (µm)', '残差 PV (µm)', '拟合前点数', '拟合后点数', '质量警告', '统计范围','状态','最高 Z′ (mm)','最低 Z′ (mm)'))
        if self.workflow.currentIndex() == 2:
            self.set_step_height(149 + (26 if len(shown) > 1 else 0))
        directions = [self.records[n]['geometry'].direction for n in selected]
        if len(directions) == 2 and all(v is not None for v in directions):
            self.comparison.setText('无向夹角 '+
                                    self.angle(plane_angle_deg(*directions))+' '+unit+' · 相对双轴角需先确定基准与面内方向。')
        else:
            self.comparison.setText('选中两个有方向的特征可查看无向夹角。')
        camera = (self.ax.elev, self.ax.azim)
        self.ax.clear()
        converted_view = self.frame is not None
        payloads = [self.display_payload(name, converted_view) for name in visible]
        payloads = [p for p in payloads if p is not None]
        if len(payloads) != len(visible):
            self.comparison.setText('差值方向不同，已隐藏。请切回生成系或按新方向重算。')
            self.quick_quality.setText(self.comparison.text())
        shown = [p['name'] for p in payloads if p['name'] in selected]
        rows = {name: i for i,name in enumerate(shown)}
        self.results.setRowCount(len(shown))
        self._display_payloads = payloads
        compact = self.view.window().height() < 750
        if compact != getattr(self, '_compact', None):
            self._3d_zoom = .82 if compact else 1.
        self._compact = compact
        self.figure.subplots_adjust(left=.08, right=.97, bottom=.44 if compact else .12, top=.97)
        multi = self.view.currentIndex() == 5
        for widget in (self.canvas, self.detail, self.color_title, self.color_mode):
            widget.setVisible(not multi)
        self.detail.setVisible(not multi and not (compact and self.pages.currentIndex() == 1))
        if multi and not self._multi:
            self.layers.reset_measurement(False)
        self._multi = multi
        self.step_area.setVisible(not multi)
        self.layers.setVisible(multi)
        self.layers.scale.setVisible(multi and self.layers.color.currentIndex() != 1)
        if multi:
            self.color_scale.hide()
        else:
            self.prepare_colors(payloads)
        details = []
        extents = []
        marker_fg = '#f8fafc' if _is_dark_theme() else '#111827'
        origin_bg = '#1f2937' if _is_dark_theme() else 'white'
        for row, payload in enumerate(payloads):
            name, record, result = payload['name'], payload['record'], payload['result']
            feature = record['geometry']
            angles = self.displayed_angles(name, result)
            quality = record.get('quality')
            has_angles = feature.kind in ('平面', '圆', '三点平面', '两面中面（和）', '两面中面（差）')
            angle_texts = tuple(self.angle(a) if has_angles else '—' for a in angles)
            warnings = list(quality['warnings']) if quality else []
            warning = self.rotation_warning(angles, self.angle_mode.currentText()) if has_angles else ''
            if warning:
                warnings.append(warning)
            if has_angles and direction_tilt(payload['direction']) > 5 and self.angle_mode.currentIndex()==0:
                warnings.append('倾角 >5°，双轴调平请核对固定轴顺序')
                if selected == [name]:
                    self.comparison.setText('倾角 >5° · 当前为投影角，双轴调平请切换固定轴并核对顺序。')
            if len(selected)==1 and name in selected:
                if quality:
                    self.quick_quality.setText(f"{name} · RMS {quality['rms_mm']*1000:.6g} µm · PV {quality['pv_mm']*1000:.6g} µm · 保留 {quality['retained_count']}/{quality['input_count']}")
                if feature.kind in ('平面','三点平面') and self.angle_mode.currentIndex() and not warning:
                    axes = ('X′','Y′') if self.frame else ('X','Y')
                    order = (1,0) if self.angle_mode.currentIndex()==1 else (0,1)
                    turns = ' → '.join(axes[i]+' '+self.angle(-angles[i])+unit for i in order)
                    self.comparison.setText('固定轴数学逆转：'+turns+'，串联台勿直接套用。')
            values = (name, *angle_texts,
                      f"{quality['rms_mm']*1000:.6g}" if quality else '—',
                      f"{quality['pv_mm']*1000:.6g}" if quality else '—',
                      f"{quality['input_count']:,}" if quality else '—',
                      f"{quality['retained_count']:,}" if quality else '—',
                      ' · '.join(warnings) or ('无' if quality else '—'),
                      result['scope'] if result else record['scope'],
                      '已转换' if result else ('已拟合' if quality else '已定义'),
                      *(f"{result[key][2]:.10g}" if result else '' for key in ('maximum','minimum')))
            for column, text in enumerate(values if name in selected else ()):
                item = QTableWidgetItem(text)
                item.setToolTip(text if column == 7 else (quality['definition'] if quality else text))
                self.results.setItem(rows[name], column, item)
            if multi:
                continue
            points, color = payload['points'], payload['color']
            extents.extend((points.min(axis=0), points.max(axis=0), payload['center']))
            if payload['has_cloud']:
                self.ax.scatter(*points.T, s=7 if name in selected else 3, depthshade=False, label=name, **self.scatter_colors(payload))
                if feature.kind == '平面' and len(points) >= 3:
                    normal = payload['direction']
                    tangent = np.eye(3)[np.argmin(abs(normal))]
                    tangent -= (tangent @ normal)*normal
                    tangent /= np.linalg.norm(tangent)
                    axes = np.stack((tangent, np.cross(normal, tangent)))
                    projected = (points-payload['center'])@axes.T
                    low, high = projected.min(axis=0), projected.max(axis=0)
                    uv = np.array([[low[0],low[1]],[low[0],high[1]],[high[0],low[1]],[high[0],high[1]]])
                    patch = payload['center']+uv@axes
                    self.ax.plot_surface(*patch.T.reshape(3,2,2),
                        color='#9ca3af' if self.color_mode.currentIndex() else color, alpha=.12)
            self.ax.scatter(*payload['center'], color=color, s=25)
            if len(payloads) == 1 and not self.frame:
                self.ax.text(*payload['center'], name)
            if payload['direction'] is not None:
                span = max(np.ptp(points,axis=0).max()*.25, .1)
                self.ax.quiver(*payload['center'], *(payload['direction']*span), color=color)
                extents.append(payload['center']+payload['direction']*span)
            if result and name in selected:
                for key, marker in (('maximum','^'),('minimum','v')):
                    self.ax.scatter(*result[key], marker=marker, color=marker_fg, s=50)
                details.append(name+' · '+result['scope']+'\n最高 XYZ′ '+str(result['maximum'])+
                               ' mm，最低 XYZ′ '+str(result['minimum'])+
                               f" mm，Rx {self.angle(angles[0])} {unit}，Ry {self.angle(angles[1])} {unit}")
            elif name in selected:
                details.append(name+' · '+record['scope']+
                    (' · 坐标预览 XYZ′ ' if payload['frame'] else ' · 代表点 XYZ ')+
                    np.array2string(payload['center'],precision=6)+' mm'+
                    (f" · 半径 {record['center_fit']['radius_mm']:.6g} mm" if record.get('center_fit') else ''))
            if payload['has_cloud'] and name in selected:
                total = quality['retained_count'] if quality else len(record['snapshot'].get('anchor_xyz',record['snapshot'].get('xyz')))
                details.append(name+f" · 有效点 {total:,} · "+
                    ('显示抽样 ' if len(points) < total else '显示 ')+f"{len(points):,} 点")
            if quality and name in selected:
                details.append(name+' · '+quality['definition']+' · 剔除 '+
                    f"{quality['rejected_count']:,} 点"+
                    (' · '+' · '.join(quality['warnings']) if quality['warnings'] else ''))
        self._frame_display = None
        draft = self.draft_frame if self.workflow.currentIndex()==1 else None
        drawing_frame = draft or self.frame
        if multi:
            self.layers.bind(self.records, visible, self.frame)
            return
        if drawing_frame:
            basis, origin = drawing_frame['basis'], drawing_frame['origin']
            if self.frame:
                basis = basis @ self.frame['basis'].T
                origin = self.frame['basis'] @ (origin-self.frame['origin'])
            bounds = np.vstack([*extents, origin])
            span = float(np.ptp(bounds, axis=0).max())
            length = span*.18 if span > 1e-8 else 1.
            ends = origin + basis*length
            label_ends = origin + basis*length*1.15
            self._frame_display = dict(origin=origin.copy(), basis=basis.copy(),
                                       length=length, ends=ends, label_ends=label_ends)
            self.ax.scatter(*origin, marker='D', color=marker_fg, s=42, depthshade=False)
            self.ax.text(*(origin-length*.28), 'O′', color=marker_fg, fontweight='bold',
                         fontsize=11, bbox=dict(facecolor=origin_bg, edgecolor='none', alpha=.8, pad=1))
            for axis, color, vector, end in zip('XYZ',('#dc2626','#16803c','#2563eb'),basis,label_ends):
                self.ax.quiver(*origin,*(vector*length),color=color,linewidth=2.2,
                               arrow_length_ratio=.18, linestyle="--" if draft else "-")
                self.ax.text(*end,axis+'′',color=color,fontweight='bold')
            extents.extend([origin-length*.35, *label_ends])
            self.ax.text2D(.02,.97,drawing_frame['name']+' · O′ / X′ Y′ Z′',
                           transform=self.figure.transFigure,fontsize=9,va='top')
        if extents:
            low, high = np.min(extents, axis=0), np.max(extents, axis=0)
            center = (low+high)/2
            radius = float(np.max(high-low))*.58
            radius = radius if radius > 1e-8 else 1.
            self.ax.set(xlim=(center[0]-radius, center[0]+radius),
                        ylim=(center[1]-radius, center[1]+radius),
                        zlim=(center[2]-radius, center[2]+radius))
        self.ax.set_box_aspect((1, 1, 1), zoom=self._3d_zoom)
        suffix = '′' if converted_view and self.frame else ''
        self.ax.set(xlabel='X'+suffix+' (mm)',ylabel='Y'+suffix+' (mm)',zlabel='Z'+suffix+' (mm)')
        # Keep labels legible even when the coordinate form leaves a short canvas.
        self.ax.tick_params(labelsize=7 if compact else 9, pad=0 if compact else 3)
        for axis in (self.ax.xaxis, self.ax.yaxis, self.ax.zaxis):
            axis.labelpad = 0 if compact else 4
            if compact:
                axis.set_ticks([])
            axis.label.set_fontsize(8 if compact else 10)
        self.ax.view_init(elev=camera[0],azim=camera[1])
        self.ax.set_visible(self.view.currentIndex() == 0)
        self.projection.set_visible(self.view.currentIndex() != 0)
        if self.view.currentIndex():
            self.draw_projection(payloads, suffix=suffix, marker_fg=marker_fg)
        self.canvas.draw_idle()
        colored_residuals = [p for p in payloads if p.get('values') is not None]
        if self.color_mode.currentIndex() == 2 and len(colored_residuals) > 1:
            details.append('多选共用统一色标，每个特征按自己的拟合几何计算残差。直线为非负正交距离。')
        self.comparison.setToolTip(self.comparison.text())
        self.detail.setMaximumHeight(42 if compact else 68)
        self.detail.setPlainText('\n'.join(details) or
            ('已选 '+ '、'.join(shown)+'，测点与拟合方向见三维视图。' if shown else '尚无特征。请从主控添加当前点集。'))

    def draw_projection(self, payloads, *, suffix='', marker_fg='#111827'):
        ax = self.projection
        ax.clear()
        mode = self.view.currentIndex()
        plotted_residuals = 0
        for payload in payloads:
            points = payload['points']
            if mode == 4:
                if payload['residuals'] is None:
                    continue
                ax.scatter(np.arange(len(points)), payload['residuals']*1000,
                           s=7, label=payload['name'], **self.scatter_colors(payload))
                plotted_residuals += 1
            else:
                i, j = ((0,1),(0,2),(1,2))[mode-1]
                ax.scatter(points[:,i], points[:,j], s=7, label=payload['name'], **self.scatter_colors(payload))
        if mode == 4:
            ax.set(xlabel='显示测点序号', ylabel='拟合残差 (µm)')
            ax.axhline(0, color='#64748b', linewidth=.8)
            if plotted_residuals == 0:
                ax.text(.5, .5, '当前选中特征无拟合残差（仅平面、直线、圆、球具有残差）',
                        transform=ax.transAxes, ha='center', va='center')
        else:
            i, j = ((0,1),(0,2),(1,2))[mode-1]
            ax.set(xlabel='XYZ'[i]+suffix+' (mm)', ylabel='XYZ'[j]+suffix+' (mm)', aspect='equal')
        frame = self._frame_display
        if mode != 4 and frame is not None:
            i,j = ((0,1),(0,2),(1,2))[mode-1]
            origin = frame['origin'][[i,j]]
            ax.scatter(*origin, marker='D', color=marker_fg, s=35, zorder=6)
            ax.annotate('O′', origin, xytext=(-12,-12), textcoords='offset points',
                        color=marker_fg, fontweight='bold')
            for axis,color,end in zip('XYZ',('#dc2626','#16803c','#2563eb'),frame['ends']):
                target=end[[i,j]]
                if np.linalg.norm(target-origin) <= frame['length']*1e-8:
                    ax.annotate(axis+'′ ⊙',origin,xytext=(8,10),textcoords='offset points',color=color)
                    continue
                ax.annotate('',target,xytext=origin,arrowprops=dict(arrowstyle='->',color=color,lw=2, linestyle="--" if self.draft_frame and self.pages.currentIndex()==1 else "-"))
                ax.annotate(axis+'′',target,xytext=(4,4),textcoords='offset points',color=color,fontweight='bold')
            ax.set_xlim(getattr(self.ax,'get_'+'XYZ'[i].lower()+'lim')())
            ax.set_ylim(getattr(self.ax,'get_'+'XYZ'[j].lower()+'lim')())
        ax.grid(alpha=.2)
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend()

    def reset_view(self):
        if self.view.currentIndex() == 5:
            self.layers.ax = None
            self.layers.draw()
            return
        self.ax.view_init(elev=DEFAULT_3D_ELEVATION, azim=DEFAULT_3D_AZIMUTH)
        self._3d_zoom = .82 if self.view.window().height() < 750 else 1.
        self.render()

    def scroll_plot(self, event):
        ax = self.ax if self.view.currentIndex() == 0 else self.projection
        factor = .85 if event.button == 'up' else 1/.85
        if ax is self.ax:
            self._3d_zoom = float(np.clip(self._3d_zoom / factor, .15, 8.))
            ax.set_box_aspect(ax.get_box_aspect(), zoom=self._3d_zoom)
            self.canvas.draw_idle()
            return
        for dimension in ('x','y'):
            limits = getattr(ax,'get_'+dimension+'lim')()
            center, radius = sum(limits)/2, (limits[1]-limits[0])*factor/2
            getattr(ax,'set_'+dimension+'lim')(center-radius,center+radius)
        self.canvas.draw_idle()

    def preview_current(self):
        selected = self.selected()
        if len(selected)==1 and {'operation','rigid_alignment'}.intersection(self.records[selected[0]]):
            record = self.records[selected[0]]
            key = 'operation' if 'operation' in record else 'rigid_alignment'
            if record[key].get('quantity_kind')!='absolute_surface':
                return self.message('标量差值仅在生成系查看，不能作为绝对高度送回主控。')
            xyz = record['snapshot']['xyz']
            if self.frame:
                xyz = (xyz-self.frame['origin']) @ self.frame['basis'].T
            self.host.load_result_copy(*xyz.T, name=selected[0],
                quality=dict(estimated=True, sampled=bool(record['snapshot']['import_info'].get('sampled')
                             or any(record[key].get('sampled',[]))),
                             label='刚体对齐' if key=='rigid_alignment' else '多面计算估算'),
                metadata=dict(result_type=record['scope'], **{key:record[key]},
                              current_frame=self.frame['name'] if self.frame else '机器坐标系'))
            return
        names = [n for n in self.selected() if n in self.converted]
        if len(names) != 1:
            self.message('请选择一个转换结果送回主控查看。')
            return
        name = names[0]
        if name:
            result = self.converted[name]
            points = result['points']
            if len(points) >= 3:
                points = np.vstack((points[::max(1,(len(points)+4091)//4092)],result['minimum'],result['maximum']))
            self.host.load_result_copy(*points.T, name=name+' · '+result['frame']['name'],
                quality={'estimated':True,'sampled':True},
                metadata={'result_type':'特征坐标转换预览','statistics_scope':result['scope']})

    def export_csv(self):
        results = {n:self.converted[n] for n in self.selected() if n in self.converted}
        path = self.host.save_path('导出转换测点', '转换测点.csv', 'CSV (*.csv)')
        if not results or not path:
            return
        def work(progress,cancelled):
            with tempfile.TemporaryDirectory(dir=Path(path).parent) as folder:
                target=Path(folder)/'points.csv'
                with open(target,'w',encoding='utf-8-sig',newline='') as stream:
                    writer = csv.writer(stream)
                    writer.writerow(('feature','X_prime_mm','Y_prime_mm','Z_prime_mm'))
                    for i,(name,result) in enumerate(results.items()):
                        if cancelled.is_set():
                            raise TaskCancelled()
                        progress(int(100*i/len(results)), '导出 '+name)
                        if result['files']:
                            with open(Path(result['files'].name)/'转换测点.csv',encoding='utf-8-sig') as source:
                                reader=csv.reader(source)
                                next(reader)
                                for j,row in enumerate(reader):
                                    if j%32768==0 and cancelled.is_set():
                                        raise TaskCancelled()
                                    writer.writerow((name,*row[:3]))
                        else:
                            for start in range(0,len(result['points']),32768):
                                if cancelled.is_set():
                                    raise TaskCancelled()
                                writer.writerows((name,*point) for point in result['points'][start:start+32768])
                if cancelled.is_set():
                    raise TaskCancelled()
                target.replace(path)
        self.host.run_task('导出转换测点', work, lambda _: self.message('测点已导出。'),
                           on_error=lambda e: self.message('导出测点失败：' + str(e)))

    def export_report(self):
        results = {n:self.converted[n] for n in self.selected() if n in self.converted}
        path = self.host.save_path('导出坐标转换报告','坐标转换报告.html','HTML (*.html)')
        if not results or not path:
            return
        unit = self.unit.currentText()
        mode = self.angle_mode.currentText()
        results = {n:dict(r, angles=self.displayed_angles(n, r)) for n,r in results.items()}
        angular_names = {n for n in results if self.records[n]['geometry'].kind in
                         ('平面', '圆', '三点平面', '两面中面（和）', '两面中面（差）')}
        def work(progress,cancelled):
            sections=[]
            for name,result in results.items():
                if cancelled.is_set():
                    raise TaskCancelled()
                frame=result['frame']
                text=(f"{name}\n角度定义：{mode}（相对所列坐标系）\n统计范围：{result['scope']}\n坐标系：{frame['name']}\n"+
                    f"主轴与定向：{dict(zip(frame['axes'],frame['sources']))}\n原点：{frame['origin_source']} {frame['origin']} mm\n"+
                    f"坐标轴（原坐标中）：{frame['basis']}\n"+
                    f"最高 XYZ′：{result['maximum']} mm\n最低 XYZ′：{result['minimum']} mm\n"+
                    f"峰谷差：{(result['maximum'][2]-result['minimum'][2])*1000:.9g} µm\n"+
                    'Rx：'+('不可定义' if result['angles'][0] is None else f"{result['angles'][0]*UNITS[unit]:.9g} {unit}")+'\n'+
                    'Ry：'+('不可定义' if result['angles'][1] is None else f"{result['angles'][1]*UNITS[unit]:.9g} {unit}"))
                if result['scope']=='抽样有效点':
                    text+='\n极值仅覆盖已写入测点，未导入点可能包含更高或更低点。'
                quality = result.get('quality')
                if not quality:
                    text += '\n拟合质量：不适用（直接定义或未拟合特征）'
                if quality:
                    text += (f"\n残差定义：{quality['definition']}\n"
                             f"拟合 RMS：{quality['rms_mm']*1000:.9g} µm\n"
                             f"残差 PV：{quality['pv_mm']*1000:.9g} µm\n"
                             f"拟合前点数：{quality['input_count']:,}\n"
                             f"拟合后点数：{quality['retained_count']:,}\n"
                             f"剔除点数：{quality['rejected_count']:,}\n"
                             "质量警告："+(' · '.join(quality['warnings']) or '无'))
                text += '\n输入和处理记录：\n'+json.dumps(result['provenance'],ensure_ascii=False,indent=2,
                    default=lambda v: v.tolist() if isinstance(v,(np.ndarray,np.generic)) else str(v))
                if name in angular_names:
                    warning = self.rotation_warning(result['angles'], mode)
                    if warning:
                        text += '\n角度警告：' + warning
                sections.append('<pre>'+escape(text)+'</pre>')
            html = ('<!doctype html><meta charset="utf-8"><title>坐标转换报告</title>'
                    '<style>body{font:16px/1.6 sans-serif;margin:32px}pre{white-space:pre-wrap}</style>'
                    '<h1>测量特征坐标转换报告</h1>' + ''.join(sections))
            with tempfile.TemporaryDirectory(dir=Path(path).parent) as folder:
                target = Path(folder) / 'report.html'
                target.write_text(html, encoding='utf-8')
                if cancelled.is_set():
                    raise TaskCancelled()
                target.replace(path)
        self.host.run_task('导出坐标转换报告', work, lambda _: self.message('报告已导出。'),
                           on_error=lambda e: self.message('导出报告失败：' + str(e)))

    def export_actions(self):
        enabled = any(n in self.converted for n in self.selected())
        return [('导出特征与建系 JSON', self.export_result, bool(self.selected())),
                ('导出转换测点 CSV',self.export_csv,enabled),
                ('导出坐标转换报告',self.export_report,enabled)]

    def export_result(self):
        path = self.host.save_path('导出特征与建系', '测量特征.json', 'JSON (*.json)')
        if not path or not self.selected():
            return
        frames=deepcopy(self.frames)
        mode = self.angle_mode.currentText()
        records, frame, unit = {n:self.records[n] for n in self.selected()}, self.frame, self.unit.currentText()
        def work(progress, cancelled):
            payload = dict(schema_version=2, angle_mode=mode, angle_display_unit=unit, frame=frame, saved_frames=frames, features={})
            for i, (name, record) in enumerate(records.items()):
                if cancelled.is_set():
                    raise TaskCancelled()
                progress(int(90*i/len(records)), '保存 '+name)
                feature, fit = record['geometry'], record['fit']
                payload['features'][name] = dict(kind=feature.kind, point_mm=feature.point,
                    rigid_alignment=record.get('rigid_alignment'),operation=record.get('operation'),
                    quantity_kind=record.get('operation',record.get('rigid_alignment',record.get('snapshot') or {})).get('quantity_kind','geometry'),
                    generation_frame=record.get('operation',record.get('rigid_alignment',{})).get('frame'),
                    point_frame='machine',
                    direction=feature.direction, scope=record['scope'], snapshot=record['snapshot'],
                    operands=record.get('operands'), angles_deg=self.record_angles(record, frame, mode),
                    rms_mm=record['quality']['rms_mm'] if record.get('quality') else None,
                    center_fit=record.get('center_fit'), quality=record.get('quality'),
                    full_quality=record.get('full_quality'))
            with tempfile.TemporaryDirectory(dir=Path(path).parent) as folder:
                target=Path(folder)/'features.json'
                target.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False,
                    default=lambda v: v.tolist() if isinstance(v,(np.ndarray,np.generic)) else str(v)),encoding='utf-8')
                if cancelled.is_set():
                    raise TaskCancelled()
                target.replace(path)
        self.host.run_task('导出特征与建系', work, lambda _: self.message('特征与建系已导出。'),
                           on_error=lambda e: self.message('导出 JSON 失败：' + str(e)))

    def workflow_recipe(self):
        from .workflow import capture
        return capture(self)

    def apply_workflow_result(self, payload):
        from types import SimpleNamespace
        self.hidden.clear()
        self.records = payload['records']
        for record in self.records.values():
            record['geometry'] = Feature(**record['geometry'])
            record.setdefault('fit', None)
        from uuid import uuid4
        self.frames = {k:v for k,v in self.frames.items() if not v.get('workflow_id')}
        self.frame = deepcopy(payload['frame'])
        original = self.frame['name']
        name = original + '（流程临时）'
        serial = 1
        while name in self.frames or name in self.records:
            serial += 1
            name = f'{original}（流程临时 {serial}）'
        self.frame.update(name=name, source_name=original, workflow_id=uuid4().hex)
        self.frames[name] = deepcopy(self.frame)
        self.converted = payload['converted']
        for result in self.converted.values():
            result['frame'] = deepcopy(self.frame)
            folder = result.pop('full_csv_folder', None)
            result['files'] = SimpleNamespace(name=folder) if folder else None
        self.frame_results = OrderedDict([(self.frame['name'], self.converted)])
        self.refresh()
        self.apply_selected_frame(self.frame['name'])
        from .workflow import select
        select(self, list(self.converted))
        self.angle_mode.setCurrentText(payload.get('angle_mode', ANGLE_MODES[0]))
        self.unit.setCurrentText(payload.get('angle_unit', self.unit.currentText()))
        self.workflow.setCurrentIndex(2)
        self.view.setCurrentIndex(0)
        self.render()
        self.message('流程完成：已用本次输入重新拟合、建系和转换。')

    def status_text(self):
        return f'通用三维拟合 · {len(self.records)} 个特征 · {len(self.frames)} 个坐标系 · {len(self.converted)} 个当前转换结果'

    def on_idle(self):
        self.render()
