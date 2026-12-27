"""Named feature workspace with datum alignment and point conversion."""
from pathlib import Path
from copy import deepcopy
from collections import OrderedDict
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
    QAbstractItemView, QCheckBox, QComboBox, QHeaderView, QPlainTextEdit, QDoubleSpinBox, QFormLayout,
    QDialog, QDialogButtonBox, QHBoxLayout, QLabel, QLineEdit, QPushButton, QStackedWidget, QTabBar,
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
        self.frame_results = OrderedDict()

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
        self.host.status(text)

    def build_sidebar(self, parent):
        layout = QVBoxLayout(parent)
        layout.addWidget(label('特征与坐标系'))
        layout.addWidget(label('在主控导入并选区，每次添加保存一份独立测点。'))
        self.name = QLineEdit()
        self.name.setPlaceholderText('特征名称（可自动命名）')
        layout.addWidget(self.name)
        self.kind = NoWheelComboBox()
        self.kind.addItems(('平面', '直线', '圆', '球', '点（已有坐标）', '测点集'))
        layout.addWidget(self.kind)
        self.reject = QCheckBox('拟合平面时剔除异常点')
        layout.addWidget(self.reject)
        self.add = QPushButton('＋ 添加主控当前点集')
        self.add.setObjectName('accentBtn')
        self.add.clicked.connect(self.add_current)
        layout.addWidget(self.add)
        self.input_point = QPushButton('输入坐标点')
        self.input_point.clicked.connect(self.open_point_dialog)
        layout.addWidget(self.input_point)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(('特征', '类型', '测点数', '状态'))
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().hide()
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for col in (1, 2, 3):
            header.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        self.table.itemSelectionChanged.connect(self.render)
        self.table.cellDoubleClicked.connect(self.activate_frame_row)
        layout.addWidget(self.table, 1)
        self.apply_saved = QPushButton('应用选中坐标系')
        self.apply_saved.clicked.connect(self.apply_selected_frame)
        layout.addWidget(self.apply_saved)
        self.active_frame_label = label('当前：机器坐标（未建立工件坐标系）')
        layout.addWidget(self.active_frame_label)
        self.remove = QPushButton('移除选中条目')
        self.remove.clicked.connect(self.remove_selected)
        layout.addWidget(self.remove)
        self.note = label('')
        layout.addWidget(self.note)
        self.host.register_task_controls((self.add, self.input_point, self.apply_saved, self.remove, self.name, self.kind, self.reject, self.table))
        return parent

    def build_panel(self):
        panel = QWidget()
        layout = QVBoxLayout(panel)
        top = QHBoxLayout()
        self.workflow = QTabBar()
        for text in ('1  添加与拟合', '2  建立坐标系', '3  查看结果', '4  转换测点'):
            self.workflow.addTab(text)
        top.addWidget(self.workflow, 1)
        top.addWidget(label('角度单位'))
        self.unit = NoWheelComboBox()
        self.unit.addItems(UNITS)
        self.unit.setCurrentText('µrad')
        self.angle_mode = NoWheelComboBox()
        self.angle_mode.addItems(ANGLE_MODES)
        self.angle_mode.setToolTip('相对当前坐标系的固定轴主动旋转，取正 Z 半球主值。竖直面方向不唯一。')
        top.addWidget(self.angle_mode)
        top.addWidget(self.unit)
        layout.addLayout(top)
        self.pages = QStackedWidget()
        layout.addWidget(self.pages)
        page = QWidget()
        form = QVBoxLayout(page)
        form.addWidget(label('从主控连续添加测量特征，或用已有特征构造基准。选中列表中的特征查看点云与拟合质量。'))
        row = QHBoxLayout()
        self.construct_kind = NoWheelComboBox()
        self.construct_kind.addItems(('两点连线', '两面交线', '三点平面', '两点中点', '方向角平分（和）', '方向角平分（差）', '两面中面（和）', '两面中面（差）', '方向投影到平面', '三中心拟合线'))
        row.addWidget(self.construct_kind)
        self.operands = [NoWheelComboBox() for _ in range(3)]
        for combo in self.operands:
            row.addWidget(combo, 1)
        self.construct_name = QLineEdit()
        self.construct_name.setPlaceholderText('构造特征名称')
        row.addWidget(self.construct_name)
        self.construct_button = QPushButton('构造特征')
        row.addWidget(self.construct_button)
        self.construct_button.clicked.connect(self.construct_feature)
        form.addLayout(row)
        self.construct_hint = label('两点连线按第一项指向第二项；构造后可作为建系方向或原点来源。')
        form.addWidget(self.construct_hint)
        self.construct_kind.currentIndexChanged.connect(self.sync_operands)
        self.pages.addWidget(page)
        page = QWidget()
        form = QFormLayout(page)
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
            form.addRow(title, row)
        self.origin = NoWheelComboBox()
        form.addRow('原点位置', self.origin)
        self.axis_origins = [NoWheelComboBox() for _ in 'XYZ']
        self.axis_origin_row = QWidget()
        axis_line = QHBoxLayout(self.axis_origin_row)
        axis_line.setContentsMargins(0, 0, 0, 0)
        for axis, combo in zip('XYZ', self.axis_origins):
            axis_line.addWidget(QLabel(axis+'′ 归零'))
            axis_line.addWidget(combo, 1)
            combo.setToolTip('点/中心：该轴坐标归零；平面：原点落在该平面。三个约束须独立。')
        form.addRow(self.axis_origin_row)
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
        form.addRow(row)
        self.frame_name = QLineEdit('工件坐标系')
        form.addRow('坐标系名称', self.frame_name)
        self.apply = QPushButton('保存并应用坐标系')
        self.apply.setToolTip('坐标系保存到左侧列表；同名会更新，新建请填写不同名称。')
        self.apply.clicked.connect(self.build_frame)
        form.addRow(self.apply)
        self.frame_note = label('默认沿用机器 XYZ 方向和机器原点。')
        form.addRow(self.frame_note)
        self.pages.addWidget(page)
        page = QWidget()
        form = QVBoxLayout(page)
        form.addWidget(label('选择左侧特征查看质量与相对当前坐标系的倾角。平面和截面圆显示法向倾角。'))
        self.results = QTableWidget(0, 9)
        self.results.setHorizontalHeaderLabels(('特征', 'Rx', 'Ry', 'RMS (µm)', '残差 PV (µm)', '拟合前点数', '拟合后点数', '质量警告', '统计范围'))
        self.results.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.results.horizontalHeader().setStretchLastSection(False)
        for column, width in enumerate((105, 90, 90, 85, 90, 90, 90, 170, 100)):
            self.results.setColumnWidth(column, width)
        self.results.horizontalHeader().setSectionResizeMode(7, QHeaderView.ResizeMode.Stretch)
        self.results.setToolTip('拟合前为主控当前有效点数，拟合后为本模块剔除后保留点数。PV 为该几何残差最大值减最小值。')
        form.addWidget(self.results)
        self.comparison = label('选中两个有方向的特征可查看无向夹角。')
        form.addWidget(self.comparison)
        self.pages.addWidget(page)
        page = QWidget()
        form = QVBoxLayout(page)
        form.addWidget(label('在左侧多选需要转换的测量特征，再转换到第二步建立的坐标系。'))
        row = QHBoxLayout()
        self.convert = QPushButton('转换选中特征测点')
        self.convert.setObjectName('accentBtn')
        self.convert.clicked.connect(self.convert_selected)
        row.addWidget(self.convert)
        self.preview = QPushButton('送回主控查看')
        self.preview.clicked.connect(self.preview_current)
        row.addWidget(self.preview)
        self.csv = QPushButton('导出测点 CSV')
        self.csv.clicked.connect(self.export_csv)
        row.addWidget(self.csv)
        self.report = QPushButton('导出报告')
        self.report.clicked.connect(self.export_report)
        row.addWidget(self.report)
        form.addLayout(row)
        self.conversion_note = label('先建立坐标系，再选择待转换特征。')
        form.addWidget(self.conversion_note)
        self.pages.addWidget(page)
        views = QHBoxLayout()
        self.view = NoWheelComboBox()
        self.view.addItems(('3D 点云', 'XY 投影', 'XZ 投影', 'YZ 投影', '拟合残差', '多面形貌'))
        self.view.currentIndexChanged.connect(self.render)
        views.addWidget(self.view)
        reset = QPushButton('复位视图')
        reset.clicked.connect(self.reset_view)
        views.addWidget(reset)
        self.color_title = label('着色方式')
        views.addWidget(self.color_title)
        self.color_mode = QTabBar()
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
        self.canvas.setMinimumHeight(280)
        layout.addWidget(self.canvas, 1)
        self.detail = QPlainTextEdit()
        self.detail.setReadOnly(True)
        self.detail.setMinimumHeight(58)
        self.detail.setMaximumHeight(95)
        self.detail.setStyleSheet('QPlainTextEdit { border: none; background: transparent; }')
        self.detail.setPlainText('尚无特征。请从主控添加当前点集。')
        layout.addWidget(self.detail)
        from .multisurface import MultiSurface
        self.layers = MultiSurface(self.host, NoWheelComboBox, NoWheelDoubleSpinBox)
        layout.addWidget(self.layers, 1)
        self.layers.hide()
        self.workflow.currentChanged.connect(self.change_step)
        self.unit.currentIndexChanged.connect(self.render)
        self.angle_mode.currentIndexChanged.connect(self.render)
        for combo in (*self.sources, *self.axes, self.origin, *self.axis_origins):
            combo.currentIndexChanged.connect(self.invalidate_frame)
        for spin in self.origin_inputs:
            spin.valueChanged.connect(self.invalidate_frame)
        self.host.register_task_controls((self.construct_button, self.construct_name, self.construct_kind,
            *self.operands, *self.sources, *self.axes, self.origin, *self.axis_origins, *self.origin_inputs,
            self.frame_name, self.apply, self.convert, self.csv, self.report, self.preview))
        self.refresh()
        self.change_step(0)
        return panel

    def selected(self):
        names = []
        for index in self.table.selectionModel().selectedRows():
            item = self.table.item(index.row(), 0)
            if item is not None and item.text() in self.records:
                names.append(item.text())
        return names

    def selected_frames(self):
        return [self.table.item(index.row(),0).text()
                for index in self.table.selectionModel().selectedRows()
                if self.table.item(index.row(),0) is not None
                and self.table.item(index.row(),0).data(Qt.ItemDataRole.UserRole)=='frame'
                and self.table.item(index.row(),0).text() in self.frames]

    def activate_frame_row(self, row, column):
        item = self.table.item(row,0)
        if item is not None and item.data(Qt.ItemDataRole.UserRole)=='frame':
            self.apply_selected_frame()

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

    def apply_selected_frame(self):
        names = self.selected_frames()
        if len(names)!=1:
            self.message('请选择一个坐标系条目，再点击应用。')
            return
        name=names[0]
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
        try:
            getter = getattr(self.host, 'current_height_matrix_selection_snapshot',
                             self.host.current_xyz_selection_snapshot)
            kind = self.kind.currentText()
            snapshot = (getter(min_points=1) if kind == '点（已有坐标）' else
                        getter(min_points=2) if kind == '直线' else getter())
            name = self.unique_name(kind, self.name.text())
        except ValueError as exc:
            self.message(str(exc))
            return
        reject = self.reject.isChecked()

        def work(progress, cancelled):
            def check():
                if cancelled.is_set():
                    raise TaskCancelled()
            check()
            progress(10, '读取当前有效点，拟合 '+name)
            xyz = snapshot['xyz']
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
        for i, combo in enumerate(self.operands):
            previous = combo.currentData()
            combo.blockSignals(True)
            combo.clear()
            for name, record in self.records.items():
                if kind in ('两点连线', '三点平面', '两点中点', '三中心拟合线') and record['geometry'].kind.startswith('方向角平分'):
                    continue
                if (kind not in ('两面交线', '两面中面（和）', '两面中面（差）') or record['geometry'].kind in ('平面', '三点平面', '两面中面（和）', '两面中面（差）')) and (not kind.startswith('方向角平分') or record['geometry'].direction is not None):
                    combo.addItem(name, name)
            if previous is not None:
                combo.setCurrentIndex(max(0, combo.findData(previous)))
            combo.blockSignals(False)
            combo.setVisible(i < 2 or kind in ('三点平面', '三中心拟合线'))

    def remove_selected(self):
        names = self.selected()
        frames = self.selected_frames()
        if not names and not frames:
            return
        blockers = [QSignalBlocker(self.table), QSignalBlocker(self.table.selectionModel())]
        try:
            self.table.clearSelection()
            for name in names:
                self.records.pop(name)
            for name in frames:
                self.frames.pop(name)
                self.frame_results.pop(name,None)
            for results in self.frame_results.values():
                for name in names: results.pop(name,None)
            removed_set = set(names)
            active_frame_affected = False
            if self.frame is not None:
                definition = self.frame.get('definition') or {}
                referenced = set(definition.get('source_keys', ())) | {definition.get('origin_key')} | set(definition.get('axis_origins', ()))
                active_frame_affected = (
                    self.frame['name'] in frames
                    or bool(removed_set & referenced)
                )
            if active_frame_affected:
                self.invalidate_frame(render_view=False)
            self.refresh()
        finally:
            del blockers
        self.message('已移除选中条目。其余构造特征和坐标系保留建立时的几何快照。')

    def refresh(self, select=None):
        selection = (self.selected()+self.selected_frames()) if self.table.rowCount() else []
        if select:
            selection = [select]
        table_was_blocked = self.table.blockSignals(True)
        self.table.clearSelection()
        self.table.setRowCount(len(self.records)+len(self.frames))
        for row, (name, record) in enumerate(self.records.items()):
            count = len(record['snapshot']['xyz']) if record['snapshot'] else 0
            if record.get('full_quality'):
                count = record['full_quality']['count']
            status = '已定义' if record['geometry'].kind == '点' else ('已构造' if record['snapshot'] is None else ('已写入' if record['geometry'].kind == '测点集' else '已拟合'))
            for col, text in enumerate((name, record['geometry'].kind, f'{count:,}' if count else '—', status)):
                item = QTableWidgetItem(text)
                item.setToolTip(record['scope'])
                if col==0: item.setData(Qt.ItemDataRole.UserRole,'feature')
                self.table.setItem(row, col, item)
            if name in selection:
                for col in range(4):
                    self.table.item(row, col).setSelected(True)
        for row,(name,frame) in enumerate(self.frames.items(),start=len(self.records)):
            active = self.frame is not None and self.frame['name']==name
            status = '当前应用' if active else '已保存'
            tooltip=(name+' · 坐标系快照\n原点 XYZ (mm)：'+str(frame['origin'])+
                     '\n'+', '.join(a+' ← '+source for a,source in zip(frame['axes'],frame['sources']))+
                     '\n双击或点击“应用选中坐标系”切换。')
            for col,text in enumerate((name,'坐标系','—',status)):
                item=QTableWidgetItem(text)
                item.setToolTip(tooltip)
                if col==0: item.setData(Qt.ItemDataRole.UserRole,'frame')
                if active:
                    font=item.font();font.setBold(True);item.setFont(font)
                self.table.setItem(row,col,item)
                if name in selection: item.setSelected(True)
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
        self.frame = None
        self.draft_frame = None
        self.converted = {}
        self.origin_row.setVisible(self.origin.currentData() == 'custom')
        self.axis_origin_row.setVisible(self.origin.currentData() == 'per_axis')
        try:
            vectors = [np.eye(3)[c.currentData()] if isinstance(c.currentData(), int) else self.records[c.currentData()]['geometry'].direction for c in self.sources]
            basis = alignment(*vectors, *(c.currentText() for c in self.axes))
            self.draft_frame = dict(name='方向预览（尚未保存）', basis=basis, origin=np.zeros(3))
            self.frame_note.setText('方向预览（机器坐标）：'+ '；'.join(a+'′ '+np.array2string(v, precision=4) for a,v in zip('XYZ',basis))+'。保存后生效。')
        except (KeyError, ValueError, TypeError) as exc:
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
            self.frame = dict(name=name,
                              basis=basis, origin=origin, sources=[c.currentText() for c in self.sources],
                              axes=[c.currentText() for c in self.axes], origin_source=(self.origin.currentText() + ('：'+ '，'.join(a+'′='+c.currentText() for a,c in zip('XYZ',self.axis_origins)) if key=='per_axis' else '')),
                              definition=dict(source_keys=[c.currentData() for c in self.sources],
                                  origin_key=key, axis_origins=[c.currentData() for c in self.axis_origins], custom_origin=[c.value() for c in self.origin_inputs]))
            self.frames[name]=deepcopy(self.frame)
            self.converted={}
            self.frame_results[name]=self.converted
            self.frame_results.move_to_end(name)
            self.trim_frame_results()
            self.frame_note.setText(self.frame['name']+'已建立。'+
                '，'.join(a+' ← '+s for a, s in zip(self.frame['axes'], self.frame['sources']))+
                '；原点取'+self.frame['origin_source']+'。请确认输入坐标可直接比较。')
            self.message('坐标系已保存到左侧并应用，可查看结果或转换选中特征。')
            self.refresh()
        except ValueError as exc:
            self.message(str(exc))

    def fit_step_height(self):
        index = self.pages.currentIndex()
        self.pages.currentWidget().layout().invalidate()
        base_heights = (120, 265, 245, 140)
        hint = self.pages.currentWidget().sizeHint().height() + 8
        self.pages.setFixedHeight(max(base_heights[index], hint))

    def change_step(self, index):
        self.pages.setCurrentIndex(index)
        self.fit_step_height()
        self.render()

    def convert_selected(self):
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

    def render(self):
        if not hasattr(self, 'ax'):
            return
        selected = self.selected()
        self.apply_saved.setEnabled(len(self.selected_frames())==1)
        self.active_frame_label.setText('当前：'+self.frame['name'] if self.frame else '当前：机器坐标（未应用工件坐标系）')
        for row in range(len(self.records),self.table.rowCount()):
            name=self.table.item(row,0).text()
            active=self.frame is not None and self.frame['name']==name
            self.table.item(row,3).setText('当前应用' if active else '已保存')
            for col in range(4):
                item=self.table.item(row,col);font=item.font();font.setBold(active);item.setFont(font)
        shown = selected or list(self.records)
        unit = self.unit.currentText()
        self.results.setHorizontalHeaderLabels(('特征', 'Rx ('+unit+')', 'Ry ('+unit+')',
            'RMS (µm)', '残差 PV (µm)', '拟合前点数', '拟合后点数', '质量警告', '统计范围'))
        self.results.setRowCount(len(shown))
        if self.workflow.currentIndex() == 2:
            self.pages.setFixedHeight(110+min(max(len(shown), 1), 4)*31)
        directions = [self.records[n]['geometry'].direction for n in selected]
        if len(directions) == 2 and all(v is not None for v in directions):
            self.comparison.setText('与'.join(selected)+' · 无向夹角 '+
                                    self.angle(plane_angle_deg(*directions))+' '+unit)
        else:
            self.comparison.setText('选中两个有方向的特征可查看无向夹角。')
        camera = (self.ax.elev, self.ax.azim)
        self.ax.clear()
        converted_view = self.workflow.currentIndex() == 3
        payloads = [self.display_payload(name, converted_view) for name in shown]
        self._display_payloads = payloads
        self.figure.subplots_adjust(left=.08, right=.97, bottom=.12, top=.97)
        multi = self.view.currentIndex() == 5
        for widget in (self.canvas, self.detail, self.color_title, self.color_mode):
            widget.setVisible(not multi)
        self.layers.setVisible(multi)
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
            values = (name, *angle_texts,
                      f"{quality['rms_mm']*1000:.6g}" if quality else '—',
                      f"{quality['pv_mm']*1000:.6g}" if quality else '—',
                      f"{quality['input_count']:,}" if quality else '—',
                      f"{quality['retained_count']:,}" if quality else '—',
                      ' · '.join(warnings) or ('无' if quality else '—'),
                      result['scope'] if result else record['scope'])
            for column, text in enumerate(values):
                item = QTableWidgetItem(text)
                item.setToolTip(text if column == 7 else (quality['definition'] if quality else text))
                self.results.setItem(row, column, item)
            if multi:
                continue
            points, color = payload['points'], payload['color']
            extents.extend((points.min(axis=0), points.max(axis=0), payload['center']))
            if payload['has_cloud']:
                self.ax.scatter(*points.T, s=5, depthshade=False, label=name, **self.scatter_colors(payload))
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
            self.ax.text(*payload['center'], name)
            if payload['direction'] is not None:
                span = max(np.ptp(points,axis=0).max()*.25, .1)
                self.ax.quiver(*payload['center'], *(payload['direction']*span), color=color)
                extents.append(payload['center']+payload['direction']*span)
            if result:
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
                total = quality['retained_count'] if quality else len(record['snapshot']['xyz'])
                details.append(name+f" · 有效点 {total:,} · "+
                    ('显示抽样 ' if len(points) < total else '显示 ')+f"{len(points):,} 点")
            if quality and name in selected:
                details.append(name+' · '+quality['definition']+' · 剔除 '+
                    f"{quality['rejected_count']:,} 点"+
                    (' · '+' · '.join(quality['warnings']) if quality['warnings'] else ''))
        self._frame_display = None
        drawing_frame = self.frame or (getattr(self, 'draft_frame', None) if self.workflow.currentIndex()==1 else None)
        if multi:
            self.layers.bind(self.records, shown, self.frame)
            return
        if drawing_frame:
            basis = np.eye(3) if converted_view else drawing_frame['basis']
            origin = np.zeros(3) if converted_view else drawing_frame['origin']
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
                               arrow_length_ratio=.18)
                self.ax.text(*end,axis+'′',color=color,fontweight='bold')
            extents.extend([origin-length*.35, *label_ends])
            self.ax.text2D(.02,.97,drawing_frame['name']+' · O′ / X′ Y′ Z′',
                           transform=self.ax.transAxes,fontsize=9,va='top')
        if extents:
            low, high = np.min(extents, axis=0), np.max(extents, axis=0)
            center = (low+high)/2
            radius = float(np.max(high-low))*.58
            radius = radius if radius > 1e-8 else 1.
            self.ax.set(xlim=(center[0]-radius, center[0]+radius),
                        ylim=(center[1]-radius, center[1]+radius),
                        zlim=(center[2]-radius, center[2]+radius))
            self.ax.set_box_aspect((1, 1, 1))
        suffix = '′' if converted_view and self.frame else ''
        self.ax.set(xlabel='X'+suffix+' (mm)',ylabel='Y'+suffix+' (mm)',zlabel='Z'+suffix+' (mm)')
        self.ax.view_init(elev=camera[0],azim=camera[1])
        self.ax.set_visible(self.view.currentIndex() == 0)
        self.projection.set_visible(self.view.currentIndex() != 0)
        if self.view.currentIndex():
            self.draw_projection(payloads, suffix=suffix, marker_fg=marker_fg)
        self.canvas.draw_idle()
        colored_residuals = [p for p in payloads if p.get('values') is not None]
        if self.color_mode.currentIndex() == 2 and len(colored_residuals) > 1:
            details.append('多选共用统一色标，每个特征按自己的拟合几何计算残差。直线为非负正交距离。')
        self.detail.setPlainText('\n'.join(details) or
            ('已选 '+ '、'.join(shown)+'，测点与拟合方向见三维视图。' if shown else '尚无特征。请从主控添加当前点集。'))
        self.conversion_note.setText((self.frame['name'] if self.frame else '尚未建立坐标系')+
            ' · 已转换 '+str(len(self.converted))+' 个特征。'+('抽样有效点的最高最低值仅覆盖已写入测点。' if any(r['scope']=='抽样有效点' for r in self.converted.values()) else '极值统计范围详见各特征结果。'))
        has_result = any(name in self.converted for name in selected)
        for button in (self.preview,self.csv,self.report):
            button.setEnabled(has_result)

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
                ax.annotate('',target,xytext=origin,arrowprops=dict(arrowstyle='->',color=color,lw=2))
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
        self.render()

    def scroll_plot(self, event):
        ax = self.ax if self.view.currentIndex() == 0 else self.projection
        factor = .85 if event.button == 'up' else 1/.85
        dimensions = ('x','y','z') if ax is self.ax else ('x','y')
        for dimension in dimensions:
            limits = getattr(ax,'get_'+dimension+'lim')()
            center, radius = sum(limits)/2, (limits[1]-limits[0])*factor/2
            getattr(ax,'set_'+dimension+'lim')(center-radius,center+radius)
        self.canvas.draw_idle()

    def preview_current(self):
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
        return [('导出特征与建系 JSON', self.export_result, bool(self.records or self.frames)),
                ('导出转换测点 CSV',self.export_csv,enabled),
                ('导出坐标转换报告',self.export_report,enabled)]

    def export_result(self):
        path = self.host.save_path('导出特征与建系', '测量特征.json', 'JSON (*.json)')
        if not path or not (self.records or self.frames):
            return
        frames=deepcopy(self.frames)
        mode = self.angle_mode.currentText()
        records, frame, unit = dict(self.records), self.frame, self.unit.currentText()
        def work(progress, cancelled):
            payload = dict(schema_version=2, angle_mode=mode, angle_display_unit=unit, frame=frame, saved_frames=frames, features={})
            for i, (name, record) in enumerate(records.items()):
                if cancelled.is_set():
                    raise TaskCancelled()
                progress(int(90*i/len(records)), '保存 '+name)
                feature, fit = record['geometry'], record['fit']
                payload['features'][name] = dict(kind=feature.kind, point_mm=feature.point,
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
        self.records = payload['records']
        for record in self.records.values():
            record['geometry'] = Feature(**record['geometry'])
            record.setdefault('fit', None)
        self.frame = payload['frame']
        self.frames = {self.frame['name']: deepcopy(self.frame)}
        self.converted = payload['converted']
        for result in self.converted.values():
            folder = result.pop('full_csv_folder', None)
            result['files'] = SimpleNamespace(name=folder) if folder else None
        self.frame_results = OrderedDict([(self.frame['name'], self.converted)])
        self.refresh()
        for row in range(self.table.rowCount()):
            if self.table.item(row,0).text() == self.frame['name']:
                self.table.selectRow(row)
                break
        self.apply_selected_frame()
        from .workflow import select
        select(self, list(self.converted))
        self.angle_mode.setCurrentText(payload.get('angle_mode', ANGLE_MODES[0]))
        self.unit.setCurrentText(payload.get('angle_unit', self.unit.currentText()))
        self.workflow.setCurrentIndex(3)
        self.render()
        self.message('流程完成：已用本次输入重新拟合、建系和转换。')

    def status_text(self):
        return f'通用三维拟合 · {len(self.records)} 个特征 · {len(self.frames)} 个坐标系 · {len(self.converted)} 个当前转换结果'

    def on_idle(self):
        self.render()
