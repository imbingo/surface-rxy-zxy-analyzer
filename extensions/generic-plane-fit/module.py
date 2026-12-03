"""Qt workspace for the optional XYZ fitting module."""

from dataclasses import fields, replace
from itertools import permutations
import json
from pathlib import Path
import tempfile
import shutil
import weakref

from matplotlib.figure import Figure
from matplotlib.patheffects import withStroke
import numpy as np
from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap, QPolygonF
from PyQt6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QGridLayout, QGroupBox, QHBoxLayout,
    QLabel, QLineEdit, QPlainTextEdit, QPushButton, QScrollArea, QStackedWidget, QTabBar, QVBoxLayout, QWidget,
)

from surface_analyzer.plotting import DEFAULT_3D_AZIMUTH, DEFAULT_3D_ELEVATION
from surface_analyzer.workers import TaskCancelled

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

from .alignment import Feature, alignment, measured, constructed
from .matrix_leveling import run_leveling
from .engine import (
    ANGLE_DEFINITION, NORMAL_DEFINITION, QUALITY_DEFINITION, angle_difference,
    center_direction_frame, fit_center, compare_in_base_frame, fit_plane, fit_plane_with_outlier_rejection, frame_rotation, normal_angles_in_frame, plane_angle_deg,
    three_point_frame, two_plane_frame,
)


SLOTS = ('基准面 A', '测量面 B', '测量面 C')
CENTER_ROLES = ('球 · 底边起点', '球 · 底边终点', '球 · 顶点', '孔 · 起点', '孔 · 终点')
POINT_ORDERS = tuple(permutations(range(3)))
COLORS = ('#4588c4', '#e7883a', '#35a083')
METRICS = ('单位法向量 (X, Y, Z)', 'D (mm)', 'Rx (°)', 'Ry (°)', '有效点数',
           '法向距离 RMS (µm)', '最大绝对偏差 (µm)')


def _is_dark_theme():
    if _theme is not None:
        return bool(_theme.is_dark())
    app = QApplication.instance()
    return app is not None and app.palette().window().color().lightness() < 128


def _disconnect_theme(manager, slot):
    try:
        manager.changed.disconnect(slot)
    except (RuntimeError, TypeError):
        pass


def _is_source_angle_warning(text):
    return '不可定义' in text or '接近投影退化' in text


def _label(text='', role=None):
    label = QLabel(text)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setWordWrap(True)
    if role:
        label.setObjectName(role)
    return label


def _scroll(content):
    area = QScrollArea()
    area.setFrameShape(QScrollArea.Shape.NoFrame)
    area.setWidgetResizable(True)
    area.setWidget(content)
    return area


def _angle(value, sensitive=False):
    if value is None:
        return '不可定义'
    digits = 1 if sensitive else 3
    rounded = round(value, digits)
    if rounded == 90:
        rounded = -90
    prefix = '≈' if sensitive else ''
    return f'{prefix}{rounded + 0.0:.{digits}f}'


def _json_default(value):
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    return str(value)


def _matrix_spec(slot, cancelled):
    from surface_analyzer.workers import sha256_file
    info = slot['import_info']
    path = Path(slot['source_path'])
    if not info.get('height_matrix') or path.suffix.lower() not in ('.csv','.txt','.tsv','.dat','.asc','.xyz'):
        raise ValueError('含抽样输入的全量转换当前需要文本高度矩阵。')
    if slot['roi']['shapes'] or len(slot['manual_deletion']['deleted_point_indices']):
        raise ValueError('全量矩阵转换需要未裁剪的槽位。')
    if info.get('source_sha256') and sha256_file(path, cancel_event=cancelled) != info['source_sha256']:
        raise ValueError(f'测面的源文件已改变，请重新导入。')
    px, py = info['matrix_pitch_x_um'], info['matrix_pitch_y_um']
    return dict(path=str(path), rows=info['matrix_rows'], cols=info['matrix_cols'],
        start_row=info['matrix_data_start_row'], pitch_um=[px,py], z_unit=info['matrix_z_unit'],
        origin_mm=[0., (info['matrix_rows']-1)*py/1000, 0.], roi_mm=None, y_sign=-1,
        invalid_values=info.get('matrix_invalid_values') or [-1000., -999.999])


class GenericPlaneFitModule:
    key = 'generic-plane-fit'
    label = '通用三维\n拟合'
    caption = '通用三维拟合'
    export_label = '导出拟合结果'

    def __init__(self, host):
        self.host = host
        self.features = {}
        self.slots = (None, None, None)
        self.point_orders = {}
        self.centers = {}
        self.result = None

    def _selection_snapshot(self):
        if 'height_matrix_selection_v1' in getattr(self.host, 'capabilities', ()):
            return self.host.current_height_matrix_selection_snapshot()
        return self.host.current_xyz_selection_snapshot()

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

    def build_sidebar(self, parent):
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(8, 8, 8, 14)
        layout.addWidget(_label(
            '在主控选点后，写入对应槽位。', 'mutedNote'))
        controls = []
        self.slot_labels = []
        self.slot_groups = []
        self.trace_buttons = []
        self.clear_slot_buttons = []
        for index, title in enumerate(SLOTS):
            group = QGroupBox(title)
            group.setObjectName('layerCard')
            box = QVBoxLayout(group)
            status = _label('尚未写入')
            status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            write = QPushButton('写入当前数据')
            write.clicked.connect(lambda checked=False, i=index: self.write_slot(i))
            trace = QPushButton('查看写入参数')
            trace.setEnabled(False)
            trace.clicked.connect(lambda checked=False, i=index: self.show_trace(i))
            clear_one = QPushButton('清空')
            clear_one.setEnabled(False)
            clear_one.setToolTip(f'仅清空{title}')
            clear_one.clicked.connect(lambda checked=False, i=index: self.clear_slot(i))
            actions = QHBoxLayout()
            actions.setContentsMargins(0, 0, 0, 0)
            actions.setSpacing(6)
            actions.addWidget(trace, 1)
            actions.addWidget(clear_one)
            box.addWidget(status)
            box.addWidget(write)
            box.addLayout(actions)
            self.slot_groups.append(group)
            self.slot_labels.append(status)
            self.trace_buttons.append(trace)
            self.clear_slot_buttons.append(clear_one)
            controls.extend((write, trace, clear_one))
            layout.addWidget(group)
        self.reject_outliers = QCheckBox('剔除平面异常点')
        self.reject_outliers.setToolTip('按到拟合平面的正交距离筛查，适用于至少 8 个不同测点。')
        self.reject_outliers.toggled.connect(self._filter_changed)
        layout.addWidget(self.reject_outliers)
        self.fit_button = QPushButton('拟合并比较')
        self.fit_button.setObjectName('accentBtn')
        self.fit_button.clicked.connect(self.compute)
        self.fit_button.setEnabled(False)
        slot_ops = QHBoxLayout()
        slot_ops.setContentsMargins(0, 0, 0, 0)
        slot_ops.setSpacing(6)
        self.swap_ab_button = QPushButton('交换 A / B')
        self.swap_ab_button.setToolTip('互换 A 与 B 槽位数据（常用于基准/测量或 X′/Y′ 写反时）。')
        self.swap_ab_button.clicked.connect(self.swap_ab)
        self.swap_ab_button.setEnabled(False)
        self.clear_button = QPushButton('清空全部')
        self.clear_button.clicked.connect(self.clear)
        self.clear_button.setEnabled(False)
        slot_ops.addWidget(self.swap_ab_button, 1)
        slot_ops.addWidget(self.clear_button, 1)
        self.message = _label('', 'mutedNote')
        self.message.setMinimumHeight(20)
        layout.addWidget(self.fit_button)
        layout.addLayout(slot_ops)
        layout.addWidget(self.message)
        layout.addStretch()
        self.host.register_task_controls((
            *controls, self.fit_button, self.swap_ab_button, self.clear_button, self.reject_outliers))
        QVBoxLayout(parent).addWidget(_scroll(content))
        return parent

    def build_panel(self):
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setSpacing(10)
        self.workflow = QTabBar()
        self.workflow.setAccessibleName('三坐标分析步骤')
        self.workflow.setExpanding(False)
        for step in ('1  测量特征', '2  建立基准', '3  比较结果', '4  坐标转换'):
            self.workflow.addTab(step)
        layout.addWidget(self.workflow)
        summary = QWidget()
        summary.setObjectName('metricSurface')
        metrics = QGridLayout(summary)
        metrics.setVerticalSpacing(6)
        metrics.setHorizontalSpacing(8)
        self.coordinate_frame = NoWheelComboBox()
        self.coordinate_frame.addItem('机器坐标系（原坐标系）', 'source')
        self.coordinate_frame.addItem('基准面 A 坐标系', 'base')
        self.coordinate_frame.addItem('三点建基准 · 测 B', 'points')
        self.coordinate_frame.addItem('两面定基准 · 测 C', 'two_planes')
        self.coordinate_frame.addItem('三个拟合球心建基准 · 测 B', 'sphere_centers')
        self.coordinate_frame.addItem('基准面 A ＋ 两孔圆心 · 测 B', 'hole_centers')
        self.coordinate_frame.addItem('按特征建系', 'alignment')
        self.hole_axis = NoWheelComboBox()
        for axis in 'XY':
            self.hole_axis.addItem(f'孔起点 → 终点定 +{axis}′', axis)
        self.hole_axis_label = _label('孔连线方向')
        self.hole_axis_label.setBuddy(self.hole_axis)
        metrics.addWidget(self.hole_axis_label, 9, 0, 1, 2)
        metrics.addWidget(self.hole_axis, 10, 0, 1, 2)
        frame_label = _label('坐标轴定义', 'mutedNote')
        frame_label.setBuddy(self.coordinate_frame)
        metrics.addWidget(frame_label, 0, 0, 1, 2)
        metrics.addWidget(self.coordinate_frame, 1, 0, 1, 2)
        self.reference_axis = NoWheelComboBox()
        self.reference_axis.addItem('自动（投影最长的轴）', None)
        for axis, name in enumerate('XYZ'):
            self.reference_axis.addItem(f'原 +{name} 轴', axis)
        self.reference_label = _label('A 面内 X′ 参考轴', 'mutedNote')
        self.reference_label.setBuddy(self.reference_axis)
        metrics.addWidget(self.reference_label, 2, 0, 1, 2)
        metrics.addWidget(self.reference_axis, 3, 0, 1, 2)
        self.frame_policy = NoWheelComboBox()
        for label, policy in (('两面等权', 'equal'), ('以 A 的法向为 X′', 'x'),
                              ('以 B 的法向为 Y′', 'y')):
            self.frame_policy.addItem(label, policy)
        self.frame_policy_label = _label('两面定轴规则', 'mutedNote')
        self.frame_policy_label.setBuddy(self.frame_policy)
        metrics.addWidget(self.frame_policy_label, 4, 0, 1, 2)
        metrics.addWidget(self.frame_policy, 5, 0, 1, 2)
        self.flip_first = QCheckBox('反转 A 法向 (X′)')
        self.flip_first.setToolTip('若 A 面约定法向与物理 +X′ 相反，可勾选翻转（同步反转 Z′）。')
        self.flip_second = QCheckBox('反转 B 法向 (Y′)')
        self.flip_second.setToolTip('若 B 面约定法向与物理 +Y′ 相反，可勾选翻转（同步反转 Z′）。')
        metrics.addWidget(self.flip_first, 6, 0)
        metrics.addWidget(self.flip_second, 6, 1)
        self.point_order = NoWheelComboBox()
        self.point_order_label = _label('左底点 / 右底点 / 顶点', 'mutedNote')
        self.point_order_label.setBuddy(self.point_order)
        metrics.addWidget(self.point_order_label, 7, 0, 1, 2)
        metrics.addWidget(self.point_order, 8, 0, 1, 2)
        self.feature_note = _label('', 'mutedNote')
        self.basis_note = _label('', 'mutedNote')
        indicators = QHBoxLayout()
        values = []
        titles = []
        for title in ('ΔRx (°)', 'ΔRy (°)', '二面角 (°)', 'AB 面夹角 (°)'):
            cell = QWidget()
            cell_layout = QVBoxLayout(cell)
            cell_layout.setContentsMargins(2, 0, 2, 0)
            cell_layout.setSpacing(2)
            label = _label(title)
            value = _label('—', 'metricValueAccent')
            value.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            for widget in (label, value):
                widget.setAlignment(Qt.AlignmentFlag.AlignCenter)
            cell_layout.addWidget(label)
            cell_layout.addWidget(value)
            indicators.addWidget(cell, 1)
            values.append(value)
            titles.append(label)
        self.delta_values = values[:2]
        self.delta_titles = titles[:2]
        self.dihedral_value, self.ab_angle_value = values[2:]
        self.result_strip = QWidget()
        self.result_strip.setObjectName('metricSurface')
        result_layout = QVBoxLayout(self.result_strip)
        result_layout.addLayout(indicators)
        layout.addWidget(self.result_strip)
        self.comparison_note = _label('写入测面后执行拟合。Δ 表示测量面 B 相对基准面 A。', 'mutedNote')
        layout.addWidget(self.comparison_note)
        self.convert_button = QPushButton('转换测量面坐标系')
        self.convert_button.setToolTip('按第二步选定的坐标系输出测量面 B 的测点。')
        self.convert_button.clicked.connect(self.convert_slots)
        self.convert_button.setEnabled(False)
        layout.addWidget(self.convert_button, alignment=Qt.AlignmentFlag.AlignLeft)

        views = QHBoxLayout()
        self.view_choice = NoWheelComboBox()
        self.view_choice.setAccessibleName('绘图区视图')
        self.view_choice.addItems(('3D 点云', 'XY 投影', 'XZ 投影', 'YZ 投影', '法向残差'))
        self.view_choice.setToolTip('滚轮缩放。3D 视图可拖动旋转。')
        reset_view = QPushButton('复位视图')
        reset_view.clicked.connect(self._reset_view)
        self.copy_summary_button = QPushButton('复制摘要')
        self.copy_summary_button.setToolTip('复制当前坐标系比较与各面拟合质量摘要到剪贴板。')
        self.copy_summary_button.clicked.connect(self.copy_summary)
        self.copy_summary_button.setEnabled(False)
        details_button = QPushButton('结果与说明')
        views.addWidget(self.view_choice)
        views.addWidget(reset_view)
        views.addStretch()
        views.addWidget(self.copy_summary_button)
        views.addWidget(details_button)
        layout.addLayout(views)

        self.figure = Figure(figsize=(6, 2.85))
        self.axes = self.figure.add_subplot(projection='3d', proj_type='ortho', computed_zorder=False)
        self.axes.view_init(elev=DEFAULT_3D_ELEVATION, azim=DEFAULT_3D_AZIMUTH)
        self.projections = [self.figure.add_subplot(111, label=view)
                            for view in ('XY', 'XZ', 'YZ')]
        self.residual_axes = self.figure.add_subplot(111, label='residual')
        self.plot_axes = (self.axes, *self.projections, self.residual_axes)
        for axes in self.plot_axes[1:]:
            axes.set_visible(False)
        self._home_limits = {}
        self._zoom_3d = .85
        self._stroked_quivers = []
        self.canvas = self.host.make_canvas(self.figure)
        self.canvas.mpl_connect('scroll_event', self._scroll_plot)
        self.canvas.mpl_connect('button_press_event', self._pick_point)
        if _theme is not None and QApplication.instance() is not None:
            self_ref = weakref.ref(self)
            def _on_theme_changed(_mode):
                inst = self_ref()
                if inst is not None:
                    inst._sync_arrow_strokes()
            mgr = _theme.manager()
            mgr.changed.connect(_on_theme_changed)
            self.canvas.destroyed.connect(lambda *_: _disconnect_theme(mgr, _on_theme_changed))
        self.view_choice.currentIndexChanged.connect(self._show_view)
        self.canvas.setMinimumSize(270, 285)
        self.scene = QStackedWidget()
        self.scene.addWidget(self.canvas)
        self.scene_note = _label('', 'mutedNote')
        self.scene_note.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.scene.addWidget(self.scene_note)
        workspace = QHBoxLayout()
        workspace.setSpacing(10)
        workspace.addWidget(self.scene, 1)
        self.inspector = QStackedWidget()
        self.inspector.setObjectName('metricSurface')
        self.inspector.setMinimumWidth(240)
        self.inspector.setMaximumWidth(320)
        workspace.addWidget(self.inspector)
        layout.addLayout(workspace, 1)

        feature_page = QWidget()
        feature_layout = QVBoxLayout(feature_page)
        feature_layout.addWidget(_label('测点与残差', 'stepTitle'))
        self.inspect_slot = NoWheelComboBox()
        self.inspect_slot.setAccessibleName('要检查的测面')
        for name in ('A 面', 'B 面', 'C 面'):
            self.inspect_slot.addItem(name)
        feature_layout.addWidget(self.inspect_slot)
        self.feature_quality = _label('', 'mutedNote')
        feature_layout.addWidget(self.feature_quality)
        self.residual_button = QPushButton('查看法向残差')
        self.residual_button.clicked.connect(lambda: self.view_choice.setCurrentIndex(4))
        feature_layout.addWidget(self.residual_button)
        feature_layout.addWidget(_label('建系特征', 'stepTitle'))
        self.feature_name = QLineEdit()
        self.feature_name.setPlaceholderText('特征名称（可自动命名）')
        feature_layout.addWidget(self.feature_name)
        self.feature_kind = NoWheelComboBox()
        self.feature_kind.addItems(('平面', '直线', '圆', '球', '两点连线', '两面交线', '三点平面'))
        feature_layout.addWidget(self.feature_kind)
        self.operands = []
        for label in ('第一特征', '第二特征', '第三特征'):
            combo = NoWheelComboBox()
            combo.setAccessibleName(label)
            feature_layout.addWidget(combo)
            self.operands.append(combo)
        self.add_feature = QPushButton()
        feature_layout.addWidget(self.add_feature)
        self.feature_kind.currentIndexChanged.connect(self._feature_controls)
        self.add_feature.clicked.connect(self._add_feature)
        self._feature_controls()
        self.feature_list = NoWheelComboBox()
        feature_layout.addWidget(self.feature_list)
        remove = QPushButton('移除所选特征')
        feature_layout.addWidget(remove)
        remove.clicked.connect(self._remove_feature)
        feature_layout.addWidget(_label('球心与孔圆心', 'stepTitle'))
        self.center_role = NoWheelComboBox()
        self.center_role.addItems(CENTER_ROLES)
        feature_layout.addWidget(self.center_role)
        self.center_filter = QCheckBox('迭代 Sigma 剔除')
        feature_layout.addWidget(self.center_filter)
        self.center_sigma = QDoubleSpinBox()
        self.center_sigma.setRange(2.0, 6.0)
        self.center_sigma.setSingleStep(0.5)
        self.center_sigma.setValue(3.0)
        self.center_sigma.setSuffix(' σ')
        self.center_sigma.setEnabled(False)
        self.center_filter.toggled.connect(self.center_sigma.setEnabled)
        feature_layout.addWidget(self.center_sigma)
        self.center_write = QPushButton('拟合当前 ROI 并写入')
        self.center_write.clicked.connect(self._write_center)
        feature_layout.addWidget(self.center_write)
        self.center_remove = QPushButton('移除所选中心')
        self.center_remove.clicked.connect(self._remove_center)
        feature_layout.addWidget(self.center_remove)
        self.center_details = QPushButton('查看中心拟合详情')
        self.center_details.clicked.connect(self._show_center_details)
        feature_layout.addWidget(self.center_details)
        self.center_summary = _label('', 'mutedNote')
        feature_layout.addWidget(self.center_summary)
        self.center_role.currentIndexChanged.connect(self._update_center_summary)
        self.hole_axis.currentIndexChanged.connect(self._change_frame_options)
        self.host.register_task_controls((self.center_role, self.center_filter, self.center_sigma,
                                          self.center_write, self.center_remove, self.center_details,
                                          self.hole_axis))
        feature_layout.addStretch()
        self.inspector.addWidget(_scroll(feature_page))

        basis_page = QWidget()
        basis_layout = QVBoxLayout(basis_page)
        basis_layout.addWidget(_label('坐标系定义', 'stepTitle'))
        basis_layout.addWidget(summary)
        self.align_box = QWidget()
        align_layout = QVBoxLayout(self.align_box)
        align_layout.setContentsMargins(0, 0, 0, 0)
        self.direction_sources, self.axis_choices = [], []
        for label, default in [('主轴方向', '+Z'), ('绕主轴定向', '+X')]:
            align_layout.addWidget(_label(label))
            row = QHBoxLayout()
            source, axis = NoWheelComboBox(), NoWheelComboBox()
            for i, name in enumerate('XYZ'):
                source.addItem('机器 ' + name, i)
            axis.addItems([sign + a for a in 'XYZ' for sign in '+-'])
            axis.setCurrentText(default)
            source.setCurrentIndex('XYZ'.index(default[-1]))
            row.addWidget(source, 1)
            row.addWidget(axis)
            align_layout.addLayout(row)
            self.direction_sources.append(source)
            self.axis_choices.append(axis)
            for combo in (source, axis):
                combo.currentIndexChanged.connect(self._change_frame_options)
        basis_layout.addWidget(self.align_box)
        self.host.register_task_controls((self.feature_name, self.feature_kind, self.add_feature,
            remove, *self.operands, *self.direction_sources, *self.axis_choices))
        self.origin_choice = NoWheelComboBox()
        for label, key in [('建系默认原点', 'default'), ('机器原点', 'machine'),
                           ('A 拟合质心', 'centroid'), ('指定机器 XYZ (mm)', 'custom')]:
            self.origin_choice.addItem(label, key)
        for i, label in enumerate(CENTER_ROLES):
            self.origin_choice.addItem(label, f'center_{i}')
        basis_layout.addWidget(_label('坐标原点', 'mutedNote'))
        basis_layout.addWidget(self.origin_choice)
        self.origin_inputs = []
        self.origin_row = QWidget()
        origin_layout = QHBoxLayout(self.origin_row)
        for axis_name in 'XYZ':
            control = QDoubleSpinBox()
            control.setRange(-1e9, 1e9)
            control.setDecimals(8)
            control.setPrefix(axis_name + ' ')
            control.editingFinished.connect(self._change_frame_options)
            origin_layout.addWidget(control)
            self.origin_inputs.append(control)
        basis_layout.addWidget(self.origin_row)
        self.origin_row.hide()
        self.origin_choice.currentIndexChanged.connect(self._change_frame_options)

        self.pick_points_button = QPushButton('在投影中指定三个点')
        self.pick_points_button.clicked.connect(self._start_point_pick)
        self._picked_points = []
        self._picking_points = False
        basis_layout.addWidget(self.pick_points_button)
        self.basis_preview = _label('', 'mutedNote')
        basis_layout.addWidget(self.basis_preview)
        basis_layout.addStretch()
        self.inspector.addWidget(_scroll(basis_page))

        result_page = QWidget()
        comparison_layout = QVBoxLayout(result_page)
        comparison_layout.addWidget(_label('基准与质量', 'stepTitle'))
        self.result_quality = _label('', 'mutedNote')
        comparison_layout.addWidget(self.result_quality)
        comparison_layout.addStretch()
        self.inspector.addWidget(result_page)
        self.conversion_definition = _label('')
        self.conversion_definition.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.inspector.addWidget(self.conversion_definition)

        results = QWidget()
        results.setObjectName('metricSurface')
        grid = QGridLayout(results)
        grid.setHorizontalSpacing(16)
        self.values = [[], [], []]
        self.table_headers = []
        for col, title in enumerate(SLOTS, 1):
            header = _label(title, 'stepTitle')
            self.table_headers.append(header)
            grid.addWidget(header, 0, col)
            grid.setColumnStretch(col, 1)
        for row, name in enumerate(METRICS, 1):
            grid.addWidget(_label(name, 'mutedNote'), row, 0)
            for col in range(len(SLOTS)):
                value = _label('—')
                value.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
                grid.addWidget(value, row, col + 1)
                self.values[col].append(value)
        self.quality = _label('', 'mutedNote')
        grid.addWidget(self.quality, len(METRICS) + 1, 0, 1, 4)
        self.details = QDialog(content)
        self.details.setWindowTitle('通用三维拟合 · 结果与说明')
        self.details.resize(660, 520)
        details_layout = QVBoxLayout(self.details)
        details_content = QWidget()
        detail_items = QVBoxLayout(details_content)
        self.comparison_detail = _label('', 'mutedNote')
        for widget in (results, self.comparison_detail, self.feature_note, self.basis_note):
            detail_items.addWidget(widget)
        detail_items.addWidget(_label(
            '各槽须来自同一次 XYZ 点表映射。在主控选择原始 Z、关闭滤波，使用矩形 ROI 选点后写入。\n'
            '绘图区、法向量和单面结果采用原坐标系。滚轮缩放，3D 视图可拖动旋转。'
            '二面角为无向平面的最小夹角（0°–90°）。两面定基准时，二面角为 C 与基准 X′Y′ 的夹角，'
            '另显示两个参考面的 AB 夹角。\n'
            f'{ANGLE_DEFINITION}\n{NORMAL_DEFINITION}\n{QUALITY_DEFINITION}', 'mutedNote'))
        detail_items.addStretch()
        details_layout.addWidget(_scroll(details_content))
        close = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        close.rejected.connect(self.details.reject)
        details_layout.addWidget(close)
        details_button.clicked.connect(self.details.show)
        self.coordinate_frame.currentIndexChanged.connect(self._select_frame)
        self.reference_axis.currentIndexChanged.connect(self._change_frame_options)
        self.point_order.currentIndexChanged.connect(self._change_point_order)
        self.frame_policy.currentIndexChanged.connect(self._change_frame_options)
        self.flip_first.toggled.connect(self._change_frame_options)
        self.flip_second.toggled.connect(self._change_frame_options)
        self.host.register_task_controls((
            self.coordinate_frame, self.reference_axis, self.point_order,
            self.frame_policy, self.flip_first, self.flip_second))
        self.workflow.currentChanged.connect(self._select_step)
        self.inspect_slot.currentIndexChanged.connect(self._update_inspector)
        self._refresh_point_orders()
        self._change_frame()
        self._select_step(0)
        return _scroll(content)

    def _feature_controls(self):
        index = self.feature_kind.currentIndex()
        for i, combo in enumerate(self.operands):
            previous = combo.currentData()
            combo.clear()
            for name, feature in self.features.items():
                if index != 5 or feature.kind in ('平面', '三点平面'):
                    combo.addItem(name, name)
            if previous is not None and combo.findData(previous) >= 0:
                combo.setCurrentIndex(combo.findData(previous))
            combo.setVisible(index >= 4 and (i < 2 or index == 6))
        self.add_feature.setText('构造特征' if index >= 4 else '拟合主控选区为特征')

    def _add_feature(self):
        kind = self.feature_kind.currentText()
        n = 1
        while f'{kind} {n}' in self.features:
            n += 1
        name = self.feature_name.text().strip() or f'{kind} {n}'
        if name in self.features:
            self._set_message('特征名称已使用。', error=True)
            return

        def accept(feature):
            self.features[name] = feature
            self.feature_list.addItem(name, name)
            self.feature_list.setCurrentText(name)
            self._feature_controls()
            if feature.direction is not None:
                for combo in self.direction_sources:
                    combo.addItem(name, name)
            self.origin_choice.addItem(name, 'feature:' + name)
            self.feature_name.clear()
            self._set_message('已添加特征 ' + name)
            self.render()

        try:
            if self.feature_kind.currentIndex() >= 4:
                count = 3 if kind == '三点平面' else 2
                names = [c.currentData() for c in self.operands[:count]]
                if None in names or len(set(names)) != count:
                    raise ValueError('请依次选择不同的已拟合特征。')
                accept(constructed(kind, [self.features[n] for n in names]))
                return
            snapshot = self._selection_snapshot()
        except ValueError as exc:
            self._set_message(str(exc), error=True)
            return

        def work(progress, cancelled):
            progress(10, '拟合' + name)
            if kind == '平面' and snapshot['import_info'].get('sampled'):
                job = dict(coordinate_mode='feature_plane', axis=0, A=_matrix_spec(snapshot, cancelled))
                with tempfile.TemporaryDirectory() as folder:
                    fit = run_leveling(job, Path(folder), progress, cancelled)
                xyz = snapshot['xyz']
                preview = xyz[np.linspace(0, len(xyz)-1, min(len(xyz), 512), dtype=int)]
                feature = Feature(kind, snapshot['frame_id'], np.array(fit['point']), np.array(fit['normal']), preview)
            else:
                feature = measured(kind, snapshot)
            if cancelled.is_set():
                raise TaskCancelled()
            return feature

        self.host.run_task('拟合建系特征', work, accept,
                           on_error=lambda e: self._set_message(str(e), error=True))

    def _remove_feature(self):
        name = self.feature_list.currentData()
        if name is None:
            return
        for combo in (self.feature_list, *self.operands, *self.direction_sources, self.origin_choice):
            index = combo.findData('feature:' + name if combo is self.origin_choice else name)
            if index >= 0:
                combo.blockSignals(True)
                combo.removeItem(index)
                combo.blockSignals(False)
        del self.features[name]
        self._change_frame_options()

    def convert_slots(self):
        if self.slots[self._active_slot_count() - 1] is None:
            self._set_message('请先写入测量面。', error=True)
            return
        self.compute(convert=True)

    def _active_slot_count(self):
        return 3 if self.coordinate_frame.currentData() == 'two_planes' else 2

    def _slot_title(self, index):
        return self.slot_groups[index].title()

    def _set_message(self, text, *, error=False):
        self.message.setText(text)
        self.message.setStyleSheet('color: #b42318; font-weight: 500;' if error else '')
        if error and text:
            self.host.status(text)

    def _sync_inspect_slot(self):
        count = self._active_slot_count()
        current = max(0, min(self.inspect_slot.currentIndex(), count - 1))
        self.inspect_slot.blockSignals(True)
        self.inspect_slot.clear()
        for index in range(count):
            self.inspect_slot.addItem(self._slot_title(index))
        self.inspect_slot.setCurrentIndex(current)
        self.inspect_slot.blockSignals(False)

    def _refresh_slots(self):
        for index, (label, trace, clear_one, slot) in enumerate(
                zip(self.slot_labels, self.trace_buttons, self.clear_slot_buttons, self.slots)):
            if slot is None:
                label.setText('尚未写入')
            else:
                roi = '、'.join(shape.get('view', 'XY') for shape in slot['roi']['shapes']) or '关闭'
                deleted = len(slot['manual_deletion']['deleted_point_indices'])
                label.setText(f"{slot['source_name']}\n{len(slot['xyz']):,} 点 · {slot['unit']}\n"
                              f"ROI {roi} · 删点 {deleted:,} · 滤波关闭")
            trace.setEnabled(slot is not None)
            clear_one.setEnabled(slot is not None)
            clear_one.setToolTip(f'仅清空{self._slot_title(index)}')
        active_count = self._active_slot_count()
        if hasattr(self, "convert_button"):
            self.convert_button.setEnabled(self.slots[self._active_slot_count() - 1] is not None)
        self.fit_button.setEnabled(any(slot is not None for slot in self.slots[:active_count]))
        self.swap_ab_button.setEnabled(self.slots[0] is not None or self.slots[1] is not None)
        self.clear_button.setEnabled(any(slot is not None for slot in self.slots))
        self.host.refresh_module_chrome()

    def write_slot(self, index):
        try:
            record = self._selection_snapshot()
        except ValueError as exc:
            self._set_message(str(exc), error=True)
            return
        slots = list(self.slots)
        slots[index] = record
        self.slots = tuple(slots)
        self.result = None
        if index in (0, 2):
            self.point_orders.pop(index, None)
            if index == (2 if self.coordinate_frame.currentData() == 'two_planes' else 0):
                self._refresh_point_orders()
        title = self._slot_title(index)
        if self.coordinate_frame.currentData() == 'points' and index == 0 and len(record['xyz']) != 3:
            self._set_message(
                f'已写入{title}（{len(record["xyz"]):,} 点）；三点建基准要求恰好 3 个定位点。', error=True)
        else:
            self._set_message(f'已写入{title}，请执行拟合。')
        self._refresh_slots()
        self.render()

    def clear_slot(self, index):
        if self.slots[index] is None:
            return
        slots = list(self.slots)
        slots[index] = None
        self.slots = tuple(slots)
        self.point_orders.pop(index, None)
        self.result = None
        if index == (2 if self.coordinate_frame.currentData() == 'two_planes' else 0):
            self._refresh_point_orders()
        self._set_message(f'已清空{self._slot_title(index)}。')
        self._refresh_slots()
        self.render()

    def swap_ab(self):
        if self.slots[0] is None and self.slots[1] is None:
            return
        self.slots = (self.slots[1], self.slots[0], self.slots[2])
        self.point_orders.pop(0, None)
        self.result = None
        if self.coordinate_frame.currentData() != 'two_planes':
            self._refresh_point_orders()
        self._set_message('已交换 A 与 B 槽位，请重新拟合。')
        self._refresh_slots()
        self.render()

    def clear(self):
        self.slots = (None, None, None)
        self.point_orders = {}
        self.result = None
        for box in (self.flip_first, self.flip_second):
            box.blockSignals(True)
            box.setChecked(False)
            box.blockSignals(False)
        self._refresh_point_orders()
        self._set_message('')
        self._refresh_slots()
        self.render()

    def _write_center(self):
        index = self.center_role.currentIndex()
        try:
            snapshot = self._selection_snapshot()
        except ValueError as exc:
            self._set_message(str(exc), error=True)
            return
        kind = 'sphere' if index < 3 else 'circle'
        sigma = self.center_sigma.value() if self.center_filter.isChecked() else None

        def work(progress, cancelled):
            def check_cancel():
                if cancelled.is_set():
                    raise TaskCancelled()

            progress(15, f'处理{CENTER_ROLES[index]}')
            fit = fit_center(snapshot['xyz'], kind, sigma, check_cancel)
            fit['rejected_point_indices'] = snapshot['point_indices'][fit['rejected_positions']]
            return {'snapshot': snapshot, 'fit': fit, 'kind': kind}

        def accept(record):
            self.centers[index] = record
            self._set_message(f'已拟合并写入{CENTER_ROLES[index]}。')
            self.render()
            self.host.refresh_module_chrome()

        self.host.run_task('拟合球心或孔圆心', work, accept,
                           on_error=lambda error: self._set_message(
                               f'拟合失败，已有中心保留。{error}', error=True),
                           on_cancel=lambda: self._set_message('中心拟合已取消。'))

    def _remove_center(self):
        index = self.center_role.currentIndex()
        self.centers.pop(index, None)
        self._set_message(f'已移除{CENTER_ROLES[index]}。')
        self.render()
        self.host.refresh_module_chrome()

    def _update_center_summary(self):
        index = self.center_role.currentIndex()
        record = self.centers.get(index)
        self.center_remove.setEnabled(record is not None)
        self.center_details.setEnabled(record is not None)
        if record is None:
            text = '先在主控选择单颗球的表面点，或单个孔的同一深度圆周点。'
        else:
            fit, snapshot = record['fit'], record['snapshot']
            xyz = ', '.join(f'{v:.6f}' for v in fit['center_mm'])
            text = (f"{snapshot['source_name']}\n中心 ({xyz}) mm\n"
                    f"直径 {fit['diameter_mm']:.6f} mm · RMS {fit['rms_mm'] * 1000:.3f} µm\n"
                    f"保留 {len(fit['retained_positions'])}/{len(snapshot['xyz'])} 点 · "
                    f"中心移动 {fit['center_shift_mm'] * 1000:.3f} µm")
            if fit['warnings']:
                text += '\n' + '\n'.join(fit['warnings'])
        self.center_summary.setText(text)

    def _show_center_details(self):
        record = self.centers.get(self.center_role.currentIndex())
        if record is None:
            return
        fit = record['fit']
        dialog = QDialog(self.center_details)
        dialog.setWindowTitle('中心拟合详情')
        dialog.resize(580, 380)
        layout = QVBoxLayout(dialog)
        details = QPlainTextEdit()
        details.setReadOnly(True)
        rejected = ', '.join(str(i) for i in fit['rejected_point_indices']) or '无'
        details.setPlainText(
            self.center_summary.text() + f"\n剔除前 RMS {fit['initial_rms_mm'] * 1000:.3f} µm"
            f"\nSigma 阈值 {fit['sigma'] if fit['sigma'] is not None else '关闭'}"
            f"\n剔除点（源点索引）{rejected}")
        layout.addWidget(details)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        dialog.exec()

    def _filter_changed(self):
        if self.result is not None:
            self.result = None
            self._set_message('滤波选项已改变，请重新拟合。')
            self.render()
            self.host.refresh_module_chrome()

    def compute(self, checked=False, *, convert=False):
        axis = self.reference_axis.currentData()
        mode = self.coordinate_frame.currentData()
        snapshots = self.slots
        use_filter = self.reject_outliers.isChecked()
        active_count = self._active_slot_count()
        target = active_count - 1
        policy = self.frame_policy.currentData()
        flips = dict(flip_first=self.flip_first.isChecked(), flip_second=self.flip_second.isChecked())
        origin_rule, origin_point = self._origin_settings()
        if convert and origin_rule.startswith('center_') and origin_point is None:
            self._set_message('请先拟合所选中心。', error=True)
            return
        frame_name = self.coordinate_frame.currentText()
        prepared = None
        if convert and mode not in ('source', 'base', 'two_planes'):
            prepared = self._comparison(self.result)
            if prepared.get('error') or 'basis_rows_in_source' not in prepared:
                self._set_message(prepared.get('error') or '请先完成第二步建基准及拟合。', error=True)
                return
        slot_titles = tuple(self._slot_title(i) for i in range(len(SLOTS)))

        def work(progress, cancelled):
            fits, errors, filters = [], [], []
            full = None
            files = None
            sampled = any(slot and slot['import_info'].get('sampled') for slot in (snapshots[1:2] if mode == 'alignment' else snapshots[:active_count]))
            if sampled:
                if mode not in ("source", "base", "alignment"):
                    raise ValueError("此基准模式需要全量槽位。")
                if not convert or use_filter:
                    raise ValueError('抽样矩阵请关闭扩展异常点剔除，并使用「转换测量面坐标系」。')
                job = dict(axis=0 if axis is None else axis, coordinate_mode=mode, origin_rule=origin_rule, origin_point=origin_point)
                inputs = list(zip('AB', snapshots))
                if mode == 'alignment':
                    inputs = inputs[1:]
                    job.update(basis=prepared['basis_rows_in_source'].tolist(),
                               origin_point=prepared['origin_mm_in_source'].tolist(),
                               alignment_features=dict(zip(prepared['assigned_axes'], prepared['axis_features'])))
                for label, slot in inputs:
                    if slot is None:
                        raise ValueError(f'请写入测面 {label}。')
                    job[label] = _matrix_spec(slot, cancelled)
                files = tempfile.TemporaryDirectory(prefix='surface-leveling-')
                full = run_leveling(job, Path(files.name), progress, cancelled)


            def check_cancel():
                if cancelled.is_set():
                    raise TaskCancelled()
            for index, slot in enumerate(snapshots):
                if cancelled.is_set():
                    raise TaskCancelled()
                fit = error = trace = None
                if index < active_count and slot is not None:
                    progress(15 + index * 25, f'处理{slot_titles[index]}')
                    try:
                        if use_filter:
                            fit, trace = fit_plane_with_outlier_rejection(slot['xyz'], check_cancel)
                            trace['rejected_point_indices'] = slot['point_indices'][trace['rejected_positions']]
                        else:
                            fit = fit_plane(slot['xyz'])
                    except (ValueError, np.linalg.LinAlgError) as exc:
                        error = str(exc)
                fits.append(fit)
                errors.append(error)
                filters.append(trace)
            if cancelled.is_set():
                raise TaskCancelled()
            common_frame = all(slot is not None for slot in snapshots[:2]) and (
                snapshots[0]['frame_id'] == snapshots[1]['frame_id'])
            converted = None
            if convert and fits[target] and (prepared or all(fits[:2])):
                common_frame = True
                if mode == 'two_planes':
                    frame = two_plane_frame(fits[0].normal, fits[1].normal, policy, **flips)
                    frame['origin_mm_in_source'] = (fits[0].centroid_mm + fits[1].centroid_mm) / 2
                    frame.update(normal_angles_in_frame(fits[target].normal, frame['basis_rows_in_source']))
                elif prepared:
                    frame = dict(prepared)
                    frame.update(normal_angles_in_frame(fits[target].normal, frame['basis_rows_in_source']))
                elif mode == 'source':
                    frame = dict(basis_rows_in_source=np.eye(3), origin_mm_in_source=np.zeros(3),
                                 measure_rx_ry_deg=(fits[1].rx_deg, fits[1].ry_deg))
                else:
                    frame = compare_in_base_frame(fits[0], fits[1], axis)
                frame['coordinate_mode'] = mode
                frame['origin_rule'] = origin_rule
                if origin_rule == 'centroid':
                    if fits[0] is None:
                        raise ValueError('请先写入并拟合 A 面，或选择其他原点。')
                    frame['origin_mm_in_source'] = fits[0].centroid_mm
                elif origin_point is not None:
                    frame['origin_mm_in_source'] = np.asarray(origin_point)
                if full:
                    frame.update(basis_rows_in_source=np.asarray(full['frame']['axes_in_machine']),
                                 origin_mm_in_source=np.asarray(full['frame']['origin_mm']),
                                 delta_rx_ry_deg=(full['rx_deg'], full['ry_deg']),
                                 measure_rx_ry_deg=(full['rx_deg'], full['ry_deg']))
                basis = frame['basis_rows_in_source']
                origin = frame['origin_mm_in_source']
                coords = [(slot['xyz'] - origin) @ basis.T if slot is not None else None for slot in snapshots[:active_count]]
                transformed_fits = []
                for fit, xyz in zip(fits, coords):
                    if fit is None:
                        transformed_fits.append(None)
                        continue
                    transformed_fits.append(replace(fit, normal=basis @ fit.normal,
                        centroid_mm=basis @ (fit.centroid_mm - origin),
                        tangent_basis=fit.tangent_basis @ basis.T,
                        xyz_bounds_mm=np.array([xyz.min(axis=0), xyz.max(axis=0)])))
                valid = filters[target]['retained_positions'] if filters[target] else slice(None)
                points = coords[target][valid]
                converted = dict(target=target, label='ABC'[target], frame_name=frame_name, coords=coords, fits=transformed_fits, frame=frame,
                                 maximum=points[points[:, 2].argmax()], minimum=points[points[:, 2].argmin()])
                if full:
                    converted.update(maximum=np.array(full['maximum']['xyz_mm']), minimum=np.array(full['minimum']['xyz_mm']),
                                     full=full, files=files)
            deltas = (None, None)
            if common_frame and all(fits[:2]):
                a, b = fits[:2]
                deltas = (angle_difference(b.rx_deg, a.rx_deg),
                          angle_difference(b.ry_deg, a.ry_deg))
            return dict(snapshots=snapshots, fits=tuple(fits), errors=tuple(errors),
                        converted=converted, deltas=deltas, common_frame=common_frame, filters=tuple(filters))

        def accept(result):
            if self.slots is snapshots:
                self.result = result
                count = self._active_slot_count()
                has_errors = any(result['errors'][:count])
                has_warnings = any(
                    self._relevant_slot_warnings(fit) for fit in result['fits'][:count])
                if has_errors:
                    self._set_message('部分槽位拟合失败，请查看质量提示。', error=True)
                elif has_warnings:
                    self._set_message('拟合已完成（含质量警告，请注意核查）。')
                    self.host.status('通用三维拟合已完成（含质量警告）。')
                else:
                    self._set_message('拟合已完成。')
                    self.host.status('通用三维拟合已完成。')
                self.render()
                self.host.refresh_module_chrome()

        self.host.run_task('通用三维拟合', work, accept,
                           on_error=lambda text: self._set_message(str(text), error=True),
                           on_cancel=lambda: self._set_message('拟合已取消。'))

    def render(self, *, preserve_projection_limits=False):
        result = self.result
        fits = result['fits'] if result else (None, None, None)
        for values, fit in zip(self.values, fits):
            texts = ('—',) * len(METRICS)
            if fit is not None:
                texts = (
                    ',  '.join(f'{value:.6f}' for value in fit.normal),
                    f'{fit.offset_mm:.7g}', _angle(fit.rx_deg, fit.sensitive_angles[0]),
                    _angle(fit.ry_deg, fit.sensitive_angles[1]),
                    f'{len(fit.signed_distances_mm):,}', f'{fit.rms_mm * 1000:.3f}',
                    f'{fit.max_abs_mm * 1000:.3f}',
                )
            for label, text in zip(values, texts):
                label.setText(text)

        notes = []
        if result:
            count = self._active_slot_count()
            for index in range(count):
                title = self._slot_title(index)
                fit, error, trace = fits[index], result['errors'][index], result['filters'][index]
                if error:
                    notes.append(f'{title}拟合失败 · {error}')
                elif fit and fit.warnings:
                    notes.append(f'{title} · ' + ' '.join(fit.warnings))
                if trace:
                    rejected = trace['rejected_point_indices']
                    if trace['note']:
                        notes.append(f"{title} · {trace['note']}")
                    else:
                        before_rx, before_ry = trace['original_rx_ry_deg']
                        notes.append(
                            f"{title} · 保留 {len(fit.signed_distances_mm):,} 点，剔除 {len(rejected):,} 点。"
                            f"原 Rx／Ry {_angle(before_rx)}°／{_angle(before_ry)}°，"
                            f"原 RMS {trace['original_rms_mm'] * 1000:.3f} µm。")
                        if len(rejected):
                            shown = '、'.join(f'#{idx}' for idx in rejected[:20])
                            notes.append(f"剔除点号 {shown}" + ('… 完整列表见 JSON' if len(rejected) > 20 else ''))
        self.quality.setText('\n'.join(notes))
        self.quality.setVisible(bool(notes))
        self._render_comparison()
        self._plot(preserve_projection_limits=preserve_projection_limits)
        self._update_inspector()

    def _select_step(self, step):
        self.inspector.setCurrentIndex(step)
        self.convert_button.setVisible(step == 3)
        if step == 3:
            mode = self.coordinate_frame.currentData()
            definition = {'source': '轴方向沿用机器轴。',
                          'base': 'Z′ 沿 A 法向，X′ 取参考轴在 A 面内的投影。高度取 Z′。'}
            self.conversion_definition.setText(self.coordinate_frame.currentText() + '\n\n' +
                '原点：' + self.origin_choice.currentText() + '。' + definition.get(mode, '沿用第二步定义的坐标轴。') + (' 测量面 C。' if mode == 'two_planes' else ' 测量面 B。'))
            self.convert_button.setText('转换测量面坐标系 · ' + self.coordinate_frame.currentText())
        if self.result:
            self.render()
        self.result_strip.setVisible(step == 2)
        if step != 1:
            self._picking_points = False
            self.pick_points_button.setText('在投影中指定三个点')
        if (step == 1 and self.coordinate_frame.currentData() in ('points', 'two_planes')
                and not 1 <= self.view_choice.currentIndex() <= 3):
            self.view_choice.setCurrentIndex(1)
        elif step == 2:
            self.view_choice.setCurrentIndex(0)

    def _update_inspector(self):
        self._update_center_summary()
        count = self._active_slot_count()
        index = max(0, min(self.inspect_slot.currentIndex(), count - 1))
        slot = self.slots[index]
        fit = self.result['fits'][index] if self.result else None
        error = self.result['errors'][index] if self.result else None
        note = '在左侧写入测点，再执行拟合。'
        if error:
            note = f'拟合失败：{error}'
        elif fit is not None:
            retained_count = len(fit.signed_distances_mm)
            trace = self.result['filters'][index]
            note = (f'输入 {len(slot["xyz"]):,} 点 · 保留 {retained_count:,} 点\n'
                    f'RMS {fit.rms_mm * 1000:.3f} µm\n最大偏差 {fit.max_abs_mm * 1000:.3f} µm')
            if trace and trace['note']:
                note += '\n' + trace['note']
            elif trace:
                note += f"\n剔除前 RMS {trace['original_rms_mm'] * 1000:.3f} µm"
            warnings = self._relevant_slot_warnings(fit)
            if warnings:
                note += '\n⚠ ' + ' '.join(warnings)
        elif slot is not None:
            note = f'已写入 {len(slot["xyz"]):,} 点，请执行拟合。'
        self.feature_quality.setText(note)
        self.residual_button.setEnabled(fit is not None)
        self.basis_preview.setText(self.comparison_detail.text())
        point_slot = self._basis_point_slot()
        self.pick_points_button.setVisible(point_slot is not None and len(point_slot['xyz']) == 3)
        quality = []
        if self.result:
            for i in range(count):
                name = self._slot_title(i)
                face = self.result['fits'][i]
                err = self.result['errors'][i]
                if err:
                    quality.append(f'{name} · 失败：{err}')
                elif face:
                    line = f'{name} · RMS {face.rms_mm * 1000:.3f} µm · 最大 {face.max_abs_mm * 1000:.3f} µm'
                    warnings = self._relevant_slot_warnings(face)
                    if warnings:
                        line += '\n  ⚠ ' + ' '.join(warnings)
                    quality.append(line)
                elif self.slots[i] is not None:
                    quality.append(f'{name} · 已写入但尚未拟合，请重新点击「拟合并比较」。')
        self.result_quality.setText('\n'.join(quality) or '拟合后查看各测面的残差质量。')
        if self.view_choice.currentIndex() == 4:
            self._draw_residual()
            self.canvas.draw_idle()

    def _basis_point_slot(self):
        mode = self.coordinate_frame.currentData()
        if mode == 'points':
            return self.slots[0]
        if mode == 'two_planes':
            return self.slots[2]
        return None

    def _start_point_pick(self):
        self._picking_points = not self._picking_points
        self._picked_points = []
        self.pick_points_button.setText('点选底边起点（再按此处取消）' if self._picking_points
                                        else '在投影中指定三个点')
        if self._picking_points and not 1 <= self.view_choice.currentIndex() <= 3:
            self.view_choice.setCurrentIndex(1)

    def _pick_point(self, event):
        view = self.view_choice.currentIndex()
        if not self._picking_points or not 1 <= view <= 3 or event.button != 1:
            return
        slot = self._basis_point_slot()
        if slot is None or len(slot['xyz']) != 3 or event.inaxes is not self.projections[view - 1]:
            return
        columns = ((0, 1), (0, 2), (1, 2))[view - 1]
        positions = event.inaxes.transData.transform(slot['xyz'][:, columns])
        distances = np.linalg.norm(positions - (event.x, event.y), axis=1)
        eligible = [i for i, distance in enumerate(distances) if distance <= 14]
        if len(eligible) != 1 or eligible[0] in self._picked_points:
            self.basis_preview.setText('请选择一个尚未分配、可辨认的点。点重叠时可切换投影。')
            return
        self._picked_points.append(eligible[0])
        if len(self._picked_points) == 3:
            order = tuple(self._picked_points)
            self._picking_points = False
            self.pick_points_button.setText('在投影中指定三个点')
            for i in range(self.point_order.count()):
                if self.point_order.itemData(i) == order:
                    self.point_order.setCurrentIndex(i)
                    break
        else:
            role = ('', '底边终点', '顶点')[len(self._picked_points)]
            self.pick_points_button.setText(f'点选{role}（再按此处取消）')
            ids = slot['point_indices'][self._picked_points]
            self.basis_preview.setText('已选 ' + ' → '.join(f'#{point}' for point in ids))

    def _draw_residual(self):
        axes = self.residual_axes
        axes.clear()
        count = self._active_slot_count()
        index = max(0, min(self.inspect_slot.currentIndex(), count - 1))
        fit = self.result['fits'][index] if self.result else None
        if fit is None:
            self._home_limits.pop(axes, None)
            error = self.result['errors'][index] if self.result else None
            axes.text(.5, .5, f'拟合失败：{error}' if error else '选择已拟合的测面',
                      transform=axes.transAxes, ha='center', va='center')
            return
        xyz = self.slots[index]['xyz']
        trace = self.result['filters'][index]
        retained = trace['retained_positions'] if trace else np.arange(len(xyz))
        rejected = trace['rejected_positions'] if trace else ()
        centered = xyz - fit.centroid_mm
        plane = centered @ fit.tangent_basis.T
        dist = centered @ fit.normal * 1000
        shown = retained[np.linspace(0, len(retained) - 1, min(len(retained), 3500), dtype=int)]
        size = 10 + 25 * np.minimum(np.abs(dist[shown]) / max(fit.rms_mm * 1000, 1e-6), 4) / 4
        axes.scatter(*plane[shown].T, s=size, c=np.where(dist[shown] < 0, '#287abd', '#279260'))
        if len(rejected):
            rej_pick = rejected[np.linspace(0, len(rejected) - 1, min(len(rejected), 3500), dtype=int)]
            axes.scatter(*plane[rej_pick].T, s=28, marker='x', color='#aa3928')
        axes.set(xlabel='面内 U (mm)', ylabel='面内 V (mm)', aspect='equal')
        axes.set_title('蓝 −    绿 +    × 剔除点', loc='left', fontsize=10)
        axes.grid(True, alpha=.2)
        self._home_limits[axes] = (axes.get_xlim(), axes.get_ylim())

    def _refresh_point_orders(self):
        self._picking_points = False
        self.pick_points_button.setText('在投影中指定三个点')
        self.point_order.blockSignals(True)
        self.point_order.clear()
        self.point_order.addItem('请选择三个点的顺序', None)
        index = 2 if self.coordinate_frame.currentData() == 'two_planes' else 0
        slot = self.slots[index]
        selected = self.point_orders.get(index)
        if slot is not None and len(slot['xyz']) == 3:
            ids = slot['point_indices']
            for order in POINT_ORDERS:
                self.point_order.addItem(' / '.join(f'#{ids[i]}' for i in order), order)
                if order == selected:
                    self.point_order.setCurrentIndex(self.point_order.count() - 1)
        self.point_order.blockSignals(False)

    def _change_point_order(self):
        index = 2 if self.coordinate_frame.currentData() == 'two_planes' else 0
        self.point_orders[index] = self.point_order.currentData()
        self._change_frame(preserve_projection_limits=True)

    def _change_frame_options(self):
        self.origin_row.setVisible(self.origin_choice.currentData() == "custom")
        self._change_frame(preserve_projection_limits=True)

    def _select_frame(self):
        self._refresh_point_orders()
        self._change_frame()

    def _change_frame(self, *, preserve_projection_limits=False):
        mode = self.coordinate_frame.currentData()
        if self.result:
            self.result['converted'] = None
        self.align_box.setVisible(mode == 'alignment')
        use_third = mode == 'two_planes'
        self.slot_groups[0].setVisible(mode != 'sphere_centers')
        self.table_headers[0].setVisible(mode != 'sphere_centers')
        for label in self.values[0]:
            label.setVisible(mode != 'sphere_centers')
        self.slot_groups[0].setTitle({
            'points': '基准 A · 三个定位点', 'two_planes': '基准面 A · X′ 参考',
        }.get(mode, SLOTS[0]))
        self.slot_groups[1].setTitle('基准面 B · Y′ 参考' if use_third else SLOTS[1])
        self.slot_groups[2].setVisible(use_third)
        for header, group in zip(self.table_headers, self.slot_groups):
            header.setText(group.title())
        self.table_headers[2].setVisible(use_third)
        for label in self.values[2]:
            label.setVisible(use_third)
        self._sync_inspect_slot()
        self._refresh_slots()
        self.render(preserve_projection_limits=preserve_projection_limits)

    def _origin_settings(self):
        key = self.origin_choice.currentData()
        if key.startswith('feature:'):
            return key, self.features[key[8:]].point.tolist()
        if key == 'machine':
            return key, [0., 0., 0.]
        if key == 'custom':
            return key, [c.value() for c in self.origin_inputs]
        if key.startswith('center_'):
            center = self.centers.get(int(key.split('_')[1]))
            return key, np.asarray(center['fit']['center_mm']).tolist() if center else None
        return key, None

    def _comparison(self, result):
        frame = self._axis_comparison(result)
        key, point = self._origin_settings()
        if key == 'centroid' and result and result['fits'][0]:
            point = result['fits'][0].centroid_mm
        if key != 'default' and point is None:
            frame.update(error='请先拟合所选原点特征。', ready=False)
        elif point is not None:
            frame['origin_mm_in_source'] = np.asarray(point)
        frame['origin_rule'] = key
        return frame

    def _axis_comparison(self, result):
        mode = self.coordinate_frame.currentData()
        axis = self.reference_axis.currentData()
        comparison = {
            'frame': mode,
            'requested_reference_axis': ('auto' if axis is None else 'XYZ'[axis]) if mode == 'base' else None,
            'delta_rx_ry_deg': (None, None),
            'sensitive_angles': (False, False),
            'warnings': (),
            'error': None,
            'ready': False,
        }
        a, b, c = result['fits'] if result else (None, None, None)
        if a and b and result['common_frame'] and mode != 'sphere_centers':
            angle = plane_angle_deg(a.normal, b.normal)
            comparison['ab_plane_angle_deg'] = angle
            comparison['ab_perpendicularity_error_deg'] = 90 - angle
        if mode == 'alignment':
            sources = [c.currentData() for c in self.direction_sources]
            axes = [c.currentText() for c in self.axis_choices]
            try:
                vectors = [self.features[n].direction if isinstance(n, str) else np.eye(3)[n] for n in sources]
                comparison.update(basis_rows_in_source=alignment(*vectors, *axes),
                                  origin_mm_in_source=np.zeros(3),
                                  axis_features=[c.currentText() for c in self.direction_sources],
                                  assigned_axes=axes)
                if b:
                    self._apply_frame_angles(comparison, b)
            except ValueError as exc:
                comparison['error'] = str(exc)
            return comparison
        if mode in ('sphere_centers', 'hole_centers'):
            indices = range(3) if mode == 'sphere_centers' else range(3, 5)
            records = [self.centers.get(i) for i in indices]
            if not all(records):
                comparison['error'] = '请先在「测量特征」中拟合并写入该基准所需的中心。'
                return comparison
            frame_id = records[0]['snapshot']['frame_id']
            required_slots = self.slots[1:2] if mode == 'sphere_centers' else self.slots[:2]
            if any(record['snapshot']['frame_id'] != frame_id for record in records) or any(
                    slot is not None and slot['frame_id'] != frame_id for slot in required_slots):
                comparison['error'] = '中心和参与比较的测面必须来自同一次 XYZ 列映射。'
                return comparison
            xyz = np.stack([record['fit']['center_mm'] for record in records])
            comparison['center_roles'] = [CENTER_ROLES[i] for i in indices]
            try:
                if mode == 'sphere_centers':
                    comparison.update(three_point_frame(xyz), ordered_points_mm=xyz)
                elif a is not None:
                    comparison.update(center_direction_frame(a, *xyz, self.hole_axis.currentData()),
                                      direction_points_mm=xyz)
                else:
                    comparison['error'] = '请写入并拟合基准面 A。'
                if b is not None and 'basis_rows_in_source' in comparison:
                    self._apply_frame_angles(comparison, b)
            except ValueError as exc:
                comparison['error'] = str(exc)
            return comparison
        if mode == 'points':
            slot, measure = self.slots[:2]
            order = self.point_order.currentData()
            if slot is None or len(slot['xyz']) != 3 or order is None:
                comparison['error'] = '将恰好三个定位点写入 A，再按图中点号依次选择左底点、右底点、顶点。'
                return comparison
            indices = list(order)
            xyz = slot['xyz'][indices]
            comparison.update(ordered_points_mm=xyz, ordered_point_indices=slot['point_indices'][indices])
            try:
                comparison.update(three_point_frame(xyz))
            except ValueError as exc:
                comparison['error'] = str(exc)
                return comparison
            if measure is not None and measure['frame_id'] != slot['frame_id']:
                comparison['error'] = '定位点与测量面 B 必须来自同一次列映射。'
            elif b and result['common_frame']:
                self._apply_frame_angles(comparison, b)
            return comparison
        if not (a and b and result['common_frame']):
            return comparison
        try:
            if mode == 'two_planes':
                policy = self.frame_policy.currentData()
                comparison['axis_policy'] = policy
                comparison.update(two_plane_frame(
                    a.normal, b.normal, policy,
                    flip_first=self.flip_first.isChecked(),
                    flip_second=self.flip_second.isChecked()))
                comparison['origin_mm_in_source'] = (a.centroid_mm + b.centroid_mm) / 2.0
                slot = self.slots[2]
                if slot is not None and slot['frame_id'] != self.slots[0]['frame_id'] and not result.get('converted'):
                    comparison['error'] = '三个槽必须来自同一次列映射。'
                elif c:
                    self._apply_frame_angles(comparison, c)
                    order = self.point_order.currentData()
                    if len(slot['xyz']) == 3 and order is not None:
                        ids = list(order)
                        try:
                            target = three_point_frame(slot['xyz'][ids])
                        except ValueError as exc:
                            comparison['warnings'].append(str(exc))
                        else:
                            matrix, angle = frame_rotation(comparison['basis_rows_in_source'],
                                                           target['basis_rows_in_source'])
                            comparison['target_point_frame'] = {
                                **target, 'ordered_point_indices': slot['point_indices'][ids],
                                'ordered_points_mm': slot['xyz'][ids],
                            }
                            comparison['target_axes_in_reference'] = matrix
                            comparison['frame_rotation_deg'] = angle
                            comparison['warnings'].extend(target['warnings'])
            elif mode == 'base':
                comparison.update(result['converted']['frame'] if result.get('converted') else compare_in_base_frame(a, b, axis), ready=True)
            else:
                comparison.update(
                    delta_rx_ry_deg=result['deltas'],
                    sensitive_angles=tuple(a.sensitive_angles[i] or b.sensitive_angles[i]
                                           for i in range(2)), ready=True)
        except ValueError as exc:
            comparison['error'] = str(exc)
        return comparison

    @staticmethod
    def _apply_frame_angles(comparison, fit):
        angles = normal_angles_in_frame(fit.normal, comparison['basis_rows_in_source'])
        angles['warnings'] = [*comparison['warnings'], *angles['warnings']]
        comparison.update(angles, ready=True)

    def _relevant_slot_warnings(self, fit):
        if fit is None or not fit.warnings:
            return ()
        if self.coordinate_frame.currentData() == 'source':
            return fit.warnings
        return tuple(w for w in fit.warnings if not _is_source_angle_warning(w))

    def _active_fit_alerts(self, result):
        if not result:
            return [], []
        count = self._active_slot_count()
        errors, warnings = [], []
        for index in range(count):
            title = self._slot_title(index)
            err = result['errors'][index]
            fit = result['fits'][index]
            if err:
                errors.append(f'{title}拟合失败：{err}')
            else:
                relevant = self._relevant_slot_warnings(fit)
                if relevant:
                    warnings.append(f'{title}：' + ' '.join(relevant))
        return errors, warnings

    def _render_comparison(self):
        result = self.result
        comparison = self._comparison(result)
        mode = comparison['frame']
        point_slot = self.slots[2] if mode == 'two_planes' else self.slots[0]
        ordered_target = mode == 'two_planes' and point_slot is not None and len(point_slot['xyz']) == 3
        for visible, widgets in (
                (mode == 'hole_centers', (self.hole_axis_label, self.hole_axis)),
                (mode == 'base', (self.reference_label, self.reference_axis)),
                (mode == 'points' or ordered_target, (self.point_order_label, self.point_order)),
                (mode == 'two_planes', (self.frame_policy_label, self.frame_policy,
                                        self.flip_first, self.flip_second))):
            for widget in widgets:
                widget.setVisible(visible)
        for label, axis in zip(self.delta_titles, 'xy'):
            label.setText(f'{"R" if mode in ("points", "two_planes", "sphere_centers", "hole_centers", "alignment") else "ΔR"}{axis} (°)')
        angle = comparison.get('ab_plane_angle_deg')
        if angle is None:
            feature = ''
        elif mode == 'two_planes':
            feature = f'A／B 面夹角 {angle:.4f}° · 偏离直角 {90 - angle:.4f}°'
        else:
            feature = f'A／B 面夹角 {angle:.4f}°'
        if 'total_tilt_deg' in comparison:
            feature += f" · 总倾角 {comparison['total_tilt_deg']:.4f}°"
        if 'frame_rotation_deg' in comparison:
            feature += f" · C 三点坐标系相对基准的旋转角 {comparison['frame_rotation_deg']:.4f}°"
        if (mode == 'points' or ordered_target) and point_slot is not None and len(point_slot['xyz']) == 3:
            coordinates = 'XYZ (mm) · ' + ' / '.join(
                f"#{index} ({', '.join(f'{value:.6g}' for value in point)})"
                for index, point in zip(point_slot['point_indices'], point_slot['xyz']))
            feature = '\n'.join(filter(None, (feature.lstrip(' ·'), coordinates)))
        self.feature_note.setText(feature)
        self.feature_note.setVisible(bool(feature))
        basis = comparison.get('basis_rows_in_source')
        axes_text = '' if basis is None or mode != 'two_planes' else '源坐标中的基准轴 · ' + '   '.join(
            f"{axis}′ ({', '.join(f'{value + 0.:.4f}' for value in vector)})"
            for axis, vector in zip('XYZ', basis))
        self.basis_note.setText(axes_text)
        self.basis_note.setVisible(bool(axes_text))
        if comparison['error']:
            note = comparison['error']
        elif mode not in ('alignment', 'sphere_centers') and result and all(result['snapshots'][:2]) and not result['common_frame']:
            note = 'A、B 来自不同的列映射。请从同一次映射重写。'
        elif mode == 'alignment':
            note = '各特征采用同一机器坐标系。主轴与面内方向建立右手坐标系，测量面 B 的 Rx、Ry 在该坐标系中计算。'
        elif mode == 'sphere_centers':
            note = '三个拟合球心建立右手基准，读取 B 相对基准面的 Rx、Ry。'
        elif mode == 'hole_centers':
            note = 'A 面法向定 Z′，孔起点至终点的面内投影定所选正轴，读取 B 的倾角。'
        elif mode == 'points':
            note = '底边中点为原点 · 红 X′、绿 Y′、蓝 Z′。拟合测量面 B 后，读取其相对 X′Y′ 的倾角。'
        elif mode == 'two_planes':
            note = '用 A、B 的约定法向定 X′、Y′（必要时可反转法向）。拟合测量面 C 后，读取其相对 X′Y′ 的倾角。'
        elif not comparison['ready']:
            note = 'Δ 需要两份成功拟合的测面。'
        elif mode == 'base':
            reference = comparison['resolved_reference_axis']
            note = (f'A 面坐标系 · X′ 取原 +{reference} 轴在 A 面内的投影，Z′ 沿 A 法向。'
                    'A 的 Rx、Ry 均为 0°，上方 Δ 为 B 在此坐标系中的投影倾角。')
        else:
            note = '原坐标系 · 测量面 B 相对基准面 A · 最短有符号差（180° 周期）'
        if comparison['warnings']:
            note += ' ' + ' '.join(comparison['warnings'])
        self.comparison_detail.setText(note)

        slot_errors, slot_warnings = self._active_fit_alerts(result)
        status_is_error = False
        if comparison['error']:
            status = comparison['error']
            status_is_error = True
        elif slot_errors:
            status = '；'.join(slot_errors)
            status_is_error = True
        elif (mode not in ('alignment', 'sphere_centers') and result and all(result['snapshots'][:2])
              and not result['common_frame']):
            status = 'A、B 来自不同的列映射。'
            status_is_error = True
        elif (mode == 'two_planes' and result and self.slots[2] is not None
              and result['fits'][2] is None and result['errors'][2] is None):
            status = '已切换至两面定基准，请点击「拟合并比较」拟合测量面 C。'
        elif comparison['warnings']:
            status = '⚠ ' + ' '.join(comparison['warnings'])
        elif slot_warnings:
            status = '⚠ ' + '；'.join(slot_warnings)
        elif mode == 'points' and not comparison['ready']:
            status = '选择点号时可切换 XY／XZ／YZ 投影。'
        elif result and any(trace is not None for trace in result['filters'][:self._active_slot_count()]):
            count = self._active_slot_count()
            removed = sum(len(trace['rejected_positions']) for trace in result['filters'][:count] if trace)
            status = (f'异常点剔除 {removed:,} 点 · × 标示剔除点，详见结果与说明。' if removed
                      else '已启用异常点筛查：未剔除异常点。')
        else:
            status = ''
        self.comparison_note.setText(status)
        self.comparison_note.setStyleSheet('color: #b42318; font-weight: 500;' if status_is_error else '')
        self.comparison_note.setVisible(bool(status))
        dihedral = comparison.get('total_tilt_deg') if mode in ('points', 'two_planes', 'sphere_centers', 'hole_centers') else angle
        self.dihedral_value.setText('—' if dihedral is None else f'{dihedral:.3f}')
        self.dihedral_value.setToolTip('C 与基准 X′Y′ 的夹角' if mode == 'two_planes' else
                                        'B 与三点基准 X′Y′ 的夹角' if mode in ('points', 'sphere_centers', 'hole_centers') else 'A 与 B 的夹角')
        self.ab_angle_value.setText('—' if angle is None else f'{angle:.3f}')
        self.ab_angle_value.parentWidget().setVisible(mode == 'two_planes')
        for label, delta, sensitive in zip(self.delta_values, comparison['delta_rx_ry_deg'],
                                           comparison['sensitive_angles']):
            label.setToolTip('')
            if comparison['ready'] and not comparison['error']:
                label.setText(_angle(delta, sensitive))
                if delta is None:
                    label.setToolTip('相关法向分量在数值容差内均为零。')
            else:
                label.setText('—')
        self.copy_summary_button.setEnabled(
            self.result is not None or 'basis_rows_in_source' in comparison)

    def _arrow_stroke_color(self):
        return '#19191b' if _is_dark_theme() else '#ecedf1'

    def _sync_arrow_strokes(self):
        stroke = self._arrow_stroke_color()
        for artist, width in self._stroked_quivers:
            artist.set_path_effects([withStroke(linewidth=width, foreground=stroke)])
        if self._stroked_quivers and self.canvas.isVisible():
            self.canvas.draw_idle()

    def _plot(self, *, preserve_projection_limits=False):
        saved_proj_limits = {}
        if preserve_projection_limits:
            for proj in self.projections:
                home = self._home_limits.get(proj)
                if home is not None:
                    cur = (proj.get_xlim(), proj.get_ylim())
                    if not (np.allclose(cur[0], home[0]) and np.allclose(cur[1], home[1])):
                        saved_proj_limits[proj] = cur

        comparison = self._comparison(self.result)
        point_frame = comparison.get('target_point_frame', comparison)
        points = point_frame.get('ordered_points_mm') if 'basis_rows_in_source' in point_frame else None
        mode = comparison['frame']
        point_slot = self.slots[0] if mode == 'points' else self.slots[2] if mode == 'two_planes' else None
        candidates = point_slot is not None and len(point_slot['xyz']) == 3
        active_count = self._active_slot_count()
        active_fits = self.result['fits'][:active_count] if self.result else ()
        show_features = self.features and (self.workflow.currentIndex() == 0 or
                                           (mode == 'alignment' and self.workflow.currentIndex() == 1))
        if not any(active_fits) and not candidates and points is None and not show_features:
            self._stroked_quivers = []
            self.scene_note.setText('拟合后的点集、平面及法向量将在此显示')
            self.scene.setCurrentWidget(self.scene_note)
            return
        if (mode not in ('alignment', 'sphere_centers') and self.result and all(self.result['fits'][:2])
                and not self.result['common_frame'] and not candidates):
            self._stroked_quivers = []
            self.scene_note.setText('共同坐标图需要同一次映射的两份快照')
            self.scene.setCurrentWidget(self.scene_note)
            return
        ax = self.axes
        ax.clear()
        self._stroked_quivers = []
        self._home_limits.clear()
        for projection in self.projections:
            projection.clear()
        self.scene.setCurrentWidget(self.canvas)
        converted = self.result.get('converted') if self.result and self.workflow.currentIndex() == 3 else None
        ax.set_proj_type('ortho')
        ax.set_xlabel('X (mm)')
        ax.set_ylabel('Y (mm)')
        ax.set_zlabel('Z (mm)')
        ax.tick_params(labelsize=8)
        result_fits = self.result['fits'] if self.result else ()
        if candidates:
            result_fits = tuple(
                fit if slot is not None and slot['frame_id'] == point_slot['frame_id'] else None
                for slot, fit in zip(self.slots, result_fits))
        rows = [(title, color, slot, fit) for title, color, slot, fit in
                zip(SLOTS[:active_count], COLORS, self.slots, result_fits) if fit is not None
                and (mode != 'sphere_centers' or (title == SLOTS[1] and not comparison['error']))
                and (title != SLOTS[2] or comparison['error'] is None)]
        if converted:
            rows = [(title, color, {**slot, 'xyz': converted['coords'][SLOTS.index(title)]},
                     converted['fits'][SLOTS.index(title)]) for title, color, slot, _ in rows]
            candidates = False
            points = None
            ax.set(xlabel='X′ (mm)', ylabel='Y′ (mm)', zlabel='Z′ (mm)')
            for key, marker in [('maximum', '^'), ('minimum', 'v')]:
                ax.scatter(*converted[key], marker=marker, color='black', s=55)
            self.comparison_note.setText(self.coordinate_frame.currentText() + f" · {converted['label']} 最高点 / 最低点 (mm)：" +
                ' / '.join(np.array2string(converted[k], precision=7) for k in ('maximum', 'minimum')))
            rx, ry = converted['frame']['measure_rx_ry_deg']
            self.comparison_note.setText(self.comparison_note.text() + f'   {converted["label"]} Rx { _angle(rx)}°   Ry {_angle(ry)}°')
            self.comparison_note.show()
        extents = []
        samples = []
        point_annotations = []
        stroke_color = self._arrow_stroke_color()
        if candidates:
            candidate_xyz = point_slot['xyz']
            ax.scatter(*candidate_xyz.T, s=26, color='#287abd', depthshade=False, zorder=6)
            order = self.point_order.currentData()
            roles = dict(zip(order, 'ABC')) if order is not None else {}
            for i, (index, point) in enumerate(zip(point_slot['point_indices'], candidate_xyz)):
                label = f'#{index}'
                if i in roles:
                    label += f' · {roles[i]}'
                ax.text(*point, label, fontsize=10, fontweight='bold', zorder=7)
                point_annotations.append((point, label))
            extents.extend(candidate_xyz)
        if points is not None:
            extents.extend(points)
            if mode == 'sphere_centers':
                for point, role in zip(points, ('底边起点', '底边终点', '顶点')):
                    point_annotations.append((point, role))
                    ax.text(*point, role, fontsize=9)
            triangle = points[[0, 1, 2, 0]]
            ax.plot(*triangle.T, color='#64748b')
            origin = point_frame['origin_mm_in_source']
            size = np.linalg.norm(points[1] - points[0]) * .45
            for name, color, direction in zip(('X′', 'Y′', 'Z′'),
                                                ('#dd4242', '#279260', '#287abd'),
                                                point_frame['basis_rows_in_source']):
                arrow = direction * size
                ax.quiver(*origin, *arrow, color=color)
                if mode in ('points', 'sphere_centers'):
                    ax.text(*(origin + arrow), name, color=color)
                extents.append(origin + arrow)
        direction_points = comparison.get('direction_points_mm')
        if direction_points is not None:
            ax.plot(*direction_points.T, color='#64748b', marker='o')
            extents.extend(direction_points)
            origin = comparison['origin_mm_in_source']
            size = np.linalg.norm(direction_points[1] - direction_points[0]) * .45
            for name, color, axis in zip('XYZ', ('#dd4242', '#279260', '#287abd'),
                                         comparison['basis_rows_in_source']):
                arrow = axis * size
                ax.quiver(*origin, *arrow, color=color)
                ax.text(*(origin + arrow), name + '′', color=color)
                extents.append(origin + arrow)
        if show_features:
            for index, (name, feature) in enumerate(self.features.items()):
                color = COLORS[index % len(COLORS)]
                cloud = feature.preview if feature.preview is not None else feature.point[None, :]
                ax.scatter(*cloud.T, s=5, color=color, depthshade=False)
                ax.text(*feature.point, name, color=color)
                samples.append((cloud, color, name))
                extents.extend((cloud.min(axis=0), cloud.max(axis=0)))
                if feature.direction is not None:
                    size = max(np.ptp(cloud, axis=0).max() * .3, .1)
                    tip = size * feature.direction
                    ax.quiver(*feature.point, *tip, color=color)
                    extents.append(feature.point + tip)
        if not rows and not extents:
            self.scene_note.setText('拟合后的点集、平面及法向量将在此显示')
            self.scene.setCurrentWidget(self.scene_note)
            return
        rejected_samples = []
        for title, color, slot, fit in rows:
            xyz = slot['xyz']
            trace = self.result['filters']['ABC'.index(title[-1])]
            retained = xyz
            if trace and len(trace['rejected_positions']):
                rejected = xyz[trace['rejected_positions']]
                outliers = rejected[np.linspace(0, len(rejected) - 1, min(len(rejected), 3500), dtype=int)]
                rejected_samples.append((outliers, color))
                ax.scatter(*outliers.T, s=20, marker='x', color=color, depthshade=False, zorder=5)
                extents.extend((rejected.min(axis=0), rejected.max(axis=0)))
                retained = xyz[trace['retained_positions']]
            sample = retained[np.linspace(0, len(retained) - 1, min(len(retained), 3500), dtype=int)]
            samples.append((sample, color, title[-1]))
            ax.scatter(*sample.T, s=4, color=color, depthshade=False, label=title[-1], zorder=3)
            lo, hi = fit.tangent_bounds_mm
            uv = np.array([[lo[0], lo[1]], [lo[0], hi[1]], [hi[0], lo[1]], [hi[0], hi[1]]])
            patch = fit.centroid_mm + uv @ fit.tangent_basis
            ax.plot_surface(*patch.T.reshape(3, 2, 2), color=color, alpha=.24, shade=False, zorder=2)
            arrow = fit.normal * (max(hi - lo) * .35)
            vectors = ax.quiver(*fit.centroid_mm, *arrow, color=color, linewidth=2.3,
                                arrow_length_ratio=.26, zorder=5)
            vectors.set_path_effects([withStroke(linewidth=3.5, foreground=stroke_color)])
            self._stroked_quivers.append((vectors, 3.5))
            extents.extend((*fit.xyz_bounds_mm, *patch, fit.centroid_mm + arrow))
        if (not converted and mode in ('two_planes', 'base', 'alignment') and 'basis_rows_in_source' in comparison
                and 'origin_mm_in_source' in comparison and extents):
            span_lo, span_hi = np.min(extents, axis=0), np.max(extents, axis=0)
            axis_len = max(float(np.max(span_hi - span_lo)) * .22, 1e-4)
            basis_origin = np.asarray(comparison['origin_mm_in_source'], dtype=float)
            for name, color, direction in zip(('X′', 'Y′', 'Z′'),
                                                ('#dd4242', '#279260', '#287abd'),
                                                comparison['basis_rows_in_source']):
                vec = np.asarray(direction, dtype=float) * axis_len
                triad = ax.quiver(*basis_origin, *vec, color=color, linewidth=2.2,
                                  arrow_length_ratio=.25, zorder=6)
                triad.set_path_effects([withStroke(linewidth=3.2, foreground=stroke_color)])
                self._stroked_quivers.append((triad, 3.2))
                ax.text(*(basis_origin + vec * 1.08), name, color=color, fontsize=9,
                        fontweight='bold', zorder=7)
                extents.append(basis_origin + vec * 1.08)
        lo, hi = np.min(extents, axis=0), np.max(extents, axis=0)
        center = (lo + hi) / 2
        radius = max(float(np.max(hi - lo)) * .58, 1e-6)
        ax.set(xlim=(center[0] - radius, center[0] + radius),
               ylim=(center[1] - radius, center[1] + radius),
               zlim=(center[2] - radius, center[2] + radius))
        ax.set_box_aspect((1, 1, 1), zoom=self._zoom_3d)
        if rows:
            ax.legend(loc='upper left')
        for projection, (i, j) in zip(self.projections, ((0, 1), (0, 2), (1, 2))):
            for sample, color, label in samples:
                projection.scatter(sample[:, i], sample[:, j], s=6, color=color, label=label)
            for outliers, color in rejected_samples:
                projection.scatter(outliers[:, i], outliers[:, j], s=20, marker='x', color=color)
            if candidates:
                projection.scatter(candidate_xyz[:, i], candidate_xyz[:, j], s=26, color='#287abd', zorder=6)
                for point, label in point_annotations:
                    projection.annotate(label, (point[i], point[j]), xytext=(5, 5),
                                        textcoords='offset points')
            elif mode == 'sphere_centers' and points is not None:
                projection.scatter(points[:, i], points[:, j], s=26, color='#287abd')
                for point, label in point_annotations:
                    projection.annotate(label, (point[i], point[j]), xytext=(5, 5),
                                        textcoords='offset points')
            if direction_points is not None:
                projection.plot(direction_points[:, i], direction_points[:, j],
                                color='#64748b', marker='o')
            projection.set(xlabel=f'{"XYZ"[i]} (mm)', ylabel=f'{"XYZ"[j]} (mm)', aspect='equal')
            projection.grid(True, alpha=.22)
            projection.margins(.14)
            if rows:
                projection.legend(loc='upper left')
            self._home_limits[projection] = (projection.get_xlim(), projection.get_ylim())
            if projection in saved_proj_limits:
                projection.set_xlim(saved_proj_limits[projection][0])
                projection.set_ylim(saved_proj_limits[projection][1])
        self._home_limits[ax] = (ax.get_xlim3d(), ax.get_ylim3d(), ax.get_zlim3d())
        self._show_view()

    def _show_view(self):
        selected = self.view_choice.currentIndex()
        if selected == 4:
            self._draw_residual()
        self.figure.subplots_adjust(left=.10 if selected else .06, right=.94,
                                    bottom=.13 if selected else .06, top=.96)
        for index, axes in enumerate(self.plot_axes):
            axes.set_visible(index == selected)
        self.canvas.draw_idle()

    def _reset_view(self):
        axes = self.plot_axes[self.view_choice.currentIndex()]
        limits = self._home_limits.get(axes)
        if limits is None:
            return
        axes.set_xlim(limits[0])
        axes.set_ylim(limits[1])
        if axes is self.axes:
            axes.set_zlim3d(limits[2])
            axes.view_init(elev=DEFAULT_3D_ELEVATION, azim=DEFAULT_3D_AZIMUTH, roll=0)
            self._zoom_3d = .85
            axes.set_box_aspect((1, 1, 1), zoom=self._zoom_3d)
        self.canvas.draw_idle()

    def _scroll_plot(self, event):
        axes = self.plot_axes[self.view_choice.currentIndex()]
        if axes not in self._home_limits or not event.step:
            return
        step = float(np.clip(event.step, -8, 8))
        if axes is self.axes:
            self._zoom_3d = float(np.clip(self._zoom_3d * 1.18 ** step, .2, 8))
            axes.set_box_aspect((1, 1, 1), zoom=self._zoom_3d)
        elif event.inaxes is axes and event.xdata is not None and event.ydata is not None:
            scale = 1.18 ** -step
            for value, limits, setter in ((event.xdata, axes.get_xlim(), axes.set_xlim),
                                          (event.ydata, axes.get_ylim(), axes.set_ylim)):
                setter(*(value + (bound - value) * scale for bound in limits))
        self.canvas.draw_idle()

    def show_trace(self, index):
        slot = self.slots[index]
        if slot is None:
            return
        summary = {key: value for key, value in slot.items()
                   if key not in ('xyz', 'point_indices', 'reader_index_labels')}
        deletion = summary['manual_deletion']
        summary['manual_deletion'] = {
            'deleted_count': len(deletion['deleted_point_indices']),
            'operations': deletion['operations'],
        }
        summary['有效点数'] = len(slot['xyz'])
        dialog = QDialog(self.canvas.window())
        dialog.setWindowTitle(f'{self._slot_title(index)} · 写入参数')
        dialog.resize(610, 480)
        layout = QVBoxLayout(dialog)
        text = QPlainTextEdit(json.dumps(summary, ensure_ascii=False, indent=2, default=_json_default))
        text.setReadOnly(True)
        layout.addWidget(text)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        dialog.exec()

    def summary_text(self):
        comparison = self._comparison(self.result)
        mode_text = self.coordinate_frame.currentText()
        lines = [f'通用三维拟合摘要 · 比较坐标系：{mode_text}']
        if comparison['ready'] and not comparison['error']:
            lines.append(
                f"{self.delta_titles[0].text()} = {self.delta_values[0].text()} | "
                f"{self.delta_titles[1].text()} = {self.delta_values[1].text()} | "
                f"二面角 = {self.dihedral_value.text()}°")
        if comparison['frame'] == 'two_planes' and 'ab_plane_angle_deg' in comparison:
            lines.append(
                f"AB 面夹角 = {comparison['ab_plane_angle_deg']:.4f}° "
                f"(偏离直角 {comparison['ab_perpendicularity_error_deg']:.4f}°)")
        if 'frame_rotation_deg' in comparison:
            lines.append(f"C 三点坐标系旋转角 = {comparison['frame_rotation_deg']:.4f}°")
        if comparison['error']:
            lines.append(f"错误：{comparison['error']}")
        if comparison['warnings']:
            lines.append('警告：' + ' '.join(comparison['warnings']))
        if self.result:
            for index in range(self._active_slot_count()):
                title = self._slot_title(index)
                fit = self.result['fits'][index]
                err = self.result['errors'][index]
                if err:
                    lines.append(f'{title}：拟合失败 ({err})')
                elif fit is not None:
                    normal_str = ', '.join(f'{v:.6f}' for v in fit.normal)
                    lines.append(
                        f"{title}：n=({normal_str}), D={fit.offset_mm:.7g} mm, "
                        f"Rx={_angle(fit.rx_deg, fit.sensitive_angles[0])}°, "
                        f"Ry={_angle(fit.ry_deg, fit.sensitive_angles[1])}°, "
                        f"n={len(fit.signed_distances_mm):,}, "
                        f"RMS={fit.rms_mm * 1000:.3f} µm, Max={fit.max_abs_mm * 1000:.3f} µm")
        return '\n'.join(lines)

    def copy_summary(self):
        text = self.summary_text()
        QApplication.clipboard().setText(text)
        self.host.status('通用三维拟合摘要已复制到剪贴板。')

    def export_actions(self):
        can_export = (
            self.result is not None or bool(self.centers) or
            ('basis_rows_in_source' in self._comparison(None) and self.slots[1] is None))
        actions = [('导出拟合结果与点集快照 (JSON)', self.export_result, can_export)]
        result = (self.result or {}).get('converted')
        if result:
            actions.append(('在主控查看转换点', self.preview_converted, True))
            actions.append(('导出转换点 CSV', self.export_converted_csv, True))
            actions.append(('导出调平报告 HTML', self.export_converted_report, True))
        return actions

    def preview_converted(self):
        result = self.result['converted']
        if result.get('full'):
            xyz = np.load(Path(result['files'].name) / 'preview.npy')
        else:
            points = result['coords'][result['target']]
            xyz = np.vstack((points[::max(1, (len(points)+4092)//4093)], result['maximum'], result['minimum']))
        self.host.load_result_copy(*xyz.T, name=result['label'] + ' · ' + self.coordinate_frame.currentText() + '预览', quality={'estimated': True, 'sampled': True},
            metadata={'result_type': '基准面 A 调平预览', **{k:{'xyz_mm':result[k].tolist()} for k in ('maximum','minimum')}})

    def export_converted_report(self):
        self._export_converted_file('调平报告.html')

    def export_converted_csv(self):
        self._export_converted_file('转换测点.csv')

    def _export_converted_file(self, name):
        result = self.result['converted']
        dest = self.host.save_path('保存转换结果', name, '*.' + name.split('.')[-1])
        if dest:
            def save(progress, cancelled):
                if result.get('full'):
                    shutil.copyfile(Path(result['files'].name) / name, dest)
                elif name.endswith('.html'):
                    from html import escape
                    frame = result['frame']
                    lines = ['测量面 ' + result['label'] + ' · ' + result['frame_name'], '单位：坐标 mm，角度 °',
                             '最高点 XYZ′：' + str(result['maximum']), '最低点 XYZ′：' + str(result['minimum']),
                             '峰谷差 (mm)：' + str(result['maximum'][2] - result['minimum'][2]),
                             'Rx, Ry (°)：' + str(frame['measure_rx_ry_deg']),
                             '原点 (mm)：' + str(frame['origin_mm_in_source']),
                             '基准轴：' + str(frame['basis_rows_in_source'])]
                    if frame.get('axis_features'):
                        lines.extend(axis + ' ← ' + source for axis, source in
                                     zip(frame['assigned_axes'], frame['axis_features']))
                    Path(dest).write_text('<meta charset="utf-8"><title>调平报告</title><pre>' +
                                          escape('\n'.join(lines)) + '</pre>', encoding='utf-8')
                else:
                    np.savetxt(dest, result['coords'][result['target']], delimiter=',', header='X_prime_mm,Y_prime_mm,Z_prime_mm', comments='')
            self.host.run_task('导出转换结果', save, lambda _: self.host.status('转换结果已导出。'))


    def export_result(self):
        result = self.result
        comparison = self._comparison(result)
        if result is None:
            if not self.centers and ('basis_rows_in_source' not in comparison or self.slots[1] is not None):
                return
            result = dict(snapshots=self.slots, fits=(None,) * 3, errors=(None,) * 3,
                          common_frame=False, filters=(None,) * 3)
        chosen = self.host.save_path('导出拟合结果与点集快照', 'xyz-plane-fit.json', 'JSON (*.json)')
        if not chosen:
            return
        target = Path(chosen)
        active_count = self._active_slot_count()
        effective_common_frame = bool(result['common_frame'])
        if (active_count == 3 and result['snapshots'][0] is not None
                and result['snapshots'][2] is not None):
            effective_common_frame = effective_common_frame and (
                result['snapshots'][2]['frame_id'] == result['snapshots'][0]['frame_id'])
        centers = {CENTER_ROLES[i]: record for i, record in self.centers.items()}

        def work(progress, cancelled):
            slots_payload = {}
            for index, key in enumerate(('A', 'B', 'C')):
                if index >= active_count:
                    slots_payload[key] = {'snapshot': None, 'fit': None, 'error': None, 'outlier_filter': None}
                    continue
                record = result['snapshots'][index]
                fit = result['fits'][index]
                error = result['errors'][index]
                trace = result['filters'][index]
                slots_payload[key] = {
                    'snapshot': record,
                    'fit': ({field.name: getattr(fit, field.name) for field in fields(fit)} if fit else None),
                    'error': error,
                    'outlier_filter': trace,
                }
            payload = {
                'schema_version': 3,
                'converted_measurement': ({'slot': result['converted']['label'], 'xyz_mm': result['converted']['coords'][result['converted']['target']],
                    'maximum_mm': result['converted']['maximum'], 'minimum_mm': result['converted']['minimum'],
                    'frame': result['converted']['frame']} if result.get('converted') else None),
                'comparison': comparison,
                'center_features': centers,
                'slot_fit_frame': 'source',
                'definitions': {'angles': ANGLE_DEFINITION, 'normal': NORMAL_DEFINITION,
                                'quality': QUALITY_DEFINITION},
                'common_frame': effective_common_frame,
                'delta_rx_deg': comparison['delta_rx_ry_deg'][0],
                'delta_ry_deg': comparison['delta_rx_ry_deg'][1],
                'point_index_definition': 'point_indices 为主控映射后点集的从零开始位置。'
                                          'reader_index_labels 为导入表索引标签。两者均不代表文件行号。',
                'slots': slots_payload,
            }
            temporary = None
            try:
                with tempfile.NamedTemporaryFile(
                        mode='w', encoding='utf-8', dir=target.parent, delete=False) as handle:
                    temporary = Path(handle.name)
                    encoder = json.JSONEncoder(ensure_ascii=False, default=_json_default, allow_nan=False)
                    for i, chunk in enumerate(encoder.iterencode(payload)):
                        if i % 8192 == 0 and cancelled.is_set():
                            raise TaskCancelled()
                        handle.write(chunk)
                if cancelled.is_set():
                    raise TaskCancelled()
                temporary.replace(target)
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)

        self.host.run_task('导出拟合结果', work,
                           lambda _: self.host.status(f'已导出 {target.name}'),
                           on_error=lambda text: self._set_message(str(text), error=True))

    def status_text(self):
        count = self._active_slot_count()
        return '通用三维拟合 · ' + ' · '.join(
            f'{self._slot_title(i)} {len(self.slots[i]["xyz"]):,} 点'
            if self.slots[i] is not None else f'{self._slot_title(i)} 未写入'
            for i in range(count))

    def on_idle(self):
        self._refresh_slots()
        self._update_center_summary()
        self.center_sigma.setEnabled(self.center_filter.isChecked())
