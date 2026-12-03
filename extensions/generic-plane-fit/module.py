"""Named feature workspace with datum alignment and point conversion."""
from pathlib import Path
import csv
import json
import shutil
import tempfile
from html import escape

import numpy as np
from matplotlib.figure import Figure
from PyQt6.QtCore import QPointF, QSignalBlocker, Qt
from PyQt6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap, QPolygonF
from PyQt6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout,
    QHBoxLayout, QLabel, QLineEdit, QPushButton, QStackedWidget, QTabBar,
    QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)
from .alignment import Feature, alignment, constructed, measured
from .engine import fit_center, fit_plane, fit_plane_with_outlier_rejection, normal_angles_in_frame, plane_angle_deg
from .matrix_leveling import run_leveling
from surface_analyzer.workers import TaskCancelled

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
    return dict(path=str(path), rows=info['matrix_rows'], cols=info['matrix_cols'],
                start_row=info['matrix_data_start_row'],
                pitch_um=[info['matrix_pitch_x_um'], info['matrix_pitch_y_um']],
                z_unit=info['matrix_z_unit'], origin_mm=[0., (info['matrix_rows']-1)*info['matrix_pitch_y_um']/1000, 0.],
                roi_mm=None, y_sign=-1, invalid_values=info.get('matrix_invalid_values') or [-1000., -999.999])


def replayable(snapshot):
    info = snapshot['import_info']
    return (info.get('sampled') and info.get('height_matrix')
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
        layout.addWidget(label('测量特征'))
        layout.addWidget(label('在主控导入并选区，每次添加保存一份独立测点。'))
        self.name = QLineEdit()
        self.name.setPlaceholderText('特征名称（可自动命名）')
        layout.addWidget(self.name)
        self.kind = QComboBox()
        self.kind.addItems(('平面', '直线', '圆', '球', '测点集'))
        layout.addWidget(self.kind)
        self.reject = QCheckBox('拟合平面时剔除异常点')
        layout.addWidget(self.reject)
        self.add = QPushButton('＋ 添加主控当前点集')
        self.add.setObjectName('accentBtn')
        self.add.clicked.connect(self.add_current)
        layout.addWidget(self.add)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(('特征', '类型', '测点数', '状态'))
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setColumnWidth(0, 95)
        self.table.setColumnWidth(1, 78)
        self.table.setColumnWidth(2, 65)
        self.table.itemSelectionChanged.connect(self.render)
        layout.addWidget(self.table, 1)
        self.remove = QPushButton('移除选中特征')
        self.remove.clicked.connect(self.remove_selected)
        layout.addWidget(self.remove)
        self.note = label('')
        layout.addWidget(self.note)
        self.host.register_task_controls((self.add, self.remove, self.name, self.kind, self.reject, self.table))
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
        self.unit = QComboBox()
        self.unit.addItems(UNITS)
        self.unit.setCurrentText('µrad')
        top.addWidget(self.unit)
        layout.addLayout(top)
        self.pages = QStackedWidget()
        layout.addWidget(self.pages)
        page = QWidget()
        form = QVBoxLayout(page)
        form.addWidget(label('从主控连续添加测量特征，或用已有特征构造基准。选中列表中的特征查看点云与拟合质量。'))
        row = QHBoxLayout()
        self.construct_kind = QComboBox()
        self.construct_kind.addItems(('两点连线', '两面交线', '三点平面'))
        row.addWidget(self.construct_kind)
        self.operands = [QComboBox() for _ in range(3)]
        for combo in self.operands:
            row.addWidget(combo, 1)
        self.construct_name = QLineEdit()
        self.construct_name.setPlaceholderText('构造特征名称')
        row.addWidget(self.construct_name)
        self.construct_button = QPushButton('构造特征')
        row.addWidget(self.construct_button)
        self.construct_button.clicked.connect(self.construct_feature)
        form.addLayout(row)
        self.construct_kind.currentIndexChanged.connect(self.sync_operands)
        self.pages.addWidget(page)
        page = QWidget()
        form = QFormLayout(page)
        self.sources, self.axes = [], []
        for title, default in (('主轴方向', '+Z'), ('绕主轴定向', '+X')):
            row = QWidget()
            line = QHBoxLayout(row)
            line.setContentsMargins(0, 0, 0, 0)
            source, axis = QComboBox(), QComboBox()
            axis.addItems([sign+a for a in 'XYZ' for sign in ('+', '-')])
            axis.setCurrentText(default)
            self.sources.append(source)
            self.axes.append(axis)
            line.addWidget(source, 1)
            line.addWidget(axis)
            form.addRow(title, row)
        self.origin = QComboBox()
        form.addRow('原点位置', self.origin)
        row = QWidget()
        line = QHBoxLayout(row)
        line.setContentsMargins(0, 0, 0, 0)
        self.origin_inputs = []
        for axis in 'XYZ':
            spin = QDoubleSpinBox()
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
        self.apply = QPushButton('建立坐标系')
        self.apply.clicked.connect(self.build_frame)
        form.addRow(self.apply)
        self.frame_note = label('默认沿用机器 XYZ 方向和机器原点。')
        form.addRow(self.frame_note)
        self.pages.addWidget(page)
        page = QWidget()
        form = QVBoxLayout(page)
        form.addWidget(label('选择左侧特征查看质量与相对当前坐标系的倾角。平面和截面圆显示法向倾角。'))
        self.results = QTableWidget(0, 5)
        self.results.setHorizontalHeaderLabels(('特征', 'Rx', 'Ry', 'RMS (µm)', '统计范围'))
        self.results.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.results.horizontalHeader().setStretchLastSection(True)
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
        self.view = QComboBox()
        self.view.addItems(('3D 点云', 'XY 投影', 'XZ 投影', 'YZ 投影', '法向残差'))
        self.view.currentIndexChanged.connect(self.render)
        views.addWidget(self.view)
        reset = QPushButton('复位视图')
        reset.clicked.connect(self.reset_view)
        views.addWidget(reset)
        views.addStretch()
        layout.addLayout(views)
        self.figure = Figure(figsize=(7, 4))
        self.ax = self.figure.add_subplot(projection='3d', proj_type='ortho')
        self.canvas = self.host.make_canvas(self.figure)
        self.projection = self.figure.add_subplot(111, label='projection')
        self.projection.set_visible(False)
        self.canvas.mpl_connect('scroll_event', self.scroll_plot)
        self.canvas.setMinimumHeight(280)
        layout.addWidget(self.canvas, 1)
        self.detail = label('尚无特征。请从主控添加当前点集。')
        layout.addWidget(self.detail)
        self.workflow.currentChanged.connect(self.change_step)
        self.unit.currentIndexChanged.connect(self.render)
        for combo in (*self.sources, *self.axes, self.origin):
            combo.currentIndexChanged.connect(self.invalidate_frame)
        for spin in self.origin_inputs:
            spin.valueChanged.connect(self.invalidate_frame)
        self.frame_name.textChanged.connect(self.invalidate_frame)
        self.host.register_task_controls((self.construct_button, self.construct_name, self.construct_kind,
            *self.operands, *self.sources, *self.axes, self.origin, *self.origin_inputs,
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

    def angle(self, degrees):
        return '不可定义' if degrees is None else f'{degrees * UNITS[self.unit.currentText()]:.6g}'

    def unique_name(self, kind, text):
        if text.strip():
            if text.strip() in self.records:
                raise ValueError('名称已使用，请输入另一个名称。')
            return text.strip()
        index = 1
        while f'{kind} {index}' in self.records:
            index += 1
        return f'{kind} {index}'

    def add_current(self):
        try:
            getter = getattr(self.host, 'current_height_matrix_selection_snapshot',
                             self.host.current_xyz_selection_snapshot)
            snapshot = getter()
            kind = self.kind.currentText()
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
            fit = None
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
                    snapshot['xyz'] = xyz
                    snapshot['point_indices'] = snapshot['point_indices'][trace['retained_positions']]
                    snapshot['import_info']['selection_processed'] = True
                geometry = measured(kind, {**snapshot, 'import_info': {**snapshot['import_info'], 'sampled': False}})
                if kind == '平面':
                    fit = fit or fit_plane(xyz)
            check()
            geometry.preview = xyz[np.linspace(0, len(xyz)-1, min(len(xyz), 2500), dtype=int)]
            return dict(geometry=geometry, snapshot=snapshot, fit=fit, scope=scope,
                        center_fit=center_fit, full_quality=full_quality)

        def accept(record):
            self.records[name] = record
            self.name.clear()
            self.refresh(select=name)
            self.message('已添加 '+name+'。请确认各特征坐标可直接比较。')
        self.host.run_task('添加与拟合测量特征', work, accept,
                           on_error=lambda e: self.message('添加失败：'+str(e)))

    def construct_feature(self):
        try:
            kind = self.construct_kind.currentText()
            name = self.unique_name(kind, self.construct_name.text())
            names = [c.currentData() for c in self.operands[:3 if kind == '三点平面' else 2]]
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
        for i, combo in enumerate(self.operands):
            previous = combo.currentData()
            combo.blockSignals(True)
            combo.clear()
            for name, record in self.records.items():
                if kind != '两面交线' or record['geometry'].kind in ('平面', '三点平面'):
                    combo.addItem(name, name)
            if previous is not None:
                combo.setCurrentIndex(max(0, combo.findData(previous)))
            combo.blockSignals(False)
            combo.setVisible(i < 2 or kind == '三点平面')

    def remove_selected(self):
        names = self.selected()
        if not names:
            return
        blockers = [QSignalBlocker(self.table), QSignalBlocker(self.table.selectionModel())]
        try:
            self.table.clearSelection()
            for name in names:
                self.records.pop(name)
            self.invalidate_frame(render_view=False)
            self.refresh()
        finally:
            del blockers
        self.message('已移除所选特征。已有构造特征保留其构造时的几何结果。')

    def refresh(self, select=None):
        selection = self.selected() if self.table.rowCount() else []
        if select:
            selection = [select]
        table_was_blocked = self.table.blockSignals(True)
        self.table.clearSelection()
        self.table.setRowCount(len(self.records))
        for row, (name, record) in enumerate(self.records.items()):
            count = len(record['snapshot']['xyz']) if record['snapshot'] else 0
            if record.get('full_quality'):
                count = record['full_quality']['count']
            status = '已构造' if record['snapshot'] is None else ('已写入' if record['geometry'].kind == '测点集' else '已拟合')
            for col, text in enumerate((name, record['geometry'].kind, f'{count:,}' if count else '—', status)):
                item = QTableWidgetItem(text)
                item.setToolTip(record['scope'])
                self.table.setItem(row, col, item)
            if name in selection:
                for col in range(4):
                    self.table.item(row, col).setSelected(True)
        self.table.blockSignals(table_was_blocked)
        for combo in (*self.sources, self.origin):
            previous = combo.currentData()
            combo.blockSignals(True)
            combo.clear()
            if combo is self.origin:
                combo.addItem('机器原点', 'machine')
                combo.addItem('指定 XYZ', 'custom')
            else:
                for i, axis in enumerate('XYZ'):
                    combo.addItem('机器 '+axis, i)
            for name, record in self.records.items():
                if combo is self.origin or record['geometry'].direction is not None:
                    combo.addItem(name, name)
            index = combo.findData(previous)
            combo.setCurrentIndex(index if index >= 0 else (2 if combo is self.sources[0] else 0))
            combo.blockSignals(False)
        self.sync_operands()
        self.render()
        self.host.refresh_module_chrome()

    def invalidate_frame(self, *_signal_arguments, render_view=True):
        self.frame = None
        self.converted.clear()
        self.origin_row.setVisible(self.origin.currentData() == 'custom')
        self.frame_note.setText('坐标系定义待建立。请选择主轴、定向和原点后点击建立。')
        if render_view:
            self.render()

    def build_frame(self):
        try:
            vectors = [np.eye(3)[c.currentData()] if isinstance(c.currentData(), int)
                       else self.records[c.currentData()]['geometry'].direction for c in self.sources]
            basis = alignment(*vectors, *(c.currentText() for c in self.axes))
            key = self.origin.currentData()
            origin = np.zeros(3)
            if key == 'custom':
                origin = np.array([c.value() for c in self.origin_inputs])
            elif key != 'machine':
                origin = self.records[key]['geometry'].point.copy()
            self.frame = dict(name=self.frame_name.text().strip() or '工件坐标系',
                              basis=basis, origin=origin, sources=[c.currentText() for c in self.sources],
                              axes=[c.currentText() for c in self.axes], origin_source=self.origin.currentText())
            self.converted.clear()
            self.frame_note.setText(self.frame['name']+'已建立。'+
                '，'.join(a+' ← '+s for a, s in zip(self.frame['axes'], self.frame['sources']))+
                '；原点取'+self.frame['origin_source']+'。请确认输入坐标可直接比较。')
            self.message('坐标系已建立，可查看结果或转换选中特征。')
            self.render()
        except ValueError as exc:
            self.message(str(exc))

    def change_step(self, index):
        self.pages.setCurrentIndex(index)
        self.pages.setFixedHeight((120, 265, 210, 140)[index])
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
                        included_points=len(snapshot['xyz']))
                    points = (snapshot['xyz']-frame['origin']) @ frame['basis'].T
                    low, high = points[points[:, 2].argmin()], points[points[:, 2].argmax()]
                    angles = self.record_angles(record, frame)
                    scope = record['scope']
                results[name] = dict(points=points, minimum=low, maximum=high, angles=angles,
                                     scope=scope, files=files, frame=frame, provenance=provenance)
            return results

        def accept(results):
            self.converted.update(results)
            self.message('已转换 '+ '、'.join(results))
            self.render()
        self.host.run_task('转换测量特征坐标系', work, accept,
                           on_error=lambda e: self.message('转换失败：'+str(e)))

    @staticmethod
    def record_angles(record, frame):
        feature = record['geometry']
        if feature.kind not in ('平面', '圆', '三点平面'):
            return (None, None)
        return normal_angles_in_frame(feature.direction, frame['basis'] if frame else np.eye(3))['measure_rx_ry_deg']

    def render(self):
        if not hasattr(self, 'ax'):
            return
        selected = self.selected()
        shown = selected or list(self.records)
        unit = self.unit.currentText()
        self.results.setHorizontalHeaderLabels(('特征', 'Rx ('+unit+')', 'Ry ('+unit+')', 'RMS (µm)', '统计范围'))
        self.results.setRowCount(len(shown))
        directions = [self.records[n]['geometry'].direction for n in selected]
        if len(directions) == 2 and all(v is not None for v in directions):
            self.comparison.setText('与'.join(selected)+' · 无向夹角 '+
                                    self.angle(plane_angle_deg(*directions))+' '+unit)
        else:
            self.comparison.setText('选中两个有方向的特征可查看无向夹角。')
        camera = (self.ax.elev, self.ax.azim)
        self.ax.clear()
        converted_view = self.workflow.currentIndex() == 3
        details = []
        for row, name in enumerate(shown):
            record = self.records[name]
            feature, fit = record['geometry'], record['fit']
            result = self.converted.get(name) if converted_view else None
            angles = result['angles'] if result else self.record_angles(record, self.frame)
            values = (name, *(self.angle(a) for a in angles),
                      f'{fit.rms_mm*1000:.5g}' if fit else
                      (f"{record['center_fit']['rms_mm']*1000:.5g}" if record.get('center_fit') else
                       (f"{record['full_quality']['rms_mm']*1000:.5g}" if record.get('full_quality') else '—')), result['scope'] if result else record['scope'])
            for col, text in enumerate(values):
                self.results.setItem(row, col, QTableWidgetItem(text))
            points = result['points'] if result else feature.preview
            color = COLORS[row % len(COLORS)]
            if points is not None:
                points = points[::max(1, (len(points)+2499)//2500)]
                self.ax.scatter(*points.T, s=5, color=color, label=name)
                if feature.kind == '平面' and not result and len(points) >= 3:
                    normal = feature.direction
                    tangent = np.eye(3)[np.argmin(abs(normal))]
                    tangent -= (tangent @ normal)*normal
                    tangent /= np.linalg.norm(tangent)
                    axes = np.stack((tangent, np.cross(normal, tangent)))
                    projected = (points-feature.point)@axes.T
                    lo, hi = projected.min(axis=0), projected.max(axis=0)
                    uv = np.array([[lo[0],lo[1]],[lo[0],hi[1]],[hi[0],lo[1]],[hi[0],hi[1]]])
                    patch = feature.point+uv@axes
                    self.ax.plot_surface(*patch.T.reshape(3,2,2),color=color,alpha=.2)
            if not result:
                self.ax.scatter(*feature.point, color=color, s=30)
                self.ax.text(*feature.point, name)
                if feature.direction is not None:
                    span = max(np.ptp(points,axis=0).max()*.25, .1) if points is not None else 1
                    self.ax.quiver(*feature.point, *(feature.direction*span), color=color)
            else:
                for key, marker in (('maximum','^'),('minimum','v')):
                    self.ax.scatter(*result[key], marker=marker,color='black',s=50)
                details.append(name+' · '+result['scope']+'\n最高 XYZ′ '+str(result['maximum'])+
                               ' mm；最低 XYZ′ '+str(result['minimum'])+
                               f" mm；Rx {self.angle(angles[0])} {unit}，Ry {self.angle(angles[1])} {unit}")
        if self.frame:
            basis = np.eye(3) if converted_view else self.frame['basis']
            origin = np.zeros(3) if converted_view else self.frame['origin']
            for axis, color, vector in zip('XYZ',('red','green','blue'),basis):
                self.ax.quiver(*origin,*vector,color=color)
                self.ax.text(*(origin+vector),axis+'′',color=color)
        suffix = '′' if converted_view else ''
        self.ax.set(xlabel='X'+suffix+' (mm)',ylabel='Y'+suffix+' (mm)',zlabel='Z'+suffix+' (mm)')
        self.ax.view_init(elev=camera[0],azim=camera[1])
        self.ax.set_visible(self.view.currentIndex() == 0)
        self.projection.set_visible(self.view.currentIndex() != 0)
        if self.view.currentIndex():
            self.draw_projection(shown, converted_view)
        self.figure.subplots_adjust(left=.08, right=.97, bottom=.12, top=.97)
        self.canvas.draw_idle()
        if not converted_view:
            for name in selected:
                record = self.records[name]
                feature = record['geometry']
                details.append(name+' · '+record['scope']+' · 代表点 XYZ '+np.array2string(feature.point,precision=6)+' mm'+
                    (f" · 半径 {record['center_fit']['radius_mm']:.6g} mm" if record.get('center_fit') else ''))
        self.detail.setText('\n'.join(details) or
            ('已选 '+ '、'.join(shown)+'。拟合成功，方向和代表点见三维视图。' if shown else '尚无特征。请从主控添加当前点集。'))
        self.conversion_note.setText((self.frame['name'] if self.frame else '尚未建立坐标系')+
            ' · 已转换 '+str(len(self.converted))+' 个特征。抽样有效点的最高最低值仅覆盖已写入测点。')
        has_result = any(n in self.converted for n in selected)
        for button in (self.preview,self.csv,self.report):
            button.setEnabled(has_result)

    def draw_projection(self, names, converted_view):
        ax = self.projection
        ax.clear()
        mode = self.view.currentIndex()
        for index, name in enumerate(names):
            record = self.records[name]
            feature = record['geometry']
            result = self.converted.get(name) if converted_view else None
            points = result['points'] if result else feature.preview
            if points is None:
                points = feature.point[None, :]
            points = points[::max(1, (len(points)+2499)//2500)]
            if mode == 4:
                if feature.kind != '平面':
                    continue
                if result:
                    center = result['frame']['basis'] @ (feature.point-result['frame']['origin'])
                    normal = result['frame']['basis'] @ feature.direction
                else:
                    center, normal = feature.point, feature.direction
                ax.scatter(np.arange(len(points)), (points-center)@normal*1000,
                           s=7, color=COLORS[index%len(COLORS)], label=name)
            else:
                i, j = ((0,1),(0,2),(1,2))[mode-1]
                ax.scatter(points[:,i], points[:,j], s=7, color=COLORS[index%len(COLORS)],label=name)
        if mode == 4:
            ax.set(xlabel='显示测点序号', ylabel='法向残差 (µm)')
            ax.axhline(0, color='#64748b', linewidth=.8)
        else:
            i, j = ((0,1),(0,2),(1,2))[mode-1]
            ax.set(xlabel='XYZ'[i]+' (mm)',ylabel='XYZ'[j]+' (mm)',aspect='equal')
        ax.grid(alpha=.2)
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend()

    def reset_view(self):
        self.ax.view_init(elev=25, azim=-135)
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
        self.host.run_task('导出转换测点',work,lambda _:self.message('测点已导出。'))

    def export_report(self):
        results = {n:self.converted[n] for n in self.selected() if n in self.converted}
        path = self.host.save_path('导出坐标转换报告','坐标转换报告.html','HTML (*.html)')
        if not results or not path:
            return
        unit = self.unit.currentText()
        def work(progress,cancelled):
            sections=[]
            for name,result in results.items():
                frame=result['frame']
                text=(f"{name}\n统计范围：{result['scope']}\n坐标系：{frame['name']}\n"+
                    f"主轴与定向：{dict(zip(frame['axes'],frame['sources']))}\n原点：{frame['origin_source']} {frame['origin']} mm\n"+
                    f"坐标轴（原坐标中）：{frame['basis']}\n"+
                    f"最高 XYZ′：{result['maximum']} mm\n最低 XYZ′：{result['minimum']} mm\n"+
                    f"峰谷差：{(result['maximum'][2]-result['minimum'][2])*1000:.9g} µm\n"+
                    'Rx：'+('不可定义' if result['angles'][0] is None else f"{result['angles'][0]*UNITS[unit]:.9g} {unit}")+'\n'+
                    'Ry：'+('不可定义' if result['angles'][1] is None else f"{result['angles'][1]*UNITS[unit]:.9g} {unit}"))
                if result['scope']=='抽样有效点':
                    text+='\n极值仅覆盖已写入测点，未导入点可能包含更高或更低点。'
                text += '\n输入和处理记录：\n'+json.dumps(result['provenance'],ensure_ascii=False,indent=2,
                    default=lambda v: v.tolist() if isinstance(v,(np.ndarray,np.generic)) else str(v))
                sections.append('<pre>'+escape(text)+'</pre>')
            Path(path).write_text('<!doctype html><meta charset="utf-8"><title>坐标转换报告</title>'+
                '<style>body{font:16px/1.6 sans-serif;margin:32px}pre{white-space:pre-wrap}</style>'+
                '<h1>测量特征坐标转换报告</h1>'+''.join(sections),encoding='utf-8')
        self.host.run_task('导出坐标转换报告',work,lambda _:self.message('报告已导出。'))

    def export_actions(self):
        enabled = any(n in self.converted for n in self.selected())
        return [('导出特征与建系 JSON', self.export_result, bool(self.records)),
                ('导出转换测点 CSV',self.export_csv,enabled),
                ('导出坐标转换报告',self.export_report,enabled)]

    def export_result(self):
        path = self.host.save_path('导出特征与建系', '测量特征.json', 'JSON (*.json)')
        if not path or not self.records:
            return
        records, frame, unit = dict(self.records), self.frame, self.unit.currentText()
        def work(progress, cancelled):
            payload = dict(schema_version=1, angle_display_unit=unit, frame=frame, features={})
            for i, (name, record) in enumerate(records.items()):
                if cancelled.is_set():
                    raise TaskCancelled()
                progress(int(90*i/len(records)), '保存 '+name)
                feature, fit = record['geometry'], record['fit']
                payload['features'][name] = dict(kind=feature.kind, point_mm=feature.point,
                    direction=feature.direction, scope=record['scope'], snapshot=record['snapshot'],
                    operands=record.get('operands'), angles_deg=self.record_angles(record, frame),
                    rms_mm=fit.rms_mm if fit else None, center_fit=record.get('center_fit'),
                    full_quality=record.get('full_quality'))
            with tempfile.TemporaryDirectory(dir=Path(path).parent) as folder:
                target=Path(folder)/'features.json'
                target.write_text(json.dumps(payload,ensure_ascii=False,
                    default=lambda v: v.tolist() if isinstance(v,(np.ndarray,np.generic)) else str(v)),encoding='utf-8')
                if cancelled.is_set():
                    raise TaskCancelled()
                target.replace(path)
        self.host.run_task('导出特征与建系',work,lambda _:self.message('特征与建系已导出。'))

    def status_text(self):
        return f'通用三维拟合 · {len(self.records)} 个特征 · {len(self.converted)} 个转换结果'

    def on_idle(self):
        self.render()
