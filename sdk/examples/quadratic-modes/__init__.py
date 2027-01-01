"""Business calculations use the host's fit and physical basis only."""
import csv
import json
import math
from pathlib import Path
from PyQt6.QtGui import QIcon
from PyQt6.QtWidgets import (QFormLayout, QLineEdit, QDoubleSpinBox, QPushButton,
                             QLabel, QTableWidget, QTableWidgetItem, QAbstractItemView)


def analyze(host, data, sn, stage, threshold, progress, cancel):
    x, y, z = (data[k] for k in 'xyz')
    progress(5, '拟合参考面')
    ref = host.fit_polynomial(x, y, z, 1)
    if cancel.is_set():
        raise host.TaskCancelled()
    progress(40, '拟合二阶面')
    model = host.fit_polynomial(x, y, z, 2)
    if cancel.is_set():
        raise host.TaskCancelled()
    values = model['physical_coefficients']
    a, b, c, d, e, f = [float(values[p])*1000 for p in
                         ((2,0), (1,1), (0,2), (1,0), (0,1), (0,0))]
    s1, s2 = (a-c)/2, b/2
    saddle = math.hypot(s1, s2)
    angle = (math.degrees(math.atan2(s2, s1))/2) % 180 if saddle > threshold else None
    rms1, rms2 = float(ref['residual_rms_um']), float(model['residual_rms_um'])
    explained = None
    if rms1 > 1.e-9 and ref['sse_mm2'] > 0:
        gain = 1 - model['sse_mm2']/ref['sse_mm2']
        if not math.isfinite(gain) or gain < -1e-10:
            raise ValueError('二阶残差异常，请复核输入点集')
        explained = 100*max(0., gain)
    result = {
        '模式': '模拟·禁止正式使用' if data.get('mock') else '宿主计算',
        'SN': sn, '工序': stage, '来源': data.get('source_path') or data.get('name'),
        '有效点': len(z), '采样': '抽样' if data['sampled'] else '未抽样',
        'Bow (µm/mm²)': (a+c)/2, 'S1 (µm/mm²)': s1, 'S2 (µm/mm²)': s2,
        'Saddle (µm/mm²)': saddle, 'θ (°)': angle if angle is not None else '不可靠',
        '残差 RMS (µm)': rms2, '二阶新增解释率 (%)': explained if explained is not None else '未定义',
        '方向阈值 (µm/mm²)': threshold, '一阶 RMS (µm)': rms1,
        'a (µm/mm²)': a, 'b (µm/mm²)': b, 'c (µm/mm²)': c,
        'd (µm/mm)': d, 'e (µm/mm)': e, 'f (µm)': f,
        '数据修订号': str(data['data_revision']),
        '质量': json.dumps(data.get('metric_quality'), ensure_ascii=False, default=str),
        '宿主版本': host.app_version, '插件版本': '1.0.0',
        '处理记录': json.dumps(data.get('single_recipe'), ensure_ascii=False, default=str),
        '条件数': float(model['condition'])
    }
    for k in ('x_center','x_scale','y_center','y_scale'):
        result[k+' (mm)'] = float(model[k])
    for (i,j), value in zip(model['powers'], model['coefficients']):
        result[f'C{i}{j} (mm)'] = float(value)
    progress(100, '完成')
    return result


def safe(value):
    if isinstance(value, str) and value.lstrip().startswith(('=', '+', '-', '@')):
        return "'" + value
    return value


def write_rows(path, rows, ext):
    records = [list(rows[0])] + [[safe(v) for v in r.values()] for r in rows]
    if ext == 'csv':
        with open(path, 'w', encoding='utf-8-sig', newline='') as stream:
            csv.writer(stream).writerows(records)
    else:
        from openpyxl import Workbook
        book = Workbook()
        for record in records:
            book.active.append(record)
        book.active.freeze_panes = 'D2'
        book.save(path)


class Threshold(QDoubleSpinBox):
    def wheelEvent(self, event):
        event.ignore()

    def textFromValue(self, value):
        return self.locale().toString(value, "f", 10).rstrip("0").rstrip(self.locale().decimalPoint()) or "0"


class Modes:
    key = 'quadratic-modes'
    label = '二阶模态'
    caption = '二阶面型模态分析'
    export_label = '导出模态结果'

    def __init__(self, host):
        self.host = host
        self.rows = []

    def icon(self, color):
        from PyQt6.QtCore import Qt
        from PyQt6.QtGui import QColor, QPainter, QPen, QPixmap
        image = QPixmap(48, 48)
        image.fill(Qt.GlobalColor.transparent)
        painter = QPainter(image)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor(color), 3))
        for offset in (0, 9, 18):
            painter.drawLine(5, 17+offset, 23, 6+offset)
            painter.drawLine(23, 6+offset, 43, 16+offset)
        painter.end()
        return QIcon(image)

    def build_sidebar(self, parent):
        form = QFormLayout(parent)
        self.sn, self.stage = QLineEdit(), QLineEdit()
        form.addRow('SN', self.sn)
        form.addRow('工序', self.stage)
        self.limit = Threshold()
        self.limit.setDecimals(10)
        self.limit.setRange(1.e-10, 1.e6)
        self.limit.setValue(float(self.host.settings_value('angle_threshold', 1.e-8)))
        form.addRow('方向阈值', self.limit)
        note = QLabel('单位 µm/mm²。请按测量重复性设定阈值。Bow 为系数，弓高需另指定孔径。')
        note.setWordWrap(True)
        form.addRow(note)
        self.button = QPushButton('分析并追加')
        self.button.setObjectName('accentBtn')
        self.button.clicked.connect(self.run)
        form.addRow(self.button)
        self.host.register_task_controls([self.button])
        return parent

    def build_panel(self):
        self.table = QTableWidget()
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        return self.table

    def run(self):
        sn, stage = self.sn.text().strip(), self.stage.text().strip()
        if not sn or not stage:
            return self.host.status('请输入 SN 和工序')
        try:
            data = self.host.processed_layer_snapshot()
            threshold = self.limit.value()
            self.host.set_setting('angle_threshold', threshold)
            self.host.run_task(self.caption, lambda progress, cancel:
                analyze(self.host, data, sn, stage, threshold, progress, cancel),
                lambda row: self.append(row) if data['data_revision'] == self.host.data_revision
                else self.host.status('数据已变更，请重新分析'), on_error=lambda exc: self.host.status(str(exc)))
        except ValueError as exc:
            self.host.status(str(exc))

    def append(self, row):
        if not row:
            return
        columns = [key for key in list(row)[:12] if key != '来源']
        if not self.rows:
            self.table.setColumnCount(len(columns))
            self.table.setHorizontalHeaderLabels(columns)
            self.table.horizontalHeader().setMaximumSectionSize(200)
        index = len(self.rows)
        self.rows.append(row)
        self.table.insertRow(index)
        for col, key in enumerate(columns):
            value = row[key]
            self.table.setItem(index, col, QTableWidgetItem(f"{value:.5g}" if isinstance(value, float) else str(value)))
        self.table.resizeColumnsToContents()
        self.table.scrollToItem(self.table.item(index, 0))
        self.host.refresh_module_chrome()

    def export(self, ext):
        if any(r['模式'] != '宿主计算' for r in self.rows):
            return self.host.status('模拟数据禁止正式导出')
        path = self.host.save_path(self.export_label, 'modes.'+ext, f'{ext} (*.{ext})')
        if path:
            try:
                write_rows(Path(path).with_suffix('.'+ext), self.rows, ext)
            except Exception as exc:
                self.host.status(str(exc))

    def export_actions(self):
        return [(ext.upper(), lambda checked=False, fmt=ext: self.export(fmt), bool(self.rows))
                for ext in ('csv','xlsx')]

    def status_text(self):
        return f'当前会话 {len(self.rows)} 条 · 关闭前请导出'

    def on_idle(self):
        pass


def create_module(host):
    if not {'polynomial_fit_v1', 'processed_layer_v1'}.issubset(getattr(host, 'capabilities', ())):
        raise ValueError('需要 polynomial_fit_v1 和 processed_layer_v1')
    return Modes(host)
