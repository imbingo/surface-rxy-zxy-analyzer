"""Bow and saddle analysis on the host's active point set."""
import numpy as np
import pandas as pd
from PyQt6 import QtWidgets as Q
from PyQt6.QtGui import QPainter, QPen, QColor, QPixmap, QIcon
from PyQt6.QtCore import Qt
from surface_analyzer.polynomial import fit_polynomial_surface


def measure(record):
    x, y, z = (np.asarray(record[k], dtype=float) for k in 'xyz')
    model = fit_polynomial_surface(x, y, z, 2)
    sx, sy = model['x_scale'], model['y_scale']
    a, b, c = model['coefficients'][3:] * 1000 / np.array([sx*sx, sx*sy, sy*sy])
    u, v = (a-c)/2, b/2
    amplitude = np.hypot(u, v)
    axis = np.degrees(np.arctan2(v, u))/2 % 180 if amplitude > 1e-12 else None
    return {'Bow': (a+c)/2, '鞍形0°': u, '鞍形45°': v, '鞍形幅度': amplitude,
            '主轴(°)': axis, '残差RMS(µm)': model['residual_rms_um'],
            'X²': a, 'XY': b, 'Y²': c, '点数': len(z),
            'X跨度(mm)': 2*sx, 'Y跨度(mm)': 2*sy,
            '抽样': '是' if record.get('sampled') else '否',
            '配方': record.get('recipe_name', '')}


def self_check():
    x, y = np.meshgrid(np.arange(-4,5), np.arange(-2,3))
    x, y = x.ravel(), y.ravel()
    row = measure(dict(x=x, y=y, z=(3*x*x+4*x*y-y*y+8*x)/1000))
    np.testing.assert_allclose([row[k] for k in ('Bow','鞍形0°','鞍形45°','主轴(°)')],
                               [1,2,2,22.5])
    return {'ok': True}


class Modes:
    key = 'bow-saddle'
    label = '面型模态'
    caption = '二阶面型分解'
    export_label = '导出模态'

    def __init__(self, host):
        self.host = host
        self.rows = []

    def icon(self, color):
        pix = QPixmap(32,32)
        pix.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pix)
        painter.setPen(QPen(QColor(color), 2))
        for i in range(-13,13):
            painter.drawLine(i+16, 23-i*i//11, i+17, 23-(i+1)**2//11)
        painter.end()
        return QIcon(pix)

    def build_sidebar(self, parent):
        box = Q.QWidget(parent)
        layout = Q.QVBoxLayout(box)
        note = Q.QLabel('先在单层页完成导入、坐标变换、ROI 和滤波。每次读取追加一行，历史行不会随主控变化。')
        note.setWordWrap(True)
        layout.addWidget(note)
        self.sn = Q.QLineEdit()
        self.sn.setPlaceholderText('Module SN（可选）')
        layout.addWidget(self.sn)
        self.stage = Q.QComboBox()
        self.stage.setEditable(True)
        self.stage.addItems(['来料','两层','三层'])
        layout.addWidget(self.stage)
        for label, action in [('读取当前单层并追加',self.capture),('移除选中行',self.remove),
                              ('导出 Excel / CSV',self.export)]:
            btn = Q.QPushButton(label)
            btn.clicked.connect(action)
            layout.addWidget(btn)
        self.info = Q.QLabel('会话记录关闭后清空，请先导出。')
        self.info.setWordWrap(True)
        layout.addWidget(self.info)
        layout.addStretch()
        return box

    def build_panel(self):
        box = Q.QWidget()
        layout = Q.QVBoxLayout(box)
        title = Q.QLabel('<h2>Bow 与马鞍形</h2>二次系数单位 µm/mm²。Bow 正值表示平均向上开口。主轴从 +X 朝 +Y，周期 180°。鞍形很弱时方向不可靠。')
        title.setWordWrap(True)
        layout.addWidget(title)
        self.table = Q.QTableWidget()
        self.table.setEditTriggers(Q.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(Q.QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setAlternatingRowColors(True)
        layout.addWidget(self.table)
        return box

    def capture(self):
        try:
            r = self.host.current_layer_snapshot()
            row = {'SN': self.sn.text().strip(), '阶段': self.stage.currentText(),
                   '文件': r['name'], **measure(r)}
        except Exception as exc:
            Q.QMessageBox.warning(self.table, '无法读取当前面型', str(exc))
            return
        self.rows.append(row)
        self.refresh()
        self.table.scrollToBottom()
        if r.get('sampled'):
            self.info.setText('注意：本行使用抽样点，仅供趋势参考。')

    def refresh(self):
        t = self.table
        t.setRowCount(len(self.rows))
        if self.rows:
            t.setColumnCount(len(self.rows[0]))
            t.setHorizontalHeaderLabels(list(self.rows[0]))
        for i, row in enumerate(self.rows):
            for j, value in enumerate(row.values()):
                text = '—' if value is None else (f'{value:.7g}' if isinstance(value,float) else str(value))
                t.setItem(i,j,Q.QTableWidgetItem(text))
        t.resizeColumnsToContents()
        self.info.setText(self.status_text()+' · 关闭前请导出')

    def remove(self):
        for i in sorted((idx.row() for idx in self.table.selectionModel().selectedRows()), reverse=True):
            self.rows.pop(i)
        self.refresh()

    def export(self):
        if not self.rows:
            self.info.setText('请先读取当前单层。')
            return
        path, fmt = Q.QFileDialog.getSaveFileName(self.table,'导出面型系数','面型模态','Excel (*.xlsx);;CSV (*.csv)')
        if not path:
            return
        try:
            ext = '.csv' if 'csv' in fmt else '.xlsx'
            if not path.lower().endswith(ext):
                path += ext
            frame = pd.DataFrame(self.rows)
            for col in ('SN','阶段','文件','配方'):
                frame[col] = frame[col].map(lambda s: "'"+s if isinstance(s,str) and s.lstrip().startswith(('=','+','-','@')) else s)
            if ext == '.csv':
                frame.to_csv(path,index=False,encoding='utf-8-sig')
            else:
                frame.to_excel(path,index=False,engine='openpyxl')
            self.info.setText('已导出 '+path)
        except Exception as exc:
            Q.QMessageBox.warning(self.table,'导出失败，可尝试 CSV',str(exc))

    def export_actions(self):
        return [('导出面型系数',self.export,bool(self.rows))]

    def status_text(self):
        return f'面型模态 · {len(self.rows)} 条'

    def on_idle(self):
        pass


def create_module(host):
    return Modes(host)
