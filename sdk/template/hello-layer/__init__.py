from PyQt6.QtWidgets import QLabel, QPushButton, QVBoxLayout
from PyQt6.QtGui import QIcon


class Overview:
    key = 'hello-layer'
    label = caption = '图层概览'
    export_label = '导出概览'

    def __init__(self, host):
        self.host = host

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
        button = QPushButton('读取当前图层')
        button.clicked.connect(self.refresh)
        QVBoxLayout(parent).addWidget(button)
        return parent

    def build_panel(self):
        self.summary = QLabel('请先在单层完成分析')
        return self.summary

    def refresh(self):
        try:
            data = self.host.current_layer_snapshot()
            self.summary.setText(f"有效点数 {len(data['z'])} · 抽样 {data['sampled']}")
        except ValueError as exc:
            self.host.status(str(exc))

    def export_actions(self):
        return []

    def status_text(self):
        return self.caption

    def on_idle(self):
        pass


def create_module(host):
    return Overview(host)
