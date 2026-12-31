"""Inspect and enable installed optional extensions."""
from PyQt6.QtCore import QUrl
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import QDialog, QVBoxLayout, QHBoxLayout, QFileDialog, QLabel, QTreeWidget, QTreeWidgetItem, QPushButton, QMessageBox, QHeaderView

from .plugin_install import managed, queued, stage, transaction, uninstall
from .format_extensions import FormatRegistry
from .module_extensions import ModuleExtensionRegistry


class ExtensionDialog(QDialog):
    def __init__(self, parent, format_registry=None, module_registry=None):
        super().__init__(parent)
        self.setWindowTitle('扩展管理…')
        self.resize(760, 380)
        layout = QVBoxLayout(self)
        note = QLabel('扩展包安装后自动识别。选择扩展可启用或禁用；重启软件后生效。')
        note.setWordWrap(True)
        layout.addWidget(note)
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(['扩展名称', '类型', '版本', '格式', '状态'])
        self.tree.setRootIsDecorated(False)
        self.tree.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.tree.header().setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        self.tree.setColumnWidth(1, 64)
        self.tree.setColumnWidth(2, 75)
        self.tree.setColumnWidth(3, 90)
        layout.addWidget(self.tree, 1)
        self.format_registry = format_registry or FormatRegistry()
        self.module_registry = module_registry or ModuleExtensionRegistry()
        entries = [
            ('格式', entry) for entry in self.format_registry.entries()
        ] + [
            ('模块', entry) for entry in self.module_registry.entries()
        ]
        for extension_type, entry in entries:
            item = QTreeWidgetItem([
                entry['name'],
                extension_type,
                entry.get('version', ''),
                ', '.join(entry.get('suffixes', [])),
                {'ready': '可用', 'disabled': '已禁用'}.get(entry['status'], entry['status']),
            ])
            item.setToolTip(0, entry['name'])
            item.setToolTip(4, entry['status'])
            item.entry = entry
            item.extension_type = extension_type
            self.tree.addTopLevelItem(item)
        self.details = QLabel()
        self.details.setWordWrap(True)
        self.details.setMinimumHeight(max(56, 3*self.details.fontMetrics().lineSpacing()+8))
        from PyQt6.QtCore import Qt
        self.details.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.details)
        self.tree.currentItemChanged.connect(self.describe)
        if self.tree.topLevelItemCount():
            self.tree.setCurrentItem(self.tree.topLevelItem(0))
        row = QHBoxLayout()
        layout.addLayout(row)
        for text, callback in [('安装 / 更新 ZIP…', self.install),
                               ('启用 / 禁用', self.toggle), ('卸载', self.remove),
                               ('打开扩展目录', self.open_folder), ('关闭', self.accept)]:
            button = QPushButton(text)
            button.clicked.connect(callback)
            row.addWidget(button)

    def describe(self, item, previous):
        if not item:
            return
        e = item.entry
        path = e['path']
        source = 'ZIP' if managed(path) else '旧安装器或手动目录'
        tx = transaction(path)
        pending = ' · 待重启' if tx.exists() else ''
        if (tx/'.remove').exists():
            pending = ' · 重启后卸载'
        elif queued(tx).exists():
            pending = ' · 重启后更新'
        elif (tx/'.trial').exists():
            pending = ' · 待首次加载，可直接卸载'
        self.details.setText(
            f"{e['id']} · {source}{pending} · 作者 {e.get('author','未声明')}\n"
            f"API {e.get('api_version','—')} · 主程序 {e.get('minimum_app_version','—')} 至 "
            f"{e.get('maximum_app_version','不限')} · 依赖 {e.get('dependencies', [])}\n"
            f"{e.get('description','')}  {item.text(4)}")

    def refresh_status(self, item, text):
        item.setText(4, text)
        item.setToolTip(4, text)
        self.tree.setCurrentItem(item)
        self.describe(item, None)

    def install(self):
        archive, _ = QFileDialog.getOpenFileName(self, '选择可信插件包', '', 'ZIP (*.zip)')
        if not archive:
            return
        def confirm(info, update):
            verb = '更新' if update else '安装'
            return QMessageBox.question(self, '可信来源确认',
                f"{verb} {info['id']}  {info['version']} ({info['type']})？\n"
                "插件可使用当前用户权限执行代码，无安全沙箱。摘要不验证作者身份。仅安装可信来源。",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No) == QMessageBox.StandardButton.Yes
        try:
            target = stage(archive, confirm)
            if target:
                for i in range(self.tree.topLevelItemCount()):
                    item = self.tree.topLevelItem(i)
                    if item.entry['path'] == target:
                        self.refresh_status(item, '重启后更新')
                        break
                else:
                    self.tree.setCurrentItem(None)
                    self.details.setText(f'{target.name} · 已暂存，重启后安装')
                QMessageBox.information(self, '已暂存', f'{target.name} 将在下次启动时安装。')
        except Exception as exc:
            QMessageBox.warning(self, '插件安装失败', str(exc))

    def remove(self):
        item = self.tree.currentItem()
        if not item:
            return
        path = item.entry['path']
        if not managed(path) or path.parent not in (self.module_registry.root, self.format_registry.root):
            QMessageBox.information(self, '卸载', '请通过原安装渠道卸载。')
            return
        if QMessageBox.question(self, '卸载', f'重启后卸载 {path.name} 并保留配置？') == QMessageBox.StandardButton.Yes:
            try:
                uninstall(path)
                self.refresh_status(item, '重启后卸载')
            except Exception as exc:
                QMessageBox.warning(self, '卸载失败', str(exc))

    def toggle(self):
        item = self.tree.currentItem()
        if item is None:
            return
        marker = item.entry['path'] / 'disabled'
        try:
            if marker.exists():
                marker.unlink()
            else:
                marker.touch()
            self.refresh_status(item, '已禁用' if marker.exists() else '重启后重新检查')
        except OSError as exc:
            QMessageBox.warning(self, '扩展设置失败', str(exc))

    def open_folder(self):
        root = self.format_registry.root.parent
        root.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(root)))
