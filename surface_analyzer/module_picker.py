"""Search modules without importing deferred packages."""
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QLineEdit,
                             QListWidget, QListWidgetItem, QPushButton, QMessageBox)


def choose_module(window):
    dialog = QDialog(window)
    dialog.setWindowTitle('全部模块')
    dialog.resize(430, min(480, window.height()-80))
    layout = QVBoxLayout(dialog)
    search = QLineEdit()
    search.setPlaceholderText('搜索名称、作者或关键词')
    layout.addWidget(search)
    items = QListWidget()
    layout.addWidget(items)
    key_role = Qt.ItemDataRole.UserRole
    metadata = {e['id']: e for e in window.module_extension_registry.entries()}
    names = {d['key']: d['caption'] for d in window.module_descriptors}
    names.update({k: e['name'] for k, e in window.pending_modules.items()})
    recent = str(window.settings.value('plugins/recent','')).split(',')
    def group(key):
        if key in window.pinned_modules:
            return '常用'
        if key in recent:
            return '最近使用'
        return str(metadata.get(key, {}).get('category') or '基础分析')

    from collections import Counter
    counts = Counter(names.values())
    for key, name in sorted(names.items(), key=lambda pair: (
            0 if pair[0] in window.pinned_modules else 1 if pair[0] in recent else 2,
            group(pair[0]), recent.index(pair[0]) if pair[0] in recent else 0)):
        entry = metadata.get(key, {})
        if counts[name] > 1:
            name = f'{name}  ({key})'
        item = QListWidgetItem(f'{group(key)}   ·   {name}', items)
        item.setData(key_role, key)
        item.setToolTip(str(entry.get('description') or key))
        if key in metadata and key != 'generic-plane-fit':
            item.setCheckState(Qt.CheckState.Checked if key in window.pinned_modules
                               else Qt.CheckState.Unchecked)

    def pin(item):
        key = item.data(key_role)
        if not item.flags() & Qt.ItemFlag.ItemIsEnabled:
            return
        pins = window.pinned_modules
        if key in pins:
            pins.remove(key)
        if item.checkState() == Qt.CheckState.Checked:
            pins.insert(0, key)
        window.settings.setValue('plugins/pinned', ','.join(pins))
        window.update_module_slots()

    def filter_items(query):
        first = None
        for i in range(items.count()):
            item = items.item(i)
            key = item.data(key_role)
            entry = metadata.get(key, {})
            words = [key, item.text()] + [str(entry.get(k,'')) for k in ('author','category','keywords')]
            item.setHidden(query.casefold() not in ' '.join(words).casefold())
            if not item.isHidden() and first is None:
                first = item
        items.setCurrentItem(first)

    def activate():
        item = items.currentItem()
        if item is None or item.isHidden() or not item.flags() & Qt.ItemFlag.ItemIsEnabled:
            return
        key = item.data(key_role)
        index = window.ensure_module_loaded(key)
        if index is None:
            error = str(metadata.get(key, {}).get('status', '模块加载失败'))
            item.setFlags(Qt.ItemFlag.NoItemFlags)
            item.setText(item.text()+' · 加载失败')
            item.setToolTip(error)
            QMessageBox.warning(dialog, '加载失败', error)
            return
        window.settings.setValue('plugins/recent', ','.join(
            ([key]+[k for k in recent if k and k != key])[:5]))
        window.tabs.setCurrentIndex(index)
        dialog.accept()

    items.itemChanged.connect(pin)
    search.textChanged.connect(filter_items)
    items.itemDoubleClicked.connect(lambda *_: activate())
    buttons = QHBoxLayout()
    def install():
        from .extension_dialog import ExtensionDialog
        ExtensionDialog(dialog, module_registry=window.module_extension_registry).install()
    add = QPushButton('＋ 安装插件…')
    add.setAutoDefault(False)
    add.clicked.connect(install)
    buttons.addWidget(add)
    manage = QPushButton('扩展管理…')
    manage.setAutoDefault(False)
    manage.clicked.connect(dialog.reject)
    manage.clicked.connect(window.show_extensions)
    buttons.addWidget(manage)
    buttons.addStretch()
    open_button = QPushButton('打开')
    open_button.setObjectName('accentBtn')
    open_button.setDefault(True)
    open_button.clicked.connect(activate)
    buttons.addWidget(open_button)
    layout.addLayout(buttons)
    filter_items('')
    dialog.exec()
